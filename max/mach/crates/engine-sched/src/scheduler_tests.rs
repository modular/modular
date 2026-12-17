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

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use engine_core::{
    Config, ContextStepMode, KVCacheConfig, KvDemandQuery, KvRelease, KvSpecWidth, ModelParams,
    SampledToken, SamplerConfig, SchedulingDecision, SchedulingState, SpecAlgorithm,
    SpecDecodeConfig, StepOverlap, StreamError, VisionEmbeddingCache,
    async_token_stream::AsyncTokenStream,
    ready_batch::{BatchType, ExecutionResult, ReadyBatch, SpecStepPlan},
    request::{PrefixCachePolicy, Request, RequestId},
};
use engine_kv::{
    UnifiedKvCache,
    pool::{AdmitCtx, LeafId as PoolLeaf, LittleId, ReqId, testing as pool_testing},
};
use engine_telemetry::metrics::{GrammarWalkMode, StreamTerminationReason};
use hashbrown::HashMap;
use smallvec::{SmallVec, smallvec};

use super::{
    AdvanceLifecycle, AdvanceOutcome, GrammarCache, PendingWidthMetrics, Scheduler,
    SpecAcceptanceCounters,
};
use crate::{
    default_scheduling_policy::{DefaultSchedulingConfig, DefaultSchedulingPolicy},
    request_manager::PreemptMode,
    test_allocations::count_allocations,
};

/// An executor whose spec verify steps overlap, its context steps
/// synchronous.
fn spec_overlap(mixed_batches: bool, grammar_mask_gate: bool) -> StepOverlap {
    StepOverlap::Spec {
        context_steps: ContextStepMode::Sync,
        mixed_batches,
        grammar_mask_gate,
    }
}

// ---- The unified KV cache behind the scheduler, for unit tests --------------

/// Pool geometry for a test scheduler: the real unified pool over a fake
/// bridge, sized in pages.
struct FakeKV {
    pages: u64,
}

impl FakeKV {
    fn new(total_pages: usize, _page_size: usize) -> Self {
        Self {
            pages: total_pages as u64,
        }
    }
}

/// A scheduler over the real unified pool sized by `kv`. The pool's seat cap
/// and context bound follow `cfg`, as the engine's boot does.
#[allow(clippy::needless_pass_by_value)] // call sites hand over their `Arc`
fn new_sched(
    cfg: Config,
    m: ModelParams,
    kv: Arc<FakeKV>,
    policy: Option<DefaultSchedulingPolicy>,
) -> Scheduler {
    let cache = UnifiedKvCache::for_scheduler_test(&cfg, &m, kv.pages);
    Scheduler::new(cfg, &m, Arc::new(cache), policy)
}

// ---- Helpers ---------------------------------------------------------------

fn spec_config(k: usize) -> Config {
    Config {
        max_batch_size: 8,
        max_seq_len: 256,
        spec: SpecDecodeConfig {
            enabled: true,
            k,
            algorithm: SpecAlgorithm::Mtp,
            spec_model_path: String::new(),
            spec_mef_path: String::new(),

            ring_rollback: false,
            adaptive_widths: None,
        },
        ..Config::default()
    }
}

/// A spec config bound to a real on-disk MEF + manifest, so the gates
/// under test come from `Scheduler::new`'s resolution, not a setter.
fn spec_config_with_mef(k: usize, tag: &str, bitmask: bool) -> Config {
    let mut cfg = spec_config(k);
    cfg.spec.spec_mef_path = spec_mef_manifest(tag, false, bitmask);
    cfg
}

fn overlap_config() -> Config {
    Config {
        max_batch_size: 8,
        max_seq_len: 256,
        overlap_enabled: true,
        ..Config::default()
    }
}

fn model() -> ModelParams {
    ModelParams {
        name: "test".into(),
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 64,
            ..Default::default()
        }],
        page_size: 128,
        vocab_size: 256,
        sampleable_vocab_size: None,
        hidden_size: 0,
        eos_token_ids: smallvec![],
        weight_name_prefixes: smallvec![],
        weight_name_replacements: smallvec![],
        input_slots: engine_core::InputSlotMap::default(),
        weight_adaptation: engine_core::WeightAdaptation::Standard,
        state_pool: None,
        ..Default::default()
    }
}

fn make_req(id: u64, prompt: &[i64]) -> Request {
    Request {
        id: RequestId(id),
        prompt_tokens: prompt.iter().copied().collect(),
        generated_tokens: SmallVec::new(),
        processed_prompt_tokens: 0,
        active_end: 0,
        max_new_tokens: 64,
        eos_token_ids: smallvec![],
        ignore_eos: false,
        is_done: false,
        stream: None,
        ..Default::default()
    }
}

fn engram_sequence(req: &Request, token_count: usize, prefilling: bool) -> SequenceInfo {
    super::make_sequence_info(req, token_count, prefilling, false, true)
}

#[test]
fn models_without_engram_lookback_keep_the_default_history() {
    let mut req = make_req(1, &[7, 11, 13, 17]);
    req.processed_prompt_tokens = 3;
    req.active_end = 4;
    for prefilling in [true, false] {
        let seq = super::make_sequence_info(&req, 1, prefilling, false, false);
        assert_eq!(seq.lookback, [-1; 3]);
        assert_eq!(seq.lookback_dead, [0; 3]);
        let seq = super::make_sequence_info(&req, 1, prefilling, false, true);
        assert_eq!(seq.lookback, [13, 11, 7]);
    }
}

#[test]
fn engram_lookback_tracks_prefill_chunks_and_decode() {
    let prompt: Vec<i64> = (100..117).collect();
    for chunks in [&[17][..], &[9, 8], &[5, 1, 11], &[1, 1, 15]] {
        let mut req = make_req(1, &prompt);
        let mut start = 0;
        for &chunk in chunks {
            req.processed_prompt_tokens = start;
            req.active_end = start + chunk;
            let seq = engram_sequence(&req, chunk, true);
            let expected = std::array::from_fn(|j| {
                start
                    .checked_sub(j + 1)
                    .map_or(-1, |position| 100 + i32::try_from(position).unwrap())
            });
            assert_eq!(seq.cached_token_count, start);
            assert_eq!(seq.lookback, expected, "chunks {chunks:?}, start {start}");
            assert_eq!(seq.lookback_dead, [0; 3]);
            assert_eq!(seq.active_tokens.as_slice(), &prompt[start..start + chunk]);
            start += chunk;
        }
        req.processed_prompt_tokens = prompt.len();
        req.append_sampled(200);
        let seq = engram_sequence(&req, 0, false);
        assert_eq!(seq.cached_token_count, 17);
        assert_eq!(seq.lookback, [116, 115, 114]);
        assert_eq!(seq.active_tokens.as_slice(), &[200]);
        req.append_sampled(201);
        let seq = engram_sequence(&req, 0, false);
        assert_eq!(seq.cached_token_count, 18);
        assert_eq!(seq.lookback, [200, 116, 115]);
        assert_eq!(seq.lookback_dead, [0; 3]);
    }
}

#[test]
fn engram_lookback_uses_each_mixed_rows_cache_boundary() {
    let mut prefill = make_req(1, &[31, 37, 41, 43, 47]);
    prefill.processed_prompt_tokens = 2;
    prefill.active_end = 4;
    let mut decode = make_req(2, &[53, 59, 61]);
    decode.processed_prompt_tokens = 3;
    decode.append_sampled(67);
    decode.append_sampled(71);
    let batch = ReadyBatch {
        sequences: smallvec![
            engram_sequence(&prefill, 2, true),
            engram_sequence(&decode, 0, false),
        ],
        ..ReadyBatch::default()
    };
    assert_eq!(batch.sequences[0].cached_token_count, 2);
    assert_eq!(batch.sequences[0].lookback, [37, 31, -1]);
    assert_eq!(batch.sequences[1].cached_token_count, 4);
    assert_eq!(batch.sequences[1].lookback, [67, 61, 59]);
}

#[test]
fn engram_lookback_keeps_dead_mask_after_image_chunk() {
    let mut req = image_req(1, &[7, 11, 13, 17, 19, 23], 1..4, 1, 3);
    req.processed_prompt_tokens = 4;
    req.active_end = 6;
    let seq = engram_sequence(&req, 2, true);
    assert!(seq.images.is_empty());
    assert_eq!(seq.lookback, [17, 13, 11]);
    assert_eq!(seq.lookback_dead, [1; 3]);
    req.processed_prompt_tokens = 6;
    req.append_sampled(29);
    let seq = engram_sequence(&req, 0, false);
    assert!(seq.images.is_empty());
    assert_eq!(seq.lookback, [23, 19, 17]);
    assert_eq!(seq.lookback_dead, [0, 0, 1]);
}

#[test]
fn engram_lookback_follows_replay_rewind_and_recompute_resume() {
    let prompt: Vec<i64> = (1000..1600).collect();
    let mut req = make_req(1, &prompt);
    let depth = 385;
    req.processed_prompt_tokens = depth - 128;
    req.active_end = depth;
    let seq = engram_sequence(&req, 128, true);
    assert_eq!(seq.cached_token_count, 257);
    assert_eq!(seq.lookback, [1256, 1255, 1254]);
    assert_eq!(seq.prefill_replay_token, Some(1256));

    let mut req = make_req(2, &[7, 11, 13]);
    req.generated_tokens.extend_from_slice(&[17, 19, 23]);
    req.recompute = true;
    req.processed_prompt_tokens = 0;
    req.active_end = 4;
    let seq = engram_sequence(&req, 4, true);
    assert_eq!(seq.lookback, [-1; 3]);
    assert_eq!(seq.active_tokens.as_slice(), &[7, 11, 13, 17]);
    req.processed_prompt_tokens = 4;
    req.active_end = 6;
    let seq = engram_sequence(&req, 2, true);
    assert_eq!(seq.cached_token_count, 4);
    assert_eq!(seq.lookback, [17, 13, 11]);
    assert_eq!(seq.prefill_replay_token, Some(17));
    assert_eq!(seq.active_tokens.as_slice(), &[19, 23]);
}

#[test]
fn engram_lookback_excludes_uncached_jumped_tokens() {
    let mut req = make_req(1, &[7, 11, 13]);
    req.processed_prompt_tokens = 3;
    req.append_sampled(17);
    req.append_sampled(19);
    req.append_jumped(23);
    req.append_jumped(29);
    let seq = engram_sequence(&req, 0, false);
    assert_eq!(seq.cached_token_count, 4);
    assert_eq!(seq.lookback, [17, 13, 11]);
    assert_eq!(seq.active_tokens.as_slice(), &[19, 23, 29]);
    req.append_sampled(31);
    let seq = engram_sequence(&req, 0, false);
    assert_eq!(seq.cached_token_count, 7);
    assert_eq!(seq.lookback, [29, 23, 19]);
    assert_eq!(seq.active_tokens.as_slice(), &[31]);
}

#[test]
fn make_sequence_info_advances_seed_by_logical_context_len() {
    // The effective per-step seed is `base_seed + prompt_len + generated_len`
    // (wrapping), and the other sampling fields are copied verbatim.
    let mut req = make_req(1, &[1, 2, 3]);
    req.sampling = engine_core::SamplerConfig {
        repetition_penalty: 1.0,
        temperature: 0.7,
        top_k: 20,
        top_p: 0.9,
        min_p: 0.0,
        seed: 1_000,
        thinking_temperature: None,
    };

    // Prefill: 3 prompt tokens, 0 generated → seed advances by 3.
    let seq = super::make_sequence_info(&req, 3, true, false, false);
    assert_eq!(seq.sampling.seed, 1_003);
    assert!((seq.sampling.temperature - 0.7).abs() < 1e-6);
    assert_eq!(seq.sampling.top_k, 20);
    assert!((seq.sampling.top_p - 0.9).abs() < 1e-6);

    // After two decode tokens the seed progresses further: 3 + 2 = 5.
    req.generated_tokens.extend_from_slice(&[7, 8]);
    let seq2 = super::make_sequence_info(&req, 0, false, false, false);
    assert_eq!(seq2.sampling.seed, 1_005);
}

/// A step blocks EOS while it samples one of the request's first
/// `min_new_tokens` generated tokens, whichever path builds its row.
#[test]
fn blocks_eos_covers_exactly_the_first_min_new_tokens() {
    let blocks = |req: &Request, prefilling: bool| {
        super::make_sequence_info(req, 3, prefilling, false, false).blocks_eos
    };
    let mut req = make_req(1, &[1, 2, 3]);
    req.min_new_tokens = 2;

    // First prefill: the whole prompt in one step samples token 0.
    assert!(blocks(&req, true), "first prefill");
    // A leading chunk samples nothing; its row still names token 0.
    req.active_end = 2;
    assert!(
        super::make_sequence_info(&req, 2, true, false, false).blocks_eos,
        "non-final chunk"
    );
    req.active_end = 0;

    // Decode samples token `generated`.
    req.generated_tokens.push(7);
    assert!(blocks(&req, false), "token 1");
    req.generated_tokens.push(8);
    assert!(!blocks(&req, false), "token 2 may be EOS");

    // Recompute preemption re-prefills prompt and generated tokens.
    req.generated_tokens.truncate(1);
    assert!(blocks(&req, true), "recompute, token 1");
    req.generated_tokens.push(8);
    assert!(!blocks(&req, true), "recompute, token 2");

    // No minimum blocks nothing.
    req.min_new_tokens = 0;
    req.generated_tokens.clear();
    assert!(!blocks(&req, true));
}

/// Under overlap a decode row is built before the previous token commits,
/// so the reserved seed offset, not the committed count, names its token.
#[test]
fn blocks_eos_follows_the_reserved_offset_under_overlap() {
    let mut req = make_req(1, &[1, 2, 3]);
    req.min_new_tokens = 2;
    // The joining decode samples token 1 while the prefill's token 0 is in
    // flight.
    assert!(super::make_joining_decode_sequence_info(&mut req, false).blocks_eos);
    // The chained decode after it samples token 2, still uncommitted.
    assert!(!super::make_decode_sequence_info_and_reserve_seed(&mut req, false).blocks_eos);

    let mut req = make_req(2, &[1, 2, 3]);
    req.min_new_tokens = 3;
    req.generated_tokens.push(7);
    // Token 1, then token 2 before token 1 commits.
    assert!(super::make_decode_sequence_info_and_reserve_seed(&mut req, false).blocks_eos);
    assert!(super::make_decode_sequence_info_and_reserve_seed(&mut req, false).blocks_eos);
    assert!(!super::make_decode_sequence_info_and_reserve_seed(&mut req, false).blocks_eos);
}

/// A landed disaggregated import joins decode with the prompt cached and no
/// generated token, so its first decode samples token 0.
#[test]
fn blocks_eos_on_the_first_decode_after_an_import() {
    let mut req = make_req(1, &[1, 2, 3]);
    req.min_new_tokens = 1;
    req.processed_prompt_tokens = 3;
    req.pending_prompt_tail = true;
    assert!(super::make_sequence_info(&req, 0, false, false, false).blocks_eos);
    req.generated_tokens.push(7);
    assert!(!super::make_sequence_info(&req, 0, false, false, false).blocks_eos);
}

/// A step inside the reasoning span samples at the thinking temperature, and
/// the step after the closing token at the request's temperature.
#[test]
fn make_sequence_info_uses_the_thinking_temperature_inside_reasoning() {
    let mut req = make_req(1, &[1, 2, 3]);
    req.sampling.temperature = 0.0;
    req.sampling.thinking_temperature = Some(0.6);
    req.reasoning_token_ids = Some([100, 101]);
    req.in_reasoning = true;
    req.processed_prompt_tokens = 3;
    req.append_sampled(7);
    let temperature = |req: &Request| {
        super::make_sequence_info(req, 0, false, false, false)
            .sampling
            .temperature
    };
    assert!((temperature(&req) - 0.6).abs() < 1e-6);
    req.append_sampled(101);
    assert!(temperature(&req).abs() < 1e-6);

    let mut req = make_req(2, &[1, 100, 2]);
    req.sampling.temperature = 0.8;
    req.sampling.thinking_temperature = Some(0.0);
    req.reasoning_token_ids = Some([100, 101]);
    req.replay_reasoning();
    req.processed_prompt_tokens = 3;
    req.append_sampled(7);
    assert!(temperature(&req).abs() < 1e-6);
}

/// Under overlap the step after the closing token is built before the closing
/// token commits, so it still samples at the thinking temperature. A joining
/// decode row takes its phase from the prompt.
#[test]
fn overlap_rows_take_the_phase_at_dispatch() {
    let mut req = make_req(1, &[1, 100, 2]);
    req.sampling.thinking_temperature = Some(0.6);
    req.reasoning_token_ids = Some([100, 101]);
    req.replay_reasoning();
    let joining = super::make_joining_decode_sequence_info(&mut req, false);
    assert!((joining.sampling.temperature - 0.6).abs() < 1e-6);

    req.processed_prompt_tokens = 3;
    req.append_sampled(7);
    let in_flight = super::make_decode_sequence_info_and_reserve_seed(&mut req, false);
    req.append_sampled(101);
    assert!((in_flight.sampling.temperature - 0.6).abs() < 1e-6);
    let next = super::make_decode_sequence_info_and_reserve_seed(&mut req, false);
    assert!(next.sampling.temperature.abs() < 1e-6);
}

/// A restart preemption drops the generated span and goes back to the phase
/// the prompt sets.
#[test]
fn restart_replays_the_reasoning_phase_from_the_prompt() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let temperature = |sched: &Scheduler| {
        let req = (sched.requests.get_seated_or_queued(RequestId(1))).expect("request");
        super::make_sequence_info(req, 0, false, false, false)
            .sampling
            .temperature
    };
    let mut req = make_req(1, &[1, 100, 2, 101, 3]);
    req.sampling.thinking_temperature = Some(0.6);
    req.reasoning_token_ids = Some([100, 101]);
    req.replay_reasoning();
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1);
    assert!(temperature(&sched).abs() < 1e-6);
    let b = sched.construct_batch().expect("decode batch");
    sched.advance(&run_result(b, &[100]));
    assert!((temperature(&sched) - 0.6).abs() < 1e-6);

    sched.requests.preempt(RequestId(1), PreemptMode::Restart);
    assert!(temperature(&sched).abs() < 1e-6);
}

#[test]
fn label_scoring_is_attached_only_to_the_step_that_ends_a_first_pass_prompt() {
    let carries = |req: &Request, token_count: usize, prefilling: bool| {
        super::make_sequence_info(req, token_count, prefilling, false, false)
            .label_scoring
            .is_some()
    };
    let mut req = make_req(1, &[1, 2, 3, 4, 5, 6]);
    req.label_scoring = Some(Arc::new(engine_core::LabelScoring::new(vec![9])));

    assert!(!carries(&req, 4, true), "a leading chunk");
    assert!(carries(&req, 6, true), "the whole prompt in one step");
    // A prefix hit leaves only the last token to compute.
    req.processed_prompt_tokens = 5;
    assert!(carries(&req, 1, true), "the prompt's last token");
    req.processed_prompt_tokens = 2;
    assert!(!carries(&req, 3, true), "a middle chunk");
    assert!(carries(&req, 4, true), "the closing chunk");

    // A restart preemption replays the prompt from scratch.
    req.processed_prompt_tokens = 0;
    assert!(carries(&req, 6, true), "a restarted prompt");

    // A recompute resume ends on a generated token, and decode rows end on
    // their own: neither is the prompt's last position.
    req.append_sampled(7);
    req.recompute = true;
    assert!(!carries(&req, 7, true), "a recompute resume");
    req.recompute = false;
    req.processed_prompt_tokens = 6;
    assert!(!carries(&req, 0, false), "a decode row");
}

#[test]
fn decode_dispatch_reserves_distinct_sampling_seed_before_retire() {
    let mut req = make_req(1, &[1, 2, 3]);
    req.generated_tokens.push(7);
    req.sampling = engine_core::SamplerConfig {
        repetition_penalty: 1.0,
        temperature: 0.7,
        top_k: 20,
        top_p: 0.9,
        min_p: 0.0,
        seed: 1_000,
        thinking_temperature: None,
    };

    let seq1 = super::make_decode_sequence_info_and_reserve_seed(&mut req, false);
    let seq2 = super::make_decode_sequence_info_and_reserve_seed(&mut req, false);

    assert_eq!(seq1.sampling.seed, 1_004);
    assert_eq!(seq2.sampling.seed, 1_005);
    assert_eq!(
        req.generated_tokens.len(),
        1,
        "dispatch reservation must not pretend tokens retired"
    );
}

/// Spec overlap builds each step before the previous one commits, so its
/// seed offsets lag sync's (4, 5, 7 here where sync takes 4, 7, 8) but
/// still strictly increase.
/// A verify step the executor ran synchronously although it was planned
/// for the async chain (`LaunchedBatch::mark_synchronous`) left no device
/// output to feed its rows from. Once the driver says so, the next
/// construct holds those rows for the commit instead of re-dispatching
/// them a step behind, which the executor would refuse and the engine
/// would exit on.
#[test]
fn a_verify_step_that_ran_synchronously_holds_its_rows_for_the_commit() {
    let mut config = spec_config(2);
    config.overlap_enabled = true;
    let mut sched = make_sched(config);
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);

    let step_n = sched.construct_batch().expect("verify step N");
    assert!(sched.feeds_rows_on_device(&step_n));
    sched.note_launch_ran_synchronously();
    assert!(
        sched.construct_batch().is_none(),
        "a row of a step that ran synchronously was re-dispatched while in flight"
    );
    sched.advance(&spec_result(&sched, run_result(step_n, &[50])));
    let next = sched.construct_batch().expect("the row after its commit");
    assert_eq!(re_dispatched(&next, &[RequestId(1)]), [RequestId(1)]);
}

#[test]
fn spec_overlap_seed_offsets_strictly_increase() {
    let mut config = spec_config(2);
    config.overlap_enabled = true;
    let mut sched = make_sched(config);
    sched.set_overlap_active(true);
    let mut req = make_req(1, &[1, 2, 3]);
    req.sampling.seed = 1_000;
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1);

    let commit = |sched: &mut Scheduler, batch: ReadyBatch, toks: &[i64]| {
        let result = spec_result(
            sched,
            ExecutionResult {
                sampled_tokens: smallvec![toks.iter().map(|&t| SampledToken::new(t)).collect()],
                batch,
                ..Default::default()
            },
        );
        sched.advance(&result);
    };
    let seed = |batch: &ReadyBatch| batch.sequences[0].sampling.seed - 1_000;

    let a = sched.construct_batch().expect("step A");
    let b = sched.construct_batch().expect("step B, fed from A");
    let mut seeds = vec![seed(&a), seed(&b)];
    commit(&mut sched, a, &[10, 11, 12]);
    let c = sched.construct_batch().expect("step C, fed from B");
    seeds.push(seed(&c));
    commit(&mut sched, b, &[20]);
    let d = sched.construct_batch().expect("step D, fed from C");
    seeds.push(seed(&d));
    commit(&mut sched, c, &[30, 31, 32]);

    assert_eq!(seeds, [4, 5, 7, 8]);
}

#[test]
fn make_sequence_info_seed_wraps_on_overflow() {
    let mut req = make_req(1, &[1, 2, 3]);
    req.generated_tokens.extend_from_slice(&[7, 8]); // logical context = 5
    req.sampling = engine_core::SamplerConfig {
        seed: u64::MAX,
        ..engine_core::SamplerConfig::default()
    };
    // u64::MAX + 5 wraps to 4.
    let seq = super::make_sequence_info(&req, 0, false, false, false);
    assert_eq!(seq.sampling.seed, 4);
}

fn run_result(batch: ReadyBatch, toks: &[i64]) -> ExecutionResult {
    ExecutionResult {
        sampled_tokens: toks
            .iter()
            .map(|&t| smallvec![SampledToken::new(t)])
            .collect(),
        batch,
        ..Default::default()
    }
}

/// One row's spec commit: `toks` are that row's accepted drafts plus
/// the bonus token — the one-row shape `advance` counts a row's
/// accepted count from (`sampled_tokens[i].len() - 1`).
fn commit_result(batch: ReadyBatch, toks: &[i64]) -> ExecutionResult {
    ExecutionResult {
        sampled_tokens: smallvec![toks.iter().map(|&t| SampledToken::new(t)).collect()],
        batch,
        ..Default::default()
    }
}

/// A latent-KV scheduler whose MLA prefill context is capped at `window`.
fn mla_budget_scheduler(window: usize, token_budget: usize) -> Scheduler {
    let mut m = model();
    m.page_size = 16;
    m.kv_cache_configs[0].arity = 1;
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    let cfg = Config {
        max_batch_size: 4,
        max_seq_len: window,
        ..Config::default()
    };
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_in_flight_batching: true,
        prefill_token_budget: token_budget,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = new_sched(cfg, m, kv, Some(policy));
    sched.config.max_batch_total_tokens = Some(window);
    sched
}

#[test]
fn mla_context_budget_drains_chunked_cohort_without_dropping_tokens() {
    let mut sched = mla_budget_scheduler(64, 32);
    let prompt: Vec<i64> = (1..=48).collect();
    for id in [1, 2] {
        let mut req = make_req(id, &prompt);
        req.max_new_tokens = 1;
        sched.enqueue(req);
    }
    let mut fed = [0; 2];
    let mut batches = 0;
    while let Some(batch) = sched.construct_batch() {
        let total: usize = batch
            .sequences
            .iter()
            .map(|seq| (seq.cached_token_count + seq.active_tokens.len()).div_ceil(16) * 16)
            .sum();
        if batch
            .sequences
            .iter()
            .any(|seq| seq.active_tokens.len() > 1)
        {
            assert!(total <= 64, "MLA prefill has {total} context rows");
        }
        for seq in &batch.sequences {
            fed[usize::try_from(seq.id.0 - 1).unwrap()] += seq.active_tokens.len();
        }
        let tokens = vec![99; batch.sequences.len()];
        sched.advance(&run_result(batch, &tokens));
        batches += 1;
        assert!(batches <= 6, "context deferral must make progress");
    }
    assert_eq!(fed, [48, 48]);
    assert!(sched.poll_result(RequestId(1)).is_some());
    assert!(sched.poll_result(RequestId(2)).is_some());
}

#[test]
fn mla_continuation_near_context_limit_keeps_its_cached_prefix() {
    let mut sched = mla_budget_scheduler(64, 61);
    let mut req = make_req(1, &[10; 64]);
    req.max_new_tokens = 1;
    sched.enqueue(req);
    let first = sched.construct_batch().unwrap();
    assert_eq!(first.sequences[0].active_tokens.len(), 61);
    sched.advance(&run_result(first, &[99]));
    let final_chunk = sched.construct_batch().unwrap();
    assert_eq!(final_chunk.sequences[0].cached_token_count, 61);
    assert_eq!(final_chunk.sequences[0].active_tokens.len(), 3);
    sched.advance(&run_result(final_chunk, &[99]));
    assert!(sched.poll_result(RequestId(1)).is_some());
}

/// Every first claim recomputes the bounds from its own hit, which is what
/// a re-claim after preemption runs.
#[test]
fn a_reclaim_recomputes_the_replay_bounds() {
    let mut req = make_req(1, &[10; 512]);
    for (hit, window, expected) in [
        (384, Some(128), (256, 256, 384)),
        (128, Some(128), (0, 0, 128)),
        (0, Some(128), (0, 0, 0)),
        (256, None, (256, 0, 0)),
    ] {
        super::rewind_to_replay_floor(&mut req, hit, window);
        assert_eq!(
            (
                req.processed_prompt_tokens,
                req.swa_begin,
                req.global_write_floor
            ),
            expected
        );
        let prefill = super::make_sequence_info(&req, 1, true, false, false);
        assert_eq!(prefill.swa_begin, i32::try_from(expected.1).unwrap());
        assert_eq!(
            prefill.global_write_floor,
            i32::try_from(expected.2).unwrap()
        );
        let decode = super::make_sequence_info(&req, 1, false, false, false);
        assert_eq!((decode.swa_begin, decode.global_write_floor), (0, 0));
    }
}

/// A window short of `max_seq_len` rounded up to a page would defer a
/// widened row forever, so the scheduler asserts against it.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "must hold max_seq_len rounded up to a page")]
fn mla_widened_decode_past_a_non_aligned_window_is_an_invariant_violation() {
    let sched = mla_budget_scheduler(18, 32);
    let state = engine_core::SchedulingState {
        active_decode_requests: smallvec![engine_core::RequestView {
            id: RequestId(1),
            cached_token_count: 16,
            decode_token_count: 2,
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut decision = engine_core::SchedulingDecision {
        decode_requests: smallvec![RequestId(1)],
        ..Default::default()
    };
    sched.bound_mla_context(&state, &mut decision);
}

/// A mixed step charges its decode rows' page-aligned context before its
/// prompt rows, and a decode-only step is not capped.
#[test]
fn mla_mixed_step_charges_its_decode_rows() {
    let mut sched = mla_budget_scheduler(96, 64);
    sched.enqueue(make_req(1, &[10; 48]));
    let first = sched.construct_batch().unwrap();
    sched.advance(&run_result(first, &[99]));

    // 48+1 rounds to 64, which leaves 32 for the 32-token prompt.
    sched.enqueue(make_req(2, &[20; 32]));
    let mixed = sched.construct_batch().unwrap();
    assert_eq!(mixed.sequences.len(), 2);
    assert!(mixed.sequences.iter().any(|seq| seq.is_prefilling));
    sched.advance(&run_result(mixed, &[99, 99]));

    // 64 + 48 of decode context leave the prompt no room, and the decode
    // rows run past the cap.
    sched.enqueue(make_req(3, &[30; 16]));
    let decode = sched.construct_batch().unwrap();
    let ids: Vec<_> = decode.sequences.iter().map(|seq| seq.id).collect();
    assert_eq!(ids, [RequestId(1), RequestId(2)]);
}

/// A widened tail stays widened until it runs, so an earlier width-one
/// row that fills the window every step would otherwise starve it.
#[test]
fn mla_widened_decode_is_not_starved_by_an_earlier_regular_row() {
    let mut sched = mla_budget_scheduler(64, 64);
    sched.enqueue(make_req(1, &[10; 46]));
    sched.enqueue(make_req(2, &[20; 14]));
    let prefill = sched.construct_batch().unwrap();
    assert_eq!(prefill.sequences.len(), 2);
    sched.advance(&run_result(prefill, &[99, 99]));

    // 46+1 rounds to 48 and 14+3 to 32: together past the 64 window.
    sched
        .requests
        .get_mut(RequestId(2))
        .map(|req| {
            req.append_jumped(7);
            req.append_jumped(8);
        })
        .unwrap();
    let widened = sched.construct_batch().unwrap();
    let ids: Vec<_> = widened.sequences.iter().map(|seq| seq.id).collect();
    assert_eq!(ids, [RequestId(2)], "the widened row must get its turn");
    assert_eq!(widened.sequences[0].active_tokens.len(), 3);
    sched.advance(&run_result(widened, &[99]));

    let next = sched.construct_batch().unwrap();
    assert!(
        next.sequences.iter().any(|seq| seq.id == RequestId(1)),
        "the deferred regular row runs once the widened row has"
    );
}

#[test]
fn mla_context_admission_keeps_decode_live_while_new_requests_arrive() {
    let mut sched = mla_budget_scheduler(64, 64);
    sched.enqueue(make_req(1, &[10; 48]));
    let first = sched.construct_batch().unwrap();
    sched.advance(&run_result(first, &[99]));
    for id in 2..=5 {
        sched.enqueue(make_req(id, &[20; 32]));
        let mut decoded = false;
        for _ in 0..2 {
            let batch = sched.construct_batch().unwrap();
            decoded |= batch.sequences.iter().any(|seq| seq.id == RequestId(1));
            let tokens = vec![99; batch.sequences.len()];
            sched.advance(&run_result(batch, &tokens));
        }
        assert!(
            decoded,
            "continuous prefill arrivals must not starve a decoding row"
        );
    }
}

/// Under overlap, a long prompt's chunks and a decoding row share steps,
/// counting the row's in-flight tokens.
#[test]
fn mla_overlap_keeps_decode_live_during_chunked_prefill() {
    let mut sched = mla_budget_scheduler(256, 16);
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[10; 48]));
    let first = sched.construct_batch().unwrap();
    sched.advance(&run_result(first, &[99]));
    sched.enqueue(make_req(2, &[20; 160]));

    // Drive like `run_overlap`: construct before retiring the previous
    // launch, retire before a prefill launch, and drain on `None`.
    let retire = |sched: &mut Scheduler, batch: ReadyBatch| {
        let tokens = vec![99; batch.sequences.len()];
        sched.advance(&run_result(batch, &tokens));
    };
    let mut prev: Option<ReadyBatch> = None;
    let (mut prefill_batches, mut decode_batches) = (0, 0);
    for _ in 0..64 {
        let Some(batch) = sched.construct_batch() else {
            retire(
                &mut sched,
                prev.take().expect("request 2 is still prefilling"),
            );
            continue;
        };
        let is_prefill = batch.sequences.iter().any(|seq| seq.is_prefilling);
        if is_prefill && let Some(p) = prev.take() {
            retire(&mut sched, p);
        }
        if is_prefill {
            prefill_batches += 1;
        }
        if batch.sequences.iter().any(|seq| seq.id == RequestId(1)) {
            decode_batches += 1;
        }
        if let Some(p) = prev.replace(batch) {
            retire(&mut sched, p);
        }
        if prefill_batches == 10 {
            break;
        }
    }
    assert_eq!(prefill_batches, 10, "160 tokens in 16-token chunks");
    assert!(
        decode_batches >= prefill_batches - 1,
        "decode ran in {decode_batches} batches across {prefill_batches} prefill chunks"
    );
}

#[test]
fn mla_overlap_context_budget_does_not_bump_committed_page_boundaries() {
    let mut sched = mla_budget_scheduler(96, 96);
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[10; 60]));
    sched.enqueue(make_req(2, &[20; 28]));
    let prefill = sched.construct_batch().unwrap();
    assert_eq!(prefill.sequences.len(), 2);
    sched.advance(&run_result(prefill, &[99, 99]));

    let decode = sched.construct_batch().unwrap();
    assert_eq!(decode.sequences.len(), 2);
    sched.advance(&run_result(decode, &[99, 99]));
    assert!(sched.requests.states().all(|s| s.inflight_decodes == 0));
    assert!(
        sched.step_feed().is_none(),
        "nothing is in flight after the commit, so no row chains"
    );

    // Simulate jumped output after the completed decode. Feeding each
    // uncached tail ends exactly on a page: 61+3 and 29+3, totaling 96.
    for id in [RequestId(1), RequestId(2)] {
        sched
            .requests
            .get_mut(id)
            .map(|req| {
                req.append_jumped(7);
                req.append_jumped(8);
            })
            .unwrap();
    }
    let widened = sched.construct_batch().unwrap();
    assert_eq!(
        widened.sequences.len(),
        2,
        "a committed allow-set must not turn 64+32 context tokens into 80+48"
    );
    assert_eq!(widened.sequences[0].cached_token_count, 61);
    assert_eq!(widened.sequences[1].cached_token_count, 29);
    assert!(
        widened
            .sequences
            .iter()
            .all(|seq| seq.active_tokens.len() == 3)
    );
    let aligned: usize = widened
        .sequences
        .iter()
        .map(|seq| (seq.cached_token_count + seq.active_tokens.len()).div_ceil(16) * 16)
        .sum();
    assert_eq!(aligned, 96);
}

fn termination_counts(sched: &Scheduler) -> (u64, u64, u64) {
    let t = sched.terminations();
    (
        t.count(StreamTerminationReason::Backpressure),
        t.count(StreamTerminationReason::Closed),
        t.count(StreamTerminationReason::Cancelled),
    )
}

fn make_sched(cfg: Config) -> Scheduler {
    let m = model();
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    new_sched(cfg, m, kv, None)
}

/// The test model with the M-RoPE position input declared, so
/// `decoder_position_ids_active` holds — the Qwen3.5-shaped scheduler.
fn make_mrope_sched(cfg: Config) -> Scheduler {
    let mut m = model();
    m.input_slots
        .extra_inputs
        .push(engine_core::ExtraInputSpec {
            name: "decoder_position_ids",
            kind: engine_core::ExtraInputKind::DecoderPositionIds,
        });
    assert!(m.decoder_position_ids_active());
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    new_sched(cfg, m, kv, None)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "test runs are tiny"
)]
fn image_req(id: u64, prompt: &[i64], run: std::ops::Range<usize>, h: u32, w: u32) -> Request {
    let mut req = make_req(id, prompt);
    req.images.push(engine_core::RequestImage {
        content_key: 1,
        image_token_indices: run.clone().map(|i| i as i32).collect(),
        num_tokens: run.len() as u32,
        source: engine_core::EmbeddingSource::HostBytes(Arc::from(Vec::new().into_boxed_slice())),
        grid: engine_core::request::MediaGrid::Image { h, w },
        positions: None,
    });
    req.media_content_keys.push(1);
    req
}

/// End-to-end M-RoPE flow through admission + `prepare_batch_inputs`: the
/// prefill batch carries the grid-compressed `[3, n]` positions, and the
/// following decode batch continues flat at `index + rope_delta`.
#[test]
fn mrope_batches_carry_grid_positions_then_flat_decode_continuation() {
    let mut sched = make_mrope_sched(Config {
        max_batch_size: 4,
        max_seq_len: 256,
        ..Config::default()
    });
    // 8-token prompt with a 2x2-merged image at [2, 6).
    sched.enqueue(image_req(1, &[9, 9, 5, 5, 5, 5, 9, 9], 2..6, 2, 2));

    let batch = sched.construct_batch().expect("prefill batch");
    assert_eq!(
        batch.decoder_position_ids,
        vec![
            0, 1, 2, 2, 2, 2, 4, 5, // temporal
            0, 1, 2, 2, 3, 3, 4, 5, // height
            0, 1, 2, 3, 2, 3, 4, 5, // width
        ],
    );
    let result = run_result(batch, &[42]);
    sched.advance(&result);

    // Decode: logical index 8 continues at 8 + rope_delta (= -2) = 6.
    let decode = sched.construct_batch().expect("decode batch");
    assert!(decode.is_decode());
    assert_eq!(decode.decoder_position_ids, vec![6, 6, 6]);
}

/// A text-only request on the M-RoPE model gets flat positions — the
/// values the graph computed implicitly before the explicit input.
#[test]
fn mrope_text_only_request_gets_flat_positions() {
    let mut sched = make_mrope_sched(Config {
        max_batch_size: 4,
        max_seq_len: 256,
        ..Config::default()
    });
    sched.enqueue(make_req(1, &[1, 2, 3]));
    let batch = sched.construct_batch().expect("prefill batch");
    assert_eq!(batch.decoder_position_ids, vec![0, 1, 2, 0, 1, 2, 0, 1, 2]);
}

/// Models without the position input keep the field empty — their batches
/// are byte-identical to before this input existed.
#[test]
fn non_mrope_model_batches_carry_no_positions() {
    let mut sched = make_sched(Config {
        max_batch_size: 4,
        max_seq_len: 256,
        ..Config::default()
    });
    sched.enqueue(image_req(1, &[9, 9, 5, 5, 5, 5, 9, 9], 2..6, 2, 2));
    let batch = sched.construct_batch().expect("prefill batch");
    assert!(batch.decoder_position_ids.is_empty());
}

/// A video frame on an M-RoPE model is a typed per-request rejection at
/// admission — never a silently mis-positioned still.
#[test]
fn mrope_rejects_video_frames_at_admission() {
    let mut sched = make_mrope_sched(Config {
        max_batch_size: 4,
        max_seq_len: 256,
        ..Config::default()
    });
    let mut req = image_req(1, &[9, 9, 5, 5, 5, 5, 9, 9], 2..6, 2, 2);
    req.images[0].grid = engine_core::request::MediaGrid::VideoFrame;
    let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(
        req.id,
    ));
    req.stream = Some(Arc::clone(&stream));
    sched.enqueue(req);

    assert!(
        sched.construct_batch().is_none(),
        "the sole request must be failed, leaving nothing to batch",
    );
    assert!(
        matches!(
            stream.error(),
            Some(StreamError::EmbeddingPullUnsupported(msg)) if msg.contains("video")
        ),
        "typed rejection naming the video frame: {:?}",
        stream.error(),
    );
}

/// An item's graph positions, which need not be a grid's, are what every
/// prefill chunk reads, and a recompute preemption replays the prompt at
/// the positions it had; decode continues at `index + rope_delta`.
#[test]
fn mrope_graph_positions_hold_across_chunks_and_a_preemption_resume() {
    let mut m = model();
    m.input_slots
        .extra_inputs
        .push(engine_core::ExtraInputSpec {
            name: "decoder_position_ids",
            kind: engine_core::ExtraInputKind::DecoderPositionIds,
        });
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 4,
        ..DefaultSchedulingConfig::default()
    });
    let cfg = Config {
        max_batch_size: 4,
        max_seq_len: 256,
        enable_prefix_caching: false,
        ..Config::default()
    };
    let mut sched = new_sched(cfg, m, kv, Some(policy));
    let mut req = image_req(1, &[9, 9, 5, 5, 9, 9, 9, 9], 2..4, 1, 2);
    req.images[0].positions = Some(Arc::from([engine_core::mrope::RunPositions::new(
        vec![0, 1, 3, 3, 1, 0],
        5,
    )]));
    sched.enqueue(req);
    // The run sits at 2 plus its offsets and moves the text at 4 to 2 + 5.
    let want = |i: usize| -> [i64; 3] {
        let i = i64::try_from(i).expect("tiny");
        match i {
            0 | 1 => [i; 3],
            2 => [2, 5, 3],
            3 => [3, 5, 2],
            _ => [i + 3; 3],
        }
    };
    // Steps until a decode, checking every column; returns the chunks.
    let run_to_decode = |sched: &mut Scheduler| {
        let mut chunks = 0;
        loop {
            let batch = sched.construct_batch().expect("a batch");
            let ids = &batch.decoder_position_ids;
            let n = ids.len() / 3;
            let start = batch.sequences[0].cached_token_count;
            for j in 0..n {
                let got = [ids[j], ids[n + j], ids[2 * n + j]];
                assert_eq!(got, want(start + j), "token {}", start + j);
            }
            let decode = batch.is_decode();
            advance_one_token(sched, batch);
            if decode {
                return chunks;
            }
            chunks += 1;
        }
    };
    assert!(run_to_decode(&mut sched) > 1, "the prefill is chunked");
    sched.preempt_for_test(RequestId(1));
    assert!(run_to_decode(&mut sched) > 1, "the resume is chunked");
}

/// A grid/run mismatch (engine drift past ingest's checks) also fails the
/// request rather than producing positions.
/// An M-RoPE scheduler under overlap with chunked prefill: 32-token
/// chunks, prompt continuations requeued behind their chunk in flight.
fn mrope_overlap_sched() -> Scheduler {
    let mut m = model();
    m.page_size = 16;
    m.input_slots
        .extra_inputs
        .push(engine_core::ExtraInputSpec {
            name: "decoder_position_ids",
            kind: engine_core::ExtraInputKind::DecoderPositionIds,
        });
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 32,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = new_sched(overlap_config(), m, kv, Some(policy));
    sched.set_overlap_active(true);
    sched
}

/// Under overlap an image prompt on an M-RoPE model joins its first
/// decode at the position the synchronous decode takes (`index +
/// rope_delta`), and a text prompt's requeued chunk continues its flat
/// positions from where its chunk in flight ends.
#[test]
fn mrope_rows_join_and_requeue_at_their_synchronous_positions() {
    let mut sched = mrope_overlap_sched();
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    sched.enqueue(image_req(2, &[9, 9, 5, 5, 5, 5, 9, 9], 2..6, 2, 2));
    let prefill = sched.construct_batch().expect("the image prompt");
    let decode = sched.construct_batch().expect("the decode behind it");
    assert_eq!(batch_ids(&decode), [1, 2], "the image row joins");
    let row = row_of(&decode, 2);
    let n = decode.batch_size();
    let positions: Vec<i64> = (0..3)
        .map(|axis| decode.decoder_position_ids[axis * n + row])
        .collect();
    assert_eq!(positions, [6, 6, 6], "8 + rope_delta (-2) on every axis");
    sched.advance(&result_for(prefill, 2, &[42]));
    sched.advance(&result_for(decode, 2, &[43]));

    let prompt = prompt_of(80);
    sched.enqueue(make_req(3, &prompt));
    let first = sched.construct_batch().expect("the first chunk");
    let chunk = prompt_row(&first).2.len();
    let second = sched.construct_batch().expect("the next chunk, requeued");
    let (id, cached, tokens) = prompt_row(&second);
    assert_eq!((id, cached), (3, chunk), "decode rows share the budget");
    let start: usize = second
        .sequences
        .iter()
        .take_while(|s| s.id != RequestId(3))
        .map(|s| s.active_tokens.len())
        .sum();
    let total: usize = second.sequences.iter().map(|s| s.active_tokens.len()).sum();
    for axis in 0..3 {
        let got = &second.decoder_position_ids[axis * total + start..][..tokens.len()];
        let from = i64::try_from(chunk).unwrap();
        let want: Vec<i64> = (from..from + i64::try_from(tokens.len()).unwrap()).collect();
        assert_eq!(got, want.as_slice(), "axis {axis}");
    }
}

#[test]
fn mrope_rejects_a_run_grid_mismatch_at_admission() {
    let mut sched = make_mrope_sched(Config {
        max_batch_size: 4,
        max_seq_len: 256,
        ..Config::default()
    });
    // Run of 4 placeholders but a 3x2 grid.
    let mut req = image_req(1, &[9, 9, 5, 5, 5, 5, 9, 9], 2..6, 3, 2);
    let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(
        req.id,
    ));
    req.stream = Some(Arc::clone(&stream));
    sched.enqueue(req);
    assert!(sched.construct_batch().is_none());
    assert!(
        matches!(stream.error(), Some(StreamError::ExecutionFailed(_))),
        "{:?}",
        stream.error(),
    );
}

/// Advance a request through prefill so it is in decode state.
fn advance_to_decode(sched: &mut Scheduler, _id: u64) {
    let batch = sched.construct_batch().expect("prefill batch");
    advance_one_token(sched, batch);
}

/// `result` as a spec forward returns it: on a spec config, `k` next
/// drafts for every row, unless the test supplied its own.
pub(in crate::scheduler) fn spec_result(
    sched: &Scheduler,
    mut result: ExecutionResult,
) -> ExecutionResult {
    if sched.config.speculation.enabled && result.spec_next_draft_tokens.is_none() {
        let k = sched.config.speculation.k;
        result.spec_next_draft_tokens = Some(
            result
                .batch
                .sequences
                .iter()
                .map(|_| (7..).take(k).collect())
                .collect(),
        );
    }
    result
}

// ---- Tests -----------------------------------------------------------------

/// Regression for the overlap first-decode divergence (DISTINF-138/139) and
/// eng-gate / DISTINF-145. The optimistic `cached_token_count += 1` is valid
/// ONLY for a request that is GENUINELY still in flight (a prior decode step
/// wrote a KV position the host has not committed via `advance()` yet). It
/// must be gated on `in_flight`, NOT on the stale `prev_batch_ids` allow-set:
/// once a step is committed via `advance()`, the request is no longer in
/// flight, so the next batch must NOT be bumped. Bumping a committed request
/// over-counts `cache_lengths` by 1 and the forward attends to an unwritten
/// KV position — the bug that made the first decode after a (committed)
/// prefill diverge from the greedy baseline. The bump for a genuinely-in-
/// flight request is exercised by the GPU greedy-parity benchmark (the unit
/// harness can't construct a second batch while the first is still in flight).
#[test]
fn overlap_no_cache_bump_after_committed_step() {
    fn second_decode_cache_len(active: bool) -> usize {
        let mut sched = make_sched(overlap_config());
        sched.set_overlap_active(active);
        sched.enqueue(make_req(1, &[1, 2, 3]));
        advance_to_decode(&mut sched, 1);
        let b1 = sched.construct_batch().expect("decode batch 1");
        // advance() commits b1 → the request is no longer in flight.
        sched.advance(&run_result(b1, &[42]));
        let b2 = sched.construct_batch().expect("decode batch 2");
        b2.sequences[0].cached_token_count
    }

    assert_eq!(
        second_decode_cache_len(true),
        second_decode_cache_len(false),
        "a committed (advanced) request is not in flight, so no optimistic \
             +1 bump may apply regardless of overlap_active — the bump is gated \
             on genuine in_flight, not stale prev_batch_ids (DISTINF-138 \
             first-decode divergence fix)"
    );
}

/// A scheduler under overlap whose request 1 (64-token budget) and request 2
/// (2-token budget) are decoding, both with failable client streams, and a
/// handle on its pool.
fn overlap_pair_in_decode(
    max_seq_len: usize,
    prompt: &[i64],
) -> (
    Scheduler,
    Arc<UnifiedKvCache>,
    Arc<AsyncTokenStream>,
    Arc<AsyncTokenStream>,
) {
    let m = model();
    let cfg = Config {
        max_batch_size: 4,
        max_seq_len,
        overlap_enabled: true,
        ..Config::default()
    };
    let kv = Arc::new(UnifiedKvCache::for_scheduler_test(&cfg, &m, 64));
    let mut sched = Scheduler::new(cfg, &m, kv.clone(), None);
    sched.set_overlap_active(true);
    let long = Arc::new(AsyncTokenStream::new(RequestId(1)));
    let short = Arc::new(AsyncTokenStream::new(RequestId(2)));
    sched.enqueue(Request {
        stream: Some(Arc::clone(&long)),
        ..make_req(1, prompt)
    });
    sched.enqueue(Request {
        stream: Some(Arc::clone(&short)),
        max_new_tokens: 2,
        ..make_req(2, prompt)
    });
    advance_to_decode(&mut sched, 1);
    (sched, kv, long, short)
}

/// Batch N-1 and its overlap re-dispatch N, both carrying requests 1 and 2.
/// `advance(N-1)` then clears both from `in_flight` while N still owes them a
/// step: request 1 keeps an outstanding count of one and request 2 finishes.
/// Returns N's rows and batch id.
fn launch_redispatch_and_commit_previous(sched: &mut Scheduler) -> (Vec<RequestId>, u64) {
    let previous = sched.construct_batch().expect("decode batch N-1");
    let failed = sched.construct_batch().expect("overlap re-dispatch N");
    let failed_ids = row_ids(&failed);
    assert_eq!(failed_ids, [RequestId(1), RequestId(2)]);
    sched.advance(&run_result(previous, &[7, 7]));
    assert!(!sched.in_flight.contains_key(&RequestId(1)));
    assert_eq!(
        sched
            .requests
            .state(RequestId(1))
            .map(|s| s.inflight_decodes),
        Some(1)
    );
    (failed_ids, failed.batch_id)
}

fn row_ids(batch: &ReadyBatch) -> Vec<RequestId> {
    batch.sequences.iter().map(|s| s.id).collect()
}

/// Every page request `ids` hold on replica 0, which a step that runs them
/// reads.
fn active_pages(kv: &UnifiedKvCache, ids: &[u64]) -> Vec<(PoolLeaf, LittleId)> {
    kv.with_engine(0, |e| {
        ids.iter()
            .flat_map(|&id| pool_testing::active_pages(e, ReqId(id)))
            .map(|(leaf, _, page)| (leaf, page))
            .collect()
    })
}

/// The pages of `pages` a request or lease no longer holds: free, or
/// cached and evictable, so an allocation may hand them out.
fn unheld(kv: &UnifiedKvCache, pages: &[(PoolLeaf, LittleId)]) -> Vec<(PoolLeaf, LittleId)> {
    kv.with_engine(0, |e| {
        pages
            .iter()
            .copied()
            .filter(|&(leaf, page)| !pool_testing::is_active(e, leaf, page))
            .collect()
    })
}

/// DISTINF-768: N's retire fails after N+1 re-dispatched its rows and
/// launched. Failing the rows must retire N's step, not N+1's: N+1 still
/// reads their pages, so they stay leased until it retires, and the next
/// construct, finding N+1 in flight, flushes none of them.
#[test]
fn a_failed_retire_leaves_the_redispatch_in_flight_and_its_pages_leased() {
    let (mut sched, kv, long, short) = overlap_pair_in_decode(256, &[1, 2, 3]);
    let n = sched.construct_batch().expect("decode batch N");
    let next = sched.construct_batch().expect("overlap re-dispatch N+1");
    assert_eq!(batch_ids(&next), [1, 2]);
    let read = active_pages(&kv, &[1, 2]);
    assert!(!read.is_empty());

    sched.fail_retire(&row_ids(&n), n.batch_id, "retire failed");

    for stream in [&long, &short] {
        assert!(
            matches!(stream.error(), Some(StreamError::ExecutionFailed(_))),
            "{:?}",
            stream.error(),
        );
    }
    assert_eq!(unheld(&kv, &read), [], "freed while N+1 reads them");
    assert_eq!(sched.unified.leases.len(), 2, "both rows' pages are leased");
    assert_eq!(
        sched.unified.flight_forwards(),
        [next.batch_id],
        "N+1 is still in flight"
    );
    assert!(sched.construct_batch().is_none(), "nothing left to run");
    assert_eq!(
        unheld(&kv, &read),
        [],
        "the next construct's idle flush freed them while N+1 reads them"
    );

    sched.advance(&run_result(next, &[7, 7]));
    assert!(sched.unified.leases.is_empty());
    assert_eq!(unheld(&kv, &read), read, "N+1 retired: the pages are free");
}

/// DISTINF-755: a row whose step was lost must fail even when an earlier
/// `advance` already cleared it from `in_flight`. Escaping kept the lost
/// step's outstanding count, so every later step fed the row one position
/// ahead and streamed the wrong tokens with no error.
#[test]
fn a_failed_retire_fails_rows_a_previous_advance_cleared() {
    let (mut sched, kv, long, short) = overlap_pair_in_decode(256, &[1, 2, 3]);
    let (failed_ids, failed) = launch_redispatch_and_commit_previous(&mut sched);
    assert!(
        short.is_done() && short.error().is_none(),
        "request 2 finished"
    );
    let read = active_pages(&kv, &[1]);

    // The next construct is a prefill, so the driver drains N before it.
    sched.enqueue(make_req(3, &[4, 5, 6]));
    let prefill = sched.construct_batch().expect("prefill batch");
    assert_eq!(batch_ids(&prefill), [3]);
    sched.fail_retire(&failed_ids, failed, "retire failed");

    assert!(
        matches!(long.error(), Some(StreamError::ExecutionFailed(_))),
        "a row whose step was lost must fail, not keep decoding one position \
             ahead: {:?}",
        long.error(),
    );
    assert!(long.is_done());
    assert!(
        short.error().is_none(),
        "a row that already finished is not failed a second time",
    );
    assert!(
        sched
            .requests
            .state(RequestId(1))
            .is_none_or(|s| s.inflight_decodes == 0)
    );

    sched.advance(&run_result(prefill, &[7]));
    assert_eq!(
        unheld(&kv, &read),
        read,
        "the failed row's pages return to the pool"
    );
    let next = sched.construct_batch().expect("request 3 decodes");
    assert_eq!(
        batch_ids(&next),
        [3],
        "the failed row must not be scheduled again"
    );
}

/// Spec rows carry no outstanding count (their cache bump is device-side),
/// so the count cannot be what marks a spec row of a lost batch as ours.
#[test]
fn a_failed_retire_fails_spec_rows_a_previous_advance_cleared() {
    let mut sched = make_sched(Config {
        overlap_enabled: true,
        ..spec_config(2)
    });
    sched.set_overlap_active(true);
    let stream = Arc::new(AsyncTokenStream::new(RequestId(1)));
    sched.enqueue(Request {
        stream: Some(Arc::clone(&stream)),
        ..make_req(1, &[1, 2, 3])
    });
    let prefill = sched.construct_batch().expect("prefill batch");
    sched.advance(&ExecutionResult {
        sampled_tokens: smallvec![smallvec![SampledToken::new(99)]],
        batch: prefill,
        request_errors: Vec::new(),
        spec_next_draft_tokens: Some(smallvec![smallvec![10_i64, 11]]),
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        step_timing: None,
    });

    let previous = sched.construct_batch().expect("verify N-1");
    let failed = sched.construct_batch().expect("verify re-dispatch N");
    assert!(previous.spec_draft_tokens.is_some() && failed.spec_draft_tokens.is_some());
    assert_eq!(batch_ids(&failed), [1]);
    sched.advance(&ExecutionResult {
        sampled_tokens: smallvec![smallvec![SampledToken::new(10), SampledToken::new(5)]],
        batch: previous,
        request_errors: Vec::new(),
        spec_next_draft_tokens: Some(smallvec![smallvec![12_i64, 13]]),
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        step_timing: None,
    });
    assert!(!sched.in_flight.contains_key(&RequestId(1)));
    assert!(
        sched
            .requests
            .state(RequestId(1))
            .is_none_or(|s| s.inflight_decodes == 0)
    );

    sched.enqueue(make_req(2, &[4, 5, 6]));
    let next = sched.construct_batch().expect("prefill batch");
    assert_eq!(batch_ids(&next), [2]);
    sched.fail_retire(&[RequestId(1)], failed.batch_id, "retire failed");

    assert!(
        matches!(stream.error(), Some(StreamError::ExecutionFailed(_))),
        "{:?}",
        stream.error(),
    );
}

/// An extend-OOM victim preempted out of the lost batch went back to the
/// prefill queue to rebuild from its committed tokens, which the lost step
/// never touched. It must recompute, not fail with the batch's live rows.
#[test]
fn a_failed_retire_leaves_a_preempted_victim_to_recompute() {
    let mut m = model();
    m.page_size = 16;
    let cfg = Config {
        max_batch_size: 64,
        max_seq_len: 256,
        overlap_enabled: true,
        ..Config::default()
    };
    let kv = Arc::new(UnifiedKvCache::for_scheduler_test(&cfg, &m, 0));
    let mut sched = Scheduler::new(cfg, &m, kv.clone(), None);
    sched.set_overlap_active(true);
    // Row 2's prompt ends two tokens short of a page boundary, so it needs
    // a second page at N+1 and nowhere sooner; rows 1 and 3 have slack.
    for (id, prompt) in [(1, 3), (2, 14), (3, 3)] {
        sched.enqueue(make_req(id, &vec![7; prompt]));
    }
    advance_to_decode(&mut sched, 1);
    let n_minus_1 = sched.construct_batch().expect("decode N-1");
    let n = sched.construct_batch().expect("decode N re-dispatches N-1");
    assert_eq!(batch_ids(&n), [1, 2, 3]);
    sched.advance(&run_result(n_minus_1, &[100, 100, 100]));
    exhaust(&kv);
    let _next = sched.construct_batch().expect("row 1 still decodes");
    assert_eq!(
        sched
            .requests
            .state(RequestId(3))
            .map(|s| s.extend_oom_victim_preempts),
        Some(1)
    );

    sched.fail_retire(&row_ids(&n), n.batch_id, "retire failed");

    assert!(
        sched.requests.get_queued(RequestId(3)).is_some(),
        "the victim must stay queued to recompute",
    );
    assert!(
        sched.requests.get(RequestId(1)).is_none(),
        "a live row of the lost batch fails",
    );
}

/// Hold every free page of replica 0 for requests the scheduler does not
/// know, so the next grow that needs a page runs out.
fn exhaust(kv: &UnifiedKvCache) {
    let page = kv.with_engine(0, |e| e.plan().page_size);
    let mut hog = 1_u64 << 40;
    for pages in [8, 1] {
        loop {
            let tokens =
                engine_kv::pool::testing::family_prompt(hog, 0, hog, pages * page as usize);
            let admitted = kv.with_engine(0, |e| {
                let adm = engine_kv::pool::Admit {
                    id: ReqId(hog),
                    tokens: &tokens,
                    media: &[],
                    through: u32::try_from(tokens.len()).expect("hog length"),
                    presence: None,
                    peer: None,
                };
                e.try_admit(&adm, AdmitCtx::default()).is_ok()
            });
            hog += 1;
            if !admitted {
                break;
            }
        }
    }
}

/// The escaped row's stale count is not just a shifted stream: next to
/// `max_seq_len` it feeds a position past the last one the lookup table can
/// address. No row of any later batch may reach that far.
#[test]
fn a_failed_retire_never_lets_a_row_feed_past_max_seq_len() {
    const MAX_SEQ_LEN: usize = 256;
    // After prefill a row holds `MAX_SEQ_LEN - 2` tokens, so it survives
    // `advance(N-1)` one token short of capacity.
    let prompt = vec![1; MAX_SEQ_LEN - 3];
    let (mut sched, _kv, long, _short) = overlap_pair_in_decode(MAX_SEQ_LEN, &prompt);
    let (failed_ids, failed) = launch_redispatch_and_commit_previous(&mut sched);
    sched.enqueue(make_req(3, &[4, 5, 6]));
    let prefill = sched.construct_batch().expect("prefill batch");
    sched.fail_retire(&failed_ids, failed, "retire failed");
    sched.advance(&run_result(prefill, &[7]));

    // Keep pipelining like the driver: re-dispatch before each commit.
    let mut previous: Option<ReadyBatch> = None;
    for _ in 0..4 {
        let Some(batch) = sched.construct_batch() else {
            break;
        };
        for seq in batch.sequences.iter().filter(|s| !s.is_prefilling) {
            assert!(
                seq.cached_token_count + seq.active_tokens.len() <= MAX_SEQ_LEN,
                "request {} feeds position {} of a {MAX_SEQ_LEN}-token window",
                seq.id.0,
                seq.cached_token_count,
            );
        }
        if let Some(p) = previous.replace(batch) {
            let tokens = vec![7; p.sequences.len()];
            sched.advance(&run_result(p, &tokens));
        }
    }
    assert!(matches!(
        long.error(),
        Some(StreamError::ExecutionFailed(_))
    ));
}

/// The CPU argmax used to report an unusable row as token 0, which then
/// streamed to the length cap.
#[test]
fn an_unstreamable_row_terminates_the_request() {
    for (bad, expected) in [
        (-1, "no usable token"),
        (
            i64::try_from(model().vocab_size).unwrap(),
            "outside vocabulary",
        ),
    ] {
        let mut sched = make_sched(Config {
            max_batch_size: 4,
            max_seq_len: 256,
            ..Config::default()
        });
        let (req, stream) = streaming_req(1, &[1, 2, 3], 8);
        sched.enqueue(req);
        let batch = sched.construct_batch().expect("prefill batch");
        sched.advance(&run_result(batch, &[bad]));

        assert_eq!(
            sched
                .terminations()
                .count(StreamTerminationReason::Numerical),
            1,
            "token {bad} must terminate the request"
        );
        let Some(StreamError::NumericalError(msg)) = stream.error() else {
            panic!("token {bad} must fail the stream as a numerical error");
        };
        assert!(
            msg.contains(expected),
            "token {bad}: message {msg:?} must name its cause ({expected})"
        );
        assert!(
            stream.drain_all().is_empty(),
            "token {bad} must never be streamed"
        );
        assert!(
            sched.construct_batch().is_none(),
            "terminated request must not be schedulable again"
        );
    }
}

#[test]
fn last_vocab_token_is_not_a_numerical_failure() {
    let mut sched = make_sched(Config {
        max_batch_size: 4,
        max_seq_len: 256,
        ..Config::default()
    });
    sched.enqueue(make_req(1, &[1, 2, 3]));
    let batch = sched.construct_batch().expect("prefill batch");
    let last = i64::try_from(model().vocab_size).unwrap() - 1;
    sched.advance(&run_result(batch, &[last]));
    assert_eq!(
        sched
            .terminations()
            .count(StreamTerminationReason::Numerical),
        0
    );
}

/// `batch_id` is minted once per successfully constructed
/// batch, starting at 1 (0 stays reserved for `ReadyBatch::default()`'s
/// unassigned value) and strictly increasing across a scheduler's
/// lifetime — the profiling/tracing join key is only useful if it never
/// repeats or resets mid-run.
#[test]
fn batch_id_is_monotonic_starting_at_one() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    sched.enqueue(make_req(1, &[1, 2, 3]));
    let b1 = sched.construct_batch().expect("prefill batch 1");
    assert_eq!(b1.batch_id, 1);

    sched.advance(&run_result(b1, &[42]));
    sched.enqueue(make_req(2, &[4, 5, 6]));
    let b2 = sched.construct_batch().expect("batch 2");
    assert_eq!(
        b2.batch_id, 2,
        "batch_id must increase, never repeat or reset"
    );
}

/// A row re-dispatched behind its own step stages its length counting
/// the token in flight, and its KV extent reaches past it.
#[test]
fn a_row_behind_its_own_step_counts_the_token_in_flight() {
    let mut sched = make_sched(overlap_config());
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let first = sched.construct_batch().expect("the first decode");
    assert_eq!(first.sequences[row_of(&first, 1)].cached_token_count, 3);
    let next = sched
        .construct_batch()
        .expect("the step behind the first one");
    let seq = &next.sequences[row_of(&next, 1)];
    assert_eq!(
        (seq.cached_token_count, seq.active_tokens.as_slice()),
        (4, [99].as_slice()),
    );
    assert_eq!(
        sched.unified_row_extent(seq, 1),
        (5, 5, 3),
        "the extent covers the token in flight and the placeholder",
    );
}

/// Under plain overlap the next decode runs behind an in-flight prefill
/// instead of waiting for its commit, and seats the prefill's row at the
/// prompt's end, fed a placeholder the device feed overwrites. Without
/// overlap, and on a spec engine, the decode waits.
#[test]
fn plain_overlap_decodes_behind_an_in_flight_prefill() {
    let mut spec = spec_config(2);
    spec.overlap_enabled = true;
    for (config, overlap, decodes_behind) in [
        (overlap_config(), true, true),
        (overlap_config(), false, false),
        (spec, true, false),
    ] {
        let mut sched = make_sched(config);
        sched.set_overlap_active(overlap);
        sched.set_step_overlap(StepOverlap::Off);
        sched.enqueue(make_req(1, &[1, 2, 3]));
        advance_to_decode(&mut sched, 1);
        sched.enqueue(make_req(2, &[4, 5, 6]));
        let prefill = sched.construct_batch().expect("the prefill");
        assert_eq!(batch_ids(&prefill), [2]);
        assert!(prefill.is_prefill());

        let next = sched.construct_batch();
        if decodes_behind {
            let decode = next.expect("the decode behind the in-flight prefill");
            assert_eq!(batch_ids(&decode), [1, 2]);
            assert!(decode.is_decode());
            let joined = &decode.sequences[row_of(&decode, 2)];
            assert_eq!(joined.cached_token_count, 3, "starts at the prompt's end");
            assert_eq!(joined.active_tokens.as_slice(), [6]);
        } else {
            assert!(
                next.is_none(),
                "decode waits for the prefill (overlap {overlap})"
            );
        }
    }
}

/// A spec verify step launches behind an in-flight context step only when
/// the executor launches context steps asynchronously and its verify steps
/// overlap too, as a captured engine's do; the context
/// step's row stays out. It waits behind a synchronous context step, on an
/// engine that overlaps context steps only (an uncaptured adapter on the
/// shared path), and on a loop that does
/// not overlap. Overlapping context steps only implies they are
/// asynchronous.
#[test]
fn spec_decode_launches_behind_only_an_async_context_step() {
    let async_context = StepOverlap::Spec {
        context_steps: ContextStepMode::Async,
        mixed_batches: false,
        grammar_mask_gate: false,
    };
    for (overlap, step_overlap, launches_behind) in [
        (true, async_context, true),
        (true, spec_overlap(false, false), false),
        (true, StepOverlap::ContextStepsOnly, false),
        (false, async_context, false),
    ] {
        let case = format!("overlap {overlap}, {step_overlap:?}");
        let mut config = spec_config(2);
        config.overlap_enabled = overlap;
        let mut sched = make_sched(config);
        sched.set_overlap_active(overlap);
        sched.set_step_overlap(step_overlap);
        sched.enqueue(make_req(1, &[1, 2, 3]));
        advance_to_decode(&mut sched, 1);
        sched.enqueue(make_req(2, &[4, 5, 6]));
        let context = sched.construct_batch().expect("the context step");
        assert_eq!(batch_ids(&context), [2], "{case}");
        assert_eq!(context.spec_plan, SpecStepPlan::Context, "{case}");

        let next = sched.construct_batch();
        if launches_behind {
            let verify = next.expect("the verify step behind the context step");
            assert_eq!(batch_ids(&verify), [1], "{case}");
            assert!(
                matches!(verify.spec_plan, SpecStepPlan::Verify { k: 2 }),
                "{case}: {:?}",
                verify.spec_plan
            );
        } else {
            assert!(next.is_none(), "{case}: decode waits for the context step");
        }
    }
}

/// A spec engine whose executor feeds a verify step from the context step
/// in flight seats the row that step finishes in the verify step behind
/// it, at its prompt's end, as plain overlap does. Without that feed the
/// row waits.
/// Once the context step commits, the row rides the next verify step at
/// the same length: the feed adds what the verify step in flight commits.
#[test]
fn a_spec_verify_step_seats_the_row_a_context_step_finishes() {
    for feeds in [true, false] {
        let m = model();
        let kv = Arc::new(FakeKV::new(256, m.page_size));
        let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
            prefill_token_budget: 64,
            ring_prefill_width: 0,
            ..DefaultSchedulingConfig::default()
        });
        let mut config = spec_config(2);
        config.max_seq_len = 1024;
        config.enable_prefix_caching = false;
        config.overlap_enabled = true;
        let mut sched = new_sched(config, m, kv, Some(policy));
        sched.set_overlap_active(true);
        sched.set_step_overlap(StepOverlap::Spec {
            context_steps: if feeds {
                ContextStepMode::FeedsVerify
            } else {
                ContextStepMode::Async
            },
            mixed_batches: false,
            grammar_mask_gate: false,
        });
        sched.enqueue(make_req(1, &[1, 2, 3]));
        advance_to_decode(&mut sched, 1);
        sched.enqueue(make_req(2, &[4, 5, 6]));
        let context = sched.construct_batch().expect("the context step");
        assert_eq!(batch_ids(&context), [2]);
        assert_eq!(context.spec_plan, SpecStepPlan::Context);

        let verify = sched
            .construct_batch()
            .expect("the verify step behind the context step");
        assert!(matches!(verify.spec_plan, SpecStepPlan::Verify { k: 2 }));
        if !feeds {
            assert_eq!(batch_ids(&verify), [1], "the context step's row waits");
            continue;
        }
        assert_eq!(batch_ids(&verify), [1, 2]);
        let joined = &verify.sequences[row_of(&verify, 2)];
        assert!(!joined.is_prefilling);
        assert_eq!(joined.cached_token_count, 3, "starts at the prompt's end");
        assert_eq!(joined.active_tokens.as_slice(), [6]);

        sched.advance(&spec_result(&sched, result_for(context, 2, &[40])));
        let next = sched
            .construct_batch()
            .expect("the rows continue behind the verify step");
        assert_eq!(batch_ids(&next), [1, 2]);
        assert_eq!(
            next.sequences[row_of(&next, 2)].cached_token_count,
            3,
            "the prompt; the feed adds what the verify step in flight commits",
        );
    }
}

/// A row that joined the decode behind its prefill commits the prefill's
/// token, then the decode's, and its next step continues from both.
#[test]
fn a_joined_row_commits_its_prefill_token_then_its_decode_token() {
    let mut sched = make_sched(overlap_config());
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    sched.enqueue(make_req(2, &[4, 5, 6]));
    let prefill = sched.construct_batch().expect("the prefill");
    let decode = sched.construct_batch().expect("the decode behind it");
    assert_eq!(batch_ids(&decode), [1, 2]);

    sched.advance(&result_for(prefill, 2, &[40]));
    let next = sched
        .construct_batch()
        .expect("the rows continue behind the decode");
    assert_eq!(batch_ids(&next), [1, 2]);
    assert_eq!(
        next.sequences[row_of(&next, 2)].cached_token_count,
        4,
        "the prompt, the committed first token, and the decode in flight",
    );
    sched.advance(&result_for(decode, 2, &[41]));
    let generated = sched
        .requests
        .get(RequestId(2))
        .map(|req| req.generated_tokens.to_vec())
        .expect("the request is active");
    assert_eq!(generated, [40, 41]);
}

/// A joined row whose prefill token ends it (here an end-of-sequence
/// token) finishes at the prefill's commit; the decode in flight for it is
/// dropped at its own commit, and the other rows carry on.
#[test]
fn a_joined_row_that_ends_on_its_first_token_drops_its_decode() {
    let mut sched = make_sched(overlap_config());
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let mut one = make_req(2, &[4, 5, 6]);
    one.eos_token_ids = smallvec![40];
    sched.enqueue(one);
    let prefill = sched.construct_batch().expect("the prefill");
    let decode = sched.construct_batch().expect("the decode behind it");
    assert_eq!(batch_ids(&decode), [1, 2]);

    sched.advance(&result_for(prefill, 2, &[40]));
    assert!(
        sched.requests.get(RequestId(2)).is_none(),
        "the request finished on its first token",
    );
    sched.advance(&result_for(decode, 1, &[50]));
    let next = sched.construct_batch().expect("request 1 decodes on");
    assert_eq!(batch_ids(&next), [1]);
}

/// Under gated masks a grammar prompt joins the decode behind its prefill;
/// that decode's mask is published from the matcher the prefill's token
/// advanced. Without them the row waits for the prefill's commit.
#[test]
fn a_grammar_prompt_joins_its_first_decode_under_late_masks() {
    for late in [false, true] {
        let mut sched = make_sched(overlap_config());
        sched.set_overlap_active(true);
        sched.set_step_overlap(StepOverlap::Plain {
            grammar_mask_gate: late,
        });
        sched.enqueue(make_req(1, &[1, 2, 3]));
        advance_to_decode(&mut sched, 1);
        sched.enqueue(make_req(2, &[4, 5, 6]));
        sched
            .grammar_constraints
            .insert(RequestId(2), seq_constraint(&[40, 41, 42]));
        let prefill = sched.construct_batch().expect("the prefill");
        let row = row_of(&prefill, 2);
        let mask = if late {
            // Nothing is in flight: the masks publish right after launch.
            let gate = Arc::clone(prefill.grammar_mask_gate.as_ref().expect("gated"));
            assert_eq!(sched.publish_grammar_masks(), Some(true));
            gate.take(Duration::ZERO).expect("published")[row][0].clone()
        } else {
            prefill.sequences[row].token_mask.clone()
        };
        let mask = mask.expect("the prompt's mask");
        assert!(mask_allows(&mask, 40) && !mask_allows(&mask, 41));
        let decode = sched.construct_batch().expect("the decode behind it");
        if !late {
            assert_eq!(batch_ids(&decode), [1], "the grammar row waits");
            continue;
        }
        assert_eq!(batch_ids(&decode), [1, 2]);
        let masks = Arc::clone(decode.grammar_mask_gate.as_ref().expect("gated masks"));
        sched.advance(&result_for(prefill, 2, &[40]));
        assert_eq!(sched.publish_grammar_masks(), Some(true));
        let published = masks.take(Duration::ZERO).expect("published");
        let row = published[row_of(&decode, 2)][0]
            .as_ref()
            .expect("the joined row is masked");
        assert!(mask_allows(row, 41) && !mask_allows(row, 40));
        sched.advance(&result_for(decode, 2, &[41]));
        assert_eq!(generated(&sched, 2), [40, 41]);
    }
}

/// On an engram-lookback decoder a prompt joins the decode behind its
/// prefill, carrying the lookback window the synchronous decode reads
/// after the prefill's commit: the prompt's last tokens.
#[test]
fn a_lookback_prompt_joins_with_the_synchronous_window() {
    let mut overlapped = make_sched(overlap_config());
    overlapped.decoder.lookback = true;
    overlapped.set_overlap_active(true);
    overlapped.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut overlapped, 1);
    overlapped.enqueue(make_req(2, &[4, 5, 6, 7]));
    let _prefill = overlapped.construct_batch().expect("the prefill");
    let decode = overlapped.construct_batch().expect("the decode behind it");
    assert_eq!(batch_ids(&decode), [1, 2], "the lookback row joins");
    let joined = &decode.sequences[row_of(&decode, 2)];

    let mut synchronous = make_sched(Config::default());
    synchronous.decoder.lookback = true;
    synchronous.enqueue(make_req(2, &[4, 5, 6, 7]));
    let sync_prefill = synchronous.construct_batch().expect("the prefill");
    synchronous.advance(&result_for(sync_prefill, 2, &[40]));
    let sync_decode = synchronous.construct_batch().expect("the decode");
    let expected = &sync_decode.sequences[0];
    assert_eq!(joined.cached_token_count, expected.cached_token_count);
    assert_eq!(joined.lookback, expected.lookback);
    assert_eq!(joined.lookback, [7, 6, 5]);
    assert_eq!(joined.lookback_dead, expected.lookback_dead);
}

#[test]
fn overlap_reincludes_in_flight_decode_row_with_bump() {
    let mut sched = make_sched(overlap_config());
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);

    // Batch N: the request was just committed (advanced), so it is NOT in
    // flight at this construct → no bump. After construct it is in flight and
    // recorded in the allow-set.
    let b_n = sched.construct_batch().expect("decode batch N");
    let c0 = b_n.sequences[0].cached_token_count;

    // Batch N+1 WITHOUT advancing N: the allow-set must re-include the
    // in-flight row, and the genuine in-flight bump applies.
    let b_n1 = sched
        .construct_batch()
        .expect("overlap allow-set must re-include the in-flight decode row");
    assert_eq!(b_n1.sequences.len(), 1);
    assert_eq!(b_n1.sequences[0].id, RequestId(1));
    assert_eq!(
        b_n1.sequences[0].cached_token_count,
        c0 + 1,
        "a genuinely in-flight plain-decode row gets the optimistic +1 bump"
    );
}

/// A grammar-carrying row drains rather than re-dispatching under overlap:
/// its matcher advances at commit, so the next step's mask would be walked
/// from a matcher the in-flight step has not been fed to. Per-row, so a
/// grammar-free co-resident keeps overlapping.
#[test]
fn a_grammar_row_drains_instead_of_overlapping() {
    for (tag, grammar, expect_second) in [("grammar", true, false), ("plain", false, true)] {
        let mut config = spec_config(3);
        config.overlap_enabled = true;
        let mut sched = make_sched(config);
        sched.set_overlap_active(true);
        sched.set_step_overlap(StepOverlap::Off);
        if grammar {
            let mut constraint = enforcing();
            // Suspended too: the flip to Enforcing can happen in flight.
            constraint.state = GateState::Suspended;
            sched.grammar_constraints.insert(RequestId(1), constraint);
        }
        sched.enqueue(make_req(1, &[1, 2, 3]));
        advance_to_decode(&mut sched, 1);

        let _first = sched.construct_batch().expect("decode batch N");
        assert_eq!(
            sched.construct_batch().is_some(),
            expect_second,
            "tag {tag}"
        );
    }
}

/// Negative control for the allow-set: with overlap inactive, an in-flight
/// decode row is NOT re-included, so no second batch is constructible while
/// the first is still in flight (the pre-allow-set / drain-path behavior).
#[test]
fn no_reinclude_in_flight_decode_row_without_overlap() {
    let mut sched = make_sched(overlap_config());
    sched.set_overlap_active(false);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let _b_n = sched.construct_batch().expect("decode batch N");
    assert!(
        sched.construct_batch().is_none(),
        "without the overlap allow-set the in-flight row is filtered out, so \
             no batch is constructible until N is retired/advanced"
    );
}

/// Depth-1 contract tripwire (Cursor slice-1 review): re-dispatch
/// via the allow-set must be followed by a commit before the next one, so a
/// row never carries more than one un-committed in-flight step (the cache
/// bump / `update_cache_lengths` device add assume exactly one). A third
/// `construct_batch` without an intervening `advance()` re-dispatches the
/// same row twice and must trip the debug assert. (`Engine::run`'s overlap
/// branch is depth-1 by construction; this guards a misuse by any direct
/// caller.)
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "overlap depth-1 contract")]
fn overlap_reincludes_twice_without_advance_trips_guard() {
    let mut sched = make_sched(overlap_config());
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let _b_n = sched.construct_batch().expect("decode batch N"); // no re-dispatch
    let _b_n1 = sched.construct_batch().expect("re-dispatch N+1"); // arms tripwire
    // No advance(): a second consecutive re-dispatch violates depth-1.
    let _b_n2 = sched.construct_batch();
}

/// Spec-row bump suppression: under overlap, a spec decode row's
/// cache bump is owned by the `update_cache_lengths` device helper (variable
/// `num_accepted + 1`), so the scheduler must NOT also apply the fixed +1 it
/// applies to plain decode. The re-included in-flight spec row therefore
/// keeps the host-actual cache count (the helper bridges the in-flight step
/// on-device). Convention B, confirmed by review + the loop's order:
/// construct is actual-through-N-2, the helper adds N-1's `num_accepted + 1`.
#[test]
fn overlap_spec_decode_row_not_bumped() {
    let mut sched = make_sched(spec_config(2));
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);

    let b_n = sched.construct_batch().expect("spec decode batch N");
    assert!(b_n.is_decode(), "expected a decode-only spec batch");
    let c0 = b_n.sequences[0].cached_token_count;

    let b_n1 = sched
        .construct_batch()
        .expect("allow-set re-includes the in-flight spec decode row");
    assert_eq!(b_n1.sequences[0].id, RequestId(1));
    assert_eq!(
        b_n1.sequences[0].cached_token_count, c0,
        "a spec decode in-flight row is NOT +1 bumped — update_cache_lengths \
             owns its variable (num_accepted + 1) device cache add"
    );
}

/// Rows of `batch` whose previous step is still in flight, given the ids
/// that step carried.
fn re_dispatched(batch: &ReadyBatch, in_flight: &[RequestId]) -> Vec<RequestId> {
    batch
        .sequences
        .iter()
        .map(|seq| seq.id)
        .filter(|id| in_flight.contains(id))
        .collect()
}

/// Rows on the spec chain must not be re-dispatched into a batch that has
/// meanwhile become a context step, here because spec was turned off
/// while their step was in flight. The scheduler left those rows
/// unbumped for the device helper, which a context step never runs.
#[test]
fn spec_overlap_never_re_dispatches_a_spec_row_into_a_context_step() {
    let mut config = spec_config(2);
    config.overlap_enabled = true;
    let mut sched = make_sched(config);
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);

    let step_n = sched.construct_batch().expect("spec decode batch N");
    assert!(sched.spec_decode_eligible(&step_n));
    sched.force_spec_off_for_test();

    if let Some(next) = sched.construct_batch() {
        assert!(
            sched.spec_decode_eligible(&next) || re_dispatched(&next, &[RequestId(1)]).is_empty(),
            "a context-step N+1 re-dispatched the in-flight spec row",
        );
    }
}

/// The same once the pipeline is running: `advance(N)` takes the row out
/// of `in_flight` while its step `N + 1` still runs, and a context step
/// must not carry it then either. The executor would refuse the launch,
/// and the engine would exit.
#[test]
fn spec_overlap_never_re_dispatches_a_running_spec_row_into_a_context_step() {
    let mut config = spec_config(2);
    config.overlap_enabled = true;
    let mut sched = make_sched(config);
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);

    let step_n = sched.construct_batch().expect("spec decode batch N");
    let step_n1 = sched.construct_batch().expect("spec decode batch N + 1");
    assert_eq!(re_dispatched(&step_n1, &[RequestId(1)]), [RequestId(1)]);
    sched.advance(&spec_result(&sched, run_result(step_n, &[50])));
    sched.force_spec_off_for_test();

    assert!(
        sched.construct_batch().is_none(),
        "a context step must not carry the spec row while its step N + 1 runs",
    );
    // The loop retires that step, and the row seats afresh.
    sched.advance(&spec_result(&sched, run_result(step_n1, &[51])));
    let next = sched.construct_batch().expect("the row's context step");
    assert_eq!(next.spec_plan, SpecStepPlan::Context);
    assert_eq!(batch_ids(&next), [1]);
}

/// Only a verify batch rides the spec overlap chain. A context step runs
/// synchronously and leaves no device output to feed its rows from, so a
/// decode row it carried waits for its commit instead of being
/// re-dispatched into the verify step that follows.
#[test]
fn spec_overlap_never_re_dispatches_a_context_step_row() {
    let mut config = spec_config(2);
    config.overlap_enabled = true;
    let mut sched = make_sched(config);
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);

    sched.force_spec_off_for_test();
    let step_n = sched.construct_batch().expect("decode batch N");
    assert_eq!(step_n.spec_plan, SpecStepPlan::Context);
    // Row 1 alone would verify now, if it were selectable.
    sched.spec_off_for_test = false;
    assert!(
        sched.construct_batch().is_none(),
        "the context step's decode row was re-dispatched while in flight"
    );
}

/// EOS-overrun discard (DISTINF-139): under overlap, `launch(N+1)` includes
/// a request whose `advance(N)` then terminates it (EOS / max tokens). The
/// overrun token from batch N+1 must be discarded gracefully — `advance`
/// must not panic on the now-removed request.
#[test]
fn overlap_advance_discards_overrun_token_for_terminated_request() {
    let mut sched = make_sched(overlap_config());
    sched.set_overlap_active(true);
    // max_new_tokens = 2: prefill emits 1, the first decode emits the 2nd
    // (== max) and terminates the request.
    let mut req = make_req(1, &[1, 2, 3]);
    req.max_new_tokens = 2;
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1); // generated = 1

    // One launched decode batch for request 1; clone it as the in-flight
    // step-N+1 batch (overlap launches N+1 before retiring N, so both
    // reference request 1).
    let b_n = sched.construct_batch().expect("decode batch N");
    let b_n1 = b_n.clone();
    assert_eq!(b_n.sequences[0].id, RequestId(1));

    // Retire N: commits the 2nd token (== max_new_tokens) → request 1 ends
    // and is removed from the request manager.
    sched.advance(&run_result(b_n, &[50]));
    // Retire N+1: request 1 is gone; the overrun token must be discarded,
    // not panic. (Without the fix this hits `.expect("request not found")`.)
    sched.advance(&run_result(b_n1, &[51]));
}

/// Under spec overlap, a row that the verify step in flight is certain to
/// end sits out the step launched behind it, which would verify a request
/// that has ended. The step commits at least one token, so that is a row
/// with one token of budget left. A row with 2 to `k + 1` left may run on,
/// so it rides the chain and never waits a step for the hold.
#[test]
fn spec_overlap_holds_out_only_a_row_its_verify_step_in_flight_ends() {
    let mut config = spec_config(2);
    config.overlap_enabled = true;
    let mut sched = make_sched(config);
    sched.set_overlap_active(true);
    // Prefill emits 1 token each, which leaves 1, 2 and 3 (`k + 1`) tokens
    // of budget.
    for (id, max_new_tokens) in [(1, 2), (2, 3), (3, 4)] {
        let mut req = make_req(id, &[1, 2, 3]);
        req.max_new_tokens = max_new_tokens;
        sched.enqueue(req);
    }
    advance_to_decode(&mut sched, 1);

    let step_n = sched.construct_batch().expect("spec verify step N");
    assert_eq!(step_n.spec_plan, SpecStepPlan::Verify { k: 2 });
    assert_eq!(batch_ids(&step_n), [1, 2, 3]);
    let step_n1 = sched.construct_batch().expect("spec verify step N + 1");
    assert_eq!(step_n1.spec_plan, SpecStepPlan::Verify { k: 2 });
    assert_eq!(
        batch_ids(&step_n1),
        [2, 3],
        "step N ends request 1, so only requests 2 and 3 ride behind it"
    );

    // Step N accepts no draft: it ends request 1 and leaves requests 2 and
    // 3 with 1 and 2 tokens of budget.
    sched.advance(&spec_result(&sched, run_result(step_n, &[50, 60, 70])));
    assert_eq!(sched.requests.active_request_count(), 2);
    let step_n2 = sched.construct_batch().expect("spec verify step N + 2");
    assert_eq!(step_n2.spec_plan, SpecStepPlan::Verify { k: 2 });
    assert_eq!(
        batch_ids(&step_n2),
        [3],
        "step N + 1 ends request 2, so only request 3 rides behind it"
    );
}

/// Under spec overlap, the step launched behind a request's final step
/// verifies drafts for a request that has already ended. Its tokens are
/// discarded, and acceptance must not count them: sync spec never runs
/// that step, so counting it inflated overlap's reported acceptance.
#[test]
fn spec_overlap_acceptance_skips_the_step_past_a_requests_end() {
    let mut config = spec_config(2);
    config.overlap_enabled = true;
    let mut sched = make_sched(config);
    sched.set_overlap_active(true);
    // Prefill emits 1 token; step N commits 2 more and reaches the budget.
    let mut req = make_req(1, &[1, 2, 3]);
    req.max_new_tokens = 3;
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1);

    let step_n = sched.construct_batch().expect("spec verify step N");
    assert!(step_n.spec_draft_tokens.is_some());
    let step_n1 = sched
        .construct_batch()
        .expect("overlap re-dispatches the in-flight spec row");
    assert!(step_n1.spec_draft_tokens.is_some());

    let result = |batch, toks: &[i64]| {
        spec_result(
            &sched,
            ExecutionResult {
                sampled_tokens: smallvec![toks.iter().map(|&t| SampledToken::new(t)).collect()],
                batch,
                ..Default::default()
            },
        )
    };
    let (n, n1) = (result(step_n, &[50, 51]), result(step_n1, &[60, 61, 62]));
    sched.advance(&n);
    assert!(
        sched.requests.get_mut(RequestId(1)).is_none(),
        "step N ended it"
    );
    sched.advance(&n1);

    assert_eq!(
        sched.spec_acceptance(),
        super::SpecAcceptanceCounters {
            samples: 1,
            rows: 1,
            accepted_drafts: 1,
        },
        "only step N committed tokens for a live request"
    );
}

/// Regression for eng-n5n: restart preemption clears `generated_tokens`
/// and the request regenerates from the prompt, but the caller's stream
/// already holds the pre-preempt tokens. The `streamed_count` gate must
/// suppress the regenerated prefix so the stream never re-emits a token
/// and never exceeds `max_new_tokens`. Before the fix, a request preempted
/// after streaming N tokens emitted N + `max_new_tokens` tokens.
#[test]
fn preempt_does_not_restream_regenerated_prefix() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let stream = Arc::new(
        engine_core::async_token_stream::AsyncTokenStream::with_capacity(RequestId(1), 64),
    );
    let mut req = make_req(1, &[1, 2, 3]);
    req.max_new_tokens = 5;
    req.stream = Some(Arc::clone(&stream));
    sched.enqueue(req);

    // Prefill emits the 1st token, two decodes add two more → 3 streamed.
    advance_to_decode(&mut sched, 1);
    for _ in 0..2 {
        let b = sched.construct_batch().expect("decode batch");
        sched.advance(&run_result(b, &[99]));
    }

    // Restart clears generated_tokens but keeps streamed_count at 3, so the
    // regenerated prefix arrives as duplicates the gate must suppress.
    sched.requests.preempt(RequestId(1), PreemptMode::Restart);

    // Regenerate to termination. The first 3 regenerated tokens are
    // duplicates of what the stream already holds and must be suppressed;
    // streaming resumes at token 4 and stops at max_new_tokens.
    for _ in 0..20 {
        match sched.construct_batch() {
            Some(b) => sched.advance(&run_result(b, &[99])),
            None => break,
        }
    }

    let streamed = stream.drain_all();
    assert_eq!(
        streamed.len(),
        5,
        "stream must hold exactly max_new_tokens (5), not 3 + 5; got {streamed:?}"
    );
    // DISTINF-198: a streaming request delivers through its stream and
    // retains no pollable result (the stream, asserted above, is the
    // authoritative output; the generated-side cap is covered by the
    // polling tests that submit `stream: None`).
    assert!(
        sched.poll_result(RequestId(1)).is_none(),
        "streaming request must not retain a pollable result"
    );
}

// ---- Cancellation (DISTINF-199) --------------------------------

fn streaming_req(id: u64, prompt: &[i64], max_new: usize) -> (Request, Arc<AsyncTokenStream>) {
    let stream = Arc::new(
        engine_core::async_token_stream::AsyncTokenStream::with_capacity(RequestId(id), 64),
    );
    let mut req = make_req(id, prompt);
    req.max_new_tokens = max_new;
    req.stream = Some(Arc::clone(&stream));
    (req, stream)
}

#[test]
fn cancel_queued_prefill_request_frees_and_fails_stream() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let free0 = sched.free_kv_pages();
    let (req, stream) = streaming_req(1, &[1, 2, 3], 8);
    sched.enqueue(req);
    // Cancel while still queued (not yet activated / no KV claimed).
    sched.request_manager().enqueue_cancel(RequestId(1));
    // construct_batch drains incoming then processes the cancellation.
    assert!(
        sched.construct_batch().is_none(),
        "the sole request was cancelled → no batch"
    );
    assert!(stream.is_done());
    assert_eq!(stream.error(), Some(&StreamError::Cancelled));
    assert_eq!(sched.active_request_count(), 0);
    assert_eq!(sched.free_kv_pages(), free0, "no KV leaked");
    assert!(!sched.has_work());
}

#[test]
fn cancel_reaches_a_request_still_in_the_incoming_queue() {
    // Every other cancellation test enters through `construct_batch`, which
    // drains the incoming queue first and never reaches this state.
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let free0 = sched.free_kv_pages();
    let (req, stream) = streaming_req(1, &[1, 2, 3], 8);
    sched.enqueue(req);
    sched.request_manager().enqueue_cancel(RequestId(1));

    sched.process_cancellations();

    assert_eq!(
        stream.error(),
        Some(&StreamError::Cancelled),
        "the cancel must not be lost to drain ordering"
    );
    assert!(
        !sched.has_work(),
        "the cancelled request must not be queued"
    );
    assert!(sched.construct_batch().is_none(), "no forward is owed");
    assert_eq!(sched.free_kv_pages(), free0, "no KV leaked");
}

#[test]
fn capture_reconcile_runs_after_the_construct_drains_submissions() {
    // A traced request arms the capture before it is enqueued. One that
    // lands just before the construct, from another thread, must already be
    // drained when the capture reconciles, or its batch span is emitted
    // while the capture is still stopped and its kernels export as an
    // orphan batch.
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let mgr = sched.request_manager();
    let still_incoming = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&still_incoming);
    sched.set_capture_reconcile(move || {
        let pending = mgr.remove_from_incoming(RequestId(1)).is_some();
        seen.lock().unwrap().push(pending);
    });
    let (req, _stream) = streaming_req(1, &[1, 2, 3], 8);
    sched.request_manager().enqueue(req);

    let batch = sched.construct_batch().expect("prefill batch");

    assert_eq!(
        *still_incoming.lock().unwrap(),
        vec![false],
        "the reconcile must run once, after the drain"
    );
    assert!(
        batch.sequences.iter().any(|s| s.id == RequestId(1)),
        "the request submitted before the construct must be in its batch"
    );
}

#[test]
fn cancel_active_request_terminates_at_next_forward_and_frees() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let free0 = sched.free_kv_pages();
    let (req, stream) = streaming_req(1, &[1, 2, 3], 100);
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1); // prefill + first token; now active, idle
    assert_eq!(sched.active_request_count(), 1);

    sched.request_manager().enqueue_cancel(RequestId(1));
    // Next construct flags it cancelled + fails the stream; it takes one
    // controlled forward, which retires it through the normal release path.
    let b = sched.construct_batch().expect("one controlled forward");
    assert!(stream.is_done(), "stream terminated at cancel time");
    assert_eq!(stream.error(), Some(&StreamError::Cancelled));
    sched.advance(&run_result(b, &[99]));

    assert_eq!(
        sched.active_request_count(),
        0,
        "released after its forward"
    );
    assert_eq!(sched.free_kv_pages(), free0, "KV released");
    assert!(!sched.has_work());
}

#[test]
fn cancel_active_finalizes_tracker_before_failing_stream() {
    // Ordering invariant (mirrors finish_sequence_with_error): the tracker
    // Failing the stream closes it, which unblocks the service's
    // deferred-metrics drain; if that observed an unfinalized tracker it
    // would emit a request with no duration/TPOT.
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let (mut req, stream) = streaming_req(1, &[1, 2, 3], 100);
    let tracker = Arc::new(engine_telemetry::timing::RequestTracker::new());
    req.tracker = Some(Arc::clone(&tracker));
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1); // active, idle
    assert!(
        tracker.total_time_ms().is_none(),
        "not finished before cancel"
    );

    sched.request_manager().enqueue_cancel(RequestId(1));
    sched.process_cancellations();

    assert_eq!(stream.error(), Some(&StreamError::Cancelled));
    assert!(
        tracker.total_time_ms().is_some(),
        "tracker must be finalized as part of cancel, before the stream closes"
    );
}

#[test]
fn cancel_is_idempotent_and_unknown_id_is_noop() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let (req, stream) = streaming_req(1, &[1, 2, 3], 8);
    sched.enqueue(req);
    // Double-cancel the real request + cancel an unknown id.
    sched.request_manager().enqueue_cancel(RequestId(1));
    sched.request_manager().enqueue_cancel(RequestId(1));
    sched.request_manager().enqueue_cancel(RequestId(999));
    assert!(sched.construct_batch().is_none());
    assert_eq!(stream.error(), Some(&StreamError::Cancelled));
    assert_eq!(sched.active_request_count(), 0);
    // A second cancel round after the request is gone must not panic.
    sched.request_manager().enqueue_cancel(RequestId(1));
    assert!(sched.construct_batch().is_none());
    assert!(!sched.has_work());
}

#[test]
fn repeated_cancel_of_active_request_counts_once() {
    // An active cancelled request lingers until its retirement, so a repeat
    // cancel in a later drain cycle must NOT re-increment the termination
    // metric — only the false->true transition counts (DISTINF-200).
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let (req, _stream) = streaming_req(1, &[1, 2, 3], 100);
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1); // active, idle, not yet retired

    sched.request_manager().enqueue_cancel(RequestId(1));
    sched.process_cancellations();
    assert_eq!((0, 0, 1), termination_counts(&sched));

    // Cancel again before it retires: still active + already cancelled, so
    // no second increment.
    sched.request_manager().enqueue_cancel(RequestId(1));
    sched.process_cancellations();
    assert_eq!(
        (0, 0, 1),
        termination_counts(&sched),
        "repeat cancel of an already-cancelled request must not re-count"
    );
}

#[test]
fn cancel_in_flight_request_takes_no_extra_forward() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let free0 = sched.free_kv_pages();
    let (req, stream) = streaming_req(1, &[1, 2, 3], 100);
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1);
    // Dispatch a decode batch — the request is now in flight.
    let b = sched.construct_batch().expect("decode batch");
    sched.request_manager().enqueue_cancel(RequestId(1));
    // Processing the cancel flags the in-flight row and fails its stream;
    // it must NOT be re-dispatched for another forward.
    assert!(
        sched.construct_batch().is_none(),
        "cancelled in-flight row must not be re-dispatched"
    );
    assert_eq!(stream.error(), Some(&StreamError::Cancelled));
    // Its already-launched forward retires and terminates it.
    sched.advance(&run_result(b, &[99]));
    assert_eq!(sched.active_request_count(), 0);
    assert_eq!(sched.free_kv_pages(), free0, "KV released at retirement");
    assert!(
        sched.poll_result(RequestId(1)).is_none(),
        "no phantom result"
    );
    assert!(!sched.has_work());
}

/// Build a streaming request whose stream ring has an explicit (small)
/// capacity, so a test can saturate it and exercise backpressure.
fn streaming_req_cap(
    id: u64,
    prompt: &[i64],
    max_new: usize,
    cap: usize,
) -> (Request, Arc<AsyncTokenStream>) {
    let stream = Arc::new(
        engine_core::async_token_stream::AsyncTokenStream::with_capacity(RequestId(id), cap),
    );
    let mut req = make_req(id, prompt);
    req.max_new_tokens = max_new;
    req.stream = Some(Arc::clone(&stream));
    (req, stream)
}

#[test]
fn slow_consumer_full_ring_terminates_with_backpressure() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let free0 = sched.free_kv_pages();
    // Capacity-1 ring: prefill delivers the first token and fills it. No one
    // drains, so the next decode token cannot be delivered.
    let (req, stream) = streaming_req_cap(1, &[1, 2, 3], 100, 1);
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1);
    assert_eq!(sched.active_request_count(), 1);
    assert_eq!((0, 0, 0), termination_counts(&sched));
    // Prefill delivered exactly one token; the high-water mark is 1.
    assert_eq!(sched.streamed_count(RequestId(1)), Some(1));

    // Decode step: the committed token cannot be pushed (ring full) →
    // terminate with SlowConsumer rather than silently dropping it. The
    // high-water mark must NOT advance for the token that failed to push;
    // the terminal delivered count (drain below) stays at 1.
    let b = sched.construct_batch().expect("decode batch");
    sched.advance(&run_result(b, &[42]));

    assert!(stream.is_done());
    assert_eq!(stream.error(), Some(&StreamError::SlowConsumer));
    assert_eq!(
        stream.drain_all(),
        vec![99],
        "only the delivered token; 42 dropped"
    );
    assert_eq!(sched.active_request_count(), 0, "terminated");
    assert_eq!(sched.free_kv_pages(), free0, "KV released via normal path");
    assert_eq!(
        (1, 0, 0),
        termination_counts(&sched),
        "one backpressure termination, no closed termination"
    );
    assert!(!sched.has_work());
}

#[test]
fn closed_ring_at_push_terminates_as_cancelled() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let (req, stream) = streaming_req_cap(1, &[1, 2, 3], 100, 64);
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1);
    // Close the ring out from under the producer (defensive path: a push
    // after the stream is already done returns `Closed`).
    stream.mark_done();

    let b = sched.construct_batch().expect("decode batch");
    sched.advance(&run_result(b, &[42]));

    assert_eq!(sched.active_request_count(), 0, "terminated");
    assert_eq!(
        (0, 1, 0),
        termination_counts(&sched),
        "one closed termination, no backpressure termination"
    );
    assert!(!sched.has_work());
}

#[test]
fn spec_multi_token_commit_stops_streaming_at_full_ring() {
    // Ring capacity 2: prefill delivers 1 token, so a 3-token spec commit
    // can deliver only 1 more before the ring fills. The walk must stop at
    // the failing token — the suffix is never streamed (ordering preserved)
    // — and terminate once with SlowConsumer.
    let mut sched = make_sched(spec_config(2));
    let free0 = sched.free_kv_pages();
    let stream =
        Arc::new(engine_core::async_token_stream::AsyncTokenStream::with_capacity(RequestId(1), 2));
    let mut req = make_req(1, &[1, 2, 3]);
    req.max_new_tokens = 100;
    req.stream = Some(Arc::clone(&stream));
    sched.enqueue(req);

    advance_to_decode(&mut sched, 1); // prefill streams token 99 (ring: [99])
    let b = sched.construct_batch().expect("spec decode batch");
    sched.advance(&spec_result(
        &sched,
        ExecutionResult {
            sampled_tokens: smallvec![smallvec![
                SampledToken::new(10),
                SampledToken::new(11),
                SampledToken::new(12)
            ]],
            batch: b,
            ..Default::default()
        },
    ));

    assert_eq!(stream.error(), Some(&StreamError::SlowConsumer));
    // Delivered exactly [99, 10]; tokens 11 and 12 were never streamed.
    assert_eq!(stream.drain_all(), vec![99, 10]);
    assert_eq!(
        (1, 0, 0),
        termination_counts(&sched),
        "one backpressure termination"
    );
    assert_eq!(sched.active_request_count(), 0, "terminated");
    assert_eq!(sched.free_kv_pages(), free0, "KV released");
    assert!(!sched.has_work());
}

#[test]
fn production_default_ring_saturates_and_backpressures() {
    // Uses the real production constructor (default 256 ring) and drives
    // actual decode generation with no consumer draining, proving the
    // production watermark trips backpressure — not just an artificial cap.
    const CAP: usize = 256;
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 4096,
        ..Config::default()
    });
    let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(
        RequestId(1),
    ));
    let mut req = make_req(1, &[1, 2, 3]);
    req.max_new_tokens = 10_000; // never the terminator; the ring is
    req.stream = Some(Arc::clone(&stream));
    sched.enqueue(req);

    advance_to_decode(&mut sched, 1); // first token delivered (ring: 1/256)
    // Generate until the undrained ring fills and backpressure terminates
    // the request. Bounded well above CAP so a bug surfaces as a hang-free
    // failure rather than an infinite loop.
    let mut steps = 0;
    while sched.active_request_count() == 1 && steps < CAP + 8 {
        let b = sched.construct_batch().expect("decode batch");
        sched.advance(&run_result(b, &[7]));
        steps += 1;
    }

    assert_eq!(
        sched.active_request_count(),
        0,
        "terminated by backpressure"
    );
    assert_eq!(stream.error(), Some(&StreamError::SlowConsumer));
    assert_eq!((1, 0, 0), termination_counts(&sched));
    // Exactly CAP tokens were delivered (streamed_count stopped at the ring
    // capacity and never advanced for the token that failed to push).
    assert_eq!(stream.drain_all().len(), CAP);
}

/// In-scope eng-n5n regression on the spec/MTP path: spec commits multiple
/// tokens per step (`num_accepted + 1`), so the `streamed_count` gate must
/// suppress regenerated duplicates across a multi-token commit boundary too.
/// Drives a spec decode, preempts mid-generation, regenerates, and asserts
/// the stream holds exactly `max_new_tokens` — never the inflated
/// pre-preempt-prefix + regenerated total that caused the benchmark's
/// `generated_len > max_new_tokens` over-generation.
#[test]
fn spec_preempt_does_not_restream_regenerated_prefix() {
    let mut sched = make_sched(spec_config(2));
    let stream = Arc::new(
        engine_core::async_token_stream::AsyncTokenStream::with_capacity(RequestId(1), 64),
    );
    let mut req = make_req(1, &[1, 2, 3]);
    req.max_new_tokens = 6;
    req.stream = Some(Arc::clone(&stream));
    sched.enqueue(req);

    // Prefill (1 token), then one spec decode committing 2 tokens → 3 streamed.
    advance_to_decode(&mut sched, 1);
    let b = sched.construct_batch().expect("spec decode batch");
    sched.advance(&spec_result(
        &sched,
        ExecutionResult {
            sampled_tokens: smallvec![smallvec![SampledToken::new(99), SampledToken::new(99)]],
            batch: b,
            ..Default::default()
        },
    ));

    // As above, but the regenerated prefix arrives in multi-token spec commits.
    sched.requests.preempt(RequestId(1), PreemptMode::Restart);

    // Regenerate to termination with multi-token spec commits. The gate must
    // suppress the regenerated prefix and stop the stream at max_new_tokens.
    for _ in 0..20 {
        match sched.construct_batch() {
            Some(b) => sched.advance(&spec_result(
                &sched,
                ExecutionResult {
                    sampled_tokens: smallvec![smallvec![
                        SampledToken::new(99),
                        SampledToken::new(99)
                    ]],
                    batch: b,
                    ..Default::default()
                },
            )),
            None => break,
        }
    }

    let streamed = stream.drain_all();
    assert_eq!(
        streamed.len(),
        6,
        "spec stream must hold exactly max_new_tokens (6); got {streamed:?}"
    );
    // DISTINF-198: streaming request delivers through its stream and
    // retains no pollable result (see the stream assertion above).
    assert!(
        sched.poll_result(RequestId(1)).is_none(),
        "streaming request must not retain a pollable result"
    );
}

/// The scores ride the flow-back beside the drafts: `advance` stores
/// each row's scores with its drafts, the next step's flow-back
/// refreshes them, and a forward that returns `None` clears what an
/// earlier step stored — no row keeps stale scores.
#[test]
fn the_flow_back_stores_and_clears_the_scores_with_the_drafts() {
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);

    let batch = sched.construct_batch().expect("the spec decode batch");
    let mut result = spec_result(&sched, commit_result(batch, &[99, 98]));
    result.spec_next_draft_scores = Some(Box::new(smallvec![smallvec![0.25, 0.5]]));
    sched.advance(&result);
    let state = sched
        .requests
        .state(RequestId(1))
        .and_then(|s| s.spec.as_ref())
        .expect("the flow-back stored the row");
    assert_eq!(
        state
            .confidence_scores
            .as_ref()
            .expect("the scores stored")
            .as_slice(),
        [0.25, 0.5]
    );

    // The next step's flow-back refreshes them: new scores replace old.
    let batch = sched.construct_batch().expect("the second spec batch");
    let mut result = spec_result(&sched, run_result(batch, &[97]));
    result.spec_next_draft_scores = Some(Box::new(smallvec![smallvec![0.75, 1.0]]));
    sched.advance(&result);
    let state = sched
        .requests
        .state(RequestId(1))
        .and_then(|s| s.spec.as_ref())
        .expect("the state survives the refresh");
    assert_eq!(
        state
            .confidence_scores
            .as_ref()
            .expect("the scores refreshed")
            .as_slice(),
        [0.75, 1.0]
    );

    // A score-free forward returns `None` and clears them.
    let batch = sched.construct_batch().expect("the third spec batch");
    sched.advance(&spec_result(&sched, run_result(batch, &[96])));
    let state = sched
        .requests
        .state(RequestId(1))
        .and_then(|s| s.spec.as_ref())
        .expect("the state survives a score-free step");
    assert!(state.confidence_scores.is_none());
}

/// An external draft replacement drops the stored scores with the
/// drafts they scored: the width choice and the calibrator must not
/// read scores left over from an earlier draft set.
#[test]
fn set_spec_draft_tokens_clears_the_stored_scores() {
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);

    let batch = sched.construct_batch().expect("the spec decode batch");
    let mut result = spec_result(&sched, commit_result(batch, &[99, 98]));
    result.spec_next_draft_scores = Some(Box::new(smallvec![smallvec![0.25, 0.5]]));
    sched.advance(&result);
    let state = sched
        .requests
        .state(RequestId(1))
        .and_then(|s| s.spec.as_ref())
        .expect("the flow-back stored the row");
    assert!(state.confidence_scores.is_some(), "the scores stored");

    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![7, 8]));
    let state = sched
        .requests
        .state(RequestId(1))
        .and_then(|s| s.spec.as_ref())
        .expect("the state survives the replacement");
    assert!(
        state.confidence_scores.is_none(),
        "the scores dropped with the replaced drafts"
    );
}

/// The tap joins each verified row's stored scores with its accepted
/// count — one JSON line per verified position, in position order —
/// and logs nothing unset. The
/// scores seed the same way production does, the flow-back of the
/// step before the verify, not through a test-only hook.
#[test]
fn the_scores_tap_logs_the_join_and_stays_silent_unset() {
    // The tap on: the flow-back seeds the join the tap reads.
    let mut sched = make_sched(spec_config(2));
    sched.set_spec_scores_tap(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let batch = sched.construct_batch().expect("the seed batch");
    let mut result = spec_result(&sched, run_result(batch, &[95]));
    result.spec_next_draft_scores = Some(Box::new(smallvec![smallvec![0.25, 0.5]]));
    sched.advance(&result);
    let batch = sched.construct_batch().expect("the verify batch");
    let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
        sched.advance(&spec_result(&sched, commit_result(batch, &[90, 91])));
    });
    let lines: Vec<&str> = logs
        .lines()
        .filter(|l| l.contains("\"request\":1"))
        .collect();
    assert_eq!(lines.len(), 2, "{logs}");
    assert!(
        lines[0].contains("\"position\":0,\"score\":0.25,\"accepted\":1,\"verified\":2"),
        "{logs}"
    );
    assert!(
        lines[1].contains("\"position\":1,\"score\":0.5,\"accepted\":1,\"verified\":2"),
        "{logs}"
    );

    // Unset: the same step logs nothing — the tap is off, so even a
    // row whose flow-back carried scores stays silent.
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(2, &[1, 2, 3]));
    advance_to_decode(&mut sched, 2);
    let batch = sched.construct_batch().expect("the seed batch");
    let mut result = spec_result(&sched, run_result(batch, &[95]));
    result.spec_next_draft_scores = Some(Box::new(smallvec![smallvec![0.25, 0.5]]));
    sched.advance(&result);
    let batch = sched.construct_batch().expect("the verify batch");
    let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
        sched.advance(&spec_result(&sched, commit_result(batch, &[90, 91])));
    });
    assert!(
        !logs.contains("\"score\""),
        "nothing is logged unset: {logs}"
    );
}

/// A narrow verify logs only the positions it verified: `k` lines for a
/// step that verified `k` of the K stored scores, each carrying the
/// request id and the verify width.
#[test]
fn the_scores_tap_logs_only_the_verified_positions() {
    let mut cfg = spec_config(4);
    cfg.num_speculative_tokens_per_batch_size = Some(
        r#"[{"batch_start":1,"batch_end":1,"num_tokens":2}]"#
            .parse()
            .expect("a valid schedule"),
    );
    let mut sched = make_sched(cfg);
    sched.set_spec_scores_tap(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let batch = sched.construct_batch().expect("the seed batch");
    let mut result = spec_result(&sched, run_result(batch, &[95]));
    result.spec_next_draft_scores = Some(Box::new(smallvec![smallvec![0.1, 0.2, 0.3, 0.4]]));
    sched.advance(&result);
    let batch = sched.construct_batch().expect("the verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 2 });
    let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
        sched.advance(&spec_result(&sched, commit_result(batch, &[90, 91, 92])));
    });
    let lines: Vec<&str> = logs
        .lines()
        .filter(|l| l.contains("\"request\":1"))
        .collect();
    assert_eq!(lines.len(), 2, "{logs}");
    assert!(
        lines[0].contains("\"position\":0,\"score\":0.1,\"accepted\":2,\"verified\":2"),
        "{logs}"
    );
    assert!(
        lines[1].contains("\"position\":1,\"score\":0.2,\"accepted\":2,\"verified\":2"),
        "{logs}"
    );
}

/// A per-row verify step logs each row's own verify length, not the
/// plan width: the budget is shared, so a row can verify past the
/// width the plan scheduled.
#[test]
fn the_scores_tap_logs_each_rows_own_verify_length() {
    let mut sched = per_row_sched(4, 2, "prv-tap-lengths");
    sched.set_spec_scores_tap(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[4, 5, 6]));
    advance_to_decode(&mut sched, 1);
    // Seed the stored pair: one 4-score row per sequence.
    let batch = sched.construct_batch().expect("the seed batch");
    let mut result = spec_result(&sched, run_result(batch, &[95, 96]));
    result.spec_next_draft_scores = Some(Box::new(smallvec![
        smallvec![0.1, 0.2, 0.3, 0.4],
        smallvec![0.5, 0.6, 0.7, 0.8]
    ]));
    sched.advance(&result);

    let batch = sched.construct_batch().expect("the verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 2 });
    // Row 1 accepts 1 draft, row 2 accepts 3: each row's tokens are
    // its accepted drafts plus the bonus.
    let mut result = spec_result(
        &sched,
        ExecutionResult {
            sampled_tokens: smallvec![
                smallvec![SampledToken::new(90), SampledToken::new(91)],
                smallvec![
                    SampledToken::new(92),
                    SampledToken::new(93),
                    SampledToken::new(94),
                    SampledToken::new(95)
                ]
            ],
            batch,
            ..Default::default()
        },
    );
    result.spec_verify_lengths = Some(smallvec![1, 3]);
    let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
        sched.advance(&result);
    });
    let row = |id: &str| -> Vec<&str> { logs.lines().filter(|l| l.contains(id)).collect() };
    let row1 = row("\"request\":1");
    assert_eq!(row1.len(), 1, "{logs}");
    assert!(
        row1[0].contains("\"position\":0,\"score\":0.1,\"accepted\":1,\"verified\":1"),
        "{logs}"
    );
    let row2 = row("\"request\":2");
    assert_eq!(row2.len(), 3, "{logs}");
    for (position, score) in [(0, "0.5"), (1, "0.6"), (2, "0.7")] {
        let expected =
            format!("\"position\":{position},\"score\":{score},\"accepted\":3,\"verified\":3");
        assert!(row2[position].contains(&expected), "{logs}");
    }
}

/// A sidecar that declares per-row verify, so
/// `Config::per_row_verify_in_effect` reads on.
fn per_row_mef_manifest(tag: &str) -> String {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "mach-sched-mef-{tag}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("model.mef");
    std::fs::write(&mef, tag.as_bytes()).expect("write mef");
    let path = mef.to_str().expect("utf8 temp path").to_owned();
    let hash = engine_core::mef_hash::mef_sha256(&path).expect("hash mef");
    std::fs::write(
        mef.with_extension("input-spec.json"),
        format!(
            r#"{{"mef_sha256": "{hash}", "per_row_verify": true,
                     "bitmask_acceptance": true}}"#
        ),
    )
    .expect("write sidecar");
    path
}

/// A per-row scheduler: spec on at K, the schedule narrowing the verify
/// plan to `width`, and a sidecar that declares per-row verify.
fn per_row_sched(k: usize, width: usize, tag: &str) -> Scheduler {
    let mut cfg = spec_config(k);
    cfg.spec.spec_mef_path = per_row_mef_manifest(tag);
    cfg.num_speculative_tokens_per_batch_size = Some(
        format!(r#"[{{"batch_start":1,"batch_end":64,"num_tokens":{width}}}]"#)
            .parse()
            .expect("a valid schedule"),
    );
    make_sched(cfg)
}

/// A per-row scheduler over the adaptive candidates `[2, 5]`, so a step
/// narrows only as far as its own rows can spend.
fn per_row_adaptive_sched(tag: &str, floor: usize) -> Scheduler {
    let mut cfg = spec_config(5);
    cfg.spec.spec_mef_path = per_row_mef_manifest(tag);
    cfg.spec.adaptive_widths = Some(vec![2, 5]);
    cfg.adaptive_speculative_min_batch_size = Some(floor);
    make_sched(cfg)
}

/// A per-row scheduler over the adaptive candidates `[3, 5]`, the rung
/// ladder whose captured set the re-filter must conform to: no raw
/// width between or below the rungs replays.
fn per_row_rung_sched(tag: &str, floor: usize) -> Scheduler {
    let mut cfg = spec_config(5);
    cfg.spec.spec_mef_path = per_row_mef_manifest(tag);
    cfg.spec.adaptive_widths = Some(vec![3, 5]);
    cfg.adaptive_speculative_min_batch_size = Some(floor);
    make_sched(cfg)
}

/// A per-row scheduler with gated grammar masks armed, so a step built
/// behind an in-flight grammar row pends its walk.
fn per_row_sched_late(k: usize, width: usize, tag: &str) -> Scheduler {
    let mut cfg = spec_config(k);
    cfg.spec.spec_mef_path = per_row_mef_manifest(tag);
    cfg.num_speculative_tokens_per_batch_size = Some(
        format!(r#"[{{"batch_start":1,"batch_end":64,"num_tokens":{width}}}]"#)
            .parse()
            .expect("a valid schedule"),
    );
    let mut sched = make_sched(cfg);
    sched.set_step_overlap(spec_overlap(false, true));
    sched
}

/// A per-row verify step binds every row's K drafts with its stored
/// scores and the calibrator's coefficients, while the plan keeps the
/// scheduled average width.
#[test]
fn a_per_row_verify_step_carries_k_drafts_scores_and_coeffs() {
    let mut sched = per_row_sched(5, 2, "prv-fill");
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[4, 5, 6]));
    advance_to_decode(&mut sched, 1);
    // Seed the stored pair: K drafts and K distinct per-row scores.
    let batch = sched.construct_batch().expect("the seed batch");
    let mut result = spec_result(&sched, run_result(batch, &[95, 96]));
    result.spec_next_draft_scores = Some(Box::new(smallvec![
        smallvec![10.0, 11.0, 12.0, 13.0, 14.0],
        smallvec![20.0, 21.0, 22.0, 23.0, 24.0]
    ]));
    sched.advance(&result);

    let batch = sched.construct_batch().expect("the per-row verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 2 });
    let drafts = batch.spec_draft_tokens.as_ref().expect("the drafts");
    assert_eq!(drafts.len(), 2);
    assert_eq!(drafts[0].len(), 5, "every proposal binds, not the width");
    let per_row = batch.spec_per_row.as_ref().expect("the per-row carrier");
    assert_eq!(
        per_row.draft_scores[0].as_slice(),
        [10.0, 11.0, 12.0, 13.0, 14.0]
    );
    assert_eq!(
        per_row.draft_scores[1].as_slice(),
        [20.0, 21.0, 22.0, 23.0, 24.0],
        "each row binds its own stored scores"
    );
    let calibrator = sched.spec_calibrator.as_ref().expect("the calibrator");
    assert_eq!(
        per_row.score_coeffs.as_slice(),
        calibrator.coeffs().as_slice()
    );
}

/// A per-row export that cannot narrow builds no calibrator: at full
/// budget its fit would run on every step and never change a width.
#[test]
fn a_per_row_export_without_narrowing_builds_no_calibrator() {
    let mut cfg = spec_config(5);
    cfg.spec.spec_mef_path = per_row_mef_manifest("prv-full-budget");
    let mut sched = make_sched(cfg);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let batch = sched.construct_batch().expect("the verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 5 });
    assert!(sched.spec_calibrator.is_none());
}

/// Draftless rows ride as sentinels, so the scheduled width stands:
/// the graph hands their slots to the covered rows.
#[test]
fn draftless_rows_keep_the_scheduled_width() {
    let mut sched = per_row_sched(5, 4, "prv-sched-draftless");
    start_decoders(&mut sched, &[(1, 0), (2, 0), (3, 0), (4, 0)]);
    for id in 3..=4 {
        sched.clear_spec_state(RequestId(id));
    }
    // Two of four rows hold K drafts; the covered two spend the
    // width-4 budget's 8 slots, so the step serves the schedule's 4.
    let batch = sched.construct_batch().expect("the decode batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 4 });
}

/// With no covered row the scheduled budget has no spender, so the step
/// verifies nothing, as the choice's 0 does.
#[test]
fn a_scheduled_step_with_no_covered_row_verifies_nothing() {
    let mut sched = per_row_sched(5, 4, "prv-sched-zero");
    start_decoders(&mut sched, &[(1, 0), (2, 0)]);
    for id in 1..=2 {
        sched.clear_spec_state(RequestId(id));
    }
    let batch = sched.construct_batch().expect("the context-step batch");
    assert_eq!(
        batch.spec_plan,
        SpecStepPlan::Context,
        "a context step is the only width this batch can spend"
    );
}

/// A boot without a per-row export keeps the scheduled width: the
/// spendable rule belongs to the per-row selection alone.
#[test]
fn a_scheduled_width_without_per_row_verify_is_unchanged() {
    let mut cfg = spec_config(5);
    cfg.num_speculative_tokens_per_batch_size = Some(
        r#"[{"batch_start":1,"batch_end":64,"num_tokens":4}]"#
            .parse()
            .expect("a valid schedule"),
    );
    let mut sched = make_sched(cfg);
    start_decoders(&mut sched, &[(1, 0), (2, 0)]);
    for id in 1..=2 {
        sched.clear_spec_state(RequestId(id));
    }
    let batch = sched.construct_batch().expect("the scheduled decode batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 4 });
}

/// A row the drafter did not score (no stored state) binds the lowest
/// bound score, so its drafts rank behind every scored row's.
#[test]
fn a_row_without_stored_scores_binds_the_lower_bound() {
    let mut sched = per_row_sched(5, 2, "prv-bound");
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let batch = sched.construct_batch().expect("the first verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 2 });
    let per_row = batch.spec_per_row.as_ref().expect("the per-row carrier");
    assert_eq!(
        per_row.draft_scores[0].as_slice(),
        [-crate::spec_calibrator::SCORE_LIMIT; 5],
        "an unscored row must rank last, not mid-pack"
    );
}

/// The calibrator pairs step N's stored scores with step N+1's accepted
/// counts and verified lengths, never the scores the verify's own
/// flow-back stores. The script correlates scores and verdicts across
/// steps, so pairing the verdicts with the wrong step's scores fits a
/// different model.
#[test]
fn the_calibrator_observes_the_scores_the_verified_step_used() {
    const K: usize = 3;
    const STEPS: usize = 20;
    let mut sched = per_row_sched(K, 2, "prv-observe");
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);

    // Even steps store high scores and accept both drafts, odd steps the opposite;
    // verdicts pair with the previously stored scores, joining opposite parities.
    let scores_of = |step: usize| -> SmallVec<[f32; 4]> {
        if step.is_multiple_of(2) {
            smallvec![30.0, 31.0, 32.0]
        } else {
            smallvec![1.0, 2.0, 3.0]
        }
    };
    let accepted_of = |step: usize| -> u32 { if step.is_multiple_of(2) { 2 } else { 0 } };
    let mut reference = crate::spec_calibrator::SpecCalibrator::new(
        K,
        crate::spec_calibrator::SpecCalibratorParams::default(),
    );
    let mut stored = SmallVec::<[f32; 4]>::new();
    for step in 0..STEPS {
        let batch = sched.construct_batch().expect("a verify batch");
        assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 2 });
        let accepted = accepted_of(step);
        let window: SmallVec<[i64; 4]> = (0..=accepted).map(|i| 90 + i64::from(i)).collect();
        let mut result = spec_result(&sched, commit_result(batch, &window[..]));
        let fresh = scores_of(step);
        result.spec_next_draft_scores = Some(Box::new(smallvec![fresh.clone()]));
        result.spec_verify_lengths = Some(smallvec![2]);
        if step > 0 {
            // The step that just verified labels the scores stored
            // before it ran.
            reference.observe(&crate::spec_calibrator::Observation {
                scores: &stored,
                accepted: &[accepted],
                verified: &[2],
            });
        }
        stored = fresh;
        sched.advance(&result);
    }
    let calibrator = sched.spec_calibrator.as_ref().expect("the calibrator");
    assert_eq!(
        calibrator.coeffs(),
        reference.coeffs(),
        "the fit must pair the verified step's verdicts with the scores \
             that chose its drafts"
    );
}

/// A boot without per-row verify builds the same carrier as today: rows
/// of the plan's width, no per-row data, and no calibrator.
#[test]
fn a_uniform_verify_step_builds_no_per_row_carrier() {
    let mut cfg = spec_config(4);
    cfg.num_speculative_tokens_per_batch_size = Some(
        r#"[{"batch_start":1,"batch_end":1,"num_tokens":2}]"#
            .parse()
            .expect("a valid schedule"),
    );
    let mut sched = make_sched(cfg);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let batch = sched.construct_batch().expect("the verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 2 });
    let drafts = batch.spec_draft_tokens.as_ref().expect("the drafts");
    assert_eq!(drafts[0].len(), 2, "the carrier stays at the width");
    assert!(batch.spec_per_row.is_none());
    assert!(sched.spec_calibrator.is_none());
}

/// A step without per-row lengths observes nothing: a uniform step has
/// no per-row verdict to label.
#[test]
fn a_step_without_verify_lengths_observes_nothing() {
    let refit_interval = crate::spec_calibrator::SpecCalibratorParams::default().refit_interval;
    let mut sched = per_row_sched(3, 2, "prv-no-lengths");
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let batch = sched.construct_batch().expect("the seed batch");
    let mut result = spec_result(&sched, run_result(batch, &[95]));
    result.spec_next_draft_scores = Some(Box::new(smallvec![smallvec![0.25, 0.5, 0.75]]));
    sched.advance(&result);
    // Even steps store high scores and accept both drafts, odd steps the
    // opposite: a wrongly observed row would fit a nonzero gradient.
    let scores_of = |step: u32| -> SmallVec<[f32; 4]> {
        if step.is_multiple_of(2) {
            smallvec![30.0, 31.0, 32.0]
        } else {
            smallvec![1.0, 2.0, 3.0]
        }
    };
    for step in 0..=refit_interval {
        let batch = sched.construct_batch().expect("a verify batch");
        let accepted: u32 = if step.is_multiple_of(2) { 2 } else { 0 };
        let window: SmallVec<[i64; 4]> = (0..=accepted).map(|i| 90 + i64::from(i)).collect();
        let mut result = spec_result(&sched, commit_result(batch, &window[..]));
        result.spec_next_draft_scores = Some(Box::new(smallvec![scores_of(step)]));
        // No verify_lengths on the result: the calibrator stays cold.
        sched.advance(&result);
    }
    let calibrator = sched.spec_calibrator.as_ref().expect("the calibrator");
    let cold = crate::spec_calibrator::SpecCalibrator::new(
        3,
        crate::spec_calibrator::SpecCalibratorParams::default(),
    );
    assert_eq!(
        calibrator.coeffs(),
        cold.coeffs(),
        "no labels were observed"
    );
}

/// A row that terminates on its last verified step still logs that
/// step: the stop token lands inside the window the scores describe,
/// so the terminal outcome must not drop the join.
#[test]
fn the_scores_tap_logs_a_row_that_terminates_on_its_last_verified_step() {
    let mut sched = make_sched(spec_config(2));
    sched.set_spec_scores_tap(true);
    let mut req = make_req(1, &[1, 2, 3]);
    // The seed step leaves two generated; the verify commits two
    // more and its second token reaches the cap.
    req.max_new_tokens = 4;
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1);
    let batch = sched.construct_batch().expect("the seed batch");
    let mut result = spec_result(&sched, run_result(batch, &[95]));
    result.spec_next_draft_scores = Some(Box::new(smallvec![smallvec![0.25, 0.5]]));
    sched.advance(&result);
    let batch = sched.construct_batch().expect("the verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 2 });
    let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
        sched.advance(&spec_result(&sched, commit_result(batch, &[90, 91])));
    });
    assert_eq!(sched.active_request_count(), 0, "the row terminated");
    let lines: Vec<&str> = logs
        .lines()
        .filter(|l| l.contains("\"request\":1"))
        .collect();
    assert_eq!(lines.len(), 2, "{logs}");
    assert!(
        lines[0].contains("\"position\":0,\"score\":0.25,\"accepted\":1,\"verified\":2"),
        "{logs}"
    );
    assert!(
        lines[1].contains("\"position\":1,\"score\":0.5,\"accepted\":1,\"verified\":2"),
        "{logs}"
    );
}

/// A context step carries no drafts, so the tap is never reached.
#[test]
fn the_scores_tap_stays_silent_on_a_context_step() {
    let mut sched = make_sched(spec_config(2));
    sched.set_spec_scores_tap(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let batch = sched.construct_batch().expect("the seed batch");
    let mut result = spec_result(&sched, run_result(batch, &[95]));
    result.spec_next_draft_scores = Some(Box::new(smallvec![smallvec![0.25, 0.5]]));
    sched.advance(&result);
    sched.force_spec_off_for_test();
    let batch = sched.construct_batch().expect("the context batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Context);
    assert!(batch.spec_draft_tokens.is_none());
    let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
        sched.advance(&spec_result(&sched, run_result(batch, &[96])));
    });
    assert!(
        !logs.contains("\"score\""),
        "a context step logs nothing: {logs}"
    );
}

#[test]
fn itl_observes_a_terminal_spec_commit_only_if_output_was_delivered() {
    for capacity in [1, 64] {
        let mut sched = make_sched(spec_config(2));
        let (mut req, stream) = streaming_req_cap(1, &[1, 2, 3], 3, capacity);
        let tracker = Arc::new(engine_telemetry::timing::RequestTracker::new());
        req.tracker = Some(Arc::clone(&tracker));
        sched.enqueue(req);
        advance_to_decode(&mut sched, 1);
        // Seed the known first arrival even if the production hook regresses.
        assert_eq!(tracker.record_streamed_chunk(1), None);

        let batch = sched.construct_batch().expect("spec decode batch");
        sched.advance(&spec_result(
            &sched,
            ExecutionResult {
                sampled_tokens: smallvec![smallvec![SampledToken::new(99), SampledToken::new(99)]],
                batch,
                ..Default::default()
            },
        ));
        assert_eq!(sched.active_request_count(), 0);
        if capacity == 1 {
            assert_eq!(stream.error(), Some(&StreamError::SlowConsumer));
            assert!(tracker.record_streamed_chunk(2).is_some());
        } else {
            assert_eq!(stream.drain_all().len(), 3);
            // A lower high-water mark is ignored only if the terminal
            // commit was observed before the request was removed.
            assert_eq!(tracker.record_streamed_chunk(2), None);
        }
    }
}

/// eng-dxu: recompute (resume) preemption. After a KV-pressure preempt, the
/// request must RESUME — re-prefilling `prompt + generated` in ONE prefill
/// pass — not restart by regenerating token-by-token. Asserts: (1) the
/// resume batch is a prefill whose active tokens span prompt+generated
/// (proving `generated_tokens` were kept, not cleared and regenerated), and
/// (2) output still caps at `max_new_tokens` with no duplicate stream.
#[test]
fn recompute_preempt_resumes_with_one_prefill_over_prompt_plus_generated() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let stream = Arc::new(
        engine_core::async_token_stream::AsyncTokenStream::with_capacity(RequestId(1), 64),
    );
    let mut req = make_req(1, &[1, 2, 3]); // prompt_len = 3
    req.max_new_tokens = 5;
    req.stream = Some(Arc::clone(&stream));
    sched.enqueue(req);

    // Prefill (1 token) + two decodes → 3 generated tokens, all streamed.
    advance_to_decode(&mut sched, 1);
    for _ in 0..2 {
        let b = sched.construct_batch().expect("decode batch");
        sched.advance(&run_result(b, &[99]));
    }

    // A recompute preemption releases the row's seat before it requeues
    // the request (`preempt`'s callers free the row's KV first).
    sched.preempt_for_test(RequestId(1));

    // Recompute resumes as one prefill over prompt(3) + generated(3).
    let resume = sched.construct_batch().expect("resume prefill batch");
    assert!(resume.is_prefill(), "resume must be a prefill, not decode");
    assert_eq!(
        resume.sequences[0].active_tokens.len(),
        6,
        "recompute prefill must feed prompt+generated (3+3) in one pass"
    );
    sched.advance(&run_result(resume, &[99]));

    // Continue decoding to termination; output still caps at max_new_tokens.
    for _ in 0..20 {
        match sched.construct_batch() {
            Some(b) => sched.advance(&run_result(b, &[99])),
            None => break,
        }
    }
    assert_eq!(
        stream.drain_all().len(),
        5,
        "recompute must not re-stream the resumed prefix; stream caps at max"
    );
    // DISTINF-198: streaming request retains no pollable result.
    assert!(
        sched.poll_result(RequestId(1)).is_none(),
        "streaming request must not retain a pollable result"
    );
}

#[test]
fn populate_spec_draft_tokens_for_eligible_decode_batch() {
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);

    assert!(
        sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 20]),
        "active request must return true"
    );

    let batch = sched.construct_batch().expect("decode batch");
    assert!(batch.is_decode());
    let draft = batch
        .spec_draft_tokens
        .expect("spec_draft_tokens should be Some");
    assert_eq!(draft.len(), 1);
    assert_eq!(draft[0].as_slice(), &[10_i64, 20]);
}

#[test]
fn populate_spec_draft_tokens_multi_decode() {
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[4, 5, 6]));
    // Advance both through prefill.
    let p = sched.construct_batch().expect("prefill");
    let n = p.batch_size();
    sched.advance(&spec_result(
        &sched,
        ExecutionResult {
            sampled_tokens: (0..n).map(|_| smallvec![SampledToken::new(99)]).collect(),
            batch: p,
            ..Default::default()
        },
    ));

    assert!(
        sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 11]),
        "req 1 active → true"
    );
    assert!(
        sched.set_spec_draft_tokens(RequestId(2), smallvec![20_i64, 21]),
        "req 2 active → true"
    );

    let batch = sched.construct_batch().expect("decode batch");
    assert!(batch.is_decode());
    let draft = batch.spec_draft_tokens.expect("should be Some");
    assert_eq!(draft.len(), 2);
    // Verify each row has length k=2.
    for row in &draft {
        assert_eq!(row.len(), 2);
    }
}

#[test]
fn stateless_row_uses_placeholder_drafts() {
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[4, 5, 6]));
    let p = sched.construct_batch().expect("prefill");
    let n = p.batch_size();
    sched.advance(&spec_result(
        &sched,
        ExecutionResult {
            sampled_tokens: (0..n).map(|_| smallvec![SampledToken::new(99)]).collect(),
            batch: p,
            ..Default::default()
        },
    ));

    // Req 2 holds no drafts, as after a preemption resume.
    sched.clear_spec_state(RequestId(2));
    assert!(
        sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 11]),
        "req 1 active → true"
    );

    // Approach A: the batch stays spec-eligible; the stateless row binds
    // the MAGIC sentinel the graph reads as no proposal.
    let batch = sched.construct_batch().expect("decode batch");
    assert!(batch.is_decode());
    let draft = batch
        .spec_draft_tokens
        .expect("carrier built for all rows, not dropped");
    assert_eq!(draft.len(), 2, "one row per sequence");
    assert_eq!(&draft[0][..], &[10, 11], "req1 uses its stored drafts");
    assert_eq!(
        &draft[1][..],
        &[engine_core::MAGIC_DRAFT_TOKEN_ID; 2],
        "req2 placeholder = the no-proposal sentinel"
    );
}

/// Under capture the scheduler must still attach the draft carrier and
/// the k+1 KV reserve the captured spec graph replays against. The
/// state-rollback adapter captures, so withholding the carrier there would
/// leave every decode batch draftless and skip replay entirely.
#[test]
fn spec_under_capture_builds_a_draft_carrier_for_the_state_rollback_adapter() {
    let decode_carrier_for = |model_name: &str| {
        let mut cfg = spec_config(2);
        cfg.enable_graph_capture = true;
        let mut m = model();
        m.name = model_name.into();
        let kv = Arc::new(FakeKV::new(64, m.page_size));
        let mut sched = new_sched(cfg, m, kv, None);
        sched.enqueue(make_req(1, &[1, 2, 3]));
        let prefill = sched.construct_batch().expect("prefill batch");
        let row_count = prefill.batch_size();
        sched.advance(&spec_result(
            &sched,
            ExecutionResult {
                sampled_tokens: (0..row_count)
                    .map(|_| smallvec![SampledToken::new(99)])
                    .collect(),
                batch: prefill,
                ..Default::default()
            },
        ));
        sched.set_spec_draft_tokens(RequestId(1), smallvec![10, 11]);
        let decode = sched.construct_batch().expect("decode batch");
        assert!(decode.is_decode());
        decode.spec_draft_tokens.is_some()
    };

    assert!(
        decode_carrier_for(engine_core::model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY),
        "the state-rollback adapter captures now and needs the carrier"
    );
}

#[test]
fn wrong_k_length_uses_placeholder_drafts() {
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);

    // Stored SpecState has only 1 draft for k=2 → treated as stateless,
    // so the row falls back to placeholder drafts padded to width k.
    assert!(
        sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64]),
        "active request → true even with wrong k"
    );

    let batch = sched.construct_batch().expect("decode batch");
    assert!(batch.is_decode());
    let draft = batch
        .spec_draft_tokens
        .expect("carrier built with placeholder, not dropped");
    assert_eq!(draft.len(), 1);
    assert_eq!(draft[0].len(), 2, "placeholder padded to k=2");
    assert_eq!(
        &draft[0][..],
        &[engine_core::MAGIC_DRAFT_TOKEN_ID; 2],
        "the short state's placeholder is the no-proposal sentinel"
    );
}

#[test]
fn spec_disabled_leaves_draft_tokens_none() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        spec: SpecDecodeConfig {
            enabled: false,
            k: 2,
            algorithm: SpecAlgorithm::Mtp,
            spec_model_path: String::new(),
            spec_mef_path: String::new(),

            ring_rollback: false,
            adaptive_widths: None,
        },
        ..Config::default()
    });
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);

    assert!(
        sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 20]),
        "active request → true"
    );

    let batch = sched.construct_batch().expect("decode batch");
    assert!(batch.is_decode());
    assert!(
        batch.spec_draft_tokens.is_none(),
        "spec disabled → no draft tokens regardless"
    );
}

#[test]
fn spec_state_cleared_on_terminate() {
    let mut sched = make_sched(spec_config(2));
    let id = RequestId(1);
    // max_new_tokens=2: prefill generates 1, decode generates 1 → terminates.
    sched.enqueue(Request {
        id,
        prompt_tokens: smallvec![1, 2, 3],
        generated_tokens: SmallVec::new(),
        processed_prompt_tokens: 0,
        active_end: 0,
        max_new_tokens: 2,
        eos_token_ids: smallvec![],
        ignore_eos: false,
        is_done: false,
        stream: None,
        ..Default::default()
    });
    advance_to_decode(&mut sched, 1);
    assert!(
        sched.set_spec_draft_tokens(id, smallvec![10_i64, 20]),
        "active request → true"
    );
    assert_eq!(sched.spec_state_len(), 1);

    // Advance with a token — 2nd generated token hits max_new_tokens → terminate.
    let batch = sched.construct_batch().expect("decode batch");
    sched.advance(&spec_result(&sched, run_result(batch, &[42])));

    assert_eq!(
        sched.spec_state_len(),
        0,
        "SpecState must be removed on terminate"
    );
}

// ---- Slice 1: validate-first decode restructure ----------
//
// These prove the per-token walk in `advance_decode_sequence` keeps the
// append/stream/termination behavior byte-identical to the pre-change
// "append the whole window, then feed only the first token" shape:
// single-token results are unchanged, multi-token (speculative) results
// append every token up to the first terminator, and a terminator landing
// mid-window drops the tail rather than over-generating past it.
//
// The per-token grammar feed itself is exercised here only structurally: the
// loop calls `advance_grammar_state` for every committed token, ahead of the
// append that detects termination, so a stop token is fed like any other.
// Asserting at the matcher level — that exactly the committed tokens are
// consumed — needs a live `TokenParser`, which requires a real tokenizer +
// compiled grammar that `make_sched`'s fake model does not provide. That
// assertion lands with the grammar-enforced spec path and the llm_fuzz
// gate, where the real submit→prefill path builds the constraint.

#[test]
fn restructure_single_token_decode_appends_and_streams_one() {
    let mut sched = make_sched(spec_config(2));
    let id = RequestId(1);
    let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(id));
    sched.enqueue(Request {
        stream: Some(stream.clone()),
        ..make_req(1, &[1, 2, 3])
    });
    advance_to_decode(&mut sched, 1); // prefill appends + streams token 99

    let batch = sched.construct_batch().expect("decode batch");
    sched.advance(&spec_result(&sched, run_result(batch, &[42])));

    assert_eq!(sched.active_request_count(), 1, "request stays active");
    let generated = sched
        .requests
        .get(id)
        .map(|req| req.generated_tokens.to_vec())
        .expect("active request present");
    assert_eq!(
        generated,
        vec![99, 42],
        "prefill token then exactly one decode token"
    );
    assert_eq!(
        stream.drain_all(),
        vec![99, 42],
        "streamed exactly the appended tokens"
    );
}

#[test]
fn restructure_multi_token_non_grammar_appends_all() {
    let mut sched = make_sched(spec_config(3));
    let id = RequestId(1);
    let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(id));
    sched.enqueue(Request {
        stream: Some(stream.clone()),
        ..make_req(1, &[1, 2, 3])
    });
    advance_to_decode(&mut sched, 1); // prefill appends + streams token 99

    // A multi-token (speculative) committed row with no terminator: the
    // per-token walk must append and stream every token. No grammar
    // constraint, so the per-token grammar feed is a no-op.
    let batch = sched.construct_batch().expect("decode batch");
    let result = ExecutionResult {
        sampled_tokens: vec![smallvec![
            SampledToken::new(42),
            SampledToken::new(43),
            SampledToken::new(44)
        ]]
        .into_iter()
        .collect(),
        batch,
        ..Default::default()
    };
    sched.advance(&spec_result(&sched, result.clone()));

    assert_eq!(sched.active_request_count(), 1, "request stays active");
    let generated = sched
        .requests
        .get(id)
        .map(|req| req.generated_tokens.to_vec())
        .expect("active request present");
    assert_eq!(
        generated,
        vec![99, 42, 43, 44],
        "every token in the window is appended"
    );
    assert_eq!(stream.drain_all(), vec![99, 42, 43, 44]);
}

#[test]
fn restructure_multi_token_stops_at_eos_midwindow_drops_tail() {
    let mut sched = make_sched(spec_config(3));
    let id = RequestId(1);
    let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(id));
    sched.enqueue(Request {
        eos_token_ids: smallvec![43],
        stream: Some(stream.clone()),
        ..make_req(1, &[1, 2, 3])
    });
    advance_to_decode(&mut sched, 1); // prefill token 99 (not EOS)

    // EOS (43) is the middle token of a 3-token window: the walk appends
    // 42, then 43 trips the terminator, so 44 is never appended or streamed.
    let batch = sched.construct_batch().expect("decode batch");
    let result = ExecutionResult {
        sampled_tokens: vec![smallvec![
            SampledToken::new(42),
            SampledToken::new(43),
            SampledToken::new(44)
        ]]
        .into_iter()
        .collect(),
        batch,
        ..Default::default()
    };
    sched.advance(&spec_result(&sched, result.clone()));

    assert_eq!(
        sched.active_request_count(),
        0,
        "EOS mid-window terminates the request"
    );
    // DISTINF-198: streaming request retains no pollable result; the
    // stream below is the authoritative record of committed tokens.
    assert!(
        sched.poll_result(id).is_none(),
        "streaming request must not retain a pollable result"
    );
    assert_eq!(
        stream.drain_all(),
        vec![99, 42, 43],
        "committed tokens stop at EOS (post-EOS token dropped); streamed up to and including EOS, nothing after"
    );
}

/// Nothing else recovers a wedged decoder; unbounded it holds its slot and
/// pages for the life of the process.
#[test]
fn a_stalled_decoder_is_failed_and_its_pages_freed() {
    let cfg = Config {
        max_batch_size: 2,
        decode_stall_timeout_secs: 60,
        ..Config::default()
    };
    let mut sched = make_sched(cfg);
    let (req, stream) = streaming_req_cap(1, &[1, 2, 3], 200, 4096);
    sched.enqueue(req);
    let p = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(p, &[100]));

    // Age past the bound with the token count held still: a wedge.
    let _ = sched.construct_batch();
    sched
        .decode_stall
        .backdate(RequestId(1), std::time::Duration::from_secs(61));

    let _ = sched.construct_batch();
    match stream.error() {
        Some(StreamError::DecodeStalled(msg)) => {
            assert!(
                msg.contains("60"),
                "message must name the bound, got {msg:?}"
            );
        }
        other => panic!("expected DecodeStalled, got {other:?}"),
    }
    assert!(
        !sched.kv_seated_for_test().contains(&RequestId(1)),
        "the stalled decoder's seat and pages must be released",
    );
}

/// A wedged decoder can be the only work left, so the bound must surface a
/// deadline to wake on and be enforceable without a batch.
#[test]
fn a_stalled_decoder_reports_a_deadline_and_is_swept_without_a_batch() {
    let cfg = Config {
        max_batch_size: 2,
        decode_stall_timeout_secs: 90,
        ..Config::default()
    };
    let budget = std::time::Duration::from_secs(cfg.decode_stall_timeout_secs);
    let mut sched = make_sched(cfg);
    assert_eq!(
        sched.next_watchdog_deadline(),
        None,
        "nothing decoding, so an idle loop may wait indefinitely"
    );

    let (req, stream) = streaming_req_cap(1, &[1, 2, 3], 200, 4096);
    sched.enqueue(req);
    let p = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(p, &[100]));
    let _ = sched.construct_batch();

    let deadline = sched
        .next_watchdog_deadline()
        .expect("an active decoder has a deadline");
    assert!(
        deadline <= budget && deadline + std::time::Duration::from_secs(5) > budget,
        "the deadline is the remaining budget, got {deadline:?} against {budget:?}"
    );

    sched
        .decode_stall
        .backdate(RequestId(1), budget + std::time::Duration::from_secs(1));
    assert_eq!(
        sched.next_watchdog_deadline(),
        Some(std::time::Duration::ZERO),
        "an overdue decoder must not make the loop wait at all"
    );

    // No `construct_batch`: the driver's path when nothing can build one.
    sched.sweep_stalled_decoders();
    assert!(
        matches!(stream.error(), Some(StreamError::DecodeStalled(_))),
        "the sweep alone must recover the request, got {:?}",
        stream.error(),
    );
    assert_eq!(
        sched.next_watchdog_deadline(),
        None,
        "the swept request must not leave a deadline behind"
    );
}

/// The bound must not fire on a slow-but-advancing decoder, nor when disabled.
#[test]
fn a_progressing_decoder_is_never_stalled_out() {
    for timeout in [60_u64, 0] {
        let cfg = Config {
            max_batch_size: 2,
            decode_stall_timeout_secs: timeout,
            ..Config::default()
        };
        let mut sched = make_sched(cfg);
        let (req, stream) = streaming_req_cap(1, &[1, 2, 3], 200, 4096);
        sched.enqueue(req);
        let p = sched.construct_batch().expect("prefill");
        sched.advance(&run_result(p, &[100]));

        // Each tick advances the request AND ages the clock past the bound.
        for i in 0..5 {
            let b = sched.construct_batch().expect("decode");
            sched.advance(&run_result(b, &[101 + i]));
            sched
                .decode_stall
                .backdate(RequestId(1), std::time::Duration::from_secs(61));
        }
        let _ = sched.construct_batch();
        assert!(
            stream.error().is_none(),
            "advancing decoder failed at timeout={timeout}: {:?}",
            stream.error(),
        );
    }
}

#[test]
fn set_spec_draft_tokens_rejects_inactive_id() {
    let mut sched = make_sched(spec_config(2));
    // Never-enqueued ID — not in active_requests.
    let rejected = sched.set_spec_draft_tokens(RequestId(999), smallvec![1_i64, 2]);
    assert!(!rejected, "unknown id must return false");
    assert_eq!(sched.spec_state_len(), 0, "no orphan state for unknown id");
}

#[test]
fn set_spec_draft_tokens_rejects_not_yet_activated_id() {
    // Recycle clearing (recycle_to_prefill) is exercised by the two
    // prefill paths in construct_batch/advance:
    //   1. KV-claim failure in construct_batch (prefill admission).
    //   2. Chunked-prefill incomplete in advance.
    // Both are decode-only SpecState no-ops in practice (spec tokens
    // are only stored after decode begins), but are covered defensively.
    // A direct unit-test trigger would require either exhausting KV
    // pages mid-prefill or injecting chunked prefill — both rely on
    // scheduler internals not exposed to tests. The spec_state_cleared_on_*
    // tests above cover the terminate and extend-OOM preempt paths, which
    // are the live exit sites for SpecState.
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    // Before activation, set_spec_draft_tokens must reject.
    let ok = sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 20]);
    assert!(!ok, "not yet active (still in incoming/prefill queue)");
    assert_eq!(sched.spec_state_len(), 0);
}

// ---- Task 11: K+1 KV reserve tests ----------------------------------------

#[test]
fn spec_decode_uses_placeholder_when_missing_spec_state() {
    // Spec enabled, request has no SpecState. Approach A keeps the batch
    // spec-eligible with placeholder drafts; only the KV reserve width
    // becomes k+1.
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);

    // Deliberately do NOT call set_spec_draft_tokens.
    let batch = sched.construct_batch().expect("decode batch");
    assert!(batch.is_decode());
    let draft = batch
        .spec_draft_tokens
        .expect("approach A: placeholder carrier even without SpecState");
    assert_eq!(draft.len(), 1);
    assert_eq!(draft[0].len(), 2, "placeholder width = k");
}

/// A scheduler over a 64-page pool, with the pool to count held pages.
#[allow(clippy::needless_pass_by_value)] // call sites build the model inline
fn sched_with_pool(cfg: Config, m: ModelParams) -> (Scheduler, Arc<UnifiedKvCache>) {
    let kv = Arc::new(UnifiedKvCache::for_scheduler_test(&cfg, &m, 64));
    (Scheduler::new(cfg, &m, kv.clone(), None), kv)
}

fn prompt_of(len: usize) -> Vec<i64> {
    (1..=i64::try_from(len).expect("fits")).collect()
}

/// `model()` under a name with no drafter of its own, so it reads the target cache.
fn no_draft_cache_model() -> ModelParams {
    ModelParams {
        name: "test/no-draft-cache".into(),
        ..model()
    }
}

/// A drafter with a 7-token block at K = `k`, page 16.
fn block_drafter(k: usize) -> (Config, ModelParams) {
    let mut cfg = spec_config(k);
    cfg.spec.algorithm = SpecAlgorithm::Dflash;
    let m = ModelParams {
        name: "modular/MiniMax-M3.1-preview-tp".into(),
        page_size: 16,
        ..model()
    };
    (cfg, m)
}

/// [`sched_with_pool`] over `model()`, serving a drafter whose draft loop
/// writes `K - 1` positions past the verify.
fn draft_loop_sched(cfg: Config) -> (Scheduler, Arc<UnifiedKvCache>) {
    let (mut sched, kv) = sched_with_pool(cfg, model());
    sched.set_k_draft_reach_for_test();
    (sched, kv)
}

/// A verify reserves the draft loop's `K - 1` writes past its `K + 1`.
#[test]
fn mtp_verify_reserves_the_draft_loops_writes() {
    let (mut sched, kv) = draft_loop_sched(spec_config(3));
    sched.enqueue(make_req(1, &prompt_of(124)));
    advance_to_decode(&mut sched, 1);
    assert_eq!(active_pages(&kv, &[1]).len(), 1);

    let batch = sched.construct_batch().expect("spec decode batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 3 });
    assert_eq!(batch.sequences[0].cached_token_count, 124);
    assert_eq!(active_pages(&kv, &[1]).len(), 2);
}

/// A context step reserves the draft loop's writes, because it runs the
/// same fused graph.
#[test]
fn context_step_reserves_the_draft_loops_writes() {
    let (mut sched, kv) = draft_loop_sched(spec_config(3));
    sched.enqueue(make_req(1, &prompt_of(126)));
    advance_to_decode(&mut sched, 1);
    assert_eq!(active_pages(&kv, &[1]).len(), 1);
    sched.force_spec_off_for_test();

    let batch = sched.construct_batch().expect("decode batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Context);
    assert_eq!(batch.sequences[0].cached_token_count, 126);
    assert_eq!(active_pages(&kv, &[1]).len(), 2);
}

/// A prompt row reserves the draft loop's writes, because its spec plan
/// comes after it claims its pages.
#[test]
fn prompt_row_reserves_the_draft_loops_writes() {
    let (mut sched, kv) = draft_loop_sched(spec_config(3));
    sched.enqueue(make_req(1, &prompt_of(127)));
    let batch = sched.construct_batch().expect("prefill batch");
    assert_eq!(batch.sequences[0].active_tokens.len(), 127);
    assert_eq!(active_pages(&kv, &[1]).len(), 2);
}

/// The draft-loop reserve is 0 with spec off and for a block drafter, and
/// else `K - 1`, not more.
#[test]
fn draft_loop_reserve_leaves_other_prompt_rows_alone() {
    let pages_for = |cfg: Config, m: ModelParams, draft_loop: bool, prompt_len: usize| {
        let (mut sched, kv) = sched_with_pool(cfg, m);
        if draft_loop {
            sched.set_k_draft_reach_for_test();
        }
        sched.enqueue(make_req(1, &prompt_of(prompt_len)));
        sched.construct_batch().expect("prefill batch");
        active_pages(&kv, &[1]).len()
    };
    let (block_cfg, block_model) = block_drafter(7);
    let mut spec_off = spec_config(3);
    spec_off.spec.enabled = false;
    assert_eq!(pages_for(spec_off, model(), true, 127), 1, "spec off");
    assert_eq!(
        pages_for(block_cfg, block_model, false, 8),
        1,
        "block drafter"
    );
    assert_eq!(
        pages_for(spec_config(3), model(), true, 125),
        1,
        "K - 1, not more"
    );
}

/// A spec scheduler on a five-page pool whose drafter's draft loop writes
/// `K - 1` positions, with chunked prefill at `budget` and no in-flight
/// batching.
fn five_page_sched(budget: usize) -> (Scheduler, Arc<UnifiedKvCache>) {
    let ts = pool_testing::TestSpec::new()
        .full("kv", 1)
        .max_seq_len(64)
        .max_batch(4);
    let kv = Arc::new(UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(5)));
    let mut cfg = spec_config(3);
    cfg.max_seq_len = 64;
    cfg.enable_prefix_caching = false;
    let m = ModelParams {
        page_size: 16,
        ..model()
    };
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: budget,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = Scheduler::new(cfg, &m, kv.clone(), Some(policy));
    sched.set_k_draft_reach_for_test();
    (sched, kv)
}

/// Runs one step and returns its `(row, cached length)` pairs.
fn step_rows(sched: &mut Scheduler) -> Vec<(u64, usize)> {
    let batch = sched.construct_batch().expect("a batch");
    let rows = batch
        .sequences
        .iter()
        .map(|s| (s.id.0, s.cached_token_count))
        .collect();
    advance_one_token(sched, batch);
    rows
}

/// A continuing chunk counts its draft-loop writes and does not take the
/// running rows' decode reserve.
#[test]
fn a_continuing_chunk_leaves_room_for_its_draft_loop_writes() {
    let (mut sched, kv) = five_page_sched(16);
    sched.enqueue(make_req(1, &prompt_of(14)));
    assert_eq!(step_rows(&mut sched), [(1, 0)]);
    sched.enqueue(make_req(2, &prompt_of(60)));
    assert_eq!(step_rows(&mut sched), [(2, 0)]);
    assert_eq!(step_rows(&mut sched), [(2, 16)]);
    assert_eq!(active_pages(&kv, &[2]).len(), 3);

    assert_eq!(step_rows(&mut sched), [(1, 14)], "the chunk waits");
    assert_eq!(active_pages(&kv, &[2]).len(), 3, "and keeps its pages");
    assert_eq!(step_rows(&mut sched), [(1, 15)]);
    assert_eq!(active_pages(&kv, &[2]).len(), 3);
}

/// A block drafter's verify reserves its block and no draft-loop writes.
#[test]
fn block_drafter_verify_reserve_has_no_draft_loop_term() {
    let (cfg, m) = block_drafter(7);
    let (mut sched, kv) = sched_with_pool(cfg, m);
    sched.enqueue(make_req(1, &prompt_of(16)));
    advance_to_decode(&mut sched, 1);
    assert_eq!(active_pages(&kv, &[1]).len(), 2);

    let batch = sched.construct_batch().expect("spec decode batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 7 });
    assert_eq!(batch.sequences[0].cached_token_count, 16);
    assert_eq!(active_pages(&kv, &[1]).len(), 2);
}

/// A spec scheduler at K = 5 with the adaptive candidates `[1, 5]`.
fn adaptive_width_sched() -> Scheduler {
    let mut cfg = spec_config(5);
    cfg.spec.adaptive_widths = Some(vec![1, 5]);
    let m = model();
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    new_sched(cfg, m, kv, None)
}

#[test]
fn uncached_verify_width_skips_the_union_when_no_lookup_is_needed() {
    let mut score_free = adaptive_width_sched();
    score_free.config.decode_verify_widths = Some(
        r#"[{"batch_start":1,"batch_end":8,"num_tokens":3}]"#
            .parse()
            .expect("valid schedule"),
    );
    let mut per_row = per_row_rung_sched("uncached-union", 1);
    assert!(!score_free.per_row_verify());
    assert!(per_row.per_row_verify());
    start_decoders(&mut per_row, &[(1, 0)]);
    assert!(per_row.set_spec_draft_tokens(RequestId(1), SmallVec::new()));
    per_row.abandon_width_choice();
    let batch = ReadyBatch {
        sequences: smallvec![SequenceInfo {
            id: RequestId(1),
            is_prefilling: false,
            ..Default::default()
        }],
        ..Default::default()
    };

    assert!(batch.is_decode());
    let allocations = count_allocations(|| {
        assert_eq!(score_free.verify_width(&batch), 3);
        assert_eq!(per_row.verify_width(&batch), 0);
    });
    assert_eq!(allocations, 0);

    per_row.config.adaptive_verify_min_batch_size = 2;
    assert!(per_row.set_spec_draft_tokens(RequestId(1), smallvec![1; 5]));
    let allocations = count_allocations(|| {
        assert_eq!(per_row.verify_width(&batch), 5);
    });
    assert_eq!(allocations, 0);
}

#[test]
fn abandoning_a_width_choice_discards_its_unscored_marker() {
    let mut sched = adaptive_width_sched();
    sched.next_verify_width = Some(5);
    sched.pending_width_metrics = Some(PendingWidthMetrics {
        width: 5,
        unscored: true,
    });

    sched.abandon_width_choice();

    assert_eq!(sched.next_verify_width, None);
    assert_eq!(sched.pending_width_metrics, None);
}

#[test]
fn an_all_magic_proposal_counts_only_toward_the_host_budget() {
    const K: usize = 5;
    let mut cfg = spec_config(K);
    cfg.spec.spec_mef_path = per_row_mef_manifest("all-magic");
    let mut sched = make_sched(cfg);
    start_decoders(&mut sched, &[(1, 0)]);
    let magic = smallvec![engine_core::MAGIC_DRAFT_TOKEN_ID; K];
    assert!(sched.set_spec_draft_tokens(RequestId(1), magic));
    let row = SequenceInfo {
        id: RequestId(1),
        is_prefilling: false,
        ..Default::default()
    };
    let batch = ReadyBatch {
        sequences: smallvec![row],
        ..Default::default()
    };

    assert!(sched.per_row_verify());
    let inputs = sched.width_inputs(&batch);
    assert_eq!(inputs.stored_prefix_lens, Some(smallvec![smallvec![K]]));
    let (drafts, placeholder) = sched.drafts_for_row(&batch.sequences[0], K);
    assert!(!placeholder);
    assert_eq!(drafts.as_slice(), [engine_core::MAGIC_DRAFT_TOKEN_ID; K]);
}

/// Seeds the cost table so the narrow width wins at `rows`: width 1
/// at 0.1 s, width 5 at 1.0 s.
fn seed_narrow_width(sched: &mut Scheduler, rows: usize) {
    let costs = [(1_usize, 0.1_f64), (5, 1.0)]
        .iter()
        .map(|&(width, time)| engine_core::CapturedVerifyCost {
            width,
            rows,
            cache_length: 64,
            step_time_s: Some(time),
        })
        .collect::<Vec<_>>();
    sched.set_captured_verify_costs(&costs);
}

/// Boot cost records from `(width, rows)` pairs at a fixed length and
/// time; the round-up reads only the widths and rows.
fn captured_costs(pairs: &[(usize, usize)]) -> Vec<engine_core::CapturedVerifyCost> {
    pairs
        .iter()
        .map(|&(width, rows)| engine_core::CapturedVerifyCost {
            width,
            rows,
            cache_length: 64,
            step_time_s: Some(1.0),
        })
        .collect()
}

/// A spec scheduler whose adaptive floor is `floor`, with `constrained`
/// rows carrying a stale fork that fails at mask-walk time, past a
/// committed prefill.
fn walk_failing_sched(constrained: &[u64], prompts: &[(u64, &[i64])], floor: usize) -> Scheduler {
    let mut cfg = spec_config_with_mef(5, "walk-fails", true);
    cfg.spec.adaptive_widths = Some(vec![1, 5]);
    cfg.adaptive_speculative_min_batch_size = Some(floor);
    let mut sched = make_sched(cfg);
    for id in constrained {
        insert_walk_failing_constraint(&mut sched, *id);
    }
    for (id, prompt) in prompts {
        sched.enqueue(make_req(*id, prompt));
    }
    let prefill = sched.construct_batch().expect("prefill batch");
    sched.advance(&spec_result(
        &sched,
        run_result(prefill, &[i64::from(DRAFTS[0]), 5]),
    ));
    sched
}

/// Inserts the stale grammar fork these tests seed, so the row's mask
/// walk fails and the row leaves after the width choice.
fn insert_walk_failing_constraint(sched: &mut Scheduler, id: u64) {
    let mut runtime = GrammarRuntime::new(Arc::new(ForklessBackend(TokenSeqBackend::new(
        VocabSize(512),
    ))));
    let session = runtime
        .admit(&token_seq_spec(&[
            DRAFTS[0], DRAFTS[1], DRAFTS[2], DRAFTS[0],
        ]))
        .expect("admits");
    sched.grammar_constraints.insert(
        RequestId(id),
        GrammarConstraint {
            // Deliberately stale: a fork that fails at walk time.
            forkable: true,
            ..constraint_of(session)
        },
    );
}

/// With the flag off there is no controller and no width call, so every
/// decode step plans K.
#[test]
fn adaptive_width_off_plans_k_every_step() {
    let mut sched = make_sched(spec_config(5));
    assert!(sched.adaptive_width.is_none());
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    for _ in 0..3 {
        let batch = sched.construct_batch().expect("decode batch");
        assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 5 });
        assert_eq!(sched.next_verify_width, None);
        advance_one_token(&mut sched, batch);
    }
    assert!(sched.adaptive_width.is_none());
}

/// A decode step plans the width the controller chose for its bucket.
#[test]
fn adaptive_width_picks_the_controllers_width() {
    let mut sched = adaptive_width_sched();
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 11, 12, 13, 14]));
    seed_narrow_width(&mut sched, 1);
    let batch = sched.construct_batch().expect("decode batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 1 });
    let carrier = batch
        .spec_draft_tokens
        .as_ref()
        .expect("a verify step carries drafts");
    assert!(
        carrier.iter().all(|row| row.len() == 1),
        "the carrier carries the plan's width, not K"
    );
}

/// A width the cost table does not cover at the step's rows is never
/// chosen: the choice takes the covered widest instead.
#[test]
fn the_choice_skips_a_width_without_a_covering_cost() {
    let mut sched = adaptive_width_sched();
    // Width 1 is cheap at one row, width 5 covers up to eight.
    sched.set_captured_verify_costs(&captured_costs(&[(1, 1), (5, 8)]));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[1, 2, 3]));
    advance_to_decode(&mut sched, 2);
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 11, 12, 13, 14]));
    assert!(sched.set_spec_draft_tokens(RequestId(2), smallvec![10_i64, 11, 12, 13, 14]));
    // Two rows: width 1 has no covering cost there, so the choice
    // takes width 5, whose entry covers the rows.
    let batch = sched.construct_batch().expect("decode batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 5 });
}

/// A boot whose replays timed no narrow width warns and names it, and
/// a fully timed boot does not.
#[test]
fn a_boot_without_a_timed_narrow_width_warns() {
    let mut sched = adaptive_width_sched();
    let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
        sched.set_captured_verify_costs(&captured_costs(&[(5, 8)]));
    });
    assert!(
        logs.contains("no boot replay timed these adaptive widths") && logs.contains("untimed=[1]"),
        "{logs}"
    );
    let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
        sched.set_captured_verify_costs(&captured_costs(&[(1, 8), (5, 8)]));
    });
    assert!(!logs.contains("no boot replay timed"), "{logs}");
}

/// A floor above the widest replica's max rows warns: no step can ever
/// narrow. DP1's widest replica holds the whole batch.
#[test]
fn a_floor_above_the_widest_replicas_rows_warns_dp1() {
    let mut cfg = spec_config(5);
    cfg.spec.adaptive_widths = Some(vec![1, 5]);
    cfg.adaptive_speculative_min_batch_size = Some(9);
    let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
        make_sched(cfg);
    });
    assert!(
        logs.contains("the adaptive floor exceeds the widest replica's max rows")
            && logs.contains("widest_replica_rows=8"),
        "{logs}"
    );
}

/// The floor compares against the widest DP replica's share, not the
/// batch: at DP2 a floor above half the batch already narrows nothing.
#[test]
fn a_floor_above_the_widest_replicas_rows_warns_dp2() {
    let mut m = model();
    m.data_parallel = 2;
    let mut cfg = spec_config(5);
    cfg.spec.adaptive_widths = Some(vec![1, 5]);
    cfg.adaptive_speculative_min_batch_size = Some(5);
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 64,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
        new_sched(cfg, m, kv, Some(policy));
    });
    assert!(
        logs.contains("the adaptive floor exceeds the widest replica's max rows")
            && logs.contains("widest_replica_rows=4"),
        "{logs}"
    );
}

/// With the flag off a captured-width list changes no plan: the choice
/// never runs, so the list is never read.
#[test]
fn captured_widths_do_not_touch_the_flag_off_plan() {
    let mut sched = make_sched(spec_config(5));
    assert!(sched.adaptive_width.is_none());
    sched.set_captured_verify_costs(&captured_costs(&[(1, 1), (5, 8)]));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    for _ in 0..3 {
        let batch = sched.construct_batch().expect("decode batch");
        assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 5 });
        assert_eq!(sched.next_verify_width, None);
        advance_one_token(&mut sched, batch);
    }
}

/// A flag-off decode step runs no width choice and emits no choice line:
/// the debug line lives on the adaptive path only.
#[test]
fn a_flag_off_step_emits_no_width_choice_line() {
    let mut sched = make_sched(spec_config(5));
    assert!(sched.adaptive_width.is_none());
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let logs = engine_core::test_logs::captured_logs(tracing::Level::DEBUG, || {
        for _ in 0..3 {
            let batch = sched.construct_batch().expect("decode batch");
            assert_eq!(sched.next_verify_width, None);
            advance_one_token(&mut sched, batch);
        }
    });
    assert!(
        !logs.contains("adaptive verify width choice"),
        "flag-off steps choose no width: {logs}"
    );
}

/// A construct whose every row fails drops the pending width choice; the
/// histogram rides the same `take()` on the success path.
#[test]
fn a_failed_construct_drops_the_pending_width_choice() {
    let mut sched = walk_failing_sched(&[1, 2], &[(1, &[10, 11]), (2, &[10, 11])], 1);
    // The construct sees one row, so seed the one-row bucket.
    seed_narrow_width(&mut sched, 1);
    // Both rows' mask walks fail, so the construct drops them all and
    // returns `None` after the choice already ran.
    assert!(sched.construct_batch().is_none());
    assert_eq!(
        sched.next_verify_width, None,
        "the arm ran and chose, but a construct that abandons drops the \
             cached width with the pending metrics"
    );
    assert_eq!(
        sched.pending_width_metrics, None,
        "a failed construct is no step, so its choice is dropped"
    );
    assert_eq!(
        sched.last_adaptive_width, None,
        "no width was recorded, so no switch state moved"
    );
}

/// One construct makes one width choice: the probe cadence counts the
/// calls, and the choice reads the batch before the re-plan drops a row
/// (the floor re-filter compensates for what the drops leave behind).
#[test]
fn one_width_choice_per_construct() {
    let probe_interval = 4_usize;
    let mut cfg = spec_config(5);
    cfg.spec.adaptive_widths = Some(vec![1, 5]);
    let m = model();
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    let mut sched = new_sched(cfg, m, kv, None);
    let controller = crate::adaptive_width::AdaptiveVerifyWidth::new(
        &[1, 5],
        false,
        crate::adaptive_width::AdaptiveVerifyWidthParams {
            probe_interval,
            ..crate::adaptive_width::AdaptiveVerifyWidthParams::default()
        },
    );
    sched.adaptive_width = Some(controller);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    seed_narrow_width(&mut sched, 1);

    // probe_interval - 1 choices at the seeded width, then the probe.
    for step in 0..probe_interval {
        let batch = sched.construct_batch().expect("decode batch");
        let expected = if step + 1 == probe_interval { 5 } else { 1 };
        assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: expected });
        advance_one_token(&mut sched, batch);
    }

    // The choice reads the batch before the re-plan loop drops the
    // walk-failing row, so it sees 2 rows and the seeded width.
    let mut strict = walk_failing_sched(&[1], &[(1, &[10, 11]), (2, &[12, 13])], 1);
    let strict_controller = crate::adaptive_width::AdaptiveVerifyWidth::new(
        &[1, 5],
        false,
        crate::adaptive_width::AdaptiveVerifyWidthParams {
            probe_interval,
            ..crate::adaptive_width::AdaptiveVerifyWidthParams::default()
        },
    );
    strict.adaptive_width = Some(strict_controller);
    // The choice runs on the two-row batch, before the walk-failing row
    // is removed, so it reads the 2-3 bucket.
    seed_narrow_width(&mut strict, 2);
    let decode = strict.construct_batch().expect("decode batch");
    assert_eq!(
        decode.sequences.iter().map(|s| s.id).collect::<Vec<_>>(),
        vec![RequestId(2)],
        "the walk-failing row is removed inside the same construct"
    );
    assert_eq!(decode.spec_plan, SpecStepPlan::Verify { k: 1 });
}

/// A removal that drops the widest replica below the adaptive floor runs
/// the step at the widest width: the choice ran at the floor's rows, and
/// below it the floor owns the width.
#[test]
fn a_removal_below_the_floor_runs_the_widest_width() {
    let mut sched = walk_failing_sched(&[1], &[(1, &[10, 11]), (2, &[12, 13])], 2);
    // Two rows is the floor, so the choice runs and takes the seeded
    // narrow width; the walk then removes the only constrained row.
    seed_narrow_width(&mut sched, 2);
    let decode = sched.construct_batch().expect("decode batch");
    assert_eq!(
        decode.sequences.iter().map(|s| s.id).collect::<Vec<_>>(),
        vec![RequestId(2)],
        "the walk-failing row is removed after the choice"
    );
    assert_eq!(decode.spec_plan, SpecStepPlan::Verify { k: 5 });
    let carrier = decode
        .spec_draft_tokens
        .as_ref()
        .expect("a verify step carries drafts");
    assert!(
        carrier.iter().all(|row| row.len() == 5),
        "the carrier carries the width the step runs"
    );
}

/// A removal that takes a covered row leaves the chosen width alone: the
/// re-filter serves a recorded width while any survivor holds K drafts.
#[test]
fn a_removed_covered_row_keeps_the_chosen_width() {
    let mut sched = per_row_adaptive_sched("prv-recap-removal", 1);
    for id in 1..=4 {
        sched.enqueue(make_req(id, &[1, 2, 3]));
    }
    advance_to_decode(&mut sched, 1);
    // Rows 1 and 2 hold K drafts, rows 3 and 4 none.
    for id in 1..=2 {
        assert!(sched.set_spec_draft_tokens(RequestId(id), smallvec![10_i64, 11, 12, 13, 14]));
    }
    for id in 3..=4 {
        sched.clear_spec_state(RequestId(id));
    }
    // Row 1's walk fails, leaving one covered row of three.
    insert_walk_failing_constraint(&mut sched, 1);
    let batch = sched.construct_batch().expect("decode batch");
    assert_eq!(batch_ids(&batch), [2, 3, 4], "the failing row is removed");
    assert_eq!(
        batch.spec_plan,
        SpecStepPlan::Verify { k: 5 },
        "the covered survivor keeps the step's spec at the chosen width"
    );
}

/// The adaptive floor's widening passes the spendable rule: with one
/// stateless row left nothing can spend a verify width, so the widened
/// step verifies nothing, and the re-plan to `Context` drops the
/// verify carrier.
#[test]
fn the_widened_width_keeps_the_spendable_rule() {
    let mut sched = per_row_adaptive_sched("prv-recap-floor", 2);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 11, 12, 13, 14]));
    sched.clear_spec_state(RequestId(2));
    // The choice ran at width 2; the walk then drops the only covered
    // row and the floor widens to K over a stateless survivor.
    insert_walk_failing_constraint(&mut sched, 1);
    let batch = sched.construct_batch().expect("decode batch");
    assert_eq!(batch_ids(&batch), [2], "the failing row is removed");
    assert_eq!(
        batch.spec_plan,
        SpecStepPlan::Context,
        "a widened width the survivors cannot spend takes the context step"
    );
    assert!(
        batch.spec_draft_tokens.is_none(),
        "a context step carries no drafts from the removed row set"
    );
    assert!(
        batch.spec_per_row.is_none(),
        "the stale scores went with the drafts"
    );
    assert!(
        batch.spec_placeholder_rows.is_empty(),
        "no survivor is marked a placeholder"
    );
}

/// Above the floor, a removal that leaves any covered survivor keeps
/// the chosen recorded width.
#[test]
fn a_removal_between_rungs_keeps_the_chosen_width() {
    let mut m = model();
    m.data_parallel = 2;
    let mut cfg = spec_config(5);
    cfg.max_batch_size = 16;
    cfg.spec.spec_mef_path = per_row_mef_manifest("prv-rung-dp2");
    cfg.spec.adaptive_widths = Some(vec![3, 5]);
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 64,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = new_sched(cfg, m, kv, Some(policy));
    let mut rows = Vec::new();
    for id in 1..=5 {
        rows.push((id, 0));
    }
    for id in 6..=10 {
        rows.push((id, 1));
    }
    start_decoders(&mut sched, &rows);
    // Every row holds K drafts, so the choice keeps the widest rung.
    for id in 1..=10 {
        assert!(sched.set_spec_draft_tokens(RequestId(id), drafts_of(id, 5)));
    }
    // The walk removes replica 0's covered row: the survivors still
    // hold K drafts, so the step keeps the chosen width.
    insert_walk_failing_constraint(&mut sched, 1);
    let batch = sched
        .construct_batch()
        .expect("the re-planned decode batch");
    let mut survivors = batch_ids(&batch);
    survivors.sort_unstable();
    assert_eq!(
        survivors,
        [2, 3, 4, 5, 6, 7, 8, 9, 10],
        "the failing row is removed"
    );
    assert_eq!(
        batch.spec_plan,
        SpecStepPlan::Verify { k: 5 },
        "the covered survivors keep the chosen width"
    );
}

/// Below the floor the plan captured only K, so a covered survivor
/// serves K through the re-filter's floor arm.
#[test]
fn a_covered_row_below_the_floor_serves_k() {
    let mut sched = per_row_rung_sched("prv-rung-floor", 5);
    for id in 1..=5 {
        sched.enqueue(make_req(id, &[1, 2, 3]));
    }
    advance_to_decode(&mut sched, 1);
    // Three rows of five hold K drafts; the rest ride as sentinels.
    for id in 1..=3 {
        assert!(sched.set_spec_draft_tokens(RequestId(id), drafts_of(id, 5)));
    }
    for id in 4..=5 {
        sched.clear_spec_state(RequestId(id));
    }
    // The walk removes a covered row: four rows sit below the floor
    // with two covered.
    insert_walk_failing_constraint(&mut sched, 1);
    let batch = sched.construct_batch().expect("the re-planned batch");
    let mut survivors = batch_ids(&batch);
    survivors.sort_unstable();
    assert_eq!(survivors, [2, 3, 4, 5], "the failing row is removed");
    assert_eq!(
        batch.spec_plan,
        SpecStepPlan::Verify { k: 5 },
        "below the floor the plan captured only K, and a covered row spends it"
    );
}

/// Below the floor nothing covered serves nothing: every covered row's
/// walk fails, so the stateless survivors sit below the floor with
/// nothing to spend.
#[test]
fn nothing_covered_below_the_floor_serves_nothing() {
    let mut sched = per_row_rung_sched("prv-rung-zero", 5);
    for id in 1..=5 {
        sched.enqueue(make_req(id, &[1, 2, 3]));
    }
    advance_to_decode(&mut sched, 1);
    for id in 1..=3 {
        assert!(sched.set_spec_draft_tokens(RequestId(id), drafts_of(id, 5)));
    }
    for id in 4..=5 {
        sched.clear_spec_state(RequestId(id));
    }
    for id in 1..=3 {
        insert_walk_failing_constraint(&mut sched, id);
    }
    let batch = sched.construct_batch().expect("the re-planned batch");
    let mut survivors = batch_ids(&batch);
    survivors.sort_unstable();
    assert_eq!(survivors, [4, 5], "the failing rows are removed");
    assert_eq!(
        batch.spec_plan,
        SpecStepPlan::Context,
        "nothing covered below the floor serves no verify width"
    );
}

/// Below the floor with DP padding, one covered row still serves K:
/// the covered row can spend, whatever its replica's padding.
#[test]
fn a_covered_row_below_the_floor_serves_k_under_dp_padding() {
    let mut m = model();
    m.data_parallel = 2;
    let mut cfg = spec_config(5);
    cfg.max_batch_size = 16;
    cfg.spec.spec_mef_path = per_row_mef_manifest("prv-rung-dp-floor");
    cfg.spec.adaptive_widths = Some(vec![3, 5]);
    cfg.adaptive_speculative_min_batch_size = Some(5);
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 64,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = new_sched(cfg, m, kv, Some(policy));
    start_decoders(&mut sched, &[(1, 0), (2, 0), (3, 0), (4, 1)]);
    assert!(sched.set_spec_draft_tokens(RequestId(1), drafts_of(1, 5)));
    for id in 2..=4 {
        sched.clear_spec_state(RequestId(id));
    }
    let batch = sched.construct_batch().expect("decode batch");
    assert_eq!(
        batch.spec_plan,
        SpecStepPlan::Verify { k: 5 },
        "one covered row below the floor serves K"
    );
}

/// A scheduled 0 over covered rows stays 0: the re-filter only snaps down
/// to a recorded width at or below the schedule and never widens it.
#[test]
fn a_scheduled_zero_over_covered_rows_stays_zero() {
    let mut sched = per_row_rung_sched("prv-rung-veto", 1);
    for id in 1..=4 {
        sched.enqueue(make_req(id, &[1, 2, 3]));
    }
    advance_to_decode(&mut sched, 1);
    // Every row holds K drafts, so a spendable fleet still gets no width
    // out of a scheduled 0.
    for id in 1..=4 {
        assert!(sched.set_spec_draft_tokens(RequestId(id), drafts_of(id, 5)));
    }
    let batch = sched.construct_batch().expect("decode batch");
    sched.next_verify_width = Some(0);
    assert!(
        !sched.refilter_chosen_width(&batch),
        "the vetoed width does not move"
    );
    assert_eq!(sched.next_verify_width, Some(0));
    assert_eq!(
        sched.plan_spec_step(&batch),
        SpecStepPlan::Context,
        "a scheduled 0 keeps the context plan"
    );
}

/// The re-filter records the served width, not the choice it re-filtered:
/// the histogram and the switch count read the width that ran, here 0
/// because no row holds K drafts.
#[test]
fn the_refilter_records_the_served_width() {
    let mut sched = per_row_rung_sched("prv-rung-served", 1);
    for id in 1..=4 {
        sched.enqueue(make_req(id, &[1, 2, 3]));
    }
    advance_to_decode(&mut sched, 1);
    for id in 1..=4 {
        sched.clear_spec_state(RequestId(id));
    }
    let batch = sched.construct_batch().expect("decode batch");
    sched.next_verify_width = Some(5);
    sched.pending_width_metrics = Some(PendingWidthMetrics {
        width: 5,
        unscored: true,
    });
    assert!(
        sched.refilter_chosen_width(&batch),
        "zero coverage moves the widest rung"
    );
    assert_eq!(sched.next_verify_width, Some(0));
    assert_eq!(
        sched.pending_width_metrics,
        Some(PendingWidthMetrics {
            width: 0,
            unscored: true,
        }),
        "the metric holds the served width, not the chosen 5"
    );
}

/// Above the floor the re-filter serves the chosen recorded width while
/// any row holds K drafts: draftless rows ride as sentinels.
#[test]
fn a_covered_row_serves_the_chosen_width_over_draftless_rows() {
    let mut sched = per_row_rung_sched("prv-rung-draftless", 1);
    for id in 1..=4 {
        sched.enqueue(make_req(id, &[1, 2, 3]));
    }
    advance_to_decode(&mut sched, 1);
    assert!(sched.set_spec_draft_tokens(RequestId(1), drafts_of(1, 5)));
    for id in 2..=4 {
        sched.clear_spec_state(RequestId(id));
    }
    let batch = sched.construct_batch().expect("decode batch");
    sched.next_verify_width = Some(5);
    assert!(
        !sched.refilter_chosen_width(&batch),
        "the covered row keeps the chosen width over the draftless rows"
    );
    assert_eq!(sched.next_verify_width, Some(5));
    assert_eq!(
        sched.plan_spec_step(&batch),
        SpecStepPlan::Verify { k: 5 },
        "the step runs the chosen width"
    );
}

/// The fallback snaps to the captured union: a scheduled width the ladder
/// does not name still replays.
#[test]
fn the_fallback_snaps_to_the_captured_union() {
    let mut cfg = spec_config(5);
    cfg.spec.spec_mef_path = per_row_mef_manifest("prv-union");
    cfg.spec.adaptive_widths = Some(vec![3, 5]);
    cfg.adaptive_speculative_min_batch_size = Some(1);
    cfg.num_speculative_tokens_per_batch_size = Some(
        r#"[{"batch_start":1,"batch_end":64,"num_tokens":4}]"#
            .parse()
            .expect("a valid schedule"),
    );
    let mut sched = make_sched(cfg);
    for id in 1..=4 {
        sched.enqueue(make_req(id, &[1, 2, 3]));
    }
    advance_to_decode(&mut sched, 1);
    for id in 1..=4 {
        assert!(sched.set_spec_draft_tokens(RequestId(id), drafts_of(id, 5)));
    }
    let batch = sched.construct_batch().expect("decode batch");
    // No choice is cached for the batch the fallback serves, and the
    // schedule's width 4 must snap through the captured union.
    sched.next_verify_width = None;
    assert_eq!(
        sched.plan_spec_step(&batch),
        SpecStepPlan::Verify { k: 4 },
        "the schedule's width 4 is captured and replays"
    );
}

/// A static per-row boot's fallback serves the covered replica's
/// width: a replica with rows and nothing covered budgets zero and
/// does not zero the step.
#[test]
fn a_static_per_row_boot_serves_the_covered_replicas_width() {
    let mut m = model();
    m.data_parallel = 2;
    let mut cfg = spec_config(5);
    cfg.spec.spec_mef_path = per_row_mef_manifest("prv-static-dp2");
    cfg.num_speculative_tokens_per_batch_size = Some(
        r#"[{"batch_start":1,"batch_end":64,"num_tokens":2}]"#
            .parse()
            .expect("a valid schedule"),
    );
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let mut sched = new_sched(cfg, m, kv, None);
    start_decoders(&mut sched, &[(1, 0), (2, 0), (3, 1), (4, 1)]);
    // Replica 0's first row holds K drafts; every other row is
    // stateless, so replica 1 has rows and nothing covered.
    assert!(sched.set_spec_draft_tokens(RequestId(1), drafts_of(1, 5)));
    for id in 2..=4 {
        sched.clear_spec_state(RequestId(id));
    }
    let batch = sched.construct_batch().expect("decode batch");
    assert_eq!(
        batch.spec_plan,
        SpecStepPlan::Verify { k: 2 },
        "the zero-live replica budgets zero; the covered replica spends its width"
    );
}

/// The widening arm's grow can drop a row after the rows were ordered;
/// the step dispatches without it.
#[test]
fn a_widened_grow_drops_the_row_the_manager_forgot() {
    let mut cfg = spec_config_with_mef(5, "widen-grow", true);
    cfg.spec.adaptive_widths = Some(vec![1, 5]);
    cfg.adaptive_speculative_min_batch_size = Some(4);
    cfg.max_seq_len = 256;
    cfg.overlap_enabled = true;
    let mut m = model();
    m.page_size = 16;
    let kv = Arc::new(UnifiedKvCache::for_scheduler_test(&cfg, &m, 0));
    let mut sched = Scheduler::new(cfg, &m, kv.clone(), None);
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    let mut runtime = GrammarRuntime::new(Arc::new(ForklessBackend(TokenSeqBackend::new(
        VocabSize(512),
    ))));
    let session = runtime
        .admit(&token_seq_spec(&[
            DRAFTS[0], DRAFTS[1], DRAFTS[2], DRAFTS[0],
        ]))
        .expect("admits");
    sched.grammar_constraints.insert(
        RequestId(1),
        GrammarConstraint {
            // Deliberately stale: a fork that fails at walk time.
            forkable: true,
            ..constraint_of(session)
        },
    );
    // Every row holds two pages at the seeded width and needs a third one
    // at the widened width, so all three survivors enter the grow.
    for id in 1..=4 {
        sched.enqueue(make_req(id, &[7; 23]));
    }
    let prefill = sched.construct_batch().expect("prefill batch");
    sched.advance(&spec_result(
        &sched,
        run_result(prefill, &[i64::from(DRAFTS[0]); 4]),
    ));
    // Four rows is the floor, so the choice runs narrow; the walk then
    // removes the constrained row and the re-filter widens the step.
    seed_narrow_width(&mut sched, 4);
    // The manager forgets request 3, which is the row a grow reports as
    // `Unknown`: the widening grow drops it before the dispatch.
    let _ = kv.release(RequestId(3), KvRelease::Finish);
    let decode = sched.construct_batch().expect("decode batch");

    assert_eq!(
        batch_ids(&decode),
        [2, 4],
        "the widened grow drops the row the manager forgot"
    );
}

/// A mixed batch keeps the mixed width and consumes no width choice: the
/// next decode construct still sits at the head of the probe cadence.
#[test]
fn mixed_steps_keep_the_mixed_width() {
    let probe_interval = 2_usize;
    let mut cfg = spec_config(5);
    cfg.spec.adaptive_widths = Some(vec![1, 5]);
    let (mut sched, _kv) = mixed_verify_sched_for(cfg, model(), 256);
    sched.set_k_draft_reach_for_test();
    let controller = crate::adaptive_width::AdaptiveVerifyWidth::new(
        &[1, 5],
        false,
        crate::adaptive_width::AdaptiveVerifyWidthParams {
            probe_interval,
            ..crate::adaptive_width::AdaptiveVerifyWidthParams::default()
        },
    );
    sched.adaptive_width = Some(controller);
    sched.config.speculation.mixed_width = 1;
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    sched.enqueue(make_req(2, &prompt_of(127)));
    let mixed = sched.construct_batch().expect("mixed batch");
    assert!(mixed.is_mixed());
    assert_eq!(mixed.spec_plan, SpecStepPlan::Verify { k: 1 });
    sched.advance(&mixed_verify_result(mixed, 5));
    // The mixed construct consumed no choice, so the next decode step is
    // the first call: the seeded width, not the probe.
    seed_narrow_width(&mut sched, 2);
    let decode = sched.construct_batch().expect("decode batch");
    assert!(decode.is_decode());
    assert_eq!(decode.spec_plan, SpecStepPlan::Verify { k: 1 });
}

/// The choice reads the widest DP replica's rows, not the batch's: a
/// batch of 4 rows split 3/1 buckets by 3, so only the 4-7 bucket's
/// seeded width applies.
#[test]
fn dp_width_uses_the_widest_replica() {
    let mut m = model();
    m.data_parallel = 2;
    let mut cfg = spec_config(5);
    cfg.spec.adaptive_widths = Some(vec![1, 5]);
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 64,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = new_sched(cfg, m, kv, Some(policy));
    start_decoders(&mut sched, &[(1, 0), (2, 0), (3, 0), (4, 1)]);
    seed_narrow_width(&mut sched, 3);
    let batch = sched.construct_batch().expect("decode batch");
    assert!(batch.is_decode());
    assert_eq!(batch.batch_size(), 4);
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 1 });
}

/// A row the replica map skips is counted and scored nowhere: the
/// counts are the group lengths, so the choice never reads a group
/// longer than its count.
#[test]
fn an_unmapped_row_counts_nowhere_in_the_width_inputs() {
    let mut m = model();
    m.data_parallel = 2;
    let mut cfg = spec_config(5);
    cfg.spec.spec_mef_path = per_row_mef_manifest("prv-dp2-unmapped");
    cfg.spec.adaptive_widths = Some(vec![1, 5]);
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 64,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = new_sched(cfg, m, kv, Some(policy));
    assert_eq!(sched.config.data_parallel_degree, 2);
    for id in 1..=5 {
        sched.enqueue(make_req(id, &[1, 2, 3]));
    }
    let batch = sched.construct_batch().expect("a batch");
    assert_eq!(batch.batch_size(), 5, "the batch holds every row");
    // The construct binds every row it dispatches; drop one binding
    // so the batch holds a row the map no longer names.
    sched.dp_replicas.remove(&RequestId(5));
    let inputs = sched.width_inputs(&batch);
    let Some(grouped) = &inputs.draft_scores else {
        panic!("a per-row boot groups the scores");
    };
    assert_eq!(
        inputs.replica_rows,
        grouped
            .iter()
            .map(SmallVec::len)
            .collect::<SmallVec<[usize; 4]>>(),
        "the counts are the group lengths"
    );
    assert_eq!(
        inputs.replica_rows.iter().sum::<usize>(),
        4,
        "the unmapped row counts nowhere: {:?}",
        inputs.replica_rows
    );
}

/// Under overlap the step behind another is built before that step's
/// result is recorded, so a width change that lands with A's commit does
/// not reach B, already built, and does reach C.
#[test]
fn overlap_constructs_lag_one_advance() {
    let mut sched = adaptive_width_sched();
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let a = sched.construct_batch().expect("step A");
    let b = sched.construct_batch().expect("step B behind A");
    assert_eq!(
        b.spec_plan,
        SpecStepPlan::Verify { k: 5 },
        "B's width came from the state before A's commit"
    );
    // What A's commit records, seeded by hand: the feed has its own test, and
    // the lag this test pins is the construct order.
    seed_narrow_width(&mut sched, 1);
    sched.advance(&spec_result(&sched, run_result(a, &[50])));
    let c = sched.construct_batch().expect("step C behind B");
    assert_eq!(c.spec_plan, SpecStepPlan::Verify { k: 1 });
}

/// A decode verify step trains the score-free choice: zero acceptance
/// pulls the shares down until the cheaper narrow graph wins.
#[test]
fn a_decode_verify_step_trains_the_controller() {
    let mut sched = adaptive_width_sched();
    // Width 1 costs 0.6 s against width 5's 1.0 s: full shares keep
    // the widest, near-zero shares flip to the narrow one.
    let costs = [(1_usize, 0.6_f64), (5, 1.0)]
        .iter()
        .map(|&(width, time)| engine_core::CapturedVerifyCost {
            width,
            rows: 1,
            cache_length: 64,
            step_time_s: Some(time),
        })
        .collect::<Vec<_>>();
    sched.set_captured_verify_costs(&costs);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    // Full shares keep the widest; zero-acceptance steps train the
    // shares down until the cheaper narrow graph wins.
    let mut batch = sched.construct_batch().expect("decode batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 5 });
    // A score-free export carries no prior: no position is censored.
    assert_eq!(sched.width_inputs(&batch).prior_beta, None);
    for _ in 0..8 {
        let result = spec_result(
            &sched,
            ExecutionResult {
                sampled_tokens: smallvec![smallvec![SampledToken::new(50)]],
                batch,
                ..Default::default()
            },
        );
        sched.advance(&result);
        batch = sched.construct_batch().expect("decode batch");
    }
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 1 });
}

/// A retired step's live timing feeds the controller's cost overlay
/// through the retire wiring: the samples below are a fixture
/// liberty, so the test proves the handoff, not a production flip.
/// With no ladder the controller is absent and an advance records
/// nothing.
#[test]
fn a_retired_step_timing_feeds_the_controller() {
    let mut sched = adaptive_width_sched();
    // Width 1 at 0.1 s beats width 5 at 1.0 s on the boot table.
    seed_narrow_width(&mut sched, 1);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 11, 12, 13, 14]));
    let batch = sched.construct_batch().expect("decode batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 1 });
    // Eight drifted samples at (width 1, rows 1) correct that cell;
    // eight in-band samples at (width 5, rows 1) confirm its boot cost.
    for i in 0..16 {
        let (width, seconds) = if i % 2 == 0 { (1, 1.2) } else { (5, 1.0) };
        let result = spec_result(
            &sched,
            ExecutionResult {
                sampled_tokens: smallvec![smallvec![SampledToken::new(50)]],
                step_timing: Some(engine_core::StepTiming {
                    width,
                    rows: 1,
                    captured: true,
                    seconds,
                }),
                batch: batch.clone(),
                ..Default::default()
            },
        );
        sched.advance(&result);
    }
    let batch = sched.construct_batch().expect("decode batch");
    assert_eq!(
        batch.spec_plan,
        SpecStepPlan::Verify { k: 5 },
        "the drifted live median flipped the choice"
    );

    // The no-ladder half: no controller, so an advance records
    // nothing and the plan stays K.
    let mut plain = make_sched(spec_config(5));
    assert!(plain.adaptive_width.is_none());
    plain.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut plain, 1);
    let batch = plain.construct_batch().expect("decode batch");
    let result = spec_result(
        &plain,
        ExecutionResult {
            sampled_tokens: smallvec![smallvec![SampledToken::new(50)]],
            step_timing: Some(engine_core::StepTiming {
                width: 5,
                rows: 1,
                captured: true,
                seconds: 0.0,
            }),
            batch,
            ..Default::default()
        },
    );
    plain.advance(&result);
    assert!(plain.adaptive_width.is_none());
    let batch = plain.construct_batch().expect("decode batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 5 });
}

/// A mixed verify step never trains the controller: the decode row
/// commits, but the `is_decode()` guard keeps the step out, so a
/// following decode step's choice reads the untrained shares.
#[test]
fn a_mixed_verify_step_does_not_train_the_controller() {
    let mut cfg = spec_config(5);
    cfg.spec.adaptive_widths = Some(vec![1, 5]);
    let (mut sched, _kv) = mixed_verify_sched_for(cfg, model(), 256);
    sched.set_k_draft_reach_for_test();
    sched.config.speculation.mixed_width = 1;
    // `ema_alpha` 1.0: one recorded observation would set the shares
    // outright, so the plan flip below proves the step trained nothing.
    sched.adaptive_width = Some(crate::adaptive_width::AdaptiveVerifyWidth::new(
        &[1, 5],
        false,
        crate::adaptive_width::AdaptiveVerifyWidthParams {
            ema_alpha: 1.0,
            ..crate::adaptive_width::AdaptiveVerifyWidthParams::default()
        },
    ));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    sched.enqueue(make_req(2, &prompt_of(127)));
    let mixed = sched.construct_batch().expect("mixed batch");
    assert!(mixed.is_mixed());
    // The decode row commits only its sampled token, so a recorded
    // observation would zero every share.
    let zero = ExecutionResult {
        sampled_tokens: mixed
            .sequences
            .iter()
            .map(|seq| {
                if seq.is_prefilling {
                    smallvec![SampledToken::new(55)]
                } else {
                    smallvec![SampledToken::new(99)]
                }
            })
            .collect(),
        spec_next_draft_tokens: mixed_verify_result(mixed.clone(), 5).spec_next_draft_tokens,
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        step_timing: None,
        request_errors: Vec::new(),
        batch: mixed,
    };
    sched.advance(&zero);
    // Untrained shares keep the widest on these costs; the mixed
    // step's own zero-acceptance observation would flip the plan to
    // width 1.
    let costs = vec![
        engine_core::CapturedVerifyCost {
            width: 1,
            rows: 2,
            cache_length: 64,
            step_time_s: Some(0.5),
        },
        engine_core::CapturedVerifyCost {
            width: 5,
            rows: 2,
            cache_length: 64,
            step_time_s: Some(1.0),
        },
    ];
    sched.set_captured_verify_costs(&costs);
    let decode = sched.construct_batch().expect("decode batch");
    assert_eq!(decode.spec_plan, SpecStepPlan::Verify { k: 5 });
}

/// With the flag on, a row whose drafts are placeholders leaves both
/// the acceptance counters and the controller's verifications.
#[test]
fn a_placeholder_row_is_not_counted() {
    let mut sched = adaptive_width_sched();
    // `ema_alpha` 1.0: the placeholder step's observation would set
    // the shares outright, so the plan below proves what was counted.
    sched.adaptive_width = Some(crate::adaptive_width::AdaptiveVerifyWidth::new(
        &[1, 5],
        false,
        crate::adaptive_width::AdaptiveVerifyWidthParams {
            ema_alpha: 1.0,
            ..crate::adaptive_width::AdaptiveVerifyWidthParams::default()
        },
    ));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[4, 5, 6]));
    let prefill = sched.construct_batch().expect("prefill");
    let n = prefill.batch_size();
    sched.advance(&spec_result(
        &sched,
        ExecutionResult {
            sampled_tokens: (0..n).map(|_| smallvec![SampledToken::new(99)]).collect(),
            batch: prefill,
            ..Default::default()
        },
    ));
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 11, 12, 13, 14]));
    sched.clear_spec_state(RequestId(2));
    let batch = sched.construct_batch().expect("decode batch");
    assert_eq!(
        batch
            .spec_placeholder_rows
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![false, true],
        "the stateless row is marked"
    );
    let result = spec_result(
        &sched,
        ExecutionResult {
            sampled_tokens: smallvec![
                smallvec![
                    SampledToken::new(50),
                    SampledToken::new(51),
                    SampledToken::new(52),
                    SampledToken::new(53)
                ],
                smallvec![SampledToken::new(99)]
            ],
            batch,
            ..Default::default()
        },
    );
    sched.advance(&result);
    assert_eq!(
        sched.spec_acceptance(),
        SpecAcceptanceCounters {
            samples: 1,
            rows: 1,
            accepted_drafts: 3
        }
    );
    // The placeholder row stays out of the controller's
    // verifications: with it counted, the halved shares would flip
    // the plan to the narrow width on these costs.
    let costs = vec![
        engine_core::CapturedVerifyCost {
            width: 1,
            rows: 2,
            cache_length: 64,
            step_time_s: Some(0.55),
        },
        engine_core::CapturedVerifyCost {
            width: 5,
            rows: 2,
            cache_length: 64,
            step_time_s: Some(1.0),
        },
    ];
    sched.set_captured_verify_costs(&costs);
    let decode = sched.construct_batch().expect("decode batch");
    assert_eq!(
        decode.spec_plan,
        SpecStepPlan::Verify { k: 5 },
        "the placeholder row trained no share"
    );
}

/// A per-row verify step plans the width the live scores imply, and
/// its carrier still binds every proposal.
#[test]
fn a_per_row_step_chooses_by_the_live_scores() {
    let mut cfg = spec_config(5);
    cfg.spec.spec_mef_path = per_row_mef_manifest("prv-record");
    cfg.spec.adaptive_widths = Some(vec![1, 5]);
    let mut sched = make_sched(cfg);
    assert!(
        sched.spec_calibrator.is_some(),
        "the per-row sidecar builds the calibrator"
    );
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    // The seed step stores the scores the next step's drafts carry.
    let batch = sched.construct_batch().expect("the seed batch");
    let mut result = spec_result(&sched, run_result(batch, &[95]));
    result.spec_next_draft_scores =
        Some(Box::new(smallvec![smallvec![10.0, 11.0, 12.0, 13.0, 14.0]]));
    sched.advance(&result);
    // Scores far below the fitted threshold predict rejection, so with
    // width 1 ten times cheaper the per-row choice narrows.
    seed_narrow_width(&mut sched, 1);
    let batch = sched.construct_batch().expect("the per-row verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 1 });
    let drafts = batch.spec_draft_tokens.as_ref().expect("the drafts");
    assert_eq!(drafts[0].len(), 5, "the carrier still binds every proposal");
    let mut result = spec_result(&sched, commit_result(batch.clone(), &[90, 91, 92, 93]));
    result.spec_verify_lengths = Some(smallvec![5]);
    result.spec_next_draft_scores =
        Some(Box::new(smallvec![smallvec![20.0, 21.0, 22.0, 23.0, 24.0]]));
    sched.advance(&result);
    // The step's next scores and the calibrator's coefficients reach
    // the choice through the width inputs.
    let inputs = sched.width_inputs(&batch);
    let scores = inputs.draft_scores.as_ref().expect("the next scores");
    assert_eq!(scores.len(), 1);
    assert_eq!(scores[0][0].as_slice(), [20.0, 21.0, 22.0, 23.0, 24.0]);
    let coeffs = inputs
        .draft_score_coeffs
        .as_ref()
        .expect("the calibrator's coefficients");
    let calibrator = sched.spec_calibrator.as_ref().expect("the calibrator");
    assert_eq!(coeffs.as_slice(), calibrator.coeffs().as_slice());
    assert_eq!(
        inputs.prior_beta,
        Some(calibrator.prior_beta()),
        "the prior reaches the choice beside the coefficients"
    );
}

/// The width inputs read the coefficients the calibrator holds after
/// the step's own observe: a refit inside that observe moves them off
/// the coefficients the batch carried.
#[test]
fn the_width_inputs_follow_the_steps_own_refit() {
    let refit_interval = crate::spec_calibrator::SpecCalibratorParams::default().refit_interval;
    let mut cfg = spec_config(5);
    cfg.spec.spec_mef_path = per_row_mef_manifest("prv-refit");
    cfg.spec.adaptive_widths = Some(vec![1, 5]);
    let mut sched = make_sched(cfg);
    // One row per step: a window of the interval's steps holds few
    // labels, so the refit path needs the gate at one label.
    sched.spec_calibrator = sched.spec_calibrator.take().map(|_| {
        crate::spec_calibrator::SpecCalibrator::new(
            5,
            crate::spec_calibrator::SpecCalibratorParams {
                min_refit_labels: 1,
                ..crate::spec_calibrator::SpecCalibratorParams::default()
            },
        )
    });
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    // The seed step stores the scores the first driven step observes.
    let batch = sched.construct_batch().expect("the seed batch");
    let mut result = spec_result(&sched, run_result(batch, &[95]));
    result.spec_next_draft_scores =
        Some(Box::new(smallvec![smallvec![10.0, 11.0, 12.0, 13.0, 14.0]]));
    sched.advance(&result);

    // Scored steps that accept nothing label position zero a
    // reject, so the asserted step's refit lands off the prior.
    let scored_step = |sched: &mut Scheduler, batch: ReadyBatch, step: u32| {
        let mut result = spec_result(sched, commit_result(batch, &[90]));
        result.spec_verify_lengths = Some(smallvec![5]);
        let head = f32::from(u16::try_from(step).unwrap_or(u16::MAX));
        result.spec_next_draft_scores = Some(Box::new(smallvec![smallvec![
            head,
            head + 1.0,
            head + 2.0,
            head + 3.0,
            head + 4.0
        ]]));
        result
    };
    for step in 1..refit_interval {
        let batch = sched.construct_batch().expect("a verify batch");
        let result = scored_step(&mut sched, batch, step);
        sched.advance(&result);
    }
    // The asserted step's observe is the refit interval's: its
    // coefficients move off the ones the batch carried.
    let batch = sched.construct_batch().expect("the asserted batch");
    let before = batch
        .spec_per_row
        .as_ref()
        .expect("the per-row carrier")
        .score_coeffs
        .clone();
    let result = scored_step(&mut sched, batch.clone(), refit_interval);
    sched.advance(&result);
    let inputs = sched.width_inputs(&batch);
    let coeffs = inputs
        .draft_score_coeffs
        .as_ref()
        .expect("the calibrator's coefficients");
    let calibrator = sched.spec_calibrator.as_ref().expect("the calibrator");
    assert_eq!(coeffs.as_slice(), calibrator.coeffs().as_slice());
    assert_eq!(
        inputs.prior_beta,
        Some(calibrator.prior_beta()),
        "the prior reaches the choice beside the coefficients"
    );
    assert_ne!(
        coeffs.as_slice(),
        before.as_slice(),
        "the refit inside the observe moved the coefficients"
    );
}

/// The boot controller of a per-row export narrows by the live scores:
/// scores that predict rejection win despite full acceptance counts.
#[test]
fn the_boot_controller_narrows_by_the_live_scores() {
    let mut cfg = spec_config(4);
    cfg.spec.spec_mef_path = per_row_mef_manifest("prv-width");
    cfg.spec.adaptive_widths = Some(vec![1, 2, 3, 4]);
    let mut sched = make_sched(cfg);
    let controller = sched.adaptive_width.as_mut().expect("the boot controller");
    let rows = 2;
    let costs = [(1_usize, 1.0_f64), (2, 1.2), (3, 1.4), (4, 1.6)]
        .iter()
        .map(|&(width, time)| engine_core::CapturedVerifyCost {
            width,
            rows,
            cache_length: 64,
            step_time_s: Some(time),
        })
        .collect::<Vec<_>>();
    controller.set_cost_table(&costs);
    // Scores far below the fitted threshold: every draft predicts
    // rejection, so the cheapest width wins.
    let inputs = crate::adaptive_width::WidthStepInputs {
        every_row_scored: true,
        replica_rows: smallvec![rows],
        draft_scores: Some(smallvec![smallvec![
            smallvec![-10.0; 4],
            smallvec![-10.0; 4],
        ]]),
        draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0, 0.0, 0.0]),
        prior_beta: Some(-0.2),
        stored_prefix_lens: Some(smallvec![smallvec![4, 4]]),
    };
    assert_eq!(
        controller.next_step_width(&inputs),
        1,
        "the live scores, not the counts, set the width"
    );
}

/// With the flag off a stateless row counts exactly as before: the
/// counters, the metric input and the placeholder mask all read the
/// pre-change values.
#[test]
fn flag_off_advance_matches_today() {
    let mut sched = make_sched(spec_config(5));
    assert!(sched.adaptive_width.is_none());
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[4, 5, 6]));
    let prefill = sched.construct_batch().expect("prefill");
    let n = prefill.batch_size();
    sched.advance(&spec_result(
        &sched,
        ExecutionResult {
            sampled_tokens: (0..n).map(|_| smallvec![SampledToken::new(99)]).collect(),
            batch: prefill,
            ..Default::default()
        },
    ));
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 11, 12, 13, 14]));
    sched.clear_spec_state(RequestId(2));
    let batch = sched.construct_batch().expect("decode batch");
    assert!(
        batch.spec_placeholder_rows.is_empty(),
        "the flag-off carrier carries no marking"
    );
    let result = spec_result(
        &sched,
        ExecutionResult {
            sampled_tokens: smallvec![
                smallvec![SampledToken::new(50), SampledToken::new(51)],
                smallvec![SampledToken::new(99)]
            ],
            batch,
            ..Default::default()
        },
    );
    sched.advance(&result);
    assert_eq!(
        sched.spec_acceptance(),
        SpecAcceptanceCounters {
            samples: 1,
            rows: 2,
            accepted_drafts: 1
        },
        "the stateless row counts, as before the change"
    );
}

/// A decode verify narrows to the width the schedule gives its row count,
/// still carrying K drafts per row, and under overlap leaves room for the
/// step in flight to have committed a full K + 1.
#[test]
fn block_drafter_verify_takes_the_scheduled_width() {
    let decode_batch_of = |rows: u64| {
        let (mut cfg, m) = block_drafter(7);
        cfg.num_speculative_tokens_per_batch_size = Some(
            r#"[{"batch_start":1,"batch_end":1,"num_tokens":7},
                    {"batch_start":2,"batch_end":64,"num_tokens":4}]"#
                .parse()
                .expect("a valid schedule"),
        );
        let (mut sched, _kv) = sched_with_pool(cfg, m);
        for id in 1..=rows {
            sched.enqueue(make_req(id, &prompt_of(16)));
        }
        advance_to_decode(&mut sched, 1);
        let batch = sched.construct_batch().expect("spec decode batch");
        assert_eq!(batch.sequences.len(), usize::try_from(rows).unwrap());
        (sched, batch)
    };
    let (_, one) = decode_batch_of(1);
    assert_eq!(one.spec_plan, SpecStepPlan::Verify { k: 7 });
    let (mut sched, two) = decode_batch_of(2);
    assert_eq!(two.spec_plan, SpecStepPlan::Verify { k: 4 });
    let reach = sched.spec_draft_reach;
    assert_eq!(sched.spec_reserve_width(&two, two.spec_plan), 4 + 1 + reach);
    sched.overlap_active = true;
    assert_eq!(
        sched.spec_reserve_width(&two, two.spec_plan),
        (7 + 1) + (4 + 1) + reach,
        "the step in flight may have verified all 7"
    );
}

/// A per-row verify step reserves the export's full width: a row may
/// verify up to K drafts whatever average width the plan names.
#[test]
fn a_per_row_verify_reserves_the_export_width() {
    let mut sched = per_row_sched(5, 2, "prv-reserve");
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let batch = sched.construct_batch().expect("the per-row verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 2 });
    let reach = sched.spec_draft_reach;
    assert_eq!(
        sched.spec_reserve_width(&batch, batch.spec_plan),
        5 + 1 + reach,
        "a row may verify all 5 drafts at the average width 2"
    );
}

/// A per-row verify step's KV stamp and decode view carry the export's
/// width: the row may verify up to K drafts whatever the plan names.
#[test]
fn a_per_row_verify_kv_step_takes_the_export_width() {
    let mut sched = per_row_sched(5, 2, "prv-stamp");
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let batch = sched.construct_batch().expect("the per-row verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 2 });
    assert_eq!(
        batch.kv_steps[0].max_lengths[0],
        1 + 5,
        "the stamp queries the row's token plus all 5 drafts"
    );
}

/// A per-row step may accept past the plan's average width: a row that
/// accepts 4 of its 5 drafts at the width-2 plan commits 5 tokens and
/// its KV advances by 5.
#[test]
fn a_per_row_step_commits_a_window_past_the_average_width() {
    let mut sched = per_row_sched(5, 2, "prv-commit");
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let batch = sched.construct_batch().expect("the seed batch");
    sched.advance(&spec_result(&sched, run_result(batch, &[95])));
    let before = sched
        .requests
        .get(RequestId(1))
        .map(|req| req.generated_tokens.len())
        .expect("the row");

    let batch = sched.construct_batch().expect("the per-row verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 2 });
    let cached_before = batch.sequences[0].cached_token_count;
    let mut result = spec_result(&sched, commit_result(batch, &[90, 91, 92, 93, 94]));
    result.spec_verify_lengths = Some(smallvec![5]);
    sched.advance(&result);
    let after = sched
        .requests
        .get(RequestId(1))
        .map(|req| req.generated_tokens.len())
        .expect("the row");
    assert_eq!(after - before, 5, "4 accepted drafts plus the bonus");
    let batch = sched.construct_batch().expect("the next batch");
    assert_eq!(
        batch.sequences[0].cached_token_count - cached_before,
        5,
        "the KV advanced by the committed window"
    );
}

/// A gated per-row step walks and publishes the carrier's width,
/// not the plan's average.
#[test]
fn a_late_masked_per_row_step_pends_the_carrier_width() {
    let mut sched = per_row_sched_late(5, 2, "prv-late");
    sched.set_overlap_active(true);
    sched.set_step_overlap(spec_overlap(false, true));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    sched
        .grammar_constraints
        .insert(RequestId(1), seq_constraint(&[50, 51, 52, 53, 54, 55]));
    let _n = sched.construct_batch().expect("step N");
    // Nothing is in flight: its masks publish right after launch.
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    let n1 = sched.construct_batch().expect("step N+1 behind N");
    assert_eq!(n1.spec_plan, SpecStepPlan::Verify { k: 2 });
    assert!(n1.grammar_mask_gate.is_some());
    let pending = sched.pending_masks.as_ref().expect("the pending walk");
    assert_eq!(pending.k, 5, "the walk masks all K draft positions");
}

/// The decode reserve admission protects covers what the next verify
/// reserves: the drafter's K-set writes, and no trained block.
#[test]
fn decode_reserve_spec_width_matches_the_verify_reserve() {
    let reserve_spec = |sched: &Scheduler| -> Option<KvSpecWidth> {
        match sched.unified_reserve_queries(0).as_slice() {
            [KvDemandQuery::Decode { spec, .. }] => *spec,
            other => panic!("one running row, got {other:?}"),
        }
    };
    let decoding = |cfg: Config, m: ModelParams, draft_loop: bool| {
        let (mut sched, _kv) = sched_with_pool(cfg, m);
        if draft_loop {
            sched.set_k_draft_reach_for_test();
        }
        sched.enqueue(make_req(1, &prompt_of(20)));
        advance_to_decode(&mut sched, 1);
        let batch = sched.construct_batch().expect("decode batch");
        (sched, batch)
    };

    let (block_cfg, block_model) = block_drafter(7);
    for (cfg, m, draft_loop, reach) in [
        (spec_config(3), model(), true, 2),
        (block_cfg, block_model, false, 0),
        (spec_config(3), no_draft_cache_model(), false, 0),
    ] {
        let (mut sched, batch) = decoding(cfg, m, draft_loop);
        let k = sched.config.speculation.k;
        for overlap in [false, true] {
            sched.overlap_active = overlap;
            let w = reserve_spec(&sched).expect("a spec width");
            assert_eq!((w.k as usize, w.overlap, w.reach), (k, overlap, reach));
            if reach > 0 {
                let verify = (k + 1) * if overlap { 2 } else { 1 };
                assert_eq!(
                    verify + w.reach as usize,
                    sched.spec_reserve_width(&batch, SpecStepPlan::Verify { k }),
                    "overlap {overlap}"
                );
            }
        }
    }

    let mut spec_off = spec_config(3);
    spec_off.spec.enabled = false;
    let (sched, _batch) = decoding(spec_off, model(), true);
    assert_eq!(reserve_spec(&sched), None, "spec off");
}

/// A drafter that reads the target cache writes no draft KV, so its prompt
/// rows and verifies reserve only the verify.
#[test]
fn a_drafter_without_its_own_cache_reserves_only_the_verify() {
    let (mut sched, kv) = sched_with_pool(spec_config(3), no_draft_cache_model());
    sched.enqueue(make_req(1, &prompt_of(127)));
    sched.construct_batch().expect("prefill batch");
    assert_eq!(active_pages(&kv, &[1]).len(), 1);

    let (mut sched, kv) = sched_with_pool(spec_config(3), no_draft_cache_model());
    sched.enqueue(make_req(1, &prompt_of(124)));
    advance_to_decode(&mut sched, 1);
    let batch = sched.construct_batch().expect("spec decode batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 3 });
    assert_eq!(batch.sequences[0].cached_token_count, 124);
    assert_eq!(active_pages(&kv, &[1]).len(), 1);
}

/// A mixed verify scheduler at K = `k`, with in-flight batching and chunked prefill at
/// `budget`, for one replica whose drafter writes its own draft cache: the draft loop's
/// `K - 1` writes past the verify. No registry entry declares that drafter at one replica,
/// so the reach is set here.
fn mixed_verify_sched(k: usize, budget: usize) -> (Scheduler, Arc<UnifiedKvCache>) {
    let (mut sched, kv) = mixed_verify_sched_for(spec_config(k), model(), budget);
    sched.set_k_draft_reach_for_test();
    (sched, kv)
}

/// [`mixed_verify_sched`] over `cfg` and `m`.
#[allow(clippy::needless_pass_by_value)] // call sites build the model inline
fn mixed_verify_sched_for(
    cfg: Config,
    m: ModelParams,
    budget: usize,
) -> (Scheduler, Arc<UnifiedKvCache>) {
    let kv = Arc::new(UnifiedKvCache::for_scheduler_test(&cfg, &m, 64));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: budget,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = Scheduler::new(cfg, &m, kv.clone(), Some(policy));
    sched.spec_caps.mixed_verify = true;
    (sched, kv)
}

/// A prompt row in a mixed verify reaches its `k` MAGIC drafts in the KV but ends its state
/// at its chunk; a decode row's window stays whole, and a context step has no drafts.
#[test]
fn a_mixed_verify_prompt_row_ends_its_state_at_its_chunk() {
    let verify = SpecStepPlan::Verify { k: 3 };
    let row = |id: u64, cached: usize, active: usize, prefilling: bool| {
        engine_core::ready_batch::SequenceInfo {
            id: RequestId(id),
            cached_token_count: cached,
            active_tokens: smallvec::smallvec![0; active],
            is_prefilling: prefilling,
            ..engine_core::ready_batch::SequenceInfo::default()
        }
    };
    let prompt = super::unified::kv_batch_row(&row(1, 16, 32, true), verify, 0);
    assert_eq!((prompt.query_len, prompt.discarded_tail), (35, 3));
    assert!(!prompt.speculative);
    let decode = super::unified::kv_batch_row(&row(2, 40, 1, false), verify, 0);
    assert_eq!((decode.query_len, decode.discarded_tail), (4, 0));
    assert!(decode.speculative);
    let context = super::unified::kv_batch_row(&row(1, 16, 32, true), SpecStepPlan::Context, 0);
    assert_eq!((context.query_len, context.discarded_tail), (32, 0));
}

/// Prompt rows in a mixed verify step carry all-MAGIC drafts, so the graph cannot accept past
/// the chunk; decode rows keep their stored drafts.
#[test]
fn mixed_verify_prompt_rows_carry_magic_drafts() {
    let (mut sched, _kv) = mixed_verify_sched(3, 64);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[4, 5, 6]));
    advance_to_decode(&mut sched, 1);
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 11, 12]));
    sched.enqueue(make_req(3, &[7, 8, 9, 10]));

    let batch = sched.construct_batch().expect("mixed batch");
    assert!(batch.is_mixed(), "decode rows plus a prompt");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 3 });
    let drafts = batch
        .spec_draft_tokens
        .as_ref()
        .expect("verify carries drafts");
    for (seq, row) in batch.sequences.iter().zip(drafts) {
        let expected: &[i64] = match seq.id.0 {
            1 => &[10, 11, 12],
            2 => &[7, 8, 9],
            3 => &[engine_core::MAGIC_DRAFT_TOKEN_ID; 3],
            other => panic!("unexpected row {other}"),
        };
        assert_eq!(&row[..], expected, "row {}", seq.id.0);
    }
}

/// A step narrower than K verifies the leading drafts a decode row
/// stored, not the last-token fill.
#[test]
fn a_narrow_verify_takes_a_prefix_of_stored_drafts() {
    let (mut sched, _kv) = mixed_verify_sched(3, 64);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 11, 12]));
    let mut seq = decode_seq(1);
    assert_eq!(&sched.draft_tokens_to_verify_for(&seq, 1)[..], &[10]);
    assert_eq!(
        &sched.draft_tokens_to_verify_for(&seq, 3)[..],
        &[10, 11, 12]
    );
    seq.is_prefilling = true;
    assert_eq!(
        &sched.draft_tokens_to_verify_for(&seq, 1)[..],
        &[engine_core::MAGIC_DRAFT_TOKEN_ID]
    );
}

/// A prompt row in a mixed verify step reserves the pages its `k` MAGIC drafts are written to,
/// not only the draft loop's.
#[test]
fn mixed_verify_prompt_row_reserves_its_drafts() {
    for mixed_verify in [false, true] {
        let (mut sched, kv) = mixed_verify_sched(3, 256);
        sched.spec_caps.mixed_verify = mixed_verify;
        sched.enqueue(make_req(1, &prompt_of(126)));
        let batch = sched.construct_batch().expect("prefill");
        assert_eq!(batch.sequences[0].active_tokens.len(), 126);
        let expected = if mixed_verify { 2 } else { 1 };
        assert_eq!(
            active_pages(&kv, &[1]).len(),
            expected,
            "mixed_verify={mixed_verify}"
        );
    }
}

/// Mixed verify adds the larger of the verify width and the draft loop to the drafter's reach.
#[test]
fn prompt_row_reach_covers_the_magic_drafts_only_under_mixed_verify() {
    let (mut mtp, _kv) = mixed_verify_sched(3, 64);
    assert_eq!(mtp.prompt_row_reach(), 3, "max(K, K - 1)");
    mtp.config.speculation.mixed_width = 1;
    assert_eq!(mtp.prompt_row_reach(), 2, "max(1, K - 1)");
    mtp.spec_caps.mixed_verify = false;
    assert_eq!(mtp.prompt_row_reach(), 2, "the draft loop's K - 1");

    let (cfg, m) = block_drafter(7);
    let (mut block, _kv) = sched_with_pool(cfg, m);
    assert_eq!(block.prompt_row_reach(), 7, "the block");
    block.spec_caps.mixed_verify = true;
    assert_eq!(block.prompt_row_reach(), 7 + 7, "block + K MAGIC drafts");
    block.config.speculation.mixed_width = 2;
    assert_eq!(block.prompt_row_reach(), 7 + 2, "block + the mixed width");
}

/// Under mixed verify a continuing chunk waits when its MAGIC drafts need a page that only
/// another row's decode reserve holds.
#[test]
fn a_continuing_chunk_leaves_room_for_its_magic_drafts() {
    for mixed_verify in [false, true] {
        let (mut sched, _kv) = five_page_sched(23);
        sched.spec_caps.mixed_verify = mixed_verify;
        sched.enqueue(make_req(1, &prompt_of(13)));
        assert_eq!(step_rows(&mut sched), [(1, 0)]);
        sched.enqueue(make_req(2, &prompt_of(50)));
        assert_eq!(step_rows(&mut sched), [(2, 0)]);
        let next = if mixed_verify { [(1, 13)] } else { [(2, 23)] };
        assert_eq!(step_rows(&mut sched), next, "mixed_verify={mixed_verify}");
    }
}

/// A mixed verify result: decode rows accept two drafts, prompt rows none, and every row flows
/// back `k` drafts `[70 + row; k]`.
fn mixed_verify_result(batch: ReadyBatch, k: usize) -> ExecutionResult {
    let sampled_tokens = batch
        .sequences
        .iter()
        .map(|seq| {
            if seq.is_prefilling {
                smallvec![SampledToken::new(55)]
            } else {
                smallvec![
                    SampledToken::new(99),
                    SampledToken::new(100),
                    SampledToken::new(101)
                ]
            }
        })
        .collect();
    let spec_next_draft_tokens = Some(
        (0..batch.batch_size())
            .map(|row| smallvec![70 + i64::try_from(row).unwrap(); k])
            .collect(),
    );
    ExecutionResult {
        batch,
        sampled_tokens,
        request_errors: Vec::new(),
        spec_next_draft_tokens,
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        step_timing: None,
    }
}

/// Under mixed verify a prompt row commits one token on its final chunk (none on a partial
/// one) and seeds drafts from flow-back; a decode row commits its accepted window.
#[test]
fn mixed_verify_advance_commits_one_token_per_prompt_row() {
    const K: usize = 3;
    for (prompt_len, budget) in [(4, 64), (100, 16)] {
        let (mut sched, _kv) = mixed_verify_sched(K, budget);
        sched.enqueue(make_req(1, &[1, 2, 3]));
        advance_to_decode(&mut sched, 1);
        let prompt: Vec<i64> = (0..prompt_len).collect();
        sched.enqueue(make_req(2, &prompt));

        let batch = sched.construct_batch().expect("mixed batch");
        assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: K });
        let row = row_of(&batch, 2);
        let chunk = batch.sequences[row].active_tokens.len();
        let final_chunk = chunk == prompt.len();
        sched.advance(&mixed_verify_result(batch, K));

        let decode_generated = sched
            .requests
            .get(RequestId(1))
            .map(|r| r.generated_tokens.len())
            .expect("decode row active");
        assert_eq!(decode_generated, 4, "1 prefill token + 3 committed");
        let prompt_state = |r: &Request| (r.generated_tokens.len(), r.processed_prompt_tokens);
        let drafts = sched
            .requests
            .state(RequestId(2))
            .and_then(|s| s.spec.as_ref())
            .map(|s| s.draft_tokens_to_verify.to_vec());
        if final_chunk {
            let state = sched
                .requests
                .get(RequestId(2))
                .map(prompt_state)
                .expect("prompt row decoding");
            assert_eq!(state, (1, prompt.len()), "one token, whole prompt");
            let seeded = 70 + i64::try_from(row).unwrap();
            assert_eq!(drafts, Some(vec![seeded; K]), "flow-back seeds drafts");
        } else {
            let state = sched
                .requests
                .get_queued(RequestId(2))
                .map(prompt_state)
                .expect("prompt row back in the prefill queue");
            assert_eq!(state, (0, chunk), "a partial chunk commits no token");
            assert_eq!(drafts, None, "a partial chunk keeps no drafts");
        }
    }
}

/// The tokens a verify step feeds the graph: each row's active tokens plus
/// its `k` drafts.
fn verify_tokens(batch: &ReadyBatch, rows: std::ops::Range<usize>, k: usize) -> usize {
    batch.sequences[rows.clone()]
        .iter()
        .map(|seq| seq.active_tokens.len())
        .sum::<usize>()
        + k * rows.len()
}

/// A mixed verify step whose prompt chunk fills the budget stays inside the boot check's charge
/// (`routed_expert_rows_charged`), drafts included.
#[test]
fn mixed_verify_step_fits_the_charged_token_budget() {
    const K: usize = 3;
    const BUDGET: usize = 64;
    let (mut sched, _kv) = mixed_verify_sched(K, BUDGET);
    let max_batch_size = sched.config.max_batch_size;
    for id in 1..=4 {
        sched.enqueue(make_req(id, &[1, 2, 3]));
    }
    let prefill = sched.construct_batch().expect("prefill");
    assert_eq!(prefill.batch_size(), 4);
    advance_one_token(&mut sched, prefill);
    sched.enqueue(make_req(5, &prompt_of(200)));

    let batch = sched.construct_batch().expect("mixed batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: K });
    assert_eq!(
        batch.input_token_count(),
        BUDGET,
        "the chunk fills what the decode rows leave"
    );
    let step = verify_tokens(&batch, 0..batch.batch_size(), K);
    assert!(
        step <= BUDGET + K * max_batch_size,
        "a {step}-token step overruns the charged {}",
        BUDGET + K * max_batch_size
    );
}

/// A replica with a full prefill chunk verifies at the batch's one width beside a decode-only
/// sibling, and must still fit the compiled per-replica grid.
#[test]
fn mixed_verify_dp_replica_fits_the_compiled_per_replica_grid() {
    const K: usize = 3;
    const BUDGET: usize = 128;
    let mut m = model();
    m.data_parallel = 2;
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: BUDGET,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = new_sched(
        Config {
            enable_prefix_caching: false,
            ..spec_config(K)
        },
        m,
        kv,
        Some(policy),
    );
    sched.spec_caps.mixed_verify = true;
    let max_batch_size = sched.config.max_batch_size;
    let per_replica_grid = usize::midpoint(BUDGET, K * max_batch_size);
    for (id, replica) in [(1, 0), (2, 0), (3, 1), (4, 1)] {
        sched.enqueue(make_req(id, &[1, 2, 3]));
        sched.dp_replicas.insert(RequestId(id), replica);
    }
    while let Some(batch) = sched.construct_batch() {
        let decoding = batch.is_decode();
        advance_one_token(&mut sched, batch);
        if decoding {
            break;
        }
    }
    sched.enqueue(make_req(5, &prompt_of(200)));
    sched.dp_replicas.insert(RequestId(5), 0);

    let batch = sched.construct_batch().expect("mixed batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: K });
    let splits = batch.data_parallel_splits.clone();
    assert_eq!(splits.as_slice(), [0, 3, 5], "replica 0: 2 decode + prompt");
    let replica0 = &batch.sequences[splits[0]..splits[1]];
    assert!(replica0.iter().any(|seq| seq.is_prefilling));
    assert_eq!(
        replica0
            .iter()
            .map(|seq| seq.active_tokens.len())
            .sum::<usize>(),
        BUDGET.div_ceil(2),
        "the chunk fills replica 0's budget"
    );
    assert!(
        batch.sequences[splits[1]..splits[2]]
            .iter()
            .all(|seq| !seq.is_prefilling),
        "replica 1 is decode-only"
    );
    for replica in 0..2 {
        let step = verify_tokens(&batch, splits[replica]..splits[replica + 1], K);
        assert!(
            step <= per_replica_grid,
            "replica {replica} feeds {step} tokens, past the {per_replica_grid}-token grid"
        );
    }
}

/// A DP2 spec scheduler with three decode rows on replica 0, one on
/// replica 1, and a queued `prompt` on replica 0.
fn spec_dp2_with_a_prompt(
    mixed_verify: bool,
    in_flight: bool,
    vision_mef: bool,
    prompt: Request,
) -> Scheduler {
    let policy = spec_dp2_policy(in_flight);
    spec_dp2_with_a_prompt_under(policy, mixed_verify, vision_mef, prompt)
}

/// The CLI's flag-off default: in-flight batching alone leaves arrival
/// order off, so mixed verify's term carries these fixtures.
fn spec_dp2_policy(in_flight: bool) -> DefaultSchedulingPolicy {
    DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 128,
        enable_in_flight_batching: in_flight,
        ..DefaultSchedulingConfig::default()
    })
}

/// [`spec_dp2_with_a_prompt`] scheduling through `policy`.
fn spec_dp2_with_a_prompt_under(
    policy: DefaultSchedulingPolicy,
    mixed_verify: bool,
    vision_mef: bool,
    prompt: Request,
) -> Scheduler {
    let mut sched = spec_dp2_under(policy, mixed_verify, vision_mef);
    start_decoders(&mut sched, &[(1, 0), (2, 0), (3, 0), (4, 1)]);
    let id = prompt.id;
    sched.enqueue(prompt);
    sched.dp_replicas.insert(id, 0);
    sched
}

/// The scheduler of [`spec_dp2_with_a_prompt_under`] with no request yet.
fn spec_dp2_under(
    policy: DefaultSchedulingPolicy,
    mixed_verify: bool,
    vision_mef: bool,
) -> Scheduler {
    spec_dp2_sized(policy, mixed_verify, vision_mef, 256, 256)
}

/// [`spec_dp2_under`] over a `pages`-page pool, serving up to
/// `max_seq_len` tokens a request.
fn spec_dp2_sized(
    policy: DefaultSchedulingPolicy,
    mixed_verify: bool,
    vision_mef: bool,
    pages: usize,
    max_seq_len: usize,
) -> Scheduler {
    let mut m = model();
    m.data_parallel = 2;
    let kv = Arc::new(FakeKV::new(pages, m.page_size));
    let mut config = Config {
        enable_prefix_caching: false,
        max_seq_len,
        ..spec_config(3)
    };
    if vision_mef {
        config.vision_mef_path = "vision.mef".into();
    }
    let mut sched = new_sched(config, m, kv, Some(policy));
    sched.spec_caps.mixed_verify = mixed_verify;
    sched.spec_caps.sampled_rows = true;
    sched
}

/// A DP1 scheduler whose drafter reads each position's successor, so a
/// prompt boundary replays its last cached token (as a GLM-5.x MTP export
/// sets `successor_replay`), at K = 5, `seats` seats and a `budget`-token
/// prefill budget, mixed verify per `mixed_verify`, in-flight batching per
/// `in_flight`, and `decoders` rows decoding.
fn replay_dp1_sched(
    mixed_verify: bool,
    in_flight: bool,
    decoders: u64,
    budget: usize,
    seats: usize,
) -> Scheduler {
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: budget,
        enable_in_flight_batching: in_flight,
        ..DefaultSchedulingConfig::default()
    });
    replay_dp1_under(policy, mixed_verify, decoders, seats)
}

/// [`replay_dp1_sched`] scheduling through `policy`.
fn replay_dp1_under(
    policy: DefaultSchedulingPolicy,
    mixed_verify: bool,
    decoders: u64,
    seats: usize,
) -> Scheduler {
    let m = model();
    let config = Config {
        max_batch_size: seats,
        max_seq_len: 32_768,
        ..spec_config(5)
    };
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let mut sched = new_sched(config, m, kv, Some(policy));
    sched.spec_caps.mixed_verify = mixed_verify;
    sched.decoder.successor_replay = true;
    let rows: Vec<_> = (1..=decoders).map(|id| (id, 0)).collect();
    start_decoders(&mut sched, &rows);
    // A narrow budget chunks the decoders' own prompts, so run every row
    // to its decode step.
    let mut decoding = 0;
    while decoding < rows.len() {
        let batch = sched
            .construct_batch()
            .expect("every decoder reaches decode");
        if batch.is_decode() {
            decoding = batch.batch_size();
        }
        advance_one_token(&mut sched, batch);
    }
    sched
}

/// Admits request `id` on `replica` for each pair and runs it to its first
/// decode step.
fn start_decoders(sched: &mut Scheduler, rows: &[(u64, usize)]) {
    for &(id, replica) in rows {
        sched.enqueue(make_req(id, &[1, 2, 3]));
        sched.dp_replicas.insert(RequestId(id), replica);
    }
    while let Some(batch) = sched.construct_batch() {
        let decoding = batch.is_decode();
        advance_one_token(sched, batch);
        if decoding {
            break;
        }
    }
}

/// Asserts that every decode row of `batch` verifies `own(request)` and
/// every prompt row `k` MAGIC drafts.
fn assert_carrier(batch: &ReadyBatch, k: usize, own: impl Fn(u64) -> SmallVec<[i64; 4]>) {
    let drafts = batch.spec_draft_tokens.as_ref().expect("a verify carrier");
    for (row, seq) in batch.sequences.iter().enumerate() {
        let expected = if seq.is_prefilling {
            smallvec![engine_core::MAGIC_DRAFT_TOKEN_ID; k]
        } else {
            own(seq.id.0)
        };
        assert_eq!(drafts[row], expected, "row {row} (request {})", seq.id.0);
    }
}

/// Request `id`'s `k` stored drafts, distinct from every other request's.
fn drafts_of(id: u64, k: usize) -> SmallVec<[i64; 4]> {
    (0..i64::try_from(k).unwrap())
        .map(|d| 10 * i64::try_from(id).unwrap() + d)
        .collect()
}

/// Under mixed verify, DP2 keeps every replica's decode rows beside a
/// prompt chunk and verifies them, with or without a vision MEF.
#[test]
fn dp2_mixes_decode_rows_under_mixed_verify() {
    for vision_mef in [false, true] {
        let mut sched = spec_dp2_with_a_prompt(true, true, vision_mef, make_req(5, &prompt_of(40)));
        let batch = sched.construct_batch().expect("mixed batch");
        assert!(batch.is_mixed(), "vision_mef={vision_mef}");
        assert_eq!(batch.batch_size(), 5, "vision_mef={vision_mef}");
        assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 3 });
    }
}

/// A DP2 mixed batch is sorted by replica after its rows are chosen, so
/// every per-row vector must follow the sort: a decode row verifies its
/// own drafts and a prompt row only MAGIC drafts, wherever the prompts sit.
#[test]
fn dp2_mixed_verify_carrier_follows_the_replica_sort() {
    for prompt_replicas in [&[1_usize][..], &[0, 1]] {
        let mut sched = spec_dp2_with_a_prompt(true, true, false, make_req(5, &prompt_of(40)));
        sched.dp_replicas.insert(RequestId(5), prompt_replicas[0]);
        if let Some(&replica) = prompt_replicas.get(1) {
            sched.enqueue(make_req(6, &prompt_of(40)));
            sched.dp_replicas.insert(RequestId(6), replica);
        }
        let own = |id: u64| drafts_of(id, 3);
        for id in 1..=4 {
            assert!(sched.set_spec_draft_tokens(RequestId(id), own(id)));
        }
        let batch = sched.construct_batch().expect("mixed batch");
        assert!(batch.is_mixed(), "prompts on {prompt_replicas:?}");
        assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 3 });
        let prompts = batch.sequences.iter().filter(|s| s.is_prefilling).count();
        assert_eq!(
            prompts,
            prompt_replicas.len(),
            "prompts on {prompt_replicas:?}"
        );
        assert_carrier(&batch, 3, own);
    }
}

/// A block drafter's spec config at K = `k` with the mixed verify flag set.
fn dspark_mixed_config(k: usize) -> Config {
    let mut config = Config {
        enable_prefix_caching: false,
        enable_spec_decode_mixed_batches: true,
        ..spec_config(k)
    };
    config.spec.algorithm = SpecAlgorithm::Dspark;
    config
}

/// A DP2 block drafter with mixed verify verifies a prompt chunk at K
/// beside both replicas' decode rows, with the block beside its MAGIC drafts.
#[test]
fn dp2_dspark_verifies_a_mixed_batch() {
    const K: usize = 7;
    let mut m = model();
    m.name = "modular/MiniMax-M3.1-preview-ep8-dp8".into();
    m.data_parallel = 2;
    m.spec_mixed_verify = engine_core::model_registry::params_for_id(&m.name)
        .expect("registered")
        .spec_mixed_verify;
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let policy = spec_dp2_policy(true);
    let mut sched = new_sched(dspark_mixed_config(K), m, kv, Some(policy));
    assert!(sched.spec_caps.mixed_verify);
    assert_eq!(
        sched.prompt_row_reach(),
        2 * K,
        "the block + K MAGIC drafts"
    );
    start_decoders(&mut sched, &[(1, 0), (2, 0), (3, 1)]);
    let own = |id: u64| drafts_of(id, K);
    for id in 1..=3 {
        assert!(sched.set_spec_draft_tokens(RequestId(id), own(id)));
    }
    // On replica 1, the prompt row sorts between the decode rows.
    sched.enqueue(make_req(4, &prompt_of(40)));
    sched.dp_replicas.insert(RequestId(4), 1);
    let batch = sched.construct_batch().expect("mixed batch");
    assert!(batch.is_mixed());
    assert_eq!(batch.batch_size(), 4);
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: K });
    assert_carrier(&batch, K, own);
}

fn m31_late_scheduler(tag: &str) -> Scheduler {
    let mut m = model();
    m.name = "modular/MiniMax-M3.1-preview-ep8-dp8".into();
    m.data_parallel = 2;
    m.spec_mixed_verify = engine_core::model_registry::params_for_id(&m.name)
        .expect("registered")
        .spec_mixed_verify;
    let mut config = dspark_mixed_config(7);
    config.overlap_enabled = true;
    config.spec.spec_mef_path = spec_mef_manifest(tag, false, true);
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let policy = spec_dp2_policy(true);
    let mut sched = new_sched(config, m, kv, Some(policy));
    start_decoders(&mut sched, &[(1, 0)]);
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![50; 7]));
    sched
        .grammar_constraints
        .insert(RequestId(1), seq_constraint(&[50; 20]));
    sched.set_overlap_active(true);
    sched.set_step_overlap(spec_overlap(true, true));
    sched
}

#[test]
fn m31_dp2_decode_grammar_keeps_late_overlap() {
    let mut sched = m31_late_scheduler("m31-decode-late");
    assert_eq!(sched.unified.replicas, 2);
    let _prior = sched.construct_batch().expect("predecessor");
    // Nothing is in flight: its masks publish right after launch.
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    assert!(sched.grammar_row_chains(RequestId(1)));
    let next = sched.construct_batch().expect("overlapped decode");
    assert!(next.is_decode());
    assert_eq!(next.spec_plan, SpecStepPlan::Verify { k: 7 });
    assert!(next.grammar_mask_gate.is_some());
    assert!(next.spec_bitmasks.is_none());
}

/// A grammar prompt beside a grammar row in flight rides the mixed verify
/// step behind it: the prompt row's position-0 mask, from its live
/// matcher, is published with the decode row's window once the step in
/// flight commits.
#[test]
fn m31_dspark_mixed_grammar_verifies_with_the_live_prompt_mask() {
    const K: usize = 7;
    let mut sched = m31_late_scheduler("m31-mixed-grammar");
    let prior = sched.construct_batch().expect("predecessor");
    // Nothing is in flight: its masks publish right after launch.
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    sched.enqueue(make_req(2, &prompt_of(40)));
    sched.dp_replicas.insert(RequestId(2), 1);
    sched
        .grammar_constraints
        .insert(RequestId(2), seq_constraint(&[60, 61]));

    let batch = sched
        .construct_batch()
        .expect("the mixed grammar batch launches behind its predecessor");
    assert!(batch.is_mixed());
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: K });
    assert!(batch.spec_bitmasks.is_none());
    let late = Arc::clone(batch.grammar_mask_gate.as_ref().expect("gated masks"));
    commit_spec(&mut sched, prior, &[&[50]]);
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    let masks = late.take(Duration::ZERO).expect("published");
    let row = row_of(&batch, 2);
    let live = masks[row][0].as_ref().expect("live prompt mask");
    assert!(mask_allows(live, 60));
    assert!(!mask_allows(live, 61));
    assert!(masks[row][1..].iter().all(Option::is_none));
    assert!(masks[row_of(&batch, 1)][0].is_some());
}

/// Publication masks a prompt row from its live matcher, as any row,
/// and never walks its placeholder drafts.
#[test]
fn late_publication_masks_a_prompt_row_from_its_live_matcher() {
    for k in [0, 2] {
        let (mut sched, prior, next) = late_mask_cohort(&format!("late-prompt-row-{k}"));
        commit_spec(&mut sched, prior, &[&[50], &[60]]);
        let pending = sched.pending_masks.as_mut().unwrap();
        pending.prefilling[0] = true;
        pending.k = k;
        let late = next.grammar_mask_gate.as_ref().unwrap();
        assert_eq!(sched.publish_grammar_masks(), Some(true));
        let masks = late.take(Duration::ZERO).unwrap();
        assert_eq!(masks[0].len(), k + 1);
        let live = masks[0][0].as_ref().expect("the live mask");
        assert!(mask_allows(live, 51) && !mask_allows(live, 52), "k {k}");
        assert!(masks[0][1..].iter().all(Option::is_none), "k {k}");
    }
}

/// A block drafter's DP8 scheduler at K = 7 under mixed verify, with one decoder per replica
/// bound out of replica order and a 40-token prompt queued on replica 5.
fn dspark_dp8_with_a_prompt() -> Scheduler {
    let mut m = model();
    m.name = "modular/MiniMax-M3.1-preview-ep8-dp8".into();
    m.data_parallel = 8;
    m.spec_mixed_verify = engine_core::model_registry::params_for_id(&m.name)
        .expect("registered")
        .spec_mixed_verify;
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let config = Config {
        max_batch_size: 16,
        ..dspark_mixed_config(7)
    };
    let policy = spec_dp2_policy(true);
    let mut sched = new_sched(config, m, kv, Some(policy));
    assert_eq!(sched.unified.replicas, 8);
    assert!(sched.spec_caps.mixed_verify);
    start_decoders(
        &mut sched,
        &[
            (1, 3),
            (2, 7),
            (3, 0),
            (4, 5),
            (5, 1),
            (6, 6),
            (7, 2),
            (8, 4),
        ],
    );
    sched.enqueue(make_req(9, &prompt_of(40)));
    sched.dp_replicas.insert(RequestId(9), 5);
    sched
}

/// At DP8 a prompt chunk on one replica rides beside every replica's decode rows, and each
/// decode row verifies its own drafts once the rows take replica order.
#[test]
fn dp8_mixed_verify_carries_every_replicas_decode_rows_with_their_own_drafts() {
    const K: usize = 7;
    let mut sched = dspark_dp8_with_a_prompt();
    assert_eq!(
        sched.prompt_row_reach(),
        2 * K,
        "the block + K MAGIC drafts"
    );
    let own = |id: u64| drafts_of(id, K);
    for id in 1..=8 {
        assert!(sched.set_spec_draft_tokens(RequestId(id), own(id)));
    }
    let batch = sched.construct_batch().expect("mixed batch");
    assert!(batch.is_mixed());
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: K });
    assert_eq!(
        batch.data_parallel_splits.as_slice(),
        [0, 1, 2, 3, 4, 5, 7, 8, 9],
        "replica 5: a decode row and the prompt"
    );
    for (row, seq) in batch.sequences.iter().enumerate() {
        let replica = batch.data_parallel_splits[1..]
            .iter()
            .position(|&end| row < end)
            .unwrap();
        assert_eq!(sched.dp_replicas[&seq.id], replica, "row {row}");
    }
    assert_carrier(&batch, K, own);
}

/// A DP8 mixed step whose prompt chunk fills its replica's share of the budget still fits the
/// per-replica grid the export compiles: its tokens plus K drafts per row.
#[test]
fn dp8_mixed_verify_replica_fits_the_compiled_per_replica_grid() {
    const K: usize = 7;
    let mut sched = dspark_dp8_with_a_prompt();
    let budget = sched.policy.max_prefill_tokens_per_sequence().unwrap();
    let per_replica_grid = (budget + K * sched.config.max_batch_size) / 8;
    let batch = sched.construct_batch().expect("mixed batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: K });
    let splits = batch.data_parallel_splits.clone();
    for replica in 0..8 {
        let step = verify_tokens(&batch, splits[replica]..splits[replica + 1], K);
        assert!(
            step <= per_replica_grid,
            "replica {replica} feeds {step} tokens, past the {per_replica_grid}-token grid"
        );
    }
    let replica5 = &batch.sequences[splits[5]..splits[6]];
    assert!(replica5.iter().any(|seq| seq.is_prefilling));
    assert_eq!(
        replica5
            .iter()
            .map(|seq| seq.active_tokens.len())
            .sum::<usize>(),
        budget / 8,
        "the chunk fills replica 5's budget"
    );
}

/// At a DP2 block drafter's served limits, a full replica whose prompt chunk fills its
/// budget fits the per-replica grid the export compiles, with no row to spare.
#[test]
fn dp2_dspark_mixed_verify_replica_fits_the_compiled_per_replica_grid() {
    const K: usize = 7;
    const BUDGET: usize = 16_384;
    let mut m = model();
    m.name = "modular/MiniMax-M3.1-preview-ep8-dp8".into();
    m.data_parallel = 2;
    m.spec_mixed_verify = engine_core::model_registry::params_for_id(&m.name)
        .expect("registered")
        .spec_mixed_verify;
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: BUDGET,
        ring_prefill_width: 0,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let config = Config {
        max_batch_size: 128,
        max_seq_len: BUDGET,
        ..dspark_mixed_config(K)
    };
    let mut sched = new_sched(config, m, kv, Some(policy));
    assert!(sched.spec_caps.mixed_verify);
    let per_replica_grid = usize::midpoint(BUDGET, K * sched.config.max_batch_size);
    assert_eq!(per_replica_grid, 8_640, "the export's budget");
    let decoders: Vec<_> = (1..128).map(|id| (id, usize::from(id >= 64))).collect();
    start_decoders(&mut sched, &decoders);
    sched.enqueue(make_req(128, &prompt_of(9_000)));
    sched.dp_replicas.insert(RequestId(128), 0);

    let batch = sched.construct_batch().expect("mixed batch");
    assert!(batch.is_mixed());
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: K });
    let splits = batch.data_parallel_splits.clone();
    assert_eq!(
        splits.as_slice(),
        [0, 64, 128],
        "replica 0: 63 decode + prompt"
    );
    assert_eq!(
        batch.sequences[splits[0]..splits[1]]
            .iter()
            .map(|seq| seq.active_tokens.len())
            .sum::<usize>(),
        BUDGET / 2,
        "the chunk fills replica 0's budget"
    );
    for replica in 0..2 {
        let step = verify_tokens(&batch, splits[replica]..splits[replica + 1], K);
        assert!(
            step <= per_replica_grid,
            "replica {replica} feeds {step} tokens, past the {per_replica_grid}-token grid"
        );
    }
}

/// The mixed verify entries the grid test below must reach.
const SERVED_MIXED_VERIFY: &[(&str, SpecAlgorithm)] = &[
    ("modular/MiniMax-M3.1-preview-tp", SpecAlgorithm::Dspark),
    ("modular/MiniMax-M3.1-preview-tp", SpecAlgorithm::Dflash),
];

/// Every registry entry that lists an algorithm for mixed verify, at its own
/// data-parallel degree: a prompt chunk verifies beside each replica's
/// decode row inside the per-replica grid, every decode row carrying its own
/// drafts and the prompt row MAGIC drafts.
#[test]
fn every_mixed_verify_entry_fits_its_grid_and_carries_each_rows_drafts() {
    const BUDGET: usize = 128;
    let mut checked = Vec::new();
    for id in engine_core::model_registry::registered_ids() {
        let entry = engine_core::model_registry::params_for_id(id).expect("registered");
        for &algorithm in entry.spec_mixed_verify {
            assert!(
                engine_core::model_registry::model_supports_spec_algorithm(id, algorithm),
                "{id} lists {algorithm} for mixed verify but does not serve it"
            );
            let k = engine_core::model_registry::spec_drafter(id, algorithm)
                .map_or(3, |d| d.block_size);
            let mut m = model();
            m.name = id.into();
            m.mtp_drafter = entry.mtp_drafter;
            m.spec_mixed_verify = entry.spec_mixed_verify;
            let dp = m.data_parallel_degree().max(1);
            let kv = Arc::new(FakeKV::new(256, m.page_size));
            let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
                enable_chunked_prefill: true,
                prefill_token_budget: BUDGET,
                enable_in_flight_batching: true,
                ..DefaultSchedulingConfig::default()
            });
            let mut config = Config {
                enable_prefix_caching: false,
                enable_spec_decode_mixed_batches: true,
                // Two seats per replica, so the prompt rides beside its decode row.
                max_batch_size: spec_config(k).max_batch_size.max(2 * dp),
                ..spec_config(k)
            };
            config.spec.algorithm = algorithm;
            let mut sched = new_sched(config, m, kv, Some(policy));
            assert!(sched.spec_caps.mixed_verify, "{id} {algorithm}");
            let decoders: Vec<_> = (0..dp).map(|r| (r as u64 + 1, r)).collect();
            start_decoders(&mut sched, &decoders);
            let own = |request: u64| drafts_of(request, k);
            for &(request, _) in &decoders {
                assert!(sched.set_spec_draft_tokens(RequestId(request), own(request)));
            }
            sched.enqueue(make_req(100, &prompt_of(200)));
            sched.dp_replicas.insert(RequestId(100), 0);

            let grid = (BUDGET + k * sched.config.max_batch_size) / dp;
            let (mut mixed_steps, mut replays) = (0, 0);
            // Every chunk of the prompt, so a later chunk's boundary replay
            // counts against the grid too.
            while let Some(batch) = sched.construct_batch() {
                if batch.is_decode() {
                    break;
                }
                assert!(batch.is_mixed(), "{id} {algorithm}");
                assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k });
                if mixed_steps == 0 {
                    assert_carrier(&batch, k, own);
                }
                for replica in 0..dp {
                    let rows = if dp == 1 {
                        0..batch.batch_size()
                    } else {
                        batch.data_parallel_splits[replica]..batch.data_parallel_splits[replica + 1]
                    };
                    assert!(!rows.is_empty(), "{id}: replica {replica} carries a row");
                    let replayed = batch.sequences[rows.clone()]
                        .iter()
                        .filter(|seq| seq.replays_boundary)
                        .count();
                    replays += replayed;
                    let step = verify_tokens(&batch, rows, k) + replayed;
                    assert!(
                        step <= grid,
                        "{id} {algorithm}: replica {replica} feeds {step} > {grid}"
                    );
                }
                mixed_steps += 1;
                sched.advance(&mixed_verify_result(batch, k));
            }
            assert!(mixed_steps > 1, "{id} {algorithm}: the prompt takes chunks");
            assert_eq!(
                replays > 0,
                sched.decoder.successor_replay,
                "{id} {algorithm}: a later chunk replays only under successor replay"
            );
            checked.push((id, algorithm));
        }
    }
    for served in SERVED_MIXED_VERIFY {
        assert!(checked.contains(served), "{served:?} checked");
    }
}

/// Where the drafter writes no draft cache, a prompt chunk that ends on a page boundary takes
/// a second page in each KV group for its K MAGIC drafts only under mixed verify.
#[test]
fn a_drafter_without_a_draft_cache_takes_a_second_page_per_kv_group_only_under_mixed_verify() {
    const K: usize = 3;
    let m = ModelParams {
        mtp_drafter: engine_core::model_registry::MtpDrafter::Generic,
        spec_mixed_verify: &[SpecAlgorithm::Mtp],
        ..engine_core::test_models::windowed_full_hybrid()
    };
    let id = &m.name;
    let cfg = spec_config(K);
    assert!(cfg.loads_gemma_mtp(&m) && cfg.speculation(&m).draft_reach() == 0);
    let page = m.page_size;
    for mixed_verify in [false, true] {
        let (mut sched, kv) = mixed_verify_sched_for(spec_config(K), m.clone(), 2 * page);
        sched.spec_caps.mixed_verify = mixed_verify;
        assert_eq!(sched.prompt_row_reach(), if mixed_verify { K } else { 0 });
        sched.enqueue(make_req(1, &[1, 2, 3]));
        advance_to_decode(&mut sched, 1);
        sched.enqueue(make_req(2, &prompt_of(page)));
        let batch = sched.construct_batch().expect("a batch with the prompt");
        let prompt = batch
            .sequences
            .iter()
            .find(|s| s.id == RequestId(2))
            .expect("the prompt row");
        assert_eq!(
            prompt.active_tokens.len(),
            page,
            "{id}: the chunk fills a page"
        );
        if mixed_verify {
            assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: K }, "{id}");
            assert!(batch.is_mixed(), "{id} mixed_verify={mixed_verify}");
        }
        let pages = if mixed_verify { 2 } else { 1 };
        let mut per_leaf = std::collections::BTreeMap::new();
        for (leaf, _) in active_pages(&kv, &[2]) {
            *per_leaf.entry(leaf).or_insert(0) += 1;
        }
        assert_eq!(
            per_leaf.into_values().collect::<Vec<_>>(),
            vec![pages; m.kv_cache_configs.len()],
            "{id} mixed_verify={mixed_verify}"
        );
    }
}

/// On one replica a block drafter's prompt chunk verifies beside a decode row, and reserves
/// the drafter's block plus K MAGIC drafts past the chunk.
#[test]
fn dspark_tp_mixed_verify_reserves_the_magic_drafts_and_the_block() {
    const K: usize = 7;
    let m = ModelParams {
        name: "modular/MiniMax-M3.1-preview-tp".into(),
        page_size: 16,
        ..model()
    };
    let (mut sched, kv) = mixed_verify_sched_for(dspark_mixed_config(K), m, 64);
    assert_eq!(sched.unified.replicas, 1);
    assert_eq!(
        sched.prompt_row_reach(),
        2 * K,
        "the block + K MAGIC drafts"
    );
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    // The chunk and block end on a page boundary, so the MAGIC drafts take a second page.
    sched.enqueue(make_req(2, &prompt_of(9)));
    let batch = sched.construct_batch().expect("mixed batch");
    assert!(batch.is_mixed());
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: K });
    assert_eq!(active_pages(&kv, &[2]).len(), 2);
}

/// A grammar row keeps a DP2 mixed batch on a context step, whose
/// per-row masks must follow the replica sort as the drafts do.
#[test]
fn dp2_mixed_context_step_masks_follow_the_replica_sort() {
    let mut sched = spec_dp2_with_a_prompt(true, true, false, make_req(5, &prompt_of(40)));
    sched.dp_replicas.insert(RequestId(5), 1);
    sched.spec_caps.grammar_rows = true;
    sched.grammar_constraints.insert(RequestId(1), enforcing());
    let batch = sched.construct_batch().expect("mixed batch");
    assert!(batch.is_mixed());
    assert_eq!(batch.spec_plan, SpecStepPlan::Context);
    let masks = batch.spec_bitmasks.as_ref().expect("a grammar row's masks");
    for (row, seq) in batch.sequences.iter().enumerate() {
        assert_eq!(
            masks[row],
            vec![seq.token_mask.clone()],
            "row {row} (request {})",
            seq.id.0
        );
    }
    let grammar_row = row_of(&batch, 1);
    assert!(masks[grammar_row][0].is_some(), "the grammar row is masked");
}

/// Without mixed verify or without in-flight batching, a DP2 step with a
/// prompt chunk under boundary replay carries no decode row, with overlap
/// scheduling on or off: a replayed boundary would drop the decode rows'
/// drafts.
#[test]
fn dp2_spec_prompt_step_stays_unmixed_off_the_mixed_verify_path() {
    for (mixed_verify, in_flight, overlap) in [
        (false, true, false),
        (true, false, false),
        (false, true, true),
        (true, false, true),
    ] {
        let mut sched =
            spec_dp2_with_a_prompt(mixed_verify, in_flight, false, make_req(5, &prompt_of(40)));
        sched.decoder.successor_replay = true;
        sched.set_overlap_active(overlap);
        let batch = sched.construct_batch().expect("prompt batch");
        assert!(
            batch.is_prefill(),
            "mixed_verify={mixed_verify} in_flight={in_flight} overlap={overlap}"
        );
    }
}

/// The DP degrees the prefill hold is tested at.
const DP_HOLD_DEGREES: [usize; 2] = [2, 8];

/// A speculative DP2 scheduler over a `pages`-page pool a replica, decoders
/// 1-3 on replica 0 (22 pages) and 4 on replica 1, at their first decode
/// step.
fn dspark_dp2_long_decoders(pages: usize) -> Scheduler {
    let mut sched = spec_dp2_sized(spec_dp2_policy(false), false, false, pages, 1024);
    for (id, replica, len) in [(1, 0, 900), (2, 0, 900), (3, 0, 700), (4, 1, 400)] {
        sched.enqueue(make_req(id, &prompt_of(len)));
        sched.dp_replicas.insert(RequestId(id), replica);
    }
    for _ in 0..64 {
        let batch = sched.construct_batch().expect("a step");
        let decoding = batch.is_decode() && batch.batch_size() == 4;
        advance_one_token(&mut sched, batch);
        if decoding {
            return sched;
        }
    }
    panic!("the four requests never all decode");
}

/// With `--decode-priority-kv-pct` unset, the 90% rule holds only new
/// prompts: in arrival order prompt 3's last chunk runs while replica 0's
/// decoders are past 90% of its 24 pages, and it keeps its seat and its
/// steps, as under the explicit valve.
#[test]
fn the_default_kv_rule_keeps_a_seated_prompt_running() {
    let mut sched = spec_dp2_sized(spec_dp2_policy(false), false, false, 24, 1024);
    assert_eq!(sched.config.decode_priority_kv_pct, None);
    for (id, replica, len) in [(1, 0, 900), (2, 0, 900), (3, 0, 700), (4, 1, 400)] {
        sched.enqueue(make_req(id, &prompt_of(len)));
        sched.dp_replicas.insert(RequestId(id), replica);
    }
    let mut seated_past_rule = false;
    for _ in 0..64 {
        let past_rule = sched.replica_kv_pressure_pct(0) > 90.0;
        let seated = sched.unified.is_seated(RequestId(3));
        let batch = sched.construct_batch().expect("a step");
        let decoding = batch.is_decode() && batch.batch_size() == 4;
        if past_rule && seated && prefill_ids(&batch).contains(&3) {
            seated_past_rule = true;
        }
        advance_one_token(&mut sched, batch);
        if decoding {
            assert!(
                seated_past_rule,
                "prompt 3 finished without running past the 90% rule"
            );
            return;
        }
    }
    panic!("prompt 3 never finished its prompt");
}

/// Unset, the KV-pressure override leaves the 90% rule on the DP step:
/// replica 0's decoders hold 22 pages, 92% of a 24-page pool and 88% of a
/// 25-page one, so its prompt waits at 24 pages and runs at 25. Set, it
/// holds new prefill past its threshold on joint pressure instead, and
/// `0` and `>= 100` turn both off.
#[test]
fn kv_pressure_override_preserves_defaults_and_controls_both_paths() {
    assert_eq!(Config::default().decode_priority_kv_pct, None);
    assert_eq!(
        DefaultSchedulingConfig::default().decode_priority_kv_pct,
        None
    );
    for (pages, threshold, blocked) in [
        (24, None, true),
        (25, None, false),
        (25, Some(85.0), true),
        (24, Some(95.0), false),
        (24, Some(0.0), false),
        (24, Some(100.0), false),
        (24, Some(110.0), false),
    ] {
        let mut sched = dspark_dp2_long_decoders(pages);
        sched.config.decode_priority_kv_pct = threshold;
        sched.spec_caps.mixed_verify = true;
        sched.enqueue(make_req(5, &prompt_of(40)));
        sched.dp_replicas.insert(RequestId(5), 0);
        let step = sched.construct_batch().expect("decoders keep running");
        assert_eq!(
            prefill_ids(&step).contains(&5),
            !blocked,
            "pages={pages}, threshold={threshold:?}",
        );
        assert_eq!(
            sched.pair_stats.relief_valve > 0,
            blocked && threshold.is_some()
        );
    }
}

/// Under spec overlap a width choice of zero turns the plan into a context
/// step after the early guard passed it, so the construct must withdraw.
#[test]
fn a_zero_width_choice_withdraws_the_redispatch_behind_a_fed_verify_step() {
    let mut cfg = spec_config(5);
    cfg.spec.spec_mef_path = per_row_mef_manifest("prv-schedfix");
    cfg.spec.adaptive_widths = Some(vec![3, 5]);
    let mut sched = make_sched(cfg);
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[4, 5, 6]));
    advance_to_decode(&mut sched, 1);
    // The stored drafts cover the export width, so the choice verifies
    // and the fed step holds its rows in the allow-set.
    let first = sched.construct_batch().expect("a verify step");
    assert!(matches!(first.spec_plan, SpecStepPlan::Verify { .. }));
    // The step stays in flight: it is not committed here.
    assert!(sched.feeds_rows_on_device(&first));
    // Every row turns stateless, so the next choice sees no covered row
    // and returns width zero.
    assert!(sched.set_spec_draft_tokens(RequestId(1), SmallVec::new()));
    assert!(sched.set_spec_draft_tokens(RequestId(2), SmallVec::new()));
    assert!(
        sched.construct_batch().is_none(),
        "a zero-width context step that carries the rows of the fed step \
             in flight must withdraw"
    );
    // The fed step retires; the next construct seats the rows from
    // committed state.
    advance_one_token(&mut sched, first);
    let recovered = sched.construct_batch().expect("the rows seat again");
    let mut rows = batch_ids(&recovered);
    rows.sort_unstable();
    assert_eq!(rows, [1, 2]);
}

/// A non-speculative DP scheduler of the registry model `name` (16 rows,
/// a 1,024-token prefill budget) with the prefill hold on at `ceiling`.
/// `in_flight` mixes a replica's decoders into its own prefill.
fn dp_hold_scheduler(degree: usize, in_flight: bool, ceiling: u64) -> Scheduler {
    let mut m = model();
    m.data_parallel = degree;
    let kv = Arc::new(FakeKV::new(1024, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 1024,
        ring_prefill_width: 0,
        enable_in_flight_batching: in_flight,
        ..DefaultSchedulingConfig::default()
    });
    new_sched(
        Config {
            max_batch_size: 16,
            max_seq_len: 16384,
            enable_prefix_caching: false,
            dp_prefill_max_hold_us: ceiling,
            ..Config::default()
        },
        m,
        kv,
        Some(policy),
    )
}

/// A decoder on every replica but replica 0, and a prompt of `len` on
/// replica 0. Half a replica's budget leaves the step uneven.
fn dp_hold_lone_prompt(sched: &mut Scheduler, degree: usize, len: usize) {
    let decoders: Vec<(u64, usize)> = (1..degree).map(|r| (r as u64, r)).collect();
    start_decoders(sched, &decoders);
    sched.enqueue(make_req(100, &vec![7; len]));
    sched.dp_replicas.insert(RequestId(100), 0);
}

/// A lone prompt waits for partners on the other replicas and every
/// decoder runs, at every DP degree; with the hold off (`0`) it
/// runs at once.
#[test]
fn dp_hold_holds_a_lone_prompt_while_partners_arrive() {
    for degree in DP_HOLD_DEGREES {
        let mut sched = dp_hold_scheduler(degree, false, 1_500_000);
        dp_hold_lone_prompt(&mut sched, degree, 512 / degree);
        for held in 1..=2 {
            let step = sched.construct_batch().expect("decode while held");
            assert!(step.is_decode(), "DP{degree}: {:?}", batch_ids(&step));
            assert_eq!(step.batch_size(), degree - 1, "DP{degree}");
            assert_eq!(sched.pair_stats.held, held, "DP{degree}");
            advance_one_token(&mut sched, step);
        }

        let mut off = dp_hold_scheduler(degree, false, 0);
        dp_hold_lone_prompt(&mut off, degree, 512 / degree);
        let step = off.construct_batch().expect("a step");
        assert_eq!(prefill_ids(&step), [100], "DP{degree} with the hold off");
    }
}

/// Prompts run at once once the replicas' mean prompt tokens reach the
/// balance threshold's share of the busiest replica's; below it, even
/// with every replica prefilling, they wait. A threshold of `0` runs a
/// lone prompt at once.
#[test]
fn dp_hold_runs_an_even_step_at_once() {
    for degree in DP_HOLD_DEGREES {
        let budget = 1024 / degree;
        let build_at = |lens: &[usize], threshold: f64| {
            let mut sched = dp_hold_scheduler(degree, true, 1_500_000);
            sched.config.dp_prefill_balance_threshold = threshold;
            let decoders: Vec<(u64, usize)> = (0..degree).map(|r| (r as u64 + 1, r)).collect();
            start_decoders(&mut sched, &decoders);
            for (replica, &len) in lens.iter().enumerate() {
                let id = 100 + replica as u64;
                sched.enqueue(make_req(id, &vec![7; len]));
                sched.dp_replicas.insert(RequestId(id), replica);
            }
            sched
        };
        let build = |lens: &[usize]| {
            build_at(
                lens,
                engine_core::config::DEFAULT_DP_PREFILL_BALANCE_THRESHOLD,
            )
        };
        // Nearly even, decode rows riding beside them.
        let even: Vec<usize> = (0..degree).map(|r| budget / 4 + r % 2).collect();
        let mut sched = build(&even);
        let step = sched.construct_batch().expect("a step");
        assert_eq!(prefill_ids(&step).len(), degree, "DP{degree}");
        assert_eq!(sched.pair_stats.released.balance, 1, "DP{degree}");

        // The others at three quarters of the busiest: the mean is past
        // the default's three quarters at every degree.
        let most: Vec<usize> = (0..degree)
            .map(|r| if r == 0 { budget / 2 } else { budget * 3 / 8 })
            .collect();
        let mut sched = build(&most);
        let step = sched.construct_batch().expect("a step");
        assert_eq!(prefill_ids(&step).len(), degree, "DP{degree}");
        assert_eq!(sched.pair_stats.released.balance, 1, "DP{degree}");

        // Every replica prefills, but the others carry too little.
        let uneven: Vec<usize> = (0..degree)
            .map(|r| if r == 0 { budget / 2 } else { 16 })
            .collect();
        let mut sched = build(&uneven);
        let step = sched.construct_batch().expect("decode while held");
        assert!(prefill_ids(&step).is_empty(), "DP{degree}");
        assert_eq!(sched.pair_stats.held, 1, "DP{degree}");

        let mut sched = build(&[budget / 2]);
        let step = sched.construct_batch().expect("decode while held");
        assert!(prefill_ids(&step).is_empty(), "DP{degree}");
        assert_eq!(sched.pair_stats.held, 1, "DP{degree}");

        let mut sched = build_at(&[budget / 2], 0.0);
        let step = sched.construct_batch().expect("a step");
        assert_eq!(prefill_ids(&step), [100], "DP{degree}");
        assert_eq!(sched.pair_stats.released.balance, 1, "DP{degree}");
    }
}

/// A prompt that arrived longer ago than the ceiling runs at once, and
/// counts as expired once its step forms.
#[test]
fn dp_hold_never_holds_a_prompt_past_its_ceiling() {
    let mut sched = dp_hold_scheduler(2, false, 1_000_000);
    start_decoders(&mut sched, &[(1, 1)]);
    let mut old = make_req(100, &[7; 300]);
    old.received_at = Instant::now().checked_sub(Duration::from_secs(2)).unwrap();
    sched.enqueue(old);
    sched.dp_replicas.insert(RequestId(100), 0);
    let step = sched.construct_batch().expect("a step");
    assert_eq!(prefill_ids(&step), [100]);
    assert_eq!(sched.pair_stats.expired, 1);
}

/// A prompt's deadline, set once at its first hold, is its arrival plus
/// the ceiling: a prompt that waited in the queue reaches the head with
/// only what is left of its ceiling.
#[test]
fn dp_hold_counts_queue_time_against_the_ceiling() {
    let ceiling = Duration::from_secs(1);
    let micros = u64::try_from(ceiling.as_micros()).unwrap();
    // Queued 0.9 s behind others: 0.1 s of its ceiling is left.
    let mut sched = dp_hold_scheduler(2, false, micros);
    start_decoders(&mut sched, &[(1, 1)]);
    let arrived = Instant::now()
        .checked_sub(Duration::from_millis(900))
        .unwrap();
    let mut queued = make_req(100, &[7; 300]);
    queued.received_at = arrived;
    sched.enqueue(queued);
    sched.dp_replicas.insert(RequestId(100), 0);
    let step = sched.construct_batch().expect("decode while held");
    assert!(step.is_decode());
    assert_eq!(
        sched.dp_hold.deadline_for_test(RequestId(100)),
        Some(arrived + ceiling)
    );

    // Fresh: its deadline is its arrival plus the ceiling, and a later
    // hold keeps it.
    let mut sched = dp_hold_scheduler(2, false, micros);
    start_decoders(&mut sched, &[(1, 1)]);
    let fresh = make_req(100, &[7; 300]);
    let arrived = fresh.received_at;
    sched.enqueue(fresh);
    sched.dp_replicas.insert(RequestId(100), 0);
    let step = sched.construct_batch().expect("decode while held");
    let deadline = sched
        .dp_hold
        .deadline_for_test(RequestId(100))
        .expect("held");
    assert_eq!(deadline, arrived + ceiling);
    advance_one_token(&mut sched, step);
    sched.construct_batch().expect("decode while held");
    assert_eq!(
        sched.dp_hold.deadline_for_test(RequestId(100)),
        Some(deadline)
    );
}

/// A replica whose queue holds a full prefill budget of prompts behind
/// one already held keeps holding: a backlog alone releases nothing, and
/// the held prompt runs with a partner or at its deadline.
#[test]
fn dp_hold_keeps_holding_a_backlog_behind_a_held_prompt() {
    let mut sched = dp_hold_scheduler(2, false, 1_500_000);
    start_decoders(&mut sched, &[(1, 1)]);
    sched.enqueue(make_req(100, &[7; 300]));
    sched.dp_replicas.insert(RequestId(100), 0);
    for (held, id) in [(1, 101), (2, 102), (3, 103)] {
        let step = sched.construct_batch().expect("decode while held");
        assert!(step.is_decode(), "{:?}", batch_ids(&step));
        assert_eq!(sched.pair_stats.held, held);
        advance_one_token(&mut sched, step);
        // 900 tokens queue behind the held prompt by the last pass, past
        // replica 0's 512-token budget.
        sched.enqueue(make_req(id, &[7; 300]));
        sched.dp_replicas.insert(RequestId(id), 0);
    }
    let step = sched.construct_batch().expect("decode while held");
    assert!(step.is_decode(), "{:?}", batch_ids(&step));
    assert_eq!(sched.pair_stats.held, 4);
    assert_eq!(sched.pair_stats.expired, 0);
}

/// A prompt that ran unheld beside a partner is held again once a later
/// chunk of it is alone, and runs when a partner arrives.
#[test]
fn dp_hold_holds_a_continuation_chunk_until_a_partner_arrives() {
    let mut sched = dp_hold_scheduler(2, false, 1_500_000);
    start_decoders(&mut sched, &[(1, 1)]);
    // 1,200 tokens take three of replica 0's 512-token chunks.
    sched.enqueue(make_req(100, &[7; 1200]));
    sched.dp_replicas.insert(RequestId(100), 0);
    // 300 tokens beside a 512-token chunk clear the default share.
    sched.enqueue(make_req(101, &[7; 300]));
    sched.dp_replicas.insert(RequestId(101), 1);
    let step = sched.construct_batch().expect("both replicas prefill");
    let mut ids = prefill_ids(&step);
    ids.sort_unstable();
    assert_eq!(ids, [100, 101]);
    assert_eq!(sched.pair_stats.released.balance, 1);
    advance_one_token(&mut sched, step);

    for held in 1..=2 {
        let step = sched.construct_batch().expect("decode while held");
        assert!(prefill_ids(&step).is_empty(), "{:?}", batch_ids(&step));
        assert_eq!(sched.pair_stats.held, held);
        advance_one_token(&mut sched, step);
    }

    sched.enqueue(make_req(102, &[7; 300]));
    sched.dp_replicas.insert(RequestId(102), 1);
    let step = sched.construct_batch().expect("the pair runs");
    let mut ids = prefill_ids(&step);
    ids.sort_unstable();
    assert_eq!(ids, [100, 102]);
    assert_eq!(sched.pair_stats.released.balance, 2);
    assert_eq!(sched.pair_stats.expired, 0);
}

/// A continuation chunk of a prompt that arrived longer ago than the
/// ceiling runs alone at once, counted as expired.
#[test]
fn dp_hold_runs_a_continuation_chunk_past_its_ceiling() {
    let mut sched = dp_hold_scheduler(2, false, 1_000_000);
    start_decoders(&mut sched, &[(1, 1)]);
    let mut old = make_req(100, &[7; 1200]);
    old.received_at = Instant::now().checked_sub(Duration::from_secs(2)).unwrap();
    sched.enqueue(old);
    sched.dp_replicas.insert(RequestId(100), 0);
    sched.enqueue(make_req(101, &[7; 300]));
    sched.dp_replicas.insert(RequestId(101), 1);
    let step = sched.construct_batch().expect("both replicas prefill");
    assert_eq!(prefill_ids(&step).len(), 2);
    assert_eq!(sched.pair_stats.released.balance, 1);
    assert_eq!(sched.pair_stats.expired, 0);
    advance_one_token(&mut sched, step);

    let step = sched.construct_batch().expect("the chunk runs");
    assert_eq!(prefill_ids(&step), [100]);
    assert_eq!(sched.pair_stats.held, 0);
    assert_eq!(sched.pair_stats.expired, 1);
}

/// Under overlap scheduling, DP2 mixes under mixed verify too. A mixed
/// step that would re-dispatch a row still in flight withdraws, so the
/// loop commits that step first; the mixed verify step then runs from
/// committed state and feeds no row on device.
#[test]
fn dp2_mixes_under_overlap_scheduling_after_the_in_flight_step_commits() {
    const K: usize = 3;
    let mut sched = spec_dp2_with_a_prompt(true, true, false, make_req(5, &prompt_of(40)));
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    let mixed = sched.construct_batch().expect("mixed batch");
    assert!(mixed.is_mixed(), "{:?}", mixed.data_parallel_splits);
    assert_eq!(mixed.spec_plan, SpecStepPlan::Verify { k: K });
    assert!(!sched.feeds_rows_on_device(&mixed));
    sched.advance(&mixed_verify_result(mixed, K));

    let decode = sched.construct_batch().expect("decode batch");
    assert!(decode.is_decode() && sched.feeds_rows_on_device(&decode));
    sched.enqueue(make_req(6, &prompt_of(40)));
    sched.dp_replicas.insert(RequestId(6), 1);
    assert!(
        sched.construct_batch().is_none(),
        "a mixed step re-dispatching in-flight rows withdraws"
    );
    sched.advance(&mixed_verify_result(decode, K));

    let mixed = sched
        .construct_batch()
        .expect("mixed batch after the commit");
    assert!(mixed.is_mixed(), "{:?}", mixed.data_parallel_splits);
    assert_eq!(mixed.spec_plan, SpecStepPlan::Verify { k: K });
    assert!(sched.step_feed().unwrap().chains.is_empty());
}

/// The same workload with the mixed feed armed: the mixed step launches on
/// the chain instead of withdrawing beside the in-flight decode step.
#[test]
fn dp2_mixes_beside_the_in_flight_step_when_the_mixed_feed_is_armed() {
    const K: usize = 3;
    let mut sched = spec_dp2_with_a_prompt(true, true, false, make_req(5, &prompt_of(40)));
    sched.set_overlap_active(true);
    sched.set_step_overlap(spec_overlap(true, false));
    let mixed = sched.construct_batch().expect("mixed batch");
    assert!(mixed.is_mixed(), "{:?}", mixed.data_parallel_splits);
    assert!(
        sched.feeds_rows_on_device(&mixed),
        "the armed boot feeds a mixed step on device"
    );
    sched.advance(&mixed_verify_result(mixed, K));

    let decode = sched.construct_batch().expect("decode batch");
    assert!(decode.is_decode() && sched.feeds_rows_on_device(&decode));
    let decode_rows: Vec<RequestId> = decode.sequences.iter().map(|s| s.id).collect();
    sched.enqueue(make_req(6, &prompt_of(40)));
    sched.dp_replicas.insert(RequestId(6), 1);
    let mixed = sched
        .construct_batch()
        .expect("mixed batch beside the in-flight decode step");
    assert!(mixed.is_mixed(), "{:?}", mixed.data_parallel_splits);
    assert_eq!(mixed.spec_plan, SpecStepPlan::Verify { k: K });
    assert!(
        sched.feeds_rows_on_device(&mixed),
        "the mixed step rides the chain instead of draining it"
    );
    // The prompt row is new; every decode row came from the step in flight.
    let rows: Vec<RequestId> = mixed.sequences.iter().map(|s| s.id).collect();
    for row in &decode_rows {
        assert!(rows.contains(row), "row {row:?} re-dispatched: {rows:?}");
    }
    assert!(rows.contains(&RequestId(6)), "the prompt rides: {rows:?}");
}

/// Under successor replay, a mixed step whose prompt row resumes past
/// cached tokens rides the chain like any mixed verify step: the chain
/// stages the boundary token the row carries.
#[test]
fn a_mixed_step_resuming_a_prompt_under_successor_replay_rides_the_chain() {
    const K: usize = 3;
    let mut sched = spec_dp2_with_a_prompt(true, true, false, make_req(5, &prompt_of(200)));
    sched.decoder.successor_replay = true;
    sched.set_overlap_active(true);
    sched.set_step_overlap(spec_overlap(true, false));
    let first = sched.construct_batch().expect("the first chunk");
    assert!(first.is_mixed(), "{:?}", first.data_parallel_splits);
    assert!(
        sched.feeds_rows_on_device(&first),
        "a first chunk starts at token 0"
    );
    sched.advance(&mixed_verify_result(first, K));
    let resumed = sched.construct_batch().expect("the next chunk");
    assert!(resumed.is_mixed(), "{:?}", resumed.data_parallel_splits);
    assert!((resumed.sequences.iter()).any(|seq| seq.is_prefilling && seq.cached_token_count > 0));
    assert!(sched.feeds_rows_on_device(&resumed));
}

/// Under overlap scheduling, a prompt that arrives while a mixed verify
/// step is uncommitted withdraws before it claims KV, so the loop commits
/// that step, and the prompt then mixes with every decode row.
#[test]
fn dp2_prompt_during_a_mixed_verify_mixes_with_every_decode_row_after_its_commit() {
    const K: usize = 3;
    let mut sched = spec_dp2_with_a_prompt(true, true, false, make_req(5, &prompt_of(40)));
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    let mixed = sched.construct_batch().expect("mixed batch");
    assert!(mixed.is_mixed() && !sched.feeds_rows_on_device(&mixed));
    sched.enqueue(make_req(6, &prompt_of(40)));
    sched.dp_replicas.insert(RequestId(6), 1);
    let free = sched.free_kv_pages();
    assert!(
        sched.construct_batch().is_none(),
        "the prompt waits for the mixed step's commit"
    );
    assert_eq!(
        sched.free_kv_pages(),
        free,
        "the withdrawn construct claims no KV"
    );
    assert!(!sched.in_flight.contains_key(&RequestId(6)));

    sched.advance(&mixed_verify_result(mixed, K));
    let next = sched
        .construct_batch()
        .expect("mixed batch after the commit");
    assert!(next.is_mixed(), "{:?}", batch_ids(&next));
    assert_eq!(next.spec_plan, SpecStepPlan::Verify { k: K });
    let mut rows = batch_ids(&next);
    rows.sort_unstable();
    assert_eq!(rows, [1, 2, 3, 4, 5, 6]);
}

/// A decode row of a synchronous step that waits for another reason, its
/// grammar or its cancel, does not hold back a prompt step.
#[test]
fn dp2_prompt_step_runs_beside_a_mixed_step_whose_rows_wait_for_another_reason() {
    for grammar in [true, false] {
        let mut sched = spec_dp2_with_a_prompt(true, true, false, make_req(5, &prompt_of(40)));
        sched.set_overlap_active(true);
        sched.set_step_overlap(StepOverlap::Off);
        if grammar {
            sched.spec_caps.grammar_rows = true;
            for id in 1..=4 {
                sched.grammar_constraints.insert(RequestId(id), enforcing());
            }
        }
        let mixed = sched.construct_batch().expect("mixed batch");
        assert!(mixed.is_mixed() && !sched.feeds_rows_on_device(&mixed));
        if !grammar {
            for id in 1..=4 {
                sched.request_manager().enqueue_cancel(RequestId(id));
            }
        }
        sched.enqueue(make_req(6, &prompt_of(40)));
        sched.dp_replicas.insert(RequestId(6), 1);
        let prompt = sched
            .construct_batch()
            .unwrap_or_else(|| panic!("grammar={grammar}: no prompt step"));
        assert_eq!(batch_ids(&prompt), [6], "grammar={grammar}");
    }
}

/// Under overlap scheduling, an in-flight prefill chunk that still leaves
/// prompt tokens holds only the prefill rows of its own replica: the other
/// replica's prefill and decode rows run. The held prompts stay queued and
/// run in queue order once the steps in flight commit; a synchronous step
/// in flight still holds every replica.
#[test]
fn dp2_in_flight_prefill_row_holds_only_its_own_replica() {
    const K: usize = 3;
    let mut sched = spec_dp2_under(spec_dp2_policy(true), true, false);
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    let enqueue = |sched: &mut Scheduler, id: u64, replica: usize| {
        sched.enqueue(make_req(id, &prompt_of(8)));
        sched.dp_replicas.insert(RequestId(id), replica);
    };
    enqueue(&mut sched, 10, 1);
    let first = sched.construct_batch().expect("replica 1's prompt");
    // A prompt past the budget, so the dispatched chunk leaves the
    // next chunk of its prompt still queued.
    sched.enqueue(make_req(20, &prompt_of(150)));
    sched.dp_replicas.insert(RequestId(20), 0);
    let chunk = sched
        .construct_batch()
        .expect("replica 0's prompt beside replica 1's prefill row");
    assert_eq!(batch_ids(&chunk), [20]);
    sched.advance(&mixed_verify_result(first, K));

    enqueue(&mut sched, 21, 0);
    enqueue(&mut sched, 11, 1);
    enqueue(&mut sched, 22, 0);
    let mixed = sched
        .construct_batch()
        .expect("replica 1's rows run while replica 0's prefill row is in flight");
    let mut rows = batch_ids(&mixed);
    rows.sort_unstable();
    assert_eq!(rows, [10, 11]);
    assert!(mixed.is_mixed());
    assert_eq!(
        sched.requests.prefill_queue_len(),
        2,
        "replica 0's prompts stay queued"
    );
    sched.advance(&mixed_verify_result(chunk, K));

    assert!(
        sched.construct_batch().is_none(),
        "the synchronous step in flight holds replica 0's prompt too"
    );
    sched.advance(&mixed_verify_result(mixed, K));
    let next = sched.construct_batch().expect("the held prompts run");
    let prefill: Vec<u64> = next
        .sequences
        .iter()
        .filter(|seq| seq.is_prefilling)
        .map(|seq| seq.id.0)
        .collect();
    // The long prompt's next chunk comes first, in arrival order.
    assert_eq!(prefill[0], 20, "the long prompt's next chunk leads");
    sched.advance(&mixed_verify_result(next, K));
    let rest = sched
        .construct_batch()
        .expect("the long prompt's last chunk runs");
    let prefill: Vec<u64> = rest
        .sequences
        .iter()
        .filter(|seq| seq.is_prefilling)
        .map(|seq| seq.id.0)
        .collect();
    assert_eq!(
        prefill,
        [20, 21, 22],
        "the long prompt's last chunk, then the short prompts"
    );
}

/// Under overlap scheduling, only an in-flight prefill row with prompt
/// tokens left holds prompts, and only those of its own replica: a row
/// whose dispatched chunk ends its prompt holds no prompts.
#[test]
fn dp2_only_a_continuing_in_flight_prefill_row_holds_its_replica() {
    const K: usize = 3;
    let mut sched = spec_dp2_under(spec_dp2_policy(true), true, false);
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    let enqueue = |sched: &mut Scheduler, id: u64, replica: usize| {
        sched.enqueue(make_req(id, &prompt_of(8)));
        sched.dp_replicas.insert(RequestId(id), replica);
    };
    // A continuing chunk on replica 1, a final chunk on replica 0.
    sched.enqueue(make_req(10, &prompt_of(150)));
    sched.dp_replicas.insert(RequestId(10), 1);
    let continuing = sched.construct_batch().expect("replica 1's chunk");
    assert_eq!(batch_ids(&continuing), [10]);
    enqueue(&mut sched, 20, 0);
    let final_chunk = sched
        .construct_batch()
        .expect("replica 0's prompt beside replica 1's chunk");
    assert_eq!(batch_ids(&final_chunk), [20]);

    enqueue(&mut sched, 21, 0);
    enqueue(&mut sched, 11, 1);
    enqueue(&mut sched, 22, 0);
    let beside = sched
        .construct_batch()
        .expect("replica 0's prompts run beside its final chunk");
    assert_eq!(batch_ids(&beside), [21, 22]);
    assert_eq!(
        sched.requests.prefill_queue_len(),
        1,
        "replica 1's prompt stays queued behind its continuing chunk"
    );
    sched.advance(&mixed_verify_result(continuing, K));
    let next = sched
        .construct_batch()
        .expect("replica 1's queued prompt runs once the continuing chunk commits");
    // The continuing prompt's next chunk comes first, in arrival order.
    assert_eq!(batch_ids(&next)[0], 10, "the continuing prompt leads");
    sched.advance(&mixed_verify_result(next, K));
    let rest = sched
        .construct_batch()
        .expect("the continuing prompt's last chunk runs");
    let prefill: Vec<u64> = rest
        .sequences
        .iter()
        .filter(|seq| seq.is_prefilling)
        .map(|seq| seq.id.0)
        .collect();
    assert_eq!(
        prefill,
        [10, 11],
        "the continuing prompt's last chunk, then the held prompt"
    );
}

/// Under overlap scheduling the shortest-first fill does not hold a
/// replica behind its in-flight partial row, mixed verify or not: the
/// prompts queued behind that row fill the replica's share of the next
/// step, and the row's next chunk runs once its own step commits. A DP
/// export engine under mixed verify otherwise ran each replica only every
/// other step.
#[test]
fn dp2_shortest_first_fills_a_replica_behind_its_continuing_in_flight_row() {
    const K: usize = 3;
    // As engine-cli builds it under mixed verify with the flag set.
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 128,
        enable_in_flight_batching: true,
        prefill_strategy: crate::PrefillStrategy::Sjf,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = spec_dp2_under(policy, true, false);
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    for id in 10..18 {
        sched.enqueue(make_req(id, &prompt_of(24)));
        sched.dp_replicas.insert(RequestId(id), 0);
    }
    let prompt_tokens = |batch: &ReadyBatch| -> usize {
        batch
            .sequences
            .iter()
            .filter(|seq| seq.is_prefilling)
            .map(|seq| seq.active_tokens.len())
            .sum()
    };
    let first = sched.construct_batch().expect("replica 0's prompts");
    let partial = (sched.in_flight.iter())
        .filter(|(_, f)| f.continuing.is_some())
        .map(|(&id, _)| id)
        .collect::<Vec<_>>();
    assert_eq!(partial.len(), 1, "the step leaves one row partial");
    let second = sched
        .construct_batch()
        .expect("the prompts behind the in-flight partial row run");
    assert!(
        second
            .sequences
            .iter()
            .all(|seq| seq.is_prefilling && !first.sequences.iter().any(|row| row.id == seq.id)),
        "only prompts the first step did not carry"
    );
    assert_eq!(
        prompt_tokens(&second),
        prompt_tokens(&first),
        "the second step fills the replica's share too"
    );

    sched.advance(&mixed_verify_result(first, K));
    let third = sched
        .construct_batch()
        .expect("the partial row's next chunk runs once its step commits");
    assert!(
        third
            .sequences
            .iter()
            .any(|seq| seq.id == partial[0] && seq.is_prefilling),
        "the partial row continues"
    );
}

/// The shortest-first fill still holds a replica behind its in-flight
/// partial row when the replica's free pages cannot cover the row's next
/// chunk: a prompt started then would take the pages the row needs. With
/// pages to spare, the prompt behind the row starts as before.
#[test]
fn dp2_shortest_first_holds_a_replica_short_of_its_in_flight_rows_next_chunk() {
    const K: usize = 3;
    let (long, short) = (RequestId(10), RequestId(11));
    for pages_short in [false, true] {
        let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
            enable_chunked_prefill: true,
            prefill_token_budget: 128,
            enable_in_flight_batching: true,
            prefill_strategy: crate::PrefillStrategy::Sjf,
            ..DefaultSchedulingConfig::default()
        });
        let mut m = model();
        m.data_parallel = 2;
        m.page_size = 16;
        let cfg = Config {
            enable_prefix_caching: false,
            ..spec_config(K)
        };
        let kv = Arc::new(UnifiedKvCache::for_scheduler_test(&cfg, &m, 64));
        let mut sched = Scheduler::new(cfg, &m, kv.clone(), Some(policy));
        sched.spec_caps.mixed_verify = true;
        sched.spec_caps.sampled_rows = true;
        sched.set_overlap_active(true);
        sched.set_step_overlap(StepOverlap::Off);
        sched.enqueue(make_req(long.0, &prompt_of(200)));
        sched.dp_replicas.insert(long, 0);
        let first = sched
            .construct_batch()
            .expect("the long prompt's first chunk");
        let chunk = sched.continuing(long).unwrap();
        sched.enqueue(make_req(short.0, &prompt_of(4)));
        sched.dp_replicas.insert(short, 0);
        // Requests the scheduler does not know hold pages until the long
        // row's next chunk lacks one page, a seat per hog.
        let unhog = |hog: u64| {
            kv.with_engine(0, |e| {
                if let Some(lease) = e.release(ReqId(hog), engine_kv::pool::Release::Cancel) {
                    e.drop_lease(lease);
                }
            });
        };
        let mut hogs = Vec::new();
        let mut pages = 32;
        while pages_short && sched.unified_next_chunk_fits(long, chunk) {
            let hog = (1_u64 << 40) + hogs.len() as u64;
            let tokens = engine_kv::pool::testing::family_prompt(hog, 0, hog, pages * 16);
            let admit = engine_kv::pool::Admit {
                id: ReqId(hog),
                tokens: &tokens,
                media: &[],
                through: u32::try_from(tokens.len()).expect("hog length"),
                presence: None,
                peer: None,
            };
            let held = kv.with_engine(0, |e| e.try_admit(&admit, AdmitCtx::default()).is_ok());
            if held && (pages == 1 || sched.unified_next_chunk_fits(long, chunk)) {
                hogs.push(hog);
                continue;
            }
            assert!(pages > 1, "a free page to hold");
            if held {
                unhog(hog);
            }
            pages /= 2;
        }
        let second = sched.construct_batch();
        if !pages_short {
            let second = second.expect("the prompt behind the row starts");
            assert_eq!(batch_ids(&second), [short.0]);
            continue;
        }
        assert!(
            second.is_none(),
            "no prompt starts on a replica short of pages"
        );
        for hog in hogs {
            unhog(hog);
        }
        sched.advance(&mixed_verify_result(first, K));
        let third = sched
            .construct_batch()
            .expect("the row's next chunk runs once its step commits");
        assert!(
            third
                .sequences
                .iter()
                .any(|seq| seq.id == long && seq.is_prefilling),
            "the partial row continues"
        );
    }
}

/// A replica whose queue holds a recompute resume fills in queue order, so
/// the shortest-first flag does not lift its hold: its prompts wait for
/// the in-flight partial row's commit while the other replica fills.
#[test]
fn dp2_shortest_first_keeps_the_hold_for_a_replica_with_a_queued_recompute() {
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 128,
        enable_in_flight_batching: true,
        prefill_strategy: crate::PrefillStrategy::Sjf,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = spec_dp2_under(policy, true, false);
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    sched.enqueue(make_req(10, &prompt_of(200)));
    sched.dp_replicas.insert(RequestId(10), 0);
    sched
        .construct_batch()
        .expect("the long prompt's first chunk");
    assert!(sched.continuing(RequestId(10)).is_some());
    let mut resume = make_req(11, &prompt_of(24));
    resume.generated_tokens.extend_from_slice(&[5, 6]);
    resume.recompute = true;
    for (req, replica) in [(resume, 0), (make_req(12, &prompt_of(24)), 1)] {
        sched.dp_replicas.insert(req.id, replica);
        sched.enqueue(req);
    }
    let second = sched.construct_batch().expect("replica 1's prompt");
    assert_eq!(
        batch_ids(&second),
        [12],
        "replica 0 waits for its partial row"
    );
}

/// A non-spec scheduler that cuts prompts into 32-token chunks on
/// 16-token pages, under overlap scheduling.
fn requeue_sched(prefix_caching: bool) -> Scheduler {
    let mut m = model();
    m.page_size = 16;
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 32,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let cfg = Config {
        enable_prefix_caching: prefix_caching,
        ..overlap_config()
    };
    let mut sched = new_sched(cfg, m, kv, Some(policy));
    sched.set_overlap_active(true);
    sched
}

/// The one prompt row of `batch`: `(id, cache length, tokens)`.
fn prompt_row(batch: &ReadyBatch) -> (u64, usize, Vec<i64>) {
    let rows: Vec<_> = batch
        .sequences
        .iter()
        .filter(|seq| seq.is_prefilling)
        .map(|seq| (seq.id.0, seq.cached_token_count, seq.active_tokens.to_vec()))
        .collect();
    assert_eq!(rows.len(), 1, "one prompt row");
    rows.into_iter().next().expect("one row")
}

fn processed(sched: &Scheduler, id: u64) -> usize {
    sched
        .requests
        .get(RequestId(id))
        .map(|req| req.processed_prompt_tokens)
        .or_else(|| {
            sched
                .requests
                .get_queued(RequestId(id))
                .map(|req| req.processed_prompt_tokens)
        })
        .expect("a running or queued request")
}

/// Under overlap a prompt's next chunk rides the step right behind its
/// chunk in flight, built from where that chunk ends, as Python MAX's
/// `advance_requests` puts the prompt back at the head of the queue: a
/// three-chunk prompt takes three consecutive steps, and its first decode
/// joins the step behind its last chunk. Each commit advances the prompt
/// by its own chunk.
#[test]
fn a_three_chunk_prompt_takes_three_consecutive_steps_under_overlap() {
    for caching in [false, true] {
        let mut sched = requeue_sched(caching);
        let prompt = prompt_of(80);
        sched.enqueue(make_req(1, &prompt));
        let first = sched.construct_batch().expect("the first chunk");
        assert_eq!(prompt_row(&first), (1, 0, prompt[..32].to_vec()));
        let second = sched
            .construct_batch()
            .expect("the second chunk behind the first, in flight");
        assert_eq!(
            prompt_row(&second),
            (1, 32, prompt[32..64].to_vec()),
            "caching={caching}"
        );
        assert_eq!(processed(&sched, 1), 0, "nothing has committed");

        sched.advance(&run_result(first, &[55]));
        assert_eq!(processed(&sched, 1), 32, "the first chunk's commit");
        let third = sched
            .construct_batch()
            .expect("the last chunk behind the second, in flight");
        assert_eq!(prompt_row(&third), (1, 64, prompt[64..].to_vec()));

        sched.advance(&run_result(second, &[55]));
        assert_eq!(processed(&sched, 1), 64, "the second chunk's commit");
        let decode = sched
            .construct_batch()
            .expect("the first decode behind the last chunk, in flight");
        assert!(decode.is_decode());
        assert_eq!(decode.sequences[0].cached_token_count, 80);

        sched.advance(&run_result(third, &[7]));
        assert_eq!(processed(&sched, 1), 80);
        assert_eq!(generated(&sched, 1), [7]);
        sched.advance(&run_result(decode, &[8]));
        assert_eq!(generated(&sched, 1), [7, 8]);
        assert!(sched.in_flight.values().all(|f| f.requeued.is_none()));
        assert!(sched.in_flight.is_empty());
    }
}

/// The first chunk's commit, behind its requeued next chunk, advances the
/// prompt by that chunk alone and leaves the request running and in
/// flight, out of the queue: the step in flight owns it until it commits.
#[test]
fn the_first_chunks_commit_behind_its_requeued_chunk_keeps_the_progress() {
    let mut sched = requeue_sched(true);
    sched.enqueue(make_req(1, &prompt_of(80)));
    let first = sched.construct_batch().expect("the first chunk");
    let second = sched.construct_batch().expect("the requeued chunk");
    assert_eq!(sched.requeued(RequestId(1)), Some(32));
    assert_eq!(
        sched.continuing(RequestId(1)),
        Some(32),
        "the requeued chunk is the row's latest"
    );
    sched.advance(&run_result(first, &[55]));
    assert_eq!(processed(&sched, 1), 32);
    assert!(sched.in_flight.values().all(|f| f.requeued.is_none()));
    assert!(sched.in_flight.contains_key(&RequestId(1)));
    assert!(sched.in_flight_prompt(RequestId(1)));
    assert_eq!(sched.requests.prefill_queue_len(), 0, "still running");
    sched.advance(&run_result(second, &[55]));
    assert_eq!(processed(&sched, 1), 64);
    assert!(!sched.in_flight.contains_key(&RequestId(1)));
    assert_eq!(sched.requests.prefill_queue_len(), 1, "recycled");
    let last = sched.construct_batch().expect("the last chunk");
    assert_eq!(prompt_row(&last).1, 64);
}

/// A prompt that fails at its first chunk's commit, with its next chunk
/// requeued behind it, leaves no in-flight marks behind: they would hold
/// its replica's queued prompts forever. The requeued chunk's commit
/// finds the request gone, and a new prompt is admitted.
#[test]
fn a_requeued_prompt_failing_at_its_chunks_commit_leaves_no_in_flight_marks() {
    let mut sched = requeue_sched(false);
    sched.enqueue(make_req(1, &prompt_of(80)));
    let first = sched.construct_batch().expect("the first chunk");
    let second = sched.construct_batch().expect("the requeued chunk");
    assert_eq!(prompt_row(&second).1, 32);
    let mut failed = run_result(first, &[55]);
    failed.request_errors = vec![(RequestId(1), StreamError::SlowConsumer)];
    sched.advance(&failed);
    assert!(sched.in_flight.values().all(|f| f.requeued.is_none()));
    assert!(!sched.in_flight.contains_key(&RequestId(1)));
    assert!(!sched.in_flight_prompt(RequestId(1)));
    assert!(sched.in_flight.values().all(|f| f.continuing.is_none()));
    sched.advance(&run_result(second, &[55]));
    sched.enqueue(make_req(2, &prompt_of(20)));
    let next = sched.construct_batch().expect("a new prompt is admitted");
    assert_eq!(prompt_row(&next).0, 2);
}

/// A withdrawn construct leaves a requeued prompt to its chunk in flight:
/// that chunk is again its latest and the row stays in flight and
/// running. The next construct requeues it again from the same point.
#[test]
fn a_withdrawn_construct_restores_a_requeued_prompt() {
    let mut sched = requeue_sched(false);
    sched.enqueue(make_req(1, &prompt_of(80)));
    let first = sched.construct_batch().expect("the first chunk");
    let withdrawn = sched.construct_batch().expect("the requeued chunk");
    assert_eq!(prompt_row(&withdrawn).1, 32);
    // A construct withdraws itself before it stamps its KV step; this one
    // is withdrawn after, so its stamp retires with the next step's. The
    // dispatch bookkeeping it undoes is the same.
    sched.withdraw_construct(&withdrawn);
    assert!(sched.in_flight.values().all(|f| f.requeued.is_none()));
    assert_eq!(sched.continuing(RequestId(1)), Some(32));
    assert!(sched.in_flight.contains_key(&RequestId(1)));
    assert!(sched.in_flight_prompt(RequestId(1)));
    assert_eq!(sched.requests.prefill_queue_len(), 0);
    let second = sched.construct_batch().expect("requeued again");
    assert_eq!(prompt_row(&second).1, 32);
    sched.advance(&run_result(first, &[55]));
    sched.advance(&run_result(second, &[55]));
    assert_eq!(processed(&sched, 1), 64);
}

/// A grammar prompt's next chunk rides the step behind its chunk in
/// flight like any other: a chunk that leaves prompt tokens moves no
/// matcher, so the last chunk is masked from the matcher as admitted, and
/// its own chunk in flight is no grammar row in flight.
#[test]
fn a_grammar_prompts_next_chunk_rides_behind_its_chunk_in_flight() {
    for late in [false, true] {
        let mut sched = requeue_sched(false);
        sched.set_step_overlap(StepOverlap::Plain {
            grammar_mask_gate: late,
        });
        let prompt = prompt_of(80);
        sched.enqueue(make_req(1, &prompt));
        sched
            .grammar_constraints
            .insert(RequestId(1), seq_constraint(&[50, 51]));
        // As the driver does: a gated step's masks publish once the step
        // before it commits, or right after launch when none is in flight.
        let publish = |sched: &mut Scheduler| {
            assert_eq!(sched.publish_grammar_masks().is_some(), late);
        };
        let first = sched.construct_batch().expect("the first chunk");
        publish(&mut sched);
        let second = sched
            .construct_batch()
            .expect("the second chunk behind the first, in flight");
        assert_eq!(
            prompt_row(&second),
            (1, 32, prompt[32..64].to_vec()),
            "late {late}"
        );
        sched.advance(&run_result(first, &[55]));
        publish(&mut sched);
        let third = sched
            .construct_batch()
            .expect("the last chunk behind the second, in flight");
        assert_eq!(prompt_row(&third), (1, 64, prompt[64..].to_vec()));
        sched.advance(&run_result(second, &[55]));
        let mask = match &third.grammar_mask_gate {
            Some(gate) => {
                publish(&mut sched);
                gate.take(Duration::ZERO).expect("published")[0][0].clone()
            }
            None => third.sequences[0].token_mask.clone(),
        };
        let allowed: Vec<usize> = mask
            .map(|m| {
                (0..m.len() * 32)
                    .filter(|&t| m[t / 32] >> (t % 32) & 1 == 1)
                    .collect()
            })
            .unwrap_or_default();
        assert_eq!(allowed, [50], "late {late}");
        sched.advance(&run_result(third, &[50]));
        assert_eq!(generated(&sched, 1), [50], "late {late}");
    }
}

/// A spec engine under mixed verify whose executor takes a prompt's next
/// chunk behind its chunk in flight, as the pipeline artifact's chains
/// do: verify steps overlap, a context step launches on the chain, and a
/// verify step is fed from it.
fn spec_requeue_sched(k: usize) -> Scheduler {
    let mut m = model();
    m.page_size = 16;
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 32,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let cfg = Config {
        enable_prefix_caching: false,
        ..spec_config(k)
    };
    let mut sched = new_sched(cfg, m, kv, Some(policy));
    assert!(!sched.decoder.successor_replay);
    sched.spec_caps.mixed_verify = true;
    sched.spec_caps.sampled_rows = true;
    sched.set_step_overlap(StepOverlap::Spec {
        context_steps: ContextStepMode::FeedsVerifyMixed,
        mixed_batches: true,
        grammar_mask_gate: false,
    });
    sched.set_requeues_continuing_prompts(true);
    sched.set_overlap_active(true);
    sched
}

/// A decode-only context step (here a verify width of 0) rides the chain
/// where the executor feeds context steps from it, and only there.
#[test]
fn a_decode_only_context_step_rides_the_chain_on_a_feeding_executor() {
    const K: usize = 2;
    let mut sched = spec_requeue_sched(K);
    sched.set_overlap_active(false);
    sched.enqueue(make_req(1, &prompt_of(8)));
    let prompt = sched.construct_batch().expect("the prompt");
    sched.advance(&spec_result(&sched, run_result(prompt, &[5])));
    sched.set_overlap_active(true);
    let decode = sched.construct_batch().expect("the decode step");
    sched.next_verify_width = Some(0);
    assert_eq!(sched.plan_spec_step(&decode), SpecStepPlan::Context);
    assert!(sched.feeds_rows_on_device(&decode));
    assert!(!sched.unfed_batch_carries_an_in_flight_row(&decode, true));
    for mode in [ContextStepMode::FeedsVerify, ContextStepMode::Async] {
        sched.set_step_overlap(StepOverlap::Spec {
            context_steps: mode,
            mixed_batches: true,
            grammar_mask_gate: false,
        });
        assert!(!sched.feeds_rows_on_device(&decode), "{mode:?}");
    }
}

/// On the artifact a pure prompt step that carries a row of the step in
/// flight, as a request preempted beside its forward would, withdraws: no
/// chain feeds it, and the executor refuses to launch it.
#[test]
fn an_artifact_prompt_step_carrying_a_row_in_flight_withdraws() {
    let mut sched = make_sched(Config::default());
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &prompt_of(8)));
    let prompt = sched.construct_batch().expect("the prompt");
    assert!(prompt.is_prefill());
    assert!(sched.unfed_batch_carries_an_in_flight_row(&prompt, false));
}

/// On an engine that replays the boundary token, a prompt's next chunk
/// still rides the step behind its chunk in flight, carrying the prompt
/// token before it as its replay token.
#[test]
fn a_successor_replay_prompt_requeues_with_its_boundary_token() {
    const K: usize = 2;
    let mut sched = spec_requeue_sched(K);
    sched.decoder.successor_replay = true;
    let prompt = prompt_of(80);
    sched.enqueue(make_req(1, &prompt));
    let first = sched.construct_batch().expect("the first chunk");
    assert_eq!(first.sequences[0].prefill_replay_token, None);
    let second = sched
        .construct_batch()
        .expect("the next chunk behind the first, in flight");
    assert_eq!(prompt_row(&second), (1, 32, prompt[32..64].to_vec()));
    assert_eq!(second.sequences[0].prefill_replay_token, Some(prompt[31]));
    assert!(second.sequences[0].replays_boundary);
}

/// A label-scoring prompt's next chunk rides the step behind its chunk in
/// flight: the scores are read at the retire of the chunk that ends it.
#[test]
fn a_label_scoring_prompt_requeues_its_next_chunk() {
    let mut sched = requeue_sched(false);
    let prompt = prompt_of(80);
    let mut req = make_req(1, &prompt);
    req.label_scoring = Some(Arc::new(engine_core::LabelScoring::new(vec![9])));
    sched.enqueue(req);
    let _first = sched.construct_batch().expect("the first chunk");
    let second = sched
        .construct_batch()
        .expect("the next chunk behind the first, in flight");
    assert_eq!(prompt_row(&second), (1, 32, prompt[32..64].to_vec()));
}

/// On a spec engine whose executor takes prompt continuations, a lone
/// prompt's chunks run as back-to-back context steps, each built from
/// where the one in flight ends, and its first verify step joins behind
/// the last.
#[test]
fn a_spec_prompts_context_steps_run_back_to_back() {
    const K: usize = 2;
    let mut sched = spec_requeue_sched(K);
    let prompt = prompt_of(80);
    sched.enqueue(make_req(1, &prompt));
    let first = sched.construct_batch().expect("the first chunk");
    assert_eq!(first.spec_plan, SpecStepPlan::Context);
    let second = sched.construct_batch().expect("the second chunk");
    assert_eq!(second.spec_plan, SpecStepPlan::Context);
    assert_eq!(prompt_row(&second), (1, 32, prompt[32..64].to_vec()));
    sched.advance(&spec_result(&sched, run_result(first, &[55])));
    assert_eq!(processed(&sched, 1), 32);
    let third = sched.construct_batch().expect("the last chunk");
    assert_eq!(prompt_row(&third), (1, 64, prompt[64..].to_vec()));
    sched.advance(&spec_result(&sched, run_result(second, &[55])));
    let verify = sched
        .construct_batch()
        .expect("the first verify step joins behind the last chunk");
    assert!(matches!(verify.spec_plan, SpecStepPlan::Verify { .. }));
    assert_eq!(verify.sequences[0].cached_token_count, 80);
    sched.advance(&spec_result(&sched, run_result(third, &[7])));
    assert_eq!(generated(&sched, 1), [7]);
}

/// Under mixed verify a continuing prompt row rides the verify step right
/// behind the one carrying its chunk, beside the decode rows that step
/// feeds, built from where its chunk in flight ends.
#[test]
fn a_continuing_prompt_rides_back_to_back_mixed_verify_steps() {
    const K: usize = 2;
    let mut sched = spec_requeue_sched(K);
    sched.set_overlap_active(false);
    sched.enqueue(make_req(1, &prompt_of(8)));
    let decode = sched.construct_batch().expect("the decoder's prompt");
    sched.advance(&spec_result(&sched, run_result(decode, &[5])));
    sched.set_overlap_active(true);

    let prompt = prompt_of(80);
    sched.enqueue(make_req(2, &prompt));
    let first = sched.construct_batch().expect("a mixed verify step");
    assert!(first.is_mixed());
    assert!(matches!(first.spec_plan, SpecStepPlan::Verify { .. }));
    let (id, cached, _) = prompt_row(&first);
    assert_eq!((id, cached), (2, 0));
    let chunk = sched.continuing(RequestId(2)).unwrap();
    let second = sched
        .construct_batch()
        .expect("the next mixed verify step behind the first");
    assert!(second.is_mixed(), "the decoder rides along");
    assert!(matches!(second.spec_plan, SpecStepPlan::Verify { .. }));
    let (id, cached, tokens) = prompt_row(&second);
    assert_eq!((id, cached), (2, chunk));
    assert_eq!(tokens[..], prompt[chunk..chunk + tokens.len()]);
    sched.advance(&mixed_verify_result(first, K));
    assert_eq!(processed(&sched, 2), chunk);
    let third = sched.construct_batch().expect("the next step");
    assert_eq!(prompt_row(&third).1, chunk + tokens.len());
}

/// A prompt a mixed verify step finishes joins the verify step behind
/// it at the prompt's end, fed its token from the step in flight (B1c).
#[test]
fn a_prompt_a_mixed_verify_step_finishes_joins_the_next_verify_step() {
    const K: usize = 2;
    let mut sched = spec_requeue_sched(K);
    sched.set_overlap_active(false);
    sched.enqueue(make_req(1, &prompt_of(8)));
    let decode = sched.construct_batch().expect("the decoder's prompt");
    sched.advance(&spec_result(&sched, run_result(decode, &[5])));
    sched.set_overlap_active(true);

    sched.enqueue(make_req(2, &prompt_of(20)));
    let mixed = sched.construct_batch().expect("a mixed verify step");
    assert!(mixed.is_mixed());
    assert!(matches!(mixed.spec_plan, SpecStepPlan::Verify { .. }));
    assert_eq!(prompt_row(&mixed), (2, 0, prompt_of(20)));
    let next = sched
        .construct_batch()
        .expect("the verify step behind the mixed one");
    assert!(next.is_decode(), "{:?}", batch_ids(&next));
    assert_eq!(batch_ids(&next), [1, 2]);
    assert_eq!(next.sequences[row_of(&next, 2)].cached_token_count, 20);
    assert!(matches!(next.spec_plan, SpecStepPlan::Verify { .. }));
    sched.advance(&mixed_verify_result(mixed, K));
    assert_eq!(generated(&sched, 2).len(), 1, "the prompt's token commits");
}

/// Rows whose next chunk reads what the commit writes keep waiting for
/// it: a cancelled prompt, a recompute resume, any prompt with the requeue
/// off, and every prompt on a spec engine, where it is off by default.
#[test]
fn excluded_prompts_wait_for_their_chunks_commit() {
    // Cancelled while its chunk is in flight.
    let mut sched = requeue_sched(false);
    sched.enqueue(make_req(1, &prompt_of(80)));
    let first = sched.construct_batch().expect("the first chunk");
    sched.request_mgr.enqueue_cancel(RequestId(1));
    assert!(
        sched.construct_batch().is_none(),
        "no requeue once cancelled"
    );
    sched.advance(&run_result(first, &[55]));
    assert!(sched.in_flight.values().all(|f| f.requeued.is_none()));

    // A recompute resume.
    let mut sched = requeue_sched(false);
    let mut resume = make_req(2, &prompt_of(78));
    resume.generated_tokens.extend_from_slice(&[5, 6]);
    resume.recompute = true;
    sched.enqueue(resume);
    let first = sched.construct_batch().expect("the resume's first chunk");
    assert!(sched.continuing(RequestId(2)).is_some());
    assert!(sched.construct_batch().is_none(), "a resume waits");
    sched.advance(&run_result(first, &[55]));
    let next = sched
        .construct_batch()
        .expect("its next chunk after the commit");
    assert_eq!(prompt_row(&next).1, 32);

    // The requeue off.
    let mut sched = requeue_sched(false);
    sched.set_requeues_continuing_prompts(false);
    sched.enqueue(make_req(3, &prompt_of(80)));
    let first = sched.construct_batch().expect("the first chunk");
    assert!(sched.construct_batch().is_none(), "waits for the commit");
    sched.advance(&run_result(first, &[55]));
    assert_eq!(prompt_row(&sched.construct_batch().expect("next")).1, 32);
}

/// A prompt that arrives behind a fed verify step launches in the next
/// construct, whether or not it fills the step's prefill budget: each
/// construct it would wait is a decode step of TTFT, and the deployments
/// measured gain no throughput from fuller context steps.
#[test]
fn prompts_launch_behind_a_verify_step_as_they_arrive() {
    let make = || {
        let m = model();
        let kv = Arc::new(FakeKV::new(256, m.page_size));
        let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
            prefill_token_budget: 64,
            ring_prefill_width: 0,
            ..DefaultSchedulingConfig::default()
        });
        let mut config = spec_config(2);
        config.max_batch_size = 8;
        config.max_seq_len = 1024;
        config.enable_prefix_caching = false;
        config.overlap_enabled = true;
        let mut sched = new_sched(config, m, kv, Some(policy));
        sched.set_overlap_active(true);
        sched
    };
    for (prompts, case) in [
        (&[20][..], "20 of 64 tokens queued"),
        (&[40, 40][..], "80 of 64 tokens queued"),
    ] {
        let mut sched = make();
        sched.enqueue(make_req(1, &prompt_of(40)));
        advance_to_decode(&mut sched, 1);
        let verify = sched.construct_batch().expect("a verify step");
        assert_eq!(verify.spec_plan, SpecStepPlan::Verify { k: 2 }, "{case}");
        for (id, &len) in (2..).zip(prompts) {
            sched.enqueue(make_req(id, &prompt_of(len)));
        }
        // As the overlap loop: build behind the step in flight, then
        // commit it.
        let context = sched.construct_batch().expect("the prompt step");
        advance_one_token(&mut sched, verify);
        assert!(batch_ids(&context).contains(&2), "{case}");
    }
}

/// Under overlap scheduling, a decode row that a mixed verify step did
/// not carry waits for that step's commit: a decode-only construct returns
/// none while the step's prompt row is in flight, so the loop drains the
/// step and the row's next launch has no synchronous step as its `prev`.
/// The default policy carries every selectable decode row, so this one
/// leaves one out of a step that admits a prompt.
#[test]
fn dp2_decode_row_left_out_of_a_mixed_verify_waits_for_its_commit() {
    const K: usize = 3;
    let left_out = RequestId(3);
    let mut policy = spec_dp2_policy(true);
    policy.edit = Some(Box::new(
        move |_: &SchedulingState, decision: Option<SchedulingDecision>| {
            let mut decision = decision?;
            if !decision.prefill_requests.is_empty() {
                decision.decode_requests.retain(|id| *id != left_out);
            }
            Some(decision)
        },
    ));
    let mut sched = spec_dp2_with_a_prompt_under(policy, true, false, make_req(5, &prompt_of(40)));
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    let mixed = sched.construct_batch().expect("mixed batch");
    let mut rows = batch_ids(&mixed);
    rows.sort_unstable();
    assert_eq!(rows, [1, 2, 4, 5], "the policy left request 3 out");
    assert_eq!(mixed.spec_plan, SpecStepPlan::Verify { k: K });
    assert!(!sched.feeds_rows_on_device(&mixed));
    assert!(
        sched.construct_batch().is_none(),
        "the left-out row waits while the mixed step is uncommitted"
    );

    sched.advance(&mixed_verify_result(mixed, K));
    let decode = sched.construct_batch().expect("decode batch");
    assert!(decode.is_decode() && sched.feeds_rows_on_device(&decode));
    let mut rows = batch_ids(&decode);
    rows.sort_unstable();
    assert_eq!(rows, [1, 2, 3, 4, 5]);
}

#[test]
fn dp2_pairing_stats_count_a_mixed_step_once_it_forms() {
    const K: usize = 3;
    let old = |id| tracked_req(id, &prompt_of(40), Duration::from_secs(2));
    let mut sched = spec_dp2_with_a_prompt(true, true, false, old(5));
    sched.config.dp_prefill_max_hold_us = 1_000_000;
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    let mixed = sched.construct_batch().expect("mixed batch");
    assert!(mixed.is_mixed(), "{:?}", batch_ids(&mixed));
    sched.advance(&mixed_verify_result(mixed, K));
    assert_eq!(
        (
            sched.pair_stats.mixed,
            sched.pair_stats.lone_stalling,
            sched.pair_stats.expired
        ),
        (1, 0, 1)
    );

    let decode = sched.construct_batch().expect("decode batch");
    sched.enqueue(old(6));
    sched.dp_replicas.insert(RequestId(6), 1);
    assert!(sched.construct_batch().is_none(), "withdraws");
    sched.advance(&mixed_verify_result(decode, K));
    let mixed = sched
        .construct_batch()
        .expect("mixed batch after the drain");
    assert!(mixed.is_mixed());
    assert_eq!(
        (sched.pair_stats.mixed, sched.pair_stats.expired),
        (2, 2),
        "each lone old prefill expires once; the withdrawn construct counts nothing"
    );
    assert_eq!(
        (sched.pair_stats.paired, sched.pair_stats.held),
        (1, 0),
        "the warm-up prefill of both replicas was paired; nothing was held"
    );
}

#[test]
fn dp2_lone_prefill_is_held_with_and_without_mixed_verify() {
    for mixed_verify in [true, false] {
        let young = tracked_req(5, &prompt_of(40), Duration::ZERO);
        let mut sched = spec_dp2_with_a_prompt(mixed_verify, true, false, young);
        // Leave enough budget for slow test fixtures.
        sched.config.dp_prefill_max_hold_us = 60_000_000;
        let batch = sched.construct_batch().expect("a batch");
        let stats = &sched.pair_stats;
        assert!(
            batch.is_decode(),
            "mixed_verify={mixed_verify}: {:?}",
            batch_ids(&batch)
        );
        assert_eq!(
            batch_ids(&batch),
            [1, 2, 3, 4],
            "mixed_verify={mixed_verify}"
        );
        assert_eq!(
            batch.spec_plan,
            SpecStepPlan::Verify { k: 3 },
            "mixed_verify={mixed_verify}"
        );
        assert_eq!(
            (stats.mixed, stats.held, stats.lone_stalling),
            (0, 1, 0),
            "mixed_verify={mixed_verify}"
        );
    }
}

/// A sampled prompt row rides a mixed verify step with its own sampling
/// parameters, as decode rows do.
#[test]
fn dp2_sampled_prompt_row_plans_a_mixed_verify() {
    let mut prompt = make_req(5, &prompt_of(40));
    prompt.sampling.temperature = 1.0;
    prompt.sampling.top_k = 20;
    let mut sched = spec_dp2_with_a_prompt(true, true, false, prompt);
    let batch = sched.construct_batch().expect("mixed batch");
    assert!(batch.is_mixed());
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 3 });
    let sampling = &batch.sequences[row_of(&batch, 5)].sampling;
    assert!(sampling.temperature > 0.0);
    assert_eq!(sampling.top_k, 20);
    assert!(
        batch
            .sequences
            .iter()
            .filter(|seq| seq.id != RequestId(5))
            .all(|seq| seq.sampling.temperature == 0.0)
    );
}

/// With a vision MEF, an image prompt row keeps a mixed batch on one K=0
/// step, and its decode rows take that step's next drafts. Under overlap
/// scheduling that step feeds no row on device either.
#[test]
fn dp2_image_prompt_row_runs_a_mixed_context_step_that_redrafts_decode_rows() {
    for overlap in [false, true] {
        let prompt = image_req(5, &prompt_of(40), 5..10, 1, 1);
        let mut sched = spec_dp2_with_a_prompt(true, true, true, prompt);
        sched.spec_caps.vision_rows = true;
        sched.set_overlap_active(overlap);
        sched.set_step_overlap(StepOverlap::Off);
        let batch = sched.construct_batch().expect("mixed batch");
        assert!(batch.is_mixed(), "overlap={overlap}");
        assert!(batch.vision.is_some());
        assert_eq!(sched.spec_eligibility(&batch), "mixed_vision");
        assert_eq!(batch.spec_plan, SpecStepPlan::Context);
        assert!(!sched.feeds_rows_on_device(&batch));
        let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..batch.batch_size())
            .map(|row| smallvec![70 + i64::try_from(row).unwrap(); 3])
            .collect();
        let rows: Vec<(RequestId, bool)> = batch
            .sequences
            .iter()
            .map(|seq| (seq.id, seq.is_prefilling))
            .collect();
        sched.advance(&ExecutionResult {
            sampled_tokens: (0..batch.batch_size())
                .map(|_| smallvec![SampledToken::new(99)])
                .collect(),
            request_errors: Vec::new(),
            spec_next_draft_tokens: Some(drafts.clone()),
            spec_next_draft_scores: None,
            spec_verify_lengths: None,
            step_timing: None,
            batch,
        });
        for (row, (id, prefilling)) in rows.into_iter().enumerate() {
            if !prefilling {
                assert_eq!(
                    sched
                        .requests
                        .state(id)
                        .and_then(|s| s.spec.as_ref())
                        .expect("spec state")
                        .draft_tokens_to_verify,
                    drafts[row],
                    "decode row {row}, overlap={overlap}"
                );
            }
        }
    }
}

/// The budget cut of one token per replica row pays for each cached prompt
/// row's boundary replay, so a mixed verify replica fits the tightest
/// per-replica grid boot accepts.
#[test]
fn mixed_verify_replica_with_boundary_replay_fits_the_grid() {
    const K: usize = 3;
    let mut sched = spec_dp2_with_a_prompt(true, true, false, make_req(5, &prompt_of(200)));
    sched.decoder.successor_replay = true;
    let grid = usize::midpoint(128, K * sched.config.max_batch_size);
    let mut cached_chunks = 0;
    while let Some(batch) = sched.construct_batch() {
        if batch.is_decode() {
            break;
        }
        assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: K });
        let splits = batch.data_parallel_splits.clone();
        for replica in 0..2 {
            let rows = splits[replica]..splits[replica + 1];
            let replays = batch.sequences[rows.clone()]
                .iter()
                .filter(|seq| seq.replays_boundary)
                .count();
            cached_chunks += replays;
            let step = verify_tokens(&batch, rows, K) + replays;
            assert!(step <= grid, "replica {replica} feeds {step} > {grid}");
        }
        sched.advance(&mixed_verify_result(batch, K));
    }
    assert!(cached_chunks > 0, "a later chunk replays its boundary");
}

/// At DP1 a mixed verify step beside a replaying prefill row stays inside
/// the budget the boot check charges: every decode row runs and the cut
/// leaves one token for the prefill row.
#[test]
fn dp1_mixed_verify_step_fits_the_budget_with_its_replays() {
    const K: usize = 5;
    const BUDGET: usize = 64;
    const REPLAYS: usize = 1;
    let mut sched = replay_dp1_sched(true, true, 2, BUDGET, 4);
    sched.enqueue(make_req(100, &prompt_of(200)));
    sched.enqueue(make_req(101, &(1000..1200).collect::<Vec<_>>()));

    let first = sched.construct_batch().expect("a mixed verify step");
    assert!(first.is_mixed(), "decode rows beside the prompt row");
    assert_eq!(first.batch_size(), 3, "the head prompt takes the step");
    assert_eq!(first.spec_plan, SpecStepPlan::Verify { k: K });
    assert_eq!(first.input_token_count(), BUDGET - REPLAYS);
    let mut ids = batch_ids(&first);
    ids.sort_unstable();
    assert_eq!(ids, [1, 2, 100], "both decode rows run");
    assert_eq!(
        first
            .sequences
            .iter()
            .filter(|seq| seq.replays_boundary)
            .count(),
        0,
        "a first chunk has nothing to replay"
    );
    sched.advance(&mixed_verify_result(first, K));

    let replayed = sched.construct_batch().expect("a replayed chunk");
    assert_eq!(replayed.spec_plan, SpecStepPlan::Verify { k: K });
    assert_eq!(replayed.input_token_count(), BUDGET - REPLAYS);
    let mut ids = batch_ids(&replayed);
    ids.sort_unstable();
    assert_eq!(ids, [1, 2, 100], "both decode rows run");
    let replays = replayed
        .sequences
        .iter()
        .filter(|seq| seq.replays_boundary)
        .count();
    assert_eq!(replays, REPLAYS, "the prefill row replays");
    assert!(
        replayed.input_token_count() + replays <= BUDGET,
        "{} + {replays} overruns the {BUDGET}-token budget",
        replayed.input_token_count()
    );
}

/// At DP1 the policy plans inside the replay reserve, so a short prompt
/// that the shortest-first fill puts beside a long one still finishes in
/// this step instead of losing its last tokens to the reserve.
#[test]
fn dp1_reserve_keeps_a_trailing_prompt_whole() {
    const BUDGET: usize = 64;
    const SHORT: usize = 4;
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: BUDGET,
        enable_in_flight_batching: true,
        prefill_strategy: crate::PrefillStrategy::Sjf,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = replay_dp1_under(policy, true, 2, 4);
    sched.enqueue(make_req(100, &prompt_of(200)));
    sched.enqueue(make_req(101, &(1000..).take(SHORT).collect::<Vec<i64>>()));

    let batch = sched.construct_batch().expect("a mixed verify step");
    assert!(batch.is_mixed());
    let short = batch
        .sequences
        .iter()
        .find(|seq| seq.id == RequestId(101))
        .expect("the short prompt runs");
    assert_eq!(
        short.active_tokens.len(),
        SHORT,
        "the short prompt runs whole"
    );
    assert!(batch.input_token_count() + 2 <= BUDGET);
}

/// The in-flight batching policy [`replay_dp1_sched`] builds, counting
/// its `schedule` calls on a counter shared with the test. With
/// `ignore_cap`, it plans as if no cap held.
fn counting_policy(budget: usize, ignore_cap: bool) -> (DefaultSchedulingPolicy, Arc<AtomicUsize>) {
    let config = DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: budget,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let mut uncapped = DefaultSchedulingPolicy::new(config);
    let mut policy = DefaultSchedulingPolicy::new(config);
    policy.edit = Some(Box::new(
        move |state: &SchedulingState, decision: Option<SchedulingDecision>| {
            counter.fetch_add(1, Ordering::Relaxed);
            if ignore_cap {
                let mut state = state.clone();
                state.prefill_token_cap = None;
                return uncapped.schedule(&state);
            }
            decision
        },
    ));
    (policy, calls)
}

/// A DP1 mixed verify step whose plan fits the reserve does not replan.
#[test]
fn dp1_reserve_replans_only_a_plan_that_overruns() {
    const BUDGET: usize = 64;
    let (policy, calls) = counting_policy(BUDGET, false);
    let mut sched = replay_dp1_under(policy, true, 1, 4);
    sched.enqueue(make_req(101, &(1000..).take(4).collect::<Vec<i64>>()));
    let before = calls.load(Ordering::Relaxed);
    let batch = sched.construct_batch().expect("a mixed verify step");
    assert_eq!(
        calls.load(Ordering::Relaxed),
        before + 1,
        "the step plans once"
    );
    assert!(batch.is_mixed());
}

/// A DP1 mixed verify step whose policy ignores the cap is still cut to
/// the reserve by the trailing fit.
#[test]
fn dp1_reserve_cuts_a_plan_the_policy_will_not_shrink() {
    const BUDGET: usize = 64;
    let (policy, _calls) = counting_policy(BUDGET, true);
    let mut sched = replay_dp1_under(policy, true, 1, 4);
    sched.enqueue(make_req(100, &prompt_of(200)));
    let batch = sched.construct_batch().expect("a mixed verify step");
    assert!(batch.is_mixed());
    let prefill_rows = batch
        .sequences
        .iter()
        .filter(|seq| seq.id != RequestId(1))
        .count();
    assert!(
        batch.input_token_count() + prefill_rows <= BUDGET,
        "{} + {prefill_rows} overruns the {BUDGET}-token budget",
        batch.input_token_count()
    );
}

/// With mixed verify off, the DP1 cut leaves the policy's decision alone: a
/// prompt chunk still fills the whole budget beside the decode rows.
#[test]
fn dp1_step_without_mixed_verify_keeps_the_policy_decision() {
    const BUDGET: usize = 64;
    let mut sched = replay_dp1_sched(false, true, 2, BUDGET, 4);
    sched.enqueue(make_req(100, &prompt_of(200)));
    sched.enqueue(make_req(101, &(1000..1200).collect::<Vec<_>>()));
    let batch = sched.construct_batch().expect("a mixed step");
    assert!(batch.is_mixed());
    assert_eq!(batch.batch_size(), 3, "the head prompt takes the step");
    assert_eq!(
        batch.input_token_count(),
        BUDGET,
        "the policy's whole step runs"
    );
}

/// At DP1 a step with no decode row replays into no verify, so each chunk,
/// a replaying one included, fills the whole budget.
#[test]
fn dp1_prefill_only_step_fills_the_whole_budget() {
    const BUDGET: usize = 64;
    let mut sched = replay_dp1_sched(true, true, 0, BUDGET, 4);
    sched.enqueue(make_req(100, &prompt_of(200)));
    for chunk in 0..2 {
        let batch = sched.construct_batch().expect("a prompt step");
        assert!(batch.is_prefill());
        assert_eq!(batch.spec_plan, SpecStepPlan::Context);
        assert_eq!(batch.sequences[0].replays_boundary, chunk > 0);
        assert_eq!(batch.input_token_count(), BUDGET, "chunk {chunk}");
        advance_one_token(&mut sched, batch);
    }
}

/// At DP1 a prefill row the cut leaves no token for is dropped and takes no seat.
#[test]
fn dp1_cut_drops_an_emptied_prefill_row() {
    let mut sched = replay_dp1_sched(true, true, 3, 4, 4);
    sched.enqueue(make_req(100, &prompt_of(200)));
    let batch = sched.construct_batch().expect("a decode step");
    assert!(batch.is_decode());
    assert_eq!(batch_ids(&batch), [1, 2, 3], "the prompt takes no seat");
}

/// A mixed batch verifies the mixed width, its prompt row reserves and
/// carries that many MAGIC drafts, and a decode-only batch keeps K.
#[test]
fn mixed_batch_plans_the_mixed_width() {
    let (mut sched, kv) = mixed_verify_sched(3, 256);
    sched.config.speculation.mixed_width = 1;
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    sched.enqueue(make_req(2, &prompt_of(127)));

    let mixed = sched.construct_batch().expect("mixed batch");
    assert_eq!(mixed.spec_plan, SpecStepPlan::Verify { k: 1 });
    let row = row_of(&mixed, 2);
    assert_eq!(mixed.sequences[row].active_tokens.len(), 127);
    let drafts = mixed.spec_draft_tokens.as_ref().expect("verify drafts");
    assert_eq!(&drafts[row][..], &[engine_core::MAGIC_DRAFT_TOKEN_ID]);
    assert_eq!(
        active_pages(&kv, &[2]).len(),
        2,
        "127 + 1 draft ends on the page, but the draft loop's 2 entries do not"
    );

    sched.advance(&mixed_verify_result(mixed, 3));
    let decode = sched.construct_batch().expect("decode batch");
    assert!(decode.is_decode());
    assert_eq!(decode.spec_plan, SpecStepPlan::Verify { k: 3 });
}

/// With no mixed width of its own, a mixed batch verifies the decode
/// schedule's width at its batch size, as MAX Serve's does.
#[test]
fn mixed_batch_follows_the_schedule_without_a_mixed_width() {
    let (mut sched, _kv) = mixed_verify_sched(3, 256);
    sched.config.speculation.mixed_follows_schedule = true;
    sched.config.decode_verify_widths = Some(r#"[{"batch_start": 1, "batch_end": 1, "num_tokens": 3}, {"batch_start": 2, "batch_end": 64, "num_tokens": 2}]"#.parse().expect("a schedule"));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    sched.enqueue(make_req(2, &prompt_of(127)));

    let mixed = sched.construct_batch().expect("mixed batch");
    assert!(mixed.is_mixed());
    assert_eq!(mixed.spec_plan, SpecStepPlan::Verify { k: 2 });
}

/// At a narrow width a decode row still reserves the draft loop past its verify positions.
#[test]
fn mixed_verify_decode_row_reserves_the_draft_loop_at_a_narrow_width() {
    let (mut sched, kv) = mixed_verify_sched(3, 256);
    sched.config.speculation.mixed_width = 1;
    sched.enqueue(make_req(1, &prompt_of(125)));
    advance_to_decode(&mut sched, 1);
    assert_eq!(active_pages(&kv, &[1]).len(), 1);
    sched.enqueue(make_req(2, &[1, 2, 3]));

    let batch = sched.construct_batch().expect("mixed batch");
    assert!(batch.is_mixed());
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 1 });
    assert_eq!(batch.sequences[row_of(&batch, 1)].cached_token_count, 125);
    assert_eq!(active_pages(&kv, &[1]).len(), 2);
}

/// Commits one token per row (and, on a spec config, `k` next drafts).
/// A request bound to a replica that does not hold its prefix is priced
/// on that replica as placement prices it there, with cross-replica
/// copies on (the union hit) and off (a cold recompute).
#[test]
fn a_bound_request_on_a_cold_replica_costs_its_placement_price() {
    let mut m = model();
    m.data_parallel = 2;
    let page = m.page_size;
    let config = Config {
        max_seq_len: 8 * page,
        enable_prefix_caching: true,
        ..Config::default()
    };
    let kv = Arc::new(FakeKV::new(64, page));
    let mut sched = new_sched(config, m, kv, None);
    let prompt = prompt_of(4 * page);
    let mut warm = make_req(1, &prompt);
    warm.max_new_tokens = 1;
    sched.enqueue(warm);
    sched.dp_replicas.insert(RequestId(1), 0);
    while let Some(batch) = sched.construct_batch() {
        advance_one_token(&mut sched, batch);
    }

    let mut follow_up = prompt.clone();
    follow_up.extend(prompt_of(page / 2));
    sched.enqueue(make_req(2, &follow_up));
    sched.dp_replicas.insert(RequestId(2), 1);
    sched.requests.drain_incoming();
    sched.requests.ensure_prefix_keys(page);
    let mut cold_replica_costs = Vec::new();
    for peer_copies in [true, false] {
        sched.unified.kv.set_cross_replica_prefix_copy(peer_copies);
        cold_replica_costs.push(sched.data_parallel_costs_for_test(RequestId(2), 1).1);
        for replica in 0..2 {
            let (bound, placement, local_hits) =
                sched.data_parallel_costs_for_test(RequestId(2), replica);
            assert!(local_hits[0] > 0, "replica 0 holds the prefix");
            assert_eq!(local_hits[1], 0, "replica 1 is cold");
            assert_eq!(
                bound, placement,
                "replica {replica}, peer_copies={peer_copies}"
            );
        }
    }
    assert!(
        cold_replica_costs[0] < cold_replica_costs[1],
        "a peer copy prices the cold replica below a recompute: {cold_replica_costs:?}"
    );
}

fn advance_one_token(sched: &mut Scheduler, batch: ReadyBatch) {
    let rows = batch.batch_size();
    let result = spec_result(
        sched,
        ExecutionResult {
            sampled_tokens: (0..rows)
                .map(|_| smallvec![SampledToken::new(99)])
                .collect(),
            batch,
            ..Default::default()
        },
    );
    sched.advance(&result);
}

/// An overlap scheduling, in-flight batching scheduler with spec at K = `k` (off for `k == 0`)
/// and mixed verify per `mixed_verify`. Request 1 has prefilled and decodes.
fn overlap_sched(k: usize, mixed_verify: bool) -> Scheduler {
    let mut config = if k == 0 {
        overlap_config()
    } else {
        spec_config(k)
    };
    config.overlap_enabled = true;
    let m = model();
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 64,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = new_sched(config, m, kv, Some(policy));
    sched.spec_caps.mixed_verify = mixed_verify;
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    let prefill = sched.construct_batch().expect("prefill");
    advance_one_token(&mut sched, prefill);
    sched
}

/// [`overlap_sched`] at K = 0 under `policy`, with the flag per its config.
fn overlap_sched_under(policy: DefaultSchedulingPolicy) -> Scheduler {
    let mut config = overlap_config();
    config.overlap_enabled = true;
    let m = model();
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    let mut sched = new_sched(config, m, kv, Some(policy));
    sched.spec_caps.mixed_verify = false;
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    let prefill = sched.construct_batch().expect("prefill");
    advance_one_token(&mut sched, prefill);
    sched
}

/// With mixed verify off, spec overlap scheduling still withdraws an eager batch whose row N+1
/// still carries after a pipelined retire of N; it runs once N+1 commits.
#[test]
fn spec_overlap_withdraws_an_eager_batch_after_a_pipelined_retire() {
    let mut sched = overlap_sched(2, false);
    sched.set_step_overlap(StepOverlap::Off);
    let n = sched.construct_batch().expect("spec decode batch N");
    let n1 = sched.construct_batch().expect("N+1 re-dispatches");
    assert!(sched.feeds_rows_on_device(&n1));
    advance_one_token(&mut sched, n);
    sched.force_spec_off_for_test();
    assert!(sched.construct_batch().is_none());
    assert!(
        sched.construct_batch().is_none(),
        "a withdraw leaves N+1 in flight"
    );

    advance_one_token(&mut sched, n1);
    let eager = sched.construct_batch().expect("runs once N+1 commits");
    assert_eq!(eager.spec_plan, SpecStepPlan::Context);
    assert!(!sched.feeds_rows_on_device(&eager));
}

/// With spec off, a mixed batch feeds its decode rows on device, so after
/// a pipelined retire it re-dispatches row 1 while N+1 still carries it,
/// one step ahead of the host's cache length, beside the new prompt.
#[test]
fn plain_overlap_mixes_a_prompt_beside_a_row_still_in_flight() {
    let mut sched = overlap_sched(0, false);
    let n = sched.construct_batch().expect("decode batch N");
    let n1 = sched.construct_batch().expect("N+1 re-dispatches");
    assert!(sched.feeds_rows_on_device(&n1));
    let n1_cached = n1.sequences[0].cached_token_count;
    advance_one_token(&mut sched, n);
    sched.enqueue(make_req(2, &[4, 5, 6, 7]));

    let mixed = sched
        .construct_batch()
        .expect("a mixed step launches behind N+1");
    assert!(mixed.is_mixed());
    assert!(sched.feeds_rows_on_device(&mixed));
    let decoding = mixed
        .sequences
        .iter()
        .find(|s| s.id == RequestId(1))
        .expect("row 1 re-dispatched");
    assert!(!decoding.is_prefilling);
    assert_eq!(decoding.cached_token_count, n1_cached + 1);
}

/// With the flag on and mixed verify off, an unfed synchronous step in
/// flight does not hold a prompt step back: the executor declined the
/// async launch, and the unfed-sync hold stays on mixed verify, so the
/// prompt step (which carries no decode row here) runs.
#[test]
fn flag_on_plain_overlap_prompt_step_runs_beside_an_unfed_synchronous_step() {
    let mut policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 64,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    policy.edit = Some(Box::new(
        |_: &SchedulingState, decision: Option<SchedulingDecision>| {
            let mut decision = decision?;
            if !decision.prefill_requests.is_empty() {
                decision.decode_requests.clear();
            }
            Some(decision)
        },
    ));
    let mut sched = overlap_sched_under(policy);
    sched.construct_batch().expect("decode batch N");
    let n1 = sched.construct_batch().expect("N+1 re-dispatches");
    assert!(sched.feeds_rows_on_device(&n1));
    // The executor declined the re-dispatched decode step's async launch,
    // so it runs synchronously and its row waits for the commit.
    sched.note_launch_ran_synchronously();
    sched.enqueue(make_req(2, &[4, 5, 6, 7]));
    let prompt = sched
        .construct_batch()
        .expect("the prompt step runs beside the unfed synchronous step");
    assert!(prompt.is_prefill(), "{:?}", batch_ids(&prompt));
    assert_eq!(batch_ids(&prompt), [2]);
}

/// A failed retire of N+1 retires its step, so a row it did not fail (in the engine, a
/// preempted row) does not keep withdrawing later constructs.
#[test]
fn spec_overlap_runs_an_eager_batch_after_an_abandoned_launch() {
    let mut sched = overlap_sched(2, false);
    sched.enqueue(make_req(2, &[1, 2, 3]));
    let prefill = sched.construct_batch().expect("prefill of request 2");
    advance_one_token(&mut sched, prefill);
    let n = sched.construct_batch().expect("spec decode batch N");
    let n1 = sched.construct_batch().expect("N+1 re-dispatches");
    advance_one_token(&mut sched, n);
    sched.fail_retire(&[RequestId(1)], n1.batch_id, "retire failed");
    sched.force_spec_off_for_test();

    let eager = sched.construct_batch().expect("no step is in flight");
    assert_eq!(batch_ids(&eager), [2]);
    assert_eq!(eager.spec_plan, SpecStepPlan::Context);
}

/// Under overlap scheduling a mixed verify that would re-dispatch an in-flight row withdraws,
/// then runs from host state once that step commits; a decode-only verify still chains.
#[test]
fn mixed_verify_under_overlap_drains_then_runs_synchronously() {
    let mut sched = overlap_sched(3, true);
    sched.set_step_overlap(StepOverlap::Off);
    let decode = sched.construct_batch().expect("decode verify");
    assert!(decode.is_decode());
    assert_eq!(decode.spec_plan, SpecStepPlan::Verify { k: 3 });
    assert!(sched.feeds_rows_on_device(&decode));
    assert!(sched.chains(RequestId(1)));

    sched.enqueue(make_req(2, &[4, 5, 6, 7]));
    assert!(sched.construct_batch().is_none());

    advance_one_token(&mut sched, decode);
    let mixed = sched.construct_batch().expect("mixed verify");
    assert!(mixed.is_mixed());
    assert_eq!(mixed.spec_plan, SpecStepPlan::Verify { k: 3 });
    assert!(mixed.spec_draft_tokens.is_some());
    assert!(!sched.feeds_rows_on_device(&mixed));
    assert!(sched.step_feed().unwrap().chains.is_empty());
}

/// A pipelined retire of N leaves N's rows in flight in N+1, so a mixed batch carrying them
/// withdraws instead of running from stale host state.
#[test]
fn mixed_verify_under_overlap_withdraws_after_a_pipelined_retire() {
    let mut sched = overlap_sched(3, true);
    sched.set_step_overlap(StepOverlap::Off);
    let n = sched.construct_batch().expect("decode verify N");
    let n1 = sched
        .construct_batch()
        .expect("decode verify N+1 re-dispatches");
    assert!(n1.is_decode() && sched.feeds_rows_on_device(&n1));
    advance_one_token(&mut sched, n);

    sched.enqueue(make_req(2, &[4, 5, 6, 7]));
    let n2 = sched.construct_batch();
    assert!(
        n2.is_none(),
        "a mixed batch carrying N+1's in-flight row must withdraw, got {:?}",
        n2.map(|b| batch_ids(&b))
    );
}

/// A failed retire of N+1 still retires its step, so a mixed construct holding a row it did
/// not fail runs instead of withdrawing with nothing to drain.
#[test]
fn mixed_verify_under_overlap_runs_after_an_abandoned_launch() {
    let mut sched = overlap_sched(3, true);
    sched.enqueue(make_req(2, &[1, 2, 3]));
    let prefill = sched.construct_batch().expect("prefill of request 2");
    advance_one_token(&mut sched, prefill);
    let n = sched.construct_batch().expect("decode verify N");
    let n1 = sched
        .construct_batch()
        .expect("decode verify N+1 re-dispatches");
    advance_one_token(&mut sched, n);
    sched.fail_retire(&[RequestId(1)], n1.batch_id, "retire failed");

    sched.enqueue(make_req(3, &[4, 5, 6, 7]));
    let mixed = sched.construct_batch().expect("no step is in flight");
    assert!(mixed.is_mixed());
    assert_eq!(mixed.spec_plan, SpecStepPlan::Verify { k: 3 });
}

/// An overlapped decode verify reserves two verify spans, its previous step
/// possibly in flight. A mixed verify reserves one until the armed feed lets
/// it ride that step too; see `spec_reserve_width`.
#[test]
fn a_mixed_verify_under_overlap_reserves_one_verify_span() {
    for mixed in [false, true] {
        let (mut sched, kv) = mixed_verify_sched(3, 256);
        sched.set_overlap_active(true);
        sched.set_step_overlap(StepOverlap::Off);
        sched.enqueue(make_req(1, &prompt_of(120)));
        advance_to_decode(&mut sched, 1);
        if mixed {
            sched.enqueue(make_req(2, &[1, 2, 3]));
        }
        let batch = sched.construct_batch().expect("verify batch");
        assert_eq!(batch.is_mixed(), mixed);
        assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 3 });
        let expected = if mixed { 1 } else { 2 };
        assert_eq!(active_pages(&kv, &[1]).len(), expected, "mixed={mixed}");
    }
}

/// A mixed verify step's KV step sizes a prompt row's query past its
/// chunk by the MAGIC drafts, as it does a decode row's by its drafts.
#[test]
fn a_mixed_verify_kv_step_counts_the_prompt_rows_drafts() {
    let (mut sched, _kv) = mixed_verify_sched(3, 64);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    sched.enqueue(make_req(2, &prompt_of(20)));

    let batch = sched.construct_batch().expect("mixed batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 3 });
    let cache = batch.kv_inputs.class0().cache_lengths.clone();
    let longest = batch
        .sequences
        .iter()
        .zip(&cache)
        .map(|(seq, &c)| c + u32::try_from(seq.active_tokens.len() + 3).expect("fits"))
        .max()
        .expect("rows");
    assert_eq!(batch.kv_steps[0].max_lengths, [20 + 3, longest]);
}

/// A mixed verify step's split record puts the `1 + K` wide verify row in
/// its decode view, so the scheduler must pass the verify width.
#[test]
fn a_mixed_verify_split_record_takes_the_verify_width() {
    let (mut sched, _kv) = mixed_verify_sched(3, 64);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    sched.enqueue(make_req(2, &prompt_of(20)));

    let batch = sched.construct_batch().expect("mixed batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 3 });
    let record = batch.kv_steps[0].mixed_step_split;
    let (decode, prefill) = if batch.sequences[0].is_prefilling {
        (record[4], record[2])
    } else {
        (record[2], record[4])
    };
    assert_eq!(record[0], 1, "one row in the head view: {record:?}");
    assert_eq!(decode, 1 + 3, "the verify row is 1 + K wide: {record:?}");
    assert_eq!(
        prefill,
        20 + 3,
        "the chunk with its MAGIC drafts: {record:?}"
    );
}

// ---- Task 11: spec eligibility gate tests ----------------------------------

// ---- Task 23: prefill-seed tests ------------------------------------------

#[test]
fn prefill_seeds_spec_draft_tokens_from_exec_result() {
    // Run a request through prefill with spec_next_draft_tokens = Some([[10, 11]])
    // in the ExecutionResult. With spec.enabled=true, advance() must seed
    // SpecState so the first decode step can run as a spec step without a
    // manual set_spec_draft_tokens call.
    let mut sched = make_sched(spec_config(2));
    let id = RequestId(1);
    sched.enqueue(make_req(id.0, &[1, 2, 3]));

    let prefill_batch = sched.construct_batch().expect("prefill batch");
    assert!(prefill_batch.is_prefill());
    let n = prefill_batch.batch_size();

    let prefill_result = ExecutionResult {
        sampled_tokens: (0..n).map(|_| smallvec![SampledToken::new(99)]).collect(),
        batch: prefill_batch,
        request_errors: Vec::new(),
        spec_next_draft_tokens: Some(smallvec![smallvec![10_i64, 11]]),
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        step_timing: None,
    };
    sched.advance(&prefill_result);

    // SpecState should have been seeded from the prefill flow-back.
    assert_eq!(
        sched.spec_state_len(),
        1,
        "advance must seed SpecState from spec_next_draft_tokens on prefill completion"
    );

    // The next decode batch must carry the seeded draft tokens.
    let decode_batch = sched.construct_batch().expect("decode batch");
    assert!(decode_batch.is_decode());
    let drafts = decode_batch
        .spec_draft_tokens
        .expect("SpecState seeded from prefill must yield a spec-eligible decode batch");
    assert_eq!(drafts.len(), 1);
    assert_eq!(
        drafts[0].as_slice(),
        &[10_i64, 11],
        "draft tokens must match the prefill flow-back values"
    );
}

// ---- Vision batch construction -----------------------------------------

/// A `prompt_len`-token request carrying one image per `(start, len)`
/// placeholder run, with content keys `100, 101, ...` in run order.
// Test-fixture geometry is tiny; none of the casts can truncate or wrap.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn vision_req(id: u64, prompt_len: usize, runs: &[(usize, usize)]) -> Request {
    let prompt: Vec<i64> = (0..prompt_len as i64).collect();
    let mut req = make_req(id, &prompt);
    for (k, &(start, len)) in runs.iter().enumerate() {
        let content_key = 100 + k as i64;
        req.images.push(engine_core::RequestImage {
            content_key,
            image_token_indices: (start..start + len).map(|i| i as i32).collect(),
            num_tokens: len as u32,
            source: engine_core::EmbeddingSource::HostBytes(Arc::from(
                Vec::new().into_boxed_slice(),
            )),
            grid: engine_core::request::MediaGrid::Unknown,
            positions: None,
        });
        req.media_content_keys.push(content_key);
    }
    // Mirror Engine::enqueue_request's default media stamp (Shared —
    // media-aware page hashes make sharing safe).
    req.prefix_cache_policy = PrefixCachePolicy::Shared;
    req
}

fn chunked_model() -> ModelParams {
    ModelParams {
        name: "test".into(),
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 64,
            ..Default::default()
        }],
        page_size: 1024,
        vocab_size: 256,
        ..Default::default()
    }
}

/// Non-spec scheduler whose policy chunks any prompt over `budget`.
fn chunked_vision_sched(budget: usize) -> Scheduler {
    use crate::default_scheduling_policy::{DefaultSchedulingConfig, DefaultSchedulingPolicy};
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: budget,
        ..DefaultSchedulingConfig::default()
    });
    let m = chunked_model();
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    let config = Config {
        max_batch_size: 8,
        max_seq_len: 4096,
        ..Config::default()
    };
    new_sched(config, m, kv, Some(policy))
}

/// The chunked vision scheduler over the real pool with the embedding
/// leaf declared: `device_vision_cache` on, a vision MEF path set and a
/// nonzero hidden size, as a device-vision engine boots. The cache comes
/// back too, so a test can write rows and read the leaf's usage.
fn device_vision_sched(budget: usize) -> (Scheduler, UnifiedKvCache) {
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: budget,
        ..DefaultSchedulingConfig::default()
    });
    let mut m = chunked_model();
    m.hidden_size = 512;
    let config = Config {
        max_batch_size: 8,
        max_seq_len: 4096,
        device_vision_cache: true,
        vision_mef_path: "vision.mef".to_owned(),
        ..Config::default()
    };
    let cache = UnifiedKvCache::new(&config, &m, 1 << 26, engine_kv::test_util::TEST_SM_COUNT)
        .expect("the device-vision pool plans");
    (
        Scheduler::new(config, &m, Arc::new(cache.clone()), Some(policy)),
        cache,
    )
}

#[test]
fn vision_prefill_populates_batch_vision_and_decode_does_not() {
    let mut sched = make_sched(Config::default());
    sched.enqueue(vision_req(1, 10, &[(3, 4)]));

    let batch = sched.construct_batch().expect("prefill batch");
    let vision = batch.vision.as_ref().expect("vision prefill sets vision");
    assert_eq!(vision.rows, 4);
    assert_eq!(vision.image_token_indices.as_slice(), &[3, 4, 5, 6]);
    assert!(
        vision.embeddings.is_empty() && vision.hidden == 0,
        "embeddings/hidden are the executor's to fill"
    );

    let toks: Vec<i64> = batch.sequences.iter().map(|_| 0).collect();
    sched.advance(&run_result(batch, &toks));
    let decode = sched.construct_batch().expect("decode batch");
    assert!(decode.is_decode());
    assert!(decode.vision.is_none(), "decode steps never carry vision");
}

#[test]
fn overlap_active_decode_batches_never_carry_vision() {
    // The overlap async chains are decode-only and have no image inputs;
    // running them safely on a vision engine rests on decode batches never
    // carrying vision. Exercise the overlap allow-set path too (a second
    // construct while the first decode is still in flight).
    let mut sched = make_sched(overlap_config());
    sched.set_overlap_active(true);
    sched.enqueue(vision_req(1, 10, &[(3, 4)]));

    let prefill = sched.construct_batch().expect("prefill batch");
    assert!(
        prefill.vision.is_some(),
        "prefill carries the vision inputs"
    );
    let toks: Vec<i64> = prefill.sequences.iter().map(|_| 0).collect();
    sched.advance(&run_result(prefill, &toks));

    let b_n = sched.construct_batch().expect("decode batch N");
    assert!(b_n.is_decode());
    assert!(b_n.vision.is_none(), "decode batches never carry vision");
    let b_n1 = sched.construct_batch().expect("in-flight decode batch N+1");
    assert!(b_n1.is_decode());
    assert!(
        b_n1.vision.is_none(),
        "an in-flight re-dispatched decode row carries no vision either"
    );
}

/// An image prompt's prefill launches on the plain prefill chain, which
/// samples on device, so its row joins the decode behind it like a text
/// prompt's. The decode carries no vision: the images are in KV by then.
#[test]
fn plain_overlap_seats_an_image_prompt_in_the_decode_behind_it() {
    let mut sched = make_sched(overlap_config());
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    sched.enqueue(vision_req(2, 10, &[(3, 4)]));
    let prefill = sched.construct_batch().expect("the image prefill");
    assert_eq!(batch_ids(&prefill), [2]);
    assert!(prefill.vision.is_some());

    let decode = sched
        .construct_batch()
        .expect("the decode behind the image prefill");
    assert_eq!(batch_ids(&decode), [1, 2]);
    assert!(decode.is_decode());
    assert!(
        decode.vision.is_none(),
        "a joined image row carries no vision"
    );
    let joined = &decode.sequences[row_of(&decode, 2)];
    assert_eq!(joined.cached_token_count, 10, "starts at the prompt's end");
}

#[test]
fn text_only_prefill_leaves_batch_vision_none() {
    let mut sched = make_sched(Config::default());
    sched.enqueue(make_req(1, &[1, 2, 3]));
    let batch = sched.construct_batch().expect("prefill batch");
    assert!(batch.vision.is_none());
}

#[test]
fn chunked_vision_prefill_selects_in_window_images_per_chunk() {
    // 512-token prompt, 256-token chunks; image A at [10, 14), image B at
    // [300, 304). Chunk 0 must carry only A (window-relative indices),
    // chunk 1 only B (offset by the 256 cached tokens).
    let mut sched = chunked_vision_sched(256);
    sched.enqueue(vision_req(1, 512, &[(10, 4), (300, 4)]));

    let b0 = sched.construct_batch().expect("chunk 0");
    let v0 = b0.vision.as_ref().expect("chunk 0 carries image A");
    assert_eq!(v0.rows, 4);
    assert_eq!(v0.image_token_indices.as_slice(), &[10, 11, 12, 13]);
    let toks: Vec<i64> = b0.sequences.iter().map(|_| 0).collect();
    sched.advance(&run_result(b0, &toks));

    let b1 = sched.construct_batch().expect("chunk 1");
    let v1 = b1.vision.as_ref().expect("chunk 1 carries image B");
    assert_eq!(v1.rows, 4, "image A is behind the window and excluded");
    // Prompt-relative 300..304 less the 256 cached tokens.
    assert_eq!(v1.image_token_indices.as_slice(), &[44, 45, 46, 47]);
}

#[test]
fn chunk_straddling_image_scatters_only_active_rows() {
    let mut sched = chunked_vision_sched(256);
    sched.enqueue(vision_req(1, 512, &[(250, 10)]));

    let b0 = sched.construct_batch().expect("chunk 0");
    let v0 = b0
        .vision
        .as_ref()
        .expect("straddler is in chunk 0's window");
    assert_eq!(v0.rows, 6);
    assert_eq!(b0.sequences[0].images[0].num_tokens, 10);
    let expected0: Vec<i32> = (250..256).collect();
    assert_eq!(v0.image_token_indices.as_slice(), expected0.as_slice());
    let toks: Vec<i64> = b0.sequences.iter().map(|_| 0).collect();
    sched.advance(&run_result(b0, &toks));

    let b1 = sched.construct_batch().expect("chunk 1");
    let v1 = b1
        .vision
        .as_ref()
        .expect("straddler is in chunk 1's window");
    assert_eq!(v1.rows, 4);
    assert_eq!(b1.sequences[0].images[0].num_tokens, 10);
    let expected1: Vec<i32> = (0..4).collect();
    assert_eq!(v1.image_token_indices.as_slice(), expected1.as_slice());
}

#[test]
fn large_image_fits_small_inject_capacity_across_chunks() {
    let mut sched = chunked_vision_sched(256);
    sched.config.max_image_embedding_rows = 256;
    let (req, stream) = with_stream(vision_req(1, 768, &[(128, 512)]));
    sched.enqueue(req);

    for expected_rows in [128, 256, 128] {
        let batch = sched
            .construct_batch()
            .expect("image chunk fits inject capacity");
        let vision = batch.vision.as_ref().unwrap();
        assert_eq!(vision.rows, expected_rows);
        assert_eq!(batch.sequences[0].images[0].num_tokens, 512);
        assert!(
            vision
                .image_token_indices
                .iter()
                .all(|&index| (0..256).contains(&index))
        );
        assert!(stream.error().is_none());
        sched.advance(&run_result(batch, &[0]));
    }
}

#[test]
fn video_placeholder_gaps_do_not_schedule_vision_work() {
    let mut sched = chunked_vision_sched(256);
    let mut req = vision_req(1, 768, &[(10, 4)]);
    req.images[0].image_token_indices = smallvec![10, 11, 600, 601];
    sched.enqueue(req);

    let first = sched.construct_batch().unwrap();
    assert_eq!(
        first
            .vision
            .as_ref()
            .unwrap()
            .image_token_indices
            .as_slice(),
        &[10, 11]
    );
    sched.advance(&run_result(first, &[0]));
    let gap = sched.construct_batch().unwrap();
    assert!(gap.vision.is_none());
    assert!(gap.sequences[0].images.is_empty());
    sched.advance(&run_result(gap, &[0]));
    let last = sched.construct_batch().unwrap();
    assert_eq!(
        last.vision.as_ref().unwrap().image_token_indices.as_slice(),
        &[88, 89]
    );
}

#[test]
fn vision_prefix_hit_counts_only_remaining_placeholders() {
    let mut req = vision_req(1, 512, &[(250, 10)]);
    req.processed_prompt_tokens = 256;
    let seq = super::make_sequence_info(&req, 256, true, false, false);
    let sched = make_sched(Config {
        max_image_embedding_rows: 4,
        ..Config::default()
    });
    assert!(sched.vision_admission_error(&seq).is_none());
    assert_eq!(Scheduler::seq_vision_rows(&seq), 4);
    let mut batch = ReadyBatch::default();
    batch.sequences.push(seq);
    batch.row_offsets = smallvec![0, 256];
    batch.build_vision();
    assert_eq!(
        batch
            .vision
            .as_ref()
            .unwrap()
            .image_token_indices
            .as_slice(),
        &[0, 1, 2, 3]
    );
}

/// Encoder inputs: what a local encode would consume.
fn encoder_inputs_source() -> engine_core::EmbeddingSource {
    engine_core::EmbeddingSource::Inputs(Arc::new(engine_core::vision_plan::VisionInputs {
        tensors: std::collections::BTreeMap::new(),
        rows: 10,
    }))
}

#[test]
fn an_encoder_only_engine_fails_a_chunk_that_needs_its_tower() {
    let mut req = vision_req(1, 512, &[(250, 10)]);
    let mut sched = make_sched(Config {
        encoder_pulls_required: true,
        ..Config::default()
    });
    let pulled = super::make_sequence_info(&req, 512, true, false, false);
    assert!(sched.vision_admission_error(&pulled).is_none());

    req.images[0].source = encoder_inputs_source();
    let unpulled = super::make_sequence_info(&req, 512, true, false, false);
    assert!(matches!(
        sched.vision_admission_error(&unpulled),
        Some(StreamError::MediaUnpulled(msg)) if msg.contains("100")
    ));
    // A preferred engine encodes it.
    sched.config.encoder_pulls_required = false;
    assert!(sched.vision_admission_error(&unpulled).is_none());
}

/// Every chunk of a pulled image's prefill passes an encoder-only
/// engine's admission; a chunk whose image needs the tower fails.
#[test]
fn pulled_rows_pass_every_chunk_on_an_encoder_only_engine() {
    let mut sched = chunked_vision_sched(256);
    sched.config.encoder_pulls_required = true;
    let (req, stream) = with_stream(vision_req(1, 512, &[(10, 4), (300, 4)]));
    sched.enqueue(req);
    for _ in 0..2 {
        let batch = sched.construct_batch().unwrap();
        assert!(stream.error().is_none());
        sched.advance(&run_result(batch, &[0]));
    }
    assert!(stream.error().is_none());

    let mut sched = chunked_vision_sched(256);
    sched.config.encoder_pulls_required = true;
    let mut req = vision_req(2, 512, &[(10, 4)]);
    req.images[0].source = encoder_inputs_source();
    let (req, stream) = with_stream(req);
    sched.enqueue(req);
    let _ = sched.construct_batch();
    assert!(matches!(
        stream.error(),
        Some(StreamError::MediaUnpulled(_))
    ));
}

/// Runs `batch`, first checking that it carries a prefill whose images
/// all hold pulled rows: nothing in it would launch the tower.
fn run_pulled_prefill(sched: &mut Scheduler, batch: ReadyBatch) {
    let seq = &batch.sequences[0];
    assert!(seq.is_prefilling);
    assert!(
        seq.images
            .iter()
            .all(|img| matches!(img.source, engine_core::EmbeddingSource::HostBytes(_))),
        "a prefill lost its pulled rows"
    );
    sched.advance(&run_result(batch, &[0]));
}

/// A request preempted mid-prefill and again in decode recomputes from the
/// pulled rows it kept, so an encoder-only engine never needs its tower.
#[test]
fn an_encoder_only_engine_recomputes_a_preempted_request_from_its_pulled_rows() {
    let mut sched = chunked_vision_sched(256);
    sched.config.encoder_pulls_required = true;
    let mut req = vision_req(1, 512, &[(250, 10)]);
    req.max_new_tokens = 100;
    let (req, stream) = with_stream(req);
    sched.enqueue(req);
    let first = sched.construct_batch().unwrap();
    assert!(!first.sequences[0].images.is_empty());
    run_pulled_prefill(&mut sched, first);
    sched.preempt_for_test(RequestId(1));
    for _ in 0..2 {
        let batch = sched.construct_batch().unwrap();
        run_pulled_prefill(&mut sched, batch);
    }
    let decode = sched.construct_batch().unwrap();
    assert!(!decode.sequences[0].is_prefilling);
    sched.advance(&run_result(decode, &[0]));
    sched.preempt_for_test(RequestId(1));
    let resumed = sched.construct_batch().unwrap();
    assert!(!resumed.sequences[0].images.is_empty());
    run_pulled_prefill(&mut sched, resumed);
    assert!(stream.error().is_none());
}

/// An import that falls back to a local prefill on an encoder-only
/// decoder prefills from the rows it pulled for the import.
#[test]
fn an_encoder_only_engine_prefills_a_fallen_back_import_from_its_pulled_rows() {
    use engine_core::disagg::{Disaggregation, KvImport};

    let mut sched = chunked_vision_sched(256);
    sched.config.encoder_pulls_required = true;
    let mut req = vision_req(1, 512, &[(250, 10)]);
    req.disaggregation = Some(Disaggregation::Import(Arc::new(KvImport::new(Arc::from(
        &b"handle"[..],
    )))));
    let (req, stream) = with_stream(req);
    sched.enqueue(req);
    sched.requests.drain_incoming();
    assert_eq!(sched.requests.import_count(), 1);
    sched.fall_back_import(
        RequestId(1),
        &engine_core::disagg::KvTransferError::NotResident,
    );
    assert_eq!(sched.requests.import_count(), 0);
    for _ in 0..2 {
        let batch = sched.construct_batch().unwrap();
        run_pulled_prefill(&mut sched, batch);
    }
    assert!(stream.error().is_none());
}

#[test]
fn boundary_replay_trims_a_chunk_that_only_its_boundary_row_overflows() {
    let mut req = vision_req(1, 512, &[(250, 10)]);
    req.processed_prompt_tokens = 256;
    let mut sched = make_sched(Config {
        max_image_embedding_rows: 4,
        ..Config::default()
    });
    let full = super::make_sequence_info(&req, 4, true, true, false);
    assert_eq!(full.vision_window(), 255..260);
    assert_eq!(Scheduler::seq_vision_rows(&full), 5);
    sched.enqueue(req);
    sched.requests.drain_incoming();
    sched.requests.activate_from_prefill_queue(RequestId(1));
    let trimmed = sched.trim_replay_to_vision_capacity(RequestId(1), full);
    assert_eq!(trimmed.active_tokens.len(), 3);
    assert_eq!(Scheduler::seq_vision_rows(&trimmed), 4);
    assert!(sched.vision_admission_error(&trimmed).is_none());
}

#[test]
fn multiple_sequences_scatter_partial_images_after_prior_tokens() {
    let mut first = vision_req(1, 20, &[(1, 5), (12, 2)]);
    first.processed_prompt_tokens = 4;
    let second = vision_req(2, 20, &[(2, 6)]);
    let mut batch = ReadyBatch::default();
    batch
        .sequences
        .push(super::make_sequence_info(&first, 10, true, false, false));
    batch
        .sequences
        .push(super::make_sequence_info(&second, 4, true, false, false));
    batch.row_offsets = smallvec![0, 10, 14];

    batch.build_vision();

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.rows, 6);
    assert_eq!(vision.image_token_indices.as_slice(), &[0, 1, 8, 9, 12, 13]);
    assert_eq!(Scheduler::seq_vision_rows(&batch.sequences[0]), 4);
    assert_eq!(Scheduler::seq_vision_rows(&batch.sequences[1]), 2);
}

#[test]
fn vision_cache_refs_acquired_at_admission_and_released_at_completion() {
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(1024)));
    let mut sched = make_sched(Config::default());
    sched.set_vision_cache(Some(Arc::clone(&cache)));
    let mut req = vision_req(1, 10, &[(3, 4)]);
    req.max_new_tokens = 1;
    sched.enqueue(req);

    let batch = sched.construct_batch().expect("prefill batch");
    assert_eq!(
        cache.lock().unwrap().request_ref_count(1),
        1,
        "prefill admission must acquire the request's content keys"
    );
    // Simulate the executor's post-encode insert: the admission-time ref
    // must pin the new entry.
    cache
        .lock()
        .unwrap()
        .insert(100, Arc::from(vec![0u8; 8].into_boxed_slice()), 4);
    assert_eq!(cache.lock().unwrap().ref_count(100), Some(2));

    // max_new_tokens = 1: the prefill's sampled token completes the
    // request, so advance runs the termination path.
    let toks: Vec<i64> = batch.sequences.iter().map(|_| 0).collect();
    sched.advance(&run_result(batch, &toks));
    assert_eq!(
        cache.lock().unwrap().ref_count(100),
        Some(0),
        "completion must release the request's refs"
    );
    assert_eq!(cache.lock().unwrap().request_ref_count(1), 0);
}

/// A row whose KV import landed (here a prompt carrying a landed handle)
/// requeues its next chunk like any row: the executor never reads the
/// handle.
#[test]
fn a_landed_import_row_requeues_and_joins() {
    use engine_core::disagg::{Disaggregation, KvImport};

    let mut sched = requeue_sched(false);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let prompt = prompt_of(40);
    sched.enqueue(make_req(2, &prompt));
    let first = sched.construct_batch().expect("the first chunk");
    sched
        .requests
        .get_mut(RequestId(2))
        .map(|req| {
            req.disaggregation = Some(Disaggregation::Import(Arc::new(KvImport::new(Arc::from(
                &b"landed"[..],
            )))));
        })
        .expect("active");
    let chunk = prompt_row(&first).2.len();
    assert!(chunk < prompt.len());
    let second = sched.construct_batch().expect("the next chunk, requeued");
    let (id, cached, _) = prompt_row(&second);
    assert_eq!((id, cached), (2, chunk));
}

/// Under overlap an image prompt's next chunk rides the step behind its
/// chunk in flight, and that chunk's commit keeps the image the next
/// chunk still reads pinned.
#[test]
fn an_image_prompts_requeued_chunk_keeps_its_image_pinned() {
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(1024)));
    let mut sched = chunked_vision_sched(256);
    sched.set_vision_cache(Some(Arc::clone(&cache)));
    sched.set_overlap_active(true);
    sched.enqueue(vision_req(1, 512, &[(250, 10)]));
    let b0 = sched.construct_batch().expect("chunk 0");
    cache
        .lock()
        .unwrap()
        .insert(100, Arc::from(vec![0u8; 8].into_boxed_slice()), 10);
    let b1 = sched
        .construct_batch()
        .expect("chunk 1 behind chunk 0, in flight");
    let (id, cached, _) = prompt_row(&b1);
    assert_eq!((id, cached), (1, 256));
    assert_eq!(b1.sequences[0].images.len(), 1, "the image spans both");
    let toks: Vec<i64> = b0.sequences.iter().map(|_| 0).collect();
    sched.advance(&run_result(b0, &toks));
    assert_eq!(
        cache.lock().unwrap().request_ref_count(1),
        1,
        "chunk 1 still reads the image"
    );
    assert!(cache.lock().unwrap().holds(100, 10));
    let toks: Vec<i64> = b1.sequences.iter().map(|_| 0).collect();
    sched.advance(&run_result(b1, &toks));
    assert_eq!(cache.lock().unwrap().request_ref_count(1), 0);
}

#[test]
fn vision_cache_refs_released_on_queued_cancel() {
    // A recycled chunked prefill sits in the prefill queue holding refs;
    // cancelling it there must release them.
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(1024)));
    let mut sched = chunked_vision_sched(256);
    sched.set_vision_cache(Some(Arc::clone(&cache)));
    sched.enqueue(vision_req(1, 512, &[(250, 10)]));

    let b0 = sched.construct_batch().expect("chunk 0");
    assert_eq!(cache.lock().unwrap().request_ref_count(1), 1);
    let toks: Vec<i64> = b0.sequences.iter().map(|_| 0).collect();
    sched.advance(&run_result(b0, &toks)); // recycles to the prefill queue

    sched.request_manager().enqueue_cancel(RequestId(1));
    sched.process_cancellations();
    assert_eq!(
        cache.lock().unwrap().request_ref_count(1),
        0,
        "cancelling a queued request must release its refs"
    );
}

#[test]
fn vision_refs_release_at_prefill_completion_before_long_decode() {
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(8)));
    let mut sched = make_sched(Config::default());
    sched.set_vision_cache(Some(Arc::clone(&cache)));
    let mut req = vision_req(1, 10, &[(3, 4)]);
    req.max_new_tokens = 100;
    sched.enqueue(req);
    let batch = sched.construct_batch().unwrap();
    cache.lock().unwrap().insert(100, Arc::from([1u8; 16]), 4);
    assert_eq!(cache.lock().unwrap().total_bytes(), 16);
    sched.advance(&run_result(batch, &[0]));
    assert_eq!(cache.lock().unwrap().request_ref_count(1), 0);
    assert!(cache.lock().unwrap().is_empty());
    let decode = sched.construct_batch().unwrap();
    assert!(decode.is_decode());
    assert!(decode.vision.is_none());
}

#[test]
fn vision_refs_pin_only_reached_keys_and_keep_later_duplicate_occurrences() {
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(8)));
    let mut sched = chunked_vision_sched(256);
    sched.set_vision_cache(Some(Arc::clone(&cache)));
    let mut req = vision_req(1, 768, &[(10, 4), (600, 4)]);
    req.images[1].content_key = req.images[0].content_key;
    req.media_content_keys = smallvec![100];
    sched.enqueue(req);
    let first = sched.construct_batch().unwrap();
    cache.lock().unwrap().insert(100, Arc::from([1u8; 16]), 4);
    sched.advance(&run_result(first, &[0]));
    assert_eq!(cache.lock().unwrap().request_ref_count(1), 1);
    assert!(cache.lock().unwrap().lookup(100).is_some());
    let gap = sched.construct_batch().unwrap();
    assert!(gap.vision.is_none());
    sched.advance(&run_result(gap, &[0]));
    assert!(cache.lock().unwrap().is_referenced(100));
    let last = sched.construct_batch().unwrap();
    assert_eq!(cache.lock().unwrap().ref_count(100), Some(2));
    sched.advance(&run_result(last, &[0]));
    assert!(cache.lock().unwrap().is_empty());
}

#[test]
fn future_image_is_not_pinned_and_completed_image_is_released() {
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(1024)));
    let mut sched = chunked_vision_sched(256);
    sched.set_vision_cache(Some(Arc::clone(&cache)));
    sched.enqueue(vision_req(1, 512, &[(10, 4), (300, 4)]));
    let first = sched.construct_batch().unwrap();
    assert!(cache.lock().unwrap().is_referenced(100));
    assert!(!cache.lock().unwrap().is_referenced(101));
    sched.advance(&run_result(first, &[0]));
    assert!(!cache.lock().unwrap().is_referenced(100));
    let second = sched.construct_batch().unwrap();
    assert!(cache.lock().unwrap().is_referenced(101));
    sched.advance(&run_result(second, &[0]));
    assert_eq!(cache.lock().unwrap().request_ref_count(1), 0);
}

/// [`vision_req`] with each image's rows to be encoded by the engine, the
/// only images the scheduler gives arena pages to.
fn encoded_vision_req(id: u64, prompt_len: usize, runs: &[(usize, usize)]) -> Request {
    let mut req = vision_req(id, prompt_len, runs);
    for image in &mut req.images {
        image.source = engine_core::EmbeddingSource::Inputs(Arc::new(
            engine_core::vision_plan::VisionInputs {
                tensors: std::collections::BTreeMap::new(),
                rows: image.num_tokens as usize,
            },
        ));
    }
    req
}

/// The scheduler claims each reached image's rows in the arena: the
/// first request allocates unwritten pages, the executor's write flips
/// them ready, and a second request reaching the same image claims the
/// same pages ready.
#[test]
fn device_images_are_claimed_allocated_and_shared_across_requests() {
    let (mut sched, kv) = device_vision_sched(256);
    sched.set_device_images(true);
    sched.enqueue(encoded_vision_req(1, 64, &[(10, 4)]));
    let first = sched.construct_batch().expect("the prefill");
    let hold = first.sequences[0].device_images[0]
        .as_ref()
        .expect("a hold");
    assert!(!hold.ready, "no executor has written the rows yet");
    let pages = hold.pages.clone();
    // The executor writes the rows before the chunk commits.
    kv.image_ready(RequestId(1), 100);
    sched.advance(&run_result(first, &[0]));
    // The prompt consumed the image, so the request's hold is released;
    // a second request reaching the same image claims its pages ready.
    let mut second = encoded_vision_req(2, 64, &[(10, 4)]);
    second.prefix_cache_policy = PrefixCachePolicy::Bypass;
    sched.enqueue(second);
    let batch = sched.construct_batch().expect("the second prefill");
    let seq = batch
        .sequences
        .iter()
        .find(|s| s.id == RequestId(2))
        .expect("request 2's row");
    let hold = seq.device_images[0].as_ref().expect("a hold");
    assert!(hold.ready);
    assert_eq!(hold.pages, pages);
}

/// An image later in the prompt gets no hold until a chunk reaches it,
/// and the hold of an image the prompt has consumed is released at the
/// chunk's advance, as the host cache's pin test checks.
#[test]
fn a_future_image_gets_no_device_hold_until_a_chunk_reaches_it() {
    let (mut sched, kv) = device_vision_sched(256);
    sched.set_device_images(true);
    sched.enqueue(encoded_vision_req(1, 512, &[(10, 4), (300, 4)]));
    let first = sched.construct_batch().expect("chunk 0");
    // Chunk 0 reaches only image A: B is not claimed yet.
    assert_eq!(first.sequences[0].device_images.len(), 1);
    assert!(!first.sequences[0].device_images[0].as_ref().unwrap().ready);
    let leaf = kv.image_layout().expect("the embedding leaf").leaf;
    assert_eq!(kv.stats().leaves[leaf.index()].active, 1, "only A's page");
    sched.advance(&run_result(first, &[0]));
    // A's rows are consumed: its unwritten hold is released and its pages
    // freed, and B is still unclaimed.
    assert_eq!(kv.stats().leaves[leaf.index()].active, 0);
    assert_eq!(kv.image_claim(RequestId(1), 100, 4), None);
    let second = sched.construct_batch().expect("chunk 1");
    assert_eq!(second.sequences[0].device_images.len(), 1);
    assert!(!second.sequences[0].device_images[0].as_ref().unwrap().ready);
    assert_eq!(kv.stats().leaves[leaf.index()].active, 1, "B's page");
}

/// An image the host cache already holds gets no arena pages, so it is a
/// host hit rather than a second encode into new pages.
#[test]
fn an_image_in_the_host_cache_gets_no_device_pages() {
    let (mut sched, kv) = device_vision_sched(256);
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(1024)));
    cache.lock().unwrap().insert(100, Arc::from([1u8; 16]), 4);
    sched.set_vision_cache(Some(Arc::clone(&cache)));
    sched.set_device_images(true);
    sched.enqueue(encoded_vision_req(1, 64, &[(10, 4)]));
    let batch = sched.construct_batch().expect("the prefill");
    assert_eq!(batch.sequences[0].device_images, [None]);
    let leaf = kv.image_layout().expect("the embedding leaf").leaf;
    assert_eq!(kv.stats().leaves[leaf.index()].active, 0);
}

/// With the switch off the scheduler leaves every row's device images
/// empty and the leaf holds nothing.
#[test]
fn device_images_stay_empty_with_the_switch_off() {
    let (mut sched, kv) = device_vision_sched(256);
    sched.set_device_images(false);
    sched.enqueue(encoded_vision_req(1, 512, &[(10, 4), (300, 4)]));
    let first = sched.construct_batch().expect("chunk 0");
    assert!(first.sequences[0].device_images.is_empty());
    let leaf = kv.image_layout().expect("the embedding leaf").leaf;
    assert_eq!(kv.stats().leaves[leaf.index()].active, 0);
}

#[test]
fn cancelled_dispatched_prefill_holds_late_insert_until_batch_retirement() {
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(8)));
    let mut sched = chunked_vision_sched(256);
    sched.set_vision_cache(Some(Arc::clone(&cache)));
    sched.enqueue(vision_req(1, 512, &[(250, 10)]));
    let batch = sched.construct_batch().unwrap();
    sched.request_manager().enqueue_cancel(RequestId(1));
    sched.process_cancellations();
    cache.lock().unwrap().insert(100, Arc::from([1u8; 20]), 10);
    assert!(cache.lock().unwrap().lookup(100).is_some());
    let result = run_result(batch, &[0]);
    sched.advance(&result);
    assert_eq!(cache.lock().unwrap().request_ref_count(1), 0);
    assert!(
        cache.lock().unwrap().lookup(100).is_some(),
        "batch still owns lease"
    );
    drop(result);
    assert!(cache.lock().unwrap().is_empty());
}

#[test]
fn preempted_prefill_drops_refs_and_recompute_reacquires() {
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(8)));
    let mut sched = chunked_vision_sched(256);
    sched.set_vision_cache(Some(Arc::clone(&cache)));
    sched.enqueue(vision_req(1, 512, &[(250, 10)]));
    let batch = sched.construct_batch().unwrap();
    cache.lock().unwrap().insert(100, Arc::from([1u8; 20]), 10);
    sched.advance(&run_result(batch, &[0]));
    assert_eq!(cache.lock().unwrap().request_ref_count(1), 1);
    sched.preempt_for_test(RequestId(1));
    assert!(cache.lock().unwrap().is_empty());
    let resumed = sched.construct_batch().unwrap();
    assert_eq!(cache.lock().unwrap().request_ref_count(1), 1);
    assert!(resumed.sequences[0].is_prefilling);
    assert_eq!(resumed.sequences[0].cached_token_count, 0);
}

#[test]
fn preempted_decode_reacquires_vision_refs_on_recompute() {
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(8)));
    let mut sched = make_sched(Config::default());
    sched.set_vision_cache(Some(Arc::clone(&cache)));
    let mut req = vision_req(1, 10, &[(3, 4)]);
    req.max_new_tokens = 100;
    sched.enqueue(req);
    let first = sched.construct_batch().unwrap();
    sched.advance(&run_result(first, &[0]));
    assert!(!cache.lock().unwrap().is_referenced(100));
    for _ in 0..2 {
        sched.preempt_for_test(RequestId(1));
        let resumed = sched.construct_batch().unwrap();
        assert!(resumed.sequences[0].is_prefilling);
        assert_eq!(cache.lock().unwrap().request_ref_count(1), 1);
        sched.advance(&run_result(resumed, &[0]));
        assert!(!cache.lock().unwrap().is_referenced(100));
    }
}

/// Attach a stream to `req` so a test can observe its terminal error.
fn with_stream(mut req: Request) -> (Request, Arc<AsyncTokenStream>) {
    let stream = Arc::new(AsyncTokenStream::with_capacity(req.id, 64));
    req.stream = Some(Arc::clone(&stream));
    (req, stream)
}

#[test]
fn admission_fails_a_request_whose_content_key_maps_to_mismatched_rows() {
    // Key 100 is resident with 3 embedding rows; the request's placeholder
    // run expects 4 — a wire-level content_key reuse across different
    // images. It must fail THIS request with a clean stream error at
    // admission, never reach the executor (whose inject would otherwise
    // scatter the wrong shape).
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(1024)));
    cache
        .lock()
        .unwrap()
        .insert(100, Arc::from(vec![0u8; 8].into_boxed_slice()), 3);
    let mut sched = make_sched(Config::default());
    sched.set_vision_cache(Some(Arc::clone(&cache)));
    let (req, stream) = with_stream(vision_req(1, 10, &[(3, 4)]));
    sched.enqueue(req);

    let batch = sched.construct_batch();
    assert!(
        batch.is_none_or(|b| b.sequences.iter().all(|s| s.id != RequestId(1))),
        "the mismatched request must not be dispatched"
    );
    assert!(
        matches!(
            stream.error(),
            Some(StreamError::MediaContentKeyMismatch(_))
        ),
        "got {:?}",
        stream.error()
    );
}

/// The disaggregated pull path is declared but unimplemented; a
/// `Pull`-sourced image must be a typed per-request rejection at
/// admission, never the executor's process-fatal panic arm.
#[test]
fn admission_fails_a_request_with_a_pull_embedding_source() {
    let mut sched = make_sched(Config::default());
    let (mut req, stream) = with_stream(vision_req(1, 10, &[(3, 4)]));
    req.images[0].source = engine_core::EmbeddingSource::Pull(engine_core::EmbeddingHandle {
        content_key: 100,
        rows: 4,
        hidden: 8,
    });
    sched.enqueue(req);

    let batch = sched.construct_batch();
    assert!(
        batch.is_none_or(|b| b.sequences.iter().all(|s| s.id != RequestId(1))),
        "a Pull-sourced request must not be dispatched"
    );
    assert!(
        matches!(
            stream.error(),
            Some(StreamError::EmbeddingPullUnsupported(_))
        ),
        "got {:?}",
        stream.error()
    );
}

#[test]
fn admission_fails_a_chunk_whose_vision_rows_exceed_inject_capacity() {
    // An unchunked 10-row image cannot fit an 8-row inject buffer; the request
    // must fail with a clean stream error instead of overflowing the
    // executor's persistent-input-map capacity assert.
    let mut sched = make_sched(Config {
        max_image_embedding_rows: 8,
        ..Config::default()
    });
    let (req, stream) = with_stream(vision_req(1, 20, &[(3, 10)]));
    sched.enqueue(req);

    let batch = sched.construct_batch();
    assert!(
        batch.is_none_or(|b| b.sequences.iter().all(|s| s.id != RequestId(1))),
        "the over-capacity request must not be dispatched"
    );
    assert!(
        matches!(
            stream.error(),
            Some(StreamError::VisionRowsExceedCapacity(_))
        ),
        "got {:?}",
        stream.error()
    );
}

#[test]
fn admission_admits_a_chunk_whose_vision_rows_equal_inject_capacity() {
    // The admission check fails only strictly above the capacity:
    // rows == capacity must dispatch, not fail.
    let mut sched = make_sched(Config {
        max_image_embedding_rows: 8,
        ..Config::default()
    });
    let (req, stream) = with_stream(vision_req(1, 20, &[(3, 8)]));
    sched.enqueue(req);

    let batch = sched.construct_batch().expect("at-capacity prefill batch");
    assert_eq!(
        batch.sequences.iter().map(|s| s.id).collect::<Vec<_>>(),
        vec![RequestId(1)],
    );
    assert_eq!(batch.vision.as_ref().expect("vision batch").rows, 8);
    assert!(stream.error().is_none(), "got {:?}", stream.error());
}

#[test]
fn batch_vision_rows_over_capacity_defer_the_second_request() {
    // Capacity 8, two 6-row requests: each fits alone, not together. The
    // second claim must be deferred to the next tick — never batched into
    // rows the executor's inject buffer cannot hold.
    let mut sched = make_sched(Config {
        max_image_embedding_rows: 8,
        ..Config::default()
    });
    let mut first = vision_req(1, 10, &[(2, 6)]);
    first.max_new_tokens = 1; // completes at prefill, keeping tick 2 simple
    sched.enqueue(first);
    sched.enqueue(vision_req(2, 10, &[(2, 6)]));

    let b0 = sched.construct_batch().expect("first prefill batch");
    assert_eq!(
        b0.sequences.iter().map(|s| s.id).collect::<Vec<_>>(),
        vec![RequestId(1)],
        "the second request must be deferred, not claimed over capacity"
    );
    assert_eq!(b0.vision.as_ref().expect("vision batch").rows, 6);
    let toks: Vec<i64> = b0.sequences.iter().map(|_| 0).collect();
    sched.advance(&run_result(b0, &toks));

    let b1 = sched.construct_batch().expect("deferred prefill batch");
    assert_eq!(
        b1.sequences.iter().map(|s| s.id).collect::<Vec<_>>(),
        vec![RequestId(2)],
        "the deferred request prefills on the next tick"
    );
    assert_eq!(b1.vision.as_ref().expect("vision batch").rows, 6);
}

// ---- Parallel spec bitmask compute ----------------------------------------

use engine_core::ready_batch::SequenceInfo;
use formatspec_engine::{
    Gate, GrammarRuntime, TokenId, TokenSeqBackend, VocabSize, token_seq_spec,
};

use super::{GateState, GrammarConstraint};

const DRAFTS: [u32; 3] = [b'a' as u32, b'b' as u32, b'c' as u32];

/// A token no fixture drafts, so a gate triggering on it never fires.
const NEVER_DRAFTED: u32 = b'z' as u32;

/// An enforcing, forkable constraint over `session`. Each caller
/// overrides only the field its own case is about.
fn constraint_of(session: formatspec_engine::MatcherSession) -> GrammarConstraint {
    GrammarConstraint {
        session,
        state: GateState::Enforcing,
        gate: Gate::default(),
        forkable: true,
        grammar_id: 0,
        grammar_bytes: 0,
        grammar_size: super::GrammarSizeBucket::Unknown,
        masked_steps: 0,
        ignore_eos: false,
        live_mask: None,
        live_mask_epoch: 0,
        fill_cost: Duration::ZERO,
        fork_cost: Duration::MAX,
    }
}

/// A session for a grammar accepting `tokens` in order. The reference backend
/// keeps these tests independent of a real tokenizer; the xgrammar path is
/// covered by the integration tests.
fn seq_constraint(tokens: &[u32]) -> GrammarConstraint {
    let mut runtime = GrammarRuntime::new(Arc::new(TokenSeqBackend::new(VocabSize(512))));
    constraint_of(runtime.admit(&token_seq_spec(tokens)).expect("admits"))
}

/// A constraint accepting more tokens than the drafts verify, so every
/// position of a spec step gets a real mask.
fn enforcing() -> GrammarConstraint {
    seq_constraint(&[DRAFTS[0], DRAFTS[1], DRAFTS[2], DRAFTS[0]])
}

/// [`TokenSeqBackend`] whose matchers keep the trait's default
/// `fork = None`: a backend that cannot be walked speculatively.
struct ForklessBackend(TokenSeqBackend);
struct ForklessMatcher(Box<dyn formatspec_engine::Matcher>);

impl formatspec_engine::GrammarBackend for ForklessBackend {
    fn compile(
        &self,
        payload: &formatspec_engine::GrammarPayload,
    ) -> Result<Box<dyn formatspec_engine::Matcher>, formatspec_engine::GrammarError> {
        Ok(Box::new(ForklessMatcher(self.0.compile(payload)?)))
    }

    fn allocate_mask(&self) -> formatspec_engine::TokenMask {
        self.0.allocate_mask()
    }
}

impl formatspec_engine::Matcher for ForklessMatcher {
    fn fill_mask(
        &mut self,
        mask: &mut formatspec_engine::TokenMask,
    ) -> formatspec_engine::MatcherStatus {
        self.0.fill_mask(mask)
    }

    fn accept_token(
        &mut self,
        token: TokenId,
    ) -> Result<formatspec_engine::Accepted, formatspec_engine::GrammarError> {
        self.0.accept_token(token)
    }

    fn rollback(
        &mut self,
        n: usize,
    ) -> Result<formatspec_engine::MatcherStatus, formatspec_engine::GrammarError> {
        self.0.rollback(n)
    }

    fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize {
        self.0.accepted_prefix_len(tokens)
    }
}

struct ForcingBackend(TokenSeqBackend);
struct ForcingMatcher(Box<dyn formatspec_engine::Matcher>);

impl formatspec_engine::GrammarBackend for ForcingBackend {
    fn compile(
        &self,
        payload: &formatspec_engine::GrammarPayload,
    ) -> Result<Box<dyn formatspec_engine::Matcher>, formatspec_engine::GrammarError> {
        Ok(Box::new(ForcingMatcher(self.0.compile(payload)?)))
    }

    fn allocate_mask(&self) -> formatspec_engine::TokenMask {
        self.0.allocate_mask()
    }
}

impl formatspec_engine::Matcher for ForcingMatcher {
    fn fill_mask(
        &mut self,
        mask: &mut formatspec_engine::TokenMask,
    ) -> formatspec_engine::MatcherStatus {
        self.0.fill_mask(mask)
    }

    fn accept_token(
        &mut self,
        token: TokenId,
    ) -> Result<formatspec_engine::Accepted, formatspec_engine::GrammarError> {
        self.0.accept_token(token)
    }

    fn rollback(
        &mut self,
        n: usize,
    ) -> Result<formatspec_engine::MatcherStatus, formatspec_engine::GrammarError> {
        self.0.rollback(n)
    }

    fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize {
        self.0.accepted_prefix_len(tokens)
    }
}

fn forcing_constraint(tokens: &[u32]) -> GrammarConstraint {
    let mut runtime = GrammarRuntime::new(Arc::new(ForcingBackend(TokenSeqBackend::new(
        VocabSize(512),
    ))));
    constraint_of(runtime.admit(&token_seq_spec(tokens)).expect("admits"))
}

fn decoding_request(
    sched: &mut Scheduler,
) -> Arc<engine_core::async_token_stream::AsyncTokenStream> {
    decoding_request_with(sched, &[1, 2, 3], 64)
}

fn decoding_request_with(
    sched: &mut Scheduler,
    prompt: &[i64],
    max_new_tokens: usize,
) -> Arc<engine_core::async_token_stream::AsyncTokenStream> {
    let id = RequestId(1);
    let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(id));
    sched.enqueue(Request {
        stream: Some(stream.clone()),
        max_new_tokens,
        ..make_req(1, prompt)
    });
    advance_to_decode(sched, 1);
    stream
}

// ---- grammar_row_chains ----------------------------------------------

/// Without gated masks a grammar row, enforcing, suspended or still
/// awaiting its lazily created constraint, waits for its step's commit; a
/// plain row, or an id whose request has ended, chains.
#[test]
fn a_grammar_row_chains_only_under_late_masks() {
    for late in [false, true] {
        let mut sched = make_sched(overlap_config());
        sched.set_overlap_active(true);
        sched.set_step_overlap(StepOverlap::Plain {
            grammar_mask_gate: late,
        });
        let _stream = decoding_request(&mut sched);
        assert!(sched.grammar_row_chains(RequestId(1)), "plain, late {late}");
        assert!(
            sched.grammar_row_chains(RequestId(99)),
            "ended, late {late}"
        );
        for state in [GateState::Enforcing, GateState::Suspended] {
            let mut constraint = forcing_constraint(&[2, 3]);
            constraint.state = state;
            sched.grammar_constraints.insert(RequestId(1), constraint);
            assert_eq!(sched.grammar_row_chains(RequestId(1)), late, "{state:?}");
        }
        sched.grammar_constraints.clear();
        sched
            .requests
            .get_mut(RequestId(1))
            .map(|req| {
                req.grammar = Some(token_seq_spec(&[2, 3]).to_wire().unwrap().into());
            })
            .expect("the request is active");
        assert!(
            !sched.grammar_row_chains(RequestId(1)),
            "no constraint yet, late {late}"
        );
    }
}

/// One construct bumps the mask epoch once.
#[test]
fn a_construction_bumps_the_mask_epoch_once_per_batch() {
    let mut sched = make_sched(Config::default());
    let _stream = decoding_request(&mut sched);
    let before = sched.mask_epoch;
    let batch = sched.construct_batch().expect("the decode step");
    assert_eq!(sched.mask_epoch, before + 1);
    advance_one_token(&mut sched, batch);
    let next = sched.construct_batch().expect("a following step");
    assert_eq!(next.batch_size(), 1);
    assert_eq!(sched.mask_epoch, before + 2, "one epoch per batch");
}

// ---- gated grammar masks --------------------------------------------

/// A spec overlap scheduler with gated masks on: row 1 enforces a forced
/// token sequence from its first decode step, row 2 is plain. Returns it
/// with step N built and step N+1 built behind it, before N commits.
fn late_mask_cohort(tag: &str) -> (Scheduler, ReadyBatch, ReadyBatch) {
    late_mask_cohort_with(true, tag)
}

/// `tag` names the test's own MEF manifest: tests run in parallel.
fn late_mask_cohort_with(late: bool, tag: &str) -> (Scheduler, ReadyBatch, ReadyBatch) {
    let mut config = spec_config_with_mef(2, tag, true);
    config.overlap_enabled = true;
    let mut sched = make_sched(config);
    sched.set_overlap_active(true);
    sched.set_step_overlap(spec_overlap(false, late));
    sched.enqueue(make_req(1, &[10, 11]));
    sched.enqueue(make_req(2, &[20, 21]));
    advance_to_decode(&mut sched, 1);
    sched
        .grammar_constraints
        .insert(RequestId(1), seq_constraint(&[50, 51, 52, 53, 54, 55]));
    let n = sched.construct_batch().expect("step N");
    assert_eq!(batch_ids(&n), [1, 2]);
    publish_with_nothing_in_flight(&mut sched, &n, late);
    assert_eq!(sched.grammar_row_chains(RequestId(1)), late);
    let n1 = sched.construct_batch().expect("step N+1 behind N");
    (sched, n, n1)
}

/// Step `n` launched with nothing in flight. With gated masks its masks
/// publish right after that launch, as the driver does; without, the
/// construct computed them.
fn publish_with_nothing_in_flight(sched: &mut Scheduler, n: &ReadyBatch, late: bool) {
    if late {
        let gate = Arc::clone(n.grammar_mask_gate.as_ref().expect("a gated step"));
        assert!(n.spec_bitmasks.is_none(), "no construct-time masks");
        assert_eq!(sched.publish_grammar_masks(), Some(true));
        let masks = gate.take(Duration::ZERO).expect("published");
        assert!(masks[0][0].is_some(), "the grammar row is masked");
    } else {
        assert!(n.grammar_mask_gate.is_none());
        assert!(
            n.spec_bitmasks.is_some() || n.sequences.iter().any(|seq| seq.token_mask.is_some())
        );
    }
}

fn commit_spec(sched: &mut Scheduler, batch: ReadyBatch, rows: &[&[i64]]) {
    let result = spec_result(
        sched,
        ExecutionResult {
            sampled_tokens: rows
                .iter()
                .map(|toks| toks.iter().map(|&t| SampledToken::new(t)).collect())
                .collect(),
            batch,
            ..Default::default()
        },
    );
    sched.advance(&result);
}

/// The grammar row joins the step behind its own, and its masks, published
/// once that step commits, are the live matcher's.
#[test]
fn late_masks_seat_a_grammar_row_behind_its_own_step() {
    let (mut sched, n, n1) = late_mask_cohort("late-masks-seat");
    assert_eq!(batch_ids(&n1), [1, 2]);
    assert!(n1.spec_bitmasks.is_none());
    let late = Arc::clone(n1.grammar_mask_gate.as_ref().expect("gated masks"));

    commit_spec(&mut sched, n, &[&[50], &[60]]);
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    let masks = late.take(Duration::ZERO).expect("published");
    let first = masks[0][0].as_ref().expect("row 1 is masked");
    let allowed: Vec<usize> = (0..first.len() * 32)
        .filter(|&t| first[t / 32] >> (t % 32) & 1 == 1)
        .collect();
    assert_eq!(allowed, [51], "masked from the state after N's token");
    assert!(masks[1].iter().all(Option::is_none), "row 2 is plain");

    // N+1 commits against those masks; nothing is left pending.
    commit_spec(&mut sched, n1, &[&[51], &[61]]);
    assert!(sched.published_masks.is_empty());
    assert_eq!(sched.publish_grammar_masks(), None);
    let next = sched.construct_batch().expect("step N+2");
    assert_eq!(batch_ids(&next), [1, 2]);
}

/// A mixed batch never carries a grammar row into mixed verify: the plan
/// refuses it and the construct withdraws.
#[test]
fn a_mixed_batch_with_a_grammar_row_stays_off_the_verify_chain() {
    let mut config = spec_config_with_mef(3, "mixed-grammar", true);
    config.overlap_enabled = true;
    let (mut sched, _kv) = mixed_verify_sched_for(config, model(), 64);
    sched.set_k_draft_reach_for_test();
    sched.set_overlap_active(true);
    sched.set_step_overlap(spec_overlap(true, true));
    sched.spec_caps.sampled_rows = true;
    sched.enqueue(make_req(1, &[10, 11]));
    advance_to_decode(&mut sched, 1);
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![50, 51, 52]));
    sched
        .grammar_constraints
        .insert(RequestId(1), seq_constraint(&[50, 51, 52, 53, 54, 55]));
    let n = sched.construct_batch().expect("step N");
    assert_eq!(batch_ids(&n), [1]);
    assert!(matches!(
        sched.plan_spec_step(&n),
        SpecStepPlan::Verify { .. }
    ));
    // Nothing is in flight: its masks publish right after launch.
    assert_eq!(sched.publish_grammar_masks(), Some(true));

    // A prompt arrival would pack a chunk beside a masked decode row.
    sched.enqueue(make_req(2, &prompt_of(40)));
    assert!(
        sched.construct_batch().is_none(),
        "a mixed batch with a grammar row took the chain"
    );
    assert_eq!(sched.publish_grammar_masks(), None);

    // The blocker is the grammar row, not the arrival.
    sched.grammar_constraints.clear();
    let mixed = sched.construct_batch().expect("the mixed step");
    assert!(mixed.is_mixed(), "the rows are {:?}", batch_ids(&mixed));
    assert!(matches!(
        sched.plan_spec_step(&mixed),
        SpecStepPlan::Verify { .. }
    ));
    assert!(mixed.grammar_mask_gate.is_none(), "nothing to mask late");
}

/// Mixed verify open to grammar rows, with no mixed batch on the overlap
/// chain: a gated step never carries a prompt row, so a prompt row's
/// position-0 mask is always staged before launch.
#[test]
fn a_late_step_carries_no_prompt_row_without_mixed_overlap() {
    let mut config = spec_config_with_mef(3, "mixed-grammar-late", true);
    config.overlap_enabled = true;
    let (mut sched, _kv) = mixed_verify_sched_for(config, model(), 64);
    sched.set_k_draft_reach_for_test();
    sched.set_overlap_active(true);
    sched.set_step_overlap(spec_overlap(false, true));
    sched.spec_caps.mixed_verify_grammar = true;
    sched.spec_caps.sampled_rows = true;
    sched.enqueue(make_req(1, &[10, 11]));
    advance_to_decode(&mut sched, 1);
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![50, 51, 52]));
    sched
        .grammar_constraints
        .insert(RequestId(1), seq_constraint(&[50, 51, 52, 53, 54, 55]));
    let n = sched.construct_batch().expect("step N");
    assert_eq!(batch_ids(&n), [1]);

    sched.enqueue(make_req(2, &prompt_of(40)));
    assert!(
        sched.construct_batch().is_none(),
        "a mixed batch took the chain beside a grammar row in flight"
    );
    assert_eq!(sched.publish_grammar_masks(), None);

    // Once N commits nothing is in flight, and the mixed step stages its
    // masks before launch.
    commit_spec(&mut sched, n, &[&[50]]);
    let mixed = sched.construct_batch().expect("the mixed step");
    assert!(mixed.is_mixed(), "the rows are {:?}", batch_ids(&mixed));
    assert!(mixed.grammar_mask_gate.is_none());
    assert!(mixed.spec_bitmasks.is_some());
}

/// A plain (non-spec) overlap scheduler with gated masks `late`: row 1
/// enforces a forced token sequence from its first decode step, row 2 is
/// plain. Returns it with step N built and step N+1 built behind it,
/// before N commits.
fn plain_late_cohort(late: bool) -> (Scheduler, ReadyBatch, ReadyBatch) {
    let mut sched = make_sched(overlap_config());
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Plain {
        grammar_mask_gate: late,
    });
    sched.enqueue(make_req(1, &[10, 11]));
    sched.enqueue(make_req(2, &[20, 21]));
    advance_to_decode(&mut sched, 1);
    sched
        .grammar_constraints
        .insert(RequestId(1), seq_constraint(&[50, 51, 52, 53]));
    let n = sched.construct_batch().expect("step N");
    assert_eq!(batch_ids(&n), [1, 2]);
    publish_with_nothing_in_flight(&mut sched, &n, late);
    assert_eq!(sched.grammar_row_chains(RequestId(1)), late);
    let n1 = sched.construct_batch().expect("step N+1 behind N");
    (sched, n, n1)
}

fn allowed_by(mask: &[u32]) -> Vec<usize> {
    (0..mask.len() * 32)
        .filter(|&t| mask[t / 32] >> (t % 32) & 1 == 1)
        .collect()
}

fn generated(sched: &Scheduler, id: u64) -> Vec<i64> {
    sched
        .requests
        .get(RequestId(id))
        .map(|req| req.generated_tokens.to_vec())
        .expect("request")
}

/// Without spec, the grammar row joins the step behind its own with no
/// mask, and the mask published once that step commits is the live
/// matcher's position-0 mask, which the plain chain samples with.
#[test]
fn plain_late_masks_seat_a_grammar_row_behind_its_own_step() {
    let (mut sched, n, n1) = plain_late_cohort(true);
    assert_eq!(sched.grammar_mask_gate_mode(), (true, "on under overlap"));
    assert_eq!(batch_ids(&n1), [1, 2]);
    assert!(n1.sequences.iter().all(|seq| seq.token_mask.is_none()));
    let late = Arc::clone(n1.grammar_mask_gate.as_ref().expect("gated masks"));

    commit_spec(&mut sched, n, &[&[50], &[60]]);
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    let masks = late.take(Duration::ZERO).expect("published");
    assert_eq!(masks.len(), 2);
    assert_eq!(masks[0].len(), 1, "one position per row");
    let first = masks[0][0].as_ref().expect("row 1 is masked");
    assert_eq!(
        allowed_by(first),
        [51],
        "masked from the state after N's token"
    );
    assert_eq!(masks[1], [None], "row 2 is plain");

    // Steady state: N+2 is built behind N+1 and waits for its masks too.
    let n2 = sched.construct_batch().expect("step N+2 behind N+1");
    assert_eq!(batch_ids(&n2), [1, 2]);
    let late = Arc::clone(n2.grammar_mask_gate.as_ref().expect("gated masks"));
    commit_spec(&mut sched, n1, &[&[51], &[61]]);
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    let masks = late.take(Duration::ZERO).expect("published");
    let first = masks[0][0].as_ref().expect("row 1 is masked");
    assert_eq!(allowed_by(first), [52], "masked after N+1's token");
    commit_spec(&mut sched, n2, &[&[52], &[62]]);
    assert!(sched.published_masks.is_empty());
    assert_eq!(generated(&sched, 1)[1..], [50, 51, 52]);
}

/// Without an executor that takes gated masks, a plain grammar row still
/// waits for its step to commit, so it runs every other step.
#[test]
fn plain_grammar_row_waits_a_step_without_late_masks() {
    let (sched, _, n1) = plain_late_cohort(false);
    assert_eq!(
        sched.grammar_mask_gate_mode(),
        (false, "the executor cannot take masks after launch")
    );
    assert_eq!(batch_ids(&n1), [2]);
    assert!(n1.grammar_mask_gate.is_none());
}

/// A gated step that samples without its masks keeps none of its grammar
/// rows' tokens, whether the masks were abandoned before publication or
/// never published at all (the executor's retire sampled it unmasked).
/// The plain row keeps its token either way.
#[test]
fn a_plain_late_step_sampled_unmasked_drops_its_grammar_rows_tokens() {
    for publish in [true, false] {
        let (mut sched, n, n1) = plain_late_cohort(true);
        let late = Arc::clone(n1.grammar_mask_gate.as_ref().expect("gated masks"));
        commit_spec(&mut sched, n, &[&[50], &[60]]);
        late.abandon();
        if publish {
            assert_eq!(sched.publish_grammar_masks(), Some(false));
        }
        // 99 breaks row 1's grammar, so committing it would fail the row.
        commit_spec(&mut sched, n1, &[&[99], &[61]]);
        assert!(sched.pending_masks.is_none());
        assert_eq!(generated(&sched, 1)[1..], [50], "publish {publish}");
        assert_eq!(generated(&sched, 2)[1..], [60, 61], "publish {publish}");
    }
}

/// Steady state: every step is built behind the one before, whose commit
/// clears the row from `in_flight` while its successor still carries it.
/// Each step's masks must still wait for that successor's predecessor.
#[test]
fn consecutive_late_steps_all_take_late_masks() {
    let (mut sched, n, n1) = late_mask_cohort("late-masks-steady");
    assert!(n1.grammar_mask_gate.is_some());
    commit_spec(&mut sched, n, &[&[50], &[60]]);
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    let n2 = sched.construct_batch().expect("step N+2 behind N+1");
    assert_eq!(batch_ids(&n2), [1, 2]);
    assert!(n2.spec_bitmasks.is_none(), "masks from a stale matcher");
    let late = Arc::clone(n2.grammar_mask_gate.as_ref().expect("gated masks"));
    commit_spec(&mut sched, n1, &[&[51], &[61]]);
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    let masks = late.take(Duration::ZERO).expect("published");
    let first = masks[0][0].as_ref().expect("row 1 is masked");
    let allowed: Vec<usize> = (0..first.len() * 32)
        .filter(|&t| first[t / 32] >> (t % 32) & 1 == 1)
        .collect();
    assert_eq!(allowed, [52], "masked after N+1's token");
    commit_spec(&mut sched, n2, &[&[52], &[62]]);
}

/// A row on its first decode step has no stored drafts; the device
/// verifies the ones it carried, so the late walk must use those too.
#[test]
fn a_row_without_stored_drafts_walks_the_drafts_it_carried() {
    let (mut sched, n, n1) = late_mask_cohort("late-masks-carried");
    sched.clear_spec_state(RequestId(1));
    let late = Arc::clone(n1.grammar_mask_gate.as_ref().expect("gated masks"));
    sched.pending_masks.as_mut().expect("pending").carried[0] = smallvec![51, 52];
    // Keep row 1's stored drafts absent through N's commit.
    sched.advance(&spec_result(
        &sched,
        ExecutionResult {
            sampled_tokens: smallvec![
                smallvec![SampledToken::new(50)],
                smallvec![SampledToken::new(60)]
            ],
            batch: n,
            ..Default::default()
        },
    ));
    sched.clear_spec_state(RequestId(1));
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    let masks = late.take(Duration::ZERO).expect("published");
    let allowed: Vec<Vec<usize>> = (masks[0].iter())
        .map(|mask| allowed_by(mask.as_ref().expect("masked")))
        .collect();
    assert_eq!(allowed, [vec![51], vec![52], vec![53]]);
}

/// After a partial accept, the masks published for the verify step
/// launched behind it cover its K+1 positions: the bonus position from
/// the state after the committed tokens, then one after each draft the
/// commit proposed, which the device fed the step.
#[test]
fn a_late_window_after_a_partial_accept_masks_k_plus_one_positions() {
    let mut config = spec_config_with_mef(2, "late-masks-partial", true);
    config.overlap_enabled = true;
    let mut sched = make_sched(config);
    sched.set_overlap_active(true);
    sched.set_step_overlap(spec_overlap(false, true));
    sched.enqueue(make_req(1, &[10, 11]));
    sched.enqueue(make_req(2, &[20, 21]));
    advance_to_decode(&mut sched, 1);
    sched
        .grammar_constraints
        .insert(RequestId(1), seq_constraint(&[50, 51, 52, 53, 54, 55]));
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![50, 99]));
    let n = sched.construct_batch().expect("step N");
    // Nothing is in flight: its masks publish right after launch.
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    let n1 = sched.construct_batch().expect("step N+1 behind N");
    assert_eq!(batch_ids(&n1), [1, 2]);
    let late = Arc::clone(n1.grammar_mask_gate.as_ref().expect("gated masks"));

    // N accepts its first draft and rejects 99 for 51, then proposes.
    sched.advance(&ExecutionResult {
        sampled_tokens: smallvec![
            smallvec![SampledToken::new(50), SampledToken::new(51)],
            smallvec![SampledToken::new(60)]
        ],
        spec_next_draft_tokens: Some(
            [[52, 53], [7, 8]]
                .iter()
                .map(|drafts| drafts.iter().copied().collect())
                .collect(),
        ),
        batch: n,
        ..Default::default()
    });
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    let masks = late.take(Duration::ZERO).expect("published");
    assert_eq!(masks[0].len(), 3, "K+1 positions");
    let allowed: Vec<Vec<usize>> = (masks[0].iter())
        .map(|mask| allowed_by(mask.as_ref().expect("masked")))
        .collect();
    assert_eq!(allowed, [vec![52], vec![53], vec![54]]);
    assert!(masks[1].iter().all(Option::is_none), "row 2 is plain");
    commit_spec(&mut sched, n1, &[&[52, 53, 54], &[61]]);
    assert_eq!(generated(&sched, 1)[1..], [50, 51, 52, 53, 54]);
}

/// Without gated masks the grammar row waits for its commit.
#[test]
fn without_late_masks_a_grammar_row_sits_out_the_step_behind_its_own() {
    let (mut sched, n, n1) = late_mask_cohort_with(false, "late-masks-off");
    assert_eq!(batch_ids(&n1), [2]);
    assert!(n1.grammar_mask_gate.is_none());
    commit_spec(&mut sched, n, &[&[50], &[60]]);
    assert_eq!(sched.publish_grammar_masks(), None);
}

/// A step that ran without its masks keeps none of its grammar rows'
/// tokens, and the row sits out until that step commits.
#[test]
fn an_abandoned_late_step_discards_its_grammar_rows() {
    let (mut sched, n, n1) = late_mask_cohort("late-masks-abandon");
    let late = Arc::clone(n1.grammar_mask_gate.as_ref().expect("gated masks"));
    // The gate worker gave up before the commit.
    assert_eq!(late.take(Duration::ZERO), None);
    commit_spec(&mut sched, n, &[&[50], &[60]]);
    assert_eq!(sched.publish_grammar_masks(), Some(false));

    let n2 = sched.construct_batch().expect("step N+2");
    assert_eq!(batch_ids(&n2), [2], "row 1 waits for N+1's commit");
    // An illegal token in the discarded row fails nothing.
    commit_spec(&mut sched, n1, &[&[999], &[61]]);
    assert!(
        sched
            .requests
            .get(RequestId(1))
            .map(|req| req.generated_tokens.to_vec())
            .is_some_and(|toks| !toks.contains(&999)),
        "the discarded token never committed"
    );
    assert!(sched.unmasked_discard.is_empty());
    commit_spec(&mut sched, n2, &[&[62]]);
    let n3 = sched.construct_batch().expect("step N+3");
    assert_eq!(batch_ids(&n3), [1, 2], "row 1 rejoins");
    assert!(n3.grammar_mask_gate.is_some());
    assert_eq!(
        sched.publish_grammar_masks(),
        Some(true),
        "from committed state, right after launch"
    );
}

/// A trigger the drafts carry flips the row's gate mid-walk, so the walk
/// masks the window after the flip. Commit keeps the rest of the window,
/// and the step fed from it behind continues the committed tokens, so it
/// stands. (A window that ran past a flip unmasked still drops its tail
/// and the step behind it: `discarded_late_steps_keep_their_next_drafts_for_resumed_verification`.)
#[test]
fn a_masked_gate_flip_keeps_the_window_and_the_step_behind_it() {
    let mut config = spec_config_with_mef(2, "late-masks-flip", true);
    config.overlap_enabled = true;
    let mut sched = make_sched(config);
    sched.set_overlap_active(true);
    sched.set_step_overlap(spec_overlap(false, true));
    sched.enqueue(make_req(1, &[10, 11]));
    sched.enqueue(make_req(2, &[20, 21]));
    advance_to_decode(&mut sched, 1);
    let mut constraint = seq_constraint(&[50, 51, 52, 53, 54, 55]);
    constraint.state = GateState::Suspended;
    constraint.gate = suspended_gate(50);
    sched.grammar_constraints.insert(RequestId(1), constraint);
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![40, 50]));
    let n = sched.construct_batch().expect("step N");
    let gate = Arc::clone(n.grammar_mask_gate.as_ref().expect("gated"));
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    let masks = gate.take(Duration::ZERO).expect("published");
    assert!(masks[0][2].is_some(), "masked after the trigger draft");
    let n1 = sched.construct_batch().expect("step N+1 behind N");
    assert_eq!(batch_ids(&n1), [1, 2]);
    // 50 flips the gate at window position 1; 51 stays.
    commit_spec(&mut sched, n, &[&[40, 50, 51], &[60]]);
    assert!(sched.gate_is_enforcing(RequestId(1)));
    assert!(!sched.unmasked_discard.contains_key(&RequestId(1)));
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    commit_spec(&mut sched, n1, &[&[52], &[61]]);
    assert_eq!(
        sched
            .requests
            .get(RequestId(1))
            .map(|req| req.generated_tokens.to_vec()),
        Some(vec![99, 40, 50, 51, 52])
    );
}

/// A recurrent state cannot rewind, so the tokens a verify fed past a
/// mid-window grammar trigger must be the tokens commit keeps. Here the
/// trigger is the first draft: the device fed 50 and 51, and 52 is the
/// bonus.
#[test]
fn a_gate_flip_inside_a_verify_window_commits_what_the_device_fed() {
    let mut sched = make_sched(spec_config_with_mef(2, "flip-keeps-window", true));
    sched.enqueue(make_req(1, &[10, 11]));
    advance_to_decode(&mut sched, 1);
    let mut constraint = seq_constraint(&[50, 51, 52, 53]);
    constraint.state = GateState::Suspended;
    constraint.gate = suspended_gate(50);
    sched.grammar_constraints.insert(RequestId(1), constraint);
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![50, 51]));
    let n = sched.construct_batch().expect("a verify step");
    let masks = n.spec_bitmasks.as_ref().expect("the walk masks the window");
    assert!(masks[0][0].is_none(), "suspended at the trigger");
    assert!(
        masks[0][1].is_some() && masks[0][2].is_some(),
        "masked after it"
    );
    let before = generated_of(&sched).len();
    commit_spec(&mut sched, n, &[&[50, 51, 52]]);
    assert!(sched.gate_is_enforcing(RequestId(1)));
    assert_eq!(generated_of(&sched)[before..], [50, 51, 52]);
}

/// A suspended row whose walk cannot mask past a flip (no rollback, no
/// fork) does not verify a window whose drafts would flip it, so the
/// device never feeds tokens commit would have to drop. Drafts that leave
/// the gate shut still verify.
#[test]
fn a_forkless_suspended_row_does_not_verify_a_window_its_drafts_flip() {
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(1, &[10, 11]));
    advance_to_decode(&mut sched, 1);
    let mut runtime = GrammarRuntime::new(Arc::new(ForklessBackend(TokenSeqBackend::new(
        VocabSize(512),
    ))));
    let constraint = GrammarConstraint {
        forkable: false,
        state: GateState::Suspended,
        gate: suspended_gate(50),
        ..constraint_of(
            runtime
                .admit(&token_seq_spec(&[50, 51, 52]))
                .expect("admits"),
        )
    };
    assert!(!constraint.forkable && !constraint.session.supports_rollback());
    sched.grammar_constraints.insert(RequestId(1), constraint);
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(1));
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![40, 50]));
    assert_eq!(
        sched.spec_eligibility(&batch),
        "suspended_grammar_flip_no_fork"
    );
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![40, 41]));
    assert_eq!(sched.spec_eligibility(&batch), super::SPEC_ELIGIBLE);
}

#[test]
fn discarded_late_steps_keep_their_next_drafts_for_resumed_verification() {
    for flipped in [false, true] {
        let tag = if flipped {
            "late-drafts-flip"
        } else {
            "late-drafts-timeout"
        };
        let (mut sched, n, n1) = late_mask_cohort(tag);
        if flipped {
            let constraint = sched.grammar_constraints.get_mut(&RequestId(1)).unwrap();
            constraint.state = GateState::Suspended;
            constraint.gate = suspended_gate(50);
            commit_spec(&mut sched, n, &[&[40, 50, 51], &[60]]);
        } else {
            n1.grammar_mask_gate.as_ref().unwrap().abandon();
            commit_spec(&mut sched, n, &[&[50], &[60]]);
        }
        assert_eq!(sched.publish_grammar_masks(), Some(flipped));
        let n2 = sched
            .construct_batch()
            .expect("plain row while discard waits");
        assert_eq!(batch_ids(&n2), [2]);
        sched.advance(&ExecutionResult {
            sampled_tokens: smallvec![
                smallvec![SampledToken::new(999)],
                smallvec![SampledToken::new(61)]
            ],
            request_errors: Vec::new(),
            spec_next_draft_tokens: Some(smallvec![smallvec![51, 52], smallvec![70, 71]]),
            spec_next_draft_scores: None,
            spec_verify_lengths: None,
            step_timing: None,
            batch: n1,
        });
        commit_spec(&mut sched, n2, &[&[62]]);
        let next = sched.construct_batch().expect("grammar row resumes");
        assert_eq!(batch_ids(&next), [1, 2]);
        assert_eq!(
            next.spec_draft_tokens.as_ref().unwrap()[0].as_slice(),
            [51, 52]
        );
        assert!(
            sched
                .requests
                .get(RequestId(1))
                .map(|req| !req.generated_tokens.contains(&999))
                .unwrap()
        );
    }
}

#[test]
fn a_failed_late_retire_releases_its_published_masks() {
    let (mut sched, n, n1) = late_mask_cohort("late-masks-retire-error");
    commit_spec(&mut sched, n, &[&[50], &[60]]);
    assert_eq!(sched.publish_grammar_masks(), Some(true));
    assert!(sched.published_masks.contains_key(&n1.batch_id));
    sched.fail_retire(
        &[RequestId(1), RequestId(2)],
        n1.batch_id,
        "readback failed",
    );
    assert!(sched.published_masks.is_empty());
    assert!(sched.unmasked_discard.is_empty());
}

#[test]
fn ending_a_request_clears_its_late_discard_marker() {
    let (mut sched, n, _n1) = late_mask_cohort("late-masks-finish");
    sched.abandon_grammar_masks();
    assert!(sched.unmasked_discard.contains_key(&RequestId(1)));
    sched.fail_request(RequestId(1), StreamError::Cancelled);
    assert!(!sched.unmasked_discard.contains_key(&RequestId(1)));
    commit_spec(&mut sched, n, &[&[50], &[60]]);
}

/// A grammar row joins a gated cohort whatever its state or fill cost: its
/// masks are published after the step in flight commits.
#[test]
fn a_grammar_row_joins_a_late_cohort_whatever_its_fill_cost() {
    for (state, fill_cost) in [
        (GateState::Enforcing, Duration::ZERO),
        (GateState::Enforcing, Duration::from_millis(50)),
        (GateState::Suspended, Duration::ZERO),
    ] {
        let mut config =
            spec_config_with_mef(2, &format!("late-masks-new-{state:?}-{fill_cost:?}"), true);
        config.overlap_enabled = true;
        let mut sched = make_sched(config);
        sched.set_overlap_active(true);
        sched.set_step_overlap(spec_overlap(false, true));
        sched.enqueue(make_req(1, &[10, 11]));
        sched.enqueue(make_req(2, &[20, 21]));
        advance_to_decode(&mut sched, 1);
        // Leaves request 2 out of the first decode step.
        let mut left_out = false;
        sched.policy = DefaultSchedulingPolicy::default();
        sched.policy.edit = Some(Box::new(
            move |_: &SchedulingState, decision: Option<SchedulingDecision>| {
                let mut decision = decision?;
                if !left_out && !decision.decode_requests.is_empty() {
                    left_out = true;
                    decision.decode_requests.retain(|id| *id != RequestId(2));
                }
                Some(decision)
            },
        ));
        sched
            .grammar_constraints
            .insert(RequestId(1), seq_constraint(&[50, 51, 52]));
        let n = sched
            .construct_batch()
            .expect("only the first row is selected");
        assert_eq!(batch_ids(&n), [1]);
        assert_eq!(sched.publish_grammar_masks(), Some(true));
        let mut constraint = seq_constraint(&[60, 61, 62]);
        constraint.state = state;
        if state == GateState::Suspended {
            constraint.gate = suspended_gate(60);
        }
        constraint.fill_cost = fill_cost;
        sched.grammar_constraints.insert(RequestId(2), constraint);
        assert!(sched.set_spec_draft_tokens(RequestId(2), smallvec![60, 61]));

        let late = sched.construct_batch().expect("the row joins late");
        assert_eq!(batch_ids(&late), [1, 2]);
        assert!(late.grammar_mask_gate.is_some());
        commit_spec(&mut sched, n, &[&[50]]);
        assert_eq!(sched.publish_grammar_masks(), Some(true));
    }
}

/// Without gated masks, a mixed cohort's grammar row sits out the step
/// behind its own while the plain row chains; once its step commits it
/// rejoins with masks from the committed matcher.
#[test]
fn without_late_masks_a_grammar_row_sits_out_one_step_and_rejoins() {
    let mut sched = make_sched(overlap_config());
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Plain {
        grammar_mask_gate: false,
    });
    sched.enqueue(make_req(1, &[10, 11]));
    sched.enqueue(make_req(2, &[20, 21]));
    advance_to_decode(&mut sched, 1);
    sched
        .grammar_constraints
        .insert(RequestId(1), seq_constraint(&[50, 51, 52, 53]));
    let n = sched.construct_batch().expect("mixed grammar/plain decode");
    assert_eq!(batch_ids(&n), [1, 2]);
    let n1 = sched.construct_batch().expect("the plain row chains");
    assert_eq!(batch_ids(&n1), [2], "the grammar row sits out");
    assert!(n1.grammar_mask_gate.is_none());
    sched.advance(&result_for(n, 1, &[50]));
    let n2 = sched.construct_batch().expect("the grammar row rejoins");
    assert!(batch_ids(&n2).contains(&1));
    assert!(n2.grammar_mask_gate.is_none());
    let mask = n2.sequences[row_of(&n2, 1)]
        .token_mask
        .as_ref()
        .expect("the committed matcher's mask");
    assert!(mask_allows(mask, 51) && !mask_allows(mask, 50));
}

/// A token-sequence matcher that rolls back and forks, so a spec walk
/// masks every window position of its row.
struct ForkingBackend(TokenSeqBackend);
struct ForkingMatcher(Box<dyn formatspec_engine::Matcher>);

impl formatspec_engine::GrammarBackend for ForkingBackend {
    fn compile(
        &self,
        payload: &formatspec_engine::GrammarPayload,
    ) -> Result<Box<dyn formatspec_engine::Matcher>, formatspec_engine::GrammarError> {
        Ok(Box::new(ForkingMatcher(self.0.compile(payload)?)))
    }

    fn allocate_mask(&self) -> formatspec_engine::TokenMask {
        self.0.allocate_mask()
    }
}

impl formatspec_engine::Matcher for ForkingMatcher {
    fn supports_rollback(&self) -> bool {
        true
    }

    fn fill_mask(
        &mut self,
        mask: &mut formatspec_engine::TokenMask,
    ) -> formatspec_engine::MatcherStatus {
        self.0.fill_mask(mask)
    }

    fn accept_token(
        &mut self,
        token: TokenId,
    ) -> Result<formatspec_engine::Accepted, formatspec_engine::GrammarError> {
        self.0.accept_token(token)
    }

    fn rollback(
        &mut self,
        n: usize,
    ) -> Result<formatspec_engine::MatcherStatus, formatspec_engine::GrammarError> {
        self.0.rollback(n)
    }

    fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize {
        self.0.accepted_prefix_len(tokens)
    }

    fn fork(&mut self) -> Option<Box<dyn formatspec_engine::Matcher>> {
        Some(Box::new(Self(self.0.fork()?)))
    }
}

fn forking_constraint(tokens: &[u32]) -> GrammarConstraint {
    let mut runtime = GrammarRuntime::new(Arc::new(ForkingBackend(TokenSeqBackend::new(
        VocabSize(512),
    ))));
    constraint_of(runtime.admit(&token_seq_spec(tokens)).expect("admits"))
}

/// A spec scheduler over a token-sequence grammar backend.
fn spec_grammar_sched(tag: &str, k: usize) -> Scheduler {
    let mut sched = make_sched(spec_config_with_mef(k, tag, true));
    sched.set_grammar_cache(Some(GrammarCache::new(
        Arc::new(TokenSeqBackend::new(VocabSize(512))),
        4,
    )));
    sched
}

/// Whether `mask` (the matcher's packed words, LSB-first) allows `token`.
fn mask_allows(mask: &[u32], token: i64) -> bool {
    let bit = usize::try_from(token).expect("a token id is non-negative");
    mask.get(bit / 32).is_some_and(|w| w >> (bit % 32) & 1 == 1)
}

/// A mixed verify step: a grammar prompt row whose live state the apply
/// pass masked with `sentinel`, carrying MAGIC drafts, and when
/// `with_decode` a grammar decode row drafting `[7, 7, 7]` before it.
fn mixed_grammar_batch(
    sched: &mut Scheduler,
    sentinel: Option<Vec<u32>>,
    with_decode: bool,
) -> ReadyBatch {
    let mut batch = ReadyBatch::default();
    let mut drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = SmallVec::new();
    if with_decode {
        sched
            .grammar_constraints
            .insert(RequestId(1), forking_constraint(&[97, 98, 99]));
        batch.sequences.push(decode_seq(1));
        drafts.push(smallvec![7, 7, 7]);
    }
    sched
        .grammar_constraints
        .insert(RequestId(2), forking_constraint(&[97, 98, 99]));
    let mut prompt = decode_seq(2);
    prompt.is_prefilling = true;
    prompt.active_tokens = smallvec![5_i64, 6, 7, 8];
    prompt.token_mask = sentinel;
    drafts.push(smallvec![engine_core::MAGIC_DRAFT_TOKEN_ID; 3]);
    batch.sequences.push(prompt);
    batch.set_spec_draft_tokens(drafts, 3).expect("draft shape");
    batch
}

/// A grammar prompt row in a mixed verify step is masked at position 0,
/// where its one token is sampled, from its live state; its MAGIC drafts
/// are not walked, while the decode row's drafts beside it are.
#[test]
fn a_mixed_verify_prompt_row_masks_its_sampled_position_and_keeps_its_drafts() {
    let mut sched = spec_grammar_sched("mixed-prompt", 3);
    let sentinel = vec![0xdead_beef_u32];
    let batch = mixed_grammar_batch(&mut sched, Some(sentinel.clone()), true);

    let (masks, failures) = sched.compute_spec_bitmasks(&batch);
    assert!(failures.is_empty());
    let masks = masks.expect("grammar rows were masked");
    assert_eq!(
        masks[1],
        vec![Some(sentinel), None, None, None],
        "the prompt row's sampled position only"
    );
    let carriers = batch.spec_draft_tokens.as_ref().expect("drafts were set");
    assert_eq!(
        carriers[1].to_vec(),
        vec![engine_core::MAGIC_DRAFT_TOKEN_ID; 3],
        "the graph must never accept a prompt row's drafts"
    );
    assert_eq!(
        carriers[0].to_vec(),
        vec![7, 7, 7],
        "the decode row's drafts are left as proposed"
    );
    assert_eq!(masks[0].len(), 4);
    assert!(masks[0][0].is_some(), "the decode row's live position");
}

/// A step whose only grammar row is a prompt row still carries masks, so
/// its first sampled token cannot escape the grammar; a chunk the apply
/// pass left unmasked (a suspended gate) stays all-allowed.
#[test]
fn a_lone_grammar_prompt_row_still_masks_its_sampled_position() {
    let mut sched = spec_grammar_sched("lone-prompt", 3);
    let batch = mixed_grammar_batch(&mut sched, Some(vec![1, 2]), false);
    let (masks, failures) = sched.compute_spec_bitmasks(&batch);
    assert!(failures.is_empty());
    assert_eq!(
        masks.expect("the prompt row is masked")[0],
        vec![Some(vec![1, 2]), None, None, None]
    );

    let mut sched = spec_grammar_sched("lone-free-prompt", 3);
    let batch = mixed_grammar_batch(&mut sched, None, false);
    let (masks, failures) = sched.compute_spec_bitmasks(&batch);
    assert!(failures.is_empty());
    assert!(
        masks.is_none(),
        "no masked position: the executor's all-allowed path"
    );
}

/// A stateless decode row carries the MAGIC sentinel, which the graph
/// reads as no proposal: the walk must not enter it, and its one sampled
/// position is still masked from the live state the apply pass left on
/// the row.
#[test]
fn a_sentinel_decode_row_keeps_its_drafts_and_samples_its_live_mask() {
    let mut sched = spec_grammar_sched("sentinel-decode", 3);
    let sentinel = vec![0xdead_beef_u32];
    sched
        .grammar_constraints
        .insert(RequestId(1), forking_constraint(&[97, 98, 99]));
    sched
        .grammar_constraints
        .insert(RequestId(2), forking_constraint(&[97, 98, 99]));
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(1));
    let mut stateless = decode_seq(2);
    stateless.token_mask = Some(sentinel.clone());
    batch.sequences.push(stateless);
    batch
        .set_spec_draft_tokens(
            smallvec![
                smallvec![7, 7, 7],
                smallvec![engine_core::MAGIC_DRAFT_TOKEN_ID; 3],
            ],
            3,
        )
        .expect("draft shape");

    let (masks, failures) = sched.compute_spec_bitmasks(&batch);
    assert!(failures.is_empty(), "the fixture must walk cleanly");
    let masks = masks.expect("grammar rows were masked");
    assert_eq!(
        masks[1],
        vec![Some(sentinel), None, None, None],
        "the sentinel row's sampled position only"
    );
    let carriers = batch.spec_draft_tokens.as_ref().expect("drafts were set");
    assert_eq!(
        carriers[1].to_vec(),
        vec![engine_core::MAGIC_DRAFT_TOKEN_ID; 3],
        "the graph must read the sentinel row as no proposal"
    );
    assert_eq!(
        carriers[0].to_vec(),
        vec![7, 7, 7],
        "the real row's drafts are left as proposed"
    );
}

fn row_of(batch: &ReadyBatch, id: u64) -> usize {
    batch
        .sequences
        .iter()
        .position(|s| s.id == RequestId(id))
        .expect("the row is in the batch")
}

/// One sampled token per row, `tokens` for the row belonging to `id`.
fn result_for(batch: ReadyBatch, id: u64, tokens: &[i64]) -> ExecutionResult {
    let row = row_of(&batch, id);
    let sampled = (0..batch.batch_size())
        .map(|i| {
            if i == row {
                tokens.iter().map(|&t| SampledToken::new(t)).collect()
            } else {
                smallvec![SampledToken::new(99)]
            }
        })
        .collect();
    ExecutionResult {
        sampled_tokens: sampled,
        batch,
        ..Default::default()
    }
}

/// A rejection is only real once the request is off the prefill queue: a
/// cancel can drain it first, and counting before that inflates the
/// `rejected` share of the outcome partition.
#[test]
fn rejecting_an_already_drained_request_counts_nothing() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let mut sched = make_sched(Config::default());
    sched.reject_prefill_request(
        RequestId(1),
        StreamError::InvalidGrammar("gone".to_string()),
        0,
    );
    assert_eq!(
        sched
            .grammar_counters()
            .request_outcomes(GrammarRequestOutcome::Rejected),
        0
    );
}

/// A one-template cache: a second grammar landing evicts the first.
fn evicting_sched() -> (
    Scheduler,
    GrammarCache,
    Arc<engine_core::async_token_stream::AsyncTokenStream>,
    String,
    String,
) {
    let mut sched = make_sched(Config::default());
    let cache = GrammarCache::new(Arc::new(TokenSeqBackend::new(VocabSize(16))), 1);
    sched.set_grammar_cache(Some(cache.clone()));
    let frame =
        |tokens: &[u32]| serde_json::to_string(&token_seq_spec(tokens)).expect("serializes");
    let (grammar, other) = (frame(&[1, 2]), frame(&[3]));
    let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(
        RequestId(1),
    ));
    sched.enqueue(Request {
        stream: Some(stream.clone()),
        grammar: Some(grammar.as_str().into()),
        ..make_req(1, &[1, 2, 3])
    });
    (sched, cache, stream, grammar, other)
}

/// A queued request rejected under backpressure can hold a constraint:
/// admission builds it before the KV claim, which then sends the request
/// back to the queue. Nothing else would ever drop it.
#[test]
fn a_queued_rejection_releases_the_constraint_admission_built() {
    let (mut sched, _cache, _stream, _grammar, _other) = evicting_sched();
    sched.drain_pending_grammar_compiles();
    assert!(sched.claim_grammar_constraint(RequestId(1)));
    assert!(sched.grammar_constraints.contains_key(&RequestId(1)));

    sched.reject_prefill_request(
        RequestId(1),
        StreamError::KvPressureOverloaded("full".to_string()),
        0,
    );

    assert!(
        sched.grammar_constraints.is_empty(),
        "the matcher and its compiled grammar outlive the request"
    );
}

/// The park watchdog forgets a request the tick it reads `Ready`, so a
/// template evicted before every admission would otherwise recompile for
/// ever. The budget runs from the first eviction until a session is claimed.
#[test]
fn repeated_eviction_before_admission_times_out() {
    let (mut sched, cache, stream, _grammar, other) = evicting_sched();
    let evict_then_claim = |sched: &mut Scheduler| {
        sched.drain_pending_grammar_compiles();
        assert_eq!(
            cache.compile_blocking(&other),
            crate::grammar_cache::Readiness::Ready
        );
        sched.claim_grammar_constraint(RequestId(1))
    };

    for _ in 0..3 {
        assert!(!evict_then_claim(&mut sched));
        assert!(!stream.is_done(), "inside its budget the request retries");
    }

    let budget = std::time::Duration::from_secs(sched.config.grammar_park_timeout_secs);
    let since = sched
        .grammar_evicted_since
        .get_mut(&RequestId(1))
        .expect("the first eviction started the clock");
    *since = since
        .checked_sub(budget + std::time::Duration::from_secs(1))
        .expect("the clock reaches back that far");

    assert!(!evict_then_claim(&mut sched));
    assert!(
        stream.is_done(),
        "the budget is spent, so the request fails"
    );
    assert!(
        matches!(stream.error(), Some(StreamError::GrammarCompileTimeout(_))),
        "{:?}",
        stream.error()
    );
    assert!(sched.grammar_evicted_since.is_empty());
}

/// A rejected export publishes why before its stream ends, as a cancelled
/// one does.
#[test]
fn a_rejected_export_publishes_before_its_stream_ends() {
    use engine_core::disagg::{Disaggregation, KvExport, KvTransferError};

    let mut sched = make_sched(Config::default());
    let export = Arc::new(KvExport::new(None));
    sched.enqueue(Request {
        id: RequestId(1),
        prompt_tokens: vec![1, 2, 3].into(),
        disaggregation: Some(Disaggregation::Export(Arc::clone(&export))),
        ..Request::default()
    });
    sched.requests.drain_incoming();
    sched.reject_prefill_request(
        RequestId(1),
        StreamError::KvPressureOverloaded("full".to_string()),
        0,
    );
    assert_eq!(export.result(), Some(&Err(KvTransferError::Cancelled)));
}

/// A backend whose fill faults the way `XgrammarMatcher::fill_mask` does:
/// the mask is cleared to disallow-all and the error is stashed for
/// `MatcherSession::error`.
struct FillFaultyBackend(TokenSeqBackend);
struct FillFaultyMatcher(Box<dyn formatspec_engine::Matcher>);

impl formatspec_engine::GrammarBackend for FillFaultyBackend {
    fn compile(
        &self,
        payload: &formatspec_engine::GrammarPayload,
    ) -> Result<Box<dyn formatspec_engine::Matcher>, formatspec_engine::GrammarError> {
        Ok(Box::new(FillFaultyMatcher(self.0.compile(payload)?)))
    }

    fn allocate_mask(&self) -> formatspec_engine::TokenMask {
        self.0.allocate_mask()
    }
}

impl formatspec_engine::Matcher for FillFaultyMatcher {
    fn fill_mask(
        &mut self,
        mask: &mut formatspec_engine::TokenMask,
    ) -> formatspec_engine::MatcherStatus {
        let status = self.0.fill_mask(mask);
        mask.clear_to_disallow_all();
        status
    }

    fn accept_token(
        &mut self,
        token: TokenId,
    ) -> Result<formatspec_engine::Accepted, formatspec_engine::GrammarError> {
        self.0.accept_token(token)
    }

    fn rollback(
        &mut self,
        n: usize,
    ) -> Result<formatspec_engine::MatcherStatus, formatspec_engine::GrammarError> {
        self.0.rollback(n)
    }

    fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize {
        self.0.accepted_prefix_len(tokens)
    }

    fn take_fill_error(&mut self) -> Option<formatspec_engine::GrammarError> {
        Some(formatspec_engine::GrammarError::Matcher(
            "backend fault".to_string(),
        ))
    }
}

/// A matcher whose stop semantics intentionally stay open after its root
/// completes, like a structural EOS edge removed from xgrammar's stop set.
struct CompletionProbeBackend {
    query_fails: bool,
}
struct CompletionProbeMatcher {
    inner: Box<dyn formatspec_engine::Matcher>,
    query_fails: bool,
}

impl formatspec_engine::GrammarBackend for CompletionProbeBackend {
    fn compile(
        &self,
        payload: &formatspec_engine::GrammarPayload,
    ) -> Result<Box<dyn formatspec_engine::Matcher>, formatspec_engine::GrammarError> {
        let inner = formatspec_engine::GrammarBackend::compile(
            &TokenSeqBackend::new(VocabSize(512)),
            payload,
        )?;
        Ok(Box::new(CompletionProbeMatcher {
            inner,
            query_fails: self.query_fails,
        }))
    }

    fn allocate_mask(&self) -> formatspec_engine::TokenMask {
        TokenSeqBackend::new(VocabSize(512)).allocate_mask()
    }
}

impl formatspec_engine::Matcher for CompletionProbeMatcher {
    fn fill_mask(
        &mut self,
        mask: &mut formatspec_engine::TokenMask,
    ) -> formatspec_engine::MatcherStatus {
        let _ = self.inner.fill_mask(mask);
        formatspec_engine::MatcherStatus { terminated: false }
    }

    fn accept_token(
        &mut self,
        token: TokenId,
    ) -> Result<formatspec_engine::Accepted, formatspec_engine::GrammarError> {
        self.inner.accept_token(token)
    }

    fn rollback(
        &mut self,
        n: usize,
    ) -> Result<formatspec_engine::MatcherStatus, formatspec_engine::GrammarError> {
        self.inner.rollback(n)
    }

    fn is_complete_without_stop_token(&mut self) -> Result<bool, formatspec_engine::GrammarError> {
        if self.query_fails {
            Err(formatspec_engine::GrammarError::Matcher(
                "completion query fault".into(),
            ))
        } else {
            self.inner.is_complete_without_stop_token()
        }
    }

    fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize {
        self.inner.accepted_prefix_len(tokens)
    }

    fn fork(&mut self) -> Option<Box<dyn formatspec_engine::Matcher>> {
        Some(Box::new(Self {
            inner: self.inner.fork()?,
            query_fails: self.query_fails,
        }))
    }

    fn take_fill_error(&mut self) -> Option<formatspec_engine::GrammarError> {
        self.inner.take_fill_error()
    }

    fn memory_bytes(&mut self) -> usize {
        self.inner.memory_bytes()
    }
}

fn completion_probe_constraint(
    tokens: &[u32],
    consumed: &[u32],
    query_fails: bool,
) -> GrammarConstraint {
    let mut runtime = GrammarRuntime::new(Arc::new(CompletionProbeBackend { query_fails }));
    let mut session = runtime
        .admit(&token_seq_spec(tokens))
        .expect("completion probe session");
    assert_eq!(
        session.try_consume_tokens(&consumed.iter().copied().map(TokenId).collect::<Vec<_>>()),
        consumed.len()
    );
    constraint_of(session)
}

/// Verifies that a clean grammar completion is counted as `Satisfied`, not
/// `EnforcementFailed`.
#[test]
fn a_completed_grammar_is_counted_satisfied_not_enforcement_failed() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let mut sched = {
        let mut m = model();
        // Keep a declared EOS so the final matcher probe runs.
        m.eos_token_ids = smallvec![1];
        let kv = Arc::new(FakeKV::new(64, m.page_size));
        new_sched(Config::default(), m, kv, None)
    };
    sched
        .grammar_constraints
        .insert(RequestId(1), dead_state_constraint());

    sched.finish_grammar_request(
        RequestId(1),
        None,
        super::GrammarFinish {
            has_grammar: true,
            cancelled: false,
        },
    );

    let c = sched.grammar_counters();
    assert_eq!(
        c.request_outcomes(GrammarRequestOutcome::Satisfied),
        1,
        "an accepting matcher with no token left is a complete document"
    );
    assert_eq!(
        c.request_outcomes(GrammarRequestOutcome::EnforcementFailed),
        0
    );
    assert_eq!(c.request_outcomes(GrammarRequestOutcome::Unsatisfied), 0);
}

#[test]
fn complete_root_without_accepted_stop_is_satisfied_at_clean_terminal() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let mut sched = {
        let mut m = model();
        m.eos_token_ids = smallvec![i64::from(NEVER_DRAFTED)];
        let kv = Arc::new(FakeKV::new(64, m.page_size));
        new_sched(Config::default(), m, kv, None)
    };
    sched.grammar_constraints.insert(
        RequestId(1),
        completion_probe_constraint(&[DRAFTS[0]], &[DRAFTS[0]], false),
    );

    sched.finish_grammar_request(
        RequestId(1),
        None,
        super::GrammarFinish {
            has_grammar: true,
            cancelled: false,
        },
    );

    let counters = sched.grammar_counters();
    assert_eq!(
        counters.request_outcomes(GrammarRequestOutcome::Satisfied),
        1
    );
    assert_eq!(
        counters.request_outcomes(GrammarRequestOutcome::Unsatisfied),
        0
    );
    assert_eq!(counters.request_outcomes(GrammarRequestOutcome::Aborted), 0);
}

#[test]
fn incomplete_root_without_allowed_eos_remains_unsatisfied() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let mut sched = {
        let mut m = model();
        m.eos_token_ids = smallvec![i64::from(NEVER_DRAFTED)];
        let kv = Arc::new(FakeKV::new(64, m.page_size));
        new_sched(Config::default(), m, kv, None)
    };
    sched.grammar_constraints.insert(
        RequestId(1),
        completion_probe_constraint(&[DRAFTS[0], DRAFTS[1]], &[DRAFTS[0]], false),
    );

    sched.finish_grammar_request(
        RequestId(1),
        None,
        super::GrammarFinish {
            has_grammar: true,
            cancelled: false,
        },
    );

    let counters = sched.grammar_counters();
    assert_eq!(
        counters.request_outcomes(GrammarRequestOutcome::Unsatisfied),
        1
    );
    assert_eq!(
        counters.request_outcomes(GrammarRequestOutcome::Satisfied),
        0
    );
    assert_eq!(counters.request_outcomes(GrammarRequestOutcome::Aborted), 0);
}

#[test]
fn completion_query_fault_aborts_instead_of_reporting_satisfied_or_unsatisfied() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let mut sched = {
        let mut m = model();
        m.eos_token_ids = smallvec![i64::from(NEVER_DRAFTED)];
        let kv = Arc::new(FakeKV::new(64, m.page_size));
        new_sched(Config::default(), m, kv, None)
    };
    sched.grammar_constraints.insert(
        RequestId(1),
        completion_probe_constraint(&[DRAFTS[0], DRAFTS[1]], &[DRAFTS[0]], true),
    );

    sched.finish_grammar_request(
        RequestId(1),
        None,
        super::GrammarFinish {
            has_grammar: true,
            cancelled: false,
        },
    );

    let counters = sched.grammar_counters();
    assert_eq!(counters.request_outcomes(GrammarRequestOutcome::Aborted), 1);
    assert_eq!(
        counters.request_outcomes(GrammarRequestOutcome::Satisfied),
        0
    );
    assert_eq!(
        counters.request_outcomes(GrammarRequestOutcome::Unsatisfied),
        0
    );
}

/// A tool frame whose closing edge is the model's EOS token, compiled by
/// the real xgrammar backend: the stop token is a structural grammar edge,
/// so xgrammar drops it from its own stop set and never reports
/// `terminated` for it.
fn structural_eos_tool_frame(consumed: &[TokenId]) -> GrammarConstraint {
    use formatspec_xgrammar::test_util::{STOP, TOOL_CLOSE, TOOL_OPEN, byte_vocab};
    use serde_json::json;

    let document = json!({
        "type": "structural_tag",
        "format": {
            "type": "sequence",
            "elements": [
                {
                    "type": "tag",
                    "begin": {"type": "token", "token": TOOL_OPEN},
                    "content": {
                        "type": "json_schema",
                        "json_schema": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                        "any_whitespace": false,
                        "separators": [",", ":"],
                    },
                    "end": {"type": "token", "token": TOOL_CLOSE},
                },
                {"type": "token", "token": STOP.get()},
            ],
        },
    });
    let payload = formatspec_engine::GrammarPayload::Xgrammar {
        schema_version: formatspec_engine::XGRAMMAR_SCHEMA_VERSION,
        tag: formatspec_engine::StructuralTag::from_value(&document),
        gate: Gate::default(),
    };
    let mut runtime = GrammarRuntime::new(Arc::new(
        formatspec_xgrammar::XgrammarBackend::try_new(&byte_vocab())
            .expect("the vocab builds a backend"),
    ));
    let mut session = runtime.admit(&payload).expect("the tool frame admits");
    assert_eq!(session.try_consume_tokens(consumed), consumed.len());
    constraint_of(session)
}

/// The tokens of a complete call, stop token excluded.
fn tool_call_tokens() -> Vec<TokenId> {
    use formatspec_xgrammar::test_util::{TOOL_CLOSE, TOOL_OPEN, token_of};

    std::iter::once(TokenId(TOOL_OPEN))
        .chain(br#"{"city":"Paris"}"#.iter().map(|&byte| token_of(byte)))
        .chain(std::iter::once(TokenId(TOOL_CLOSE)))
        .collect()
}

/// The outcome the scheduler files for `constraint`, finalized through the
/// function every terminal path shares, over a model whose EOS is the
/// backend's stop token.
fn finish_with_real_eos(
    constraint: GrammarConstraint,
) -> engine_telemetry::metrics::GrammarRequestOutcome {
    use engine_telemetry::metrics::GrammarRequestOutcome;
    use formatspec_xgrammar::test_util::STOP;

    let mut sched = {
        let mut m = model();
        m.eos_token_ids = smallvec![i64::from(STOP.get())];
        let kv = Arc::new(FakeKV::new(64, m.page_size));
        new_sched(Config::default(), m, kv, None)
    };
    sched.grammar_constraints.insert(RequestId(1), constraint);
    sched.finish_grammar_request(
        RequestId(1),
        None,
        super::GrammarFinish {
            has_grammar: true,
            cancelled: false,
        },
    );
    let counters = sched.grammar_counters();
    [
        GrammarRequestOutcome::Satisfied,
        GrammarRequestOutcome::Unsatisfied,
        GrammarRequestOutcome::Aborted,
    ]
    .into_iter()
    .find(|&outcome| counters.request_outcomes(outcome) == 1)
    .expect("exactly one outcome is filed")
}

/// A structural EOS the grammar consumed ends the document without
/// terminating the matcher and leaves no EOS allowed, so the final
/// outcome is decided by the backend's root-completion query.
#[test]
fn a_consumed_structural_eos_is_satisfied_through_the_real_backend() {
    use engine_telemetry::metrics::GrammarRequestOutcome;
    use formatspec_xgrammar::test_util::STOP;

    let mut tokens = tool_call_tokens();
    tokens.push(STOP);
    let mut constraint = structural_eos_tool_frame(&tokens);

    let terminated = constraint.session.fill();
    assert!(constraint.session.error().is_none());
    assert!(!terminated, "a structural stop edge never terminates");
    assert!(
        !constraint.session.mask().is_allowed(STOP),
        "no EOS stays allowed, so the mask probe cannot decide"
    );
    assert_eq!(
        constraint.session.is_complete_without_stop_token(),
        Ok(true),
        "the completion query is what sees the finished root"
    );

    assert_eq!(
        finish_with_real_eos(constraint),
        GrammarRequestOutcome::Satisfied
    );
}

#[test]
fn a_structural_eos_completes_the_regular_mask_pass() {
    use formatspec_xgrammar::test_util::STOP;

    let mut tokens = tool_call_tokens();
    tokens.push(STOP);
    let mut constraint = structural_eos_tool_frame(&tokens);
    assert!(matches!(
        super::compute_mask_for(&mut constraint.session),
        super::MaskOutcome::Complete
    ));
}

#[test]
fn ignore_eos_keeps_a_completed_root_that_still_allows_a_stop() {
    use formatspec_xgrammar::test_util::{STOP, byte_vocab};

    let mut runtime = GrammarRuntime::new(Arc::new(
        formatspec_xgrammar::XgrammarBackend::try_new(&byte_vocab())
            .expect("the vocab builds a backend"),
    ));
    let mut sched = make_sched(Config::default());
    let id = RequestId(1);
    sched.grammar_constraints.insert(
        id,
        GrammarConstraint {
            ignore_eos: true,
            ..constraint_of(
                runtime
                    .admit(&token_seq_spec(&[DRAFTS[0]]))
                    .expect("admits"),
            )
        },
    );

    assert!(
        sched
            .advance_grammar_state(id, i64::from(DRAFTS[0]))
            .is_none()
    );
    let constraint = sched
        .grammar_constraints
        .get_mut(&id)
        .expect("still enforcing");
    assert_eq!(
        constraint.session.is_complete_without_stop_token(),
        Ok(true)
    );
    assert!(matches!(
        super::compute_mask_for(&mut constraint.session),
        super::MaskOutcome::Mask(_)
    ));
    assert!(constraint.session.mask().is_allowed(STOP));

    assert!(
        sched
            .advance_grammar_state(id, i64::from(STOP.get()))
            .is_none()
    );
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(id.0));
    sched.apply_grammar_masks(&mut batch, &[id]);
    assert!(!sched.grammar_constraints.contains_key(&id));
}

fn assert_ignore_eos_survives_structural_eos(speculative: bool) {
    use formatspec_xgrammar::test_util::STOP;

    let mut config = spec_config(3);
    config.spec.enabled = speculative;
    let mut m = model();
    m.vocab_size = 260;
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    let mut sched = new_sched(config, m, kv, None);
    let id = RequestId(1);
    let stream = Arc::new(AsyncTokenStream::new(id));
    sched.enqueue(Request {
        stream: Some(Arc::clone(&stream)),
        ignore_eos: true,
        eos_token_ids: smallvec![i64::from(STOP.get())],
        max_new_tokens: 4,
        ..make_req(id.0, &[1, 2, 3])
    });
    advance_to_decode(&mut sched, id.0);
    assert_eq!(stream.drain_all(), vec![99]);
    sched
        .requests
        .get_mut(id)
        .map(|req| req.grammar = Some("test".into()))
        .expect("active request");
    sched.grammar_constraints.insert(
        id,
        GrammarConstraint {
            ignore_eos: true,
            ..structural_eos_tool_frame(&tool_call_tokens())
        },
    );
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(id.0));
    sched.apply_grammar_masks(&mut batch, &[id]);

    if speculative {
        batch
            .set_spec_draft_tokens(
                smallvec![smallvec![i64::from(STOP.get()), i64::from(NEVER_DRAFTED)]],
                2,
            )
            .expect("draft shape");
        let (masks, failures) = sched.compute_spec_bitmasks(&batch);
        assert!(failures.is_empty(), "{failures:?}");
        let masks = masks.expect("the grammar is walked");
        assert_eq!(masks[0][1..], [None, None]);
        batch.spec_bitmasks = Some(masks);
        let result = ExecutionResult {
            sampled_tokens: smallvec![smallvec![
                SampledToken::new(i64::from(STOP.get())),
                SampledToken::new(i64::from(NEVER_DRAFTED)),
                SampledToken::new(i64::from(NEVER_DRAFTED)),
            ]],
            batch,
            ..Default::default()
        };
        sched.advance(&spec_result(&sched, result));
    } else {
        sched.advance(&run_result(batch, &[i64::from(STOP.get())]));
        let mut next = ReadyBatch::default();
        next.sequences.push(decode_seq(id.0));
        sched.apply_grammar_masks(&mut next, &[id]);
        assert!(next.sequences[0].token_mask.is_none());
        assert!(
            !sched.grammar_constraints.contains_key(&id),
            "a structural EOS completes the root without terminating the matcher"
        );
        assert_eq!(
            sched.requests.get(id).map(|req| req.grammar.clone()),
            Some(None)
        );
        for _ in 0..2 {
            let batch = sched.construct_batch().expect("unconstrained continuation");
            sched.advance(&run_result(batch, &[i64::from(NEVER_DRAFTED)]));
        }
    }

    assert_eq!(stream.error(), None);
    assert_eq!(
        stream.drain_all(),
        vec![
            i64::from(STOP.get()),
            i64::from(NEVER_DRAFTED),
            i64::from(NEVER_DRAFTED),
        ]
    );
    assert!(stream.is_done(), "the request reaches max_new_tokens");
    assert_eq!(sched.active_request_count(), 0);
    assert_eq!(
        sched
            .grammar_counters()
            .request_outcomes(engine_telemetry::metrics::GrammarRequestOutcome::Satisfied),
        1
    );
    assert!(!sched.grammar_completed.contains(&id));
}

#[test]
fn ignore_eos_survives_a_structural_eos_in_regular_decode() {
    assert_ignore_eos_survives_structural_eos(false);
}

#[test]
fn ignore_eos_survives_a_structural_eos_in_speculative_decode() {
    assert_ignore_eos_survives_structural_eos(true);
}

#[test]
fn released_grammars_keep_their_terminal_outcome() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    for (cancelled, err, expected) in [
        (false, None, GrammarRequestOutcome::Satisfied),
        (true, None, GrammarRequestOutcome::Aborted),
        (
            false,
            Some(StreamError::Cancelled),
            GrammarRequestOutcome::Aborted,
        ),
    ] {
        let mut sched = make_sched(Config::default());
        let id = RequestId(1);
        sched
            .grammar_constraints
            .insert(id, dead_state_constraint());
        sched.release_completed_grammar(id);
        sched.finish_grammar_request(
            id,
            err.as_ref(),
            super::GrammarFinish {
                has_grammar: false,
                cancelled,
            },
        );
        assert_eq!(sched.grammar_counters().request_outcomes(expected), 1);
        assert!(!sched.grammar_completed.contains(&id));
    }
}

/// Before the structural EOS the root is open but the mask allows the
/// EOS, so the established mask probe decides and the completion query
/// has nothing to add.
#[test]
fn a_structural_eos_still_allowed_is_satisfied_by_the_mask_probe() {
    use engine_telemetry::metrics::GrammarRequestOutcome;
    use formatspec_xgrammar::test_util::STOP;

    let mut constraint = structural_eos_tool_frame(&tool_call_tokens());

    assert!(!constraint.session.fill());
    assert!(constraint.session.mask().is_allowed(STOP));
    assert_eq!(
        constraint.session.is_complete_without_stop_token(),
        Ok(false)
    );
    assert_eq!(
        finish_with_real_eos(constraint),
        GrammarRequestOutcome::Satisfied
    );
}

#[test]
fn a_truncated_structural_eos_tool_frame_is_unsatisfied() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let mut tokens = tool_call_tokens();
    tokens.truncate(tokens.len() - 4);
    let constraint = structural_eos_tool_frame(&tokens);

    assert_eq!(
        finish_with_real_eos(constraint),
        GrammarRequestOutcome::Unsatisfied
    );
}

/// No-EOS half of the accepting-dead-state fix: a model with no declared
/// EOS would short-circuit the probe to `Aborted`, so the completion flag
/// must carry `Satisfied` past it.
#[test]
fn a_completed_grammar_is_satisfied_without_a_declared_eos() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let mut sched = {
        let mut m = model();
        m.eos_token_ids = smallvec![];
        let kv = Arc::new(FakeKV::new(64, m.page_size));
        new_sched(Config::default(), m, kv, None)
    };
    sched
        .grammar_constraints
        .insert(RequestId(1), dead_state_constraint());
    sched.grammar_completed.insert(RequestId(1));

    sched.finish_grammar_request(
        RequestId(1),
        None,
        super::GrammarFinish {
            has_grammar: true,
            cancelled: false,
        },
    );

    let c = sched.grammar_counters();
    assert_eq!(
        c.request_outcomes(GrammarRequestOutcome::Satisfied),
        1,
        "a mask-proved completion is satisfied even without a declared EOS"
    );
    assert_eq!(c.request_outcomes(GrammarRequestOutcome::Aborted), 0,);
}

#[test]
fn completion_on_the_last_commit_is_satisfied_without_a_declared_eos() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let mut m = model();
    m.eos_token_ids.clear();
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    let mut sched = new_sched(Config::default(), m, kv, None);
    let id = RequestId(1);
    sched.grammar_constraints.insert(
        id,
        GrammarConstraint {
            ignore_eos: true,
            ..seq_constraint(&DRAFTS[..1])
        },
    );
    assert!(
        sched
            .advance_grammar_state(id, i64::from(DRAFTS[0]))
            .is_none()
    );
    sched.finish_grammar_request(
        id,
        None,
        super::GrammarFinish {
            has_grammar: true,
            cancelled: false,
        },
    );
    assert_eq!(
        sched
            .grammar_counters()
            .request_outcomes(GrammarRequestOutcome::Satisfied),
        1
    );
}

/// A fault inside the final probe's fill must not read as "EOS is not
/// allowed": that files an engine defect as a client truncation, on the
/// metric operators use to size `max_tokens`.
#[test]
fn a_faulted_probe_reports_no_satisfaction_verdict() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let mut sched = {
        let mut m = model();
        // The probe short-circuits without a declared EOS; this test is about
        // the fault, not that.
        m.eos_token_ids = smallvec![1];
        let kv = Arc::new(FakeKV::new(64, m.page_size));
        new_sched(Config::default(), m, kv, None)
    };
    let mut runtime = GrammarRuntime::new(Arc::new(FillFaultyBackend(TokenSeqBackend::new(
        VocabSize(512),
    ))));
    sched.grammar_constraints.insert(
        RequestId(1),
        GrammarConstraint {
            masked_steps: 1,
            ..constraint_of(runtime.admit(&token_seq_spec(&DRAFTS)).expect("admits"))
        },
    );

    sched.finish_grammar_request(
        RequestId(1),
        None,
        super::GrammarFinish {
            has_grammar: true,
            cancelled: false,
        },
    );

    let c = sched.grammar_counters();
    assert_eq!(
        c.request_outcomes(GrammarRequestOutcome::Aborted),
        1,
        "a backend fault is not a verdict on the client's document"
    );
    assert_eq!(c.request_outcomes(GrammarRequestOutcome::Unsatisfied), 0);
}

fn walk_masks(
    constraint: &mut GrammarConstraint,
    drafts: &[i64],
) -> Result<Vec<Option<Vec<u32>>>, String> {
    super::compute_spec_masks_for(constraint, drafts, None).map(|walk| walk.masks)
}

/// [`walk_masks`] with every fill spawned on its own fork, as a split row
/// walks.
fn split_walk_masks(
    constraint: &mut GrammarConstraint,
    drafts: &[i64],
) -> Result<Vec<Option<Vec<u32>>>, String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("build test pool");
    let mut fills = super::window_fill_slots(drafts.len());
    let walk = pool.in_place_scope(|scope| {
        super::walk_window(
            constraint,
            drafts,
            None,
            &mut fills,
            super::WindowFill::Spawned(scope),
        )
    });
    walk.finish(&mut fills, drafts.len(), &mut None)
        .map(|walk| walk.masks)
}

#[test]
fn rollback_walk_restores_every_exit() {
    let [a, b, c] = DRAFTS;
    for (path, drafts, suspended, feed_trigger) in [
        (vec![a, b, c, a], vec![a, b, c], false, true),
        (vec![a, b, c], vec![a, NEVER_DRAFTED, c], false, true),
        (vec![a, b], vec![a, b, c], false, true),
        (vec![b, c, a], vec![a, b, c], true, true),
        (vec![c, a], vec![a, b, c], true, false),
        (vec![a], vec![], false, true),
    ] {
        let mut constraint = seq_constraint(&path);
        if suspended {
            constraint.state = GateState::Suspended;
            if feed_trigger {
                constraint.gate.trigger = vec![TokenId(b)];
            } else {
                constraint.gate.suspend_until = vec![TokenId(b)];
            }
        }
        constraint.session.fill();
        let before = constraint.session.mask().clone();
        let state = constraint.state;
        let drafts: Vec<i64> = drafts.into_iter().map(i64::from).collect();
        walk_masks(&mut constraint, &drafts).expect("walk succeeds");
        assert_eq!(constraint.state, state);
        assert_eq!(constraint.session.consumed_tokens(), 0);
        assert_eq!(constraint.session.mask(), &before);
        assert!(constraint.session.error().is_none());
        constraint.session.fill();
        assert_eq!(constraint.session.mask(), &before);
        let path: Vec<TokenId> = path.into_iter().map(TokenId).collect();
        assert_eq!(constraint.session.try_consume_tokens(&path), path.len());
    }
}

struct RollbackBackend {
    fail: bool,
}
struct RollbackMatcher {
    inner: Box<dyn formatspec_engine::Matcher>,
    fail: bool,
    depth: usize,
}

impl formatspec_engine::GrammarBackend for RollbackBackend {
    fn compile(
        &self,
        payload: &formatspec_engine::GrammarPayload,
    ) -> Result<Box<dyn formatspec_engine::Matcher>, formatspec_engine::GrammarError> {
        Ok(Box::new(RollbackMatcher {
            inner: TokenSeqBackend::new(VocabSize(512)).compile(payload)?,
            fail: self.fail,
            depth: 0,
        }))
    }
    fn allocate_mask(&self) -> formatspec_engine::TokenMask {
        formatspec_engine::TokenMask::new_disallow_all(VocabSize(512))
    }
}

impl formatspec_engine::Matcher for RollbackMatcher {
    fn supports_rollback(&self) -> bool {
        true
    }
    fn fill_mask(
        &mut self,
        mask: &mut formatspec_engine::TokenMask,
    ) -> formatspec_engine::MatcherStatus {
        self.inner.fill_mask(mask)
    }
    fn accept_token(
        &mut self,
        token: TokenId,
    ) -> Result<formatspec_engine::Accepted, formatspec_engine::GrammarError> {
        let accepted = self.inner.accept_token(token)?;
        if accepted.is_advanced() {
            self.depth += 1;
        }
        Ok(accepted)
    }
    fn rollback(
        &mut self,
        n: usize,
    ) -> Result<formatspec_engine::MatcherStatus, formatspec_engine::GrammarError> {
        if self.fail {
            return Err(formatspec_engine::GrammarError::Matcher(
                "rollback failed".into(),
            ));
        }
        let status = self.inner.rollback(n)?;
        self.depth -= n;
        Ok(status)
    }
    fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize {
        self.inner.accepted_prefix_len(tokens)
    }
    fn fork(&mut self) -> Option<Box<dyn formatspec_engine::Matcher>> {
        assert_eq!(self.depth, 0, "a deep rollback walk must not fork");
        None
    }
}

#[test]
fn deep_walk_avoids_all_forks_and_rollback_failure_fails_closed() {
    for fail in [false, true] {
        let mut runtime = GrammarRuntime::new(Arc::new(RollbackBackend { fail }));
        let path = vec![DRAFTS[0]; 1010];
        let mut constraint =
            constraint_of(runtime.admit(&token_seq_spec(&path)).expect("compiles"));
        assert_eq!(
            constraint
                .session
                .try_consume_tokens(&vec![TokenId(DRAFTS[0]); 1000]),
            1000
        );
        constraint.session.fill();
        let before = constraint.session.mask().clone();
        let drafts = vec![i64::from(DRAFTS[0]); 7];
        let result = split_walk_masks(&mut constraint, &drafts);
        assert_eq!(result.is_err(), fail);
        if fail {
            assert!(
                result
                    .expect_err("fails closed")
                    .contains("rollback failed")
            );
        } else {
            assert_eq!(constraint.session.consumed_tokens(), 1000);
            assert_eq!(constraint.session.mask(), &before);
            constraint.session.fill();
            assert_eq!(constraint.session.mask(), &before);
        }
    }
}

/// A split walk feeds past positions an inline walk stops at, so each way a
/// window can end must read back the same masks: every draft fed, a refused
/// draft, a mid-window completion, a dead live state, an unforkable
/// backend, and a gate flipping mid-window.
#[test]
fn split_window_fills_match_the_inline_walk() {
    let [a, b, c] = DRAFTS;
    let tokens = |ts: &[u32]| -> Vec<i64> { ts.iter().map(|&t| i64::from(t)).collect() };
    let flipping = || GrammarConstraint {
        state: GateState::Suspended,
        gate: Gate {
            trigger: vec![TokenId(b)],
            ..Gate::default()
        },
        ..seq_constraint(&[b, c, a])
    };
    let cases: Vec<(&str, GrammarConstraint, Vec<i64>)> = vec![
        ("every draft fed", enforcing(), tokens(&DRAFTS)),
        ("refused draft", enforcing(), tokens(&[a, NEVER_DRAFTED, c])),
        (
            "completes mid-window",
            seq_constraint(&[a, b]),
            tokens(&DRAFTS),
        ),
        ("dead live state", dead_state_constraint(), tokens(&DRAFTS)),
        (
            "unforkable",
            forkless_enforcing_constraint(),
            tokens(&DRAFTS),
        ),
        ("gate flips", flipping(), tokens(&[a, b, c])),
    ];
    for (label, mut constraint, drafts) in cases {
        let inline = walk_masks(&mut constraint, &drafts);
        let split = split_walk_masks(&mut constraint, &drafts);
        assert_eq!(split, inline, "{label}: split and inline windows differ");
    }
}

#[test]
fn a_mid_window_failed_fill_records_its_dead_end() {
    let walk = super::WindowWalk::Walked {
        positions: vec![super::WindowPosition::Filled, super::WindowPosition::Filled],
        end: super::WalkEnd::Window,
        clock: super::WalkClock {
            started: Instant::now(),
            walked: Instant::now(),
            fork: Duration::ZERO,
            feed: Duration::ZERO,
            walk: GrammarWalkMode::Inline,
        },
        ignore_eos: false,
    };
    let mut fills = vec![
        Some(super::TimedFill {
            outcome: super::MaskOutcome::Mask(vec![1]),
            took: Duration::ZERO,
            landed: Instant::now(),
        }),
        Some(super::TimedFill {
            outcome: super::MaskOutcome::Failed("no token allowed".into()),
            took: Duration::ZERO,
            landed: Instant::now(),
        }),
    ];
    let mut dead_end = None;
    let walked = walk
        .finish(&mut fills, 1, &mut dead_end)
        .expect("the walk all-allows past the dead end");
    assert_eq!(
        walked.masks,
        vec![Some(vec![1]), None],
        "the dead position and the rest stay all-allowed"
    );
    let dead_end = dead_end.expect("the failed fill is recorded");
    assert_eq!(dead_end.position, 1);
    assert_eq!(dead_end.error, "no token allowed");
}

/// A walk's timing counts every fill the row waited for, inline or spawned
/// on a fork, and names the mode it ran in: the slow-mask log and
/// `max.grammar.spec_walk_duration` read it.
#[test]
fn a_walk_times_every_fill_it_waits_for() {
    const COST: Duration = Duration::from_millis(2);
    let [a, b, c] = DRAFTS;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("build test pool");
    for walk_mode in [
        super::GrammarWalkMode::Inline,
        super::GrammarWalkMode::Split,
    ] {
        let mut runtime = GrammarRuntime::new(Arc::new(SlowFillBackend(
            TokenSeqBackend::new(VocabSize(512)),
            COST,
        )));
        let session = runtime
            .admit(&token_seq_spec(&[a, b, c, a]))
            .expect("admits");
        let mut constraint = constraint_of(session);
        let drafts: SmallVec<[i64; 4]> = DRAFTS.iter().map(|&t| i64::from(t)).collect();
        let mut fills = super::window_fill_slots(drafts.len());
        let walk = pool.in_place_scope(|scope| {
            let fill = match walk_mode {
                super::GrammarWalkMode::Inline => super::WindowFill::Inline,
                super::GrammarWalkMode::Split => super::WindowFill::Spawned(scope),
            };
            super::walk_window(&mut constraint, &drafts, None, &mut fills, fill)
        });
        let timing = walk.timing(&fills).expect("a forkable row walks");
        assert_eq!(timing.walk, Some(walk_mode));
        assert_eq!(
            timing.fills, 4,
            "{walk_mode:?}: position 0 and each draft's"
        );
        assert!(timing.fill >= 4 * COST, "{walk_mode:?}: {timing:?}");
        assert!(timing.slowest_fill >= COST, "{walk_mode:?}: {timing:?}");
        assert!(
            timing.total >= timing.slowest_fill,
            "{walk_mode:?}: the row waits for its slowest fill: {timing:?}"
        );
        if walk_mode == super::GrammarWalkMode::Inline {
            assert!(
                timing.total >= timing.fill,
                "inline fills run back to back: {timing:?}"
            );
        }
        let masks = walk
            .finish(&mut fills, drafts.len(), &mut None)
            .expect("walks");
        assert!(masks.masks.iter().all(Option::is_some));
    }
}

/// A [`TokenSeqBackend`] matcher whose fill burns `cost` of CPU first, the
/// shape of a large grammar's slow parser state.
struct SlowFillMatcher {
    inner: Box<dyn formatspec_engine::Matcher>,
    cost: Duration,
}

impl formatspec_engine::Matcher for SlowFillMatcher {
    fn fill_mask(
        &mut self,
        mask: &mut formatspec_engine::TokenMask,
    ) -> formatspec_engine::MatcherStatus {
        let start = Instant::now();
        while start.elapsed() < self.cost {
            std::hint::spin_loop();
        }
        self.inner.fill_mask(mask)
    }

    fn accept_token(
        &mut self,
        token: TokenId,
    ) -> Result<formatspec_engine::Accepted, formatspec_engine::GrammarError> {
        self.inner.accept_token(token)
    }

    fn rollback(
        &mut self,
        n: usize,
    ) -> Result<formatspec_engine::MatcherStatus, formatspec_engine::GrammarError> {
        self.inner.rollback(n)
    }

    fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize {
        self.inner.accepted_prefix_len(tokens)
    }

    fn fork(&mut self) -> Option<Box<dyn formatspec_engine::Matcher>> {
        Some(Box::new(Self {
            inner: self.inner.fork()?,
            cost: self.cost,
        }))
    }
}

/// [`TokenSeqBackend`] whose matchers are [`SlowFillMatcher`]s.
struct SlowFillBackend(TokenSeqBackend, Duration);

impl formatspec_engine::GrammarBackend for SlowFillBackend {
    fn compile(
        &self,
        payload: &formatspec_engine::GrammarPayload,
    ) -> Result<Box<dyn formatspec_engine::Matcher>, formatspec_engine::GrammarError> {
        Ok(Box::new(SlowFillMatcher {
            inner: self.0.compile(payload)?,
            cost: self.1,
        }))
    }

    fn allocate_mask(&self) -> formatspec_engine::TokenMask {
        self.0.allocate_mask()
    }
}

/// The spec walk's wall time on a 16-thread pool when two of 18 rows fill
/// slowly, with and without splitting their windows. The step waits on its
/// slowest row, and an unsplit one fills its `k + 1` positions in a row.
/// Run with `cargo test --release -p engine-sched --lib
/// spec_walk_wall_time_with_slow_rows -- --ignored --nocapture`.
#[test]
#[ignore = "timing benchmark"]
fn spec_walk_wall_time_with_slow_rows() {
    const K: usize = 7;
    const ROWS: u64 = 18;
    const SLOW: Duration = Duration::from_millis(1);
    let [a, b, c] = DRAFTS;
    let path = [a, b, c, a, b, c, a, b, c];
    let drafts: SmallVec<[i64; 4]> = path[..K].iter().map(|&t| i64::from(t)).collect();
    let mut sched = make_sched(spec_config(K));
    sched.grammar_mask_pool = Some(
        rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .expect("build pool"),
    );
    let mut batch = ReadyBatch::default();
    for id in 0..ROWS {
        let cost = if id < 2 { SLOW } else { Duration::ZERO };
        let mut runtime = GrammarRuntime::new(Arc::new(SlowFillBackend(
            TokenSeqBackend::new(VocabSize(512)),
            cost,
        )));
        let session = runtime.admit(&token_seq_spec(&path)).expect("admits");
        sched
            .grammar_constraints
            .insert(RequestId(id), constraint_of(session));
        batch.sequences.push(decode_seq(id));
    }
    batch
        .set_spec_draft_tokens((0..ROWS).map(|_| drafts.clone()).collect(), K)
        .expect("draft shape");

    for split in [false, true] {
        let mut total = Duration::ZERO;
        for _ in 0..50 {
            std::thread::sleep(Duration::from_millis(5));
            let epoch = sched.mask_epoch;
            for (id, c) in &mut sched.grammar_constraints {
                c.live_mask_epoch = epoch;
                c.fork_cost = Duration::ZERO;
                c.fill_cost = if split && id.0 < 2 {
                    SLOW
                } else {
                    Duration::ZERO
                };
            }
            let start = Instant::now();
            let (masks, failures) = sched.compute_spec_bitmasks(&batch);
            total += start.elapsed();
            assert!(masks.is_some() && failures.is_empty());
        }
        println!(
            "split={split}: {:.0} us per walk",
            total.as_secs_f64() * 1e6 / 50.0
        );
    }
}

/// An enforcing entry on a fork-less backend must be an `Err` (its window
/// cannot be masked and must not launch), while a suspended entry stays
/// legitimately all-allowed: a mid-window flip is truncated at commit.
#[test]
fn unforkable_backend_fails_closed_only_while_enforcing() {
    let mut runtime = GrammarRuntime::new(Arc::new(ForklessBackend(TokenSeqBackend::new(
        VocabSize(512),
    ))));
    let mut constraint = GrammarConstraint {
        forkable: false,
        ..constraint_of(runtime.admit(&token_seq_spec(&DRAFTS)).expect("admits"))
    };
    let drafts: Vec<i64> = DRAFTS.iter().map(|&t| i64::from(t)).collect();
    assert!(
        walk_masks(&mut constraint, &drafts).is_err(),
        "an unmaskable enforcing window must fail closed"
    );

    constraint.state = GateState::Suspended;
    let masks =
        walk_masks(&mut constraint, &drafts).expect("a suspended entry is legitimately unmasked");
    assert!(masks.iter().all(Option::is_none));
}

/// A grammar accepting mid-window cuts the masks at that position, and
/// [`spec_completion_boundary`] reads the cut back only for a window that
/// reached it.
#[test]
fn a_mid_window_completion_truncates_the_spec_masks_and_drops_the_bonus() {
    // Two accepted drafts, so the fork is accepting at position 2.
    let mut constraint = seq_constraint(&[DRAFTS[0], DRAFTS[1]]);
    let drafts: Vec<i64> = [DRAFTS[0], DRAFTS[1], DRAFTS[2]]
        .iter()
        .map(|&t| i64::from(t))
        .collect();
    let masks = walk_masks(&mut constraint, &drafts).expect("walks the drafts");
    assert_eq!(
        masks.len(),
        3,
        "the window is cut at the completing position; the bonus slot is absent"
    );
    assert!(masks[0].is_some(), "position 0 carries a real mask");
    assert!(masks[1].is_some(), "position 1 carries a real mask");
    assert!(
        masks[2].as_ref().is_some_and(std::vec::Vec::is_empty),
        "the completing position carries a fail-closed mask"
    );

    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(1));
    batch.spec_bitmasks = Some(vec![masks.clone()]);
    assert_eq!(
        super::spec_completion_boundary(batch.spec_bitmasks.as_ref(), 0, 3),
        Some(2),
        "a window reaching the completing position truncates to it"
    );
    assert_eq!(
        super::spec_completion_boundary(batch.spec_bitmasks.as_ref(), 0, 2),
        None,
        "a window that stopped before completing keeps its bonus"
    );
}

#[test]
fn advance_drops_a_bonus_at_the_grammar_completion_boundary() {
    let mut sched = make_sched(spec_config(3));
    let id = RequestId(1);
    let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(id));
    let tracker = Arc::new(engine_telemetry::timing::RequestTracker::new());
    sched.enqueue(Request {
        stream: Some(Arc::clone(&stream)),
        tracker: Some(Arc::clone(&tracker)),
        ..make_req(id.0, &[1, 2, 3])
    });
    advance_to_decode(&mut sched, id.0);
    assert_eq!(stream.drain_all(), vec![99]);
    sched
        .requests
        .get_mut(id)
        .map(|req| req.grammar = Some("test".into()))
        .expect("active request");
    sched
        .grammar_constraints
        .insert(id, seq_constraint(&[DRAFTS[0], DRAFTS[1]]));

    let drafts: SmallVec<[i64; 4]> = DRAFTS.iter().map(|&t| i64::from(t)).collect();
    let mut mask_constraint = seq_constraint(&[DRAFTS[0], DRAFTS[1]]);
    let masks = walk_masks(&mut mask_constraint, &drafts).expect("walks the draft trajectory");
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(id.0));
    batch
        .set_spec_draft_tokens(smallvec![drafts], 3)
        .expect("draft shape");
    batch.spec_bitmasks = Some(vec![masks]);
    let result = ExecutionResult {
        sampled_tokens: smallvec![smallvec![
            SampledToken::new(i64::from(DRAFTS[0])),
            SampledToken::new(i64::from(DRAFTS[1])),
            SampledToken::new(i64::from(DRAFTS[2])),
        ]],
        batch,
        ..Default::default()
    };

    sched.advance(&spec_result(&sched, result.clone()));

    assert_eq!(
        stream.drain_all(),
        vec![i64::from(DRAFTS[0]), i64::from(DRAFTS[1])]
    );
    assert!(stream.is_done());
    assert_eq!(stream.error(), None);
    assert_eq!(
        tracker.finish_reason(),
        Some(engine_telemetry::metrics::RequestFinishReason::Stop)
    );
    assert_eq!(sched.active_request_count(), 0);
    assert!(!sched.grammar_constraints.contains_key(&id));
}

#[test]
fn a_grammar_the_mask_pass_completes_finishes_with_stop() {
    use formatspec_xgrammar::test_util::STOP;

    let mut sched = make_sched(spec_config(3));
    let id = RequestId(1);
    let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(id));
    let tracker = Arc::new(engine_telemetry::timing::RequestTracker::new());
    sched.enqueue(Request {
        stream: Some(Arc::clone(&stream)),
        tracker: Some(Arc::clone(&tracker)),
        ..make_req(id.0, &[1, 2, 3])
    });
    advance_to_decode(&mut sched, id.0);
    sched
        .requests
        .get_mut(id)
        .map(|req| req.grammar = Some("test".into()))
        .expect("active request");
    let mut consumed = tool_call_tokens();
    consumed.push(STOP);
    sched
        .grammar_constraints
        .insert(id, structural_eos_tool_frame(&consumed));

    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(id.0));
    sched.apply_grammar_masks(&mut batch, &[id]);

    assert!(batch.sequences.is_empty());
    assert!(stream.is_done());
    assert_eq!(stream.error(), None);
    assert_eq!(
        tracker.finish_reason(),
        Some(engine_telemetry::metrics::RequestFinishReason::Stop)
    );
}

#[test]
fn advance_keeps_the_bonus_at_a_grammar_completion_under_ignore_eos() {
    let mut sched = make_sched(spec_config(3));
    let id = RequestId(1);
    let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(id));
    sched.enqueue(Request {
        stream: Some(Arc::clone(&stream)),
        ignore_eos: true,
        ..make_req(id.0, &[1, 2, 3])
    });
    advance_to_decode(&mut sched, id.0);
    assert_eq!(stream.drain_all(), vec![99]);
    sched
        .requests
        .get_mut(id)
        .map(|req| req.grammar = Some("test".into()))
        .expect("active request");
    let constraint = || GrammarConstraint {
        ignore_eos: true,
        ..seq_constraint(&[DRAFTS[0], DRAFTS[1]])
    };
    sched.grammar_constraints.insert(id, constraint());

    let drafts: SmallVec<[i64; 4]> = DRAFTS.iter().map(|&t| i64::from(t)).collect();
    let masks = walk_masks(&mut constraint(), &drafts).expect("walks the draft trajectory");
    assert!(
        masks.iter().flatten().all(|m| !m.is_empty()),
        "no zero-length mask closes the window of a row that outlives its grammar"
    );
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(id.0));
    batch
        .set_spec_draft_tokens(smallvec![drafts], 3)
        .expect("draft shape");
    batch.spec_bitmasks = Some(vec![masks]);
    let result = ExecutionResult {
        sampled_tokens: smallvec![smallvec![
            SampledToken::new(i64::from(DRAFTS[0])),
            SampledToken::new(i64::from(DRAFTS[1])),
            SampledToken::new(i64::from(DRAFTS[2])),
        ]],
        batch,
        ..Default::default()
    };

    sched.advance(&spec_result(&sched, result));

    assert_eq!(
        stream.drain_all(),
        DRAFTS.iter().map(|&t| i64::from(t)).collect::<Vec<_>>()
    );
    assert_eq!(stream.error(), None);
    assert!(!stream.is_done());
    assert_eq!(sched.active_request_count(), 1);
    assert!(!sched.grammar_constraints.contains_key(&id));
}

/// A grammar that completes under `ignore_eos` is released, not ended: the
/// window's later tokens were drawn free, so they stream and the request
/// runs on to `max_new_tokens`.
#[test]
fn advance_releases_a_grammar_that_completes_under_ignore_eos() {
    const STOP_TOKEN: u32 = b'e' as u32;
    let grammar = [DRAFTS[0], DRAFTS[1], STOP_TOKEN];
    let mut sched = make_sched(spec_config(3));
    let id = RequestId(1);
    let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(id));
    sched.enqueue(Request {
        stream: Some(Arc::clone(&stream)),
        ignore_eos: true,
        eos_token_ids: smallvec![i64::from(STOP_TOKEN)],
        ..make_req(id.0, &[1, 2, 3])
    });
    advance_to_decode(&mut sched, id.0);
    assert_eq!(stream.drain_all(), vec![99]);
    sched
        .requests
        .get_mut(id)
        .map(|req| req.grammar = Some("test".into()))
        .expect("active request");
    sched.grammar_constraints.insert(
        id,
        GrammarConstraint {
            ignore_eos: true,
            ..seq_constraint(&grammar)
        },
    );

    // The third draft diverges from the stop, so no mask marks the
    // completion and the window's tail is the host walk's to catch.
    let drafts: SmallVec<[i64; 4]> = DRAFTS.iter().map(|&t| i64::from(t)).collect();
    let mut mask_constraint = seq_constraint(&grammar);
    let masks = walk_masks(&mut mask_constraint, &drafts).expect("walks the draft trajectory");
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(id.0));
    batch
        .set_spec_draft_tokens(smallvec![drafts], 3)
        .expect("draft shape");
    batch.spec_bitmasks = Some(vec![masks]);
    let result = ExecutionResult {
        sampled_tokens: smallvec![smallvec![
            SampledToken::new(i64::from(DRAFTS[0])),
            SampledToken::new(i64::from(DRAFTS[1])),
            SampledToken::new(i64::from(STOP_TOKEN)),
            SampledToken::new(i64::from(NEVER_DRAFTED)),
        ]],
        batch,
        ..Default::default()
    };

    sched.advance(&spec_result(&sched, result));

    assert_eq!(
        stream.drain_all(),
        vec![
            i64::from(DRAFTS[0]),
            i64::from(DRAFTS[1]),
            i64::from(STOP_TOKEN),
            i64::from(NEVER_DRAFTED),
        ],
        "the stop streams under ignore_eos and so does the free tail after it"
    );
    assert_eq!(stream.error(), None);
    assert!(!stream.is_done(), "ignore_eos keeps the request generating");
    assert_eq!(sched.active_request_count(), 1);
    assert!(!sched.grammar_constraints.contains_key(&id));
    assert_eq!(
        sched.requests.get(id).map(|req| req.grammar.clone()),
        Some(None),
        "a cleared grammar keeps decode from rebuilding the constraint"
    );
}

/// The bonus at a grammar completion comes from a fully masked row, whose
/// sampled draw spans the whole logit width, so it can land in the `lm_head`
/// padding tail. It is discarded unstreamed, so it must not fail the
/// vocabulary check that guards streamed ids.
#[test]
fn a_padding_bonus_at_the_grammar_completion_boundary_is_dropped_not_fatal() {
    let mut sched = make_sched(spec_config(3));
    sched.decoder.sampleable_vocab = 200;
    let padding_id = i64::try_from(model().vocab_size - 1).expect("fits i64");
    let id = RequestId(1);
    let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(id));
    sched.enqueue(Request {
        stream: Some(Arc::clone(&stream)),
        ..make_req(id.0, &[1, 2, 3])
    });
    advance_to_decode(&mut sched, id.0);
    assert_eq!(stream.drain_all(), vec![99]);
    sched
        .requests
        .get_mut(id)
        .map(|req| req.grammar = Some("test".into()))
        .expect("active request");
    sched
        .grammar_constraints
        .insert(id, seq_constraint(&[DRAFTS[0], DRAFTS[1]]));

    let drafts: SmallVec<[i64; 4]> = DRAFTS.iter().map(|&t| i64::from(t)).collect();
    let mut mask_constraint = seq_constraint(&[DRAFTS[0], DRAFTS[1]]);
    let masks = walk_masks(&mut mask_constraint, &drafts).expect("walks the draft trajectory");
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(id.0));
    batch
        .set_spec_draft_tokens(smallvec![drafts], 3)
        .expect("draft shape");
    batch.spec_bitmasks = Some(vec![masks]);
    let result = ExecutionResult {
        sampled_tokens: smallvec![smallvec![
            SampledToken::new(i64::from(DRAFTS[0])),
            SampledToken::new(i64::from(DRAFTS[1])),
            SampledToken::new(padding_id),
        ]],
        batch,
        ..Default::default()
    };

    sched.advance(&spec_result(&sched, result.clone()));

    assert_eq!(
        stream.drain_all(),
        vec![i64::from(DRAFTS[0]), i64::from(DRAFTS[1])]
    );
    assert!(stream.is_done());
    assert_eq!(stream.error(), None);
    assert_eq!(sched.active_request_count(), 0);
}

type FillThreads = Arc<Mutex<Vec<std::thread::ThreadId>>>;

/// Backend whose matchers record the thread each `fill_mask` ran
/// on, so a test can tell a fanned-out mask pass from an inline one.
struct SpyBackend<B>(B, FillThreads);
struct SpyMatcher(Box<dyn formatspec_engine::Matcher>, FillThreads);

impl<B: formatspec_engine::GrammarBackend> formatspec_engine::GrammarBackend for SpyBackend<B> {
    fn compile(
        &self,
        payload: &formatspec_engine::GrammarPayload,
    ) -> Result<Box<dyn formatspec_engine::Matcher>, formatspec_engine::GrammarError> {
        Ok(Box::new(SpyMatcher(
            self.0.compile(payload)?,
            Arc::clone(&self.1),
        )))
    }

    fn allocate_mask(&self) -> formatspec_engine::TokenMask {
        self.0.allocate_mask()
    }
}

impl formatspec_engine::Matcher for SpyMatcher {
    fn fill_mask(
        &mut self,
        mask: &mut formatspec_engine::TokenMask,
    ) -> formatspec_engine::MatcherStatus {
        self.1
            .lock()
            .expect("spy")
            .push(std::thread::current().id());
        self.0.fill_mask(mask)
    }

    fn accept_token(
        &mut self,
        token: TokenId,
    ) -> Result<formatspec_engine::Accepted, formatspec_engine::GrammarError> {
        self.0.accept_token(token)
    }

    fn rollback(
        &mut self,
        n: usize,
    ) -> Result<formatspec_engine::MatcherStatus, formatspec_engine::GrammarError> {
        self.0.rollback(n)
    }

    fn is_complete_without_stop_token(&mut self) -> Result<bool, formatspec_engine::GrammarError> {
        self.0.is_complete_without_stop_token()
    }

    fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize {
        self.0.accepted_prefix_len(tokens)
    }

    fn fork(&mut self) -> Option<Box<dyn formatspec_engine::Matcher>> {
        Some(Box::new(SpyMatcher(self.0.fork()?, Arc::clone(&self.1))))
    }
}

#[test]
fn ignore_eos_commits_leave_completion_to_the_required_mask_pass() {
    let seen: FillThreads = Arc::new(Mutex::new(Vec::new()));
    let mut runtime = GrammarRuntime::new(Arc::new(SpyBackend(
        TokenSeqBackend::new(VocabSize(512)),
        Arc::clone(&seen),
    )));
    let mut sched = make_sched(Config::default());
    let id = RequestId(1);
    sched.grammar_constraints.insert(
        id,
        GrammarConstraint {
            ignore_eos: true,
            ..constraint_of(runtime.admit(&token_seq_spec(&DRAFTS)).expect("admits"))
        },
    );
    for &token in &DRAFTS[..2] {
        assert!(sched.advance_grammar_state(id, i64::from(token)).is_none());
        assert_eq!(seen.lock().expect("spy").len(), 0);
    }
    assert!(
        sched
            .advance_grammar_state(id, i64::from(DRAFTS[2]))
            .is_none()
    );
    assert_eq!(seen.lock().expect("spy").len(), 0);
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(id.0));
    sched.apply_grammar_masks(&mut batch, &[id]);
    assert_eq!(seen.lock().expect("spy").len(), 1);
    assert!(batch.sequences[0].token_mask.is_none());
    assert!(!sched.grammar_constraints.contains_key(&id));
}

#[test]
fn ignore_eos_complete_roots_need_no_extra_fills_for_legal_continuations() {
    use formatspec_xgrammar::test_util::{STOP, byte_vocab, token_of};

    let seen: FillThreads = Arc::new(Mutex::new(Vec::new()));
    let mut runtime = GrammarRuntime::new(Arc::new(SpyBackend(
        formatspec_xgrammar::XgrammarBackend::try_new(&byte_vocab()).expect("backend"),
        Arc::clone(&seen),
    )));
    let payload = formatspec_engine::GrammarPayload::Xgrammar {
        schema_version: formatspec_engine::XGRAMMAR_SCHEMA_VERSION,
        tag: formatspec_engine::StructuralTag::from_value(&serde_json::json!({
            "type": "structural_tag",
            "format": {"type": "regex", "pattern": "a *"},
        })),
        gate: Gate::default(),
    };
    let mut sched = make_sched(Config::default());
    let id = RequestId(1);
    sched.grammar_constraints.insert(
        id,
        GrammarConstraint {
            ignore_eos: true,
            ..constraint_of(runtime.admit(&payload).expect("admits"))
        },
    );

    for token in std::iter::once(token_of(b'a')).chain(std::iter::repeat_n(token_of(b' '), 8)) {
        assert!(
            sched
                .advance_grammar_state(id, i64::from(token.get()))
                .is_none()
        );
        let constraint = sched
            .grammar_constraints
            .get_mut(&id)
            .expect("still enforcing");
        assert_eq!(
            constraint.session.is_complete_without_stop_token(),
            Ok(true)
        );
        assert_eq!(seen.lock().expect("spy").len(), 0);
    }
    assert!(
        sched
            .advance_grammar_state(id, i64::from(token_of(b'z').get()))
            .is_some()
    );
    assert!(
        sched.grammar_constraints.contains_key(&id),
        "legal continuations still exist"
    );
    assert!(
        sched
            .advance_grammar_state(id, i64::from(STOP.get()))
            .is_none()
    );
    assert!(
        sched
            .advance_grammar_state(id, i64::from(token_of(b'z').get()))
            .is_none()
    );
    assert!(!sched.grammar_constraints.contains_key(&id));
}

/// A real non-immediate gate — what `initial_gate_state` requires to return
/// `Suspended` at all. `trigger` decides whether the window flips: a token
/// the drafts carry ends the free phase mid-walk, one they do not never
/// fires.
fn suspended_gate(trigger: u32) -> Gate {
    Gate {
        suspend_until: Vec::new(),
        trigger: vec![TokenId(trigger)],
    }
}

/// `rows` spy-backed constraints on a scheduler with a real pool,
/// returning the threads the mask fills ran on.
/// Suspended rows carry `gate`; enforcing rows never consult it.
fn spec_mask_fill_threads(
    rows: u64,
    enforcing_rows: u64,
    k: usize,
    gate: &Gate,
) -> Vec<std::thread::ThreadId> {
    let mut sched = make_sched(spec_config(k));
    let seen: FillThreads = Arc::new(Mutex::new(Vec::new()));
    let backend = Arc::new(SpyBackend(
        TokenSeqBackend::new(VocabSize(512)),
        Arc::clone(&seen),
    ));
    let mut batch = ReadyBatch::default();
    for id in 1..=rows {
        let mut runtime =
            GrammarRuntime::new(Arc::clone(&backend) as Arc<dyn formatspec_engine::GrammarBackend>);
        let session = runtime
            .admit(&token_seq_spec(&[
                DRAFTS[0], DRAFTS[1], DRAFTS[2], DRAFTS[0],
            ]))
            .expect("admits");
        sched.grammar_constraints.insert(
            RequestId(id),
            GrammarConstraint {
                state: if id <= enforcing_rows {
                    GateState::Enforcing
                } else {
                    GateState::Suspended
                },
                gate: gate.clone(),
                ..constraint_of(session)
            },
        );
        batch.sequences.push(decode_seq(id));
    }
    let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..rows)
        .map(|_| DRAFTS.iter().take(k).map(|&t| i64::from(t)).collect())
        .collect();
    batch.set_spec_draft_tokens(drafts, k).expect("draft shape");

    sched.grammar_mask_pool = Some(
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("build test pool"),
    );
    let (masks, failures) = sched.compute_spec_bitmasks(&batch);
    assert!(
        masks.is_some() && failures.is_empty(),
        "the fixture must mask cleanly"
    );
    let seen = seen.lock().expect("spy").clone();
    assert!(!seen.is_empty(), "the fixture must actually fill masks");
    seen
}

/// From two grammar rows on, the mask walk fans out to the pool — with
/// the calling thread taking one row itself (`in_place_scope`), so the
/// fill threads span the caller and the pool. Gating on anything coarser
/// leaves that work inline on the scheduler thread, which is serial with
/// TPOT.
#[test]
fn spec_masks_fan_out_from_two_grammar_rows_with_the_caller_participating() {
    let threads = spec_mask_fill_threads(2, 2, 3, &suspended_gate(NEVER_DRAFTED));
    let current = std::thread::current().id();
    assert!(
        threads.contains(&current),
        "the calling thread must run one of the two rows itself"
    );
    assert!(
        threads.iter().any(|t| *t != current),
        "two rows must reach the pool, not run inline"
    );
}

/// A single grammar row stays inline: the pool would only add a wake-up to
/// a batch whose walk is one row's work.
#[test]
fn a_single_grammar_row_computes_inline() {
    let threads = spec_mask_fill_threads(1, 1, 3, &suspended_gate(NEVER_DRAFTED));
    assert!(
        threads.iter().all(|t| *t == std::thread::current().id()),
        "one row must not wake the pool"
    );
}

/// A suspended row is only free while its gate stays shut. The mask walk
/// drives the gate FSM inside the window, so a trigger the drafts carry
/// flips the row to enforcing at position 0 and it fills every position
/// after — work an enforcing-only count would score as zero. Suspended
/// rows therefore count as work items, and a suspended-only batch still
/// fans out.
#[test]
fn a_gate_that_flips_mid_window_still_counts_and_fans_out() {
    // 104 suspended rows, each triggering on its first draft: the flip
    // fills every position after it.
    let threads = spec_mask_fill_threads(104, 0, 3, &suspended_gate(DRAFTS[0]));
    assert!(
        threads.iter().any(|t| *t != std::thread::current().id()),
        "suspended rows that flip mid-window must reach the pool"
    );
}

/// An enforcing row whose backend cannot fork: `compute_spec_masks_for`
/// fails it closed at position 0. The counterpart to
/// [`dead_state_constraint`], whose matcher is *accepting* and so completes.
fn forkless_enforcing_constraint() -> GrammarConstraint {
    let mut runtime = GrammarRuntime::new(Arc::new(ForklessBackend(TokenSeqBackend::new(
        VocabSize(512),
    ))));
    GrammarConstraint {
        forkable: false,
        ..constraint_of(runtime.admit(&token_seq_spec(&DRAFTS)).expect("admits"))
    }
}

fn dead_state_constraint() -> GrammarConstraint {
    let mut constraint = seq_constraint(&[DRAFTS[0]]);
    assert_eq!(
        constraint.session.try_consume_tokens(&[TokenId(DRAFTS[0])]),
        1
    );
    constraint
}

fn decode_seq(id: u64) -> SequenceInfo {
    SequenceInfo {
        id: RequestId(id),
        active_tokens: smallvec![7_i64],
        cached_token_count: 0,
        page_ids: SmallVec::new(),
        is_prefilling: false,
        token_mask: None,
        images: SmallVec::new(),
        ..Default::default()
    }
}

/// `spec_eligibility` must report the SAME verdict `spec_decode_eligible`
/// acts on, and name the actual blocking condition. Both matter in
/// production: the label drives `max.spec_decode.eligibility_count`, which
/// is the only signal that attributes a low spec-engagement rate to a
/// cause. A label that drifted from the decision would send an
/// investigation at the wrong subsystem.
#[test]
fn spec_eligibility_reports_the_condition_that_actually_blocked_spec() {
    let mut sched = make_sched(spec_config(3));

    // Baseline: an all-greedy multi-row decode batch is eligible, and the
    // bool and the label agree.
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(1));
    batch.sequences.push(decode_seq(2));
    assert_eq!(sched.spec_eligibility(&batch), super::SPEC_ELIGIBLE);
    assert!(sched.spec_decode_eligible(&batch));

    // A prefill row is attributed to `not_decode`.
    let mut prefill = ReadyBatch::default();
    let mut p = decode_seq(4);
    p.is_prefilling = true;
    prefill.sequences.push(p);
    assert_eq!(sched.spec_eligibility(&prefill), "not_decode");

    // Empty batch.
    assert_eq!(
        sched.spec_eligibility(&ReadyBatch::default()),
        "empty_batch"
    );

    // Spec off dominates every other condition.
    let mut off = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    assert_eq!(off.spec_eligibility(&batch), "spec_disabled");
    assert!(!off.spec_decode_eligible(&batch));
    let _ = &mut sched;
    let _ = &mut off;
}

/// A mixed batch verifies only with the capability and no grammar or image row (under overlap
/// scheduling too); prefill-only never does. Without it, the verdict and plan are unchanged.
#[test]
fn mixed_batch_verifies_only_with_the_mixed_verify_capability() {
    let mut sched = make_sched(spec_config(3));
    let mut mixed = ReadyBatch::default();
    mixed.sequences.push(decode_seq(1));
    let mut prompt = decode_seq(2);
    prompt.is_prefilling = true;
    prompt.active_tokens = smallvec![5_i64, 6, 7, 8];
    mixed.sequences.push(prompt);

    assert_eq!(sched.spec_eligibility(&mixed), "not_decode");
    assert_eq!(sched.plan_spec_step(&mixed), SpecStepPlan::Context);

    sched.spec_caps.mixed_verify = true;
    assert_eq!(sched.spec_eligibility(&mixed), super::SPEC_ELIGIBLE);
    assert_eq!(sched.plan_spec_step(&mixed), SpecStepPlan::Verify { k: 3 });

    let mut prefill = ReadyBatch::default();
    prefill.sequences.push(mixed.sequences[1].clone());
    assert_eq!(sched.spec_eligibility(&prefill), "not_decode");

    let mut image = mixed.clone();
    image.sequences[1].images = image_req(2, &[5, 6, 7, 8], 0..2, 1, 1).images;
    assert_eq!(sched.spec_eligibility(&image), "mixed_vision");

    // A suspended grammar still blocks: its row may start enforcing
    // inside the step.
    sched.grammar_constraints.insert(
        RequestId(1),
        GrammarConstraint {
            state: GateState::Suspended,
            ..enforcing()
        },
    );
    assert_eq!(sched.spec_eligibility(&mixed), "mixed_grammar");
    // An entry that masks a prompt row's sampled position takes grammar
    // rows, suspended or enforcing, on either side of the step.
    sched.spec_caps.mixed_verify_grammar = true;
    assert_eq!(sched.spec_eligibility(&mixed), super::SPEC_ELIGIBLE);
    sched.grammar_constraints.insert(RequestId(2), enforcing());
    assert_eq!(sched.spec_eligibility(&mixed), super::SPEC_ELIGIBLE);
    assert_eq!(sched.spec_eligibility(&image), "mixed_vision");
    sched.spec_caps.mixed_verify_grammar = false;
    assert_eq!(sched.spec_eligibility(&mixed), "mixed_grammar");
    sched.grammar_constraints.clear();

    // Under overlap a mixed batch still verifies, on the synchronous
    // path: it must not claim device-fed rows.
    sched.set_overlap_active(true);
    sched.set_step_overlap(StepOverlap::Off);
    assert_eq!(sched.plan_spec_step(&mixed), SpecStepPlan::Verify { k: 3 });
    assert!(!sched.feeds_rows_on_device(&mixed));
    assert!(sched.feeds_rows_on_device(&ReadyBatch {
        sequences: smallvec![decode_seq(1)],
        ..ReadyBatch::default()
    }));
}

fn spec_mef_manifest(tag: &str, per_row: bool, bitmask: bool) -> String {
    // nextest runs each test in its own process, so a tag alone is not
    // unique: another test can truncate the file while this one hashes it.
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "mach-sched-mef-{tag}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("model.mef");
    std::fs::write(&mef, tag.as_bytes()).expect("write mef");
    let path = mef.to_str().expect("utf8 temp path").to_owned();
    let hash = engine_core::mef_hash::mef_sha256(&path).expect("hash mef");
    std::fs::write(
        mef.with_extension("input-spec.json"),
        format!(
            r#"{{"mef_sha256": "{hash}", "acceptance_mode": "stochastic",
                     "per_row_sampling_acceptance": {per_row},
                     "bitmask_acceptance": {bitmask}}}"#
        ),
    )
    .expect("write sidecar");
    path
}

/// Pins what the predicate reads, including what it must not read as a
/// widened row.
#[test]
fn a_row_with_an_uncomputed_tail_keeps_its_batch_off_the_spec_path() {
    // An unforkable enforcing row: the grammar veto fires first if width
    // is read after.
    let mut sched = make_sched(spec_config_with_mef(3, "no-fork-wide", true));
    let mut constraint = enforcing();
    constraint.forkable = false;
    sched.grammar_constraints.insert(RequestId(1), constraint);
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(1));
    batch.sequences.push(decode_seq(2));
    assert_eq!(sched.spec_eligibility(&batch), "enforcing_grammar_no_fork");

    batch.sequences[0].active_tokens.push(8);
    assert_eq!(sched.spec_eligibility(&batch), "wide_decode");

    // A prefill row is wide by nature and must not be read as widened.
    batch.sequences[0].active_tokens.pop();
    batch.sequences[1].is_prefilling = true;
    batch.sequences[1].active_tokens.push(8);
    assert_eq!(sched.spec_eligibility(&batch), "enforcing_grammar_no_fork");
}

/// The masks come from forking each enforcing row's matcher, so a
/// fork-less backend keeps the veto even on a mask-honoring MEF.
#[test]
fn an_unforkable_enforcing_row_keeps_the_veto() {
    let mut sched = make_sched(spec_config_with_mef(3, "no-fork", true));
    sched.grammar_constraints.insert(RequestId(1), enforcing());
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(1));
    assert_eq!(sched.spec_eligibility(&batch), super::SPEC_ELIGIBLE);

    sched
        .grammar_constraints
        .get_mut(&RequestId(1))
        .expect("constraint inserted above")
        .forkable = false;
    assert_eq!(sched.spec_eligibility(&batch), "enforcing_grammar_no_fork");
}

/// On a mask-honoring MEF an enforcing row rides spec through
/// `construct_batch`: drafts + per-position bitmasks attached.
#[test]
fn a_masked_mef_lets_an_enforcing_decode_batch_speculate() {
    let mut sched = make_sched(spec_config_with_mef(3, "speculate", true));
    sched.grammar_constraints.insert(RequestId(1), enforcing());
    sched.enqueue(make_req(1, &[10, 11]));
    sched.enqueue(make_req(2, &[12, 13]));

    let b1 = sched.construct_batch().expect("prefill batch");
    assert!(b1.is_prefill());
    // Row 1 samples the grammar's first token; row 2 samples freely.
    sched.advance(&spec_result(
        &sched,
        run_result(b1, &[i64::from(DRAFTS[0]), 5]),
    ));

    let b2 = sched.construct_batch().expect("decode batch");
    assert_eq!(sched.spec_eligibility(&b2), super::SPEC_ELIGIBLE);
    assert!(
        b2.spec_draft_tokens.is_some(),
        "the enforcing batch keeps its spec draft carrier"
    );
    let bitmasks = b2.spec_bitmasks.as_ref().expect("grammar row present");
    assert!(
        bitmasks[0][0].is_some(),
        "the enforcing row carries an exact position-0 mask"
    );
    assert!(
        bitmasks[1].iter().all(Option::is_none),
        "the unconstrained row stays all-allowed"
    );
}

/// A row whose mask walk errs (here a `forkable` bit gone stale) is failed
/// and REMOVED before launch, and the survivors get rebuilt drafts and
/// bitmasks. Leaving it all-allowed would stream unmasked tokens that the
/// host backstop only hard-fails after delivery.
#[test]
fn a_row_whose_mask_walk_fails_is_removed_before_dispatch() {
    let mut sched = make_sched(spec_config_with_mef(3, "walk-fails", true));
    let mut runtime = GrammarRuntime::new(Arc::new(ForklessBackend(TokenSeqBackend::new(
        VocabSize(512),
    ))));
    let session = runtime
        .admit(&token_seq_spec(&[
            DRAFTS[0], DRAFTS[1], DRAFTS[2], DRAFTS[0],
        ]))
        .expect("admits");
    sched.grammar_constraints.insert(
        RequestId(1),
        GrammarConstraint {
            // Deliberately stale: a fork that fails at walk time.
            forkable: true,
            ..constraint_of(session)
        },
    );
    sched.enqueue(make_req(1, &[10, 11]));
    sched.enqueue(make_req(2, &[12, 13]));

    let b1 = sched.construct_batch().expect("prefill batch");
    sched.advance(&spec_result(
        &sched,
        run_result(b1, &[i64::from(DRAFTS[0]), 5]),
    ));

    let b2 = sched.construct_batch().expect("decode batch");
    assert_eq!(
        b2.sequences.iter().map(|s| s.id).collect::<Vec<_>>(),
        vec![RequestId(2)],
        "the unmaskable row is failed and removed pre-dispatch"
    );
    assert!(
        b2.spec_bitmasks.is_none(),
        "no constrained row survives, so the executor takes the all-allowed path"
    );
    let drafts = b2.spec_draft_tokens.as_ref().expect("carrier rebuilt");
    assert_eq!(drafts.len(), 1, "the carrier matches the surviving batch");
}

#[test]
fn spec_bitmasks_parallel_matches_serial() {
    let mut sched = make_sched(spec_config(3));

    // Four grammar rows, with an unconstrained row interleaved at index 1,
    // a completed row at index 2 and a fail-closed row at index 3. Rows are
    // keyed by request id; the batch fixes their order.
    sched.grammar_constraints.insert(RequestId(1), enforcing());
    sched
        .grammar_constraints
        .insert(RequestId(3), dead_state_constraint());
    sched
        .grammar_constraints
        .insert(RequestId(4), forkless_enforcing_constraint());
    sched.grammar_constraints.insert(RequestId(5), enforcing());

    let mut batch = ReadyBatch::default();
    for id in [1_u64, 2, 3, 4, 5] {
        batch.sequences.push(decode_seq(id));
    }
    let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..5)
        .map(|_| DRAFTS.iter().map(|&t| i64::from(t)).collect())
        .collect();
    batch.set_spec_draft_tokens(drafts, 3).expect("draft shape");

    // `compute_spec_masks_for` forks its session, so the constraints are
    // unchanged between the serial and parallel calls.
    sched.grammar_mask_pool = None;
    let (serial, serial_failures) = sched.compute_spec_bitmasks(&batch);
    let serial = serial.expect("grammar rows present");

    sched.grammar_mask_pool = Some(
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("build test pool"),
    );
    let (parallel, parallel_failures) = sched.compute_spec_bitmasks(&batch);
    let parallel = parallel.expect("grammar rows present");

    assert_eq!(
        parallel, serial,
        "parallel scatter-by-index must be bit-for-bit identical to the serial fallback"
    );

    // Every row past the split line, as though its apply-pass fill this
    // tick was slow: the window fills spread across the pool instead.
    let epoch = sched.mask_epoch;
    for c in sched.grammar_constraints.values_mut() {
        c.fill_cost = Duration::MAX;
        c.fork_cost = Duration::ZERO;
        c.live_mask_epoch = epoch;
    }
    let (split, split_failures) = sched.compute_spec_bitmasks(&batch);
    assert_eq!(
        split.expect("grammar rows present"),
        serial,
        "split rows must produce the serial walk's masks"
    );
    assert_eq!(split_failures, serial_failures);

    // Shape: 5 rows. A live / unconstrained / fail-closed row carries the
    // full k+1 = 4 positions; a completed row cuts the window at the
    // completing position, so its masks end there and the bonus slot is
    // absent (see `compute_spec_masks_for`'s `Complete` arm).
    assert_eq!(parallel.len(), 5, "one row per sequence");
    for (i, r) in parallel.iter().enumerate() {
        let expected = if i == 2 { 1 } else { 4 };
        assert_eq!(
            r.len(),
            expected,
            "row {i}: completed row 2 is shortened to the completing position; \
                 the rest keep k+1 = 4"
        );
    }

    // Interleaved unconstrained row stays all-allowed.
    assert!(
        parallel[1].iter().all(Option::is_none),
        "unconstrained row 1 is all-None"
    );
    // A fail-closed (unforkable enforcing) row carries the all-None
    // placeholder, so the failure list is the only thing that keeps it
    // undispatched. A completed grammar is not a failure: it stays out of
    // the list and instead carries a fail-closed mask at the completing
    // position (row 2 below), so the host commit walk can drop the bonus.
    for failures in [&serial_failures, &parallel_failures] {
        assert_eq!(failures.len(), 1, "exactly the fail-closed row fails");
        assert_eq!(failures[0].0, RequestId(4));
    }
    assert!(
        parallel[2].len() == 1 && parallel[2][0].as_ref().is_some_and(std::vec::Vec::is_empty),
        "completed row 2 is cut at the completing position with a fail-closed \
             mask there (no bonus slot)"
    );
    assert!(
        parallel[3].iter().all(Option::is_none),
        "fail-closed row 3 keeps the all-None placeholder"
    );
    // A live enforcing row carries a real position-0 mask.
    assert!(
        parallel[0][0].is_some(),
        "enforcing row 0 has a position-0 mask"
    );

    // No-grammar gate: a batch with zero constrained rows takes the
    // all-allowed fast path (None), so the executor skips the spec bitmask.
    let mut plain = ReadyBatch::default();
    plain.sequences.push(decode_seq(99));
    assert!(
        sched.compute_spec_bitmasks(&plain).0.is_none(),
        "no constrained row → None (all-allowed fast path)"
    );
}

/// Both mask passes leave a constraint-free batch alone, which is what lets
/// them return before building anything sized by the batch.
#[test]
fn a_batch_with_no_constraint_is_not_touched_by_either_mask_pass() {
    let mut sched = make_sched(spec_config(3));
    let ids: Vec<RequestId> = [1_u64, 2, 3].map(RequestId).into();
    let mut batch = ReadyBatch::default();
    for id in [1_u64, 2, 3] {
        batch.sequences.push(decode_seq(id));
    }
    let before = batch.clone();

    sched.apply_grammar_masks(&mut batch, &ids);

    assert!(sched.grammar_constraints.is_empty());
    assert_eq!(batch.sequences.len(), before.sequences.len());
    assert!(
        batch.sequences.iter().all(|s| s.token_mask.is_none()),
        "an unconstrained row samples freely; a mask here would constrain it"
    );
    assert!(
        sched.compute_spec_bitmasks(&batch).0.is_none(),
        "no constraint means the executor's all-allowed fast path"
    );
}

/// The fan-out `apply_grammar_masks` takes from two enforcing rows on must
/// write exactly the masks inline compute writes. Masking the same batch twice is
/// sound because `fill` only writes the mask; the matcher advances on
/// `advance_grammar_state`, not here.
#[test]
fn grammar_masks_fanned_out_match_inline() {
    let mut sched = make_sched(spec_config(3));
    // An unconstrained row at index 1, so the comparison also covers rows
    // the pass must leave alone.
    for id in [1_u64, 3, 4, 5] {
        sched.grammar_constraints.insert(RequestId(id), enforcing());
    }
    let ids: Vec<RequestId> = [1_u64, 2, 3, 4, 5].map(RequestId).into();
    let mut batch = ReadyBatch::default();
    for id in [1_u64, 2, 3, 4, 5] {
        batch.sequences.push(decode_seq(id));
    }

    sched.grammar_mask_pool = None;
    let mut inline = batch.clone();
    sched.apply_grammar_masks(&mut inline, &ids);

    sched.grammar_mask_pool = Some(
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("build test pool"),
    );
    let mut fanned = batch;
    sched.apply_grammar_masks(&mut fanned, &ids);

    let masks = |b: &ReadyBatch| -> Vec<(RequestId, Option<Vec<u32>>)> {
        b.sequences
            .iter()
            .map(|s| (s.id, s.token_mask.clone()))
            .collect()
    };
    assert!(
        inline.sequences.iter().any(|s| s.token_mask.is_some()),
        "the fixture must actually mask something for the comparison to mean anything"
    );
    assert_eq!(
        masks(&fanned),
        masks(&inline),
        "the fan-out must scatter each mask onto the row inline compute wrote it to"
    );
}

/// The apply pass's words, cached for the spec walk, must BE the walk's
/// position 0: the walk seeds from them, and a second walk that falls back
/// to the fork fill (the cache is single-use) must produce the same bytes.
#[test]
fn a_seeded_spec_walk_matches_the_fork_refill_byte_for_byte() {
    let mut sched = make_sched(spec_config(3));
    sched.grammar_constraints.insert(RequestId(1), enforcing());
    let ids = [RequestId(1)];
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(1));
    batch
        .set_spec_draft_tokens(smallvec![smallvec![7, 7, 7]], 3)
        .expect("draft shape");

    // The two passes run in this order inside `construct_batch`.
    sched.apply_grammar_masks(&mut batch, &ids);
    let stamped = sched
        .grammar_constraints
        .get(&RequestId(1))
        .and_then(|c| c.live_mask.clone())
        .expect("the apply pass stamps its words for the spec walk");
    assert_eq!(
        batch.sequences[0].token_mask,
        Some(stamped),
        "the stamp is exactly the mask this tick's apply pass installed"
    );

    let (seeded, seeded_failures) = sched.compute_spec_bitmasks(&batch);
    assert!(seeded_failures.is_empty(), "{seeded_failures:?}");
    // The walk consumed the stamp, so this is the cold fallback path.
    let (cold, cold_failures) = sched.compute_spec_bitmasks(&batch);
    assert!(cold_failures.is_empty(), "{cold_failures:?}");
    assert_eq!(
        cold, seeded,
        "position 0 seeded from the apply pass must equal the fork refill"
    );
}

/// A stamp from an older tick must never be reused: the epoch check drops
/// it, and the walk fills position 0 from the fork.
#[test]
fn a_stale_live_mask_stamp_is_not_reused_by_the_spec_walk() {
    let mut sched = make_sched(spec_config(3));
    sched.grammar_constraints.insert(RequestId(1), enforcing());
    let ids = [RequestId(1)];
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(1));
    batch
        .set_spec_draft_tokens(smallvec![smallvec![7, 7, 7]], 3)
        .expect("draft shape");

    sched.apply_grammar_masks(&mut batch, &ids);
    let fresh = sched
        .grammar_constraints
        .get(&RequestId(1))
        .unwrap()
        .live_mask
        .clone()
        .expect("stamped");
    // Simulate a tick whose apply pass never stamped this row.
    let constraint = sched.grammar_constraints.get_mut(&RequestId(1)).unwrap();
    constraint.live_mask_epoch = constraint.live_mask_epoch.wrapping_sub(1);

    let (stale, failures) = sched.compute_spec_bitmasks(&batch);
    assert!(failures.is_empty(), "{failures:?}");
    let stale = stale.expect("the row is walked");
    let cold_walk = walk_masks(
        sched.grammar_constraints.get_mut(&RequestId(1)).unwrap(),
        &[7, 7, 7],
    )
    .expect("walks");
    assert_eq!(
        stale[0], cold_walk,
        "a stale stamp must be dropped, not treated as position 0"
    );
    // The unused words must not have been consumed either.
    assert_eq!(
        sched
            .grammar_constraints
            .get(&RequestId(1))
            .unwrap()
            .live_mask,
        Some(fresh)
    );
}

/// Byte-equality of the seeded position 0 across real xgrammar states: the
/// fill is the expensive pure function of state, and this pins that the
/// seed and the refill agree at every state a grammar row walks through.
#[test]
fn a_seeded_position0_is_byte_identical_over_xgrammar_states() {
    use formatspec_xgrammar::test_util::byte_vocab;
    use serde_json::json;

    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "kind": {"type": "string", "enum": ["aa", "bb", "cc"]},
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string"},
                        "n": {"type": "integer"},
                    },
                    "required": ["key", "n"],
                },
            },
        },
        "required": ["name", "kind", "items"],
    });
    let document = json!({
        "type": "structural_tag",
        "format": {
            "type": "json_schema",
            "json_schema": schema,
            "any_whitespace": false,
            "separators": [",", ":"],
        },
    });
    let payload = formatspec_engine::GrammarPayload::Xgrammar {
        schema_version: formatspec_engine::XGRAMMAR_SCHEMA_VERSION,
        tag: formatspec_engine::StructuralTag::from_value(&document),
        gate: Gate::default(),
    };
    let mut runtime = GrammarRuntime::new(std::sync::Arc::new(
        formatspec_xgrammar::XgrammarBackend::try_new(&byte_vocab())
            .expect("the vocab builds a backend"),
    ));
    let mut constraint = constraint_of(runtime.admit(&payload).expect("admits"));

    // One deterministic walk of the document: fill (as the apply pass
    // does), compare seeded vs cold walks, then commit one allowed token.
    for step in 0..96 {
        constraint.session.fill();
        if !constraint.session.mask().any_allowed() {
            break;
        }
        let words = constraint.session.mask().words().to_vec();
        let seeded =
            super::compute_spec_masks_for(&mut constraint, &[123, 34, 97], Some(words.clone()))
                .expect("the seeded walk succeeds")
                .masks;
        let cold = super::compute_spec_masks_for(&mut constraint, &[123, 34, 97], None)
            .expect("the cold walk succeeds")
            .masks;
        assert_eq!(
            seeded, cold,
            "step {step}: the seeded position 0 must be the fork refill's bytes"
        );

        // Commit an allowed token, salted to vary the trajectory.
        let mask_words = constraint.session.mask().words();
        let salt = step / 31;
        let mut committed = None;
        'outer: for off in 0..mask_words.len() {
            let w = (off + salt) % mask_words.len();
            for bit in 0..32_u32 {
                if (mask_words[w] >> bit) & 1 == 1 {
                    committed = Some(i64::from(u32::try_from(w).expect("word index") * 32 + bit));
                    break 'outer;
                }
            }
        }
        let Some(tok) = committed else { break };
        assert_eq!(
            constraint
                .session
                .try_consume_tokens(&[TokenId(u32::try_from(tok).unwrap())]),
            1,
            "a token the mask allows must be committable"
        );
    }
}

/// An enforcing row that reaches the end of construction with no mask is
/// failed, not dispatched: `None` means "unconstrained" to both samplers, so a
/// row the mask pass missed would sample freely under its grammar.
#[test]
fn an_enforcing_row_with_no_mask_is_failed_rather_than_dispatched() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let stream = Arc::new(AsyncTokenStream::new(RequestId(1)));
    let mut req = make_req(1, &[1, 2, 3]);
    req.stream = Some(Arc::clone(&stream));
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1);
    sched
        .grammar_constraints
        .insert(RequestId(1), seq_constraint(&[7, 5, 11]));

    // A row that never went through the mask pass.
    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(1));
    assert!(batch.sequences[0].token_mask.is_none());

    sched.fail_unmasked_enforcing_rows(&mut batch);

    assert!(batch.sequences.is_empty(), "the row must not be dispatched");
    assert!(
        matches!(
            stream.error(),
            Some(StreamError::GrammarEnforcementFailed(_))
        ),
        "and its client is told, rather than served unenforced output: {:?}",
        stream.error()
    );
}

/// A matcher in an accepting state that allows no further token has produced
/// a complete constrained output. That is a stop condition, not an
/// enforcement failure: it stops the request.
#[test]
fn an_accepting_dead_state_finishes_the_request_rather_than_failing_it() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let stream = Arc::new(AsyncTokenStream::new(RequestId(1)));
    let mut req = make_req(1, &[1, 2, 3]);
    req.stream = Some(Arc::clone(&stream));
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1);
    sched
        .grammar_constraints
        .insert(RequestId(1), dead_state_constraint());

    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(1));
    sched.apply_grammar_masks(&mut batch, &[RequestId(1)]);

    assert!(
        batch.sequences.is_empty(),
        "a completed row has no next token to sample, so it must leave the batch"
    );
    assert!(stream.is_done(), "the client's stream must be closed");
    assert_eq!(
        stream.error(),
        None,
        "a complete grammar is a clean finish, not an enforcement failure"
    );
    assert!(
        !sched.grammar_constraints.contains_key(&RequestId(1)),
        "the request's matcher must be released with the rest of its state"
    );
}

/// Under `ignore_eos` the same accepting dead state releases the grammar
/// instead: the row stays in the batch, unmasked, and keeps generating.
#[test]
fn an_accepting_dead_state_releases_the_grammar_under_ignore_eos() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    let stream = Arc::new(AsyncTokenStream::new(RequestId(1)));
    let mut req = make_req(1, &[1, 2, 3]);
    req.ignore_eos = true;
    req.stream = Some(Arc::clone(&stream));
    sched.enqueue(req);
    advance_to_decode(&mut sched, 1);
    sched
        .requests
        .get_mut(RequestId(1))
        .map(|req| req.grammar = Some("test".into()))
        .expect("active request");
    sched.grammar_constraints.insert(
        RequestId(1),
        GrammarConstraint {
            ignore_eos: true,
            ..dead_state_constraint()
        },
    );

    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(1));
    sched.apply_grammar_masks(&mut batch, &[RequestId(1)]);

    assert_eq!(batch.sequences.len(), 1, "the row keeps decoding");
    assert!(batch.sequences[0].token_mask.is_none(), "unmasked");
    assert!(!stream.is_done());
    assert_eq!(stream.error(), None);
    assert!(!sched.grammar_constraints.contains_key(&RequestId(1)));
    assert_eq!(
        sched.requests.get(RequestId(1)).map(|r| r.grammar.clone()),
        Some(None),
        "a cleared grammar keeps decode from rebuilding the constraint"
    );
}

/// The same pass must leave an unconstrained row alone — `None` is the
/// correct, common state for a row with no grammar at all.
#[test]
fn a_row_with_no_grammar_keeps_its_empty_mask() {
    let mut sched = make_sched(Config {
        max_batch_size: 8,
        max_seq_len: 256,
        ..Config::default()
    });
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    // One constrained request elsewhere, so the pass is not short-circuited
    // by an empty constraint map.
    sched
        .grammar_constraints
        .insert(RequestId(99), seq_constraint(&[7]));

    let mut batch = ReadyBatch::default();
    batch.sequences.push(decode_seq(1));
    sched.fail_unmasked_enforcing_rows(&mut batch);
    assert_eq!(batch.sequences.len(), 1);
}

// ---- KV-less diffusion admission -----------------------------------------
//
// Image generation rides the token lifecycle against the real
// `engine_kv::KvlessCache`: zero pages are ever claimed, so the KV
// arithmetic these tests pin (no chunking, no preemption, `Length`
// retirement) is the whole admission story.

// ---- Decode-growth KV reserve (DISTINF-<TBD>) ---------------------------
//
// A single static `kv_decode_reserve_ratio` was tried first and rejected:
// production gemma4 traffic's realized generated/requested ratio swings
// ~28x across hours of the day (0.005-0.14) and is anti-correlated with
// load, so no fixed value stays calibrated. The math tests below exercise
// `KvDecodeReserveConfig::reserve_tokens_for` at an explicit ratio (what
// the static design tested); the estimator tests exercise the dynamic
// EMA/AIMD/load-gate layer that replaced the fixed value.

// ---- Decode-reserve ratio estimator (replaces the static ratio above) ---

/// A context-only spec forward's result: one sampled token and eight next
/// drafts per row, and no verify.
fn context_spec_result(batch: ReadyBatch) -> ExecutionResult {
    assert!(
        batch.spec_draft_tokens.is_none(),
        "context-only forward verifies no drafts"
    );
    let size = batch.sequences.len();
    ExecutionResult {
        batch,
        sampled_tokens: (0..size)
            .map(|_| smallvec![SampledToken::new(99)])
            .collect(),
        request_errors: Vec::new(),
        spec_next_draft_tokens: Some(
            (0..size)
                .map(|row| {
                    (0_i64..8)
                        .map(|token| 100 + i64::try_from(row).unwrap() * 10 + token)
                        .collect()
                })
                .collect(),
        ),
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        step_timing: None,
    }
}

/// M3.1's `DSpark` graph is the only forward that writes the drafter's
/// context, so a chunked prompt runs every chunk through it; any other
/// model's fused graph still needs the whole prompt (DISTINF-173).
#[test]
fn minimax_m3_dspark_runs_every_prefill_chunk_through_the_spec_graph() {
    let mut cfg = spec_config(8);
    cfg.spec.algorithm = SpecAlgorithm::Dflash;
    cfg.enable_prefix_caching = false;
    let mut m = model();
    m.name = "modular/MiniMax-M3.1-preview-tp".to_owned();
    m.weight_adaptation = engine_core::WeightAdaptation::MiniMaxM3 {
        num_hidden_layers: 1,
    };
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 2,
        ..DefaultSchedulingConfig::default()
    });
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    let mut sched = new_sched(cfg, m, kv, Some(policy));
    sched.enqueue(make_req(1, &[1, 2, 3, 4, 5]));
    for chunk in 0..3 {
        let batch = sched.construct_batch().unwrap();
        assert!(batch.is_prefill());
        assert_eq!(batch.spec_plan, SpecStepPlan::Context, "chunk {chunk}");
        sched.advance(&context_spec_result(batch));
    }
}

#[test]
fn plan_table_reproduces_registered_drafter_decisions() {
    // The plan table follows the registered drafter, so M3.1's runs
    // under `dflash`, one of the names its drafter serves.
    let k = 7;
    for kind in 0..6 {
        let mut cfg = spec_config(k);
        cfg.spec.algorithm = SpecAlgorithm::Dflash;
        let mut m = model();
        m.name = "modular/MiniMax-M3.1-preview-tp".to_owned();
        let kv = Arc::new(FakeKV::new(64, m.page_size));
        let mut sched = new_sched(cfg, m, kv, None);
        let mut batch = ReadyBatch {
            sequences: smallvec![decode_seq(1)],
            ..Default::default()
        };
        match kind {
            1 | 2 => batch.sequences[0].is_prefilling = true,
            3 => batch.sequences.push(SequenceInfo {
                id: RequestId(2),
                active_tokens: smallvec![2, 3],
                is_prefilling: true,
                ..Default::default()
            }),
            4 => batch.sequences[0].active_tokens.push(2),
            5 => sched.force_spec_off_for_test(),
            _ => {}
        }
        if kind == 2 {
            batch.sequences[0].cached_token_count = 1;
        }
        let expected = if kind == 0 {
            SpecStepPlan::Verify { k }
        } else {
            SpecStepPlan::Context
        };
        assert_eq!(sched.plan_spec_step(&batch), expected, "case {kind}");
    }
}

fn spec_graph_scheduler_with_kv() -> (Scheduler, Arc<FakeKV>) {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let mut cfg = spec_config(7);
    cfg.spec.algorithm = SpecAlgorithm::Dflash;
    cfg.enable_prefix_caching = false;
    let tag = format!("m3-context-{}", NEXT.fetch_add(1, Ordering::Relaxed));
    cfg.spec.spec_mef_path = spec_mef_manifest(&tag, true, true);
    let _ = cfg.spec_mef_capabilities();
    let mut m = model();
    m.name = "modular/MiniMax-M3.1-preview-tp".to_owned();
    m.kv_cache_configs.push(
        engine_core::model_registry::spec_draft_kv_group(&m.name, SpecAlgorithm::Dflash).unwrap(),
    );
    // Execution semantics come from the registry, even without a weight adapter.
    let kv = Arc::new(FakeKV::new(64, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    (new_sched(cfg, m, Arc::clone(&kv), Some(policy)), kv)
}

fn spec_graph_scheduler() -> Scheduler {
    spec_graph_scheduler_with_kv().0
}

fn m3_spec_result(batch: ReadyBatch) -> ExecutionResult {
    let rows = batch.batch_size();
    ExecutionResult {
        batch,
        sampled_tokens: (0..rows)
            .map(|_| smallvec![SampledToken::new(99)])
            .collect(),
        request_errors: Vec::new(),
        spec_next_draft_tokens: Some(
            (0..rows)
                .map(|row| {
                    (0_i64..7)
                        .map(|token| 100 + i64::try_from(row).unwrap() * 10 + token)
                        .collect()
                })
                .collect(),
        ),
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        step_timing: None,
    }
}

#[test]
fn grammar_prefill_rides_context_with_position0_mask() {
    let mut sched = spec_graph_scheduler();
    sched.grammar_constraints.insert(RequestId(1), enforcing());
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[4, 5, 6]));
    let batch = sched.construct_batch().unwrap();
    assert_eq!(batch.spec_plan, SpecStepPlan::Context);
    let masks = batch.spec_bitmasks.as_ref().unwrap();
    assert_eq!(masks[0].len(), 1);
    assert_eq!(masks[0][0], batch.sequences[0].token_mask);
    assert!(masks[0][0].is_some());
    assert_eq!(masks[1], vec![None]);
    let mut result = m3_spec_result(batch);
    result.sampled_tokens[0] = smallvec![SampledToken::new(i64::from(DRAFTS[0]))];
    sched.advance(&result);
    assert!(
        sched
            .requests
            .state(RequestId(2))
            .is_some_and(|s| s.spec.is_some())
    );
    let next = sched.construct_batch().unwrap();
    assert_eq!(next.spec_plan, SpecStepPlan::Verify { k: 7 });
    assert_eq!(
        next.spec_draft_tokens.as_ref().unwrap()[1],
        result.spec_next_draft_tokens.as_ref().unwrap()[1]
    );
}

#[test]
fn unforkable_grammar_decode_turns_step_to_context() {
    let mut sched = spec_graph_scheduler();
    let mut runtime = GrammarRuntime::new(Arc::new(ForklessBackend(TokenSeqBackend::new(
        VocabSize(512),
    ))));
    let session = runtime.admit(&token_seq_spec(&[97, 98, 99, 100])).unwrap();
    let mut constraint = constraint_of(session);
    constraint.forkable = false;
    sched.grammar_constraints.insert(RequestId(1), constraint);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    let batch = sched.construct_batch().unwrap();
    let mut result = m3_spec_result(batch);
    result.sampled_tokens[0] = smallvec![SampledToken::new(97)];
    sched.advance(&result);
    let batch = sched.construct_batch().unwrap();
    assert_eq!(sched.spec_eligibility(&batch), "enforcing_grammar_no_fork");
    assert_eq!(batch.spec_plan, SpecStepPlan::Context);
    assert_eq!(
        batch.spec_bitmasks.as_ref().unwrap()[0],
        vec![batch.sequences[0].token_mask.clone()]
    );
    assert!(batch.spec_draft_tokens.is_none());
}

#[test]
fn mixed_batch_runs_context_then_decode_verifies() {
    let mut sched = spec_graph_scheduler();
    sched.enqueue(make_req(1, &[1, 2, 3]));
    let prefill = sched.construct_batch().unwrap();
    sched.advance(&m3_spec_result(prefill));
    sched.enqueue(make_req(2, &[4, 5, 6]));
    let mixed = sched.construct_batch().unwrap();
    assert_eq!(mixed.batch_type(), BatchType::Mixed);
    assert_eq!(mixed.spec_plan, SpecStepPlan::Context);
    let result = m3_spec_result(mixed);
    let expected: HashMap<_, _> = result
        .batch
        .sequences
        .iter()
        .enumerate()
        .map(|(row, seq)| {
            (
                seq.id,
                result.spec_next_draft_tokens.as_ref().unwrap()[row].clone(),
            )
        })
        .collect();
    sched.advance(&result);
    let decode = sched.construct_batch().unwrap();
    assert_eq!(decode.spec_plan, SpecStepPlan::Verify { k: 7 });
    assert_eq!(decode.batch_size(), expected.len());
    for (row, seq) in decode.sequences.iter().enumerate() {
        assert_eq!(
            decode.spec_draft_tokens.as_ref().unwrap()[row],
            expected[&seq.id]
        );
    }
}

#[test]
fn sampled_rows_ride_context_and_verify_on_per_row_export() {
    let mut sched = spec_graph_scheduler();
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(Request {
        sampling: SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.7,
            top_k: 10,
            top_p: 0.9,
            min_p: 0.0,
            seed: 11,
            thinking_temperature: None,
        },
        ..make_req(2, &[4, 5, 6])
    });
    let context = sched.construct_batch().unwrap();
    assert_eq!(context.spec_plan, SpecStepPlan::Context);
    sched.advance(&m3_spec_result(context));
    let verify = sched.construct_batch().unwrap();
    assert_eq!(verify.spec_plan, SpecStepPlan::Verify { k: 7 });
    sched.advance(&m3_spec_result(verify));
    sched.force_spec_off_for_test();
    let context = sched.construct_batch().unwrap();
    assert_eq!(context.spec_plan, SpecStepPlan::Context);
    let result = m3_spec_result(context);
    sched.advance(&result);
    assert_eq!(
        sched
            .requests
            .state(RequestId(2))
            .and_then(|s| s.spec.as_ref())
            .expect("spec state")
            .draft_tokens_to_verify,
        result.spec_next_draft_tokens.as_ref().unwrap()[1]
    );
}

#[test]
#[should_panic(expected = "admission let in a row the fused spec graph cannot serve")]
fn a_row_the_fused_graph_cannot_serve_is_an_admission_bug() {
    let mut sched = spec_graph_scheduler();
    sched.spec_caps.sampled_rows = false;
    let mut batch = ReadyBatch {
        sequences: smallvec![decode_seq(1)],
        ..Default::default()
    };
    batch.sequences[0].sampling.temperature = 0.7;
    sched.plan_spec_step(&batch);
}

/// Every spec forward proposes `k` next drafts for every row, so a
/// result short of them breaks the executor's contract; verifying what it
/// left would verify stale drafts.
#[test]
#[should_panic(expected = "draft rows for")]
fn a_short_next_draft_row_is_refused() {
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    let prefill = sched.construct_batch().expect("prefill");
    let mut result = spec_result(&sched, run_result(prefill, &[99]));
    result.spec_next_draft_tokens.as_mut().unwrap()[0].pop();
    sched.advance(&result);
}

#[test]
#[should_panic(expected = "every row's next drafts")]
fn a_spec_result_without_next_drafts_is_refused() {
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    let prefill = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(prefill, &[99]));
}

#[test]
#[should_panic(expected = "scores rows of")]
fn a_score_row_not_k_wide_is_refused() {
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    let prefill = sched.construct_batch().expect("prefill");
    let mut result = spec_result(&sched, run_result(prefill, &[99]));
    result.spec_next_draft_scores = Some(Box::new(smallvec![smallvec![0.25]]));
    sched.advance(&result);
}

#[test]
fn spec_plan_verifies_or_runs_a_context_step() {
    for case in 0..6 {
        let mut sched = spec_graph_scheduler();
        let mut batch = ReadyBatch {
            sequences: smallvec![decode_seq(1)],
            ..Default::default()
        };
        match case {
            1 => batch.sequences[0].is_prefilling = true,
            2 => batch.sequences[0].active_tokens.push(2),
            3 => sched.force_spec_off_for_test(),
            4 => {
                let mut constraint = enforcing();
                constraint.forkable = false;
                sched.grammar_constraints.insert(RequestId(1), constraint);
                batch.sequences[0].token_mask = Some(vec![1]);
            }
            5 => batch.sequences[0].sampling.temperature = 0.7,
            _ => {}
        }
        let expected = match case {
            0 | 5 => SpecStepPlan::Verify { k: 7 },
            _ => SpecStepPlan::Context,
        };
        assert_eq!(sched.plan_spec_step(&batch), expected, "case {case}");
    }
}

fn batch_ids(batch: &ReadyBatch) -> Vec<u64> {
    batch.sequences.iter().map(|seq| seq.id.0).collect()
}

fn prefill_ids(batch: &ReadyBatch) -> Vec<u64> {
    batch
        .sequences
        .iter()
        .filter(|seq| seq.is_prefilling)
        .map(|seq| seq.id.0)
        .collect()
}

/// Under shortest-first fill, a long prompt keeps progressing while short
/// prompts keep arriving: every prefill step gives it at least its head
/// share.
#[test]
fn shortest_first_keeps_a_long_prompt_progressing_under_short_arrivals() {
    let m = model();
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 1000,
        ring_prefill_width: 0,
        prefill_strategy: crate::PrefillStrategy::Sjf,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = new_sched(
        Config {
            max_batch_size: 64,
            max_seq_len: 16384,
            enable_prefix_caching: false,
            ..Config::default()
        },
        m,
        kv,
        Some(policy),
    );
    sched.enqueue(make_req(1, &vec![1; 5000]));
    let mut next_id = 2;
    let mut prefill_steps = 0;
    for _ in 0..40 {
        for _ in 0..3 {
            sched.enqueue(make_req(next_id, &vec![2; 400]));
            next_id += 1;
        }
        let batch = sched.construct_batch().expect("a step");
        match batch.sequences.iter().find(|seq| seq.id == RequestId(1)) {
            Some(long) => {
                assert!(
                    long.active_tokens.len() >= 250,
                    "prefill step {prefill_steps}: the long prompt kept its share"
                );
                prefill_steps += 1;
            }
            None => assert!(
                !batch.sequences.iter().any(|seq| seq.is_prefilling),
                "prefill step {prefill_steps} left the long prompt out"
            ),
        }
        let rows = batch.batch_size();
        sched.advance(&run_result(batch, &vec![7; rows]));
        if prefill_steps == 4 {
            break;
        }
    }
    assert_eq!(prefill_steps, 4, "four prefill steps ran");
}

/// A DP2 scheduler of `rows` seats and a `tokens`-token prefill budget.
fn dp_scheduler(rows: usize, tokens: usize) -> Scheduler {
    let mut m = model();
    m.data_parallel = 2;
    let kv = Arc::new(FakeKV::new(256, m.page_size));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: tokens,
        ring_prefill_width: 0,
        ..DefaultSchedulingConfig::default()
    });
    new_sched(
        Config {
            max_batch_size: rows,
            max_seq_len: 16384,
            enable_prefix_caching: false,
            ..Config::default()
        },
        m,
        kv,
        Some(policy),
    )
}

#[test]
fn dp_vision_prefill_scatters_each_replicas_images_to_its_own_rows() {
    let mut sched = dp_scheduler(4, 64);
    sched.enqueue(vision_req(1, 10, &[(3, 4)]));
    sched.enqueue(vision_req(2, 12, &[(2, 3), (8, 2)]));

    let batch = sched.construct_batch().expect("prefill batch");
    assert_eq!(sched.dp_replicas[&RequestId(1)], 0);
    assert_eq!(sched.dp_replicas[&RequestId(2)], 1);
    assert_eq!(batch.row_offsets.as_slice(), &[0, 10, 22]);
    let vision = batch.vision.as_ref().expect("vision prefill sets vision");
    // One packed batch across both replicas: each row's placeholders
    // shift by that row's offset, never by its replica.
    assert_eq!(vision.rows, 9);
    assert_eq!(
        vision.image_token_indices.as_slice(),
        &[3, 4, 5, 6, 12, 13, 14, 18, 19]
    );
    assert_eq!(Scheduler::seq_vision_rows(&batch.sequences[0]), 4);
    assert_eq!(Scheduler::seq_vision_rows(&batch.sequences[1]), 5);
}

/// A mixed batch rides the plain chain: its decode row and the prompt
/// row its chunk finishes may both continue on device.
#[test]
fn plain_feedback_takes_a_mixed_batch() {
    let sched = dp_scheduler(8, 256);
    let row = |id, tokens: &[i64], is_prefilling| SequenceInfo {
        id: RequestId(id),
        active_tokens: SmallVec::from_slice(tokens),
        is_prefilling,
        ..SequenceInfo::default()
    };
    let mixed = ReadyBatch {
        sequences: smallvec![row(2, &[9], false), row(3, &[4, 5], true)],
        ..ReadyBatch::default()
    };
    assert!(sched.feeds_rows_on_device(&mixed));
    let mut allowed: Vec<_> = sched.device_feed(&mixed).chains.into_iter().collect();
    allowed.sort_unstable();
    assert_eq!(allowed, [RequestId(2), RequestId(3)]);
}

/// Plain overlap mixes under data parallel as it does on one replica: a
/// sibling's prompt chunk rides beside the decode row re-dispatched from
/// the step in flight, instead of stalling that row for a prefill step.
#[test]
fn dp_plain_overlap_mixes_a_prefill_beside_the_in_flight_decode() {
    let mut sched = dp_scheduler(8, 256);
    sched.set_overlap_active(true);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let prior = sched.construct_batch().expect("first decode");
    assert!(prior.is_decode());

    sched.enqueue(make_req(2, &vec![7; 512]));
    let mixed = sched
        .construct_batch()
        .expect("decode beside the sibling prefill");
    assert!(mixed.is_mixed(), "{:?}", batch_ids(&mixed));
    assert!(sched.feeds_rows_on_device(&mixed));
    let mut ids = batch_ids(&mixed);
    ids.sort_unstable();
    assert_eq!(ids, [1, 2]);
    assert_ne!(
        sched.dp_replicas[&RequestId(1)],
        sched.dp_replicas[&RequestId(2)]
    );

    sched.advance(&run_result(prior, &[99]));
    let toks: Vec<i64> = mixed
        .sequences
        .iter()
        .map(|s| if s.id == RequestId(1) { 100 } else { 0 })
        .collect();
    sched.advance(&run_result(mixed, &toks));
    let generated = sched
        .requests
        .get(RequestId(1))
        .map(|r| r.generated_tokens.clone())
        .expect("request 1 is still decoding");
    assert!(generated.ends_with(&[99, 100]), "{generated:?}");
}

#[test]
fn prefill_fragment_carries_the_cached_boundary_token() {
    let mut request = make_req(1, &[1, 2, 3, 4, 5]);
    request.processed_prompt_tokens = 3;
    let fragment = super::make_sequence_info(&request, 1, true, false, false);
    assert_eq!(fragment.prefill_replay_token, Some(3));
    assert_eq!(fragment.active_tokens.as_slice(), &[4]);
    assert_eq!(fragment.cached_token_count, 3);
    request.processed_prompt_tokens = 0;
    assert_eq!(
        super::make_sequence_info(&request, 1, true, false, false).prefill_replay_token,
        None
    );
}

#[test]
fn boundary_replay_copies_the_image_that_ends_at_the_cached_boundary() {
    let mut request = vision_req(1, 512, &[(252, 4), (300, 4)]);
    request.processed_prompt_tokens = 256;
    let keys =
        |seq: &SequenceInfo| -> Vec<i64> { seq.images.iter().map(|img| img.content_key).collect() };
    // A plain forward never touches position 255, so image A is already in KV.
    assert_eq!(
        keys(&super::make_sequence_info(&request, 64, true, false, false)),
        [101]
    );
    // A boundary replay recomputes position 255, so it needs image A's rows
    // too.
    assert_eq!(
        keys(&super::make_sequence_info(&request, 64, true, true, false)),
        [100, 101]
    );
    request.processed_prompt_tokens = 257;
    assert_eq!(
        keys(&super::make_sequence_info(&request, 64, true, true, false)),
        [101]
    );
}

#[test]
fn dp_replica_major_rows_preserve_token_and_output_mapping() {
    let mut sched = dp_scheduler(8, 32);
    for id in 1..=3 {
        sched.enqueue(make_req(id, &[i64::try_from(id).unwrap(), 9]));
    }
    let batch = sched.construct_batch().unwrap();
    assert_eq!(batch_ids(&batch), [1, 3, 2]);
    assert_eq!(batch.data_parallel_splits.as_slice(), &[0, 2, 3]);
    assert_eq!(batch.tokens.as_slice(), &[1, 9, 3, 9, 2, 9]);
    assert_eq!(batch.row_offsets.as_slice(), &[0, 2, 4, 6]);
    sched.advance(&run_result(batch, &[101, 103, 102]));
    for (id, token) in [(1, 101), (2, 102), (3, 103)] {
        assert_eq!(
            sched
                .requests
                .get(RequestId(id))
                .map(|r| r.generated_tokens[0]),
            Some(token)
        );
    }
    let decode = sched.construct_batch().unwrap();
    assert_eq!(batch_ids(&decode), [1, 3, 2]);
    assert_eq!(decode.data_parallel_splits.as_slice(), &[0, 2, 3]);
    assert_eq!(decode.tokens.as_slice(), &[101, 103, 102]);
}

#[test]
fn dp_single_request_survivors_keep_lifetime_replica() {
    let mut sched = dp_scheduler(4, 16);
    let mut a = make_req(1, &[1]);
    a.max_new_tokens = 1;
    sched.enqueue(a);
    sched.enqueue(make_req(2, &[2]));
    let batch = sched.construct_batch().unwrap();
    assert_eq!(batch.data_parallel_splits.as_slice(), &[0, 1, 2]);
    sched.advance(&run_result(batch, &[10, 20]));
    assert!(!sched.dp_replicas.contains_key(&RequestId(1)));
    let survivor = sched.construct_batch().unwrap();
    assert_eq!(batch_ids(&survivor), [2]);
    assert_eq!(survivor.data_parallel_splits.as_slice(), &[0, 0, 1]);
    sched.advance(&run_result(survivor, &[21]));
    sched.enqueue(make_req(3, &[3]));
    let next = sched.construct_batch().unwrap();
    assert_eq!(sched.dp_replicas[&RequestId(3)], 0);
    assert_eq!(next.data_parallel_splits.as_slice(), &[0, 1, 2]);
}

#[test]
fn dp_cancel_releases_replica_load_after_retirement() {
    let mut sched = dp_scheduler(4, 16);
    sched.enqueue(make_req(1, &[1]));
    let first = sched.construct_batch().unwrap();
    assert_eq!(first.data_parallel_splits.as_slice(), &[0, 1, 1]);
    sched.advance(&run_result(first, &[10]));
    sched.request_manager().enqueue_cancel(RequestId(1));
    let cancelled = sched.construct_batch().unwrap();
    assert_eq!(cancelled.data_parallel_splits.as_slice(), &[0, 1, 1]);
    sched.advance(&run_result(cancelled, &[11]));
    assert!(sched.dp_replicas.is_empty());
    sched.enqueue(make_req(2, &[2]));
    let next = sched.construct_batch().unwrap();
    assert_eq!(next.data_parallel_splits.as_slice(), &[0, 1, 1]);
}

#[test]
fn dp_queued_cancel_removes_assigned_affinity() {
    let mut sched = dp_scheduler(2, 8);
    for id in 1..=3 {
        sched.enqueue(make_req(id, &[1]));
    }
    let first = sched.construct_batch().unwrap();
    assert_eq!(first.data_parallel_splits.as_slice(), &[0, 1, 2]);
    assert_eq!(sched.dp_replicas[&RequestId(3)], 0);
    sched.request_manager().enqueue_cancel(RequestId(3));
    sched.process_cancellations();
    assert!(!sched.dp_replicas.contains_key(&RequestId(3)));
    sched.advance(&run_result(first, &[10, 20]));
}

#[test]
fn dp_global_80_rows_allow_at_most_40_on_each_replica() {
    let mut sched = dp_scheduler(80, 8192);
    for id in 1..=82 {
        sched.enqueue(make_req(id, &[1]));
    }
    let batch = sched.construct_batch().unwrap();
    assert_eq!(batch.batch_size(), 80);
    assert_eq!(batch.data_parallel_splits.as_slice(), &[0, 40, 80]);
}

#[test]
fn dp_global_8192_tokens_chunk_to_4096_per_replica() {
    let mut sched = dp_scheduler(80, 8192);
    sched.enqueue(make_req(1, &vec![1; 8192]));
    sched.enqueue(make_req(2, &vec![2; 8192]));
    let batch = sched.construct_batch().unwrap();
    assert_eq!(batch.data_parallel_splits.as_slice(), &[0, 1, 2]);
    assert_eq!(batch.sequences[0].active_tokens.len(), 4096);
    assert_eq!(batch.sequences[1].active_tokens.len(), 4096);
    assert_eq!(batch.tokens.len(), 8192);
    sched.advance(&run_result(batch, &[10, 20]));
    let tail = sched.construct_batch().unwrap();
    assert_eq!(tail.data_parallel_splits.as_slice(), &[0, 1, 2]);
    assert_eq!(tail.tokens.len(), 8192);
}

/// A long prompt at the head of one replica's queue takes that replica's
/// share of the budget first, in arrival order, and never more than it.
#[test]
fn dp_long_prompt_takes_its_replicas_share_first() {
    let mut sched = dp_scheduler(8, 8192);
    sched.enqueue(make_req(1, &vec![1; 12_000]));
    sched.enqueue(make_req(2, &vec![2; 15_000]));
    sched.enqueue(make_req(3, &vec![3; 100]));
    let batch = sched.construct_batch().unwrap();
    let long = sched.dp_replica_for_test(RequestId(1)).unwrap();
    assert_eq!(sched.dp_replica_for_test(RequestId(3)), Some(long));
    let tokens_of = |id: u64| {
        batch
            .sequences
            .iter()
            .find(|seq| seq.id.0 == id)
            .map(|seq| seq.active_tokens.len())
    };
    assert_eq!(tokens_of(3), None, "the short prompt waits its turn");
    assert_eq!(tokens_of(1), Some(4096), "the replica's whole share");
    assert_eq!(batch.tokens.len(), 8192);
}

/// [`dp_scheduler`] with a `ceiling_us` prefill hold, under overlap
/// scheduling.
fn dp_scheduler_with_prefill_hold(ceiling_us: u64) -> Scheduler {
    let mut sched = dp_scheduler(8, 256);
    sched.config.dp_prefill_max_hold_us = ceiling_us;
    sched.set_overlap_active(true);
    sched
}

/// A prefill alone on one replica waits while the other replica decodes;
/// a pair, one prompt on each replica, runs however uneven, since every
/// decoder stalls for it anyway.
#[test]
fn dp_prefill_hold_waits_out_a_lone_prefill_and_runs_a_pair() {
    let mut sched = dp_scheduler_with_prefill_hold(60_000_000);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    // Queued work above the decoder's seat price steers the next request
    // to the other replica.
    sched.enqueue(tracked_req(2, &[7; 200], Duration::ZERO));
    let held = sched.construct_batch().expect("decode while held");
    assert!(held.is_decode(), "the lone prefill waits");
    assert_eq!(batch_ids(&held), [1]);
    sched.advance(&run_result(held, &[99]));
    sched.enqueue(make_req(3, &[8; 64]));
    assert_ne!(
        sched.dp_replicas.get(&RequestId(2)),
        sched.dp_replicas.get(&RequestId(3))
    );
    let pair = sched.construct_batch().expect("the pair runs");
    let mut prompts: Vec<u64> = (pair.sequences.iter())
        .filter(|seq| seq.is_prefilling)
        .map(|seq| seq.id.0)
        .collect();
    prompts.sort_unstable();
    assert_eq!(prompts, [2, 3]);
}

#[test]
fn dp_prefill_hold_applies_to_untracked_requests() {
    let mut sched = dp_scheduler_with_prefill_hold(60_000_000);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    sched.enqueue(make_req(2, &[7; 200]));
    let held = sched.construct_batch().expect("decode while held");
    assert!(held.is_decode());
    assert_eq!(batch_ids(&held), [1]);
}

#[test]
fn dp_prefill_hold_expires_for_untracked_requests() {
    let mut sched = dp_scheduler_with_prefill_hold(1_000_000);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    let mut request = make_req(2, &[7; 200]);
    request.received_at = Instant::now().checked_sub(Duration::from_secs(2)).unwrap();
    sched.enqueue(request);
    let batch = sched
        .construct_batch()
        .expect("untracked request past hold budget");
    assert_eq!(prefill_ids(&batch), [2]);
}

/// The wait is bounded by the request's age, and nothing waits without a
/// decoder to protect.
#[test]
fn dp_prefill_hold_releases_an_old_request_and_never_holds_an_idle_engine() {
    let mut idle = dp_scheduler_with_prefill_hold(60_000_000);
    idle.enqueue(tracked_req(1, &[1, 2, 3], Duration::ZERO));
    let first = idle.construct_batch().expect("prefill runs at once");
    assert!(first.sequences.iter().all(|s| s.is_prefilling));

    let mut sched = dp_scheduler_with_prefill_hold(1_000_000);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 1);
    sched.enqueue(tracked_req(2, &[7; 200], Duration::from_secs(2)));
    let released = sched.construct_batch().expect("past its hold budget");
    assert_eq!(prefill_ids(&released), [2]);
}

use std::time::{Duration, Instant};

fn tracked_req(id: u64, prompt: &[i64], received_ago: Duration) -> Request {
    Request {
        tracker: Some(Arc::new(engine_telemetry::timing::RequestTracker::new_at(
            Instant::now().checked_sub(received_ago).unwrap(),
        ))),
        ..make_req(id, prompt)
    }
}

#[test]
fn dp_decoders_run_with_the_other_replicas_prefill() {
    let mut sched = dp_scheduler(4, 16);
    sched.enqueue(make_req(1, &[1]));
    let first = sched.construct_batch().unwrap();
    sched.advance(&run_result(first, &[10]));
    sched.enqueue(make_req(2, &[2; 16]));
    let mixed = sched.construct_batch().unwrap();
    assert_eq!(mixed.data_parallel_splits.as_slice(), &[0, 1, 2]);
    assert_eq!(batch_ids(&mixed), [1, 2]);
    assert!(!mixed.sequences[0].is_prefilling);
    assert!(mixed.sequences[1].is_prefilling);
    assert_eq!(mixed.sequences[0].active_tokens.len(), 1);
    assert_eq!(mixed.sequences[1].active_tokens.len(), 8);
    assert_eq!(mixed.row_offsets.as_slice(), &[0, 1, 9]);
}

fn generated_of(sched: &Scheduler) -> Vec<i64> {
    sched
        .requests
        .get(RequestId(1))
        .map(|req| req.generated_tokens.to_vec())
        .expect("the request is active")
}

// ---- Block-diffusion canvas advance -----------------------------------

/// A scheduler whose config carries a block-diffusion contract, with
/// request 1 enqueued and prefilled, plus its `SequenceInfo`.
fn bd_sched_with_row(
    max_new_tokens: usize,
    max_seq_len: usize,
    eos: &[i64],
) -> (Scheduler, RequestId) {
    let params = engine_core::block_diffusion::BlockDiffusionParams::parse(serde_json::json!({
        "canvas_length": 8,
        "max_denoising_steps": 4,
        "t_min": 0.4, "t_max": 0.8,
        "entropy_bound": 0.1,
        "stability_threshold": 1,
        "confidence_threshold": 0.005,
        "pad_token_id": 0,
        "vocab_size": 1000,
        "top_k": 64,
        "max_canvas_batch": 16,
    }))
    .expect("a well-formed contract");
    let m = model();
    let cfg = Config {
        max_batch_size: 4,
        max_seq_len,
        block_diffusion: Some(params),
        ..Config::default()
    };
    let sched = new_sched(cfg, m, Arc::new(FakeKV::new(64, 128)), None);
    let mut req = make_req(1, &[7, 11, 13]);
    req.max_new_tokens = max_new_tokens;
    req.eos_token_ids = eos.iter().copied().collect();
    let id = req.id;
    sched.enqueue(req);
    (sched, id)
}

/// The row's `SequenceInfo` as a decode step holds it, and the advance
/// lifecycle a decode step passes.
fn bd_decode_row(sched: &mut Scheduler, id: RequestId) -> (SequenceInfo, AdvanceLifecycle) {
    // Constructing the prefill batch activates the request; the advance
    // itself is then driven directly, the way a decode step's batch
    // construction would hand it the row.
    let _ = sched.construct_batch().expect("a prefill batch");
    sched
        .requests
        .get_mut(id)
        .map(|req| {
            let seq = super::make_sequence_info(req, 1, false, false, false);
            (
                seq,
                AdvanceLifecycle {
                    processed_prompt_tokens: req.processed_prompt_tokens,
                    prompt_len: req.prompt_tokens.len(),
                    stream: None,
                },
            )
        })
        .expect("the request lives")
}

#[test]
fn a_canvas_cut_at_eos_keeps_the_eos_token() {
    let (mut sched, id) = bd_sched_with_row(64, 256, &[42]);
    let (seq, lifecycle) = bd_decode_row(&mut sched, id);
    // EOS mid-canvas: the window ends including the EOS token.
    let outcome = sched.advance_block_diffusion_sequence(&seq, &[5, 6, 42, 8, 9], &lifecycle);
    assert!(matches!(outcome, AdvanceOutcome::Terminated));
    let window = sched
        .requests
        .get(id)
        .map(|req| req.generated_tokens.to_vec())
        .expect("the request lives");
    assert_eq!(window, vec![5, 6, 42]);
}

#[test]
fn a_canvas_cut_at_max_new_tokens_keeps_the_boundary_token() {
    let (mut sched, id) = bd_sched_with_row(3, 256, &[]);
    let (seq, lifecycle) = bd_decode_row(&mut sched, id);
    // The third token completes the request's budget: it is kept, the
    // rest of the canvas is dropped.
    let outcome = sched.advance_block_diffusion_sequence(&seq, &[5, 6, 7, 8, 9], &lifecycle);
    assert!(matches!(outcome, AdvanceOutcome::Terminated));
    let window = sched
        .requests
        .get(id)
        .map(|req| req.generated_tokens.to_vec())
        .expect("the request lives");
    assert_eq!(window, vec![5, 6, 7]);
}

#[test]
fn a_canvas_cut_at_capacity_keeps_what_fits() {
    // prompt 3 + canvas 8 > max_seq_len 8: the capacity cut fires inside
    // the canvas.
    let (mut sched, id) = bd_sched_with_row(64, 8, &[]);
    let (seq, lifecycle) = bd_decode_row(&mut sched, id);
    let outcome = sched.advance_block_diffusion_sequence(&seq, &[5, 6, 7, 8, 9], &lifecycle);
    assert!(matches!(outcome, AdvanceOutcome::Terminated));
    let window = sched
        .requests
        .get(id)
        .map(|req| req.generated_tokens.to_vec())
        .expect("the request lives");
    // 3 prompt + 5 generated == max_seq_len: the whole window fits.
    assert_eq!(window, vec![5, 6, 7, 8, 9]);
}

#[test]
fn a_prefilling_row_completes_its_prefill_and_keeps_the_canvas() {
    let (mut sched, id) = bd_sched_with_row(64, 256, &[]);
    // A prefilling row: the advance marks the prefill complete and the
    // whole canvas becomes the uncomputed tail. The batch construction
    // activates the request first.
    let _ = sched.construct_batch().expect("a prefill batch");
    let (seq, lifecycle) = sched
        .requests
        .get_mut(id)
        .map(|req| {
            let seq = super::make_sequence_info(req, 1, true, false, false);
            (
                seq,
                AdvanceLifecycle {
                    processed_prompt_tokens: req.processed_prompt_tokens,
                    prompt_len: req.prompt_tokens.len(),
                    stream: None,
                },
            )
        })
        .expect("the request lives");
    let outcome = sched.advance_block_diffusion_sequence(&seq, &[5, 6, 7], &lifecycle);
    assert!(matches!(outcome, AdvanceOutcome::Active));
    let (window, prefilled) = sched
        .requests
        .get(id)
        .map(|req| {
            (
                req.generated_tokens.to_vec(),
                req.processed_prompt_tokens >= req.prompt_tokens.len(),
            )
        })
        .expect("the request lives");
    assert_eq!(window, vec![5, 6, 7]);
    assert!(prefilled, "the prefill is marked complete");
}
