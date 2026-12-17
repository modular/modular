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
//! Port of `tests/SchedulerTest.cpp` from the C++ prototype.
//!
//! Exercises [`engine_sched::Scheduler`] against a `FakeKVCache` so
//! the tests stay CPU-only. The fake preserves the same page
//! semantics the C++ tests rely on: a fixed total of pages, FIFO
//! allocation, refcount-style release, and pass-through of
//! `cached_token_count` / `step` (no-op since prefix caching is off
//! for these tests).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::unreadable_literal,
    clippy::items_after_statements,
    clippy::needless_continue,
    clippy::similar_names
)]

use std::time::Duration;

use engine_core::{
    AsyncTokenStream, Config, KVCacheConfig, ModelParams, SampledToken, StreamError,
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{Request, RequestId},
    scheduling_types::{SchedulingDecision, SchedulingState},
};
use engine_kv::UnifiedKvCache;
use engine_sched::{DefaultSchedulingPolicy, Scheduler};
use hashbrown::HashMap;
use smallvec::{SmallVec, smallvec};

/// Test token `tok`'s bit in a packed allowlist (`&[u32]`, LSB-first, set bit =
/// allowed — the layout `token_mask` / `spec_bitmasks` carry). Fail-closed beyond
/// the mask.
fn allowed(mask: &[u32], tok: usize) -> bool {
    mask.get(tok >> 5)
        .is_some_and(|w| (w >> (tok & 31)) & 1 == 1)
}

// ---- The unified pool behind the scheduler ------------------------------------

/// Pool geometry for a test scheduler: the real unified KV pool (one
/// full-attention leaf) over a fake bridge, sized in pages.
struct FakeKVCache {
    total_pages: usize,
}

impl FakeKVCache {
    fn new(config: &Config, model: &ModelParams) -> Self {
        let pages_per_seq = config.max_seq_len.div_ceil(model.page_size);
        Self::with_pages(
            config.max_batch_size * pages_per_seq,
            pages_per_seq,
            model.page_size,
        )
    }

    /// A pool with an explicit page count, decoupled from `max_seq_len`.
    fn with_pages(total_pages: usize, _max_pages_per_seq: usize, _page_size: usize) -> Self {
        Self { total_pages }
    }
}

/// A scheduler over the real unified pool `kv` describes, with the seat cap and
/// context bound of `config`, as the engine's boot wires them.
#[allow(clippy::needless_pass_by_value)] // call sites hand over their `Arc`
fn new_sched(
    config: Config,
    model: ModelParams,
    kv: std::sync::Arc<FakeKVCache>,
    policy: Option<DefaultSchedulingPolicy>,
) -> Scheduler {
    let cache = UnifiedKvCache::for_scheduler_test(&config, &model, kv.total_pages as u64);
    let dev: std::sync::Arc<UnifiedKvCache> = std::sync::Arc::new(cache);
    Scheduler::new(config, &model, dev, policy)
}

fn llama_3_1_8b() -> ModelParams {
    ModelParams {
        name: "test/llama3.1-8B".into(),
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 32,
            num_kv_heads: 8,
            head_dim: 128,
            ..Default::default()
        }],
        page_size: 128,
        // Must cover the Llama-3.1 EOS id (128001) these tests sample: the
        // advance-time range guard terminates anything outside the vocabulary.
        vocab_size: 128_256,
        sampleable_vocab_size: None,
        hidden_size: 0,
        eos_token_ids: smallvec![],
        weight_name_prefixes: smallvec::smallvec![],
        weight_name_replacements: smallvec::smallvec![],
        input_slots: engine_core::InputSlotMap::default(),
        weight_adaptation: engine_core::WeightAdaptation::Standard,
        state_pool: None,
        ..Default::default()
    }
}

fn base_config() -> Config {
    Config {
        max_batch_size: 4,
        max_seq_len: 256,
        ..Config::default()
    }
}

fn make_request(id: u64, prompt: &[i64], max_new: usize) -> Request {
    Request {
        id: RequestId(id),
        prompt_tokens: prompt.iter().copied().collect(),
        generated_tokens: SmallVec::new(),
        processed_prompt_tokens: 0,
        active_end: 0,
        max_new_tokens: max_new,
        eos_token_ids: smallvec![128001],
        ignore_eos: false,
        is_done: false,
        cancelled: false,
        streamed_count: 0,
        recompute: false,
        stream: None,
        grammar: None,
        tracker: None,
        kv_retention: engine_core::request::KVRetention::default(),
        images: SmallVec::new(),
        media_content_keys: SmallVec::new(),
        ..Request::default()
    }
}

fn new_scheduler() -> Scheduler {
    let config = base_config();
    let model = llama_3_1_8b();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    new_sched(config, model, kv, None)
}

fn run_result(batch: ReadyBatch, tokens_per_seq: &[i64]) -> ExecutionResult {
    let mut result = ExecutionResult {
        batch,
        sampled_tokens: SmallVec::new(),
        ..Default::default()
    };
    for &t in tokens_per_seq {
        let mut v = SmallVec::new();
        v.push(SampledToken::new(t));
        result.sampled_tokens.push(v);
    }
    result
}

// ---- Tests -----------------------------------------------------------------

/// A sampler that leaks an id from the `lm_head` padding tail is an engine
/// defect; `advance()` must fail the request loudly instead of streaming a
/// token the tokenizer cannot decode (the user-visible silent stall).
#[test]
fn a_padding_range_token_terminates_the_request_loudly() {
    let config = base_config();
    let mut model = llama_3_1_8b();
    // Ids 0..128_000 real; 128_000..128_256 are lm_head padding rows.
    model.sampleable_vocab_size = Some(128_000);
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, None);

    let stream = std::sync::Arc::new(AsyncTokenStream::new(RequestId(1)));
    let mut req = make_request(1, &[10, 20], 8);
    req.stream = Some(std::sync::Arc::clone(&stream));
    sched.enqueue(req);
    let batch = sched.construct_batch().expect("prefill batch");
    // A valid logit row that is not a token id.
    sched.advance(&run_result(batch, &[128_100]));

    assert!(
        matches!(stream.error(), Some(StreamError::NumericalError(_))),
        "expected NumericalError, got {:?}",
        stream.error()
    );
    assert!(!sched.has_work(), "request must be terminated, not stalled");
}

#[test]
fn no_batch_when_empty() {
    // Port of SchedulerTest::NoBatchWhenEmpty.
    let mut sched = new_scheduler();
    assert!(sched.construct_batch().is_none());
    assert!(!sched.has_work());
}

#[test]
fn single_prefill_batch() {
    // Port of SchedulerTest::SinglePrefillBatch.
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[10, 20, 30], 32));

    let batch = sched.construct_batch().expect("expected a batch");
    assert_eq!(batch.batch_size(), 1);
    assert!(batch.is_prefill());
    assert_eq!(batch.sequences[0].id, RequestId(1));
    assert!(batch.sequences[0].is_prefilling);
    assert_eq!(batch.sequences[0].active_tokens.len(), 3);
}

#[test]
fn prefill_then_decode() {
    // Port of SchedulerTest::PrefillThenDecode.
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[10, 20, 30], 5));

    let batch = sched.construct_batch().expect("first batch");
    assert!(batch.is_prefill());

    let result = run_result(batch, &[42]);
    sched.advance(&result);

    let batch2 = sched.construct_batch().expect("second batch");
    assert!(batch2.is_decode());
    assert_eq!(batch2.sequences[0].id, RequestId(1));
    assert!(!batch2.sequences[0].is_prefilling);
    assert_eq!(batch2.sequences[0].active_tokens.len(), 1);
    assert_eq!(batch2.sequences[0].active_tokens[0], 42);
}

#[test]
fn decode_waits_for_in_flight_prefill() {
    let config = Config {
        max_batch_size: 4,
        max_seq_len: 256,
        ..Config::default()
    };
    let model = llama_3_1_8b();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let policy = DefaultSchedulingPolicy::new(engine_sched::DefaultSchedulingConfig {
        prefill_token_budget: 4,
        enable_chunked_prefill: false,
        ..engine_sched::DefaultSchedulingConfig::default()
    });
    let mut sched = new_sched(config, model, kv, Some(policy));

    for id in 1..=4 {
        sched.enqueue(make_request(id, &[10, 20], 5));
    }

    let first_prefill = sched.construct_batch().expect("first prefill");
    assert!(first_prefill.is_prefill());
    assert_eq!(first_prefill.batch_size(), 2);

    let second_prefill = sched.construct_batch().expect("second prefill");
    assert!(second_prefill.is_prefill());
    assert_eq!(second_prefill.batch_size(), 2);

    sched.advance(&run_result(first_prefill, &[101, 102]));

    assert!(
        sched.construct_batch().is_none(),
        "must not start a partial decode cohort while later prefills are still in flight",
    );

    sched.advance(&run_result(second_prefill, &[103, 104]));

    let decode = sched.construct_batch().expect("full decode");
    assert!(decode.is_decode());
    assert_eq!(decode.batch_size(), 4);
}

#[test]
fn eos_termination() {
    // Port of SchedulerTest::EOSTermination. Prefill yields one token,
    // the next decode emits EOS (128001), the request completes.
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[10, 20, 30], 32));

    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[42]));

    let b2 = sched.construct_batch().expect("decode");
    sched.advance(&run_result(b2, &[128001]));

    assert!(!sched.has_work());
    let tokens = sched.poll_result(RequestId(1)).expect("result");
    assert_eq!(tokens, vec![42, 128001]);
}

#[test]
fn max_tokens_termination() {
    // Port of SchedulerTest::MaxTokensTermination. max_new=2 → request
    // ends after 2 generated tokens regardless of EOS.
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[10, 20], 2));

    let batch = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(batch, &[1]));

    let batch = sched.construct_batch().expect("decode 1");
    sched.advance(&run_result(batch, &[2]));

    let tokens = sched.poll_result(RequestId(1)).expect("result");
    assert_eq!(tokens, vec![1, 2]);
    assert_eq!(sched.active_request_count(), 0);
}

/// Runs `request` to completion, prefill first, one token per step, and
/// returns the finish reason the scheduler records on its tracker.
fn finish_reason_after(
    mut request: Request,
    tokens: &[i64],
) -> Option<engine_core::RequestFinishReason> {
    let tracker = std::sync::Arc::new(engine_core::RequestTracker::new());
    request.tracker = Some(std::sync::Arc::clone(&tracker));
    let mut sched = new_scheduler();
    sched.enqueue(request);
    for &token in tokens {
        let batch = sched.construct_batch().expect("a step");
        sched.advance(&run_result(batch, &[token]));
    }
    assert!(!sched.has_work(), "the request finished");
    tracker.finish_reason()
}

#[test]
fn eos_on_the_last_budgeted_token_finishes_with_stop() {
    assert_eq!(
        finish_reason_after(make_request(1, &[10, 20], 2), &[42, 128001]),
        Some(engine_core::RequestFinishReason::Stop)
    );
}

#[test]
fn the_token_budget_finishes_with_length() {
    assert_eq!(
        finish_reason_after(make_request(1, &[10, 20], 2), &[1, 2]),
        Some(engine_core::RequestFinishReason::Length)
    );
}

#[test]
fn the_context_length_finishes_with_length() {
    let prompt: Vec<i64> = (0..254).collect();
    assert_eq!(
        finish_reason_after(make_request(1, &prompt, 32), &[1, 2]),
        Some(engine_core::RequestFinishReason::Length)
    );
}

#[test]
fn an_ignored_eos_at_the_budget_finishes_with_length() {
    let request = Request {
        ignore_eos: true,
        ..make_request(1, &[10, 20], 2)
    };
    assert_eq!(
        finish_reason_after(request, &[42, 128001]),
        Some(engine_core::RequestFinishReason::Length)
    );
}

#[test]
fn has_work_lifecycle() {
    // Not a 1:1 port: pins the obvious lifecycle so refactors of
    // RequestManager wiring break loudly. has_work tracks both queued
    // and active requests.
    let mut sched = new_scheduler();
    assert!(!sched.has_work());

    sched.enqueue(make_request(1, &[10, 20], 1));
    // enqueue lives in the cross-thread incoming queue; construct_batch
    // drains it. has_work returns true once anything is queued or active.
    let _ = sched.construct_batch();
    assert!(sched.has_work());
}

// ---- Concurrent batching --------------------------------------------------

#[test]
fn concurrent_batching_prefill_first() {
    // Port of SchedulerTest::ConcurrentBatchingPrefillFirst. Default
    // policy batches multiple prefills together but never mixes
    // prefill with decode in the same batch.
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[10, 20], 3));
    sched.enqueue(make_request(2, &[30, 40], 3));

    let batch1 = sched.construct_batch().expect("first batch");
    assert_eq!(batch1.batch_size(), 2);
    assert!(batch1.is_prefill());

    sched.advance(&run_result(batch1, &[100, 200]));

    let batch2 = sched.construct_batch().expect("second batch");
    assert_eq!(batch2.batch_size(), 2);
    assert!(batch2.is_decode());
}

// ---- Token budget ----------------------------------------------------------

fn policy_with_budget(
    token_budget: usize,
    chunked_prefill: bool,
    in_flight_batching: bool,
) -> engine_sched::DefaultSchedulingPolicy {
    use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy};
    DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: chunked_prefill,
        enable_in_flight_batching: in_flight_batching,
        prefill_token_budget: token_budget,
        ..DefaultSchedulingConfig::default()
    })
}

#[test]
fn token_budget_limits_prefill_tokens() {
    let mut config = base_config();
    config.max_batch_size = 8;
    let model = llama_3_1_8b();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, Some(policy_with_budget(10, false, true)));

    sched.enqueue(make_request(1, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 32));
    sched.enqueue(make_request(2, &[1, 2, 3, 4, 5], 32));

    let batch = sched.construct_batch().expect("batch");
    assert!(batch.is_prefill());
    assert_eq!(batch.batch_size(), 1);
    assert_eq!(batch.sequences[0].id, RequestId(1));
    assert_eq!(batch.sequences[0].active_tokens.len(), 10);
}

#[test]
fn token_budget_admits_multiple_prefills_within_budget() {
    let mut config = base_config();
    config.max_batch_size = 8;
    let model = llama_3_1_8b();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, Some(policy_with_budget(20, false, true)));

    sched.enqueue(make_request(1, &[1, 2, 3, 4, 5], 32));
    sched.enqueue(make_request(2, &[6, 7, 8, 9, 10], 32));
    sched.enqueue(make_request(3, &[11, 12, 13, 14, 15], 32));

    let batch = sched.construct_batch().expect("batch");
    assert_eq!(batch.batch_size(), 3);
}

#[test]
fn token_budget_first_request_always_admitted() {
    let mut config = base_config();
    config.max_batch_size = 8;
    let model = llama_3_1_8b();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, Some(policy_with_budget(5, false, true)));

    let prompt: Vec<i64> = (1..=20).collect();
    sched.enqueue(make_request(1, &prompt, 32));

    let batch = sched.construct_batch().expect("batch");
    assert_eq!(batch.batch_size(), 1);
    assert_eq!(batch.sequences[0].id, RequestId(1));
    assert_eq!(batch.sequences[0].active_tokens.len(), 20);
}

// ---- Chunked prefill -------------------------------------------------------

#[test]
fn chunked_prefill_splits_large_prompt() {
    let mut config = base_config();
    config.max_batch_size = 8;
    let model = llama_3_1_8b();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, Some(policy_with_budget(10, true, true)));

    let prompt: Vec<i64> = (1..=25).collect();
    sched.enqueue(make_request(1, &prompt, 5));

    // Chunk 1: 10 tokens.
    let b1 = sched.construct_batch().expect("chunk 1");
    assert_eq!(b1.batch_size(), 1);
    assert!(b1.sequences[0].is_prefilling);
    assert_eq!(b1.sequences[0].active_tokens.len(), 10);
    sched.advance(&run_result(b1, &[999]));

    // Chunk 2: 10 tokens.
    let b2 = sched.construct_batch().expect("chunk 2");
    assert!(b2.sequences[0].is_prefilling);
    assert_eq!(b2.sequences[0].active_tokens.len(), 10);
    sched.advance(&run_result(b2, &[999]));

    // Chunk 3: remaining 5 tokens; this completes prefill.
    let b3 = sched.construct_batch().expect("chunk 3");
    assert!(b3.sequences[0].is_prefilling);
    assert_eq!(b3.sequences[0].active_tokens.len(), 5);
    sched.advance(&run_result(b3, &[42]));

    // Now in decode mode.
    let b4 = sched.construct_batch().expect("decode");
    assert!(b4.is_decode());
    assert_eq!(b4.sequences[0].active_tokens.len(), 1);
    assert_eq!(b4.sequences[0].active_tokens[0], 42);
}

#[test]
fn chunked_prefill_with_concurrent_decode() {
    let mut config = base_config();
    config.max_batch_size = 8;
    let model = llama_3_1_8b();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, Some(policy_with_budget(10, true, true)));

    // Get req1 into decode.
    sched.enqueue(make_request(1, &[10, 20], 10));
    let pb = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(pb, &[100]));

    // Submit a 30-token prefill request.
    let long_prompt: Vec<i64> = (1..=30).collect();
    sched.enqueue(make_request(2, &long_prompt, 5));

    // Next batch: req1 (decode, 1 token) + req2 (prefill chunked to 10-1=9).
    let batch = sched.construct_batch().expect("mixed");
    assert!(batch.is_mixed());
    assert_eq!(batch.batch_size(), 2);

    let (mut prefill_seq, mut decode_seq) = (None, None);
    for seq in &batch.sequences {
        if seq.is_prefilling {
            prefill_seq = Some(seq);
        } else {
            decode_seq = Some(seq);
        }
    }
    let prefill_seq = prefill_seq.expect("prefill sequence");
    let decode_seq = decode_seq.expect("decode sequence");
    assert_eq!(decode_seq.id, RequestId(1));
    assert_eq!(decode_seq.active_tokens.len(), 1);
    assert_eq!(prefill_seq.id, RequestId(2));
    assert_eq!(prefill_seq.active_tokens.len(), 9);
}

/// A scorer reads the row that ends the prompt: only the last chunk carries
/// the handle, and the decode row after it does not.
#[test]
fn label_scoring_rides_only_the_chunk_that_ends_the_prompt() {
    let mut config = base_config();
    config.max_batch_size = 8;
    let model = llama_3_1_8b();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, Some(policy_with_budget(10, true, true)));

    let handle = std::sync::Arc::new(engine_core::LabelScoring::new(vec![7, 9]));
    let mut scored = make_request(1, &(1..=25).collect::<Vec<i64>>(), 1);
    scored.label_scoring = Some(std::sync::Arc::clone(&handle));
    sched.enqueue(scored);
    sched.enqueue(make_request(2, &[1, 2], 4));

    let mut carriers = Vec::new();
    for _ in 0..6 {
        let Some(batch) = sched.construct_batch() else {
            break;
        };
        for seq in &batch.sequences {
            carriers.push((
                seq.id,
                seq.is_prefilling,
                seq.label_scoring
                    .as_ref()
                    .is_some_and(|got| std::sync::Arc::ptr_eq(got, &handle)),
            ));
        }
        let tokens = vec![42; batch.batch_size()];
        sched.advance(&run_result(batch, &tokens));
    }
    let scored_rows: Vec<_> = carriers.iter().filter(|(_, _, carries)| *carries).collect();
    assert_eq!(scored_rows.len(), 1, "exactly one row is scored");
    assert_eq!(scored_rows[0].0, RequestId(1));
    assert!(scored_rows[0].1, "and it is a prefill row");
    let chunks = carriers
        .iter()
        .filter(|(id, prefilling, _)| *id == RequestId(1) && *prefilling)
        .count();
    assert_eq!(chunks, 3, "the 25-token prompt took three chunks");
    assert!(
        carriers
            .iter()
            .all(|(id, _, carries)| *id != RequestId(2) || !carries),
        "an unscored request never carries a handle"
    );
}

// ---- Watermark -------------------------------------------------------------

// ---- Preemption ------------------------------------------------------------

#[test]
fn preempt_evicts_shortest_and_recycles_to_prefill() {
    // Port of SchedulerTest::PreemptEvictsShortestAndRecyclesToPrefill.
    // Despite the C++ test name, prefill-claim failure does NOT preempt
    // decode in the current scheduler — the long prefill is recycled
    // to the prefill queue instead. The test verifies that exact
    // behavior.
    let mut config = base_config();
    config.max_batch_size = 4;
    config.max_seq_len = 256;
    let model = llama_3_1_8b();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(
        config,
        model,
        kv,
        Some(policy_with_budget(2048, false, true)),
    );

    // Req1: prefill then 4 decode steps (5 generated, 1 page).
    sched.enqueue(make_request(1, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 50));
    {
        let b = sched.construct_batch().expect("req1 prefill");
        sched.advance(&run_result(b, &[100]));
    }
    for s in 0..4 {
        let b = sched.construct_batch().expect("req1 decode");
        sched.advance(&run_result(b, &[101 + s]));
    }

    // Req2: prefill + 1 decode (2 generated, 1 page).
    sched.enqueue(make_request(2, &[11, 12, 13, 14, 15], 50));
    {
        let b = sched.construct_batch().expect("req2 prefill mixed");
        let sz = b.batch_size();
        let toks: Vec<i64> = (0..sz).map(|i| 200 + i as i64).collect();
        sched.advance(&run_result(b, &toks));
    }
    {
        let b = sched.construct_batch().expect("decode again");
        let sz = b.batch_size();
        let toks: Vec<i64> = (0..sz).map(|i| 210 + i as i64).collect();
        sched.advance(&run_result(b, &toks));
    }

    // Req3: prefill (1 generated).
    sched.enqueue(make_request(3, &[21, 22, 23, 24, 25], 50));
    {
        let b = sched.construct_batch().expect("req3 prefill mixed");
        let sz = b.batch_size();
        let toks: Vec<i64> = (0..sz).map(|i| 300 + i as i64).collect();
        sched.advance(&run_result(b, &toks));
    }

    // Req4: 750-token prompt → 6 pages. Only 5 free → claim fails →
    // recycled to prefill queue (no preemption of decode).
    let long_prompt: Vec<i64> = (1..=750).collect();
    sched.enqueue(make_request(4, &long_prompt, 10));

    let final_batch = sched.construct_batch().expect("final batch");
    let mut saw_4 = false;
    let (mut saw_1, mut saw_2, mut saw_3) = (false, false, false);
    for seq in &final_batch.sequences {
        match seq.id {
            RequestId(1) => saw_1 = true,
            RequestId(2) => saw_2 = true,
            RequestId(3) => saw_3 = true,
            RequestId(4) => saw_4 = true,
            _ => {}
        }
    }
    assert!(saw_1, "req1 should still be decoding");
    assert!(saw_2, "req2 should still be decoding");
    assert!(
        saw_3,
        "req3 should still be decoding (prefill OOM never preempts decode)"
    );
    assert!(!saw_4, "req4 prefill failed; recycled to queue");
    assert!(sched.has_work(), "req4 is still pending");
}

// ---- Multi-token sampling (speculative-decoding prep) ----------------------
//
// Acceptance coverage for SD POC Task 12 — "wire multi-token request
// advancement". Each test asserts both `generated_token_count` (generated
// length) and the logical KV length (`batch.kv_inputs.class0().cache_lengths[0]`
// from the subsequent `construct_batch`), which equals
// `prompt_tokens.len() + generated_tokens.len() - 1` once decoding starts.
//
// Existing tests (`multi_token_result_appends_all_tokens`,
// `multi_token_eos_in_middle`, `multi_token_hits_max_tokens`,
// `multi_token_eos_first_terminates_immediately`) cover the token-content
// correctness. The four tests below add the spec-flavored framing and the
// logical-KV-length assertions that the existing tests omit, plus the
// EOS-at-true-middle case (existing `multi_token_eos_in_middle` has EOS
// only as the LAST token, not mid-vector).

// SD-POC T12-a: one-token normal result — generated length +1, logical KV +1.
#[test]
fn advance_one_token_increments_generated_and_kv_length() {
    let mut sched = new_scheduler();
    // 3-token prompt, max 10 new tokens.
    sched.enqueue(make_request(1, &[10, 20, 30], 10));

    let pb = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(pb, &[100]));
    // After prefill + 1 token: generated=1, logical KV = 3+1-1 = 3.
    assert_eq!(sched.generated_token_count(RequestId(1)), 1);

    let db = sched.construct_batch().expect("decode");
    // cache_lengths is derived from req.cached_token_count() = prompt+gen-1.
    assert_eq!(
        db.kv_inputs.class0().cache_lengths[0],
        3,
        "logical KV after 1 token"
    );

    // Advance one more token and verify both counters move by 1.
    sched.advance(&run_result(db, &[101]));
    assert_eq!(sched.generated_token_count(RequestId(1)), 2);

    let db2 = sched.construct_batch().expect("decode 2");
    assert_eq!(
        db2.kv_inputs.class0().cache_lengths[0],
        4,
        "logical KV after 2 tokens"
    );
}

// SD-POC T12-b: multi-token spec result (k+1 = 3 accepted drafts + bonus) —
// generated length +3, logical KV +3, request not terminated (under max).
#[test]
fn advance_multi_token_spec_increments_generated_and_kv_length() {
    let mut sched = new_scheduler();
    // 3-token prompt, max 20 new tokens so we stay below the cap.
    sched.enqueue(make_request(1, &[10, 20, 30], 20));

    let pb = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(pb, &[100]));
    // After prefill: generated=1, logical KV = 3+1-1 = 3.

    let db = sched.construct_batch().expect("decode");

    // Feed a 3-token spec result (no EOS, below max).
    let mut multi = ExecutionResult {
        batch: db,
        sampled_tokens: SmallVec::new(),
        ..Default::default()
    };
    let mut v: SmallVec<[SampledToken; 4]> = SmallVec::new();
    v.extend([200, 201, 202].map(SampledToken::new)); // 3 accepted tokens
    multi.sampled_tokens.push(v);
    sched.advance(&multi);

    // generated grows by 3: 1 (prefill) + 3 = 4.
    assert_eq!(
        sched.generated_token_count(RequestId(1)),
        4,
        "generated length after 3-token spec commit"
    );

    // logical KV = 3 + 4 - 1 = 6, confirmed via the next batch.
    let db2 = sched.construct_batch().expect("next decode");
    assert_eq!(
        db2.kv_inputs.class0().cache_lengths[0],
        6,
        "logical KV after 3-token spec commit"
    );

    // Request must still be live (not terminated).
    assert!(sched.has_work());
}

// SD-POC T12-c: EOS at a true MIDDLE position — `[a, EOS, c]` — stops after EOS;
// trailing token `c` is NOT appended; request terminates.
// (Existing `multi_token_eos_in_middle` has EOS as the LAST element;
// `multi_token_eos_first_terminates_immediately` has it at index 0.
// This test covers the genuinely middle case: index 1 of 3.)
#[test]
fn advance_eos_at_middle_position_stops_before_trailing_tokens() {
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[1, 2, 3], 20));

    let pb = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(pb, &[100]));
    // After prefill: generated = [100], len = 1.

    let db = sched.construct_batch().expect("decode");
    let mut multi = ExecutionResult {
        batch: db,
        sampled_tokens: SmallVec::new(),
        ..Default::default()
    };
    let mut v: SmallVec<[SampledToken; 4]> = SmallVec::new();
    // EOS (128001) is at index 1; 999 must not be appended.
    v.extend([200, 128001, 999].map(SampledToken::new));
    multi.sampled_tokens.push(v);
    sched.advance(&multi);

    // Request must be terminated.
    assert!(
        !sched.has_work(),
        "request should be done after mid-vector EOS"
    );

    // Result must be exactly [100, 200, 128001]; 999 dropped.
    let tokens = sched
        .poll_result(RequestId(1))
        .expect("result should be available");
    assert_eq!(
        tokens,
        vec![100, 200, 128001],
        "trailing token after EOS must not appear in result"
    );
}

// SD-POC T12-d: max-token truncation with a multi-token spec row — appends only up
// to `max_new_tokens`, no over-generation; logical KV reflects the
// committed count, not the full row length.
#[test]
fn advance_multi_token_truncates_at_max_and_kv_length_matches() {
    let mut sched = new_scheduler();
    // 3-token prompt, max 2 new tokens.
    sched.enqueue(make_request(1, &[1, 2, 3], 2));

    let pb = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(pb, &[100]));
    // After prefill: generated = [100], len = 1. max=2, so 1 more allowed.

    let db = sched.construct_batch().expect("decode");
    let mut multi = ExecutionResult {
        batch: db,
        sampled_tokens: SmallVec::new(),
        ..Default::default()
    };
    let mut v: SmallVec<[SampledToken; 4]> = SmallVec::new();
    v.extend([200, 201, 202].map(SampledToken::new)); // 3 tokens, but only 1 fits
    multi.sampled_tokens.push(v);
    sched.advance(&multi);

    // Request terminates; only [100, 200] should be in the result.
    assert!(
        !sched.has_work(),
        "request should be done after max-token hit"
    );
    // Check generated_token_count BEFORE poll_result (poll_result removes
    // from completed_results, making the count invisible afterward).
    assert_eq!(
        sched.generated_token_count(RequestId(1)),
        2,
        "generated length must equal max_new_tokens cap"
    );
    let tokens = sched.poll_result(RequestId(1)).expect("result available");
    assert_eq!(
        tokens,
        vec![100, 200],
        "only tokens up to max_new_tokens should be committed"
    );
}

#[test]
fn multi_token_result_appends_all_tokens() {
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[1, 2, 3, 4, 5], 10));

    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[100]));

    // Multi-token decode: 3 tokens accepted.
    let b2 = sched.construct_batch().expect("decode");
    let mut multi = ExecutionResult {
        batch: b2,
        sampled_tokens: SmallVec::new(),
        ..Default::default()
    };
    let mut v: SmallVec<[SampledToken; 4]> = SmallVec::new();
    v.extend([200, 201, 202].map(SampledToken::new));
    multi.sampled_tokens.push(v);
    sched.advance(&multi);
    assert_eq!(sched.generated_token_count(RequestId(1)), 4);

    // One more single-token decode.
    let b3 = sched.construct_batch().expect("decode 2");
    sched.advance(&run_result(b3, &[203]));
    assert_eq!(sched.generated_token_count(RequestId(1)), 5);
}

#[test]
fn multi_token_eos_in_middle() {
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[1, 2, 3], 20));

    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[100]));

    // Multi-token with EOS (128001) as last.
    let b2 = sched.construct_batch().expect("decode");
    let mut multi = ExecutionResult {
        batch: b2,
        sampled_tokens: SmallVec::new(),
        ..Default::default()
    };
    let mut v: SmallVec<[SampledToken; 4]> = SmallVec::new();
    v.extend([200, 201, 128001].map(SampledToken::new));
    multi.sampled_tokens.push(v);
    sched.advance(&multi);

    assert!(!sched.has_work());
    let tokens = sched.poll_result(RequestId(1)).expect("result");
    assert_eq!(tokens, vec![100, 200, 201, 128001]);
}

#[test]
fn multi_token_hits_max_tokens() {
    // Diverges from the C++ test, which appends ALL tokens then
    // checks max-tokens. The Rust port stops appending at the
    // max-tokens boundary so the request never over-generates.
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[1, 2, 3], 3));

    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[100]));
    // After prefill: generated = [100], len=1. max=3, so 2 more allowed.

    let b2 = sched.construct_batch().expect("decode");
    let mut multi = ExecutionResult {
        batch: b2,
        sampled_tokens: SmallVec::new(),
        ..Default::default()
    };
    let mut v: SmallVec<[SampledToken; 4]> = SmallVec::new();
    v.extend([200, 201, 202].map(SampledToken::new)); // 3 more in one decode result
    multi.sampled_tokens.push(v);
    sched.advance(&multi);

    assert!(!sched.has_work());
    let tokens = sched.poll_result(RequestId(1)).expect("result");
    // Exactly 3 tokens: [100, 200, 201]. The 3rd "202" is dropped
    // because max-tokens was hit after 201.
    assert_eq!(tokens, vec![100, 200, 201]);
}

#[test]
fn multi_token_eos_first_terminates_immediately() {
    // Rust-specific test for the boundary-stop behavior: if the EOS
    // appears mid-vector, later tokens must NOT be appended or
    // streamed.
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[1, 2, 3], 20));

    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[100]));

    let b2 = sched.construct_batch().expect("decode");
    let mut multi = ExecutionResult {
        batch: b2,
        sampled_tokens: SmallVec::new(),
        ..Default::default()
    };
    let mut v: SmallVec<[SampledToken; 4]> = SmallVec::new();
    v.extend([128001, 999, 1000].map(SampledToken::new)); // EOS at index 0
    multi.sampled_tokens.push(v);
    sched.advance(&multi);

    assert!(!sched.has_work());
    let tokens = sched.poll_result(RequestId(1)).expect("result");
    // Only [100, 128001] — the 999 and 1000 are never appended.
    assert_eq!(tokens, vec![100, 128001]);
}

// ---- Streams concurrency safety -------------------------------------------

#[test]
fn streams_concurrency_safe() {
    // Port of SchedulerTest::StreamsConcurrencySafe. Submitter thread
    // enqueues via Arc<RequestManager> while this thread
    // owns the Scheduler and runs construct_batch/advance.
    use std::{
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        thread,
        time::{Duration, Instant},
    };

    use engine_core::async_token_stream::AsyncTokenStream;

    let mut config = base_config();
    config.max_batch_size = 64;
    let model = llama_3_1_8b();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, None);
    let request_mgr = sched.request_manager();

    let advanced = Arc::new(AtomicUsize::new(0));

    const NUM_REQUESTS: u64 = 500;
    let submitter = {
        let request_mgr = Arc::clone(&request_mgr);
        thread::spawn(move || {
            for id in 1..=NUM_REQUESTS {
                let mut req = make_request(id, &[1, 2, 3], 1);
                req.stream = Some(Arc::new(AsyncTokenStream::new(RequestId(id))));
                request_mgr.enqueue(req);
                if id % 4 == 0 {
                    thread::yield_now();
                }
            }
        })
    };

    // This thread drives the scheduler: run until all 500 done or 5s pass.
    let deadline = Instant::now() + Duration::from_secs(5);
    while advanced.load(Ordering::Relaxed) < NUM_REQUESTS as usize && Instant::now() < deadline {
        match sched.construct_batch() {
            None => {
                thread::yield_now();
                continue;
            }
            Some(batch) => {
                let n = batch.sequences.len();
                let mut result = ExecutionResult {
                    batch,
                    sampled_tokens: SmallVec::new(),
                    ..Default::default()
                };
                for _ in 0..n {
                    let mut v: SmallVec<[SampledToken; 4]> = SmallVec::new();
                    v.push(SampledToken::new(128_001)); // EOS to terminate
                    result.sampled_tokens.push(v);
                }
                sched.advance(&result);
                advanced.fetch_add(n, Ordering::Relaxed);
            }
        }
    }

    submitter.join().expect("submitter join");

    assert_eq!(advanced.load(Ordering::Relaxed), NUM_REQUESTS as usize);
}

// ---- prepare_batch_inputs --------------------------------------------------

#[test]
fn batch_inputs_tokens_single_prefill() {
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[10, 20, 30], 5));

    let batch = sched.construct_batch().expect("batch");
    assert!(batch.is_prefill());
    assert_eq!(batch.tokens.as_slice(), &[10, 20, 30]);
    assert_eq!(batch.row_offsets.as_slice(), &[0, 3]);
}

#[test]
fn batch_inputs_tokens_single_decode() {
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[10, 20, 30], 5));
    let pb = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(pb, &[42]));

    let db = sched.construct_batch().expect("decode");
    assert!(db.is_decode());
    assert_eq!(db.tokens.as_slice(), &[42]);
    assert_eq!(db.row_offsets.as_slice(), &[0, 1]);
}

#[test]
fn batch_inputs_row_offsets_ragged_multi_prefill() {
    let mut config = base_config();
    config.max_batch_size = 8;
    let model = llama_3_1_8b();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    use engine_sched::DefaultSchedulingPolicy;
    let mut sched = new_sched(config, model, kv, Some(DefaultSchedulingPolicy::default()));

    sched.enqueue(make_request(1, &[10, 20, 30], 5));
    sched.enqueue(make_request(2, &[40, 50, 60, 70], 5));

    let batch = sched.construct_batch().expect("batch");
    assert_eq!(batch.batch_size(), 2);
    assert!(batch.is_prefill());
    assert_eq!(batch.tokens.len(), 7);
    assert_eq!(batch.row_offsets.as_slice(), &[0, 3, 7]);
    assert_eq!(batch.tokens.as_slice(), &[10, 20, 30, 40, 50, 60, 70]);
}

#[test]
fn batch_inputs_row_offsets_multi_decode() {
    let mut config = base_config();
    config.max_batch_size = 8;
    let model = llama_3_1_8b();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, None);

    sched.enqueue(make_request(1, &[1, 2], 10));
    sched.enqueue(make_request(2, &[3, 4], 10));

    let prefill = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(prefill, &[100, 200]));

    let decode = sched.construct_batch().expect("decode");
    assert!(decode.is_decode());
    assert_eq!(decode.batch_size(), 2);
    assert_eq!(decode.tokens.len(), 2);
    assert_eq!(decode.row_offsets.as_slice(), &[0, 1, 2]);
}

#[test]
fn batch_inputs_kv_cache_lengths_after_prefill() {
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[10, 20, 30], 10));

    let pb = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(pb, &[42]));

    let db = sched.construct_batch().expect("decode");
    assert!(db.is_decode());
    assert_eq!(db.kv_inputs.class0().cache_lengths.len(), 1);
    assert_eq!(db.kv_inputs.class0().cache_lengths[0], 3);
}

// ---- Prefix cache integration (uses real engine-kv::KVCacheManager) -------

// ---- Grammar enforcement ----------------------------------------------------
//
// The scheduler must fail loud on grammar errors: a grammar that fails
// to compile rejects the request (InvalidGrammar on its stream), and a
// mask failure or dead parser state mid-generation force-terminates the
// one sequence (GrammarEnforcementFailed) without disturbing the rest
// of the batch. No code path may sample unconstrained while a grammar
// is attached.

/// The small synthetic vocabulary a grammar fixture masks over: `<pad>` at 0,
/// `<eos>` at 1 (which `grammar_model()`'s EOS points at), then one id per char
/// of `chars` from 2 up. Byte-level, so a token's bytes are its character.
fn byte_vocab(chars: &str) -> formatspec_engine::VocabInfo {
    use formatspec_engine::{TokenId, VocabInfo, VocabSize};
    let mut encoded_vocab = vec![b"<pad>".to_vec(), b"<eos>".to_vec()];
    encoded_vocab.extend(chars.chars().map(|c| c.to_string().into_bytes()));
    let vocab_size = VocabSize(u32::try_from(encoded_vocab.len()).expect("a small vocabulary"));
    VocabInfo {
        encoded_vocab,
        vocab_size,
        eos_token_ids: vec![TokenId(1)],
        specials: vec![
            (TokenId(0), b"<pad>".to_vec()),
            (TokenId(1), b"<eos>".to_vec()),
        ],
    }
}

/// The wire frame a request carries for a grammar forcing `tokens` in order.
/// Compiled by the same production backend a served request uses; a grammar over
/// token ids keeps the fixture free of a tokenizer that spells out documents.
fn seq_grammar(tokens: &[u32]) -> String {
    serde_json::to_string(&formatspec_engine::token_seq_spec(tokens)).expect("serializes")
}

/// The workhorse grammar: token `a` then token `b`, then accepting.
fn ab_grammar() -> String {
    seq_grammar(&[2, 3])
}

/// A grammar the backend refuses: an edge id past the fixture's vocabulary. The
/// request drove it, so it routes to the client as an invalid grammar.
fn uncompilable_grammar() -> String {
    seq_grammar(&[9999])
}

/// A JSON-schema grammar over a vocabulary that cannot spell JSON past `{`: the
/// first token is forced, and the state after it allows nothing.
fn dead_after_one_token_grammar() -> String {
    schema_grammar(&serde_json::json!({
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
    }))
}

/// A JSON-schema grammar no token in the fixture can start.
fn dead_at_first_token_grammar() -> String {
    schema_grammar(&serde_json::json!({"type": "string"}))
}

fn schema_grammar(schema: &serde_json::Value) -> String {
    let document = serde_json::json!({
        "type": "structural_tag",
        "format": {
            "type": "json_schema",
            "json_schema": schema,
            "any_whitespace": false,
            "separators": [",", ":"],
        },
    });
    serde_json::to_string(&formatspec_engine::GrammarPayload::Xgrammar {
        schema_version: formatspec_engine::XGRAMMAR_SCHEMA_VERSION,
        tag: formatspec_engine::StructuralTag::from_value(&document),
        gate: formatspec_engine::Gate::default(),
    })
    .expect("serializes")
}

/// Model params whose first EOS token (1) matches `byte_vocab`'s `<eos>`, which
/// the grammar backend takes from the model config.
fn grammar_model() -> ModelParams {
    let mut model = llama_3_1_8b();
    model.eos_token_ids = smallvec![1];
    model
}

fn grammar_scheduler() -> Scheduler {
    let config = base_config();
    let model = grammar_model();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, None);
    sched.set_grammar_cache(engine_sched::grammar_cache_for(&byte_vocab("abc{|"), 8));
    sched
}

/// The grammar answers for every id that ends the turn, not just the first: an id
/// outside its alphabet is permitted at every position, so a constrained answer
/// could stop mid-document with nothing reporting a rejection.
#[test]
fn grammar_enforcement_covers_every_eos_id() {
    let mut model = grammar_model();
    model.eos_token_ids = smallvec![1, 106, 50];
    assert_eq!(
        engine_sched::grammar_eos_tokens(&model.eos_token_ids),
        vec![1, 106, 50]
    );
}

/// A model that declares none still yields an id, because the backend needs one.
#[test]
fn a_model_without_an_eos_id_still_builds_a_grammar() {
    let mut model = grammar_model();
    model.eos_token_ids = smallvec![];
    assert_eq!(
        engine_sched::grammar_eos_tokens(&model.eos_token_ids),
        vec![0]
    );
}

/// Request with a grammar, EOS = 1 (the grammar EOS), and an attached
/// stream so tests can observe terminal errors. Enforcement is empty:
/// the grammar applies from the first generated token.
fn make_grammar_request(
    id: u64,
    prompt: &[i64],
    max_new: usize,
    grammar: &str,
) -> (Request, std::sync::Arc<AsyncTokenStream>) {
    let stream = std::sync::Arc::new(AsyncTokenStream::new(RequestId(id)));
    let mut req = make_request(id, prompt, max_new);
    req.eos_token_ids = smallvec![1];
    req.grammar = Some(grammar.into());
    req.stream = Some(std::sync::Arc::clone(&stream));
    (req, stream)
}

/// [`make_grammar_request`] whose frame carries a gate: generation is free-form
/// until a suspend or trigger token appears.
fn make_enforced_request(
    id: u64,
    prompt: &[i64],
    max_new: usize,
    grammar: &str,
    suspend: &[i64],
    trigger: &[i64],
) -> (Request, std::sync::Arc<AsyncTokenStream>) {
    let ids = |raw: &[i64]| -> Vec<formatspec_engine::TokenId> {
        raw.iter()
            .map(|&id| formatspec_engine::TokenId(u32::try_from(id).expect("a token id")))
            .collect()
    };
    let mut payload = formatspec_engine::GrammarPayload::from_slice(grammar.as_bytes())
        .expect("the fixture frame is readable");
    let formatspec_engine::GrammarPayload::Xgrammar { ref mut gate, .. } = payload;
    gate.suspend_until = ids(suspend);
    gate.trigger = ids(trigger);
    let gated = payload.to_wire().expect("fits the wire");
    make_grammar_request(id, prompt, max_new, &gated)
}

#[test]
fn grammar_lifecycle_masked_sampling_and_cleanup() {
    let mut sched = grammar_scheduler();
    // Empty enforcement: the grammar is active from the very first
    // generated token (pure json_schema case).
    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    // Prefill output token is masked: only "a" (2) starts the grammar.
    let b1 = sched.construct_batch().expect("prefill");
    let mask = b1.sequences[0].token_mask.as_ref().expect("prefill mask");
    assert!(allowed(mask, 2), "'a' starts the grammar");
    assert!(!allowed(mask, 3) && !allowed(mask, 4), "'b' / 'c' do not");
    sched.advance(&run_result(b1, &[2]));

    // Decode: only the continuation "b" (3) is allowed.
    let b2 = sched.construct_batch().expect("decode");
    let mask = b2.sequences[0].token_mask.as_ref().expect("decode mask");
    assert!(allowed(mask, 3), "'b' continues the grammar");
    assert!(!allowed(mask, 2) && !allowed(mask, 4), "'a' / 'c' do not");
    sched.advance(&run_result(b2, &[3]));

    // Grammar accepted; the next mask must permit EOS (token 1).
    let b3 = sched.construct_batch().expect("decode 2");
    let mask = b3.sequences[0].token_mask.as_ref().expect("accepting mask");
    assert!(allowed(mask, 1), "EOS allowed in the accepting state");
    sched.advance(&run_result(b3, &[1]));

    // Clean termination: no error, all state released.
    assert!(stream.is_done());
    assert!(
        stream.error().is_none(),
        "clean stop must not carry an error"
    );
    // DISTINF-198: a streaming request delivers through its stream, which is
    // the authoritative output; it retains no pollable result.
    assert_eq!(stream.drain_all(), vec![2, 3, 1]);
    assert!(sched.poll_result(RequestId(1)).is_none());
    assert_eq!(sched.active_request_count(), 0);
    assert!(!sched.has_work());
}

/// A served request emits a schema-valid JSON object, token by token, through
/// the real path: an xgrammar-compiled JSON schema, a byte-level vocabulary, and
/// the mask the scheduler hands the executor on every step. What comes out is the
/// document the schema describes, and nothing else was reachable at any step.
#[test]
fn a_constrained_request_emits_a_schema_valid_json_object() {
    // Byte-level surfaces, so each token's bytes are the character itself and the
    // document below is also the token sequence.
    const OPEN: i64 = 2;
    const CLOSE: i64 = 3;
    const QUOTE: i64 = 4;
    const COLON: i64 = 5;
    const A: i64 = 7;
    const X: i64 = 8;
    const EOS: i64 = 1;
    let config = base_config();
    let model = grammar_model();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, None);
    sched.set_grammar_cache(engine_sched::grammar_cache_for(&byte_vocab(JSON_CHARS), 8));

    let grammar = schema_grammar(&serde_json::json!({
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
    }));
    let (req, stream) = make_grammar_request(1, &[10, 101], 16, &grammar);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    // `{"a":"x"}` — an object with the one required property, then the end token.
    let document = [OPEN, QUOTE, A, QUOTE, COLON, QUOTE, X, QUOTE, CLOSE];
    for (step, &token) in document.iter().enumerate() {
        let batch = sched.construct_batch().expect("a batch every step");
        let mask = batch.sequences[0]
            .token_mask
            .as_ref()
            .expect("every step of an enforcing row is masked");
        let id = |token: i64| usize::try_from(token).expect("small id");
        assert!(allowed(mask, id(token)), "step {step} must admit {token}");
        if step == 0 {
            // An object starts, so nothing else is reachable here.
            assert!(!allowed(mask, id(A)), "a bare letter cannot open an object");
            assert!(!allowed(mask, id(EOS)), "nor can the request stop here");
        }
        sched.advance(&run_result(batch, &[token]));
    }

    // The document is complete, so the grammar now allows stopping.
    let batch = sched.construct_batch().expect("accepting step");
    let mask = batch.sequences[0].token_mask.as_ref().expect("masked");
    assert!(
        allowed(mask, usize::try_from(EOS).expect("small id")),
        "a complete document may stop"
    );
    sched.advance(&run_result(batch, &[EOS]));

    assert!(stream.is_done());
    assert!(stream.error().is_none(), "{:?}", stream.error());
    let emitted = stream.drain_all();
    assert_eq!(emitted, [document.as_slice(), &[EOS]].concat());
    assert_eq!(sched.active_request_count(), 0);
}

/// The characters a JSON document in these fixtures is spelled from, so a
/// document reads as its own token sequence and a forced span has exactly one
/// spelling.
const JSON_CHARS: &str = "{}\":,ax";

/// A gated row writes prose under no constraint at all, and the trigger token
/// turns enforcement on for good. The flip is what has to be exact: nothing may
/// be masked before the trigger, and nothing may go unmasked after it.
#[test]
fn a_gated_row_samples_freely_until_the_trigger_then_emits_a_complete_call() {
    const OPEN: i64 = 2;
    const CLOSE: i64 = 3;
    const QUOTE: i64 = 4;
    const COLON: i64 = 5;
    const A: i64 = 7;
    const X: i64 = 8;
    const EOS: i64 = 1;

    // Free prose, then the token that opens the call, then the one character of
    // the argument value and the quote that ends it. Everything else is the
    // grammar's.
    let free = [X, X, OPEN, X, QUOTE];

    let config = base_config();
    let model = grammar_model();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, None);
    let vocab = byte_vocab(JSON_CHARS);
    // The grammar's vocabulary, not the model's. A mask is padded out to the
    // model's, and whether the padding reads as forbidden is not this claim.
    let grammar_vocab = usize::try_from(vocab.vocab_size.get()).expect("a small vocabulary");
    sched.set_grammar_cache(engine_sched::grammar_cache_for(&vocab, 8));

    // `additionalProperties` closed, so `{` really does force `"a":"`.
    let grammar = schema_grammar(&serde_json::json!({
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
        "additionalProperties": false,
    }));
    let (req, stream) = make_enforced_request(1, &[10, 101], 24, &grammar, &[], &[OPEN]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let mut choices = free.iter();
    let mut seen_trigger = false;
    let mut masked_before_trigger = false;
    let mut unmasked_after_trigger = false;
    while let Some(batch) = sched.construct_batch() {
        let token = match batch.sequences[0].token_mask.as_ref() {
            // Suspended: no constraint.
            None => {
                unmasked_after_trigger |= seen_trigger;
                *choices.next().expect("a choice for every free step")
            }
            Some(mask) => {
                masked_before_trigger |= !seen_trigger;
                let allowed: Vec<i64> = (0..grammar_vocab)
                    .filter(|&t| allowed(mask, t))
                    .map(|t| i64::try_from(t).expect("small id"))
                    .collect();
                // Where the grammar leaves a choice, take the model's; where it
                // does not, take the one token it left.
                match allowed.as_slice() {
                    [only] => *only,
                    _ => *choices.next().expect("a choice for every free step"),
                }
            }
        };
        seen_trigger |= token == OPEN;
        sched.advance(&run_result(batch, &[token]));
    }

    assert!(choices.next().is_none(), "every choice was reached");
    assert!(stream.is_done() && stream.error().is_none(), "{stream:?}");
    assert!(
        !masked_before_trigger,
        "a step before the trigger carried a mask"
    );
    assert!(
        !unmasked_after_trigger,
        "a step after the trigger carried none"
    );
    assert_eq!(
        stream.drain_all(),
        vec![
            X, X, OPEN, QUOTE, A, QUOTE, COLON, QUOTE, X, QUOTE, CLOSE, EOS
        ],
        "two tokens of prose, then a complete one-property call"
    );
}

#[test]
fn invalid_grammar_rejects_request_with_compile_error() {
    let mut sched = grammar_scheduler();
    let initial_free = sched.free_kv_pages();
    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &uncompilable_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    assert!(
        sched.construct_batch().is_none(),
        "failed request never reaches a batch"
    );
    assert!(stream.is_done());
    match stream.error() {
        Some(StreamError::InvalidGrammar(msg)) => {
            assert!(!msg.is_empty(), "compile error text is propagated");
        }
        other => panic!("expected InvalidGrammar, got {other:?}"),
    }
    assert_eq!(sched.free_kv_pages(), initial_free, "KV pages released");
    assert_eq!(sched.active_request_count(), 0);
    // DISTINF-198: a streaming request retains no pollable result; the
    // rejection is delivered on the stream (is_done + InvalidGrammar error,
    // asserted above), so the consumer doesn't hang.
    assert!(sched.poll_result(RequestId(1)).is_none());
    assert!(
        stream.drain_all().is_empty(),
        "rejected request streamed no tokens"
    );
}

#[test]
fn malformed_grammar_frame_ends_the_stream_with_enforcement_failed() {
    let mut sched = grammar_scheduler();
    let initial_free = sched.free_kv_pages();
    let (req, stream) = make_grammar_request(1, &[10, 101], 8, "not a wire frame");
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    assert!(
        sched.construct_batch().is_none(),
        "failed request never reaches a batch"
    );
    assert!(stream.is_done());
    match stream.error() {
        Some(StreamError::GrammarEnforcementFailed(msg)) => {
            assert!(!msg.is_empty(), "decode error text is propagated");
        }
        other => panic!("expected GrammarEnforcementFailed, got {other:?}"),
    }
    assert_eq!(sched.free_kv_pages(), initial_free, "KV pages released");
    assert_eq!(sched.active_request_count(), 0);
    assert!(sched.poll_result(RequestId(1)).is_none());
    assert!(
        stream.drain_all().is_empty(),
        "rejected request streamed no tokens"
    );
}

#[test]
fn dead_state_terminates_only_the_constrained_sequence() {
    let mut sched = grammar_scheduler();
    // req1's schema forces `{` and then needs a `"` no token spells, so its
    // matcher dead-ends after one token. req2 is unconstrained.
    let (req1, stream1) = make_grammar_request(1, &[10, 101], 8, &dead_after_one_token_grammar());
    sched.enqueue(req1);
    sched.enqueue(make_request(2, &[30, 40], 8));
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert_eq!(b1.batch_size(), 2);
    sched.advance(&run_result(b1, &[5, 50]));

    // req1's next mask has no allowed token → force-terminated; the
    // unconstrained request keeps decoding in the same batch.
    let b2 = sched.construct_batch().expect("decode");
    assert_eq!(b2.batch_size(), 1, "only the unconstrained request remains");
    assert_eq!(b2.sequences[0].id, RequestId(2));
    assert!(stream1.is_done());
    assert!(
        matches!(
            stream1.error(),
            Some(StreamError::GrammarEnforcementFailed(_))
        ),
        "dead state is an enforcement failure: {:?}",
        stream1.error()
    );

    // The surviving request completes normally.
    sched.advance(&run_result(b2, &[128001]));
    assert_eq!(
        sched.poll_result(RequestId(2)).expect("req2 result"),
        vec![50, 128001]
    );
    assert!(!sched.has_work());
}

#[test]
fn prefill_dead_state_fails_before_sampling() {
    let mut sched = grammar_scheduler();
    // No vocab token can open a JSON string: the very first mask is empty and
    // the request must fail before anything is sampled.
    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &dead_at_first_token_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    assert!(sched.construct_batch().is_none());
    assert!(stream.is_done());
    assert!(
        matches!(
            stream.error(),
            Some(StreamError::GrammarEnforcementFailed(_))
        ),
        "expected enforcement failure: {:?}",
        stream.error()
    );
    assert_eq!(sched.active_request_count(), 0);
}

#[test]
fn grammar_rejected_token_terminates_with_enforcement_error() {
    let mut sched = grammar_scheduler();
    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[2]));

    // Simulated mask violation: the executor returns "c" where the
    // grammar requires "b". The sequence must terminate with an error,
    // never continue unconstrained.
    let b2 = sched.construct_batch().expect("decode");
    sched.advance(&run_result(b2, &[4]));

    assert!(stream.is_done());
    assert!(
        matches!(
            stream.error(),
            Some(StreamError::GrammarEnforcementFailed(_))
        ),
        "expected enforcement failure: {:?}",
        stream.error()
    );
    assert_eq!(sched.active_request_count(), 0);
    assert!(!sched.has_work());
}

#[test]
fn grammar_failed_mid_decode_finalizes_tracker() {
    // Same path as `grammar_rejected_token_terminates_with_enforcement_error`
    // (`AdvanceOutcome::GrammarFailed` -> `finish_sequence_with_error`), but
    // asserts the tracker itself is finalized, not just the stream.
    let mut sched = grammar_scheduler();
    let (mut req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    let tracker = std::sync::Arc::new(engine_core::RequestTracker::new());
    req.tracker = Some(std::sync::Arc::clone(&tracker));
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[2]));
    let b2 = sched.construct_batch().expect("decode");
    sched.advance(&run_result(b2, &[4]));

    assert!(stream.is_done());
    assert!(
        matches!(
            stream.error(),
            Some(StreamError::GrammarEnforcementFailed(_))
        ),
        "expected enforcement failure: {:?}",
        stream.error()
    );
    assert!(
        tracker.total_time_ms().is_some(),
        "GrammarFailed termination must finish_request() on the tracker"
    );
}

#[test]
fn suspend_token_from_prefill_output_activates_grammar() {
    let mut sched = grammar_scheduler();
    // suspend=[6]; the prompt ends with neither list's token so decode
    // starts suspended, and the prefill output token may be the suspend
    // delimiter, activating the grammar for every subsequent decode step.
    let (req, stream) = make_enforced_request(1, &[10, 100], 8, &ab_grammar(), &[6], &[]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert!(
        b1.sequences[0].token_mask.is_none(),
        "no mask inside the thought channel"
    );
    sched.advance(&run_result(b1, &[6]));

    // Thought closed by the prefill output token → decode is masked.
    let b2 = sched.construct_batch().expect("decode");
    let mask = b2.sequences[0].token_mask.as_ref().expect("active mask");
    assert!(allowed(mask, 2), "'a' starts the grammar");
    assert!(!allowed(mask, 3) && !allowed(mask, 4), "'b' / 'c' do not");
    sched.advance(&run_result(b2, &[2]));

    let b3 = sched.construct_batch().expect("decode 2");
    let mask = b3.sequences[0].token_mask.as_ref().expect("decode mask");
    assert!(allowed(mask, 3), "'b' continues the grammar");
    sched.advance(&run_result(b3, &[3]));
    let b4 = sched.construct_batch().expect("decode 3");
    sched.advance(&run_result(b4, &[1]));

    assert!(stream.is_done());
    assert!(stream.error().is_none());
    // DISTINF-198: streaming output is the stream; no pollable result.
    assert_eq!(stream.drain_all(), vec![6, 2, 3, 1]);
    assert!(sched.poll_result(RequestId(1)).is_none());
}

#[test]
fn suspended_gate_passes_free_tokens_until_suspend_token() {
    let mut sched = grammar_scheduler();
    // FSM row "suspend set, trigger empty": free until a suspend token;
    // free-form tokens (even outside the grammar's alphabet) are
    // unconstrained and not fed to the parser.
    let (req, stream) = make_enforced_request(1, &[10, 20], 8, &ab_grammar(), &[6], &[]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert!(
        b1.sequences[0].token_mask.is_none(),
        "no mask while suspended"
    );
    sched.advance(&run_result(b1, &[100]));

    // Free-form content is unconstrained and not fed to the parser.
    let b2 = sched.construct_batch().expect("decode");
    assert!(b2.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b2, &[4]));
    let b3 = sched.construct_batch().expect("decode 2");
    assert!(b3.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b3, &[6]));

    // Suspend delimiter seen → grammar active from the next decode step,
    // starting at the grammar's first token: the delimiter was not fed.
    let b4 = sched.construct_batch().expect("decode 3");
    let mask = b4.sequences[0].token_mask.as_ref().expect("active mask");
    assert!(allowed(mask, 2), "'a' starts the grammar");
    sched.advance(&run_result(b4, &[2]));
    assert!(stream.error().is_none());
}

#[test]
fn empty_enforcement_enforces_from_first_token() {
    let mut sched = grammar_scheduler();
    // FSM row "both empty": enforce from token 0. The prefill output
    // token is masked and fed to the parser regardless of how the
    // prompt ends.
    let (req, stream) = make_grammar_request(1, &[10, 20], 8, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    let mask = b1.sequences[0].token_mask.as_ref().expect("prefill mask");
    assert!(allowed(mask, 2), "'a' starts the grammar");
    assert!(!allowed(mask, 3) && !allowed(mask, 4), "'b' / 'c' do not");
    sched.advance(&run_result(b1, &[2]));

    // "a" was consumed → only the continuation "b" is allowed.
    let b2 = sched.construct_batch().expect("decode");
    let mask = b2.sequences[0].token_mask.as_ref().expect("decode mask");
    assert!(allowed(mask, 3), "'b' continues the grammar");
    assert!(!allowed(mask, 2) && !allowed(mask, 4), "'a' / 'c' do not");
    sched.advance(&run_result(b2, &[3]));
    let b3 = sched.construct_batch().expect("decode 2");
    sched.advance(&run_result(b3, &[1]));

    assert!(stream.is_done());
    assert!(stream.error().is_none());
    // DISTINF-198: streaming output is the stream; no pollable result.
    assert_eq!(stream.drain_all(), vec![2, 3, 1]);
    assert!(sched.poll_result(RequestId(1)).is_none());
}

/// An empty gate means the plan already decided there is no free region, so the
/// grammar applies from the prefill output token regardless of the prompt.
#[test]
fn an_ungated_grammar_enforces_from_the_prefill_output_token() {
    let mut sched = grammar_scheduler();
    // The same prompt the gated case uses, to show the prompt is not what decides.
    let (req, stream) = make_enforced_request(1, &[10, 101], 8, &ab_grammar(), &[], &[]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    let mask = b1.sequences[0].token_mask.as_ref().expect("prefill mask");
    assert!(allowed(mask, 2), "'a' starts the grammar");
    assert!(!allowed(mask, 3) && !allowed(mask, 4), "'b' / 'c' do not");
    sched.advance(&run_result(b1, &[2]));
    assert!(stream.error().is_none());
}

#[test]
fn prompt_ending_with_trigger_token_stays_suspended() {
    let mut sched = grammar_scheduler();
    // Only the suspend list participates in prefill-state inference: a
    // prompt ending with a trigger token still starts free; the trigger
    // must be generated to activate enforcement.
    let (req, stream) = make_enforced_request(1, &[10, 2], 8, &ab_grammar(), &[], &[2]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert!(
        b1.sequences[0].token_mask.is_none(),
        "no mask while suspended"
    );
    sched.advance(&run_result(b1, &[2]));

    // Generated trigger fired and was fed to the parser → 'b' continues.
    let b2 = sched.construct_batch().expect("decode");
    let mask = b2.sequences[0].token_mask.as_ref().expect("decode mask");
    assert!(allowed(mask, 3), "'b' continues the grammar");
    assert!(!allowed(mask, 2) && !allowed(mask, 4), "'a' / 'c' do not");
    sched.advance(&run_result(b2, &[3]));
    assert!(stream.error().is_none());
}

#[test]
fn trigger_token_activates_grammar_and_is_fed_to_parser() {
    let mut sched = grammar_scheduler();
    // FSM row "suspend empty, trigger set": free until a trigger token;
    // the trigger activates enforcement and is itself the first token
    // fed to the parser.
    let (req, stream) = make_enforced_request(1, &[10, 20], 8, &ab_grammar(), &[], &[2]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert!(b1.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b1, &[50]));

    let b2 = sched.construct_batch().expect("decode");
    assert!(b2.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b2, &[2]));

    // Trigger 'a' was fed → only the continuation 'b' is allowed.
    let b3 = sched.construct_batch().expect("decode 2");
    let mask = b3.sequences[0].token_mask.as_ref().expect("active mask");
    assert!(allowed(mask, 3), "'b' continues the grammar");
    assert!(!allowed(mask, 2) && !allowed(mask, 4), "'a' / 'c' do not");
    sched.advance(&run_result(b3, &[3]));
    let b4 = sched.construct_batch().expect("decode 3");
    sched.advance(&run_result(b4, &[1]));

    assert!(stream.is_done());
    assert!(stream.error().is_none());
    // DISTINF-198: streaming output is the stream; no pollable result.
    assert_eq!(stream.drain_all(), vec![50, 2, 3, 1]);
    assert!(sched.poll_result(RequestId(1)).is_none());
}

#[test]
fn a_refused_trigger_token_never_reaches_the_stream() {
    let mut sched = grammar_scheduler();
    // A suspended row carries no mask, so its trigger — here deliberately not
    // the grammar's opening token — is the one token the matcher can refuse.
    let (req, stream) = make_enforced_request(1, &[10, 20], 8, &ab_grammar(), &[], &[4]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert!(b1.sequences[0].token_mask.is_none(), "suspended: no mask");
    sched.advance(&run_result(b1, &[50]));

    let b2 = sched.construct_batch().expect("decode");
    assert!(b2.sequences[0].token_mask.is_none(), "still suspended");
    sched.advance(&run_result(b2, &[4]));

    assert!(stream.is_done());
    assert!(
        matches!(
            stream.error(),
            Some(StreamError::GrammarEnforcementFailed(_))
        ),
        "a refused trigger fails the request: {:?}",
        stream.error()
    );
    assert_eq!(
        stream.drain_all(),
        vec![50],
        "the refused token must not be in the delivered stream"
    );
    assert_eq!(sched.active_request_count(), 0);
    assert!(!sched.has_work());
}

#[test]
fn a_refused_trigger_from_prefill_output_never_reaches_the_stream() {
    let mut sched = grammar_scheduler();
    // The same refusal one step earlier: prefill's own output token can be the
    // trigger, and a single-token window does not make it safe.
    let (req, stream) = make_enforced_request(1, &[10, 20], 8, &ab_grammar(), &[], &[4]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert!(b1.sequences[0].token_mask.is_none(), "suspended: no mask");
    sched.advance(&run_result(b1, &[4]));

    assert!(stream.is_done());
    assert!(
        matches!(
            stream.error(),
            Some(StreamError::GrammarEnforcementFailed(_))
        ),
        "a refused trigger fails the request: {:?}",
        stream.error()
    );
    assert!(
        stream.drain_all().is_empty(),
        "the refused token must not be in the delivered stream"
    );
    assert_eq!(sched.active_request_count(), 0);
}

#[test]
fn eos_before_trigger_completes_freely_without_enforcement() {
    let mut sched = grammar_scheduler();
    // FSM row "suspend empty, trigger set": EOS before any trigger means
    // a free completion — no enforcement, no error.
    let (req, stream) = make_enforced_request(1, &[10, 20], 8, &ab_grammar(), &[], &[2]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert!(b1.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b1, &[50]));

    let b2 = sched.construct_batch().expect("decode");
    assert!(b2.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b2, &[1]));

    assert!(stream.is_done());
    assert!(
        stream.error().is_none(),
        "EOS before trigger is a clean stop: {:?}",
        stream.error()
    );
    // DISTINF-198: streaming output is the stream; no pollable result.
    assert_eq!(stream.drain_all(), vec![50, 1]);
    assert!(sched.poll_result(RequestId(1)).is_none());
    assert!(!sched.has_work());
}

#[test]
fn both_lists_suspend_falls_back_to_trigger_gating() {
    let mut sched = grammar_scheduler();
    // FSM row "both set": free during reasoning, watching for either
    // token. The suspend delimiter only ends the reasoning region — it
    // does NOT activate enforcement (matching MAX's reference semantics);
    // generation stays free and trigger-gated.
    let (req, stream) = make_enforced_request(1, &[10, 20], 8, &ab_grammar(), &[6], &[2]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert!(b1.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b1, &[4]));

    let b2 = sched.construct_batch().expect("decode");
    assert!(b2.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b2, &[6]));

    // Suspend arrived but a trigger list is present: still no mask.
    let b3 = sched.construct_batch().expect("decode 2");
    assert!(
        b3.sequences[0].token_mask.is_none(),
        "suspend with a trigger list present must not enforce"
    );
    sched.advance(&run_result(b3, &[4]));
    assert!(stream.error().is_none());
}

#[test]
fn both_lists_suspend_then_trigger_then_enforced() {
    let mut sched = grammar_scheduler();
    // FSM row "both set": after the suspend delimiter ends reasoning, a
    // later trigger activates enforcement and is itself the first token
    // fed to the parser.
    let (req, stream) = make_enforced_request(1, &[10, 20], 8, &ab_grammar(), &[6], &[2]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert!(b1.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b1, &[4]));

    let b2 = sched.construct_batch().expect("decode");
    assert!(b2.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b2, &[6]));

    let b3 = sched.construct_batch().expect("decode 2");
    assert!(b3.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b3, &[2]));

    // Trigger 'a' was fed → only the continuation 'b' is allowed.
    let b4 = sched.construct_batch().expect("decode 3");
    let mask = b4.sequences[0].token_mask.as_ref().expect("active mask");
    assert!(
        allowed(mask, 3),
        "'b' continues the grammar: trigger 'a' was fed"
    );
    assert!(!allowed(mask, 2) && !allowed(mask, 4), "'a' / 'c' do not");
    sched.advance(&run_result(b4, &[3]));
    assert!(stream.error().is_none());
}

#[test]
fn both_lists_trigger_during_reasoning_enforces_and_is_fed() {
    let mut sched = grammar_scheduler();
    // FSM row "both set", trigger before any suspend delimiter (i.e.
    // during the reasoning region): enforcement activates and the
    // trigger is fed — the next mask is the grammar's second token.
    let (req, stream) = make_enforced_request(1, &[10, 20], 8, &ab_grammar(), &[6], &[2]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert!(b1.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b1, &[4]));

    let b2 = sched.construct_batch().expect("decode");
    assert!(b2.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b2, &[2]));

    let b3 = sched.construct_batch().expect("decode 2");
    let mask = b3.sequences[0].token_mask.as_ref().expect("active mask");
    assert!(
        allowed(mask, 3),
        "'b' continues the grammar: trigger 'a' was fed"
    );
    assert!(!allowed(mask, 2) && !allowed(mask, 4), "'a' / 'c' do not");
    sched.advance(&run_result(b3, &[3]));
    assert!(stream.error().is_none());
}

#[test]
fn both_lists_eos_after_suspend_without_trigger_completes_freely() {
    let mut sched = grammar_scheduler();
    // FSM row "both set": the model reasons, ends the reasoning region
    // with the suspend delimiter, answers in free text, and hits EOS
    // without ever emitting a trigger — a clean free completion with no
    // enforcement error.
    let (req, stream) = make_enforced_request(1, &[10, 20], 8, &ab_grammar(), &[6], &[2]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert!(b1.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b1, &[4]));

    let b2 = sched.construct_batch().expect("decode");
    assert!(b2.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b2, &[6]));

    let b3 = sched.construct_batch().expect("decode 2");
    assert!(b3.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b3, &[4]));

    let b4 = sched.construct_batch().expect("decode 3");
    assert!(b4.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b4, &[1]));

    assert!(stream.is_done());
    assert!(
        stream.error().is_none(),
        "EOS after suspend without trigger is a clean stop: {:?}",
        stream.error()
    );
    // DISTINF-198: streaming output is the stream; no pollable result.
    assert_eq!(stream.drain_all(), vec![4, 6, 4, 1]);
    assert!(sched.poll_result(RequestId(1)).is_none());
    assert!(!sched.has_work());
}

#[test]
fn both_lists_prompt_ending_with_suspend_token_stays_trigger_gated() {
    let mut sched = grammar_scheduler();
    // Prefill-phase initialization, FSM row "both set": the Gemma4 chat
    // template ends the prompt with the thought-close (suspend) token.
    // With a trigger list present the request must start trigger-gated
    // free, NOT enforcing.
    let (req, stream) = make_enforced_request(1, &[10, 6], 8, &ab_grammar(), &[6], &[2]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert!(
        b1.sequences[0].token_mask.is_none(),
        "prompt ending with suspend must not enforce when a trigger list is present"
    );
    sched.advance(&run_result(b1, &[4]));

    let b2 = sched.construct_batch().expect("decode");
    assert!(b2.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b2, &[2]));

    // Generated trigger fired and was fed to the parser → 'b' continues.
    let b3 = sched.construct_batch().expect("decode 2");
    let mask = b3.sequences[0].token_mask.as_ref().expect("active mask");
    assert!(
        allowed(mask, 3),
        "'b' continues the grammar: trigger 'a' was fed"
    );
    assert!(!allowed(mask, 2) && !allowed(mask, 4), "'a' / 'c' do not");
    sched.advance(&run_result(b3, &[3]));
    assert!(stream.error().is_none());
}

#[test]
fn invalid_prefill_token_terminates_with_enforcement_error() {
    let mut sched = grammar_scheduler();
    // Simulated mask violation on the prefill output token ("c" where
    // "a" is required) — validated post-hoc, the sequence must terminate
    // with an error rather than continue unconstrained.
    let (req, stream) = make_grammar_request(1, &[10, 20], 8, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[4]));

    assert!(stream.is_done());
    assert!(
        matches!(
            stream.error(),
            Some(StreamError::GrammarEnforcementFailed(_))
        ),
        "expected enforcement failure: {:?}",
        stream.error()
    );
    assert_eq!(sched.active_request_count(), 0);
    assert!(!sched.has_work());
}

#[test]
fn grammar_request_without_a_vocabulary_fails_loudly() {
    // new_scheduler()'s model name resolves no tokenizer, so no vocabulary was
    // recovered and no grammar backend exists. A grammar-bearing request must be
    // rejected, not run unconstrained.
    let mut sched = new_scheduler();
    let (req, stream) = make_grammar_request(1, &[10, 20], 8, &ab_grammar());
    sched.enqueue(req);

    assert!(sched.construct_batch().is_none());
    assert!(stream.is_done());
    assert!(
        matches!(
            stream.error(),
            Some(StreamError::GrammarEnforcementFailed(_))
        ),
        "expected enforcement failure: {:?}",
        stream.error()
    );
    assert_eq!(sched.active_request_count(), 0);
}

#[test]
fn fail_request_finalizes_tracker() {
    // Failed requests still hit `tracker.record_metrics()` at the service
    // layer (see `engine-server/src/service.rs`); `fail_request` must
    // finalize osl/finish itself, mirroring `finish_sequence`, or the
    // service reports a request with no duration/TPOT.
    let mut sched = new_scheduler();
    let (mut req, stream) = make_grammar_request(1, &[10, 20], 8, &ab_grammar());
    let tracker = std::sync::Arc::new(engine_core::RequestTracker::new());
    req.tracker = Some(std::sync::Arc::clone(&tracker));
    sched.enqueue(req);

    assert!(sched.construct_batch().is_none());
    assert!(stream.is_done());

    assert!(
        tracker.total_time_ms().is_some(),
        "fail_request must finish_request() on the tracker"
    );
    assert_eq!(tracker.osl_tokens(), 0);
}

#[test]
fn prefill_admission_records_prefill_start() {
    let mut sched = new_scheduler();
    let mut req = make_request(1, &[10, 20], 1);
    let tracker = std::sync::Arc::new(engine_core::RequestTracker::new());
    req.tracker = Some(std::sync::Arc::clone(&tracker));
    sched.enqueue(req);

    assert!(tracker.prefill_wait_time_ms().is_none());
    sched.construct_batch().expect("prefill");
    assert!(
        tracker.prefill_wait_time_ms().is_some(),
        "construct_batch's prefill admission must call begin_prefill_phase()"
    );
}

#[test]
fn unconstrained_request_unaffected_without_parser_factory() {
    let mut sched = new_scheduler();
    sched.enqueue(make_request(1, &[10, 20], 1));
    let b = sched.construct_batch().expect("prefill");
    assert!(b.sequences[0].token_mask.is_none());
    sched.advance(&run_result(b, &[42]));
    assert_eq!(sched.poll_result(RequestId(1)).expect("result"), vec![42]);
}

/// The client is never re-sent a token it already holds.
#[test]
fn a_preempted_constrained_request_resumes_where_its_matcher_stood() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let config = base_config();
    let model = grammar_model();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, None);
    sched.set_grammar_cache(engine_sched::grammar_cache_for(&byte_vocab("abc{|"), 8));

    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let p1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(p1, &[2])); // 'a' consumed by the matcher

    // Preempting the row with recompute keeps the matcher that consumed the
    // 'a' along with the token itself.
    let preempted_before = sched.total_preemptions();
    sched.preempt_for_test(RequestId(1));
    assert!(sched.total_preemptions() > preempted_before, "preempted it");

    let p2 = sched.construct_batch().expect("re-prefill");
    assert!(p2.is_prefill());
    assert_eq!(
        p2.sequences[0].active_tokens.len(),
        3,
        "a recompute resume re-prefills prompt + the generated 'a'",
    );
    let mask = p2.sequences[0]
        .token_mask
        .as_ref()
        .expect("the resumed row is masked");
    assert!(allowed(mask, 3), "the resumed matcher wants 'b' next");
    assert!(
        !allowed(mask, 2),
        "a matcher rebuilt from scratch would ask for 'a' again, and the \
         client would never see the token that replaced it",
    );

    sched.advance(&run_result(p2, &[3])); // 'b' -> accepting
    let d1 = sched.construct_batch().expect("decode");
    sched.advance(&run_result(d1, &[1])); // EOS, which the mask now allows

    assert!(stream.is_done());
    assert!(
        stream.error().is_none(),
        "a matcher-accepted stop token retires the row cleanly: {:?}",
        stream.error()
    );
    assert_eq!(
        stream.drain_all(),
        vec![2, 3, 1],
        "each token exactly once, in order, across the preempt",
    );
    let c = sched.grammar_counters();
    assert_eq!(
        c.request_outcomes(GrammarRequestOutcome::Satisfied),
        1,
        "the replayed matcher saw the whole document and can judge it",
    );
    assert_eq!(
        (
            c.request_outcomes(GrammarRequestOutcome::Aborted),
            c.request_outcomes(GrammarRequestOutcome::Unsatisfied),
        ),
        (0, 0)
    );
}

// ---- Grammar compile cache -------------------------------------

/// Run a constrained request from prefill through grammar EOS so its
/// constraint is created (a cache hit) and then released.
fn run_grammar_request_to_completion(sched: &mut Scheduler, id: u64) {
    let (req, stream) = make_grammar_request(id, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[2]));
    let b2 = sched.construct_batch().expect("decode");
    sched.advance(&run_result(b2, &[3]));
    let b3 = sched.construct_batch().expect("decode 2");
    sched.advance(&run_result(b3, &[1]));
    // DISTINF-198: streaming output is the stream; no pollable result.
    assert_eq!(stream.drain_all(), vec![2, 3, 1]);
    assert!(sched.poll_result(RequestId(id)).is_none());
}

#[test]
fn identical_grammar_compiled_once_then_served_from_cache() {
    let mut sched = grammar_scheduler();

    run_grammar_request_to_completion(&mut sched, 1);
    let (hits1, _misses1, compiles1) = sched.grammar_cache_stats().expect("cache present");
    assert_eq!(compiles1, 1, "first request compiles the grammar once");
    assert_eq!(hits1, 1, "constraint creation is one cache hit");

    // A second request with the identical grammar must reuse the compiled
    // template — no second compile.
    run_grammar_request_to_completion(&mut sched, 2);
    let (hits2, _misses2, compiles2) = sched.grammar_cache_stats().expect("cache present");
    assert_eq!(compiles2, 1, "identical grammar is not recompiled");
    assert_eq!(hits2, 2, "second request is also served from cache");
    assert_eq!(sched.grammar_cache_positive_len(), 1, "single cached entry");
}

#[test]
fn reject_prefill_request_finalizes_tracker() {
    // A grammar that fails to compile is rejected straight out of the
    // prefill queue via `reject_prefill_request`, never reaching
    // `fail_request`. It must finalize the tracker too, or the service's
    // unconditional `record_metrics()` call reports no duration.
    let mut sched = grammar_scheduler();
    let (mut req, stream) = make_grammar_request(1, &[10, 101], 8, &uncompilable_grammar());
    let tracker = std::sync::Arc::new(engine_core::RequestTracker::new());
    req.tracker = Some(std::sync::Arc::clone(&tracker));
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    assert!(sched.construct_batch().is_none());
    assert!(matches!(
        stream.error(),
        Some(StreamError::InvalidGrammar(_))
    ));

    assert!(
        tracker.total_time_ms().is_some(),
        "reject_prefill_request must finish_request() on the tracker"
    );
}

#[test]
fn failed_grammar_is_negative_cached_and_fails_fast() {
    let mut sched = grammar_scheduler();

    let (req1, stream1) = make_grammar_request(1, &[10, 101], 8, &uncompilable_grammar());
    sched.enqueue(req1);
    sched.drain_pending_grammar_compiles();
    assert!(
        sched.construct_batch().is_none(),
        "bad grammar never batches"
    );
    assert!(matches!(
        stream1.error(),
        Some(StreamError::InvalidGrammar(_))
    ));
    let (_, misses1, _) = sched.grammar_cache_stats().expect("cache present");

    // A repeat of the same bad grammar must fail from the negative cache
    // without attempting compilation again.
    let (req2, stream2) = make_grammar_request(2, &[10, 101], 8, &uncompilable_grammar());
    sched.enqueue(req2);
    sched.drain_pending_grammar_compiles();
    assert!(sched.construct_batch().is_none());
    assert!(matches!(
        stream2.error(),
        Some(StreamError::InvalidGrammar(_))
    ));
    let (_, misses2, _) = sched.grammar_cache_stats().expect("cache present");
    assert_eq!(
        misses2, misses1,
        "negative-cached grammar does not start a second compile"
    );
    assert_eq!(sched.grammar_cache_positive_len(), 0, "no positive entry");
}

#[test]
fn unconstrained_request_not_delayed_by_pending_compile() {
    let mut sched = grammar_scheduler();
    // A constrained request whose grammar is not yet compiled, alongside
    // an unconstrained request. The constrained one parks pending an
    // off-thread compile; the unconstrained one must still be admitted in
    // the same construct_batch tick. Crucially we do NOT drain compiles
    // here — the unconstrained request must not wait on the compile.
    let (creq, _cstream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(creq);
    sched.enqueue(make_request(2, &[30, 40], 4));

    let b1 = sched
        .construct_batch()
        .expect("unconstrained request schedulable");
    assert!(
        b1.sequences.iter().any(|s| s.id == RequestId(2)),
        "the unconstrained request is admitted regardless of the pending compile"
    );
    assert!(
        b1.sequences.iter().all(|s| s.id != RequestId(1)),
        "the constrained request stays parked until its grammar compiles"
    );
    assert!(
        b1.sequences.iter().all(|s| s.token_mask.is_none()),
        "the admitted unconstrained sequence carries no grammar mask"
    );
}

#[test]
fn park_past_its_budget_fails_the_request_instead_of_waiting_forever() {
    let mut sched = grammar_scheduler();
    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);

    // First tick parks it and starts the clock (compile is off-thread).
    assert!(sched.construct_batch().is_none(), "parked, nothing to run");
    assert!(!stream.is_done(), "still waiting on its compile");

    let budget_secs = Config::default().grammar_park_timeout_secs;
    let past_budget = Duration::from_secs(budget_secs + 1);
    sched.backdate_grammar_park_for_test(RequestId(1), past_budget);
    let _ = sched.construct_batch();

    assert!(stream.is_done(), "the request must not stay parked");
    assert_eq!(
        stream.error(),
        Some(&StreamError::GrammarCompileTimeout(budget_secs)),
    );
    assert!(
        !sched.has_work(),
        "the timed-out request is no longer queued"
    );
}

/// A swapped-in cache must be asked again, not answered from the replaced one: a
/// fresh cache restarts the landed-compile count at 0, so a kept park entry would
/// match on the new cache and nothing would ever start its compile.
#[test]
fn swapping_the_grammar_cache_re_asks_a_parked_request() {
    let mut sched = grammar_scheduler();
    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);

    // Park it on the first cache, which records that cache's count.
    assert!(sched.construct_batch().is_none(), "parked on its compile");

    sched.set_grammar_cache(engine_sched::grammar_cache_for(&byte_vocab("abc{|"), 8));

    // The second cache has compiled nothing, so only an ask starts its compile.
    // Tick until the request is admitted; a skipped ask never gets there.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let batch = loop {
        if let Some(batch) = sched.construct_batch() {
            break Some(batch);
        }
        if std::time::Instant::now() >= deadline {
            break None;
        }
        std::thread::yield_now();
    };

    let batch = batch.expect("the swapped-in cache compiled the grammar");
    assert_eq!(batch.sequences[0].id, RequestId(1));
    assert!(
        batch.sequences[0].token_mask.is_some(),
        "the request is enforced by the cache that replaced the first one"
    );
    assert_eq!(
        stream.error(),
        None,
        "nothing timed out waiting to be asked"
    );
}

#[test]
fn a_parked_compile_reports_a_deadline_for_the_run_loop_to_wait_on() {
    // The budget is enforced on a tick, so an untimed idle wait would hold a
    // hung compile past it until unrelated traffic arrived.
    let mut sched = grammar_scheduler();
    assert_eq!(
        sched.next_watchdog_deadline(),
        None,
        "nothing parked, so an idle loop may wait indefinitely"
    );

    let (req, _stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    assert!(sched.construct_batch().is_none(), "parked on its compile");

    let budget = Duration::from_secs(Config::default().grammar_park_timeout_secs);
    let deadline = sched
        .next_watchdog_deadline()
        .expect("a parked compile has a deadline");
    assert!(
        deadline <= budget && deadline + Duration::from_secs(5) > budget,
        "the deadline is the remaining budget, got {deadline:?} against {budget:?}"
    );

    // A spent budget collapses to zero: the wait returns at once.
    sched.backdate_grammar_park_for_test(RequestId(1), budget + Duration::from_secs(1));
    assert_eq!(
        sched.next_watchdog_deadline(),
        Some(Duration::ZERO),
        "an overdue park must not make the loop wait at all"
    );
}

#[test]
fn cache_is_bounded_and_evicts_least_recently_used() {
    // Build a cache directly with capacity 2 so eviction is observable
    // with a small number of grammars.
    let cache = engine_sched::grammar_cache_for(&byte_vocab("abc{|"), 2).expect("grammar backend");
    let (a, b, c) = (seq_grammar(&[2]), seq_grammar(&[3]), seq_grammar(&[4]));

    let _ = cache.compile_blocking(&a);
    let _ = cache.compile_blocking(&b);
    assert_eq!(cache.positive_len(), 2, "both fit within capacity");

    // Touch `a` so `b` becomes the least-recently-used entry.
    assert!(cache.session(&a).is_some());

    // A third distinct grammar evicts the LRU entry (`b`).
    let _ = cache.compile_blocking(&c);
    assert_eq!(cache.positive_len(), 2, "capacity is enforced");
    assert!(
        cache.session(&b).is_none(),
        "least-recently-used grammar was evicted"
    );
    assert!(
        cache.session(&a).is_some(),
        "recently-used grammar retained"
    );
    assert!(cache.session(&c).is_some(), "newest grammar retained");
}

// ---- Chunked prefill + grammar ----------------------------------
//
// The grammar constraint is created during the first prefill chunk and must
// not be re-created on subsequent chunks. `last_prompt_tok` is the final
// token of the full prompt (not the end of the current chunk), so the gate
// state is always inferred correctly regardless of which chunk is active.

fn chunked_grammar_scheduler(token_budget: usize) -> Scheduler {
    let config = base_config();
    let model = grammar_model();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(
        config,
        model,
        kv,
        Some(policy_with_budget(token_budget, true, true)),
    );
    sched.set_grammar_cache(engine_sched::grammar_cache_for(&byte_vocab("abc{|"), 8));
    sched
}

#[test]
fn chunked_prefill_grammar_constraint_created_exactly_once() {
    // Long prompt (30 tokens) with a token budget of 10 → 3 prefill chunks.
    // Grammar constraint must be created in the first chunk and reused for
    // subsequent chunks (guarded by contains_key); cache hit count confirms
    // exactly one clone was issued.
    let mut sched = chunked_grammar_scheduler(10);
    let mut prompt: Vec<i64> = (200..229).collect(); // 29 tokens
    prompt.push(101);
    let (req, stream) = make_enforced_request(1, &prompt, 8, &ab_grammar(), &[], &[]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    // Chunk 1: tokens 0-9 (10 tokens). Grammar created here (1 cache hit).
    let b1 = sched.construct_batch().expect("chunk 1");
    assert_eq!(b1.sequences[0].active_tokens.len(), 10);
    assert!(b1.sequences[0].is_prefilling);
    let (hits_after_c1, _, compiles_after_c1) = sched.grammar_cache_stats().expect("cache present");
    assert_eq!(compiles_after_c1, 1, "grammar compiled once before chunk 1");
    assert_eq!(hits_after_c1, 1, "one cache hit for constraint creation");
    // Chunk 1 is not the final chunk: the prefill output token is discarded
    // and the grammar mask is not yet applied.
    sched.advance(&run_result(b1, &[999]));

    // Chunk 2: tokens 10-19 (10 tokens). Grammar NOT re-created.
    let b2 = sched.construct_batch().expect("chunk 2");
    assert_eq!(b2.sequences[0].active_tokens.len(), 10);
    assert!(b2.sequences[0].is_prefilling);
    let (hits_after_c2, _, compiles_after_c2) = sched.grammar_cache_stats().expect("cache present");
    assert_eq!(
        compiles_after_c2, 1,
        "no second compile on continuation chunk"
    );
    assert_eq!(
        hits_after_c2, 1,
        "no second cache hit: constraint not re-created"
    );
    sched.advance(&run_result(b2, &[999]));

    // Chunk 3: tokens 20-29 (final 10 tokens). Prefill completes.
    let b3 = sched.construct_batch().expect("chunk 3");
    assert_eq!(b3.sequences[0].active_tokens.len(), 10);
    assert!(b3.sequences[0].is_prefilling);
    // The final prefill chunk applies the grammar mask: the frame carries no
    // gate, so enforcement starts at the first generated token.
    assert!(
        b3.sequences[0].token_mask.is_some(),
        "grammar mask applied on final prefill chunk: the frame carries no gate"
    );
    let mask = b3.sequences[0].token_mask.as_ref().unwrap();
    assert!(allowed(mask, 2), "'a' starts the grammar");
    assert!(
        !allowed(mask, 3) && !allowed(mask, 4),
        "'b' / 'c' do not start the grammar"
    );
    sched.advance(&run_result(b3, &[2])); // 'a'

    // Decode: grammar active, 'b' continues the sequence.
    let b4 = sched.construct_batch().expect("decode");
    assert!(b4.is_decode());
    let mask = b4.sequences[0].token_mask.as_ref().expect("decode mask");
    assert!(allowed(mask, 3), "'b' continues the grammar");
    assert!(!allowed(mask, 2) && !allowed(mask, 4), "'a' / 'c' do not");
    sched.advance(&run_result(b4, &[3])); // 'b'

    // Grammar accepting; EOS (1) must be permitted.
    let b5 = sched.construct_batch().expect("decode 2");
    let mask = b5.sequences[0].token_mask.as_ref().expect("accepting mask");
    assert!(allowed(mask, 1), "EOS allowed in accepting state");
    sched.advance(&run_result(b5, &[1]));

    assert!(stream.is_done());
    assert!(stream.error().is_none());
    // DISTINF-198: streaming output is the stream; no pollable result.
    assert_eq!(stream.drain_all(), vec![2, 3, 1]);
    assert!(sched.poll_result(RequestId(1)).is_none());
}

#[test]
fn chunked_prefill_grammar_output_constrained_across_chunks() {
    // Verify end-to-end: a prompt chunked across three batches produces
    // schema-valid output. The grammar is &ab_grammar(); if the constraint
    // were silently dropped or re-initialized between chunks the mask would
    // allow tokens the grammar has already consumed ('a' would be allowed
    // after 'a' instead of requiring 'b'), exposing the bug.
    let mut sched = chunked_grammar_scheduler(8);
    let mut prompt: Vec<i64> = (300..320).collect(); // 20 tokens
    prompt.push(101);
    // No gate: the grammar is active from the first generated token.
    let (req, stream) = make_enforced_request(2, &prompt, 8, &ab_grammar(), &[], &[]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    // Three chunks of 8, 8, 5 tokens.
    let b1 = sched.construct_batch().expect("chunk 1");
    assert_eq!(b1.sequences[0].active_tokens.len(), 8);
    sched.advance(&run_result(b1, &[999]));

    let b2 = sched.construct_batch().expect("chunk 2");
    assert_eq!(b2.sequences[0].active_tokens.len(), 8);
    sched.advance(&run_result(b2, &[999]));

    let b3 = sched.construct_batch().expect("chunk 3");
    assert_eq!(b3.sequences[0].active_tokens.len(), 5);
    assert!(b3.sequences[0].is_prefilling);
    // Mask enforced on final chunk: only 'a' (2) starts the grammar.
    let mask = b3.sequences[0]
        .token_mask
        .as_ref()
        .expect("final-chunk mask");
    assert!(allowed(mask, 2), "only 'a' starts grammar on final chunk");
    assert!(
        !allowed(mask, 3),
        "'b' must not be allowed before 'a' is consumed"
    );
    sched.advance(&run_result(b3, &[2])); // 'a'

    // Decode: constraint picked up 'a', next must be 'b'.
    let b4 = sched.construct_batch().expect("decode");
    let mask = b4.sequences[0].token_mask.as_ref().expect("decode mask");
    assert!(allowed(mask, 3), "grammar requires 'b' after 'a'");
    assert!(
        !allowed(mask, 2),
        "if the constraint were re-initialized, 'a' would be allowed again here — that's the bug"
    );
    sched.advance(&run_result(b4, &[3])); // 'b'

    let b5 = sched.construct_batch().expect("decode 2");
    sched.advance(&run_result(b5, &[1]));
    assert!(stream.is_done());
    assert!(stream.error().is_none());
    // DISTINF-198: streaming output is the stream; no pollable result.
    assert_eq!(stream.drain_all(), vec![2, 3, 1]);
    assert!(sched.poll_result(RequestId(2)).is_none());
}

// ---- Grammar-aware speculative decoding ------------------------
//
// A grammar-constrained sequence may now ride a multi-token (speculative /
// multi-step) window. The per-token walk in `advance_decode_sequence` enforces
// the grammar on every committed token; `construct_batch` keeps a row that is
// already `Enforcing` on the masked single-token path; and a `Suspended` row
// whose window crosses the gate flip has its post-flip tail truncated. (This
// replaces the old `debug_assert` guard, which has been removed:
// the multi-token-into-a-grammar-row case is now handled, not asserted against.)

/// Build a multi-token decode result for the single in-flight sequence,
/// simulating what the fused MTP step would commit.
fn multi_token_decode_result(batch: ReadyBatch, tokens: &[i64]) -> ExecutionResult {
    let mut row: SmallVec<[SampledToken; 4]> = SmallVec::new();
    row.extend(tokens.iter().copied().map(SampledToken::new));
    let mut result = ExecutionResult {
        batch,
        sampled_tokens: SmallVec::new(),
        ..Default::default()
    };
    result.sampled_tokens.push(row);
    result
}

#[test]
fn spec_multi_token_result_is_grammar_checked_per_token() {
    // The prompt ends with the suspend delimiter (101) and enforcement is
    // empty, so the gate is `Enforcing` from the prefill output token. A
    // multi-token window delivered to this already-enforcing row must be
    // grammar-checked token-by-token (not truncated, not bypassed).

    // (a) [legal 'b', EOS]: 'b' completes "ab" and is consumed; EOS terminates
    // cleanly with no enforcement error.
    {
        let mut sched = grammar_scheduler();
        let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
        sched.enqueue(req);
        sched.drain_pending_grammar_compiles();
        let b1 = sched.construct_batch().expect("prefill");
        sched.advance(&run_result(b1, &[2])); // prefill 'a'
        let b2 = sched.construct_batch().expect("decode");
        sched.advance(&multi_token_decode_result(b2, &[3, 1])); // 'b', EOS

        assert!(stream.is_done());
        assert!(
            stream.error().is_none(),
            "legal window completes without a grammar error"
        );
        // DISTINF-198: streaming output is the stream; no pollable result.
        assert_eq!(stream.drain_all(), vec![2, 3, 1]);
        assert!(sched.poll_result(RequestId(1)).is_none());
    }

    // (b) [legal 'b', illegal 'a']: 'b' completes "ab"; a following 'a' has no
    // grammar continuation, so the stream fails closed with
    // GrammarEnforcementFailed rather than committing the illegal token.
    {
        let mut sched = grammar_scheduler();
        let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
        sched.enqueue(req);
        sched.drain_pending_grammar_compiles();
        let b1 = sched.construct_batch().expect("prefill");
        sched.advance(&run_result(b1, &[2])); // prefill 'a'
        let b2 = sched.construct_batch().expect("decode");
        sched.advance(&multi_token_decode_result(b2, &[3, 2])); // 'b', illegal 'a'

        assert!(stream.is_done());
        assert!(
            matches!(
                stream.error(),
                Some(StreamError::GrammarEnforcementFailed(_))
            ),
            "illegal continuation must fail the stream closed, got {:?}",
            stream.error()
        );
    }
}

#[test]
fn suspended_grammar_row_truncates_window_at_flip() {
    // A Suspended row (suspend=[6], gate starts Suspended) given a multi-token
    // window [free, 6, x]: the free token passes, 6 flips the gate to
    // Enforcing, and the post-flip token x is dropped. The next step runs masked
    // single-token decode from the flip point.
    let mut sched = grammar_scheduler();
    let (req, stream) = make_enforced_request(1, &[10, 20], 8, &ab_grammar(), &[6], &[]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    assert!(
        b1.sequences[0].token_mask.is_none(),
        "no mask while suspended"
    );
    sched.advance(&run_result(b1, &[100])); // prefill free token

    // Multi-token window: free token 4, suspend delimiter 6, then x=2.
    let b2 = sched.construct_batch().expect("decode");
    assert!(b2.sequences[0].token_mask.is_none(), "still suspended");
    sched.advance(&multi_token_decode_result(b2, &[4, 6, 2]));

    let generated = sched
        .requests()
        .get(RequestId(1))
        .map(|req| req.generated_tokens.to_vec())
        .expect("active request present");
    assert_eq!(
        generated,
        vec![100, 4, 6],
        "committed tokens stop at the flip delimiter; the post-flip token is dropped"
    );
    assert_eq!(stream.drain_all(), vec![100, 4, 6]);

    // Gate flipped to Enforcing: the next step is masked single-token decode and
    // is excluded from spec.
    let b3 = sched.construct_batch().expect("decode 2");
    assert!(
        b3.sequences[0].token_mask.is_some(),
        "grammar active after the flip"
    );
    assert!(b3.spec_draft_tokens.is_none());
}

// ---- EOS accepting-state check on the decode walk -------------
//
#[test]
fn flip_truncation_drops_the_on_device_bonus_next_tokens_token() {
    // The fused MTP step commits `draft[0..num_accepted] + [next_tokens]`, so
    // the on-device bonus token sits at the END of the window — the likeliest
    // silent grammar escape if truncation were off-by-one. A Suspended row
    // given [free, 6(flip), x, bonus] must drop the entire post-flip tail
    // INCLUDING the trailing bonus, so the bonus never reaches the now-Enforcing
    // parser. The bonus here is an illegal token (4 = 'c', which the grammar
    // "ab" forbids at its start): if it leaked to the parser the stream would
    // fail closed, so a clean Active outcome proves it was dropped.
    let mut sched = grammar_scheduler();
    let (req, stream) = make_enforced_request(1, &[10, 20], 8, &ab_grammar(), &[6], &[]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[100])); // prefill free token, gate Suspended

    let b2 = sched.construct_batch().expect("decode");
    // window: free 4, suspend delimiter 6 (flip), x = 2, bonus = 4 (illegal).
    sched.advance(&multi_token_decode_result(b2, &[4, 6, 2, 4]));

    let generated = sched
        .requests()
        .get(RequestId(1))
        .map(|req| req.generated_tokens.to_vec())
        .expect("request still active");
    assert_eq!(
        generated,
        vec![100, 4, 6],
        "commit stops at the flip; the post-flip tail x and the trailing bonus are dropped"
    );
    assert!(
        stream.error().is_none(),
        "the illegal bonus must never reach the Enforcing parser: {:?}",
        stream.error()
    );

    // Next step is masked single-token decode from the flip point.
    let b3 = sched.construct_batch().expect("decode 2");
    assert!(
        b3.sequences[0].token_mask.is_some(),
        "grammar active after flip"
    );
    assert!(b3.spec_draft_tokens.is_none());
}

// ---- Batch grammar mask computation -----------------------------------------
//
// `construct_batch` computes the per-sequence grammar masks in one pass over the
// batch's independent parsers (`apply_grammar_masks`). These tests pin the
// contract that pass owes whichever way it runs the walks: masks bit-for-bit
// identical to a serial reference, gating respected per sequence, and a single
// dead-state parser failing only its own request.

/// Scheduler with a real grammar cache and a batch wide enough that a mask is
/// computed for several independent parsers in one pass.
fn batched_grammar_scheduler() -> Scheduler {
    let mut config = base_config();
    config.max_batch_size = 8;
    let model = grammar_model();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, None);
    sched.set_grammar_cache(engine_sched::grammar_cache_for(&byte_vocab("abc{|"), 8));
    sched
}

/// Drive one `start: "ab"` request through prefill + one decode step on its
/// own scheduler, returning (prefill output-token mask, first decode mask).
/// The prompt ends with the suspend delimiter (101) so the gate is Enforcing
/// from the prefill output token. This is the independent serial reference
/// the batch must match bit-for-bit: a single parser, driven on its own
/// scheduler.
fn serial_reference_masks() -> (Vec<u32>, Vec<u32>) {
    let mut sched = grammar_scheduler();
    let (req, _stream) = make_grammar_request(99, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();

    let p = sched.construct_batch().expect("prefill");
    let prefill_mask = p.sequences[0]
        .token_mask
        .as_ref()
        .expect("prefill mask")
        .clone();
    sched.advance(&run_result(p, &[2])); // consume 'a'

    let d = sched.construct_batch().expect("decode");
    let decode_mask = d.sequences[0]
        .token_mask
        .as_ref()
        .expect("decode mask")
        .clone();
    (prefill_mask, decode_mask)
}

#[test]
fn batched_masks_match_serial_reference_bit_for_bit() {
    // GOLDEN: N identical-grammar requests batched together must each get a
    // mask bit-for-bit equal to an independently-computed serial reference.
    // A data race or a wrong sequence<->parser mapping in the batch pass
    // would break this equality.
    let (ref_prefill, ref_decode) = serial_reference_masks();

    let n: u64 = 8;
    let mut sched = batched_grammar_scheduler();
    for id in 1..=n {
        let (req, _stream) = make_grammar_request(id, &[10, 101], 8, &ab_grammar());
        sched.enqueue(req);
    }
    sched.drain_pending_grammar_compiles();

    // Prefill batch: every sequence is enforcing from the output token.
    let prefill = sched.construct_batch().expect("prefill batch");
    assert_eq!(
        prefill.batch_size(),
        n as usize,
        "all admitted in one batch"
    );
    for seq in &prefill.sequences {
        let mask = seq.token_mask.as_ref().expect("batch prefill mask");
        assert_eq!(
            mask, &ref_prefill,
            "batch prefill mask for {:?} differs from serial reference",
            seq.id
        );
    }
    sched.advance(&run_result(prefill, &vec![2; n as usize])); // all consume 'a'

    // Decode batch: same contract at the next grammar step.
    let decode = sched.construct_batch().expect("decode batch");
    assert_eq!(decode.batch_size(), n as usize);
    for seq in &decode.sequences {
        let mask = seq.token_mask.as_ref().expect("batch decode mask");
        assert_eq!(
            mask, &ref_decode,
            "batch decode mask for {:?} differs from serial reference",
            seq.id
        );
    }
}

#[test]
fn batched_masks_respect_per_sequence_gate() {
    // MIXED-GATE: a batch mixing Suspended and Enforcing constraints. The
    // mask pass must mask only the enforcing sequences and leave the
    // suspended ones free-form (no mask).
    let mut sched = batched_grammar_scheduler();

    // Enforcing from the first token: empty enforcement (prompt irrelevant).
    for id in 1..=3u64 {
        let (req, _s) = make_grammar_request(id, &[10, 20], 8, &ab_grammar());
        sched.enqueue(req);
    }
    // Suspended: gated on a trigger token that has not appeared yet.
    for id in 4..=6u64 {
        let (req, _s) = make_enforced_request(id, &[10, 20], 8, &ab_grammar(), &[], &[6]);
        sched.enqueue(req);
    }
    sched.drain_pending_grammar_compiles();

    let batch = sched.construct_batch().expect("mixed-gate prefill batch");
    assert_eq!(batch.batch_size(), 6);
    for seq in &batch.sequences {
        if seq.id.0 <= 3 {
            let mask = seq
                .token_mask
                .as_ref()
                .expect("enforcing sequence has a mask");
            assert!(
                allowed(mask, 2),
                "'a' allowed for enforcing sequence {:?}",
                seq.id
            );
            assert!(
                !allowed(mask, 3) && !allowed(mask, 4),
                "only 'a' starts the grammar"
            );
        } else {
            assert!(
                seq.token_mask.is_none(),
                "suspended sequence {:?} must be free-form",
                seq.id
            );
        }
    }
}

#[test]
fn batched_dead_state_fails_only_its_own_request() {
    // DEAD-STATE: in a batch where one constraint reaches a dead state (no
    // token allowed), only that request is failed and dropped from the
    // batch; the others keep their masks. Mirrors the serial behavior.
    let mut sched = batched_grammar_scheduler();

    // req1's schema forces `{` first; feeding it 'a' instead is a token the
    // grammar never allowed, so it terminates on the first step. Others use
    // the satisfiable `ab` grammar.
    let (req1, stream1) = make_grammar_request(1, &[10, 101], 8, &dead_after_one_token_grammar());
    sched.enqueue(req1);
    let mut streams = Vec::new();
    for id in 2..=5u64 {
        let (req, s) = make_grammar_request(id, &[10, 101], 8, &ab_grammar());
        sched.enqueue(req);
        streams.push((id, s));
    }
    sched.drain_pending_grammar_compiles();

    let p = sched.construct_batch().expect("prefill batch");
    assert_eq!(p.batch_size(), 5);
    sched.advance(&run_result(p, &[2; 5])); // every sequence consumes 'a'

    // Next decode: req1 dead-states and is removed; the rest survive masked.
    let d = sched.construct_batch().expect("decode batch");
    assert_eq!(d.batch_size(), 4, "only the dead-state request is dropped");
    assert!(
        d.sequences.iter().all(|s| s.id != RequestId(1)),
        "req1 removed from the batch"
    );
    assert!(stream1.is_done());
    assert!(
        matches!(
            stream1.error(),
            Some(StreamError::GrammarEnforcementFailed(_))
        ),
        "dead state is an enforcement failure: {:?}",
        stream1.error()
    );
    for seq in &d.sequences {
        let mask = seq.token_mask.as_ref().expect("survivor keeps its mask");
        assert!(
            allowed(mask, 3),
            "'b' continues the grammar for {:?}",
            seq.id
        );
    }
    for (_, s) in &streams {
        assert!(s.error().is_none(), "survivors carry no error");
    }
}

// ---- Per-request prefix-cache policy ----------------------------------------

// ---- Hybrid prefix match (recurrent-state checkpoints) ---------------------

/// A dashboard of zeros must not read the same as "no grammar traffic": every
/// request that arrives with a grammar lands in exactly one `outcome`, so their
/// sum is how much traffic is constrained. Six are reachable; this walks four of
/// them and asserts each is separate — the acceptance state a completed document
/// reaches, the truncation that stops mid-document, the gate that never fired,
/// and the schema that never compiled. `enforcement_failed` and `aborted` have
/// their own tests.
#[test]
fn every_grammar_request_lands_in_exactly_one_outcome() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let outcomes = |sched: &Scheduler| {
        let c = sched.grammar_counters();
        [
            GrammarRequestOutcome::Satisfied,
            GrammarRequestOutcome::Unsatisfied,
            GrammarRequestOutcome::NeverEnforced,
            GrammarRequestOutcome::Rejected,
        ]
        .map(|o| c.request_outcomes(o))
    };

    // Satisfied: "a" then "b" completes the grammar, then EOS stops it.
    let mut sched = grammar_scheduler();
    let (req, _stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    for tok in [2, 3, 1] {
        let b = sched.construct_batch().expect("batch");
        sched.advance(&run_result(b, &[tok]));
    }
    assert_eq!(
        outcomes(&sched),
        [1, 0, 0, 0],
        "completed under its grammar"
    );
    assert!(
        sched.grammar_counters().masked_rows() >= 3,
        "a binding grammar masks every step it enforces"
    );

    // Unsatisfied: the same grammar cut off by the output cap after one token.
    let mut sched = grammar_scheduler();
    let (req, _stream) = make_grammar_request(1, &[10, 101], 1, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    let b = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b, &[2]));
    assert_eq!(outcomes(&sched), [0, 1, 0, 0], "stopped mid-document");

    // NeverEnforced: a gated grammar whose trigger token never appears.
    let mut sched = grammar_scheduler();
    let (req, _stream) = make_enforced_request(1, &[10, 100], 1, &ab_grammar(), &[], &[6]);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    let b = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b, &[7]));
    assert_eq!(outcomes(&sched), [0, 0, 1, 0], "the gate never fired");
    assert_eq!(
        sched.grammar_counters().masked_rows(),
        0,
        "a suspended row is never masked"
    );

    // Rejected: the grammar never compiles, so the request never runs.
    let mut sched = grammar_scheduler();
    let (req, _stream) = make_grammar_request(1, &[10, 101], 8, &uncompilable_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    assert!(sched.construct_batch().is_none());
    assert_eq!(outcomes(&sched), [0, 0, 0, 1], "never compiled");
}

/// The failure the engine left uncounted (DISTINF-200): a matcher rejecting a
/// sampled token now carries its own termination reason instead of reading to
/// operators as a client disconnect, and its stage/position say whether the
/// eager or the fork-walked path produced it.
#[test]
fn grammar_enforcement_failures_count_by_reason_stage_and_position() {
    use engine_telemetry::metrics::{
        GrammarFailurePosition, GrammarFailureStage, StreamTerminationReason,
    };

    // A token the matcher refuses, on the live matcher at window position 0.
    let mut sched = grammar_scheduler();
    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[2]));
    let b2 = sched.construct_batch().expect("decode");
    sched.advance(&run_result(b2, &[4]));

    assert!(matches!(
        stream.error(),
        Some(StreamError::GrammarEnforcementFailed(_))
    ));
    assert_eq!(
        sched
            .terminations()
            .count(StreamTerminationReason::GrammarEnforcementFailed),
        1,
        "enforcement failure carries its own reason"
    );
    assert_eq!(
        sched.terminations().count(StreamTerminationReason::Closed),
        0,
        "and must not be filed as a client disconnect"
    );
    assert_eq!(
        sched.grammar_counters().enforcement_failures(
            GrammarFailureStage::TokenRejected,
            GrammarFailurePosition::Eager
        ),
        1,
        "position 0 is the eager path, not the speculative one"
    );
    assert_eq!(
        sched.grammar_counters().enforcement_failures(
            GrammarFailureStage::TokenRejected,
            GrammarFailurePosition::Speculative
        ),
        0
    );

    // A matcher that dead-ends produces no mask at all: a different stage, on
    // the same reason.
    let mut sched = grammar_scheduler();
    let (req, _stream) = make_grammar_request(1, &[10, 101], 8, &dead_after_one_token_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[5]));
    assert!(
        sched.construct_batch().is_none(),
        "dead state, nothing left"
    );

    assert_eq!(
        sched
            .terminations()
            .count(StreamTerminationReason::GrammarEnforcementFailed),
        1
    );
    assert_eq!(
        sched.grammar_counters().enforcement_failures(
            GrammarFailureStage::MaskCompute,
            GrammarFailurePosition::None
        ),
        1,
        "a dead state is a mask-compute failure, not a rejected token"
    );
    assert_eq!(
        sched.grammar_counters().enforcement_failures(
            GrammarFailureStage::MaskCompute,
            GrammarFailurePosition::Eager
        ),
        0,
        "and is not tied to a window position, so it carries no eager/speculative label"
    );
}

/// The compile class routes off the admission error's own class, so the metric
/// cannot drift from the status the client is given.
#[test]
fn a_grammar_that_never_compiles_counts_its_class() {
    use engine_telemetry::metrics::GrammarCompileFailureClass;

    let mut sched = grammar_scheduler();
    let (req, _stream) = make_grammar_request(1, &[10, 101], 8, &uncompilable_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    assert!(sched.construct_batch().is_none());
    assert_eq!(
        sched
            .grammar_counters()
            .compile_failures(GrammarCompileFailureClass::Uncompilable),
        1
    );

    // A frame the engine cannot read is a wire disagreement, not a bad schema.
    let mut sched = grammar_scheduler();
    let (req, _stream) = make_grammar_request(1, &[10, 101], 8, "not a wire frame");
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    assert!(sched.construct_batch().is_none());
    assert_eq!(
        sched
            .grammar_counters()
            .compile_failures(GrammarCompileFailureClass::Protocol),
        1
    );
    assert_eq!(
        sched
            .grammar_counters()
            .compile_failures(GrammarCompileFailureClass::Uncompilable),
        0
    );
}

/// A cancelled constrained request still has to land in the partition: without
/// it `sum(request_count)` drops when clients disconnect, and the dashboard
/// reads "grammar traffic went away" rather than "requests are being abandoned".
/// The prefill-queue branch is the one that matters — a grammar-parked request
/// waiting on an off-thread compile is the population most exposed to a
/// disconnect.
#[test]
fn cancelling_a_constrained_request_counts_it_as_aborted() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let aborted = |sched: &Scheduler| {
        sched
            .grammar_counters()
            .request_outcomes(GrammarRequestOutcome::Aborted)
    };

    // Still in the incoming queue: never drained, so nothing can look the
    // request up once it is removed.
    let mut sched = grammar_scheduler();
    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    sched.request_manager().enqueue_cancel(RequestId(1));
    sched.process_cancellations();
    assert_eq!(stream.error(), Some(&StreamError::Cancelled));
    assert_eq!(
        aborted(&sched),
        1,
        "cancelled before admission, still counted"
    );

    // Waiting in the prefill queue (where a grammar park holds it).
    let mut sched = grammar_scheduler();
    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    sched.request_manager().enqueue_cancel(RequestId(1));
    assert!(
        sched.construct_batch().is_none(),
        "the sole request is gone"
    );
    assert_eq!(stream.error(), Some(&StreamError::Cancelled));
    assert_eq!(aborted(&sched), 1, "cancelled while queued, still counted");
}

/// A request the client abandoned mid-stream retires error-free, so the
/// accepting-state probe would rate a document nobody is reading any more.
/// `unsatisfied` is documented as "`max_tokens` is too low for the schema"; if
/// disconnects land there, the first investigation it drives chases a
/// schema-sizing problem that is really a client-disconnect problem.
#[test]
fn cancelling_an_active_constrained_request_is_aborted_not_a_verdict() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let mut sched = grammar_scheduler();
    let (req, _stream) = make_grammar_request(1, &[10, 101], 100, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[2])); // 'a': enforcing, mid-document

    sched.request_manager().enqueue_cancel(RequestId(1));
    let b2 = sched.construct_batch().expect("one controlled forward");
    sched.advance(&run_result(b2, &[3]));

    let c = sched.grammar_counters();
    assert_eq!(
        c.request_outcomes(GrammarRequestOutcome::Aborted),
        1,
        "a disconnect is an abort, whatever state the matcher was left in"
    );
    assert_eq!(
        (
            c.request_outcomes(GrammarRequestOutcome::Satisfied),
            c.request_outcomes(GrammarRequestOutcome::Unsatisfied),
        ),
        (0, 0),
        "and never a satisfaction verdict on an abandoned document"
    );
}

/// Enforcement that fails before the first mask still has to show up in both
/// the grammar counter and the termination taxonomy. Both triggers are live:
/// this deployment ran without a grammar vocabulary for most of a week, and a
/// template can be evicted between admission and prefill.
#[test]
fn a_constraint_that_cannot_be_built_counts_as_an_enforcement_failure() {
    use engine_telemetry::metrics::{
        GrammarFailurePosition, GrammarFailureStage, GrammarRequestOutcome, StreamTerminationReason,
    };

    // No grammar vocabulary loaded: admission reaches prefill and only then
    // discovers it cannot build the constraint.
    let config = base_config();
    let model = grammar_model();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, None);

    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    assert!(sched.construct_batch().is_none(), "nothing can be enforced");

    assert!(matches!(
        stream.error(),
        Some(StreamError::GrammarEnforcementFailed(_))
    ));
    assert_eq!(
        sched.grammar_counters().enforcement_failures(
            GrammarFailureStage::ConstraintCreate,
            GrammarFailurePosition::None
        ),
        1,
        "the failure has its own stage, not a silent gap"
    );
    assert_eq!(
        sched
            .terminations()
            .count(StreamTerminationReason::GrammarEnforcementFailed),
        1,
        "and the termination taxonomy agrees with the outcome"
    );
    assert_eq!(
        sched
            .grammar_counters()
            .request_outcomes(GrammarRequestOutcome::EnforcementFailed),
        1
    );
}

/// `position` only earns its place if the two values can differ, and nothing
/// pinned that: replacing the branch with a constant `eager` broke no test,
/// because no test drove a rejection past position 0. An enforcing row does ride
/// a `k+1` window on a MEF whose acceptance applies the per-position bitmask, so
/// this walks one whose second token the matcher refuses.
#[test]
fn a_rejection_past_position_zero_is_labelled_speculative() {
    use engine_telemetry::metrics::{GrammarFailurePosition, GrammarFailureStage};

    let failures = |sched: &Scheduler, position| {
        sched
            .grammar_counters()
            .enforcement_failures(GrammarFailureStage::TokenRejected, position)
    };

    let mut sched = grammar_scheduler();
    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    let b1 = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b1, &[2])); // 'a'

    // ['b' completes "ab", then an 'a' the accepting state has no continuation
    // for]: the rejection lands at window position 1.
    let b2 = sched.construct_batch().expect("decode");
    sched.advance(&multi_token_decode_result(b2, &[3, 2]));

    assert!(matches!(
        stream.error(),
        Some(StreamError::GrammarEnforcementFailed(_))
    ));
    assert_eq!(
        failures(&sched, GrammarFailurePosition::Speculative),
        1,
        "a rejection at position 1 came from a fork walked along the drafts"
    );
    assert_eq!(
        failures(&sched, GrammarFailurePosition::Eager),
        0,
        "and must not be filed against the live matcher at position 0"
    );
}

/// The accepting-state probe asks whether the mask still allows EOS. A model
/// that declares none is served a placeholder id, so the answer is about a token
/// it never emits -- a coin flip dressed as a verdict.
#[test]
fn without_a_declared_eos_no_satisfaction_verdict_is_reported() {
    use engine_telemetry::metrics::GrammarRequestOutcome;

    let config = base_config();
    let mut model = grammar_model();
    model.eos_token_ids = smallvec![];
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let mut sched = new_sched(config, model, kv, None);
    sched.set_grammar_cache(engine_sched::grammar_cache_for(&byte_vocab("abc{|"), 8));

    // One token, then the output cap stops it mid-document.
    let (req, stream) = make_grammar_request(1, &[10, 101], 1, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    let b = sched.construct_batch().expect("prefill");
    sched.advance(&run_result(b, &[2]));

    assert!(stream.is_done());
    let c = sched.grammar_counters();
    assert_eq!(
        c.request_outcomes(GrammarRequestOutcome::Aborted),
        1,
        "no EOS to probe against means no verdict"
    );
    assert_eq!(
        c.request_outcomes(GrammarRequestOutcome::Unsatisfied),
        0,
        "and `unsatisfied` must not absorb it -- operators read that as a schema-sizing problem"
    );
}

// ---- KV backpressure gate -------------------------------------------------

// ---- KV backpressure recycle-streak gate ----------------------------------
//
// Multi-prefill claims for every entry in `SchedulingDecision::prefill_requests`
// each tick, not only the queue head, so under sustained pressure a request
// can recycle (fail to claim, return to the prefill queue) every tick without
// ever being judged by `maybe_reject_under_pressure`'s head-of-queue check.
// `min_queue_age_ticks` is set to `usize::MAX` in these tests so that gate
// never fires, isolating the recycle-streak gate below.

// ---- Local, GPU-free reproduction of the 2026-09-14 prod pressure incident
// shape -------------------------------------------------------------------
//
// Prod shape (from live telemetry, not a specific request trace we have
// access to): a large population of long-lived decode requests holds the
// pool near saturation (measured peak 98.4%), while a continuous stream of
// new, small prefill requests contends for the remaining sliver of pages
// and recycles every tick instead of claiming. This reproduces that SHAPE
// (many concurrent small contenders against a saturated background), not
// prod's literal request trace -- run with `--nocapture` to see the numbers
// for a candidate threshold.

// ---- Total-vs-consecutive recycle-count design gap ---------------------
//
// The recompute-recycle gate (`kv_recompute_recycle_streak`, scheduler.rs
// ~1993-2030) increments only when a recompute resume fails to claim under
// pressure, and resets whenever a claim succeeds OR whenever the per-tick KV
// usage snapshot dips back to the configured fraction. A request that
// repeatedly recycles during short pressure spikes, with brief drains in
// between, can accumulate a large TOTAL recycle count while its CONSECUTIVE
// streak keeps getting reset by every dip -- exactly the shape a real GPU A/B
// run found live (a request recycled 1,290 times total but its consecutive
// streak never exceeded 55). This harness reproduces that pattern
// deterministically: the victim never fits, but decoy bursts oscillate
// aggregate usage across the pressure-fraction boundary.

// ---- Recompute-recycle gate -------------------------------------------
//
// 2026-09-14 root cause: under pressure severe enough that preemption cannot
// free room for its own victims to ever resume, a recompute resume can
// recycle every tick forever -- both this gate and the fresh-request one
// exempt recompute from the FRESH counter (throwing away sunk work would be
// wrong), but with no separate recompute-specific counter, nothing ever
// stops that cycle. These tests isolate the recompute-only counter.

// ---- Organic pressure growth (reproduce + mitigate) -------------------
//
// The existing incident-shape repros establish a hard-set baseline by
// enqueueing permanently-unadvanced background requests up front. That
// proves the gates fire once the pool is pre-saturated, but production
// telemetry (10+ hours) shows KV usage averaging ~5.76% and zero real
// claim_recycle / extend_oom events, so it gives no evidence the fix
// would catch realistic traffic. This harness grows pressure organically:
// ongoing small/medium decode requests arrive and advance, recompute
// contenders appear only after usage naturally crosses the backpressure
// fraction, and peak usage is measured from the fake cache rather than
// hand-wired.

// ---- One-large-vs-many-small victim-selection gap ----------------------
//
// `pick_extend_oom_victim` only scans rows *after* the extending row. A
// large, long-lived recompute request admitted first therefore sits at an
// early batch index and can never be selected as a victim by anything
// behind it, regardless of how much KV it holds. The backpressure gates act
// on requests that fail to claim (contenders), not on a request currently
// holding pages successfully. The tests below prove (1) the structural
// gap exists independently of gate settings, and (2) the gates still do
// not close it, while at least mitigating the small contenders.

#[test]
fn queued_requests_with_the_same_oversized_grammar_each_finish() {
    let mut sched = grammar_scheduler();
    let cache = engine_sched::grammar_cache_with_budget(&byte_vocab("abc{|"), 8, 1)
        .expect("the backend builds");
    sched.set_grammar_cache(Some(cache));
    let (first, first_stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    let (second, second_stream) = make_grammar_request(2, &[10, 101], 8, &ab_grammar());
    sched.enqueue(first);
    sched.enqueue(second);
    let mut steps = HashMap::new();
    for _ in 0..8 {
        sched.drain_pending_grammar_compiles();
        if let Some(batch) = sched.construct_batch() {
            let tokens: Vec<i64> = batch
                .sequences
                .iter()
                .map(|seq| {
                    let step = steps.entry(seq.id).or_insert(0);
                    let token = [2, 3, 1][*step];
                    *step += 1;
                    token
                })
                .collect();
            sched.advance(&run_result(batch, &tokens));
        }
        if first_stream.is_done() && second_stream.is_done() {
            break;
        }
    }
    for stream in [first_stream, second_stream] {
        assert!(stream.is_done());
        assert!(stream.error().is_none(), "{:?}", stream.error());
        assert_eq!(stream.drain_all(), vec![2, 3, 1]);
    }
    assert_eq!(sched.grammar_cache_positive_len(), 0);
    assert_eq!(
        sched.grammar_cache_stats().expect("cache present").1,
        1,
        "both requests fork the one oversized compile"
    );
    assert_eq!(parked_handoffs(&sched), 0, "released once both claimed it");
}

fn parked_handoffs(sched: &Scheduler) -> u64 {
    sched
        .grammar_cache_memory()
        .expect("cache present")
        .handoffs
}

/// An oversized compile is parked for the one request that asked for it, and
/// only a claim used to free it. A request that leaves first (here cancelled;
/// a compile timeout or a reject is the same) must not strand it: each one
/// holds more than the whole template budget.
#[test]
fn an_oversized_compile_whose_request_left_is_released() {
    let mut sched = grammar_scheduler();
    let cache = engine_sched::grammar_cache_with_budget(&byte_vocab("abc{|"), 8, 1)
        .expect("the backend builds");
    sched.set_grammar_cache(Some(cache));
    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    assert_eq!(parked_handoffs(&sched), 1, "parked for request 1");

    sched.request_manager().enqueue_cancel(RequestId(1));
    assert!(sched.construct_batch().is_none());
    assert_eq!(stream.error(), Some(&StreamError::Cancelled));
    assert_eq!(parked_handoffs(&sched), 0, "nothing is left to claim it");
}

/// An orphaned compile is released on the same tick another request claims its
/// own, and the claiming request is admitted with it.
#[test]
fn an_orphan_is_released_while_another_request_claims_its_own() {
    let mut sched = grammar_scheduler();
    let cache = engine_sched::grammar_cache_with_budget(&byte_vocab("abc{|"), 8, 1)
        .expect("the backend builds");
    sched.set_grammar_cache(Some(cache));
    let (unrelated, _unrelated_stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(unrelated);
    sched.drain_pending_grammar_compiles();
    sched.request_manager().enqueue_cancel(RequestId(1));
    let (wanted, wanted_stream) = make_grammar_request(2, &[10, 101], 8, &seq_grammar(&[3, 2]));
    sched.enqueue(wanted);
    sched.drain_pending_grammar_compiles();
    assert_eq!(parked_handoffs(&sched), 2);

    let batch = sched.construct_batch().expect("request 2 is admitted");
    assert_eq!(batch.sequences.len(), 1);
    assert_eq!(batch.sequences[0].id, RequestId(2));
    assert_eq!(parked_handoffs(&sched), 0, "claimed by 2, released for 1");
    assert!(wanted_stream.error().is_none());
}

/// Runs `between` once, inside the first `schedule` call. That call sits after
/// the tick has checked a queued grammar is ready and before admission builds
/// its constraint, which is where a compile landing on a worker thread evicts
/// the template. Running it inline puts that interleaving under the test's
/// control.
fn interleaved_policy(between: impl FnOnce() + Send + Sync + 'static) -> DefaultSchedulingPolicy {
    let mut between = Some(between);
    let mut policy = DefaultSchedulingPolicy::new(engine_sched::DefaultSchedulingConfig::default());
    policy.edit = Some(Box::new(
        move |_: &SchedulingState, decision: Option<SchedulingDecision>| {
            if let Some(between) = between.take() {
                between();
            }
            decision
        },
    ));
    policy
}

#[test]
fn a_template_evicted_after_the_ready_check_does_not_fail_an_admitted_request() {
    let config = base_config();
    let model = grammar_model();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let cache = engine_sched::grammar_cache_for(&byte_vocab("abc{|"), 1).expect("grammar backend");
    let other = seq_grammar(&[4]);
    let evictor = cache.clone();
    // A one-template cache: landing a second grammar evicts the first.
    let policy = interleaved_policy(move || {
        assert_eq!(
            evictor.compile_blocking(&other),
            engine_sched::Readiness::Ready
        );
    });
    let mut sched = new_sched(config, model, kv, Some(policy));
    sched.set_grammar_cache(Some(cache.clone()));

    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &ab_grammar());
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    assert_eq!(cache.lookup(&ab_grammar()), engine_sched::Readiness::Ready);

    let mut step = 0;
    for _ in 0..8 {
        sched.drain_pending_grammar_compiles();
        if let Some(batch) = sched.construct_batch() {
            let tokens: Vec<i64> = batch
                .sequences
                .iter()
                .map(|_| {
                    step += 1;
                    [2, 3, 1][step - 1]
                })
                .collect();
            sched.advance(&run_result(batch, &tokens));
        }
        if stream.is_done() {
            break;
        }
    }
    assert!(stream.is_done());
    assert!(
        stream.error().is_none(),
        "a request the cache admitted must not fail on eviction: {:?}",
        stream.error()
    );
    assert_eq!(stream.drain_all(), vec![2, 3, 1]);
}

/// Compiles like the fixture backend until told to refuse, then refuses every
/// compile the way an uncompilable grammar does.
struct RefusesOnCue {
    inner: formatspec_engine::TokenSeqBackend,
    refuse: std::sync::atomic::AtomicBool,
}

impl formatspec_engine::GrammarBackend for RefusesOnCue {
    fn compile(
        &self,
        payload: &formatspec_engine::GrammarPayload,
    ) -> Result<Box<dyn formatspec_engine::Matcher>, formatspec_engine::GrammarError> {
        if self.refuse.load(std::sync::atomic::Ordering::Acquire) {
            return Err(formatspec_engine::GrammarError::Compile(
                "refused on cue".into(),
            ));
        }
        self.inner.compile(payload)
    }

    fn allocate_mask(&self) -> formatspec_engine::TokenMask {
        self.inner.allocate_mask()
    }
}

#[test]
fn an_evicted_grammar_that_no_longer_compiles_rejects_the_request_in_that_tick() {
    let config = base_config();
    let model = grammar_model();
    let kv = std::sync::Arc::new(FakeKVCache::new(&config, &model));
    let backend = std::sync::Arc::new(RefusesOnCue {
        inner: formatspec_engine::TokenSeqBackend::new(formatspec_engine::VocabSize(16)),
        refuse: std::sync::atomic::AtomicBool::new(false),
    });
    let cache = engine_sched::GrammarCache::new(backend.clone(), 1);
    let (grammar, other) = (ab_grammar(), seq_grammar(&[4]));
    let evictor = cache.clone();
    let (grammar_again, refusing) = (grammar.clone(), backend);
    // Evict the template, then make its recompile fail and be remembered.
    let policy = interleaved_policy(move || {
        assert_eq!(
            evictor.compile_blocking(&other),
            engine_sched::Readiness::Ready
        );
        refusing
            .refuse
            .store(true, std::sync::atomic::Ordering::Release);
        assert!(matches!(
            evictor.compile_blocking(&grammar_again),
            engine_sched::Readiness::Failed(_)
        ));
    });
    let mut sched = new_sched(config, model, kv, Some(policy));
    sched.set_grammar_cache(Some(cache.clone()));

    let (req, stream) = make_grammar_request(1, &[10, 101], 8, &grammar);
    sched.enqueue(req);
    sched.drain_pending_grammar_compiles();
    assert_eq!(cache.lookup(&grammar), engine_sched::Readiness::Ready);

    assert!(sched.construct_batch().is_none());
    // Nothing completes a compile for a remembered failure, so no later wake
    // would reject it: the tick that finds it must.
    assert!(stream.is_done(), "the request must not be left queued");
    assert!(
        matches!(stream.error(), Some(StreamError::InvalidGrammar(_))),
        "{:?}",
        stream.error()
    );
}
