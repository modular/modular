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
//! Microbenchmark: the scheduler's host time per decode step over the
//! unified KV manager (the real pool behind a fake bridge), at 16 rows of a
//! 1024-token prompt and page size 128: the GPU matrix's Llama TP1 c16 shape.
//! It times `construct_batch` and `advance` separately, so a regression in
//! the decode grow loop (`sched.construct.kv_extend`) or in commit
//! (`sched.advance`) shows on a CPU.
//!
//! Run with: `cargo test --release -p engine-sched --test decode_step_bench
//!           -- --ignored --nocapture`
//!
//! Marked `#[ignore]` so it doesn't run in normal CI. ~2 s wall time.
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::{sync::Arc, time::Instant};

use engine_core::{
    AsyncTokenStream, Config, KVCacheConfig, ModelParams, SampledToken,
    ready_batch::ExecutionResult,
    request::{Request, RequestId},
};
use engine_kv::{
    UnifiedKvCache,
    pool::testing::{TestSpec, gen_tokens},
};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler};
use smallvec::{SmallVec, smallvec};

const PAGE: u32 = 128;
const ROWS: u64 = 16;
const PROMPT: usize = 1024;
const MAX_SEQ: u32 = 4096;
const WARMUP_STEPS: usize = 64;
const TIMED_STEPS: usize = 1024;
const ROUNDS: usize = 5;

fn scheduler() -> Scheduler {
    let ts = TestSpec::new()
        .page_size(PAGE)
        .full("kv", 1)
        .max_seq_len(MAX_SEQ)
        .max_batch(ROWS as u32);
    // A production-sized pool (the GPU matrix's Llama-3.1-8B TP1 run has
    // 7914 huge pages of 128 tokens): planning scans every huge page.
    let pages = 7914;
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(pages));
    let config = Config {
        max_batch_size: ROWS as usize,
        max_seq_len: MAX_SEQ as usize,
        enable_prefix_caching: true,
        ..Config::default()
    };
    let model = ModelParams {
        name: "bench/decode".into(),
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 8,
            ..Default::default()
        }],
        page_size: PAGE as usize,
        vocab_size: 128_256,
        ..Default::default()
    };
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 8192,
        ..DefaultSchedulingConfig::default()
    });
    Scheduler::new(config, &model, Arc::new(kv), Some(policy))
}

fn execution(batch: engine_core::ready_batch::ReadyBatch) -> ExecutionResult {
    let mut result = ExecutionResult {
        batch,
        sampled_tokens: SmallVec::new(),
        ..Default::default()
    };
    for seq in &result.batch.sequences {
        let t = 1_000 + (seq.id.0 * 977 + seq.cached_token_count as u64 * 131) % 40_000;
        let mut v = SmallVec::new();
        v.push(SampledToken::new(t.cast_signed()));
        result.sampled_tokens.push(v);
    }
    result
}

/// One round: 16 requests prefill, then `TIMED_STEPS` decode steps are timed.
/// Returns `(construct, advance)` mean microseconds per step.
fn round() -> (f64, f64) {
    let mut sched = scheduler();
    let mut streams = Vec::new();
    for id in 1..=ROWS {
        let stream = Arc::new(AsyncTokenStream::new(RequestId(id)));
        streams.push(Arc::clone(&stream));
        let prompt: SmallVec<[i64; 128]> =
            gen_tokens(id, PROMPT).into_iter().map(i64::from).collect();
        sched.enqueue(Request {
            id: RequestId(id),
            prompt_tokens: prompt,
            max_new_tokens: WARMUP_STEPS + TIMED_STEPS + 64,
            eos_token_ids: smallvec![],
            stream: Some(stream),
            ..Request::default()
        });
    }
    // Prefill everything, then warm up on decode-only batches.
    let mut warm = 0;
    while warm < WARMUP_STEPS {
        let batch = sched.construct_batch().expect("a batch");
        let decode_only = batch.sequences.iter().all(|s| !s.is_prefilling);
        if decode_only {
            assert_eq!(batch.sequences.len(), ROWS as usize, "every row decodes");
            warm += 1;
        }
        sched.advance(&execution(batch));
        for s in &streams {
            drop(s.drain_all());
        }
    }
    let (mut construct, mut advance) = (0.0, 0.0);
    for _ in 0..TIMED_STEPS {
        let t0 = Instant::now();
        let batch = sched.construct_batch().expect("a decode batch");
        construct += t0.elapsed().as_secs_f64();
        assert_eq!(batch.sequences.len(), ROWS as usize);
        let result = execution(batch);
        let t1 = Instant::now();
        sched.advance(&result);
        advance += t1.elapsed().as_secs_f64();
        for s in &streams {
            drop(s.drain_all());
        }
    }
    let per = |s: f64| s * 1e6 / TIMED_STEPS as f64;
    (per(construct), per(advance))
}

#[test]
#[ignore = "microbenchmark; run with --ignored --nocapture"]
fn decode_step_host_time_at_16_rows() {
    let mut c = Vec::new();
    let mut a = Vec::new();
    for r in 0..ROUNDS {
        let (construct, advance) = round();
        println!("round {r}: construct {construct:.2} us/step, advance {advance:.2} us/step");
        c.push(construct);
        a.push(advance);
    }
    c.sort_by(f64::total_cmp);
    a.sort_by(f64::total_cmp);
    println!(
        "median over {ROUNDS} rounds of {TIMED_STEPS} decode steps at {ROWS} rows: \
         construct {:.2} us/step, advance {:.2} us/step",
        c[ROUNDS / 2],
        a[ROUNDS / 2]
    );
}
