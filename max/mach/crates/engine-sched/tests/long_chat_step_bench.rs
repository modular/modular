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
//! Microbenchmark: the scheduler's host time per step over the unified KV
//! manager under a long-chat multi-turn load: many chat sessions with long
//! (~32k-token) histories, each turn's prompt extending the session's last
//! turn (prompt + answer + a new user message), more live history than the
//! pool holds (so the prefix cache evicts), concurrency over the batch size
//! (so a queue of long prompts waits every tick). Llama-3.1-8B TP1 shape:
//! page 128, 7914 pages, 16 seats, 64k context.
//!
//! It times every `construct_batch` and `advance` and reports the mean per
//! step, split by steps with and without a prefill row.
//!
//! Run with: `cargo test --release -p engine-sched --test long_chat_step_bench
//!           -- --ignored --nocapture`
//!
//! Marked `#[ignore]` so it doesn't run in normal CI. ~10 s wall time.
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::{collections::HashMap, sync::Arc, time::Instant};

use engine_core::{
    AsyncTokenStream, Config, KVCacheConfig, ModelParams, SampledToken,
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{Request, RequestId},
};
use engine_kv::{
    UnifiedKvCache,
    pool::testing::{TestSpec, gen_tokens},
};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler};
use smallvec::{SmallVec, smallvec};

const PAGE: u32 = 128;
const SEATS: u64 = 16;
const MAX_SEQ: u32 = 65_536;
const POOL_PAGES: u64 = 7914;
/// Live chat sessions, all with a request outstanding (the client's
/// concurrency): twice the seats, so a queue waits every tick.
const SESSIONS: u64 = 32;
/// First-turn prompt length, and what each later turn adds past the answer.
const FIRST_PROMPT: usize = 24_000;
const TURN_USER: usize = 1_500;
/// Answer length per turn.
const ANSWER: usize = 600;
/// A session restarts from a fresh history once its prompt passes this.
const HISTORY_CAP: usize = 48_000;
const WARMUP_STEPS: usize = 2_000;
const TIMED_STEPS: usize = 6_000;

fn scheduler(window: bool) -> Scheduler {
    let mut ts = TestSpec::new()
        .page_size(PAGE)
        .max_seq_len(MAX_SEQ)
        .max_batch(SEATS as u32);
    ts = if window {
        // Gemma-3-like: a sliding-window leaf beside a full one.
        ts.window("win", 1024, 5).full("kv", 1)
    } else {
        ts.full("kv", 1)
    };
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(POOL_PAGES));
    let config = Config {
        max_batch_size: SEATS as usize,
        max_seq_len: MAX_SEQ as usize,
        enable_prefix_caching: true,
        ..Config::default()
    };
    let model = ModelParams {
        name: "bench/long_chat".into(),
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
    // Prefix-aware prefill is engine-cli's default: the policy reads every
    // queued request's resident prefix every tick.
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        ..DefaultSchedulingConfig::default()
    });
    Scheduler::new(config, &model, Arc::new(kv), Some(policy))
}

fn execution(batch: ReadyBatch) -> ExecutionResult {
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

struct Session {
    history: Vec<i64>,
    turn: u64,
    stream: Arc<AsyncTokenStream>,
    id: RequestId,
    answer: Vec<i64>,
}

struct Load {
    sched: Scheduler,
    sessions: Vec<Session>,
    by_id: HashMap<RequestId, usize>,
    next_id: u64,
    finished: u64,
}

impl Load {
    fn new(window: bool) -> Self {
        let mut load = Self {
            sched: scheduler(window),
            sessions: Vec::new(),
            by_id: HashMap::new(),
            next_id: 1,
            finished: 0,
        };
        for s in 0..SESSIONS {
            // Sessions start staggered in length so turns do not line up.
            let len = FIRST_PROMPT / 2 + (s as usize * 977) % FIRST_PROMPT;
            let history: Vec<i64> = gen_tokens(10_000 + s, len)
                .into_iter()
                .map(i64::from)
                .collect();
            let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
            load.sessions.push(Session {
                history,
                turn: 0,
                stream,
                id: RequestId(0),
                answer: Vec::new(),
            });
            load.submit(s as usize);
        }
        load
    }

    fn submit(&mut self, s: usize) {
        let id = RequestId(self.next_id);
        self.next_id += 1;
        let stream = Arc::new(AsyncTokenStream::new(id));
        let sess = &mut self.sessions[s];
        sess.id = id;
        sess.stream = Arc::clone(&stream);
        sess.answer.clear();
        let answer = ANSWER / 2 + ((sess.turn as usize * 389 + s * 131) % ANSWER);
        self.by_id.insert(id, s);
        self.sched.enqueue(Request {
            id,
            prompt_tokens: sess.history.clone().into(),
            max_new_tokens: answer,
            eos_token_ids: smallvec![],
            stream: Some(stream),
            ..Request::default()
        });
    }

    fn drain(&mut self) {
        let mut done = Vec::new();
        for (s, sess) in self.sessions.iter_mut().enumerate() {
            sess.answer.extend(sess.stream.drain_all());
            if sess.stream.is_done() {
                done.push(s);
            }
        }
        for s in done {
            self.finished += 1;
            let sess = &mut self.sessions[s];
            self.by_id.remove(&sess.id);
            sess.turn += 1;
            let answer = std::mem::take(&mut sess.answer);
            sess.history.extend(answer);
            let user = gen_tokens(1_000_000 + s as u64 * 1_000 + sess.turn, TURN_USER);
            sess.history.extend(user.into_iter().map(i64::from));
            if sess.history.len() > HISTORY_CAP {
                sess.history = gen_tokens(20_000 + s as u64 * 1_000 + sess.turn, FIRST_PROMPT)
                    .into_iter()
                    .map(i64::from)
                    .collect();
            }
            self.submit(s);
        }
    }

    /// One step: `(construct seconds, advance seconds, had a prefill row)`,
    /// or `None` when no batch was built.
    fn step(&mut self) -> Option<(f64, f64, bool)> {
        let t0 = Instant::now();
        let batch = self.sched.construct_batch();
        let construct = t0.elapsed().as_secs_f64();
        let Some(batch) = batch else {
            self.drain();
            return None;
        };
        let prefill = batch.sequences.iter().any(|s| s.is_prefilling);
        let result = execution(batch);
        let t1 = Instant::now();
        self.sched.advance(&result);
        let advance = t1.elapsed().as_secs_f64();
        self.drain();
        Some((construct, advance, prefill))
    }
}

fn run(window: bool) {
    let label = if window { "window+full" } else { "full" };
    let mut load = Load::new(window);
    let mut built = 0;
    let mut empties = 0;
    while built < WARMUP_STEPS {
        if load.step().is_some() {
            built += 1;
        } else {
            empties += 1;
            assert!(empties < 100_000, "the load wedged in warmup");
        }
    }
    let finished_before = load.finished;
    let (mut c_all, mut a_all) = (0.0, 0.0);
    let (mut c_pre, mut n_pre) = (0.0, 0usize);
    let (mut c_dec, mut n_dec) = (0.0, 0usize);
    let (mut c_none, mut n_none) = (0.0, 0usize);
    let mut c_max: f64 = 0.0;
    let mut steps = 0;
    let wall = Instant::now();
    while steps < TIMED_STEPS {
        let t0 = Instant::now();
        let Some((c, a, prefill)) = load.step() else {
            c_none += t0.elapsed().as_secs_f64();
            n_none += 1;
            assert!(n_none < 100_000, "the load wedged");
            continue;
        };
        steps += 1;
        c_all += c;
        a_all += a;
        c_max = c_max.max(c);
        if prefill {
            c_pre += c;
            n_pre += 1;
        } else {
            c_dec += c;
            n_dec += 1;
        }
    }
    let us = |s: f64, n: usize| if n == 0 { 0.0 } else { s * 1e6 / n as f64 };
    println!(
        "[{label}] {steps} steps in {:.2}s ({} turns finished): construct {:.1} us/step \
         (decode-only {:.1} us x{n_dec}, with prefill {:.1} us x{n_pre}, max {:.0} us), \
         advance {:.1} us/step, empty ticks {n_none} at {:.1} us",
        wall.elapsed().as_secs_f64(),
        load.finished - finished_before,
        us(c_all, steps),
        us(c_dec, n_dec),
        us(c_pre, n_pre),
        c_max * 1e6,
        us(a_all, steps),
        us(c_none, n_none),
    );
}

#[test]
#[ignore = "microbenchmark; run with --ignored --nocapture"]
fn long_chat_step_host_time_full() {
    run(false);
}

#[test]
#[ignore = "microbenchmark; run with --ignored --nocapture"]
fn long_chat_step_host_time_window() {
    run(true);
}
