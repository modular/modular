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
//! The decision-clock seam: a scheduler built with a movable clock holds a
//! prefill on virtual time alone. The DP prefill hold reads its deadline
//! ([`Config::dp_prefill_max_hold_us`]) against the request's arrival, so a
//! clock the test advances, with no real sleep, is the only way to watch the
//! same hold both hold and expire deterministically.

use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime},
};

use engine_core::{
    Config, KVCacheConfig, ModelParams, SampledToken,
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{Request, RequestId},
};
use engine_kv::UnifiedKvCache;
use engine_sched::{Clock, DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler};
use smallvec::{SmallVec, smallvec};

/// A clock the test moves: one real `Instant` as its epoch plus an offset, so
/// virtual durations stay comparable against the real `Instant`s the request
/// pool already stamps (the pattern of `engine-disagg`'s two-engine tests).
#[derive(Debug)]
struct TestClock {
    start: Instant,
    offset: Mutex<Duration>,
}

impl TestClock {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            start: Instant::now(),
            offset: Mutex::new(Duration::ZERO),
        })
    }

    fn advance(&self, by: Duration) {
        *self.offset.lock().unwrap() += by;
    }
}

impl Clock for TestClock {
    fn now(&self) -> Instant {
        self.start + *self.offset.lock().unwrap()
    }

    fn system_now(&self) -> SystemTime {
        SystemTime::now()
    }
}

const PAGE: usize = 16;

/// The DP-2 fixture of the in-crate `dp_scheduler` tests, over the real
/// unified cache.
fn model() -> ModelParams {
    ModelParams {
        data_parallel: 2,
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 8,
            ..Default::default()
        }],
        page_size: PAGE,
        vocab_size: 1024,
        ..Default::default()
    }
}

/// A 500 ms DP prefill hold ceiling: a lone prefill beside a decoder waits
/// for a partner on the decision clock, up to its arrival plus the
/// ceiling.
fn sched(clock: Arc<dyn Clock>) -> Scheduler {
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 256,
        ..DefaultSchedulingConfig::default()
    });
    let config = Config {
        max_batch_size: 8,
        max_seq_len: 2048,
        enable_prefix_caching: false,
        dp_prefill_max_hold_us: 500_000,
        ..Config::default()
    };
    let model = model();
    // The pool's floor for a 2048-token context is 2048/16 + 16 = 144 pages,
    // so 256 leaves the pool room for both replicas' claims.
    let kv: Arc<UnifiedKvCache> =
        Arc::new(UnifiedKvCache::for_scheduler_test(&config, &model, 256));
    Scheduler::new_with_clock(config, &model, kv, Some(policy), clock)
}

fn request(id: u64, prompt: &[i64], received_at: Instant) -> Request {
    Request {
        id: RequestId(id),
        prompt_tokens: SmallVec::from_slice(prompt),
        max_new_tokens: 64,
        received_at,
        ..Request::default()
    }
}

fn run_result(batch: ReadyBatch, token: i64) -> ExecutionResult {
    ExecutionResult {
        sampled_tokens: (0..batch.batch_size())
            .map(|_| smallvec![SampledToken::new(token)])
            .collect(),
        batch,
        ..ExecutionResult::default()
    }
}

/// A lone prefill across from a decoder waits while the decision clock says
/// it is young, and runs once that clock says the hold has expired, with no
/// real sleep anywhere in the test.
#[test]
fn the_dp_prefill_hold_follows_the_decision_clock() {
    let clock = TestClock::new();
    let mut sched = sched(Arc::clone(&clock) as Arc<dyn Clock>);
    assert!(
        format!("{:?}", sched.clock()).contains("TestClock"),
        "the scheduler keeps the clock it was built with",
    );

    // A decoder on replica 0.
    sched.enqueue(request(1, &[1, 2, 3], clock.now()));
    let prefill = sched.construct_batch().expect("first prefill");
    assert!(prefill.is_prefill());
    sched.advance(&run_result(prefill, 99));

    // A fresh prefill long enough to land on the other replica, stamped with
    // the decision clock's now.
    sched.enqueue(request(2, &[7; 200], clock.now()));

    // The clock has not reached the hold's 500 ms deadline: the prefill waits
    // and the decoder runs alone.
    let held = sched.construct_batch().expect("decode while held");
    assert_eq!(
        sched.dp_replica_for_test(RequestId(2)),
        Some(1),
        "queued work steers the prefill across from the decoder"
    );
    assert!(held.is_decode(), "the lone prefill is held");
    assert_eq!(
        held.sequences.iter().map(|s| s.id.0).collect::<Vec<_>>(),
        [1]
    );
    sched.advance(&run_result(held, 99));

    // Advance the clock, not time itself: the hold's deadline now lies 100 ms
    // behind and the prefill runs.
    clock.advance(Duration::from_millis(600));
    let released = sched.construct_batch().expect("prefill after the hold");
    assert!(
        released
            .sequences
            .iter()
            .any(|s| s.id == RequestId(2) && s.is_prefilling),
        "the prefill runs once its hold expired on the decision clock"
    );
}
