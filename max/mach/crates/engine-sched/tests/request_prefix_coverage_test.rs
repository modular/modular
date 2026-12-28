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
//! Prefix coverage and the prefix-cache hit counters are request
//! observations, not cache-claim observations.

use std::sync::Arc;

use engine_core::{Request, RequestId, RequestTracker, SampledToken, ready_batch::ExecutionResult};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler, SchedulerConfig};
use smallvec::smallvec;

mod common;

use common::{PAGE_SIZE, histogram_count_and_sum, model, samples_by_label, unified_sched};

const COVERAGE: &str = "max_cache_request_prefix_coverage_percent";

fn submit(sched: &mut Scheduler, id: u64, first_token: i64) {
    let tracker = Arc::new(RequestTracker::new());
    sched.request_manager().enqueue(Request {
        id: RequestId(id),
        prompt_tokens: (first_token..first_token + i64::try_from(4 * PAGE_SIZE).unwrap()).collect(),
        max_new_tokens: 3,
        ignore_eos: true,
        tracker: Some(tracker),
        ..Request::default()
    });
}

fn advance(sched: &mut Scheduler, batch: engine_core::ready_batch::ReadyBatch) {
    let rows = batch.batch_size();
    sched.advance(&ExecutionResult {
        batch,
        sampled_tokens: (0..rows).map(|_| smallvec![SampledToken::new(7)]).collect(),
        ..Default::default()
    });
}

fn drain(sched: &mut Scheduler) {
    while let Some(batch) = sched.construct_batch() {
        advance(sched, batch);
    }
}

#[tokio::test]
async fn coverage_and_hit_counters_count_each_prompt_once_across_chunks_and_recomputation() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    let mut sched = unified_sched(
        SchedulerConfig {
            max_batch_size: 4,
            max_seq_len: 8192,
            enable_prefix_caching: true,
            ..SchedulerConfig::default()
        },
        &model(),
        64,
        Some(DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
            prefill_token_budget: PAGE_SIZE,
            ring_prefill_width: PAGE_SIZE,
            ..Default::default()
        })),
    );
    submit(&mut sched, 1, 1);
    drain(&mut sched);
    assert_eq!(histogram_count_and_sum(&registry, COVERAGE), (1, 0));

    // The same prompt reuses three complete pages, even though its first
    // request ran in four prefill chunks.
    submit(&mut sched, 2, 1);
    drain(&mut sched);
    assert_eq!(histogram_count_and_sum(&registry, COVERAGE), (2, 75));

    submit(&mut sched, 3, 5000);
    loop {
        let batch = sched.construct_batch().expect("prefill then decode");
        let decode = batch.is_decode();
        advance(&mut sched, batch);
        if decode {
            sched.preempt_for_test(RequestId(3));
            break;
        }
    }
    assert_eq!(histogram_count_and_sum(&registry, COVERAGE), (3, 75));
    drain(&mut sched);
    assert_eq!(sched.requests().total_preemptions(), 1);
    assert_eq!(histogram_count_and_sum(&registry, COVERAGE), (3, 75));
    // The re-claim after preemption counts nothing: each request's prompt is
    // looked up once, as MAX counts it.
    assert_eq!(
        histogram_count_and_sum(&registry, "max_cache_hit_rate").0,
        3
    );
    // Request 2 reuses three of its four pages; the rest of the three prompts
    // miss.
    let hits = samples_by_label(&registry, "max_cache_hits_total", "tier");
    assert_eq!(hits.get("g0").copied(), Some(3 * PAGE_SIZE as u64));
    assert_eq!(hits.values().sum::<u64>(), 3 * PAGE_SIZE as u64);
    let misses: u64 = samples_by_label(&registry, "max_cache_misses_total", "tier")
        .values()
        .sum();
    assert_eq!(misses, 9 * PAGE_SIZE as u64);

    // A reported zero differs from a missing prompt measurement.
    engine_telemetry::metrics::record_request_prefix_coverage(0, 0);
    assert_eq!(histogram_count_and_sum(&registry, COVERAGE), (3, 75));
}
