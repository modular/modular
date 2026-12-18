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
//! DISTINF-564: the prefix-cache hit an admission measures reaches the
//! request's [`RequestTracker`], which is what carries it out to the gRPC
//! service and onto the wire.
//!
//! The scheduler already reads the figure at claim time and writes it into
//! `processed_prompt_tokens`, an ordinary prefill-progress counter that keeps
//! incrementing — so the cache-hit meaning survives only if something captures
//! it at that instant. These tests pin that capture.
//!
//! Drives the real [`Scheduler`] admission path over the unified KV pool: the
//! first request computes and commits its prompt, the second one reuses it.

use std::sync::Arc;

use engine_core::{
    RequestTracker, SampledToken,
    ready_batch::ExecutionResult,
    request::{Request, RequestId},
};
use engine_sched::{Scheduler, SchedulerConfig};
use smallvec::smallvec;

mod common;

use common::{PAGE_SIZE, model, unified_sched};

/// Prompt length every case enqueues. Longer than the largest cached prefix
/// below, so an admission always has prefill left to do.
const PROMPT_TOKENS: i64 = 2048;

fn scheduler() -> Scheduler {
    let config = SchedulerConfig {
        max_batch_size: 4,
        max_seq_len: 8192,
        enable_prefix_caching: true,
        ..SchedulerConfig::default()
    };
    unified_sched(config, &model(), 64, None)
}

/// Enqueue `id` with the shared prompt and hand back its tracker.
fn submit(sched: &mut Scheduler, id: u64) -> Arc<RequestTracker> {
    let tracker = Arc::new(RequestTracker::new());
    sched.request_manager().enqueue(Request {
        id: RequestId(id),
        prompt_tokens: (0..PROMPT_TOKENS).collect(),
        max_new_tokens: 1,
        tracker: Some(Arc::clone(&tracker)),
        ..Request::default()
    });
    tracker
}

/// Run every constructed batch to completion with a fixed sampled token.
fn drain(sched: &mut Scheduler) {
    while let Some(batch) = sched.construct_batch() {
        let rows = batch.batch_size();
        let result = ExecutionResult {
            batch,
            sampled_tokens: (0..rows).map(|_| smallvec![SampledToken::new(7)]).collect(),
            ..ExecutionResult::default()
        };
        sched.advance(&result);
    }
}

/// The warm case: a second request with the same prompt reuses whole pages the
/// first one committed, and the figure reaches the tracker as the token count
/// the claim measured, not a page count.
#[test]
fn admission_records_the_prefix_hit_it_measured() {
    let mut sched = scheduler();
    let first = submit(&mut sched, 1);
    drain(&mut sched);
    assert_eq!(
        first.cached_prompt_tokens(),
        Some(0),
        "nothing to reuse yet"
    );

    let second = submit(&mut sched, 2);
    drain(&mut sched);
    let hit = second
        .cached_prompt_tokens()
        .expect("the claim's cached prefix must reach the tracker");
    assert!(
        hit > 0,
        "the second request must reuse the first one's pages"
    );
    assert_eq!(hit % PAGE_SIZE, 0, "a hit is whole pages of tokens: {hit}");
    assert!(
        hit < usize::try_from(PROMPT_TOKENS).unwrap(),
        "the last token is recomputed"
    );
}

/// The cold case, asserted separately: a field left unwritten reads as absent,
/// and absent is indistinguishable from a genuine miss once it reaches the
/// wire, where both must report 0.
#[test]
fn a_cold_admission_records_zero() {
    let mut sched = scheduler();
    let tracker = submit(&mut sched, 2);
    drain(&mut sched);

    assert_eq!(
        tracker.cached_prompt_tokens(),
        Some(0),
        "a request that hit nothing must still record its zero"
    );
}

/// A readmission after preemption reuses the request's own pages, prompt and
/// generated tokens alike. The reported figure stays the first admission's,
/// the one the prefix-cache metrics count, as on MAX.
#[test]
fn a_readmission_after_preemption_keeps_the_first_admissions_figure() {
    let mut sched = scheduler();
    let tracker = Arc::new(RequestTracker::new());
    sched.request_manager().enqueue(Request {
        id: RequestId(3),
        prompt_tokens: (0..PROMPT_TOKENS).collect(),
        max_new_tokens: 3,
        ignore_eos: true,
        tracker: Some(Arc::clone(&tracker)),
        ..Request::default()
    });
    loop {
        let batch = sched.construct_batch().expect("prefill then decode");
        let decode = batch.is_decode();
        let rows = batch.batch_size();
        sched.advance(&ExecutionResult {
            batch,
            sampled_tokens: (0..rows).map(|_| smallvec![SampledToken::new(7)]).collect(),
            ..ExecutionResult::default()
        });
        if decode {
            sched.preempt_for_test(RequestId(3));
            break;
        }
    }
    drain(&mut sched);

    assert_eq!(sched.requests().total_preemptions(), 1);
    assert_eq!(tracker.cached_prompt_tokens(), Some(0));
}
