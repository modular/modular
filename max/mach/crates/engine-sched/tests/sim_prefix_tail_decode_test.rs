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
//! The simulated-disaggregation switch
//! ([`Scheduler::set_sim_prefix_tail_decode`]): a request whose prefix-cache
//! hit covers every prompt token but the last starts as a decode row feeding
//! that token, as a landed import does, instead of running a one-token
//! context step.

use std::sync::Arc;

use engine_core::{
    Config, LabelScoring, SampledToken,
    ready_batch::ExecutionResult,
    request::{Request, RequestId},
};
use engine_sched::Scheduler;
use smallvec::smallvec;

mod common;

use common::{PAGE_SIZE, model, unified_sched};

/// Whole pages plus one token, so a warm hit leaves exactly the last token.
const PROMPT_TOKENS: usize = 4 * PAGE_SIZE + 1;

fn scheduler(sim: bool) -> Scheduler {
    let config = Config {
        max_batch_size: 4,
        max_seq_len: 8192,
        enable_prefix_caching: true,
        ..Config::default()
    };
    let mut sched = unified_sched(config, model(), 64, None);
    sched.set_sim_prefix_tail_decode(sim);
    sched
}

fn submit(sched: &mut Scheduler, id: u64, prompt_tokens: usize) {
    sched.enqueue(Request {
        id: RequestId(id),
        prompt_tokens: (0..i64::try_from(prompt_tokens).unwrap()).collect(),
        max_new_tokens: 2,
        ..Request::default()
    });
}

fn step(sched: &mut Scheduler) -> bool {
    let Some(batch) = sched.construct_batch() else {
        return false;
    };
    let rows = batch.batch_size();
    sched.advance(&ExecutionResult {
        batch,
        sampled_tokens: (0..rows).map(|_| smallvec![SampledToken::new(7)]).collect(),
        ..ExecutionResult::default()
    });
    true
}

/// Runs request 1 to completion so its prompt pages are cached, then admits
/// request 2 with `prompt_tokens` of the same prompt.
fn warm_then_admit(sim: bool, prompt_tokens: usize) -> Scheduler {
    let mut sched = scheduler(sim);
    submit(&mut sched, 1, PROMPT_TOKENS);
    while step(&mut sched) {}
    submit(&mut sched, 2, prompt_tokens);
    sched
}

/// The construct that promotes the row has already chosen its decode rows, so
/// the row runs from the next one.
#[test]
fn a_prefix_tail_request_starts_as_a_decode_row() {
    let mut sched = warm_then_admit(true, PROMPT_TOKENS);
    assert!(sched.construct_batch().is_none(), "no prefill was admitted");
    let batch = sched.construct_batch().expect("the promoted row runs");
    assert!(batch.is_decode(), "no context step runs for the tail");
    assert_eq!(batch.sequences.len(), 1);
    assert_eq!(batch.sequences[0].id, RequestId(2));
    assert!(!batch.sequences[0].is_prefilling);
}

#[test]
fn without_the_switch_the_tail_runs_a_context_step() {
    let mut sched = warm_then_admit(false, PROMPT_TOKENS);
    let batch = sched.construct_batch().expect("the tail prefill runs");
    assert!(!batch.is_decode());
    assert!(batch.sequences[0].is_prefilling);
}

/// A hit that leaves more than one token still prefills the rest.
#[test]
fn a_longer_uncached_suffix_still_prefills() {
    let mut sched = warm_then_admit(true, PROMPT_TOKENS + 1);
    let batch = sched.construct_batch().expect("the suffix prefill runs");
    assert!(!batch.is_decode());
    assert!(batch.sequences[0].is_prefilling);
}

/// A decode row cannot carry the scoring handle, so promoting the tail would
/// finish the request without scores.
#[test]
fn a_scoring_request_keeps_its_tail_as_a_prefill_row() {
    let mut sched = scheduler(true);
    submit(&mut sched, 1, PROMPT_TOKENS);
    while step(&mut sched) {}
    sched.enqueue(Request {
        id: RequestId(2),
        prompt_tokens: (0..i64::try_from(PROMPT_TOKENS).unwrap()).collect(),
        max_new_tokens: 2,
        label_scoring: Some(Arc::new(LabelScoring::new(vec![3, 5]))),
        ..Request::default()
    });
    let batch = sched.construct_batch().expect("the tail prefill runs");
    assert!(!batch.is_decode());
    let row = &batch.sequences[0];
    assert_eq!(row.id, RequestId(2));
    assert!(row.is_prefilling);
    assert_eq!(row.active_tokens.len(), 1, "only the uncached tail");
    assert!(
        row.label_scoring.is_some(),
        "the closing step carries the handle"
    );
}
