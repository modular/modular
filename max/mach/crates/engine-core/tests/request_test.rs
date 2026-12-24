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
//! Tests for `Request` construction and its prompt and token accounting.

use engine_core::{Request, RequestId};
use smallvec::{SmallVec, smallvec};

fn make_request(id: u64, prompt: SmallVec<[i64; 128]>, max_new: usize) -> Request {
    Request {
        id: RequestId(id),
        prompt_tokens: prompt,
        max_new_tokens: max_new,
        eos_token_ids: smallvec![128_001],
        ..Request::default()
    }
}

#[test]
fn new_request_needs_prefill() {
    let req = make_request(1, smallvec![10, 20, 30], 32);
    assert!(req.needs_prefill());
    assert!(!req.is_done);
}

#[test]
fn active_tokens_prefill() {
    let req = make_request(1, smallvec![10, 20, 30, 40, 50], 32);
    let active = req.active_tokens();
    assert_eq!(active.len(), 5);
    assert_eq!(active[0], 10);
    assert_eq!(active[4], 50);
}

#[test]
fn active_tokens_chunked_prefill() {
    let mut req = make_request(1, smallvec![10, 20, 30, 40, 50], 32);
    req.active_end = 3; // chunk covers tokens 0..2
    let active = req.active_tokens();
    assert_eq!(active.len(), 3);
    assert_eq!(active[0], 10);
    assert_eq!(active[2], 30);
}

#[test]
fn active_tokens_chunked_second_chunk() {
    let mut req = make_request(1, smallvec![10, 20, 30, 40, 50], 32);
    req.processed_prompt_tokens = 3;
    req.active_end = 5;
    let active = req.active_tokens();
    assert_eq!(active.len(), 2);
    assert_eq!(active[0], 40);
    assert_eq!(active[1], 50);
}

#[test]
fn active_tokens_decode() {
    let mut req = make_request(1, smallvec![10, 20, 30], 32);
    req.processed_prompt_tokens = 3; // prefill done
    req.generated_tokens = smallvec![100, 200];
    assert!(!req.needs_prefill());
    let active = req.active_tokens();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0], 200); // last generated token
}

#[test]
fn cached_token_count_prefill() {
    let mut req = make_request(1, smallvec![10, 20, 30, 40, 50], 32);
    assert_eq!(req.cached_token_count(), 0);

    req.processed_prompt_tokens = 3;
    assert_eq!(req.cached_token_count(), 3);
}

#[test]
fn cached_token_count_decode() {
    let mut req = make_request(1, smallvec![10, 20, 30], 32);
    req.processed_prompt_tokens = 3;
    // Just finished prefill. Cache has all 3 prompt tokens; the
    // generated token has not been fed back yet, so
    // cached_token_count = 3 + 1 - 1 = 3.
    req.generated_tokens = smallvec![100];
    assert_eq!(req.cached_token_count(), 3);

    req.generated_tokens = smallvec![100, 200];
    // Cache has 3 prompt + 1 generated = 4. The latest (200) has not
    // been fed yet. cached_token_count = 3 + 2 - 1 = 4.
    assert_eq!(req.cached_token_count(), 4);
}

#[test]
fn an_uncached_run_is_fed_whole_and_counted_out_of_the_cache() {
    // None of the three may be claimed as cached, or the step after attends
    // over KV pages nobody wrote.
    let mut req = make_request(1, smallvec![10, 20, 30], 32);
    req.processed_prompt_tokens = 3;
    req.append_sampled(100);
    req.append_sampled(200);
    req.append_jumped(300);
    req.append_jumped(400);

    assert_eq!(req.active_tokens().as_ref(), &[200, 300, 400]);
    assert_eq!(req.cached_token_count(), 4, "3 prompt + only token 100");
    assert_eq!(
        req.cached_token_count() + req.active_tokens().len(),
        req.prompt_tokens.len() + req.generated_tokens.len(),
        "every token is either cached or about to be computed",
    );
}

#[test]
fn clearing_the_run_returns_to_a_one_token_step() {
    let mut req = make_request(1, smallvec![10, 20, 30], 32);
    req.processed_prompt_tokens = 3;
    req.append_sampled(100);
    req.append_sampled(200);
    req.append_jumped(300);
    req.clear_uncached_generated();

    assert_eq!(req.active_tokens().as_ref(), &[300]);
    assert_eq!(req.cached_token_count(), 5);
}

#[test]
fn a_sampled_token_ends_the_run_a_jump_started() {
    let mut req = make_request(1, smallvec![10, 20, 30], 32);
    req.processed_prompt_tokens = 3;
    req.append_sampled(100);
    req.append_jumped(200);
    req.append_jumped(300);
    assert_eq!(req.active_tokens().as_ref(), &[100, 200, 300]);

    req.clear_uncached_generated();
    req.append_sampled(400);
    assert_eq!(req.active_tokens().as_ref(), &[400]);
    assert_eq!(req.cached_token_count(), 6, "3 prompt + tokens 100..300");
}

#[test]
fn an_undelivered_token_leaves_neither_a_token_nor_a_run_behind() {
    let mut req = make_request(1, smallvec![10, 20, 30], 32);
    req.processed_prompt_tokens = 3;
    req.append_sampled(100);
    req.append_jumped(200);
    assert_eq!(req.undo_last_generated(), Some(200));

    assert_eq!(req.generated_tokens.as_slice(), &[100]);
    assert_eq!(req.active_tokens().as_ref(), &[100]);
    assert_eq!(req.cached_token_count(), 3);
}

#[test]
fn the_first_jumped_token_owes_one_step_not_two() {
    // The default tail is already 1, so incrementing it here would claim two
    // uncomputed tokens over a request holding one.
    let mut req = make_request(1, smallvec![10, 20, 30], 32);
    req.processed_prompt_tokens = 3;
    req.append_jumped(100);

    assert_eq!(req.uncached_len(), 1);
    assert_eq!(req.active_tokens().as_ref(), &[100]);
    assert_eq!(req.cached_token_count(), 3, "the prompt alone");
}
