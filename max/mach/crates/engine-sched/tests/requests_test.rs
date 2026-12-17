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
//! The request lifecycle: [`Requests`] and the cross-thread [`RequestManager`]
//! queues it drains.
#![allow(clippy::default_trait_access, clippy::items_after_statements)]

use std::sync::Arc;

use engine_core::{Request, RequestId};
use engine_sched::{PreemptMode, RequestManager, Requests};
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

fn setup() -> (Arc<RequestManager>, Requests) {
    let mgr = Arc::new(RequestManager::new());
    let reqs = Requests::new(Arc::clone(&mgr));
    (mgr, reqs)
}

fn snapshot(reqs: &Requests) -> engine_core::SchedulingState {
    reqs.snapshot(/* max_batch_size = */ 32, /* kv_page_size = */ 1)
}

#[test]
fn enqueue_and_drain() {
    let (mgr, mut reqs) = setup();
    mgr.enqueue(make_request(1, smallvec![10, 20, 30], 32));
    mgr.enqueue(make_request(2, smallvec![40, 50], 32));
    reqs.drain_incoming();

    let state = snapshot(&reqs);
    assert_eq!(state.prefill_queue.len(), 2);
    assert_eq!(state.active_decode_requests.len(), 0);
}

#[test]
fn prefill_queue_len_tracks_backlog() {
    let (mgr, mut reqs) = setup();
    // Not yet drained: still in incoming, not visible to the scheduler.
    mgr.enqueue(make_request(1, smallvec![10, 20], 32));
    mgr.enqueue(make_request(2, smallvec![30, 40], 32));
    assert_eq!(reqs.prefill_queue_len(), 0);

    reqs.drain_incoming();
    assert_eq!(reqs.prefill_queue_len(), 2);

    // Activating one drops it from the prefill (waiting) queue.
    reqs.activate_from_prefill_queue(RequestId(1));
    assert_eq!(reqs.prefill_queue_len(), 1);
}

#[test]
fn running_request_count_tracks_active() {
    let (mgr, mut reqs) = setup();
    mgr.enqueue(make_request(1, smallvec![10, 20], 32));
    mgr.enqueue(make_request(2, smallvec![30, 40], 32));

    // Still incoming: neither queued nor running.
    assert_eq!(reqs.running_request_count(), 0);

    // Drained into the prefill queue counts as queued, not running.
    reqs.drain_incoming();
    assert_eq!(reqs.running_request_count(), 0);
    assert_eq!(reqs.prefill_queue_len(), 2);

    // Activation moves a request into the running (active) set.
    reqs.activate_from_prefill_queue(RequestId(1));
    assert_eq!(reqs.running_request_count(), 1);
    assert_eq!(reqs.prefill_queue_len(), 1);

    reqs.activate_from_prefill_queue(RequestId(2));
    assert_eq!(reqs.running_request_count(), 2);
    assert_eq!(reqs.prefill_queue_len(), 0);
}

#[test]
fn activate_from_prefill_queue() {
    let (mgr, mut reqs) = setup();
    mgr.enqueue(make_request(1, smallvec![10, 20], 32));
    reqs.drain_incoming();

    reqs.activate_from_prefill_queue(RequestId(1));
    let state = snapshot(&reqs);
    assert_eq!(state.prefill_queue.len(), 0);
    // Request 1 is active but still needs prefill, so not in decode list.
    assert_eq!(state.active_decode_requests.len(), 0);
}

#[test]
fn prefill_complete_moves_to_decode() {
    let (mgr, mut reqs) = setup();
    mgr.enqueue(make_request(1, smallvec![10, 20], 32));
    reqs.drain_incoming();
    reqs.activate_from_prefill_queue(RequestId(1));

    reqs.mark_prefill_complete(RequestId(1));
    reqs.append_token(RequestId(1), 100);

    let state = snapshot(&reqs);
    assert_eq!(state.prefill_queue.len(), 0);
    assert_eq!(state.active_decode_requests.len(), 1);
}

#[test]
fn recycle_to_prefill() {
    let (mgr, mut reqs) = setup();
    mgr.enqueue(make_request(1, smallvec![10, 20, 30, 40, 50], 32));
    reqs.drain_incoming();
    reqs.activate_from_prefill_queue(RequestId(1));

    reqs.mark_chunked_progress(RequestId(1), 3);
    reqs.recycle_to_prefill(RequestId(1));

    let state = snapshot(&reqs);
    assert_eq!(state.prefill_queue.len(), 1);
    // 5-token prompt with 3 processed → 2 remaining prefill tokens.
    assert_eq!(state.prefill_queue[0].remaining_prefill_tokens, 2);
}

#[test]
fn release_and_poll() {
    let (mgr, mut reqs) = setup();
    mgr.enqueue(make_request(1, smallvec![10, 20], 32));
    reqs.drain_incoming();
    reqs.activate_from_prefill_queue(RequestId(1));
    reqs.mark_prefill_complete(RequestId(1));
    reqs.append_token(RequestId(1), 100);
    reqs.append_token(RequestId(1), 200);

    reqs.mark_done(RequestId(1));
    reqs.release(RequestId(1));

    let result = mgr.poll_result(RequestId(1)).expect("result available");
    assert_eq!(result, vec![100, 200]);

    // Second poll returns nothing.
    assert!(mgr.poll_result(RequestId(1)).is_none());
}

#[test]
fn streaming_requests_do_not_retain_completed_results() {
    // DISTINF-198: a streaming request delivers through its stream and must
    // not accumulate a pollable result. Drive many streaming requests to
    // completion and assert none retain a completed-result entry, so the
    // result map returns to a stable baseline under sustained streaming. A
    // polling request (no stream) still retains, proving the branch.
    use engine_core::async_token_stream::AsyncTokenStream;

    let (mgr, mut reqs) = setup();
    const N: u64 = 100;

    let run_to_release = |reqs: &mut Requests, id: u64, streaming: bool| {
        let mut req = make_request(id, smallvec![10, 20], 8);
        if streaming {
            req.stream = Some(Arc::new(AsyncTokenStream::new(RequestId(id))));
        }
        mgr.enqueue(req);
        reqs.drain_incoming();
        reqs.activate_from_prefill_queue(RequestId(id));
        reqs.mark_prefill_complete(RequestId(id));
        reqs.append_token(RequestId(id), 100);
        reqs.mark_done(RequestId(id));
        reqs.release(RequestId(id));
    };

    for id in 1..=N {
        run_to_release(&mut reqs, id, /* streaming = */ true);
    }
    for id in 1..=N {
        assert!(
            mgr.poll_result(RequestId(id)).is_none(),
            "streaming request {id} must not retain a completed result",
        );
    }

    let polling_id = N + 1;
    run_to_release(&mut reqs, polling_id, /* streaming = */ false);
    assert_eq!(
        mgr.poll_result(RequestId(polling_id)),
        Some(vec![100]),
        "polling request (no stream) must still retain its generated tokens",
    );
}

#[test]
fn has_work_and_active_count() {
    let (mgr, mut reqs) = setup();
    assert!(!reqs.has_work());
    assert_eq!(reqs.active_request_count(), 0);

    mgr.enqueue(make_request(1, smallvec![10], 32));
    reqs.drain_incoming();
    assert!(reqs.has_work());
    assert_eq!(reqs.active_request_count(), 1);

    reqs.activate_from_prefill_queue(RequestId(1));
    assert!(reqs.has_work());
    assert_eq!(reqs.active_request_count(), 1);

    reqs.mark_prefill_complete(RequestId(1));
    reqs.append_token(RequestId(1), 100);
    reqs.mark_done(RequestId(1));
    reqs.release(RequestId(1));
    assert!(!reqs.has_work());
    assert_eq!(reqs.active_request_count(), 0);
}

// --- Coverage tests added beyond the C++ test file ---
//
// The C++ `RequestManagerTest.cpp` does not cover `preempt()` or
// `generated_token_count()`. The Rust port pins both because they
// are load-bearing for T10's pipeline-depth scheduler (preempt) and
// for cross-thread polling (generated_token_count).

/// Restart preemption clears `generated_tokens` so the request replays from the
/// prompt. The sampling seed offset is a high-water mark over
/// `prompt + generated`, so it must be cleared with them: otherwise the replay
/// samples from LATER offsets than the prefix the client already received, and
/// `streamed_count` silently hides the divergence. Recompute keeps both.
#[test]
fn restart_preempt_resets_sampling_seed_offset_recompute_keeps_it() {
    for (mode, expect_offset_cleared) in [
        (PreemptMode::Restart, true),
        (PreemptMode::Recompute, false),
    ] {
        let (mgr, mut reqs) = setup();
        mgr.enqueue(make_request(1, smallvec![10, 20, 30], 32));
        reqs.drain_incoming();
        reqs.activate_from_prefill_queue(RequestId(1));
        reqs.mark_prefill_complete(RequestId(1));
        reqs.append_token(RequestId(1), 100);
        if let Some(req) = reqs.get_mut(RequestId(1)) {
            req.sampling_seed_offset = 42;
        }

        reqs.preempt(RequestId(1), mode);
        // Preemption parks the request back in the prefill queue; re-admit it to
        // inspect the state the replay will actually run with.
        reqs.activate_from_prefill_queue(RequestId(1));

        let offset = reqs
            .get(RequestId(1))
            .map(|req| req.sampling_seed_offset)
            .expect("request re-admitted after preempt");
        if expect_offset_cleared {
            assert_eq!(
                offset, 0,
                "restart must reset the seed offset with the tokens it clears"
            );
        } else {
            assert_eq!(
                offset, 42,
                "recompute keeps generated tokens, so it keeps the offset"
            );
        }
    }
}

#[test]
fn preempt_resets_state_and_repushes_to_front() {
    let (mgr, mut reqs) = setup();
    // Enqueue two requests so the prefill queue has stable ordering
    // after preempt push-front.
    mgr.enqueue(make_request(1, smallvec![10, 20, 30], 32));
    mgr.enqueue(make_request(2, smallvec![40, 50], 32));
    reqs.drain_incoming();
    reqs.activate_from_prefill_queue(RequestId(1));
    reqs.mark_prefill_complete(RequestId(1));
    reqs.append_token(RequestId(1), 100);
    reqs.append_token(RequestId(1), 200);

    assert_eq!(reqs.total_preemptions(), 0);

    reqs.preempt(RequestId(1), PreemptMode::Restart);

    // (b) total_preemptions() increments.
    assert_eq!(reqs.total_preemptions(), 1);

    // (a) active_request_count stays the same (R1 moved from
    // active_requests back into prefill_queue; R2 is still in
    // prefill_queue from the earlier enqueue).
    assert_eq!(reqs.active_request_count(), 2);

    let state = reqs.snapshot(/* max_batch_size = */ 32, /* kv_page_size = */ 1);

    // (c) Preempted request reappears at the FRONT of the prefill
    // queue (push_front semantics — priority re-admission).
    assert_eq!(state.prefill_queue.len(), 2);
    assert_eq!(state.prefill_queue[0].id, RequestId(1));
    assert_eq!(state.prefill_queue[1].id, RequestId(2));

    // Restart preemption (recompute=false): processed_prompt_tokens reset → full
    // prompt is remaining_prefill (3 tokens), generated tokens discarded.
    assert_eq!(state.prefill_queue[0].remaining_prefill_tokens, 3);
    assert_eq!(state.prefill_queue[0].cached_token_count, 0);

    // (d) Decode insertion order no longer contains the preempted ID.
    // Reaching back into active_decode_requests is the visible proxy:
    // the request is not in active_requests at all anymore (it's in
    // prefill_queue), so it cannot appear in active_decode_requests.
    assert_eq!(state.active_decode_requests.len(), 0);
}

/// A recompute resume that has already emitted its first token yields prefill
/// priority: it goes to the BACK of the prefill queue, behind a fresh request
/// whose first token is still pending, so the large `prompt + generated`
/// re-prefill doesn't delay the fresh request's TTFT. (Restart and
/// nothing-generated-yet preempts keep front priority — see the test above.)
#[test]
fn recompute_resume_with_token_yields_priority_to_fresh_prefill() {
    let (mgr, mut reqs) = setup();
    mgr.enqueue(make_request(1, smallvec![10, 20, 30], 32));
    mgr.enqueue(make_request(2, smallvec![40, 50], 32));
    reqs.drain_incoming();
    reqs.activate_from_prefill_queue(RequestId(1));
    reqs.mark_prefill_complete(RequestId(1));
    reqs.append_token(RequestId(1), 100); // req 1 has emitted its first token

    reqs.preempt(RequestId(1), PreemptMode::Recompute);

    let state = snapshot(&reqs);
    assert_eq!(state.prefill_queue.len(), 2);
    // Fresh req 2 stays at the front; resumed req 1 is pushed to the back.
    assert_eq!(
        state.prefill_queue[0].id,
        RequestId(2),
        "fresh request keeps front"
    );
    assert_eq!(
        state.prefill_queue[1].id,
        RequestId(1),
        "recompute resume yields to back"
    );
    // The resume re-prefills prompt + generated = 3 + 1 = 4 tokens.
    assert_eq!(state.prefill_queue[1].remaining_prefill_tokens, 4);
}

#[test]
fn generated_token_count_continuity_and_three_paths() {
    let (mgr, mut reqs) = setup();

    // (3) Unknown ID returns 0.
    assert_eq!(reqs.generated_token_count(RequestId(99)), 0);

    // Set up an active decode request with two generated tokens.
    mgr.enqueue(make_request(1, smallvec![10, 20], 32));
    reqs.drain_incoming();
    reqs.activate_from_prefill_queue(RequestId(1));
    reqs.mark_prefill_complete(RequestId(1));
    reqs.append_token(RequestId(1), 100);
    reqs.append_token(RequestId(1), 200);

    // (1) Active request: count read from active_requests.
    assert_eq!(reqs.generated_token_count(RequestId(1)), 2);

    // Continuity guard (non-concurrent semantic check):
    // `generated_token_count` must stay stable across `release` and only
    // drop after `poll_result` consumes the completed entry. We don't
    // assert interleavings here (that would be flaky), but this test
    // documents and pins the intended public contract for reviewers.
    //
    // Release moves tokens to completed_results.
    reqs.mark_done(RequestId(1));
    reqs.release(RequestId(1));

    // (2) Completed request (post-release, pre-poll): count read from
    // completed_results.
    assert_eq!(reqs.generated_token_count(RequestId(1)), 2);

    // After poll_result consumes the entry, count drops to 0
    // (poll_result is one-shot removal).
    let _ = mgr.poll_result(RequestId(1));
    assert_eq!(reqs.generated_token_count(RequestId(1)), 0);
}

/// Both preemption entry points count the KV loss, and the count survives
/// the resume prefill that clears `recompute`.
#[test]
fn kv_preemptions_count_every_preemption_and_never_reset() {
    let (mgr, mut reqs) = setup();
    mgr.enqueue(make_request(1, smallvec![10, 20, 30], 32));
    reqs.drain_incoming();
    reqs.activate_from_prefill_queue(RequestId(1));
    reqs.mark_prefill_complete(RequestId(1));
    reqs.append_token(RequestId(1), 100);
    let preemptions = |reqs: &Requests| {
        reqs.get(RequestId(1))
            .map(|req| req.kv_preemptions)
            .or_else(|| reqs.get_queued(RequestId(1)).map(|req| req.kv_preemptions))
    };
    assert_eq!(preemptions(&reqs), Some(0));

    reqs.preempt(RequestId(1), PreemptMode::Recompute);
    assert_eq!(preemptions(&reqs), Some(1));
    assert!(reqs.preempt_prefill_queued(RequestId(1)));
    assert_eq!(preemptions(&reqs), Some(2));

    reqs.activate_from_prefill_queue(RequestId(1));
    reqs.mark_prefill_complete(RequestId(1));
    assert!(!reqs.get(RequestId(1)).map(|req| req.recompute).unwrap());
    assert_eq!(preemptions(&reqs), Some(2));
}

/// Both preemption entry points stamp a row they send back for recompute. A
/// row with nothing generated has sent its client nothing and waits as a fresh
/// request, unstamped, from either entry point; neither a restart nor a
/// recycle between chunks is stamped.
#[test]
fn both_preemption_entry_points_stamp_a_recompute() {
    let stamp = |reqs: &Requests, id: u64| {
        let id = RequestId(id);
        reqs.get(id)
            .map(|req| req.preempted_at)
            .or_else(|| reqs.get_queued(id).map(|req| req.preempted_at))
            .flatten()
    };
    let (mgr, mut reqs) = setup();
    for id in 1..=4 {
        mgr.enqueue(make_request(id, smallvec![10, 20, 30], 32));
    }
    reqs.drain_incoming();
    for id in 1..=4 {
        reqs.activate_from_prefill_queue(RequestId(id));
    }
    reqs.mark_prefill_complete(RequestId(1));
    reqs.append_token(RequestId(1), 100);

    let before = std::time::Instant::now();
    reqs.preempt(RequestId(1), PreemptMode::Recompute);
    reqs.preempt(RequestId(2), PreemptMode::Recompute);
    reqs.preempt(RequestId(3), PreemptMode::Restart);
    let first = stamp(&reqs, 1).expect("a recompute with output is stamped");
    assert!(first >= before);
    assert!(
        stamp(&reqs, 2).is_some(),
        "an active row is a recompute before its first token too"
    );
    assert_eq!(stamp(&reqs, 3), None, "a restart is not a recompute");

    reqs.recycle_to_prefill(RequestId(4));
    assert_eq!(stamp(&reqs, 4), None);
    assert!(reqs.preempt_prefill_queued(RequestId(4)));
    assert_eq!(stamp(&reqs, 4), None, "nothing generated: a fresh request");

    std::thread::sleep(std::time::Duration::from_millis(2));
    assert!(reqs.preempt_prefill_queued(RequestId(1)));
    assert!(
        stamp(&reqs, 1).is_some_and(|again| again > first),
        "preempted again while queued, the row is stamped again"
    );
}

/// A drain moves requests from the incoming queue to the prefill queue
/// without them ever leaving the waiting count or entering it twice, so a
/// reader racing the drain never sees more waiting than were submitted.
#[test]
fn a_drain_never_inflates_the_waiting_count() {
    use std::sync::atomic::{AtomicBool, Ordering};

    const BATCH: u64 = 64;
    const ROUNDS: u64 = 200;
    let (mgr, mut reqs) = setup();
    let done = Arc::new(AtomicBool::new(false));
    let reader = {
        let (mgr, done) = (Arc::clone(&mgr), Arc::clone(&done));
        std::thread::spawn(move || {
            let mut max = 0;
            while !done.load(Ordering::Relaxed) {
                max = max.max(mgr.waiting_count());
            }
            max
        })
    };
    // Each round admits what it drained, so at most `BATCH` ever wait, and a
    // drain that counted its rows twice would read up to twice that.
    for round in 0..ROUNDS {
        let ids: Vec<u64> = (1..=BATCH).map(|i| round * BATCH + i).collect();
        for &id in &ids {
            mgr.enqueue(make_request(id, smallvec![10, 20], 32));
        }
        reqs.drain_incoming();
        for &id in &ids {
            reqs.activate_from_prefill_queue(RequestId(id));
        }
    }
    done.store(true, Ordering::Relaxed);
    let max = reader.join().unwrap();
    assert!(
        max <= usize::try_from(BATCH).unwrap(),
        "a drain double-counted: read {max} waiting with at most {BATCH} queued"
    );
    assert_eq!(mgr.waiting_count(), 0);
}

/// Submitters racing at the cap admit exactly the cap. Imports are never
/// refused.
#[test]
fn concurrent_capped_enqueues_never_overshoot_the_cap() {
    use std::sync::Barrier;

    use engine_core::{
        EngineError,
        disagg::{Disaggregation, KvImport},
    };

    const CAP: usize = 3;
    const SUBMITTERS: usize = 32;
    let (mgr, _) = setup();
    let start = Arc::new(Barrier::new(SUBMITTERS));
    let submitters: Vec<_> = (1..=SUBMITTERS as u64)
        .map(|id| {
            let (mgr, start) = (Arc::clone(&mgr), Arc::clone(&start));
            std::thread::spawn(move || {
                start.wait();
                match mgr.try_enqueue(make_request(id, smallvec![10, 20], 32), CAP) {
                    Ok(()) => 1,
                    Err(EngineError::QueueFull { max_queue_size, .. }) => {
                        assert_eq!(max_queue_size, CAP);
                        0
                    }
                    Err(other) => panic!("unexpected refusal: {other}"),
                }
            })
        })
        .collect();
    let admitted: usize = submitters.into_iter().map(|t| t.join().unwrap()).sum();
    assert_eq!(admitted, CAP);
    assert_eq!(mgr.waiting_count(), CAP);

    let mut import = make_request(99, smallvec![10, 20], 32);
    import.disaggregation = Some(Disaggregation::Import(Arc::new(KvImport::new(Arc::from(
        &b"handle"[..],
    )))));
    assert!(mgr.try_enqueue(import, CAP).is_ok(), "imports skip the cap");
    assert_eq!(mgr.waiting_count(), CAP);
}

/// `waiting_count` is what `--max-queue-size` caps, so every transition into
/// and out of the incoming and prefill queues must move it, and a KV import
/// (bounded by its reservation instead) must never count.
#[test]
fn waiting_count_tracks_every_admission_queue_transition() {
    use engine_core::disagg::{Disaggregation, KvImport};

    let (mgr, mut reqs) = setup();
    for id in 1..=4 {
        mgr.enqueue(make_request(id, smallvec![10, 20], 32));
    }
    let mut import = make_request(9, smallvec![10, 20], 32);
    import.disaggregation = Some(Disaggregation::Import(Arc::new(KvImport::new(Arc::from(
        &b"handle"[..],
    )))));
    mgr.enqueue(import);
    assert_eq!(
        mgr.waiting_count(),
        4,
        "an import is not waiting for prefill"
    );

    assert!(mgr.remove_from_incoming(RequestId(4)).is_some());
    assert_eq!(mgr.waiting_count(), 3, "cancelled before the drain");

    reqs.drain_incoming();
    assert_eq!(mgr.waiting_count(), 3, "the drain moves, it does not admit");

    reqs.activate_from_prefill_queue(RequestId(1));
    assert_eq!(mgr.waiting_count(), 2);

    reqs.recycle_to_prefill(RequestId(1));
    assert_eq!(
        mgr.waiting_count(),
        3,
        "a rolled-back activation waits again"
    );

    reqs.activate_from_prefill_queue(RequestId(1));
    reqs.mark_prefill_complete(RequestId(1));
    reqs.preempt(RequestId(1), PreemptMode::Recompute);
    assert_eq!(mgr.waiting_count(), 3, "a preempted decode waits again");

    assert!(reqs.preempt_prefill_queued(RequestId(2)));
    assert_eq!(mgr.waiting_count(), 3, "a requeue stays one entry");

    assert!(reqs.remove_from_prefill_queue(RequestId(2)).is_some());
    assert!(reqs.reject_from_prefill_queue(RequestId(3)).is_some());
    assert_eq!(mgr.waiting_count(), 1);

    reqs.activate_from_prefill_queue(RequestId(1));
    assert_eq!(mgr.waiting_count(), 0);

    assert!(reqs.fall_back_import(RequestId(9)));
    assert_eq!(mgr.waiting_count(), 1, "an import that falls back prefills");
    reqs.activate_from_prefill_queue(RequestId(9));
    assert_eq!(mgr.waiting_count(), 0);
}
