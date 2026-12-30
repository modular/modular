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
//! Tests for `DefaultSchedulingPolicy`.
//!
//! One test per per-step hook (`select_prefill_requests`,
//! `select_decode_requests`, `allow_mixed_batch`), plus one end-to-end
//! `schedule()` test that exercises the hook composition.
#![allow(clippy::default_trait_access, clippy::cast_possible_truncation)]

use std::sync::Arc;

use engine_core::{PageKey, RequestId, RequestView, SchedulingState};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, PrefillStrategy};
use smallvec::smallvec;

fn make_view(
    id: u64,
    prompt_token_count: usize,
    remaining_prefill_tokens: usize,
    cached_token_count: usize,
    max_new_tokens: usize,
) -> RequestView {
    RequestView {
        id: RequestId(id),
        prompt_token_count,
        remaining_prefill_tokens,
        cached_token_count,
        // `Request::uncached_len()`; a prefill-queue view would carry 0.
        decode_token_count: 1,
        max_new_tokens,
        generated_token_count: 0,
        incremental_output: false,
        recompute: false,
        has_started_prefill: false,
        cancelled: false,
        prefix_keys: None,
        resident_prefix_pages: 0,
    }
}

fn default_state() -> SchedulingState {
    SchedulingState {
        prefill_queue: smallvec![],
        active_decode_requests: smallvec![],
        total_active_decode_count: 0,
        held_out_decode_count: 0,
        kv_page_size: 16,
        max_batch_size: 32,
        max_seq_len: 0,
        reserved_import_seats: 0,
        in_flight_prefills: smallvec![],
        prefill_token_cap: None,
    }
}

// --- select_prefill_requests ---

/// An import's reserved seat joins decode without passing the policy, so every
/// prefill path counts it as a decode row.
#[test]
fn reserved_import_seats_count_as_decode_rows() {
    let mut state = default_state();
    state.max_batch_size = 2;
    state.active_decode_requests = smallvec![make_view(9, 10, 0, 10, 32)];
    state.total_active_decode_count = 1;
    state.prefill_queue = smallvec![make_view(1, 100, 100, 0, 32)];
    let multi = DefaultSchedulingPolicy::default();
    assert_eq!(multi.select_prefill_requests(&state, 1).len(), 1);

    state.reserved_import_seats = 1;
    assert!(multi.select_prefill_requests(&state, 1).is_empty());
}

#[test]
fn select_prefill_requests_multi_prefill_under_budget() {
    let policy = DefaultSchedulingPolicy::default(); // budget 2048, multi on
    let mut state = default_state();
    state.prefill_queue = smallvec![
        make_view(1, 100, 100, 0, 32),
        make_view(2, 200, 200, 0, 32),
        make_view(3, 300, 300, 0, 32),
    ];
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0].token_count, 100);
    assert_eq!(entries[1].token_count, 200);
    assert_eq!(entries[2].token_count, 300);
}

#[test]
fn select_prefill_requests_chunks_first_when_oversized() {
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 100,
        enable_chunked_prefill: true,
        ..DefaultSchedulingConfig::default()
    });
    let mut state = default_state();
    state.prefill_queue = smallvec![make_view(1, 250, 250, 0, 32)];
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(entries.len(), 1);
    // First request exceeds budget → chunked to budget.
    assert_eq!(entries[0].token_count, 100);
}

#[test]
fn recompute_resume_chunked_even_when_chunked_prefill_off() {
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 100,
        enable_chunked_prefill: false,
        ..DefaultSchedulingConfig::default()
    });
    let mut state = default_state();
    // A recompute resume needing 250 tokens with chunked prefill OFF. A normal
    // prefill would be admitted full (250 — soft budget), but a recompute resume
    // is chunked to the budget (100) so its large prompt+generated re-prefill
    // can't monopolize the step and inflate other requests' TTFT.
    state.prefill_queue = smallvec![RequestView {
        id: RequestId(1),
        prompt_token_count: 100,
        remaining_prefill_tokens: 250,
        cached_token_count: 0,
        decode_token_count: 0,
        max_new_tokens: 32,
        generated_token_count: 0,
        incremental_output: false,
        recompute: true,
        has_started_prefill: false,
        cancelled: false,
        prefix_keys: None,
        resident_prefix_pages: 0,
    }];
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries[0].token_count, 100,
        "recompute resume chunked to budget despite chunked prefill off"
    );
}

#[test]
fn single_row_respects_nondefault_ring() {
    // A single over-budget row with a ring smaller than the budget is chunked to
    // the ring width, not the budget.
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 2048,
        ring_prefill_width: 1024,
        enable_chunked_prefill: true,
        ..DefaultSchedulingConfig::default()
    });
    let mut state = default_state();
    state.prefill_queue = smallvec![make_view(1, 5000, 5000, 0, 32)];
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries[0].token_count, 1024,
        "chunked to ring width, not budget"
    );
}

#[test]
fn a_queued_recompute_leaves_the_arrival_fill_unchanged() {
    // A recompute resume is one more chunkable row: the oldest row takes the
    // whole budget and the fill stops.
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 2048,
        ring_prefill_width: 2048,
        enable_chunked_prefill: true,
        ..DefaultSchedulingConfig::default()
    });
    let mut state = default_state();
    let recompute = RequestView {
        id: RequestId(2),
        prompt_token_count: 5000,
        remaining_prefill_tokens: 5000,
        cached_token_count: 0,
        decode_token_count: 0,
        max_new_tokens: 32,
        generated_token_count: 0,
        incremental_output: false,
        recompute: true,
        has_started_prefill: false,
        cancelled: false,
        prefix_keys: None,
        resident_prefix_pages: 0,
    };
    state.prefill_queue = smallvec![
        make_view(1, 5000, 5000, 0, 32),
        recompute,
        make_view(3, 5000, 5000, 0, 32),
    ];
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].id, RequestId(1));
    assert_eq!(entries[0].token_count, 2048);
}

// --- first-come-first-serve fill (the default) ---

fn arrival_order_config(prefill_token_budget: usize) -> DefaultSchedulingConfig {
    DefaultSchedulingConfig {
        prefill_token_budget,
        ring_prefill_width: 100_000,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    }
}

fn token_counts(entries: &[engine_core::PrefillEntry]) -> Vec<(u64, usize)> {
    entries.iter().map(|e| (e.id.0, e.token_count)).collect()
}

fn queue_300_300_800_50() -> SchedulingState {
    let mut state = default_state();
    state.prefill_queue = smallvec![
        make_view(1, 300, 300, 0, 32),
        make_view(2, 300, 300, 0, 32),
        make_view(3, 800, 800, 0, 32),
        make_view(4, 50, 50, 0, 32),
    ];
    state
}

/// A burst of long prompts at a large batch size: the oldest takes the whole
/// budget, instead of each of the 128 rows getting a 64-token sliver.
#[test]
fn arrival_order_gives_a_burst_of_long_prompts_the_budget_in_order() {
    let policy = DefaultSchedulingPolicy::new(arrival_order_config(8192));
    let mut state = default_state();
    state.max_batch_size = 128;
    state.prefill_queue = (1..=128)
        .map(|i| make_view(i, 20_000, 20_000, 0, 32))
        .collect();
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(token_counts(&entries), vec![(1, 8192)]);
}

#[test]
fn arrival_order_is_the_default() {
    assert_eq!(
        DefaultSchedulingConfig::default().prefill_strategy,
        PrefillStrategy::Fcfs
    );
    assert!(
        DefaultSchedulingPolicy::new(DefaultSchedulingConfig::default())
            .fills_prefill_in_arrival_order()
    );
}

#[test]
fn arrival_order_fills_the_head_first_and_chunks_only_the_last() {
    let policy = DefaultSchedulingPolicy::new(arrival_order_config(1000));
    let entries = policy.select_prefill_requests(&queue_300_300_800_50(), 100);
    assert_eq!(token_counts(&entries), vec![(1, 300), (2, 300), (3, 300)]);
}

// --- cohort fills size queued prompts by their uncached tokens ---

/// The arrival-order fill gives a cached head only the 200 tokens its claim
/// computes, so the next prompt takes the rest of the budget.
#[test]
fn arrival_order_sizes_a_queued_prompt_by_what_its_resident_prefix_leaves() {
    let policy = DefaultSchedulingPolicy::new(arrival_order_config(1000));
    let mut state = default_state();
    state.kv_page_size = 100;
    state.prefill_queue = smallvec![
        RequestView {
            resident_prefix_pages: 98,
            ..make_view(1, 10_000, 10_000, 0, 32)
        },
        make_view(2, 900, 900, 0, 32),
    ];
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(token_counts(&entries), vec![(1, 200), (2, 800)]);
}

// --- shortest-first fill ---

fn shortest_first_config(prefill_token_budget: usize) -> DefaultSchedulingConfig {
    DefaultSchedulingConfig {
        prefill_strategy: PrefillStrategy::Sjf,
        prefill_head_share: 0.25,
        ..arrival_order_config(prefill_token_budget)
    }
}

#[test]
fn shortest_first_emits_in_queue_order_and_fills_on_once_the_head_finishes() {
    let policy = DefaultSchedulingPolicy::new(shortest_first_config(1000));
    let entries = policy.select_prefill_requests(&queue_300_300_800_50(), 100);
    // The head takes 225, rows 4 and 2 ride whole, the head takes the 75 it
    // still needs, and row 3, the oldest prompt left, takes the rest partial.
    assert_eq!(
        token_counts(&entries),
        vec![(1, 300), (2, 300), (3, 250), (4, 50)]
    );
}

#[test]
fn shortest_first_gives_the_head_what_the_short_rows_leave() {
    let policy = DefaultSchedulingPolicy::new(shortest_first_config(1000));
    let mut state = default_state();
    state.prefill_queue = smallvec![
        make_view(1, 5000, 5000, 0, 32),
        make_view(2, 200, 200, 0, 32),
        make_view(3, 100, 100, 0, 32),
    ];
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(token_counts(&entries), vec![(1, 700), (2, 200), (3, 100)]);
}

/// A short row that does not fit whole is left for the next step rather than
/// cut, so the head is the only row the step leaves partial and keeps its
/// place at the front of the queue.
#[test]
fn shortest_first_leaves_only_the_head_partial() {
    let policy = DefaultSchedulingPolicy::new(shortest_first_config(1000));
    let mut state = default_state();
    state.prefill_queue = smallvec![
        make_view(1, 5000, 5000, 0, 32),
        make_view(2, 400, 400, 0, 32),
        make_view(3, 400, 400, 0, 32),
        make_view(4, 400, 400, 0, 32),
    ];
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(token_counts(&entries), vec![(1, 600), (2, 400)]);
}

/// Row 3 is longer than what the head has left but fits whole, so it runs
/// before the older row 2, which takes the rest as the next head.
#[test]
fn shortest_first_runs_a_prompt_that_fits_whole_before_an_older_longer_one() {
    let policy = DefaultSchedulingPolicy::new(shortest_first_config(1000));
    let mut state = default_state();
    state.prefill_queue = smallvec![
        make_view(1, 300, 300, 0, 32),
        make_view(2, 700, 700, 0, 32),
        make_view(3, 400, 400, 0, 32),
    ];
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(token_counts(&entries), vec![(1, 300), (2, 300), (3, 400)]);
}

/// Row 2's conversation is longer than the head's prompt, but all of it except
/// 200 tokens is resident, so it ranks and runs as the 200 tokens its claim
/// computes and the head takes the rest.
#[test]
fn shortest_first_sizes_a_queued_prompt_by_what_its_resident_prefix_leaves() {
    let policy = DefaultSchedulingPolicy::new(shortest_first_config(1000));
    let mut state = default_state();
    state.kv_page_size = 100;
    state.prefill_queue = smallvec![
        make_view(1, 5000, 5000, 0, 32),
        RequestView {
            resident_prefix_pages: 98,
            ..make_view(2, 10_000, 10_000, 0, 32)
        },
        make_view(3, 400, 400, 0, 32),
    ];
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(token_counts(&entries), vec![(1, 400), (2, 200), (3, 400)]);
}

#[test]
fn shortest_first_reaches_short_prompts_queued_past_the_free_slots() {
    let policy = DefaultSchedulingPolicy::new(shortest_first_config(1000));
    let mut state = default_state();
    state.max_batch_size = 3;
    state.prefill_queue = smallvec![
        make_view(1, 5000, 5000, 0, 32),
        make_view(2, 5000, 5000, 0, 32),
        make_view(3, 5000, 5000, 0, 32),
        make_view(4, 100, 100, 0, 32),
    ];
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(token_counts(&entries), vec![(1, 900), (4, 100)]);
}

/// A queued recompute resume puts a shortest-first step in arrival order: it
/// waits at the back of the queue between chunks, where the head rule never
/// reaches it.
#[test]
fn shortest_first_fills_in_arrival_order_while_a_recompute_is_queued() {
    let policy = DefaultSchedulingPolicy::new(shortest_first_config(1000));
    let mut state = default_state();
    state.prefill_queue = smallvec![
        make_view(1, 300, 300, 0, 32),
        make_view(2, 5000, 5000, 0, 32),
        make_view(3, 50, 50, 0, 32),
        RequestView {
            recompute: true,
            ..make_view(4, 100, 100, 0, 32)
        },
    ];
    assert_eq!(
        token_counts(&policy.select_prefill_requests(&state, 0)),
        vec![(1, 300), (2, 700)]
    );
}

#[test]
fn shortest_first_turns_off_the_arrival_order_holds() {
    let shortest_first = DefaultSchedulingPolicy::new(shortest_first_config(1000));
    assert!(!shortest_first.fills_prefill_in_arrival_order());
    assert!(shortest_first.fills_prefill_shortest_first());
    let arrival_order = DefaultSchedulingPolicy::new(arrival_order_config(1000));
    assert!(arrival_order.fills_prefill_in_arrival_order());
    assert!(!arrival_order.fills_prefill_shortest_first());
    // Where the fill never runs, the flag reports nothing to lift the holds.
    let unchunked = DefaultSchedulingConfig {
        enable_chunked_prefill: false,
        ..shortest_first_config(1000)
    };
    assert!(!DefaultSchedulingPolicy::new(unchunked).fills_prefill_shortest_first());
}

#[test]
fn arrival_order_puts_a_continuation_first() {
    let policy = DefaultSchedulingPolicy::new(arrival_order_config(1000));
    let mut state = default_state();
    let continuation = RequestView {
        has_started_prefill: true,
        ..make_view(9, 2000, 600, 1400, 32)
    };
    state.prefill_queue = smallvec![
        continuation,
        make_view(1, 600, 600, 0, 32),
        make_view(2, 600, 600, 0, 32),
    ];
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(token_counts(&entries), vec![(9, 600), (1, 400)]);
}

#[test]
fn arrival_order_completes_rows_in_arrival_order() {
    // Long rows finish one after another, and at most one row per step is cut
    // short.
    let policy = DefaultSchedulingPolicy::new(arrival_order_config(1024));
    let mut remaining = [8192usize; 4];
    let mut done = [0usize; 4];
    let mut step = 0usize;
    while remaining.iter().any(|&r| r > 0) {
        step += 1;
        assert!(step < 1000, "arrival-order fill failed to make progress");
        let mut state = default_state();
        state.prefill_queue = remaining
            .iter()
            .enumerate()
            .filter(|&(_, &r)| r > 0)
            .map(|(i, &r)| make_view((i + 1) as u64, 8192, r, 8192 - r, 32))
            .collect();
        let entries = policy.select_prefill_requests(&state, 24);
        let cut = entries
            .iter()
            .filter(|e| e.token_count < remaining[(e.id.0 - 1) as usize])
            .count();
        assert!(cut <= 1, "step {step} cut {cut} rows");
        assert!(entries.iter().map(|e| e.token_count).sum::<usize>() <= 1000);
        for e in entries {
            let idx = (e.id.0 - 1) as usize;
            remaining[idx] -= e.token_count;
            if remaining[idx] == 0 {
                done[idx] = step;
            }
        }
    }
    assert!(done.windows(2).all(|w| w[0] < w[1]), "got {done:?}");
    assert_eq!(done[0], 9, "the head row needs ceil(8192 / 1000) steps");
}

#[test]
fn arrival_order_skips_cancelled_rows_and_stops_at_free_slots() {
    let policy = DefaultSchedulingPolicy::new(arrival_order_config(1000));
    let mut state = default_state();
    state.max_batch_size = 3;
    state.active_decode_requests = smallvec![make_view(10, 8, 0, 4, 32)];
    let cancelled = RequestView {
        cancelled: true,
        ..make_view(1, 100, 100, 0, 32)
    };
    state.prefill_queue = smallvec![
        cancelled,
        make_view(2, 100, 100, 0, 32),
        make_view(3, 100, 100, 0, 32),
        make_view(4, 100, 100, 0, 32),
    ];
    let entries = policy.select_prefill_requests(&state, 1);
    assert_eq!(token_counts(&entries), vec![(2, 100), (3, 100)]);
}

#[test]
fn arrival_order_no_underflow_when_decode_fills_the_budget() {
    let policy = DefaultSchedulingPolicy::new(arrival_order_config(100));
    let mut state = default_state();
    state.prefill_queue = smallvec![make_view(1, 100, 100, 0, 32)];
    for decode_tokens in [100, 150] {
        assert!(
            policy
                .select_prefill_requests(&state, decode_tokens)
                .is_empty()
        );
    }
}

#[test]
fn arrival_order_ring_cap_bounds_each_row() {
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        ring_prefill_width: 300,
        ..arrival_order_config(1000)
    });
    let mut state = default_state();
    state.prefill_queue = smallvec![make_view(1, 500, 500, 0, 32), make_view(2, 500, 500, 0, 32)];
    let entries = policy.select_prefill_requests(&state, 0);
    assert_eq!(token_counts(&entries), vec![(1, 300), (2, 300)]);
}

#[test]
fn arrival_order_counts_decode_tokens_against_the_budget() {
    let policy = DefaultSchedulingPolicy::new(arrival_order_config(500));
    let mut state = default_state();
    state.prefill_queue = smallvec![make_view(1, 300, 300, 0, 32), make_view(2, 300, 300, 0, 32)];
    let entries = policy.select_prefill_requests(&state, 10);
    assert_eq!(token_counts(&entries), vec![(1, 300), (2, 190)]);
}

#[test]
fn the_fill_skips_a_cancelled_row_beside_a_recompute() {
    let mut state = default_state();
    let cancelled = RequestView {
        cancelled: true,
        ..make_view(1, 100, 100, 0, 32)
    };
    let recompute = RequestView {
        recompute: true,
        ..make_view(2, 100, 100, 0, 32)
    };
    state.prefill_queue = smallvec![cancelled, recompute];
    let policy = DefaultSchedulingPolicy::new(arrival_order_config(1000));
    assert_eq!(
        token_counts(&policy.select_prefill_requests(&state, 0)),
        vec![(2, 100)]
    );
}

fn unchunked_config(prefill_token_budget: usize) -> DefaultSchedulingConfig {
    DefaultSchedulingConfig {
        prefill_token_budget,
        enable_chunked_prefill: false,
        ..arrival_order_config(prefill_token_budget)
    }
}

/// With chunking off the budget is a soft limit: the row that reaches it runs
/// whole and ends the fill.
#[test]
fn unchunked_rows_run_whole_and_stop_at_the_budget() {
    let policy = DefaultSchedulingPolicy::new(unchunked_config(100));
    let mut state = default_state();
    state.prefill_queue = smallvec![
        make_view(1, 60, 60, 0, 32),
        make_view(2, 80, 80, 0, 32),
        make_view(3, 10, 10, 0, 32),
    ];
    assert_eq!(
        token_counts(&policy.select_prefill_requests(&state, 0)),
        vec![(1, 60), (2, 80)]
    );
    // Decode that spends the whole budget leaves no room.
    assert!(policy.select_prefill_requests(&state, 100).is_empty());
}

/// An unchunked row is charged its uncached tokens but asks for its whole
/// prompt, so it still runs whole when its claim settles on a shallower hit.
#[test]
fn unchunked_fill_charges_rows_their_uncached_tokens() {
    let policy = DefaultSchedulingPolicy::new(unchunked_config(100));
    let mut state = default_state();
    // 96 of row 1's 160 tokens are resident, so it computes 64 and row 2 fits
    // behind it.
    state.prefill_queue = smallvec![
        RequestView {
            resident_prefix_pages: 6,
            ..make_view(1, 160, 160, 0, 32)
        },
        make_view(2, 50, 50, 0, 32),
    ];
    assert_eq!(
        token_counts(&policy.select_prefill_requests(&state, 0)),
        vec![(1, 160), (2, 50)]
    );
}

#[test]
fn a_recompute_resume_chunks_beside_unchunked_rows() {
    let policy = DefaultSchedulingPolicy::new(unchunked_config(100));
    let mut state = default_state();
    state.prefill_queue = smallvec![
        make_view(1, 60, 60, 0, 32),
        RequestView {
            recompute: true,
            ..make_view(2, 300, 300, 0, 32)
        },
        make_view(3, 10, 10, 0, 32),
    ];
    assert_eq!(
        token_counts(&policy.select_prefill_requests(&state, 0)),
        vec![(1, 60), (2, 40)]
    );
}

#[test]
fn a_zero_budget_admits_every_row_whole() {
    for chunked in [true, false] {
        let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
            enable_chunked_prefill: chunked,
            ..unchunked_config(0)
        });
        let mut state = default_state();
        state.prefill_queue = smallvec![
            make_view(1, 5000, 5000, 0, 32),
            make_view(2, 7000, 7000, 0, 32),
        ];
        assert_eq!(
            token_counts(&policy.select_prefill_requests(&state, 3)),
            vec![(1, 5000), (2, 7000)]
        );
    }
}

#[test]
fn a_one_row_policy_admits_one_prompt() {
    // A step-limit graph's boot sets this; a queued recompute keeps the cap.
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        max_prefill_rows: Some(1),
        ..DefaultSchedulingConfig::default()
    });
    let recompute = RequestView {
        recompute: true,
        ..make_view(1, 100, 100, 0, 32)
    };
    for head in [make_view(1, 100, 100, 0, 32), recompute] {
        let mut state = default_state();
        state.prefill_queue = smallvec![head, make_view(2, 100, 100, 0, 32)];
        let entries = policy.select_prefill_requests(&state, 0);
        assert_eq!(token_counts(&entries), vec![(1, 100)]);
    }
}

#[test]
fn select_prefill_requests_decode_fills_batch() {
    let policy = DefaultSchedulingPolicy::default();
    let mut state = default_state();
    state.max_batch_size = 2;
    state.active_decode_requests =
        smallvec![make_view(10, 8, 0, 4, 32), make_view(11, 8, 0, 4, 32),];
    state.prefill_queue = smallvec![make_view(1, 100, 100, 0, 32)];
    // Decode already fills max_batch_size → no prefill room.
    let entries = policy.select_prefill_requests(&state, 2);
    assert_eq!(entries.len(), 0);
}

// --- select_decode_requests ---

#[test]
fn select_decode_requests_fifo_order() {
    let policy = DefaultSchedulingPolicy::default();
    let mut state = default_state();
    state.active_decode_requests = smallvec![
        make_view(10, 8, 0, 4, 32),
        make_view(11, 8, 0, 4, 32),
        make_view(12, 8, 0, 4, 32),
    ];
    let ids = policy.select_decode_requests(&state);
    assert_eq!(ids.len(), 3);
    assert_eq!(ids[0], RequestId(10));
    assert_eq!(ids[1], RequestId(11));
    assert_eq!(ids[2], RequestId(12));
}

#[test]
fn select_decode_requests_capped_by_max_batch_size() {
    let policy = DefaultSchedulingPolicy::default();
    let mut state = default_state();
    state.max_batch_size = 2;
    state.active_decode_requests = smallvec![
        make_view(10, 8, 0, 4, 32),
        make_view(11, 8, 0, 4, 32),
        make_view(12, 8, 0, 4, 32),
    ];
    let ids = policy.select_decode_requests(&state);
    assert_eq!(ids.len(), 2);
}

// --- allow_mixed_batch ---

#[test]
fn allow_mixed_batch_default_false() {
    let policy = DefaultSchedulingPolicy::default();
    assert!(!policy.allow_mixed_batch());
}

#[test]
fn allow_mixed_batch_when_in_flight_enabled() {
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    assert!(policy.allow_mixed_batch());
}

/// A step without in-flight batching plans its prompt chunk against the
/// whole budget: the decode rows it will not carry take none of it.
#[test]
fn an_unmixed_step_charges_no_decode_tokens_to_the_prefill_budget() {
    let mut state = default_state();
    state.prefill_queue = smallvec![make_view(1, 100, 100, 0, 32)];
    let mut decoder = make_view(10, 8, 0, 4, 32);
    decoder.decode_token_count = 16;
    state.active_decode_requests = smallvec![decoder];
    state.total_active_decode_count = 1;

    let mut policy = DefaultSchedulingPolicy::new(arrival_order_config(64));
    let mixed = policy.schedule(&state).expect("work is queued");
    assert!(mixed.allow_mixed_batch);
    assert_eq!(token_counts(&mixed.prefill_requests), vec![(1, 48)]);

    let mut policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_in_flight_batching: false,
        ..arrival_order_config(64)
    });
    let unmixed = policy.schedule(&state).expect("work is queued");
    assert!(!unmixed.allow_mixed_batch);
    assert_eq!(token_counts(&unmixed.prefill_requests), vec![(1, 64)]);
}

// --- end-to-end schedule() ---

#[test]
fn schedule_returns_none_when_no_work() {
    let mut policy = DefaultSchedulingPolicy::default();
    let state = default_state();
    assert!(policy.schedule(&state).is_none());
}

#[test]
fn schedule_returns_decision_with_prefill_and_decode() {
    let mut policy = DefaultSchedulingPolicy::default();
    let mut state = default_state();
    state.prefill_queue = smallvec![make_view(1, 50, 50, 0, 32)];
    state.active_decode_requests = smallvec![make_view(10, 8, 0, 4, 32)];

    let decision = policy.schedule(&state).expect("should produce a decision");
    assert_eq!(decision.prefill_requests.len(), 1);
    assert_eq!(decision.prefill_requests[0].id, RequestId(1));
    assert_eq!(decision.decode_requests.len(), 1);
    assert_eq!(decision.decode_requests[0], RequestId(10));
    assert!(!decision.allow_mixed_batch); // default config
}

#[test]
fn a_widened_decode_row_spends_its_whole_tail_of_the_prefill_budget() {
    // Decode tokens come out of the prefill budget when mixing is on.
    let mut policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_in_flight_batching: true,
        enable_chunked_prefill: true,
        prefill_token_budget: 100,
        ..DefaultSchedulingConfig::default()
    });
    let mut state = default_state();
    state.prefill_queue = smallvec![make_view(1, 250, 250, 0, 32)];
    let mut widened = make_view(10, 8, 0, 4, 32);
    widened.decode_token_count = 5;
    state.active_decode_requests = smallvec![widened];

    let decision = policy.schedule(&state).expect("should produce a decision");
    assert_eq!(decision.prefill_requests.len(), 1);
    assert_eq!(
        decision.prefill_requests[0].token_count, 95,
        "the five tokens the widened row feeds leave 95 of the budget",
    );
}

#[test]
fn schedule_decode_only_when_prefill_queue_empty() {
    let mut policy = DefaultSchedulingPolicy::default();
    let mut state = default_state();
    state.active_decode_requests = smallvec![make_view(10, 8, 0, 4, 32)];

    let decision = policy.schedule(&state).expect("should produce a decision");
    assert_eq!(decision.prefill_requests.len(), 0);
    assert_eq!(decision.decode_requests.len(), 1);
}

// --- prefix-aware prefill ---

/// A fresh 160-token request (ten 16-token pages) whose page keys are
/// `base + 1 ..= base + 10`: two requests share a prefix exactly as long as
/// their bases agree.
fn keyed_view(id: u64, base: u128) -> RequestView {
    RequestView {
        prefix_keys: Some((1..=10).map(|i| PageKey(base + i)).collect::<Arc<[_]>>()),
        ..make_view(id, 160, 160, 0, 32)
    }
}

fn prefix_aware_policy() -> DefaultSchedulingPolicy {
    DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 48,
        ..DefaultSchedulingConfig::default()
    })
}

fn ids(entries: &[engine_core::PrefillEntry]) -> Vec<u64> {
    entries.iter().map(|e| e.id.0).collect()
}

#[test]
fn prefix_aware_defers_followers_behind_the_first_of_a_shared_prefix() {
    let policy = prefix_aware_policy();
    let mut state = default_state();
    state.prefill_queue = (1..=4).map(|id| keyed_view(id, 0)).collect();
    let (entries, deferred) = policy.select_prefill_with_deferrals(&state, 0);
    assert_eq!(ids(&entries), [1]);
    assert_eq!(
        deferred.iter().map(|d| d.id.0).collect::<Vec<_>>(),
        [2, 3, 4],
    );
}

#[test]
fn prefix_aware_waits_for_a_dispatched_leader_instead_of_admitting_the_oldest() {
    let policy = prefix_aware_policy();
    let mut state = default_state();
    state.in_flight_prefills = smallvec![RequestView {
        has_started_prefill: true,
        ..keyed_view(1, 0)
    }];
    state.prefill_queue = (2..=3).map(|id| keyed_view(id, 0)).collect();
    let (entries, deferred) = policy.select_prefill_with_deferrals(&state, 0);
    assert!(entries.is_empty(), "the leader's commit is one retire away");
    assert_eq!(deferred.len(), 2);
}

#[test]
fn prefix_aware_ignores_a_cancelled_in_flight_leader() {
    let policy = prefix_aware_policy();
    let mut state = default_state();
    state.in_flight_prefills = smallvec![RequestView {
        has_started_prefill: true,
        cancelled: true,
        ..keyed_view(1, 0)
    }];
    state.prefill_queue = (2..=3).map(|id| keyed_view(id, 0)).collect();
    let (entries, deferred) = policy.select_prefill_with_deferrals(&state, 0);
    assert_eq!(ids(&entries), [2]);
    assert_eq!(deferred.iter().map(|d| d.id.0).collect::<Vec<_>>(), [3]);
}

#[test]
fn prefix_aware_releases_followers_once_the_prefix_is_resident() {
    let policy = prefix_aware_policy();
    let mut state = default_state();
    state.prefill_queue = (1..=3)
        .map(|id| RequestView {
            resident_prefix_pages: 9,
            ..keyed_view(id, 0)
        })
        .collect();
    let (entries, deferred) = policy.select_prefill_with_deferrals(&state, 0);
    assert_eq!(ids(&entries), [1, 2, 3]);
    assert!(deferred.is_empty());
}

#[test]
fn prefix_aware_does_not_defer_unrelated_or_barely_related_prompts() {
    let policy = prefix_aware_policy();
    let mut state = default_state();
    state.prefill_queue = smallvec![keyed_view(1, 0), keyed_view(2, 100), keyed_view(3, 200)];
    let (entries, deferred) = policy.select_prefill_with_deferrals(&state, 0);
    assert_eq!(ids(&entries), [1]);
    assert!(deferred.is_empty());

    // Two shared pages (32 tokens) are under the 48-token chunk.
    let mut barely = keyed_view(2, 100);
    let mut keys: Vec<PageKey> = barely.prefix_keys.take().unwrap().to_vec();
    keys[0] = PageKey(1);
    keys[1] = PageKey(2);
    barely.prefix_keys = Some(keys.into());
    state.prefill_queue = smallvec![keyed_view(1, 0), barely];
    let (entries, deferred) = policy.select_prefill_with_deferrals(&state, 0);
    assert_eq!(ids(&entries), [1]);
    assert!(deferred.is_empty());
}
