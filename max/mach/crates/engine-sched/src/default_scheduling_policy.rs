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
//! Default scheduling policy: decode-first FIFO with configurable
//! chunked prefill and in-flight batching.
//!
//! Direct port of `InferenceEngine/DefaultSchedulingPolicy.{h,cpp}`
//! from the C++ prototype.
//!
//! ## Scheduling algorithm
//!
//! Each call to `schedule()` produces one [`SchedulingDecision`] (or
//! `None` when there is no work). The decision is built in five
//! ordered steps:
//!
//! 1. **Select decode candidates** (`select_decode_requests`).
//!    All active decode requests are collected in FIFO order, up to
//!    `max_batch_size`. This always runs, even when a prefill-only
//!    batch will be issued, so the Scheduler can use the decode list
//!    as a fallback if prefill KV allocation fails.
//!
//! 2. **Check mixed-batch** (`allow_mixed_batch`).
//!    Returns `config.enable_in_flight_batching`. When `false`
//!    (default), prefill and decode are issued in separate batches and
//!    their token budgets are independent. When `true`, they share one
//!    batch and decode tokens consume part of the prefill token budget.
//!
//! 3. **Select prefill candidates** (`select_prefill_requests`).
//!    Walks the prefill queue in FIFO order. KV capacity is the unified
//!    manager's call, made at claim time (demand-based admission in the
//!    scheduler), not the policy's.
//!
//!    Admitted requests are token-budgeted against
//!    `prefill_token_budget`. When chunked prefill is on, a request
//!    that would exceed the remaining budget is split and the loop
//!    stops. When chunked prefill is off, the budget is a soft limit:
//!    the over-budget request is admitted at full size and the loop
//!    stops. The first request in the queue is always admitted
//!    (possibly chunked), so the queue always makes progress.
//!
//! 4. **Early exit**: if both lists are empty, return `None`.
//!
//! ## Configurable features
//!
//! Each feature is controlled by a [`DefaultSchedulingConfig`] field.
//! All defaults match the C++ in-class initializers.
//!
//! 1. **Decode-first FIFO** (always on, not configurable).
//!    Every tick selects active decode requests in FIFO order, capped
//!    at `state.max_batch_size`. Decode is always scheduled — keeping
//!    streaming requests on a tight inter-token-latency budget.
//!
//! 2. **Prefill rows** (`max_prefill_rows`, default `None`). The most
//!    prompts one step takes, within the batch's free seats; the boot sets
//!    `Some(1)` for a graph whose steps hold one prompt row.
//!
//! 3. **Chunked prefill** (`enable_chunked_prefill`, default `true`).
//!    What to do when a request would exceed `prefill_token_budget`.
//!    On → admit a partial chunk and resume next tick. Off → admit
//!    the request at full size (budget becomes a soft limit) and stop.
//!    Three sub-cases handled inside `select_prefill_requests`: first
//!    request oversizes the budget (chunk to budget); later request
//!    pushes total over (chunk remainder, or admit full + stop); within
//!    budget (admit full).
//!
//! 4. **In-flight batching** (`enable_in_flight_batching`, default
//!    `false`). Whether prefill and decode may share the same
//!    [`engine_core::ReadyBatch`]. On → mixed batches; decode tokens
//!    count against the prefill token budget (1 each). Off → separate
//!    batches; Scheduler falls back to decode-only if prefill KV
//!    claims fail.
//!
//! 5. **Prefix-aware prefill** (always on). Hold a fresh prefill back while an earlier request with the same long prompt prefix
//!    is still computing it, so it claims after the leader's chunks commit and
//!    reuses them. See [`crate::prefix_defer`].
//!
//! ## What's deliberately *not* here
//!
//! Three different reasons items don't appear, distinguished:
//!
//! - **Design choice** — *pre-emptive eviction*. The policy never
//!   evicts. Same in C++: "no preemptive eviction; decode OOM
//!   preemption is handled reactively by the Scheduler."
//!
//! - **Not present anywhere** —
//!   *priority queues / scheduling fairness*. Neither C++ nor Rust
//!   has the concept. No `RequestPriority` field, no class-based
//!   ordering. Strict FIFO across the board. Would need new types
//!   if anyone wanted it; not a hook gap.
//!
//! - **The scheduler's job** —
//!   *physical GPU dispatch / `ReadyBatch` construction*. The
//!   [`crate::Scheduler`] takes the logical `SchedulingDecision` this
//!   policy produces and turns it into a `ReadyBatch` (claims KV pages,
//!   builds `SequenceInfo`s, assembles token arrays).
//!
//! (Not in this list because they ARE here: chunked prefill and in-flight
//! batching are implemented and toggled by config flags.)
//!
//! ## Extensibility model
//!
//! The C++ source exposes 6 `protected virtual` hooks
//! (`shouldAdmitRequest`, `selectPrefillRequests`,
//! `selectDecodeRequests`, `selectEvictRequests`,
//! `computeNumDecodeSteps`, `allowMixedBatch`) and declares
//! `schedule()` as `final`. The Rust port has one policy: the hooks are
//! inherent `pub fn` methods, and the scheduler holds this concrete type.
//! Tests that need a decision the policy would not make rewrite it through
//! the policy's test-only `edit` field.

use engine_core::{
    PrefillEntry, RequestId, RequestView, SchedulingDecision, SchedulingState,
    SpecCompatibilityOptions,
};
use smallvec::{SmallVec, smallvec};

use crate::prefix_defer::{self, Deferral};

/// How a step's prefill budget is split across the queued prompts, when
/// chunked prefill is on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrefillStrategy {
    /// First come, first served: the oldest prompt takes the budget first,
    /// each row whole except the last that fits. The default in `vLLM`, `SGLang`
    /// and TensorRT-LLM.
    #[default]
    Fcfs,
    /// Shortest job first: the queue head takes up to `prefill_head_share` of
    /// the budget, then the other prompts go shortest remaining first, each
    /// only if it fits whole. A short prompt then finishes in the step that
    /// schedules it instead of queueing behind a long one's chunks, and the
    /// oldest prompt still progresses every step.
    Sjf,
}

/// Configuration for [`DefaultSchedulingPolicy`].
///
/// Direct port of C++ `DefaultSchedulingConfig`. Field defaults match
/// the C++ in-class initializers.
#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DefaultSchedulingConfig {
    /// The most prompt rows one step takes; `None` is up to the batch's free
    /// seats. Set by the boot from the graph's step limits, never a flag.
    #[serde(skip)]
    pub max_prefill_rows: Option<usize>,
    /// Allow partial prefill when over the token budget.
    pub enable_chunked_prefill: bool,
    pub enable_in_flight_batching: bool,
    pub prefill_token_budget: usize,
    /// How the prefill budget is split across the queued prompts. See
    /// [`PrefillStrategy`].
    pub prefill_strategy: PrefillStrategy,
    /// Fraction of the prefill budget the queue head takes before
    /// [`PrefillStrategy::Sjf`] fills the rest; it also takes what the rest
    /// leaves.
    pub prefill_head_share: f64,
    /// Per-row prefill chunk cap (windowed ring active width). Bounds each
    /// co-batched prefill row so a single sequence never exceeds its ring,
    /// mirroring the scheduler backstop clamp. `0` means "no per-row cap".
    pub ring_prefill_width: usize,
    /// Optional KV-pressure threshold in percent. Unset keeps the 90% rule
    /// on the data-parallel step, with no valve on a one-replica engine.
    /// When set, uses joint pressure on every step: only prefills already
    /// holding KV continue above the threshold. `0` or `>= 100` disables
    /// both rules.
    pub decode_priority_kv_pct: Option<f64>,
    /// How many of a replica's tier (dKV connector) lookups may be unanswered
    /// at once; `0` (the default) is unbounded.
    pub max_pending_tier_lookups: usize,
}

impl Default for DefaultSchedulingConfig {
    fn default() -> Self {
        Self {
            max_prefill_rows: None,
            enable_chunked_prefill: true,
            enable_in_flight_batching: false,
            prefill_token_budget: 2048,
            prefill_strategy: PrefillStrategy::Fcfs,
            prefill_head_share: 0.25,
            ring_prefill_width: 2048,
            decode_priority_kv_pct: None,
            max_pending_tier_lookups: 0,
        }
    }
}

/// Decode-first FIFO scheduling policy.
#[derive(Default)]
pub struct DefaultSchedulingPolicy {
    config: DefaultSchedulingConfig,
    /// Test seam: rewrites each decision [`Self::schedule`] returns, so a
    /// test can drive the scheduler with a decision this policy would not
    /// make (a left-out decode row).
    #[cfg(any(test, feature = "test-util"))]
    #[allow(clippy::type_complexity)]
    pub edit: Option<
        Box<
            dyn FnMut(&SchedulingState, Option<SchedulingDecision>) -> Option<SchedulingDecision>
                + Send
                + Sync,
        >,
    >,
}

impl std::fmt::Debug for DefaultSchedulingPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DefaultSchedulingPolicy")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl DefaultSchedulingPolicy {
    #[must_use]
    pub fn new(config: DefaultSchedulingConfig) -> Self {
        Self {
            config,
            #[cfg(any(test, feature = "test-util"))]
            edit: None,
        }
    }

    // ---- Protected-hook ports (public methods on the Rust struct) ----

    /// Select prefill candidates and compute per-request token counts.
    ///
    /// `decode_tokens_in_batch` is the number of decode tokens already
    /// committed to the batch (counts toward the prefill token budget
    /// when mixing is on).
    #[must_use]
    pub fn select_prefill_requests(
        &self,
        state: &SchedulingState,
        decode_tokens_in_batch: usize,
    ) -> SmallVec<[PrefillEntry; 32]> {
        self.select_prefill_with_deferrals(state, decode_tokens_in_batch)
            .0
    }

    /// [`Self::select_prefill_requests`] plus the fresh requests prefix-aware
    /// admission held back, for telemetry.
    ///
    /// Never starves: when the deferral would leave the step with no prefill
    /// and no dispatched prefill is left to commit anything, the oldest
    /// deferred request is admitted after all.
    #[must_use]
    pub fn select_prefill_with_deferrals(
        &self,
        state: &SchedulingState,
        decode_tokens_in_batch: usize,
    ) -> (SmallVec<[PrefillEntry; 32]>, SmallVec<[Deferral; 8]>) {
        let mut deferrals = prefix_defer::plan(state, self.config.prefill_token_budget, |view| {
            !view.cancelled
        });
        if deferrals.is_empty() {
            return (
                self.select_prefill_inner(state, decode_tokens_in_batch),
                deferrals,
            );
        }
        let mut entries = self.select_prefill_without(state, &deferrals, decode_tokens_in_batch);
        if entries.is_empty() && state.in_flight_prefills.is_empty() {
            deferrals.remove(0);
            entries = self.select_prefill_without(state, &deferrals, decode_tokens_in_batch);
        }
        for deferral in &deferrals {
            engine_telemetry::metrics::record_prefix_defer(deferral.reason);
        }
        (entries, deferrals)
    }

    fn select_prefill_without(
        &self,
        state: &SchedulingState,
        deferrals: &[Deferral],
        decode_tokens_in_batch: usize,
    ) -> SmallVec<[PrefillEntry; 32]> {
        let mut visible = state.clone();
        visible
            .prefill_queue
            .retain(|view| !deferrals.iter().any(|d| d.id == view.id));
        self.select_prefill_inner(&visible, decode_tokens_in_batch)
    }

    //
    // `unused_assignments` fires because the `push!` macro bumps
    // `tokens_used` in branches that immediately `break;` — matching
    // C++ where the lambda still updates `tokensUsed` on the
    // partial-chunk path. The bump is structurally part of the
    // accounting even when the loop exits next; rewriting to skip
    // the bump would diverge from C++ and obscure the budget logic.
    #[allow(unused_assignments)]
    fn select_prefill_inner(
        &self,
        state: &SchedulingState,
        decode_tokens_in_batch: usize,
    ) -> SmallVec<[PrefillEntry; 32]> {
        let mut entries: SmallVec<[PrefillEntry; 32]> = SmallVec::new();
        if state.prefill_queue.is_empty() {
            return entries;
        }

        // If decode already fills the batch, no room for prefill. An import's
        // reserved seat is decode's already.
        let current_batch_size = state.active_decode_requests.len() + state.reserved_import_seats;
        if current_batch_size >= state.max_batch_size {
            return entries;
        }

        let budget = self.config.prefill_token_budget;
        let has_budget = budget > 0;
        // Decode tokens (1 each) count toward the prefill token budget.
        let mut tokens_used = decode_tokens_in_batch;

        let row_cap = self.static_row_cap();
        // The prompt rows this step may still take.
        let slots = (state.max_batch_size - current_batch_size)
            .min(self.config.max_prefill_rows.unwrap_or(usize::MAX));

        // Inline append + bump (replaces the C++ `try_add` lambda).
        // Kept inline rather than as a closure because Rust's borrow
        // checker can't see through `&mut entries, &mut tokens_used`
        // when one of the arguments derives from `tokens_used` itself.
        macro_rules! push {
            ($view:expr, $token_count:expr) => {{
                let tc = ($token_count).min(row_cap);
                if tc > 0 {
                    entries.push(PrefillEntry {
                        id: $view.id,
                        token_count: tc,
                    });
                    tokens_used += tc;
                }
            }};
        }

        // Fill the budget across the queued cohort by the configured strategy.
        // Skip it when decode already consumed the budget (no room, and guards
        // the `budget - tokens_used` subtraction) or when any recompute resume
        // is queued — recompute keeps the greedy chunk-to-budget path so a
        // large `prompt + generated` re-prefill is handled as before.
        let cohort_fill = self.config.enable_chunked_prefill
            && has_budget
            && tokens_used < budget
            && !state.prefill_queue.iter().any(|v| v.recompute);
        if cohort_fill {
            let fill = match self.config.prefill_strategy {
                PrefillStrategy::Fcfs => Self::fill_prefill_in_arrival_order,
                PrefillStrategy::Sjf => Self::fill_prefill_shortest_first,
            };
            fill(self, state, budget - tokens_used, slots, &mut entries);
        } else {
            for view in &state.prefill_queue {
                if entries.len() >= slots {
                    break;
                }
                let active_len = view.remaining_prefill_tokens;
                let is_first_prefill = tokens_used == 0;
                // Recompute resumes are chunkable even when chunked prefill is
                // globally off, so a large `prompt + generated` re-prefill can't
                // monopolize a step and inflate other requests' TTFT.
                let chunkable = self.config.enable_chunked_prefill || view.recompute;

                if has_budget && !is_first_prefill && tokens_used + active_len > budget {
                    if chunkable && tokens_used < budget {
                        // Chunkable: fit a partial chunk and stop.
                        push!(view, budget - tokens_used);
                    } else if !chunkable && tokens_used < budget {
                        // Not chunkable: the budget is a soft limit
                        // — admit at full size and stop.
                        push!(view, active_len);
                    }
                    // Either way, stop admitting more prefills.
                    break;
                }

                // Within budget (or first request — always admitted).
                if has_budget && is_first_prefill && chunkable && active_len > budget {
                    // First request exceeds budget — chunk it.
                    push!(view, budget);
                } else {
                    push!(view, active_len);
                }

                if has_budget && tokens_used >= budget {
                    break;
                }
            }
        }

        entries
    }

    /// Static per-row prefill-chunk ceiling in tokens: the ring width, or
    /// `usize::MAX` when `ring_prefill_width` is 0 (uncapped).
    fn static_row_cap(&self) -> usize {
        if self.config.ring_prefill_width > 0 {
            self.config.ring_prefill_width
        } else {
            usize::MAX
        }
    }

    /// The first `slots` queued rows a cohort fill may give tokens to, each with
    /// the tokens its claim will compute (see [`Self::uncached_prefill_tokens`])
    /// and its per-row cap `min(that, ring width)`.
    ///
    /// Sizing by the uncached tokens matters on multi-turn traffic: a queued
    /// follow-up's `remaining_prefill_tokens` still counts its resident prefix,
    /// and the claim clips the row back to the uncached tail, so a fill sized
    /// by the whole conversation leaves that row's share of the budget unused.
    fn prefill_candidates<'a>(
        &'a self,
        state: &'a SchedulingState,
        slots: usize,
    ) -> impl Iterator<Item = (&'a RequestView, usize, usize)> + 'a {
        let ring_cap = self.static_row_cap();
        state
            .prefill_queue
            .iter()
            // A cancelled request terminates at retirement; never spend prefill
            // budget on it (and never let it hold a cohort slot).
            .filter(|view| !view.cancelled && view.remaining_prefill_tokens > 0)
            .map(move |view| {
                let need = Self::uncached_prefill_tokens(view, state.kv_page_size);
                (view, need, need.min(ring_cap))
            })
            .filter(|&(_, _, cap)| cap > 0)
            .take(slots)
    }

    /// Fill `available` prefill tokens in queue order, each row whole except the last
    /// that fits.
    fn fill_prefill_in_arrival_order(
        &self,
        state: &SchedulingState,
        available: usize,
        slots: usize,
        entries: &mut SmallVec<[PrefillEntry; 32]>,
    ) {
        let mut room = available;
        let mut total = 0usize;
        for (view, _, cap) in self.prefill_candidates(state, slots) {
            if room == 0 {
                break;
            }
            let token_count = cap.min(room);
            room -= token_count;
            total += token_count;
            entries.push(PrefillEntry {
                id: view.id,
                token_count,
            });
        }
        debug_assert!(
            total <= available,
            "arrival-order fill assigned {total} tokens beyond the step budget",
        );
    }

    /// Fill `available` prefill tokens shortest remaining prompt first, around
    /// the queue head, the oldest admitted prompt.
    ///
    /// The head first takes up to `prefill_head_share` of the room. The other
    /// prompts then go shortest first, each only if it fits whole, and the head
    /// takes what they leave. Once the head finishes, the oldest prompt left
    /// takes the rest of the room, partial if it does not fit. A step therefore
    /// leaves at most one row partial, the oldest unfinished prompt, which
    /// returns to the front of the queue when its chunk retires and takes the
    /// head share on the next step, so no prompt starves. Entries are emitted
    /// in queue order, which the scheduler relies on when it puts held rows
    /// back.
    fn fill_prefill_shortest_first(
        &self,
        state: &SchedulingState,
        available: usize,
        slots: usize,
        entries: &mut SmallVec<[PrefillEntry; 32]>,
    ) {
        // Every admitted prompt, in queue order, so a short one queued past
        // the free slots can still take one of them, with the tokens it still
        // has to compute and its cap.
        let cand: SmallVec<[(&RequestView, usize, usize); 32]> =
            self.prefill_candidates(state, usize::MAX).collect();
        let Some(&(_, head_need, head_cap)) = cand.first() else {
            return;
        };
        if slots == 0 {
            return;
        }
        let whole = |i: usize| cand[i].2 == cand[i].1;
        let head_share = self.config.prefill_head_share.clamp(0.0, 1.0);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let head_room = (available as f64 * head_share) as usize;
        let mut plan: SmallVec<[usize; 32]> = smallvec![0usize; cand.len()];
        plan[0] = head_cap.min(head_room);
        let mut room = available - plan[0];
        let mut rows = 1;

        let mut fits: SmallVec<[usize; 32]> = (1..cand.len()).filter(|&i| whole(i)).collect();
        // A stable sort keeps queue order among equal lengths.
        fits.sort_by_key(|&i| cand[i].1);
        for i in fits {
            if rows == slots || cand[i].1 > room {
                break;
            }
            plan[i] = cand[i].1;
            room -= plan[i];
            rows += 1;
        }
        let top_up = (head_cap - plan[0]).min(room);
        plan[0] += top_up;
        room -= top_up;

        // Every prompt older than the first one left unplanned finishes in
        // this step, so that prompt is the next head and may run partial.
        if plan[0] == head_need
            && room > 0
            && rows < slots
            && let Some(next) = (1..cand.len()).find(|&i| plan[i] == 0)
        {
            plan[next] = cand[next].2.min(room);
        }

        let mut total = 0usize;
        for (&(view, _, _), &token_count) in cand.iter().zip(&plan) {
            if token_count == 0 {
                continue;
            }
            total += token_count;
            entries.push(PrefillEntry {
                id: view.id,
                token_count,
            });
        }
        debug_assert!(
            total <= available,
            "shortest-first fill assigned {total} tokens beyond the step budget",
        );
    }

    /// The prompt tokens `view` computes once a claim made now reuses its
    /// resident prefix. A queued prompt's `remaining_prefill_tokens` still
    /// counts its cached tokens, since the claim is what reads the cache, so a
    /// follow-up turn would otherwise rank and plan as long as its whole
    /// conversation. A claim always computes at least one token.
    fn uncached_prefill_tokens(view: &RequestView, page_size: usize) -> usize {
        if view.has_started_prefill || view.recompute {
            return view.remaining_prefill_tokens;
        }
        view.remaining_prefill_tokens
            .saturating_sub(view.resident_prefix_pages * page_size)
            .max(1)
    }

    /// Select decode candidates ordered by priority (FIFO by default).
    #[must_use]
    #[allow(
        clippy::unused_self,
        reason = "a policy method; the default reads no state of its own"
    )]
    pub fn select_decode_requests(&self, state: &SchedulingState) -> SmallVec<[RequestId; 32]> {
        let mut ids: SmallVec<[RequestId; 32]> = SmallVec::new();
        for view in &state.active_decode_requests {
            if ids.len() >= state.max_batch_size {
                break;
            }
            ids.push(view.id);
        }
        ids
    }

    /// Returns `true` if prefill and decode sequences may share the
    /// same batch. Maps to `config.enable_in_flight_batching` by
    /// default.
    #[must_use]
    #[allow(clippy::unused_self, clippy::needless_pass_by_value)]
    pub fn allow_mixed_batch(&self, _state: &SchedulingState) -> bool {
        self.config.enable_in_flight_batching
    }
}

impl DefaultSchedulingPolicy {
    /// Given the full scheduling state, produce a logical batch decision, or
    /// `None` if no work is available. The decision carries only request IDs
    /// and intent; the scheduler turns it into a physical `ReadyBatch`.
    pub fn schedule(&mut self, state: &SchedulingState) -> Option<SchedulingDecision> {
        let decision = self.plan(state);
        #[cfg(any(test, feature = "test-util"))]
        if let Some(edit) = &mut self.edit {
            return edit(state, decision);
        }
        decision
    }

    /// Produce a `SchedulingDecision` by calling the per-step hooks in order.
    /// Mirrors the C++ `schedule()` body.
    fn plan(&self, state: &SchedulingState) -> Option<SchedulingDecision> {
        // A data-parallel replica plans against its own share of the step, so
        // the cohort fill splits the tokens the replica actually gets.
        // Planned against the whole budget, one long prompt's allocation alone
        // exceeds the share, and the replica's truncation then drops every row
        // queued behind it. The capped copy's budget is the cap, so it does
        // not come back here.
        if let Some(cap) = state
            .prefill_token_cap
            .filter(|&cap| cap < self.config.prefill_token_budget)
        {
            return Self::new(DefaultSchedulingConfig {
                prefill_token_budget: cap,
                ..self.config
            })
            .plan(state);
        }

        // Decode candidates are always selected regardless of
        // `allow_mixed_batch` so the Scheduler can use them as a
        // decode-only fallback when all prefill KV claims fail
        // (eliminates the double policy call from the old design).
        let decode_ids = self.select_decode_requests(state);

        // Determine whether prefill and decode may share the same batch.
        let mixed = self.allow_mixed_batch(state);

        // Decode tokens count toward the prefill token budget when
        // mixing is on. When `mixed = false` the two lists are
        // scheduled as separate batches and budgets are independent.
        // NOTE: the `mixed = false` path with simultaneous non-empty
        // decode and prefill queues is not covered by tests — the
        // budget accounting is correct (decode tokens don't count) but
        // the edge case where a full decode batch leaves the prefill
        // budget unconstrained is worth a dedicated test.
        // A widened row feeds its whole tail, so charging it one token would
        // over-admit prefill against a step that is already wider.
        let decode_tokens_in_batch = if mixed {
            state.active_decode_requests[..decode_ids.len()]
                .iter()
                .map(|v| v.decode_token_count)
                .sum()
        } else {
            0
        };
        let (prefill_entries, deferrals) =
            self.select_prefill_with_deferrals(state, decode_tokens_in_batch);

        if decode_ids.is_empty() && prefill_entries.is_empty() {
            return None;
        }

        Some(SchedulingDecision {
            prefill_requests: prefill_entries,
            decode_requests: decode_ids,
            allow_mixed_batch: mixed,
            prefix_deferred: deferrals.iter().map(|d| d.id).collect(),
        })
    }

    /// Scheduling feature switches that affect spec compatibility.
    #[must_use]
    pub fn spec_compatibility_options(&self) -> SpecCompatibilityOptions {
        SpecCompatibilityOptions {
            spec_overlap_support: engine_core::config::SpecOverlapSupport::Unsupported,
            enable_chunked_prefill: self.config.enable_chunked_prefill,
            enable_in_flight_batching: self.config.enable_in_flight_batching,
        }
    }

    /// Per-sequence prefill token cap, if any. Windowed (SWA) models need
    /// `Some(cap)` with `cap` no greater than the ring prefill width so a
    /// windowed allocation class never exceeds its `window + reserve` live
    /// pages mid-prefill.
    #[must_use]
    pub fn max_prefill_tokens_per_sequence(&self) -> Option<usize> {
        // Only enabled chunking with a nonzero budget guarantees a per-forward cap.
        if self.config.enable_chunked_prefill && self.config.prefill_token_budget > 0 {
            Some(self.config.prefill_token_budget)
        } else {
            None
        }
    }
    /// Largest number of prefill tokens one forward carries across all
    /// co-batched rows, if bounded. Startup sizes its prefill warmup from it.
    #[must_use]
    pub fn max_prefill_tokens_per_forward(&self) -> Option<usize> {
        // Chunked prefill caps the whole cohort's token count at the budget
        // (each row at most that, the sum never past it), which is exactly
        // what `max_prefill_tokens_per_sequence` reports for a chunked
        // policy. With chunking off (or a zero budget, i.e. no bound at all) a
        // fresh row prefills its whole prompt in one forward, so no bound
        // exists below `max_seq_len`.
        self.max_prefill_tokens_per_sequence()
    }

    /// Whether the policy fills the prefill budget in arrival order, so the
    /// scheduler must keep that order for held and in-flight prefill rows.
    #[must_use]
    pub fn fills_prefill_in_arrival_order(&self) -> bool {
        !self.fills_prefill_shortest_first()
    }

    /// Whether the policy fills the prefill budget shortest prompt first.
    #[must_use]
    pub fn fills_prefill_shortest_first(&self) -> bool {
        // Where `select_prefill_inner` runs the fill; it also yields to queue
        // order while a recompute resume is queued.
        self.config.prefill_strategy == PrefillStrategy::Sjf
            && self.config.enable_chunked_prefill
            && self.config.prefill_token_budget > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_prefill_cap_reflects_chunking_and_budget() {
        let capped = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
            enable_chunked_prefill: true,
            prefill_token_budget: 512,
            ..DefaultSchedulingConfig::default()
        });
        assert_eq!(capped.max_prefill_tokens_per_sequence(), Some(512));

        let chunking_off = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
            enable_chunked_prefill: false,
            prefill_token_budget: 512,
            ..DefaultSchedulingConfig::default()
        });
        assert_eq!(chunking_off.max_prefill_tokens_per_sequence(), None);

        let zero_budget = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
            enable_chunked_prefill: true,
            prefill_token_budget: 0,
            ..DefaultSchedulingConfig::default()
        });
        assert_eq!(zero_budget.max_prefill_tokens_per_sequence(), None);
    }

    /// `max_prefill_tokens_per_forward` is what startup's prefill warmup
    /// sizes itself from, so it must track the same chunking/budget facts the
    /// admission paths enforce: a chunked policy's cohort never exceeds the
    /// budget, and with chunking off no bound below `max_seq_len` exists.
    #[test]
    fn per_forward_cap_tracks_chunking_and_budget() {
        let capped = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
            enable_chunked_prefill: true,
            prefill_token_budget: 512,
            ..DefaultSchedulingConfig::default()
        });
        assert_eq!(capped.max_prefill_tokens_per_forward(), Some(512));
        assert_eq!(
            capped.max_prefill_tokens_per_forward(),
            capped.max_prefill_tokens_per_sequence(),
        );

        let chunking_off = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
            enable_chunked_prefill: false,
            prefill_token_budget: 512,
            ..DefaultSchedulingConfig::default()
        });
        assert_eq!(chunking_off.max_prefill_tokens_per_forward(), None);

        let zero_budget = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
            enable_chunked_prefill: true,
            prefill_token_budget: 0,
            ..DefaultSchedulingConfig::default()
        });
        assert_eq!(zero_budget.max_prefill_tokens_per_forward(), None);
    }

    /// A windowed model's chunked prefill keeps its per-forward bound inside
    /// `ring_prefill_width` (the boot-time invariant the driver asserts via
    /// `max_prefill_tokens_per_sequence`), so warmup at the per-forward cap
    /// covers the largest chunk the scheduler can ever dispatch — the M3 shape:
    /// chunked prefill on, budget equal to the ring width. Chunking off is
    /// rejected at boot for windowed models, so only the capped shape runs.
    #[test]
    fn windowed_per_forward_cap_never_exceeds_the_ring_width() {
        let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
            enable_chunked_prefill: true,
            prefill_token_budget: 8192,
            ring_prefill_width: 8192,
            ..DefaultSchedulingConfig::default()
        });
        let cap = policy
            .max_prefill_tokens_per_forward()
            .expect("chunked cap");
        assert_eq!(cap, 8192);
        assert!(cap <= 8192, "warmup must not exceed the windowed ring");
    }

    fn single_prefill_state(remaining: usize) -> SchedulingState {
        SchedulingState {
            prefill_queue: smallvec![RequestView {
                remaining_prefill_tokens: remaining,
                ..RequestView::default()
            }],
            max_batch_size: 8,
            ..SchedulingState::default()
        }
    }

    #[test]
    fn non_windowed_ring_does_not_cap_prefill() {
        let cfg = || DefaultSchedulingConfig {
            enable_chunked_prefill: true,
            prefill_token_budget: 8192,
            ring_prefill_width: usize::MAX,
            ..DefaultSchedulingConfig::default()
        };
        let state = single_prefill_state(8192);

        let policy = DefaultSchedulingPolicy::new(cfg());
        let entries = policy.select_prefill_requests(&state, 0);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].token_count, 8192);
    }

    #[test]
    fn windowed_ring_caps_prefill_per_row() {
        let cfg = || DefaultSchedulingConfig {
            enable_chunked_prefill: true,
            prefill_token_budget: 8192,
            ring_prefill_width: 2048,
            ..DefaultSchedulingConfig::default()
        };
        let state = single_prefill_state(8192);

        let policy = DefaultSchedulingPolicy::new(cfg());
        let entries = policy.select_prefill_requests(&state, 0);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].token_count, 2048);
    }

    #[test]
    fn wider_ring_prefill_width_raises_per_row_cap() {
        let cfg = || DefaultSchedulingConfig {
            enable_chunked_prefill: true,
            prefill_token_budget: 8192,
            ring_prefill_width: 8192,
            ..DefaultSchedulingConfig::default()
        };
        let state = single_prefill_state(8192);

        let policy = DefaultSchedulingPolicy::new(cfg());
        let entries = policy.select_prefill_requests(&state, 0);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].token_count, 8192);
    }
}
