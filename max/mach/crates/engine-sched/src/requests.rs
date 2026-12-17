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
//! The scheduler's requests: one [`Entry`] per request it has drained, keyed
//! by id, with the [`Phase`] that says where the request is.
//!
//! ```text
//! RequestManager::enqueue ─→ incoming ─→ drain_incoming ─→ Queued ⇄ Running ─→ release
//!                                              │                     ▲
//!                                              └─→ Importing ────────┘ activate_import
//!                                                     └─→ Queued      fall_back_import
//! ```
//!
//! [`Requests`] is owned by the scheduler thread and needs no lock. What other
//! threads see goes through [`RequestManager`]: the incoming and cancel queues,
//! the waiting count `--max-queue-size` caps, and the completed results a
//! polling caller reads.
//!
//! Result retention: a polling request (no `stream`) leaves its generated
//! tokens in the manager's completed results at [`Requests::release`]; a
//! streaming or cancelled request leaves nothing.

use std::{collections::VecDeque, sync::Arc, time::Instant};

use engine_core::{
    RequestTracker,
    async_token_stream::AsyncTokenStream,
    request::{Request, RequestId},
    scheduling_types::{RequestView, SchedulingState},
};
use engine_telemetry::metrics::record_recompute_tokens;
use hashbrown::{HashMap, HashSet};
use smallvec::SmallVec;

use crate::{
    request_manager::{PreemptMode, RequestManager, request_origin},
    scheduler::EntryState,
};

/// Where a request is in its lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Waiting in the prefill queue: new, between prompt chunks, or preempted.
    Queued,
    /// Waiting for its prompt KV to arrive by a disaggregated import.
    Importing,
    /// Seated in a batch: prefilling a chunk or decoding.
    Running,
}

/// One request the scheduler has drained.
#[derive(Debug)]
pub struct Entry {
    pub req: Request,
    pub phase: Phase,
    pub(crate) state: EntryState,
}

/// The stream and tracker a request leaves behind when it is dropped without
/// running to completion.
pub type Handles = (Option<Arc<AsyncTokenStream>>, Option<Arc<RequestTracker>>);

/// Every request the scheduler has drained and not released.
#[derive(Debug)]
pub struct Requests {
    shared: Arc<RequestManager>,
    entries: HashMap<RequestId, Entry>,
    /// The prefill queue, front first.
    prefill_order: VecDeque<RequestId>,
    /// Requests waiting on an import, in arrival order.
    import_order: VecDeque<RequestId>,
    /// Decode-mode requests in the order they entered decode, so the policy's
    /// victim choice is deterministic.
    decode_order: Vec<RequestId>,
    /// Grammar-carrying requests in the prefill queue.
    queued_grammar_count: usize,
    preempt_count: usize,
    /// Whole requests drained since the scheduler last took them, in arrival
    /// order: the ones its whole-prefill budget has not judged yet.
    whole_arrivals: Vec<RequestId>,
}

/// Stamp a row a preemption sent back for recompute and count the tokens its
/// resume prefill computes again. `now` is the caller's decision clock, so a
/// recompute wait ages on the same clock that judges it.
fn stamp_recompute(req: &mut Request, now: Instant) {
    req.preempted_at = Some(now);
    record_recompute_tokens(
        request_origin(req),
        req.prompt_tokens.len() + req.generated_tokens.len(),
    );
}

/// How the policy and admission see a row in the prefill queue.
fn queued_view(req: &Request) -> RequestView {
    // `remaining_prefill_tokens = active_tokens().len()` for a prefill request
    // (processed_prompt_tokens..end, where end = prompt_tokens.len() when
    // active_end == 0 — the case for every request in the prefill queue).
    RequestView {
        id: req.id,
        prompt_token_count: req.prompt_tokens.len(),
        remaining_prefill_tokens: req.active_tokens().len(),
        cached_token_count: req.cached_token_count(),
        decode_token_count: 0,
        max_new_tokens: req.max_new_tokens,
        generated_token_count: req.generated_tokens.len(),
        incremental_output: req.incremental_output,
        recompute: req.recompute,
        has_started_prefill: req.processed_prompt_tokens > 0,
        cancelled: req.cancelled,
        prefix_keys: req.prefix_keys.clone(),
        resident_prefix_pages: 0,
    }
}

fn remove_first<T: PartialEq + Copy>(order: &mut Vec<T>, id: T) {
    if let Some(pos) = order.iter().position(|&x| x == id) {
        order.remove(pos);
    }
}

impl Requests {
    #[must_use]
    pub fn new(shared: Arc<RequestManager>) -> Self {
        Self {
            shared,
            entries: HashMap::new(),
            prefill_order: VecDeque::new(),
            import_order: VecDeque::new(),
            decode_order: Vec::new(),
            queued_grammar_count: 0,
            preempt_count: 0,
            whole_arrivals: Vec::new(),
        }
    }

    fn get_in(&self, id: RequestId, phase: Phase) -> Option<&Request> {
        self.entries
            .get(&id)
            .filter(|e| e.phase == phase)
            .map(|e| &e.req)
    }

    fn get_mut_in(&mut self, id: RequestId, phase: Phase) -> Option<&mut Request> {
        self.entries
            .get_mut(&id)
            .filter(|e| e.phase == phase)
            .map(|e| &mut e.req)
    }

    fn queued(&self) -> impl Iterator<Item = &Request> {
        self.prefill_order.iter().map(|id| &self.entries[id].req)
    }

    fn running(&self) -> impl Iterator<Item = &Request> {
        self.entries
            .values()
            .filter(|e| e.phase == Phase::Running)
            .map(|e| &e.req)
    }

    fn running_count(&self) -> usize {
        self.entries.len() - self.prefill_order.len() - self.import_order.len()
    }

    /// Whether each order list holds every entry of its phase exactly once.
    /// `running_count` subtracts the lists' lengths, so a drift would corrupt
    /// it.
    fn orders_match_phases(&self) -> bool {
        let holds = |order: &VecDeque<RequestId>, phase: Phase| {
            let mut seen = HashSet::with_capacity(order.len());
            order.iter().all(|id| {
                seen.insert(*id) && self.entries.get(id).is_some_and(|e| e.phase == phase)
            }) && self.entries.values().filter(|e| e.phase == phase).count() == order.len()
        };
        holds(&self.prefill_order, Phase::Queued) && holds(&self.import_order, Phase::Importing)
    }

    /// Inserts a new entry. Ids are unique across live requests; a duplicate
    /// keeps the request already held, as `try_emplace` would.
    fn insert(&mut self, req: Request, phase: Phase) -> bool {
        let id = req.id;
        if self.entries.contains_key(&id) {
            debug_assert!(false, "request {id:?} drained while still live");
            tracing::error!(
                request_id = id.0,
                "dropped a request whose id is still live"
            );
            return false;
        }
        self.entries.insert(
            id,
            Entry {
                req,
                phase,
                state: EntryState::default(),
            },
        );
        true
    }

    /// Moves `id` to the prefill queue, at the front or the back, counting it
    /// as waiting.
    fn queue_prefill(&mut self, id: RequestId, front: bool) {
        let entry = self
            .entries
            .get_mut(&id)
            .expect("queue_prefill: unknown id");
        entry.phase = Phase::Queued;
        self.shared.enter_waiting(1);
        if entry.req.grammar.is_some() {
            self.queued_grammar_count += 1;
        }
        if front {
            self.prefill_order.push_front(id);
        } else {
            self.prefill_order.push_back(id);
        }
    }

    /// Takes the prefill-queue row at `pos` out of the queue (but not out of
    /// the entries), and out of the waiting count.
    fn unqueue_prefill(&mut self, pos: usize) -> RequestId {
        let id = self
            .prefill_order
            .remove(pos)
            .expect("unqueue_prefill: position out of range");
        self.shared.leave_waiting(1);
        if self.entries[&id].req.grammar.is_some() {
            self.queued_grammar_count = self.queued_grammar_count.saturating_sub(1);
        }
        id
    }

    fn prefill_pos(&self, id: RequestId) -> Option<usize> {
        self.prefill_order.iter().position(|&x| x == id)
    }

    fn import_pos(&self, id: RequestId) -> Option<usize> {
        self.import_order.iter().position(|&x| x == id)
    }

    /// Drains the manager's incoming queue into the prefill and import
    /// queues. Called before [`Self::snapshot`] each tick.
    pub fn drain_incoming(&mut self) {
        let drained = self.shared.take_incoming();
        if drained.is_empty() {
            return;
        }
        let incremental = self.shared.prices_incremental_output();
        let mut whole = 0u64;
        for mut req in drained {
            req.incremental_output |= incremental;
            let id = req.id;
            if req.kv_import().is_some() {
                if self.insert(req, Phase::Importing) {
                    self.import_order.push_back(id);
                }
                continue;
            }
            let has_grammar = req.grammar.is_some();
            let is_whole = req.disaggregation.is_none();
            if !self.insert(req, Phase::Queued) {
                // The submit counted it as waiting.
                self.shared.leave_waiting(1);
                continue;
            }
            // `waiting` already counts these: a concurrent `submit` must read
            // the same depth before and after the move.
            if has_grammar {
                self.queued_grammar_count += 1;
            }
            self.prefill_order.push_back(id);
            if self.shared.counts_served_whole() && is_whole {
                self.whole_arrivals.push(id);
                whole += 1;
            }
        }
        if whole > 0 {
            engine_telemetry::metrics::record_disagg_served_whole_admitted(whole);
        }
    }

    /// Whole requests drained since the last call, in arrival order. Only an
    /// engine counting served-whole requests records them.
    pub(crate) fn take_whole_arrivals(&mut self) -> Vec<RequestId> {
        std::mem::take(&mut self.whole_arrivals)
    }

    /// Prompt tokens still to compute for whole requests in prefill, queued or
    /// running a chunk, leaving out `excluding`. Counted from each prompt's
    /// processed length, so a prefix hit the request has not been admitted
    /// with yet still counts.
    pub(crate) fn whole_prefill_backlog(&self, excluding: &[RequestId]) -> usize {
        self.queued()
            .chain(self.running())
            .filter(|req| req.disaggregation.is_none() && !excluding.contains(&req.id))
            .map(|req| {
                req.prompt_tokens
                    .len()
                    .saturating_sub(req.processed_prompt_tokens)
            })
            .sum()
    }

    /// Whether any request, drained or not, is priced at the flat output
    /// budget.
    pub(crate) fn any_incremental_output(&self) -> bool {
        self.shared.any_incoming_incremental_output()
            || self.entries.values().any(|e| e.req.incremental_output)
    }

    /// Ids of the requests waiting on an import, in arrival order.
    #[must_use]
    pub fn import_ids(&self) -> Vec<RequestId> {
        self.import_order.iter().copied().collect()
    }

    /// Grammars of the requests waiting on an import. The import twin of
    /// [`Self::queued_request_grammars`].
    #[must_use]
    pub fn import_request_grammars(&self) -> Vec<Arc<str>> {
        self.import_order
            .iter()
            .filter_map(|id| self.entries[id].req.grammar.clone())
            .collect()
    }

    /// Requests waiting on an import.
    #[must_use]
    pub fn import_count(&self) -> usize {
        self.import_order.len()
    }

    /// [`Self::ensure_prefix_keys`] for the import `id`: its placement asks
    /// every replica for its resident prefix, and an import may wait several
    /// ticks for room.
    pub fn ensure_import_prefix_keys(&mut self, id: RequestId, page_size: usize) {
        if let Some(req) = self.get_mut_in(id, Phase::Importing) {
            req.fill_prefix_keys(page_size);
        }
    }

    /// Move a landed import into decode: its KV covers every prompt token but
    /// the last, which its first decode step feeds. The decode twin of
    /// [`Self::mark_prefill_complete`].
    ///
    /// # Panics
    /// Panics if `id` is not waiting on an import.
    pub fn activate_import(&mut self, id: RequestId) {
        let pos = self
            .import_pos(id)
            .expect("activate_import: id not in import queue");
        self.import_order.remove(pos);
        let entry = self.entries.get_mut(&id).expect("import entry");
        entry.phase = Phase::Running;
        let req = &mut entry.req;
        req.processed_prompt_tokens = req.prompt_tokens.len();
        req.pending_prompt_tail = true;
        req.active_end = 0;
        req.recompute = false;
        // An import is not a prefix lookup on this replica, and neither is its
        // recompute readmission after preemption.
        req.prefix_metrics_emitted = true;
        self.decode_order.push(id);
    }

    /// Turn a just-seated request whose prefix hit covers all but its last
    /// prompt token into a decode row that feeds that token, as
    /// [`Self::activate_import`] does for a landed import. Returns `false`,
    /// leaving the request untouched, when it is not such a plain request (a
    /// scoring request is not).
    pub fn promote_prefix_tail(&mut self, id: RequestId) -> bool {
        let Some(req) = self.get_mut_in(id, Phase::Running) else {
            return false;
        };
        // A decode row never carries the scoring handle, so a scorer must keep
        // its closing prompt step as a prefill row.
        if req.disaggregation.is_some()
            || req.label_scoring.is_some()
            || !req.images.is_empty()
            || req.recompute
            || !req.generated_tokens.is_empty()
            || req.processed_prompt_tokens + 1 != req.prompt_tokens.len()
        {
            return false;
        }
        req.processed_prompt_tokens = req.prompt_tokens.len();
        req.pending_prompt_tail = true;
        req.active_end = 0;
        req.clear_uncached_generated();
        self.decode_order.push(id);
        true
    }

    /// Turn a waiting import into an ordinary prefill of its whole prompt, at
    /// the front of the queue: its first token is still owed. The request
    /// keeps nothing of the import. Returns `false` when `id` is not waiting.
    pub fn fall_back_import(&mut self, id: RequestId) -> bool {
        let Some(pos) = self.import_pos(id) else {
            return false;
        };
        self.import_order.remove(pos);
        let req = &mut self.entries.get_mut(&id).expect("import entry").req;
        req.disaggregation = None;
        req.pending_prompt_tail = false;
        req.processed_prompt_tokens = 0;
        req.active_end = 0;
        self.queue_prefill(id, true);
        true
    }

    /// Remove a waiting import without publishing a result, returning its
    /// stream and tracker for the caller to finish.
    pub fn remove_from_import_queue(&mut self, id: RequestId) -> Option<Handles> {
        let pos = self.import_pos(id)?;
        self.import_order.remove(pos);
        let req = self.entries.remove(&id).expect("import entry").req;
        Some((req.stream, req.tracker))
    }

    /// Compute [`Request::prefix_keys`] for every queued request that lacks
    /// them, so the policy can compare prompt prefixes without hashing.
    ///
    /// A request is hashed once: a recycled continuation keeps its keys, and
    /// one that cannot share the prefix cache (bypass, or media items with no
    /// hash span, which the claim downgrades to bypass) gets an empty run so it
    /// is not retried every tick.
    pub fn ensure_prefix_keys(&mut self, page_size: usize) {
        for id in &self.prefill_order {
            let req = &mut self.entries.get_mut(id).expect("queued entry").req;
            req.fill_prefix_keys(page_size);
        }
    }

    /// Record that prefix-aware admission held each of `ids` back this step.
    pub fn note_prefix_deferred(&mut self, ids: &[RequestId]) {
        for id in ids {
            if let Some(req) = self.get_mut_in(*id, Phase::Queued) {
                req.prefix_deferrals = req.prefix_deferrals.saturating_add(1);
            }
        }
    }

    /// Build a read-only snapshot of current state for the policy.
    ///
    /// Every decode-mode request must have a generated token (or a prompt
    /// tail to feed) by the time of the snapshot: the executor produces the
    /// first decode token in the step that completes prefill.
    #[must_use]
    pub fn snapshot(&self, max_batch_size: usize, kv_page_size: usize) -> SchedulingState {
        let mut snap = SchedulingState {
            kv_page_size,
            max_batch_size,
            ..SchedulingState::default()
        };
        debug_assert_eq!(
            self.queued_grammar_count,
            self.queued().filter(|r| r.grammar.is_some()).count(),
            "queued_grammar_count drifted from the queue",
        );
        debug_assert!(
            self.orders_match_phases(),
            "prefill_order or import_order drifted from the entries' phases",
        );
        snap.prefill_queue.extend(self.queued().map(queued_view));
        for id in &self.decode_order {
            if let Some(req) = self.get_in(*id, Phase::Running)
                && !req.needs_prefill()
                && !req.is_done
            {
                debug_assert!(
                    !req.generated_tokens.is_empty() || req.feeds_prompt_tail(),
                    "snapshot: decode-mode request {:?} has no generated tokens",
                    req.id,
                );
                snap.active_decode_requests.push(RequestView {
                    id: req.id,
                    prompt_token_count: req.prompt_tokens.len(),
                    remaining_prefill_tokens: 0,
                    cached_token_count: req.cached_token_count(),
                    decode_token_count: req.uncached_len(),
                    max_new_tokens: req.max_new_tokens,
                    generated_token_count: req.generated_tokens.len(),
                    incremental_output: req.incremental_output,
                    recompute: req.recompute,
                    has_started_prefill: req.processed_prompt_tokens > 0,
                    cancelled: req.cancelled,
                    prefix_keys: None,
                    resident_prefix_pages: 0,
                });
            }
        }
        // The pre-filter count: the scheduler drops in-flight rows from
        // `active_decode_requests` before the policy runs, and the DP prefill
        // hold still sees them here.
        snap.total_active_decode_count = snap.active_decode_requests.len();
        snap
    }

    /// Seat a prefill-queued request: the policy picked it for a batch.
    ///
    /// # Panics
    /// Panics if `id` is not in the prefill queue.
    pub fn activate_from_prefill_queue(&mut self, id: RequestId) {
        let pos = self
            .prefill_pos(id)
            .expect("activate_from_prefill_queue: id not in prefill queue");
        self.unqueue_prefill(pos);
        self.entries.get_mut(&id).expect("queued entry").phase = Phase::Running;
    }

    /// Mark a request's prefill as complete (all prompt tokens processed).
    ///
    /// # Panics
    /// Panics if `id` is not running.
    pub fn mark_prefill_complete(&mut self, id: RequestId) {
        let req = self
            .get_mut_in(id, Phase::Running)
            .expect("mark_prefill_complete: request not found");
        // For a recompute resume the prefill covered `prompt + generated`, so
        // advance over both and clear the flag — the request re-enters decode
        // with `generated_tokens` intact (no regeneration, no re-stream).
        req.processed_prompt_tokens = req.prefill_target_len();
        req.recompute = false;
        req.active_end = 0;
        // Everything before the row's next token is now cached.
        req.clear_uncached_generated();
        self.decode_order.push(id);
    }

    /// Advance `processed_prompt_tokens` for chunked prefill.
    ///
    /// # Panics
    /// Panics if `id` is not running.
    pub fn mark_chunked_progress(&mut self, id: RequestId, tokens_processed: usize) {
        self.get_mut_in(id, Phase::Running)
            .expect("mark_chunked_progress: request not found")
            .processed_prompt_tokens += tokens_processed;
    }

    /// Via [`Request::append_sampled`]: a bare `push` desyncs the tail count.
    ///
    /// # Panics
    /// Panics if `id` is not running.
    pub fn append_token(&mut self, id: RequestId, token: i64) {
        self.get_mut_in(id, Phase::Running)
            .expect("append_token: request not found")
            .append_sampled(token);
    }

    /// Mark a request as done (EOS or max tokens).
    ///
    /// # Panics
    /// Panics if `id` is not running.
    pub fn mark_done(&mut self, id: RequestId) {
        self.get_mut_in(id, Phase::Running)
            .expect("mark_done: request not found")
            .is_done = true;
    }

    /// Retire a running request. A polling request (no `stream`) that was
    /// not cancelled leaves its generated tokens for
    /// [`RequestManager::poll_result`]; any other leaves nothing.
    ///
    /// # Panics
    /// Panics if `id` is not running.
    pub fn release(&mut self, id: RequestId) {
        assert!(
            self.get_in(id, Phase::Running).is_some(),
            "release: request not found"
        );
        let req = self.entries.remove(&id).expect("running entry").req;
        if req.stream.is_none() && !req.cancelled {
            self.shared
                .retain_result(id, req.generated_tokens.iter().copied().collect());
        }
        remove_first(&mut self.decode_order, id);
    }

    /// Move a partially-prefilled request back to the prefill queue (for
    /// chunked prefill).
    ///
    /// # Panics
    /// Panics if `id` is not running.
    pub fn recycle_to_prefill(&mut self, id: RequestId) {
        let req = self
            .get_in(id, Phase::Running)
            .expect("recycle_to_prefill: request not found");
        // A recompute resume yields to the back between chunks so fresh requests
        // (whose first token is still pending) interleave and aren't blocked by
        // the resume's large `prompt + generated` re-prefill. A normal chunked
        // prefill is a fresh request awaiting its own first token, so it keeps
        // front priority to make prompt progress.
        let front = !req.recompute;
        self.queue_prefill(id, front);
    }

    /// Reset a mid-chunk prefill's accumulated progress and re-queue it, so a
    /// later admission re-prefills it from scratch. Returns `true` if `id` was
    /// in the queue. The caller releases the row's KV pages and auxiliary state
    /// first, as [`Self::preempt`]'s callers do.
    ///
    /// `recompute` follows the tokens rather than being cleared. A row awaiting
    /// its first prefill has none, and widening its target to tokens that do not
    /// exist would be wrong. A recompute resume preempted again does have them,
    /// and clearing the flag there would re-prefill the prompt alone while decode
    /// still counts the generated tokens' released KV as cached.
    pub fn preempt_prefill_queued(&mut self, id: RequestId) -> bool {
        let Some(pos) = self.prefill_pos(id) else {
            return false;
        };
        self.unqueue_prefill(pos);
        let now = self.shared.clock().now();
        let req = &mut self.entries.get_mut(&id).expect("queued entry").req;
        req.processed_prompt_tokens = 0;
        req.active_end = 0;
        req.clear_uncached_generated();
        req.pending_prompt_tail = false;
        req.recompute = !req.generated_tokens.is_empty();
        req.kv_preemptions = req.kv_preemptions.saturating_add(1);
        // A row with nothing generated has sent its client nothing, so it
        // waits as a fresh request would, unstamped.
        if req.recompute {
            stamp_recompute(req, now);
        }
        // Re-queue at the back: yield to fresh arrivals whose TTFT is still
        // pending.
        self.queue_prefill(id, false);
        self.preempt_count += 1;
        true
    }

    /// Preempt a running request: reset its state and move it back to the
    /// prefill queue. The caller frees the request's KV pages first.
    ///
    /// [`PreemptMode::Recompute`] keeps `generated_tokens` and re-prefills
    /// `prompt + generated`; [`PreemptMode::Restart`] discards them.
    ///
    /// A recompute resume that has already emitted its first token goes to
    /// the back of the queue: its TTFT is satisfied. Everything else goes to
    /// the front.
    ///
    /// # Panics
    /// Panics if `id` is not running.
    pub fn preempt(&mut self, id: RequestId, mode: PreemptMode) {
        let now = self.shared.clock().now();
        let req = self
            .get_mut_in(id, Phase::Running)
            .expect("preempt: request not found");
        let recompute = mode == PreemptMode::Recompute;
        req.processed_prompt_tokens = 0;
        // An import preempted before its first step re-prefills its whole
        // prompt like any other request.
        req.pending_prompt_tail = false;
        req.clear_uncached_generated();
        req.recompute = recompute;
        if !recompute {
            req.clear_generated();
            // The seed offset is a high-water mark over `prompt + generated`;
            // a replay from zero must sample from the original offsets.
            req.sampling_seed_offset = 0;
        }
        req.active_end = 0;
        req.is_done = false;
        req.kv_preemptions = req.kv_preemptions.saturating_add(1);
        // An active row preempted before its first token is a recompute too
        // (a landed import re-prefills its whole prompt); only a prefill-queued
        // row with nothing generated waits as a fresh request.
        if recompute {
            stamp_recompute(req, now);
        }
        let front = !recompute || req.generated_tokens.is_empty();
        remove_first(&mut self.decode_order, id);
        self.preempt_count += 1;
        self.queue_prefill(id, front);
    }

    /// A running request.
    #[must_use]
    pub fn get(&self, id: RequestId) -> Option<&Request> {
        self.get_in(id, Phase::Running)
    }

    /// A running request, mutably.
    pub fn get_mut(&mut self, id: RequestId) -> Option<&mut Request> {
        self.get_mut_in(id, Phase::Running)
    }

    /// A running or prefill-queued request.
    #[must_use]
    pub fn get_seated_or_queued(&self, id: RequestId) -> Option<&Request> {
        self.entries
            .get(&id)
            .filter(|e| e.phase != Phase::Importing)
            .map(|e| &e.req)
    }

    /// A running or prefill-queued request, mutably.
    pub fn get_seated_or_queued_mut(&mut self, id: RequestId) -> Option<&mut Request> {
        self.entries
            .get_mut(&id)
            .filter(|e| e.phase != Phase::Importing)
            .map(|e| &mut e.req)
    }

    /// A prefill-queued request.
    #[must_use]
    pub fn get_queued(&self, id: RequestId) -> Option<&Request> {
        self.get_in(id, Phase::Queued)
    }

    /// A request waiting on an import.
    #[must_use]
    pub fn get_importing(&self, id: RequestId) -> Option<&Request> {
        self.get_in(id, Phase::Importing)
    }

    /// The scheduler state of `id`, in any phase.
    pub(crate) fn state(&self, id: RequestId) -> Option<&EntryState> {
        self.entries.get(&id).map(|e| &e.state)
    }

    /// The scheduler state of `id`, in any phase, mutably.
    pub(crate) fn state_mut(&mut self, id: RequestId) -> Option<&mut EntryState> {
        self.entries.get_mut(&id).map(|e| &mut e.state)
    }

    /// Every entry's scheduler state.
    #[cfg(test)]
    pub(crate) fn states(&self) -> impl Iterator<Item = &EntryState> {
        self.entries.values().map(|e| &e.state)
    }

    #[must_use]
    pub fn has_queued_grammars(&self) -> bool {
        self.queued_grammar_count > 0
    }

    /// Every prefill-queued grammar, in queue order.
    #[must_use]
    pub fn queued_request_grammars(&self) -> Vec<(RequestId, Arc<str>)> {
        self.queued()
            .filter_map(|r| r.grammar.as_ref().map(|g| (r.id, g.clone())))
            .collect()
    }

    /// Every decode-mode request with the token count marking its progress,
    /// under the same liveness filter as [`Self::snapshot`].
    #[must_use]
    pub fn active_decode_progress(&self) -> SmallVec<[(RequestId, usize); 32]> {
        self.decode_order
            .iter()
            .filter_map(|id| {
                let req = self.get_in(*id, Phase::Running)?;
                (!req.needs_prefill() && !req.is_done).then(|| (*id, req.generated_tokens.len()))
            })
            .collect()
    }

    /// Drop a request still queued for prefill (never admitted to a batch),
    /// leaving an empty result for a polling caller so it does not hang.
    /// Returns its handles, or `None` when `id` is not queued. Rejects a
    /// request whose grammar is negative-cached before it claims KV.
    pub fn reject_from_prefill_queue(&mut self, id: RequestId) -> Option<Handles> {
        let handles = self.remove_from_prefill_queue(id)?;
        if handles.0.is_none() {
            self.shared.retain_result(id, Vec::new());
        }
        Some(handles)
    }

    /// Remove a request still queued for prefill without publishing a result:
    /// a cancelled request did not complete, so a poller must not observe a
    /// phantom one. Returns its handles, or `None` when `id` is not queued.
    pub fn remove_from_prefill_queue(&mut self, id: RequestId) -> Option<Handles> {
        let pos = self.prefill_pos(id)?;
        self.unqueue_prefill(pos);
        let req = self.entries.remove(&id).expect("queued entry").req;
        Some((req.stream, req.tracker))
    }

    /// Prefill-queued rows a recompute preemption stamped and whose claim has
    /// not succeeded yet.
    pub(crate) fn stamped_prefill_queued(&self) -> Vec<RequestId> {
        self.queued()
            .filter(|r| r.preempted_at.is_some())
            .map(|r| r.id)
            .collect()
    }

    /// Prefill-queued rows priced at the flat output budget that are waiting
    /// on a recompute or an import fallback, with the instant each started
    /// waiting and whether a recompute preemption stamped it.
    pub(crate) fn queued_waiters(&self) -> Vec<(RequestView, Instant, bool)> {
        self.prefill_order
            .iter()
            .map(|id| &self.entries[id])
            .filter(|e| e.req.incremental_output)
            .filter_map(|e| {
                let req = &e.req;
                let stamped = req.preempted_at.is_some();
                req.preempted_at
                    .or(e.state.import_fallback_at)
                    .map(|at| (queued_view(req), at, stamped))
            })
            .collect()
    }

    /// Moves the recompute stamp of `id`, or of every prefill-queued row
    /// when `None`, `by` into the past, so a test reaches the replica closing
    /// and the recompute deadline without waiting. Returns each moved row
    /// with the wait its stamp now shows and whether it is priced
    /// incrementally.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn backdate_recompute_stamps(
        &mut self,
        id: Option<RequestId>,
        by: std::time::Duration,
    ) -> Vec<(RequestId, std::time::Duration, bool)> {
        let mut moved = Vec::new();
        for qid in &self.prefill_order {
            if id.is_some_and(|id| id != *qid) {
                continue;
            }
            let req = &mut self.entries.get_mut(qid).expect("queued entry").req;
            if let Some(at) = req.preempted_at.as_mut() {
                *at -= by;
                moved.push((req.id, at.elapsed(), req.incremental_output));
            }
        }
        moved
    }

    /// Requests queued for prefill or running. Excludes imports and requests
    /// not yet drained.
    #[must_use]
    pub fn active_request_count(&self) -> usize {
        self.prefill_order.len() + self.running_count()
    }

    /// Requests that hold a decode seat or take one without being admitted
    /// again: running rows, plus prefills waiting between chunks. A queued
    /// prefill that has not started holds none.
    #[must_use]
    pub fn seated_request_count(&self) -> usize {
        self.running_count()
            + self
                .queued()
                .filter(|req| req.processed_prompt_tokens > 0)
                .count()
    }

    /// The requests [`Self::seated_request_count`] counts.
    #[must_use]
    pub fn seated_request_ids(&self) -> Vec<RequestId> {
        self.running()
            .map(|r| r.id)
            .chain(
                self.queued()
                    .filter(|req| req.processed_prompt_tokens > 0)
                    .map(|req| req.id),
            )
            .collect()
    }

    /// Requests in the prefill queue: the backlog waiting for admission.
    #[must_use]
    pub fn prefill_queue_len(&self) -> usize {
        self.prefill_order.len()
    }

    /// Requests running: prefilling or decoding.
    #[must_use]
    pub fn running_request_count(&self) -> usize {
        self.running_count()
    }

    /// Whether any drained request is queued, importing or running. Requests
    /// still in the manager's incoming queue do not count until
    /// [`Self::drain_incoming`].
    #[must_use]
    pub fn has_work(&self) -> bool {
        !self.entries.is_empty()
    }

    /// Preemptions issued via [`Self::preempt`] and
    /// [`Self::preempt_prefill_queued`].
    #[must_use]
    pub fn total_preemptions(&self) -> usize {
        self.preempt_count
    }

    /// Tokens a running request has generated, or the tokens a released
    /// polling request left behind. 0 for any other id.
    #[must_use]
    pub fn generated_token_count(&self, id: RequestId) -> usize {
        self.get(id).map_or_else(
            || self.shared.retained_result_len(id),
            |req| req.generated_tokens.len(),
        )
    }
}
