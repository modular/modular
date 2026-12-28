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
//! Where each request stands this tick, from its arrival to its last decode
//! step (`docs/scheduling.md`, "Request stages").
//!
//! ```text
//!                 prefill queue                          running
//!  ┌───────────────────────────────────────┐   ┌──────────────────────────┐
//!  arrive ─▶ Grammar ─▶ Lookup ─▶ Load ─▶ Ready ─claim─▶ InFlight ─joins─▶ Ready ◀─▶ InFlight ─▶ done
//!                                          ▲              │                     │  Discarding
//!                                          └── requeued ──┘                     │  Ending
//!                                              (prompt left)                    │
//!  ▲                                                                            │
//!  └──────────────────────────── preempted (recompute) ◀────────────────────────┘
//! ```
//!
//! A request is in one of two places: the prefill queue, until its prompt is
//! computed, then the running set, until it ends. Each tick two passes, run
//! before the policy, give every request its stage there and leave only the
//! `Ready` ones as the policy's candidates:
//!
//! - [`Scheduler::advance_prefill_stages`] walks the prefill queue once, in
//!   queue order, as [`PrefillStage`] describes. It starts the work that moves
//!   a prompt on (a tier lookup, a load). A prompt that is not ready holds
//!   nobody behind it, with one exception that keeps an arrival-order fill's
//!   order: a load refused KV pages or a seat holds the new prompts queued
//!   behind it.
//! - [`Scheduler::advance_decode_stages`] does the same for the running rows,
//!   as [`DecodeStage`] describes. Under overlap a row whose step is in
//!   flight is `Ready` when the next step can chain behind it.
//!
//! Under overlap a prompt's chunk in flight takes one of two edges before it
//! retires: it rejoins the queue's head with its next chunk when prompt
//! tokens remain (`requeued`), or joins the running rows for its first decode
//! when its chunk ends the prompt (`joins`).

use engine_core::{
    PrefillEntry, RequestView, SchedulingState,
    phase::{Phase, PhaseScope},
    request::RequestId,
};
use hashbrown::HashSet;
use smallvec::{SmallVec, smallvec};
use tracing::debug;

use super::{Scheduler, kv_observability::HeldRows};

/// Where a queued prompt stands this tick. A prompt passes the stages in
/// declaration order, and only a `Ready` one is the policy's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrefillStage {
    /// Its grammar is still compiling off-thread.
    Grammar,
    /// Its tier lookup has not answered, or has not been asked yet.
    Lookup,
    /// A tier or DP peer holds more of its prefix than its replica does. The
    /// load is running, or waits until the fill nears the prompt or for pages
    /// or a seat. A load costs a seat and pages, never prefill budget.
    Load,
    /// Its prefix is on the device: the policy sizes it by the rest.
    Ready,
    /// A step that has not retired carries it: a chunk of it, whose next
    /// chunk waits for that step or rejoins as a requeued chunk under
    /// overlap, or the row it ran before a preemption sent it back, which
    /// reads pages its restart would write over.
    InFlight,
}

impl PrefillStage {
    const ALL: [Self; 5] = [
        Self::Grammar,
        Self::Lookup,
        Self::Load,
        Self::Ready,
        Self::InFlight,
    ];
}

/// Where a running (decoding) row stands this tick. Only a `Ready` one is the
/// policy's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecodeStage {
    /// The next step may run it: its last step committed, or, under overlap,
    /// it is in the step in flight and the next step chains behind it.
    Ready,
    /// Its step is in flight and the next step cannot chain behind it: a
    /// grammar row does not when the executor cannot take its masks after launch.
    InFlight,
    /// A grammar row whose step in flight ran without its gated masks: that
    /// step is to be dropped, and a successor would be fed from its tokens.
    Discarding,
    /// The verify step in flight is certain to end it.
    Ending,
    /// Cancelled with a step in flight: it ends at that step's retire.
    Cancelled,
}

impl DecodeStage {
    const ALL: [Self; 5] = [
        Self::Ready,
        Self::InFlight,
        Self::Discarding,
        Self::Ending,
        Self::Cancelled,
    ];
}

/// What [`Scheduler::advance_decode_stages`] held out, for the policy's DP
/// placement and the mixed-verify drain.
pub(super) struct DecodeHolds {
    /// The running rows held out, cancelled ones aside: they still grow into
    /// KV once their step commits, so admission protects them.
    pub(super) rows: SmallVec<[RequestView; 4]>,
}

impl Scheduler {
    /// Move every queued prompt through its stages and leave only `Ready`
    /// ones in `state.prefill_queue`, in queue order, with any chunk
    /// requeued from the step in flight at the head.
    ///
    /// Starts tier lookups for queued prompts (they run while a grammar
    /// compiles) and the loads of prompts that need one.
    /// A load starts once the queued work ahead of its prompt is under one
    /// step's prefill budget, when a fill in queue order would reach it; a
    /// load started further back would pin its pages for prompts that run
    /// steps later. The loads are claimed through
    /// [`Self::unified_claim_round`], so they pass the same KV gates as any
    /// admission, and `held` tallies their holds.
    pub(super) fn advance_prefill_stages(
        &mut self,
        state: &mut SchedulingState,
        held: &mut HeldRows,
    ) {
        {
            let _span = PhaseScope::new(Phase::SchedTierPrefetch);
            self.unified_ask_tier(state);
        }
        let _span = PhaseScope::new(Phase::SchedPrefillStages);
        let compiling = self.prompts_awaiting_grammar(state);
        let replicas = self.unified.replicas;
        let page = self.unified.page_size;
        let caching = self.config.enable_prefix_caching;
        let size_by_start = caching;
        // A claim that replays a window rewinds its start by that window and
        // recomputes it (`rewind_to_replay_floor`), so a prompt sized from
        // the start alone would end its first chunk a window short of the
        // prompt and need a second one. Its sizes start the window's pages
        // earlier. A claim that restores the window starts at the hit.
        let replay_pages = self
            .config
            .prefix_replay_window
            .map_or(0, |w| w.div_ceil(page));
        // One step of prefill tokens per replica.
        let step_budget = self
            .policy
            .max_prefill_tokens_per_sequence()
            .map_or(usize::MAX, |budget| budget.div_ceil(replicas));
        // The prefill work queued ahead, per replica: seated prompts run
        // first and loading ones next, so all of theirs is ahead of every
        // prompt the walk meets.
        let mut ahead: SmallVec<[usize; 8]> = smallvec![0; replicas];
        let seated_work = state
            .prefill_queue
            .iter()
            .map(|v| v.id)
            .filter(|&id| self.unified.is_seated(id))
            .chain(self.unified_loading_ids())
            .collect::<HashSet<_>>();
        for id in seated_work {
            ahead[self.unified_replica_of(id) as usize] += self.prompt_tokens_left(id);
        }
        let mut cordoned = 0u64;
        let mut loads: Vec<PrefillEntry> = Vec::new();
        let mut per_prompt: Vec<PrefillStage> = Vec::with_capacity(state.prefill_queue.len());
        // Only a preempted prompt can be in an unretired step without a chunk
        // in `in_flight`, so the rows are gathered once, at the first one.
        let mut unretired: Option<SmallVec<[RequestId; 64]>> = None;
        for view in &mut state.prefill_queue {
            let id = view.id;
            let r = self.unified_replica_of(id) as usize;
            let preempted =
                || (self.requests.get_queued(id)).is_some_and(|req| req.kv_preemptions > 0);
            let found = if self.in_flight.contains_key(&id)
                || (preempted()
                    && (unretired.get_or_insert_with(|| self.unretired_rows()))
                        .binary_search(&id)
                        .is_ok())
            {
                PrefillStage::InFlight
            } else if self.unified_is_loading(id) {
                PrefillStage::Load
            } else if self.unified.is_seated(id) {
                PrefillStage::Ready
            } else if compiling.contains(&id) {
                PrefillStage::Grammar
            } else if view.has_started_prefill {
                // A requeued chunk whose prompt runs on: nothing to look up.
                ahead[r] = ahead[r].saturating_add(view.remaining_prefill_tokens);
                PrefillStage::Ready
            } else if self.unified_lookup_cordoned(id) {
                cordoned += 1;
                PrefillStage::Lookup
            } else {
                let depths = caching.then(|| self.prefix_depths(view)).flatten();
                let start = depths.map_or(0, |d| {
                    if d.replays {
                        d.start.saturating_sub(replay_pages)
                    } else {
                        d.start
                    }
                });
                let uncached = view
                    .remaining_prefill_tokens
                    .saturating_sub(start * page)
                    .max(1);
                // A prompt with no record (`Bypass`, or no complete page to
                // share) reuses nothing.
                if size_by_start && !view.recompute {
                    view.resident_prefix_pages = start;
                }
                let reached = ahead[r] < step_budget;
                ahead[r] = ahead[r].saturating_add(uncached);
                match depths {
                    Some(d) if d.start > d.local => {
                        if reached {
                            // The entry a claim of the policy's plan would
                            // carry: the first chunk past the start, priced
                            // over the device and peer hit. Short of pages
                            // for the whole tier hit, the manager settles on a
                            // shallower one and the prompt computes the rest.
                            loads.push(PrefillEntry {
                                id,
                                token_count: uncached.min(step_budget),
                            });
                        }
                        PrefillStage::Load
                    }
                    _ => PrefillStage::Ready,
                }
            };
            per_prompt.push(found);
        }
        self.unified.kv.record_tier_lookups_cordoned(cordoned);

        let stalled = self.start_loads(&loads, held);
        self.keep_ready(state, per_prompt, &stalled);
        if self.overlap_active {
            self.requeue_continuing_chunks(state);
        }
    }

    /// Under overlap, put each prompt whose chunk in flight leaves prompt
    /// tokens back at the queue's head, its next chunk starting where that
    /// one ends ([`Self::requeue_prefill_view`]).
    fn requeue_continuing_chunks(&mut self, state: &mut SchedulingState) {
        let mut requeued: SmallVec<[RequestView; 4]> = (self.in_flight.keys())
            .filter_map(|&id| self.requeue_prefill_view(id))
            .collect();
        if requeued.is_empty() {
            return;
        }
        requeued.sort_unstable_by_key(|v| v.id);
        for view in &requeued {
            if let Some(f) = self.in_flight.get_mut(&view.id) {
                f.requeue_candidate = true;
            }
        }
        state.prefill_queue.insert_many(0, requeued);
    }

    /// Leave only the `Ready` prompts of `per_prompt` (one stage per queued
    /// prompt, in queue order) in the queue, seated ones first. Under an
    /// arrival-order fill, a load short of pages or a seat (`stalled`) also
    /// holds the new prompts queued behind it on its replica.
    fn keep_ready(
        &self,
        state: &mut SchedulingState,
        per_prompt: Vec<PrefillStage>,
        stalled: &[Option<RequestId>],
    ) {
        // Mixed verify keeps the arrival-order holds even under the
        // shortest-first fill.
        let holds_order =
            self.spec_caps.mixed_verify || self.policy.fills_prefill_in_arrival_order();
        let mut behind: SmallVec<[bool; 8]> = smallvec![false; self.unified.replicas];
        let mut counts = [0usize; PrefillStage::ALL.len()];
        let mut per_prompt = per_prompt.into_iter();
        state.prefill_queue.retain(|v| {
            let mut found = per_prompt.next().expect("a stage per queued prompt");
            // A claim that found nothing to load after all seated the prompt
            // on its hit: it is ready now.
            if found == PrefillStage::Load
                && self.unified.is_seated(v.id)
                && !self.unified_is_loading(v.id)
            {
                found = PrefillStage::Ready;
            }
            counts[found as usize] += 1;
            let r = self.unified_replica_of(v.id) as usize;
            behind[r] |= stalled[r] == Some(v.id);
            found == PrefillStage::Ready
                && !(holds_order && behind[r] && !self.unified.is_seated(v.id))
        });
        debug!(
            target: "engine::sched",
            grammar = counts[PrefillStage::Grammar as usize],
            lookup = counts[PrefillStage::Lookup as usize],
            load = counts[PrefillStage::Load as usize],
            ready = counts[PrefillStage::Ready as usize],
            in_flight = counts[PrefillStage::InFlight as usize],
            "prefill stages"
        );
        self.unified_seated_first(&mut state.prefill_queue);
    }

    /// Claim `loads` in queue order and start each one's load. Returns, per
    /// replica, the first load refused pages or a seat.
    fn start_loads(
        &mut self,
        loads: &[PrefillEntry],
        held: &mut HeldRows,
    ) -> Vec<Option<RequestId>> {
        if loads.is_empty() {
            return vec![None; self.unified.replicas];
        }
        let (seated, stalled) = self.unified_claim_round(loads, false, held);
        // A loading claim went back to the queue in the claim round. One that
        // found nothing to load after all is seated on its hit: it goes back
        // here, so the policy plans its first chunk.
        for (id, _) in seated.into_iter().rev() {
            self.requests.recycle_to_prefill(id);
            self.clear_spec_state(id);
        }
        stalled
    }

    /// The prompt tokens `id` still computes.
    fn prompt_tokens_left(&self, id: RequestId) -> usize {
        self.requests.get_seated_or_queued(id).map_or(0, |req| {
            (req.prompt_tokens.len() + req.generated_tokens.len())
                .saturating_sub(req.processed_prompt_tokens)
        })
    }

    /// How deep a claim of `view` made now starts, from this step's prefix
    /// view: the pages its replica holds, and the deepest run its replica, a
    /// DP peer or its answered tier lookup holds. `None` for a prompt with no
    /// record (`Bypass`, or no complete page to share).
    fn prefix_depths(&self, view: &RequestView) -> Option<PrefixDepths> {
        let replica = self.unified_replica_of(view.id);
        let depths = (self.unified.kv).prefix_depths(&self.unified.views, view.id, replica)?;
        Some(PrefixDepths {
            local: depths.local as usize,
            start: depths.start as usize,
            replays: depths.replays,
        })
    }
}

/// [`Scheduler::prefix_depths`], in pages.
#[derive(Clone, Copy)]
struct PrefixDepths {
    /// The prefix the prompt's replica holds itself.
    local: usize,
    /// Where a claim starts: the deepest of `local`, a peer's copy and the
    /// answered tier lookup's hit.
    start: usize,
    /// A claim at `start` replays the windows a hit rebuilds, so the prompt
    /// computes from that window's start.
    replays: bool,
}

/// What every running row's [`DecodeStage`] reads this tick.
#[derive(Clone, Copy)]
struct DecodeTick {
    /// Some row carries a constraint. With none, no in-flight row carries a
    /// grammar (both dispatch paths create the constraint before a row goes
    /// in flight), so grammar-free traffic skips the request lock per row.
    any_grammar: bool,
    /// Some row's step in flight is to be dropped.
    discard_holds: bool,
    /// The step in flight verifies drafts or commits decode rows, so it may
    /// end a row.
    verify_holds: bool,
}

impl Scheduler {
    /// Give every running row its [`DecodeStage`] and leave only `Ready` ones
    /// in `state.active_decode_requests`. Under overlap, the prompts whose
    /// chunk in flight ends their prompt join them.
    ///
    /// Under overlap the step in flight's decode rows ([`Self::chains`]) stay
    /// `Ready` although still in flight: the next step chains behind them,
    /// fed their tokens on the device, so a saturated batch pipelines step
    /// over step instead of draining. A prompt's chunk never chains this way:
    /// it has no output to feed, so it rejoins the queue instead
    /// ([`Self::advance_prefill_stages`]).
    ///
    /// `state.total_active_decode_count` keeps counting the held rows, since
    /// the DP prefill hold must see in-flight decoders.
    pub(super) fn advance_decode_stages(&mut self, state: &mut SchedulingState) -> DecodeHolds {
        let tick = DecodeTick {
            any_grammar: !self.grammar_constraints.is_empty(),
            discard_holds: !self.unmasked_discard.is_empty(),
            verify_holds: self.step_feed().is_some_and(|f| f.ends_rows),
        };
        let mut holds = DecodeHolds {
            rows: SmallVec::new(),
        };
        let mut counts = [0usize; DecodeStage::ALL.len()];
        state.active_decode_requests.retain(|v| {
            let in_flight = self.in_flight.contains_key(&v.id);
            let found = self.decode_stage(v, in_flight, tick);
            counts[found as usize] += 1;
            if found != DecodeStage::Ready && !v.cancelled {
                holds.rows.push(v.clone());
            }
            found == DecodeStage::Ready
        });
        state.held_out_decode_count = holds.rows.len();
        if self.overlap_active {
            let mut joining: SmallVec<[RequestView; 8]> = self
                .step_feed()
                .into_iter()
                .flat_map(|f| &f.chains)
                .filter_map(|&id| self.joining_prefill_view(id))
                .collect();
            joining.sort_unstable_by_key(|v| v.id);
            state.total_active_decode_count += joining.len();
            state.active_decode_requests.extend(joining);
        }
        debug!(
            target: "engine::sched",
            ready = counts[DecodeStage::Ready as usize],
            in_flight = counts[DecodeStage::InFlight as usize],
            discarding = counts[DecodeStage::Discarding as usize],
            ending = counts[DecodeStage::Ending as usize],
            cancelled = counts[DecodeStage::Cancelled as usize],
            "decode stages"
        );
        holds
    }

    /// `view`'s [`DecodeStage`] this tick.
    fn decode_stage(&self, view: &RequestView, in_flight: bool, tick: DecodeTick) -> DecodeStage {
        let id = view.id;
        if tick.discard_holds && self.awaits_discarded_step(id) {
            return DecodeStage::Discarding;
        }
        if tick.verify_holds && self.in_flight_step_ends(view) {
            return DecodeStage::Ending;
        }
        // A cancelled row takes no further step once one is in flight.
        if view.cancelled && in_flight {
            return DecodeStage::Cancelled;
        }
        if !in_flight {
            return DecodeStage::Ready;
        }
        // The step in flight's rows, which the next step may chain behind. A
        // grammar row chains only when its masks can wait for that step's
        // commit ([`Self::grammar_row_chains`]).
        let chains = self.overlap_active
            && self.chains(id)
            && (!tick.any_grammar || self.grammar_row_chains(id));
        if chains {
            DecodeStage::Ready
        } else {
            DecodeStage::InFlight
        }
    }
}
