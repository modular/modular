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

use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
    time::{Duration, Instant},
};

use engine_core::{
    PrefillEntry, SchedulingDecision, SchedulingState, ready_batch::ReadyBatch, request::RequestId,
};
use smallvec::SmallVec;

/// How DP prefill steps lined up across replicas, counted once a step's batch
/// forms and logged periodically, so a run shows how often a prefill stalled
/// the other replica's decoders alone.
#[derive(Debug, Default)]
pub(super) struct PairStats {
    /// Prefill on one replica while decoders wait: a stall nobody shared.
    pub(super) lone_stalling: u64,
    /// Lone prefill in a mixed batch under mixed verify.
    pub(super) mixed: u64,
    /// Prefill on one replica with no decoders to stall.
    pub(super) lone_idle: u64,
    /// Prefill on every replica that had any.
    pub(super) paired: u64,
    /// Steps whose prefill was held for prompts on the other replicas.
    /// Counted when the decision drops the work, so a construct that
    /// withdraws afterwards still counts the hold it decided.
    pub(super) held: u64,
    /// Steps whose prefill ran because a held prompt reached its deadline.
    /// Counted when the batch forms.
    pub(super) expired: u64,
    /// The decisions that ran a step's prompts without holding them
    /// ([`Scheduler::hold_prefill`]), by reason.
    pub(super) released: Releases,
    /// Steps a replica's new prefill was dropped from by the KV-pressure
    /// relief valve, so its decoders keep the pages they still need. Counted
    /// per replica, when the valve drops the work.
    pub(super) relief_valve: u64,
    /// Requests the valve's admission gate held back, counted apart from the
    /// step drops above: a held request stays queued rather than leaving the
    /// step.
    pub(super) valve_holds: u64,
    /// The highest joint KV pressure each replica's valve read since the last
    /// log line, in percent, so a run shows how close the valve came to
    /// firing. Indexed by replica.
    pub(super) pressure: Vec<f64>,
    since_log: u32,
}

/// Why [`Scheduler::hold_prefill`] ran a step's prompts at once, counted at
/// the decision. A release at a prompt's deadline is [`PairStats::expired`].
#[derive(Debug, Default)]
pub(super) struct Releases {
    /// The replicas' mean prompt tokens reached the balance threshold's
    /// share of the busiest replica's ([`Scheduler::hold_prefill`]).
    pub(super) balance: u64,
    /// No decode rows to stall, or an eviction pending.
    pub(super) no_decode: u64,
}

impl PairStats {
    pub(super) fn bump(&mut self, field: fn(&mut Self) -> &mut u64) {
        *field(self) += 1;
        self.since_log += 1;
        if self.since_log >= 2000 {
            self.since_log = 0;
            tracing::info!(
                lone_stalling = self.lone_stalling,
                mixed = self.mixed,
                lone_idle = self.lone_idle,
                paired = self.paired,
                held = self.held,
                expired = self.expired,
                relief_valve = self.relief_valve,
                valve_holds = self.valve_holds,
                kv_pressure = ?self.pressure,
                balance = self.released.balance,
                no_decode = self.released.no_decode,
                "dp prefill pairing"
            );
            self.pressure.iter_mut().for_each(|p| *p = 0.0);
        }
    }

    /// The highest pressure `replica`'s valve read since the last log line.
    pub(super) fn note_pressure(&mut self, replica: usize, pct: f64) {
        if self.pressure.len() <= replica {
            self.pressure.resize(replica + 1, 0.0);
        }
        if pct > self.pressure[replica] {
            self.pressure[replica] = pct;
        }
    }
}

/// The deadline each prompt the data-parallel prefill hold saw keeps
/// ([`Scheduler::hold_prefill`]).
#[derive(Debug, Default)]
pub(super) struct DpHold {
    /// The deadline each held prompt got at its first hold, and whether it
    /// was held; a prompt that ran unheld keeps `now`, unheld, so it is
    /// never held later.
    deadlines: HashMap<RequestId, (Instant, Held)>,
}

/// Whether a prompt in [`DpHold::deadlines`] was ever held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Yes,
    No,
}

impl DpHold {
    /// Whether a prompt among `ids`, arrived at `arrivals`, is past its
    /// deadline: `Some(expired)`, `expired` when one was held or queued past
    /// the ceiling, or `None`. A prompt that ran unheld has no deadline of
    /// its own: its later chunks wait like a fresh prompt, up to its arrival
    /// plus the ceiling. A prompt that queued past the ceiling gets that as
    /// its deadline, as a held one would.
    fn past_deadline(
        &mut self,
        ids: &[RequestId],
        arrivals: &[Instant],
        now: Instant,
        ceiling: Duration,
    ) -> Option<bool> {
        let mut past = false;
        let mut expired = false;
        let mut first_past: SmallVec<[(RequestId, Instant); 4]> = SmallVec::new();
        for (&id, &at) in ids.iter().zip(arrivals) {
            match self.deadlines.get(&id) {
                Some(&(_, Held::No)) => {
                    if now >= at + ceiling {
                        past = true;
                        expired = true;
                    }
                }
                Some(&(deadline, was_held)) if now >= deadline => {
                    past = true;
                    expired |= was_held == Held::Yes;
                }
                None if now >= at + ceiling => {
                    past = true;
                    expired = true;
                    first_past.push((id, at + ceiling));
                }
                _ => {}
            }
        }
        if !past {
            return None;
        }
        for (id, deadline) in first_past {
            self.deadlines.insert(id, (deadline, Held::Yes));
        }
        Some(expired)
    }

    /// The deadline `id` got at its first hold, if any.
    #[cfg(test)]
    pub(super) fn deadline_for_test(&self, id: RequestId) -> Option<Instant> {
        self.deadlines.get(&id).map(|&(deadline, _)| deadline)
    }
}

use super::Scheduler;

/// What placing one request on each DP replica costs.
struct DpCosts {
    /// Tokens the replica would compute, after its hit.
    costs: Vec<usize>,
    /// Pages of the prompt each replica holds itself.
    local_hits: Vec<usize>,
    /// The hit was priced over every replica's residency (cross-replica
    /// prefix copies are on).
    peer_copies: bool,
}

impl DpCosts {
    fn flat(price: usize, degree: usize) -> Self {
        Self {
            costs: vec![price; degree],
            local_hits: vec![0; degree],
            peer_copies: false,
        }
    }
}

/// The replica a request binds to, as MAX Serve's DP planner binds a pooled
/// prompt (`TextBatchConstructor._bind_key`): a replica with a free decode
/// seat first (`_has_seat`), then the fewest queued prompt tokens after the
/// request's own post-hit cost, then the replica holding more of its prefix,
/// then the fewest requests. Resident decoders count only as requests, never
/// as prompt tokens, so a burst of short prompts spreads over the replicas
/// rather than filling the one that holds the fewest decoders.
fn choose_dp_replica(
    costs: &DpCosts,
    queued_tokens: &[usize],
    loads: &[usize],
    closed: &[bool],
    seats: usize,
    page_size: usize,
) -> usize {
    let cheapest = costs.costs.iter().copied().min().unwrap_or(0);
    let most_local = costs.local_hits.iter().copied().max().unwrap_or(0);
    (0..costs.costs.len())
        .min_by_key(|&r| {
            let lost = costs.costs[r] - cheapest;
            // A peer hit still moves its missing pages before this request can run.
            // Bound the preference by that copy's token span so a busy owner yields.
            let copy = if costs.peer_copies {
                most_local
                    .saturating_sub(costs.local_hits[r])
                    .saturating_mul(page_size)
            } else {
                0
            };
            (
                closed[r],
                loads[r] >= seats,
                queued_tokens[r]
                    .saturating_add(costs.costs[r])
                    .saturating_add(lost)
                    .saturating_add(copy),
                Reverse(if costs.peer_copies {
                    costs.local_hits[r]
                } else {
                    0
                }),
                loads[r],
            )
        })
        .expect("DP degree is positive")
}

/// Moves one replica's decode rows, evictions and prefix deferrals into
/// `combined` and returns its prefill rows, which the caller places.
fn absorb_replica_decision(
    combined: &mut SchedulingDecision,
    decision: SchedulingDecision,
) -> SmallVec<[PrefillEntry; 32]> {
    combined.decode_requests.extend(decision.decode_requests);
    combined.prefix_deferred.extend(decision.prefix_deferred);
    decision.prefill_requests
}

/// What prompt row `entry` weighs in the DP prefill hold's balance: the
/// context its step covers, the resident prefix its claim skips included.
/// The fill sizes a cached follow-up by the tokens it computes, but its step
/// still attends over the whole conversation, so weighing it by those tokens
/// alone would call a replica carrying it light and hold its prompts for a
/// partner (DSv4.1 DP4 multi-turn: TTFT p50 +80%). A replica's load is capped
/// at its step budget, as the fill capped it when it sized rows this way, so
/// one long conversation does not make every other replica look light.
fn hold_weight(state: &SchedulingState, entry: &PrefillEntry) -> usize {
    let skipped = state
        .prefill_queue
        .iter()
        .find(|v| v.id == entry.id)
        .filter(|v| !v.has_started_prefill && !v.recompute)
        .map_or(0, |v| {
            (v.resident_prefix_pages * state.kv_page_size)
                .min(v.remaining_prefill_tokens.saturating_sub(entry.token_count))
        });
    entry.token_count + skipped
}

/// The tokens decode row `id` feeds this step.
fn decode_width(decoders: &[engine_core::RequestView], id: RequestId) -> usize {
    decoders
        .iter()
        .find(|v| v.id == id)
        .map_or(1, |v| v.decode_token_count)
}

/// Trims `decision` to `rows` seats and `tokens` input tokens, keeping decode
/// rows first; a prompt chunk left empty is dropped and takes no seat.
fn fit_decision(
    decision: &mut SchedulingDecision,
    decoders: &[engine_core::RequestView],
    rows: usize,
    tokens: usize,
) {
    let mut seated = 0;
    let mut used = 0;
    decision.decode_requests.retain(|id| {
        let width = decode_width(decoders, *id);
        if seated >= rows || width > tokens - used {
            return false;
        }
        seated += 1;
        used += width;
        true
    });
    decision.prefill_requests.retain_mut(|entry| {
        if seated >= rows || used >= tokens {
            return false;
        }
        entry.token_count = entry.token_count.min(tokens - used);
        if entry.token_count == 0 {
            return false;
        }
        seated += 1;
        used += entry.token_count;
        true
    });
}

/// The pool occupancy, in percent of the fullest leaf, past which a DP
/// replica with decoders runs them ahead of its prompts when
/// `--decode-priority-kv-pct` is unset ([`Scheduler::default_kv_priority_drop`]).
const DP_DECODE_PRIORITY_KV_PCT: f64 = 90.0;

impl Scheduler {
    pub(super) fn bind_data_parallel_requests(&mut self, state: &SchedulingState) {
        let degree = self.unified.replicas;
        if degree == 1 {
            return;
        }
        let seats = self.config.max_batch_size.div_ceil(degree);
        let mut loads = vec![0usize; degree];
        let mut queued_tokens = vec![0usize; degree];
        for (&id, &replica) in &self.dp_replicas {
            loads[replica] += 1;
            queued_tokens[replica] = queued_tokens[replica]
                .saturating_add(self.data_parallel_request_cost_on(id, replica));
        }
        for view in state
            .prefill_queue
            .iter()
            .chain(&state.active_decode_requests)
        {
            if self.dp_replicas.contains_key(&view.id) {
                continue;
            }
            let placement = self.data_parallel_request_costs(view.id);
            let costs = &placement.costs;
            // Price the pending CE work after each replica's local prefix hit,
            // as Serve's DP planner does, and charge a replica that lacks the
            // hit for the tokens it would discard: recomputing them is work no
            // other request gets, and the abandoned copy keeps occupying the
            // other replica's pool until it is evicted. A small shared header
            // still loses to another replica's idle capacity. A replica a
            // recompute waiter closed comes last: the binding sticks, and the
            // row could not be admitted there until the waiter is.
            //
            // With cross-replica copies, every replica can use the union hit.
            // A missing local page still needs a copy before the first step,
            // so its token span enters the placement score. Queue pressure
            // can outweigh that charge; equal scores favor the local holder.
            let closed: Vec<bool> = (0..degree)
                .map(|r| self.replica_closed_to(r, Some(view.id)))
                .collect();
            let replica = choose_dp_replica(
                &placement,
                &queued_tokens,
                &loads,
                &closed,
                seats,
                self.unified.page_size,
            );
            let cheapest = costs.iter().copied().min().unwrap_or(0);
            if costs[replica] > cheapest {
                tracing::debug!(
                    id = view.id.0,
                    replica,
                    ?costs,
                    ?queued_tokens,
                    ?loads,
                    "DP bind lost a prefix hit"
                );
            }
            self.dp_replicas.insert(view.id, replica);
            loads[replica] += 1;
            queued_tokens[replica] = queued_tokens[replica].saturating_add(costs[replica]);
        }
    }

    /// What placing `id` on each replica costs in prompt tokens. A decoder
    /// costs none: MAX Serve prices a replica's prompt queue alone and counts
    /// its decoders only as requests.
    fn data_parallel_request_costs(&self, id: RequestId) -> DpCosts {
        let degree = self.unified.replicas;
        let costs = |req: &engine_core::request::Request| {
            if !req.needs_prefill() {
                return DpCosts::flat(0, degree);
            }
            let hits = if self.config.enable_prefix_caching
                && req.prefix_cache_policy == engine_core::request::PrefixCachePolicy::Shared
            {
                let hashed = || {
                    let tokens = req.logical_prefill_tokens();
                    self.unified_dp_prefix_hits(degree, &tokens, &req.media_hash_spans())
                };
                match self.unified_dp_prefix_hits_keyed(degree, req) {
                    Some(hits) => {
                        debug_assert_eq!(
                            hits,
                            hashed(),
                            "the keyed placement lookup answers as the hashed one for {:?}",
                            req.id
                        );
                        hits
                    }
                    None => hashed(),
                }
            } else {
                engine_core::DpPrefixHits {
                    local: vec![0; degree],
                    union: None,
                }
            };
            let peer_copies = hits.union.is_some();
            let local_hits: Vec<usize> = hits.local.iter().map(|p| *p as usize).collect();
            let costs = (0..degree)
                .map(|replica| {
                    let hit_pages = hits.union.map_or(local_hits[replica], |u| u as usize);
                    self.prefill_cost_after_hit(req, hit_pages)
                })
                .collect();
            DpCosts {
                costs,
                local_hits,
                peer_copies,
            }
        };
        self.requests
            .get_queued(id)
            .map(costs)
            .or_else(|| self.requests.get(id).map(costs))
            .unwrap_or_else(|| DpCosts::flat(0, degree))
    }

    /// [`Self::data_parallel_request_costs`] on `replica` alone. A bound
    /// request charges only its own replica, and every bound request is
    /// priced each tick, so the other replicas' hits are not looked up.
    fn data_parallel_request_cost_on(&self, id: RequestId, replica: usize) -> usize {
        // `None` when the keys cannot answer: the full pricing hashes then.
        let keyed = |req: &engine_core::request::Request| {
            if !req.needs_prefill() {
                return Some(0);
            }
            let hit_pages = if self.config.enable_prefix_caching
                && req.prefix_cache_policy == engine_core::request::PrefixCachePolicy::Shared
            {
                let keys = req.prefix_keys.as_deref().filter(|k| !k.is_empty())?;
                let len = req.prompt_tokens.len() + req.generated_tokens.len();
                // The union hit when peers copy, else the local one, as
                // placement prices it.
                self.unified.kv.admit_prefix_pages_keyed(
                    u32::try_from(replica).expect("replica index"),
                    keys,
                    len,
                )? as usize
            } else {
                0
            };
            Some(self.prefill_cost_after_hit(req, hit_pages))
        };
        match self
            .requests
            .get_queued(id)
            .map(keyed)
            .or_else(|| self.requests.get(id).map(keyed))
        {
            Some(Some(cost)) => {
                debug_assert_eq!(
                    cost,
                    self.data_parallel_request_costs(id).costs[replica],
                    "the bound replica's price matches its placement price for {id:?}"
                );
                cost
            }
            Some(None) => self.data_parallel_request_costs(id).costs[replica],
            None => 0,
        }
    }

    /// Test hook: `id`'s cost bound to `replica`, its placement cost there,
    /// and every replica's own prefix hit.
    #[cfg(test)]
    pub(super) fn data_parallel_costs_for_test(
        &self,
        id: RequestId,
        replica: usize,
    ) -> (usize, usize, Vec<usize>) {
        let placement = self.data_parallel_request_costs(id);
        (
            self.data_parallel_request_cost_on(id, replica),
            placement.costs[replica],
            placement.local_hits,
        )
    }

    /// The prompt tokens `req` computes over a `hit_pages` prefix hit.
    fn prefill_cost_after_hit(
        &self,
        req: &engine_core::request::Request,
        hit_pages: usize,
    ) -> usize {
        let len = req.prompt_tokens.len() + req.generated_tokens.len();
        len.saturating_sub(hit_pages.saturating_mul(self.unified.page_size))
            .min(
                req.prefill_target_len()
                    .saturating_sub(req.processed_prompt_tokens),
            )
            .max(1)
    }

    pub(super) fn schedule_data_parallel(
        &mut self,
        state: &SchedulingState,
        held_out_decoders: &[engine_core::RequestView],
    ) -> Option<SchedulingDecision> {
        let degree = self.unified.replicas;
        if degree == 1 {
            let mut decision = self.policy.schedule(state)?;
            // Before the mixed-verify fit, so the fit sizes decode against
            // only the prefill the valve keeps.
            self.relief_valve_drop_new_prefill(&mut decision, 0);
            if self.decoder.successor_replay
                && self.spec_caps.mixed_verify
                && decision.allow_mixed_batch
                && !decision.decode_requests.is_empty()
                && !decision.prefill_requests.is_empty()
                && let Some(budget) = self.policy.max_prefill_tokens_per_sequence()
            {
                self.fit_dp1_mixed_verify_reserve(&mut decision, state, budget);
            }
            return Some(decision);
        }
        self.pending_expired = false;
        let local_rows = state.max_batch_size.div_ceil(degree);
        let mut local_tokens = self
            .policy
            .max_prefill_tokens_per_sequence()
            .expect("data parallel scheduling requires a bounded prefill budget")
            .div_ceil(degree);
        let replays_boundary = self.decoder.successor_replay;
        if replays_boundary {
            // Each cached NextN prefill row replays one boundary token.
            local_tokens = local_tokens.saturating_sub(local_rows).max(1);
        }
        let mut combined = SchedulingDecision {
            // Plain overlap feeds a mixed step's decode rows on device by token
            // offset, so it mixes like the synchronous loop. A spec step mixes
            // under overlap only as a mixed verify step; without one a boundary
            // replay drops drafts.
            allow_mixed_batch: self.spec_caps.mixed_verify
                || !(replays_boundary || (self.overlap_active && self.config.speculation.enabled)),
            ..SchedulingDecision::default()
        };
        let mut replica_prefills: SmallVec<[SmallVec<[PrefillEntry; 32]>; 8]> =
            smallvec::smallvec![SmallVec::new(); degree];
        // Per replica, whether the relief valve dropped its new prefill.
        let mut dropped: SmallVec<[bool; 8]> = smallvec::smallvec![false; degree];
        for replica in 0..degree {
            let replicas = &self.dp_replicas;
            let belongs = |id: RequestId| replicas.get(&id) == Some(&replica);
            let mut local = state.clone();
            local.prefill_queue.retain(|v| belongs(v.id));
            local.active_decode_requests.retain(|v| belongs(v.id));
            local.in_flight_prefills.retain(|v| belongs(v.id));
            local.max_batch_size = local_rows;
            local.prefill_token_cap = Some(local_tokens);
            local.reserved_import_seats = self.reserved_import_seats_on(replica);
            // Each replica allocates from its own pool on its own devices.
            let local_held_out: smallvec::SmallVec<[_; 4]> = held_out_decoders
                .iter()
                .filter(|view| belongs(view.id))
                .cloned()
                .collect();
            local.held_out_decode_count = local_held_out.len();
            local.total_active_decode_count =
                local.active_decode_requests.len() + local.held_out_decode_count;
            let Some(mut decision) = self.policy.schedule(&local) else {
                continue;
            };
            if self.spec_caps.mixed_verify {
                // As on one replica, `--no-enable-in-flight-batching` keeps a
                // mixed verify step unmixed.
                combined.allow_mixed_batch &= decision.allow_mixed_batch;
            }
            // Keep resident decoders runnable when a sibling's prefill cannot
            // claim KV. Outside spec overlap, DP2 permits CE and TG in one forward.
            fit_decision(
                &mut decision,
                &local.active_decode_requests,
                local_rows,
                local_tokens,
            );
            dropped[replica] = if self.config.decode_priority_kv_pct.is_some() {
                self.relief_valve_drop_new_prefill(&mut decision, replica)
            } else {
                self.default_kv_priority_drop(&mut decision, &local, replica)
            };
            replica_prefills[replica] = absorb_replica_decision(&mut combined, decision);
        }
        let loads: SmallVec<[usize; 8]> = replica_prefills
            .iter()
            .map(|prefills| {
                prefills
                    .iter()
                    .map(|e| hold_weight(state, e))
                    .sum::<usize>()
                    .min(local_tokens)
            })
            .collect();
        for prefills in &mut replica_prefills {
            combined.prefill_requests.extend(prefills.drain(..));
        }
        // The relief valve ran first: a replica it dropped new prefill from
        // cannot take a partner prefill this step, so it is out of the hold's
        // loads. A prompt still landing a tier load is not in the queue the
        // replicas scheduled from, so its tokens count nowhere.
        let held: SmallVec<[usize; 8]> = (0..degree)
            .filter(|&r| !dropped[r])
            .map(|r| loads[r])
            .collect();
        self.hold_prefill(&mut combined, &held);
        (!combined.prefill_requests.is_empty() || !combined.decode_requests.is_empty())
            .then_some(combined)
    }

    /// Trims a DP1 mixed verify step into the replay reserve its prefill rows
    /// must keep, replanning only a plan that overruns it.
    fn fit_dp1_mixed_verify_reserve(
        &mut self,
        decision: &mut SchedulingDecision,
        state: &SchedulingState,
        budget: usize,
    ) {
        // Every prefill row is reserved one replay token; counting the
        // uncached ones too can only over-reserve, so the reserve stays safe.
        let replays = decision.prefill_requests.len();
        let decode_tokens: usize = decision
            .decode_requests
            .iter()
            .map(|&id| decode_width(&state.active_decode_requests, id))
            .sum();
        // The boot charge admits the decode rows' width, so only prefill rows give way.
        let tokens = budget.saturating_sub(replays).max(decode_tokens);
        // Replan inside the reserve so the policy, not the trailing cut, picks
        // the chunk that gives way; a second `schedule` call records its deferrals again.
        let used = decode_tokens
            + decision
                .prefill_requests
                .iter()
                .map(|entry| entry.token_count)
                .sum::<usize>();
        if used > tokens {
            let mut capped = state.clone();
            capped.prefill_token_cap = Some(tokens);
            if let Some(replanned) = self.policy.schedule(&capped) {
                *decision = replanned;
            }
        }
        // The reserve covers `replays` prefill rows; no more may run.
        let rows = state
            .max_batch_size
            .min(decision.decode_requests.len() + replays);
        fit_decision(decision, &state.active_decode_requests, rows, tokens);
    }

    /// The relief valve: under KV pressure a replica's decoders keep the
    /// pages they still need ahead of a new prompt, as MAX's
    /// `TG_PRIORITY_KV_PERCENTAGE` rule does. Only prefills that already hold
    /// KV continue; the dropped prompts stay queued. Per replica, never
    /// pooled, and before the hold so the hold's loads do not count the
    /// dropped prefill. Returns whether it dropped any prefill.
    fn relief_valve_drop_new_prefill(
        &mut self,
        decision: &mut SchedulingDecision,
        replica: usize,
    ) -> bool {
        if let Some((threshold, pct)) = self.valve_read(replica) {
            self.note_valve_pressure(replica, pct);
            if self.unified_replica_decodes(u32::try_from(replica).expect("replica index"))
                && decision
                    .prefill_requests
                    .iter()
                    .any(|e| !self.unified.is_seated(e.id))
                && pct > threshold
            {
                let before = decision.prefill_requests.len();
                decision
                    .prefill_requests
                    .retain(|e| self.unified.is_seated(e.id));
                tracing::debug!(
                    replica,
                    dropped = before - decision.prefill_requests.len(),
                    "KV pressure past the decode-priority threshold; new prefill waits"
                );
                self.pair_stats.bump(|s| &mut s.relief_valve);
                before != decision.prefill_requests.len()
            } else {
                false
            }
        } else {
            false
        }
    }

    /// With `--decode-priority-kv-pct` unset, a replica with decoders whose
    /// fullest leaf is past [`DP_DECODE_PRIORITY_KV_PCT`] runs them ahead of
    /// its new prompts this step, as Python MAX's
    /// `MAX_SERVE_TG_PRIORITY_KV_PERCENTAGE` default does: every prefill row
    /// that is not yet seated leaves the step and stays queued, while a seated
    /// prompt keeps its chunks running, as under
    /// [`Self::relief_valve_drop_new_prefill`]. An explicit threshold replaces
    /// this with that valve. Returns whether it dropped any prefill.
    fn default_kv_priority_drop(
        &self,
        decision: &mut SchedulingDecision,
        local: &SchedulingState,
        replica: usize,
    ) -> bool {
        if local.total_active_decode_count == 0
            || decision.prefill_requests.is_empty()
            || self.replica_kv_pressure_pct(replica) <= DP_DECODE_PRIORITY_KV_PCT
        {
            return false;
        }
        let before = decision.prefill_requests.len();
        decision
            .prefill_requests
            .retain(|e| self.unified.is_seated(e.id));
        before != decision.prefill_requests.len()
    }

    /// Note the joint pressure `replica`'s valve read: the per-replica maximum
    /// the `dp prefill pairing` log line reports, and the `max.kv.pressure`
    /// gauge. Called only while the valve is armed, so an engine with the
    /// rule off pays no pressure search.
    pub(super) fn note_valve_pressure(&mut self, replica: usize, pct: f64) {
        self.pair_stats.note_pressure(replica, pct);
        engine_telemetry::metrics::record_kv_pressure(replica, pct);
    }

    /// Holds a data-parallel step's prefill for prompts on the other
    /// replicas to join it.
    ///
    /// A prefill on one replica stalls every other replica's decoders for
    /// its step; prompts that join it on the replicas carrying less share
    /// that stall instead of each costing one.
    ///
    /// Each held prompt's deadline is its arrival plus the ceiling, set at
    /// its first hold. Time a prompt spent queued counts against it, so a
    /// prompt reaching the head of a deep queue gets no fresh hold. The
    /// ceiling is
    /// [`Config::dp_prefill_max_hold_us`]; `0`, the default, turns the hold
    /// off.
    ///
    /// The step runs at once when holding cannot help or must not: no decode
    /// rows, the replicas' prompt work even enough, or a
    /// prompt past its deadline. Even enough is the replicas' mean prompt
    /// tokens over the busiest replica's, `sum / (degree * max)`, reaching
    /// [`Config::dp_prefill_balance_threshold`]: `1 / degree` with one
    /// replica prefilling and 1 when all carry the same. A prompt
    /// that ran unheld has no deadline of its own: its later chunks are held
    /// like any prompt, up to its arrival plus the ceiling.
    ///
    /// [`Config::dp_prefill_max_hold_us`]: engine_core::Config::dp_prefill_max_hold_us
    /// [`Config::dp_prefill_balance_threshold`]: engine_core::Config::dp_prefill_balance_threshold
    #[allow(clippy::cast_precision_loss)] // counts and token loads stay far below 2^52
    fn hold_prefill(&mut self, combined: &mut SchedulingDecision, loads: &[usize]) {
        let ceiling_us = self.config.dp_prefill_max_hold_us;
        if ceiling_us == 0 || combined.prefill_requests.is_empty() {
            return;
        }
        let now = self.clock.now();
        let ids: SmallVec<[RequestId; 32]> =
            combined.prefill_requests.iter().map(|e| e.id).collect();
        // A prompt that runs unheld is marked so, with no deadline of its own;
        // a chunk that continues it is held like any prompt, up to its arrival
        // plus the ceiling.
        let settle = |hold: &mut DpHold| {
            for &id in &ids {
                hold.deadlines.entry(id).or_insert((now, Held::No));
            }
        };
        let ceiling = Duration::from_micros(ceiling_us);
        if combined.decode_requests.is_empty() {
            self.pair_stats.bump(|s| &mut s.released.no_decode);
            settle(&mut self.dp_hold);
            return;
        }
        // A replica the relief valve dropped new prefill from is not in
        // `loads`; with none left holding prompts, there is no partner to
        // wait for.
        if loads.iter().all(|&load| load == 0) {
            settle(&mut self.dp_hold);
            return;
        }
        let degree = loads.len();
        let heaviest = loads.iter().copied().max().unwrap_or(0);
        // The replicas' mean prompt tokens over the busiest replica's. Every
        // replica prefilling is not enough on its own: a replica with a short
        // chunk beside a long prompt still leaves the others' decoders
        // stalled for most of the step.
        let balance = loads.iter().sum::<usize>() as f64 / (degree as f64 * heaviest as f64);
        if balance >= self.config.dp_prefill_balance_threshold {
            self.pair_stats.bump(|s| &mut s.released.balance);
            settle(&mut self.dp_hold);
            return;
        }
        let received = |r: &engine_core::request::Request| r.received_at;
        let arrived = |id: RequestId| {
            self.requests
                .get_queued(id)
                .map(received)
                .or_else(|| self.requests.get(id).map(received))
                .unwrap_or(now)
        };
        let arrivals: SmallVec<[Instant; 32]> = ids.iter().map(|&id| arrived(id)).collect();
        let hold = &mut self.dp_hold;
        if let Some(expired) = hold.past_deadline(&ids, &arrivals, now, ceiling) {
            self.pending_expired |= expired;
            settle(hold);
            return;
        }
        for (&id, &at) in ids.iter().zip(&arrivals) {
            hold.deadlines
                .entry(id)
                .or_insert_with(|| (at + ceiling, Held::Yes));
        }
        combined.prefill_requests.clear();
        self.pair_stats.bump(|s| &mut s.held);
    }

    /// Logs the data-parallel prefill hold's ceiling at boot.
    pub(super) fn log_dp_prefill_hold(&self) {
        if self.unified.replicas == 1 {
            return;
        }
        match self.config.dp_prefill_max_hold_us {
            0 => tracing::info!("dp prefill hold: off"),
            us => {
                #[allow(clippy::cast_precision_loss)] // microseconds stay far below 2^52
                let seconds = us as f64 / 1e6;
                tracing::info!(
                    ceiling_us = us,
                    ceiling_s = seconds,
                    "dp prefill hold: ceiling {us} us ({seconds:.3} s)"
                );
            }
        }
    }

    /// Prunes the hold's per-prompt deadlines to the prompts still queued.
    pub(super) fn note_dp_hold_pass(&mut self, state: &SchedulingState) {
        if self.unified.replicas == 1 {
            return;
        }
        if !self.dp_hold.deadlines.is_empty() {
            let queued: HashSet<RequestId> = (state.prefill_queue.iter())
                .chain(&state.in_flight_prefills)
                .map(|v| v.id)
                .collect();
            self.dp_hold.deadlines.retain(|id, _| queued.contains(id));
        }
    }

    /// Counts how `batch`'s prefill lined up across replicas. Called once the
    /// batch has formed, so a construct that withdraws counts nothing.
    pub(super) fn note_prefill_pairing(&mut self, batch: &ReadyBatch) {
        if self.unified.replicas == 1 {
            return;
        }
        let prefill_replicas: HashSet<usize> = batch
            .sequences
            .iter()
            .filter(|seq| seq.is_prefilling)
            .map(|seq| {
                *self
                    .dp_replicas
                    .get(&seq.id)
                    .expect("every dispatched request has a lifetime DP replica")
            })
            .collect();
        if prefill_replicas.is_empty() {
            return;
        }
        if std::mem::take(&mut self.pending_expired) {
            self.pair_stats.bump(|s| &mut s.expired);
        }
        if prefill_replicas.len() > 1 {
            self.pair_stats.bump(|s| &mut s.paired);
        } else if batch.is_prefill() {
            self.pair_stats.bump(|s| &mut s.lone_idle);
        } else if self.spec_caps.mixed_verify {
            self.pair_stats.bump(|s| &mut s.mixed);
        } else {
            self.pair_stats.bump(|s| &mut s.lone_stalling);
        }
    }

    pub(super) fn order_data_parallel_rows(&self, batch: &mut ReadyBatch) {
        let degree = self.unified.replicas;
        if degree == 1 {
            return;
        }
        let replica_of = |id: RequestId| {
            *self
                .dp_replicas
                .get(&id)
                .expect("every dispatched request has a lifetime DP replica")
        };
        batch.sequences.sort_by_key(|seq| replica_of(seq.id));
        batch.data_parallel_splits.clear();
        batch.data_parallel_splits.push(0);
        let mut end = 0;
        for replica in 0..degree {
            end += batch
                .sequences
                .iter()
                .filter(|seq| replica_of(seq.id) == replica)
                .count();
            batch.data_parallel_splits.push(end);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A burst of short prompts that lands beside an earlier phase's
    /// decoders, two on replica 0 and eight on each other replica, spreads
    /// evenly by prompt tokens, as MAX Serve's planner binds it: the
    /// decoders count as requests, not as prompt tokens, so replica 0 no
    /// longer takes every prompt its lighter decode load would pay for
    /// (the artifact boot's `[58, 24, 23, 23]` at B32).
    #[test]
    fn a_burst_of_short_prompts_spreads_beside_uneven_decoders() {
        let mut loads = vec![2, 8, 8, 8];
        let mut queued = vec![0; 4];
        let mut bound = [0; 4];
        let prompt = DpCosts::flat(50, 4);
        for _ in 0..128 {
            let r = choose_dp_replica(&prompt, &queued, &loads, &[false; 4], 64, 128);
            loads[r] += 1;
            queued[r] += 50;
            bound[r] += 1;
        }
        assert_eq!(bound, [32; 4]);
    }

    /// A replica whose decode seats are all bound takes a request only when
    /// every replica is full, as MAX Serve binds only where a seat is free.
    #[test]
    fn a_full_replica_takes_a_request_last() {
        let prompt = DpCosts::flat(50, 2);
        assert_eq!(
            choose_dp_replica(&prompt, &[0, 5_000], &[64, 10], &[false; 2], 64, 128),
            1
        );
        assert_eq!(
            choose_dp_replica(&prompt, &[0, 5_000], &[64, 64], &[false; 2], 64, 128),
            0
        );
    }

    #[test]
    fn follow_up_stays_with_resident_prefix_until_copy_beats_queue() {
        let placement = DpCosts {
            costs: vec![1, 1],
            local_hits: vec![100, 0],
            peer_copies: true,
        };
        for (queued, expected) in [(0, 0), (50_000, 0), (200_000, 1), (1_000_000, 1)] {
            assert_eq!(
                choose_dp_replica(&placement, &[queued, 0], &[0, 0], &[false; 2], 64, 1_000),
                expected,
                "queued={queued}"
            );
        }
    }

    #[test]
    fn follow_up_can_leave_a_closed_prefix_owner() {
        let placement = DpCosts {
            costs: vec![1, 1],
            local_hits: vec![100, 0],
            peer_copies: true,
        };
        assert_eq!(
            choose_dp_replica(&placement, &[0, 0], &[0, 0], &[true, false], 64, 1_000),
            1
        );
    }

    #[test]
    fn cold_replica_pays_recompute_work_without_peer_copies() {
        let placement = DpCosts {
            costs: vec![1, 100_001],
            local_hits: vec![100, 0],
            peer_copies: false,
        };
        for (queued, expected) in [(0, 0), (50_000, 0), (200_000, 0), (1_000_000, 1)] {
            assert_eq!(
                choose_dp_replica(&placement, &[queued, 0], &[0, 0], &[false; 2], 64, 1_000),
                expected,
                "queued={queued}"
            );
        }
    }
}
