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
//! Decoder grants are ordered with model admission on the scheduler thread.

use std::{
    hash::{BuildHasher, Hasher},
    time::{Duration, Instant, UNIX_EPOCH},
};

use engine_core::{
    EngineError, KvDemandQuery, RequestId, RequestView,
    disagg::{DecodeOccupancy, ImportOutputReserve, ImportRefusal, ImportReservation},
};
use engine_telemetry::metrics::{
    GrantEnd, ReservationOutcome, record_disagg_grant_end, record_disagg_output_reserve_mode,
    record_disagg_reservation_outcome,
};
use sha2::{Digest, Sha256};
use tracing::info;

use super::{ImportPhase, Scheduler};
use crate::{
    grammar_cache::{GrammarDigest, ReservedGrammar},
    request_manager::ImportControl,
};

pub(super) struct Reservation {
    token: Vec<u8>,
    pub(super) tokens: Vec<i64>,
    max_new_tokens: usize,
    pub(super) deadline: Instant,
    /// When the grant was issued, on this process's monotonic clock.
    pub(super) created: Instant,
    /// Granted under incremental output reserve: the request it admits is
    /// priced at the flat output budget.
    incremental_output: bool,
    /// The grammar whose compile the grant started, kept parked for the
    /// import if it lands too large to cache.
    pub(super) grammar: Option<GrammarDigest>,
}

/// Output a row past its flat budget is still priced at under incremental
/// output reserve: it keeps a sliding 512 tokens of protection and grows past
/// them.
const OUTPUT_PROTECTION_TOKENS: usize = 512;

/// Prompt, generated and expected output under incremental output reserve.
/// Expected output is what remains of the cap, but no more than what remains
/// of the flat `budget` or a sliding [`OUTPUT_PROTECTION_TOKENS`], whichever
/// is larger.
pub(super) fn priced_output_tokens(view: &RequestView, max_seq_len: usize, budget: usize) -> usize {
    let prompt = view.prompt_token_count;
    let generated = view.generated_token_count;
    let remaining_cap = view
        .max_new_tokens
        .min(max_seq_len.saturating_sub(prompt))
        .saturating_sub(generated);
    let expected = remaining_cap.min(
        budget
            .saturating_sub(generated)
            .max(OUTPUT_PROTECTION_TOKENS),
    );
    prompt.saturating_add(generated).saturating_add(expected)
}

/// How long a released or expired grant's proof outlives the grant's
/// deadline. A proof only decides what a late import under the grant is told:
/// with it, an expired reservation the router may send again whole; without
/// it, a plain refusal. The router's export timeout bounds how late an import
/// can be, and the decoder cannot see it, so this sits well above any it runs.
const PROOF_RETENTION: Duration = Duration::from_mins(30);

/// Retained proofs at which the oldest tenth are dropped, bounding memory when
/// grants churn faster than [`PROOF_RETENTION`] ages them out.
const PROOF_BUDGET: usize = 100_000;

/// Retained proofs are swept at most this often, so a large ledger is not
/// scanned on every step.
const PROOF_SWEEP_INTERVAL: Duration = Duration::from_secs(1);

pub(super) struct ExpiredReservation {
    token: [u8; 24],
    prompt_digest: [u8; 32],
    max_new_tokens: usize,
    /// When the sweep drops the proof, [`PROOF_RETENTION`] past the grant's
    /// deadline.
    retained_until: Instant,
}

impl ExpiredReservation {
    fn retain(grant: Reservation, retained_until: Instant) -> Self {
        Self {
            token: grant.token.try_into().expect("scheduler grant length"),
            prompt_digest: prompt_digest(&grant.tokens),
            max_new_tokens: grant.max_new_tokens,
            retained_until,
        }
    }
}

fn prompt_digest(tokens: &[i64]) -> [u8; 32] {
    let mut digest = Sha256::new();
    for token in tokens {
        digest.update(token.to_le_bytes());
    }
    digest.finalize().into()
}

impl Reservation {
    /// Counts this grant's one terminal event. An expired grant ends at its
    /// deadline, not when the sweep noticed, so sweep delay stays out of it.
    fn record_end(&self, end: GrantEnd, now: Instant) {
        let ended = if end == GrantEnd::Expired {
            self.deadline
        } else {
            now
        };
        record_disagg_grant_end(end, ended.saturating_duration_since(self.created));
    }
}

impl Scheduler {
    /// Moves an expired or released grant to a retained proof. A grant
    /// released unused, as when prefill refuses its export, is never consumed
    /// or retired, so only age or the budget removes its proof.
    fn retain_proof(&mut self, id: RequestId, end: GrantEnd, now: Instant) {
        if let Some(grant) = self.reservations.remove(&id) {
            grant.record_end(end, now);
            let retained_until = grant.deadline.max(now) + PROOF_RETENTION;
            self.expired_reservations
                .insert(id, ExpiredReservation::retain(grant, retained_until));
            if self.expired_reservations.len() >= PROOF_BUDGET {
                self.drop_oldest_proofs();
            }
        }
    }

    /// Drops at least the tenth of the retained proofs that lapse first.
    /// Losing a proof never admits an expired grant: a late import under it
    /// is refused without the not-started hint instead.
    fn drop_oldest_proofs(&mut self) {
        let mut lapses: Vec<Instant> = self
            .expired_reservations
            .values()
            .map(|proof| proof.retained_until)
            .collect();
        let tenth = lapses.len() / 10;
        let (_, &mut cutoff, _) = lapses.select_nth_unstable(tenth);
        self.expired_reservations
            .retain(|_, proof| proof.retained_until > cutoff);
    }

    /// Drops the proofs past their retention.
    fn sweep_retained_proofs(&mut self, now: Instant) {
        if now < self.next_proof_sweep {
            return;
        }
        self.next_proof_sweep = now + PROOF_SWEEP_INTERVAL;
        self.expired_reservations
            .retain(|_, proof| proof.retained_until > now);
    }

    pub(super) fn drive_import_reservations(&mut self) {
        self.apply_output_reserve_downgrade();
        let now = self.clock.now();
        let expired: Vec<_> = self
            .reservations
            .iter()
            .filter_map(|(&id, grant)| (grant.deadline <= now).then_some(id))
            .collect();
        for id in expired {
            self.retain_proof(id, GrantEnd::Expired, now);
            self.drop_import_claim(id);
        }
        let commands = self.request_mgr.drain_import_controls();
        let frees = commands.iter().filter(|c| c.frees_seat()).count();
        for command in commands {
            match command {
                ImportControl::Reserve {
                    id,
                    tokens,
                    max_new_tokens,
                    lease,
                    grammar,
                    reply,
                } => {
                    self.reserve_import_grant(id, tokens, max_new_tokens, lease, grammar, reply);
                }
                ImportControl::Consume {
                    mut request,
                    token,
                    reply,
                } => {
                    if reply.is_closed() {
                        continue;
                    }
                    if self
                        .reservations
                        .get(&request.id)
                        .is_some_and(|grant| grant.deadline <= now)
                    {
                        self.retain_proof(request.id, GrantEnd::Expired, now);
                        self.drop_import_claim(request.id);
                    }
                    let expired = self
                        .expired_reservations
                        .get(&request.id)
                        .is_some_and(|grant| {
                            grant.token.as_slice() == token
                                && grant.prompt_digest == prompt_digest(&request.prompt_tokens)
                                && request.max_new_tokens <= grant.max_new_tokens
                        });
                    if expired {
                        self.expired_reservations.remove(&request.id);
                        let _ = reply.send(Err(EngineError::ImportReservationExpired));
                        continue;
                    }
                    let valid = self.reservations.get(&request.id).is_some_and(|grant| {
                        grant.token == token
                            && grant.deadline > now
                            && grant.tokens.as_slice() == request.prompt_tokens.as_slice()
                            && request.max_new_tokens <= grant.max_new_tokens
                    });
                    if !valid {
                        let _ = reply.send(Err(EngineError::FeatureNotSupported("decoder reservation is expired, consumed, or belongs to another request".into())));
                        continue;
                    }
                    if request
                        .kv_import()
                        .is_some_and(|import| import.admission_owner.accept())
                    {
                        if let Some(grant) = self.reservations.remove(&request.id) {
                            grant.record_end(GrantEnd::Consumed, now);
                            request.incremental_output |= grant.incremental_output;
                        }
                        self.preclaimed_imports.insert(request.id);
                        let id = request.id;
                        self.request_mgr.enqueue(*request);
                        if reply.send(Ok(())).is_err() {
                            self.request_mgr.enqueue_cancel(id);
                        }
                    }
                }
                ImportControl::Retire { token, reply } => {
                    let unused = self.retire_unused_grant(&token);
                    let _ = reply.send(unused);
                }
                ImportControl::Release(token) => {
                    let id = self
                        .reservations
                        .iter()
                        .find_map(|(&id, grant)| (grant.token == token).then_some(id));
                    if let Some(id) = id {
                        self.retain_proof(id, GrantEnd::Released, now);
                        self.drop_import_claim(id);
                    }
                }
            }
        }
        // After the drain, so a command queued before a proof lapsed still
        // finds it.
        self.sweep_retained_proofs(now);
        self.publish_drain(frees);
    }

    /// Publishes the seats a drain left, then un-counts the `frees` it
    /// applied, so a reservation RPC that reads no queued free reads a count
    /// without their seats.
    fn publish_drain(&self, frees: usize) {
        self.publish_decode_seats();
        self.request_mgr.decode_frees_published(frees);
    }

    /// Rows and imports holding a decode seat: the count a grant is refused
    /// `no_seat` on, and the one [`Self::publish_decode_seats`] publishes.
    pub(super) fn busy_decode_seats(&self) -> usize {
        self.requests.seated_request_count() + self.reserved_import_seats()
    }

    /// Publishes the decode seats for the reservation RPC to read, and refuse
    /// `no_seat` from, without asking this thread. Called after every step
    /// that can move the count: the import controls' drain, each batch
    /// construction (the loop parks only after one) and each advance. A grant
    /// or a capacity refusal publishes the count it decided on before it
    /// replies, so the occupancy its answer carries is never older than the
    /// decision.
    pub(super) fn publish_decode_seats(&self) {
        if self.request_mgr.publishes_decode_seats() {
            self.publish_busy_decode_seats(self.busy_decode_seats(), None);
        }
    }

    /// Publishes `busy` with the earliest deadline among the grants it counts.
    /// `grant` is the deadline of one not yet in `reservations`.
    fn publish_busy_decode_seats(&self, busy: usize, grant: Option<Instant>) {
        let earliest = self
            .reservations
            .values()
            .map(|reservation| reservation.deadline)
            .chain(grant)
            .min();
        self.request_mgr.publish_decode_seats(busy, earliest);
    }

    fn retire_unused_grant(&mut self, token: &[u8]) -> bool {
        if token.len() != 24 {
            return false;
        }
        let id = RequestId(u64::from_le_bytes(
            token[..8].try_into().expect("checked grant length"),
        ));
        let active = self
            .reservations
            .get(&id)
            .is_some_and(|grant| grant.token.as_slice() == token);
        let expired = self
            .expired_reservations
            .get(&id)
            .is_some_and(|grant| grant.token.as_slice() == token);
        if active {
            if let Some(grant) = self.reservations.remove(&id) {
                grant.record_end(GrantEnd::Released, self.clock.now());
            }
            self.drop_import_claim(id);
        }
        if expired {
            self.expired_reservations.remove(&id);
        }
        active || expired
    }

    #[allow(clippy::too_many_lines)] // One grant decision, read top to bottom.
    fn reserve_import_grant(
        &mut self,
        id: RequestId,
        tokens: Vec<i64>,
        max_new_tokens: usize,
        lease: Duration,
        grammar: Option<ReservedGrammar>,
        reply: tokio::sync::oneshot::Sender<Result<ImportReservation, EngineError>>,
    ) {
        let now = self.clock.now();
        if reply.is_closed() {
            return;
        }
        let busy = self.busy_decode_seats();
        let occupancy = DecodeOccupancy {
            busy,
            seats: self.config.max_batch_size,
        };
        if !self
            .config
            .disagg
            .role
            .is_some_and(engine_core::disagg::DisaggRole::imports)
            || tokens.len() < 2
            || max_new_tokens == 0
            || tokens
                .len()
                .checked_add(max_new_tokens)
                .is_none_or(|n| n > self.config.max_seq_len)
        {
            self.record_refused_reservation(
                id,
                tokens.len(),
                max_new_tokens,
                ReservationOutcome::Invalid,
            );
            let _ = reply.send(Err(EngineError::DisaggregationNotSupported));
            return;
        }
        // The grant holds what decode may write: its output, and the verify
        // and draft spans a speculative step writes past it, as admission
        // prices a local request.
        let incremental = self.output_reserve == ImportOutputReserve::Incremental;
        let output = if incremental {
            // Incremental output reserve prices the grant at its prompt and
            // expected output, not its whole cap.
            let view = RequestView {
                id,
                prompt_token_count: tokens.len(),
                max_new_tokens,
                ..RequestView::default()
            };
            priced_output_tokens(
                &view,
                self.config.max_seq_len,
                self.config.disagg.output_budget_tokens,
            ) - tokens.len()
        } else {
            max_new_tokens
        }
        .saturating_add(self.speculative_tail());
        let budgeted = self.budgets_import_claims();
        let refused = if self.reservations.contains_key(&id)
            || self.expired_reservations.contains_key(&id)
            || self.preclaimed_imports.contains(&id)
            || self.imports.contains_key(&id)
        {
            Err(ImportRefusal::Duplicate)
        } else if occupancy.full() {
            Err(ImportRefusal::NoSeat)
        } else {
            self.reserve_import_pages(id, tokens.len(), output, budgeted)
        };
        if let Err(refusal) = refused {
            self.record_refused_reservation(id, tokens.len(), max_new_tokens, refusal.outcome());
            self.publish_busy_decode_seats(busy, None);
            let _ = reply.send(Err(EngineError::ImportCapacityExhausted(refusal)));
            return;
        }
        let lease = lease
            .min(self.config.disagg.max_lease)
            .max(Duration::from_millis(1));
        let entropy = std::collections::hash_map::RandomState::new();
        let mut token = id.0.to_le_bytes().to_vec();
        for index in 0..2 {
            let mut hash = entropy.build_hasher();
            hash.write_u64(index);
            token.extend_from_slice(&hash.finish().to_le_bytes());
        }
        let expires_unix_ms = u64::try_from(
            (self
                .clock
                .system_now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                + lease)
                .as_millis(),
        )
        .unwrap_or(u64::MAX);
        let grant = ImportReservation {
            token: token.clone(),
            expires_unix_ms,
        };
        self.publish_busy_decode_seats(busy + 1, Some(now + lease));
        if reply.send(Ok(grant)).is_err() {
            self.drop_import_claim(id);
            self.publish_busy_decode_seats(busy, None);
        } else {
            record_disagg_reservation_outcome(ReservationOutcome::Granted);
            self.reservations.insert(
                id,
                Reservation {
                    token,
                    tokens,
                    max_new_tokens,
                    deadline: now + lease,
                    created: now,
                    incremental_output: incremental,
                    grammar: self.start_reserved_compile(grammar),
                },
            );
        }
    }

    /// Starts compiling a granted reservation's grammar and returns the digest
    /// the grant keeps it parked under. Only a grant starts the compile, so a
    /// decoder asked while full spends no compile slot on an import that goes
    /// elsewhere, and the compile overlaps the prefill leg instead of following
    /// it.
    fn start_reserved_compile(&self, grammar: Option<ReservedGrammar>) -> Option<GrammarDigest> {
        let grammar = grammar?;
        let digest = grammar.digest();
        drop(self.grammar_cache.as_ref()?.ensure_reserved(grammar));
        Some(digest)
    }

    /// Counts a refused reservation and logs it, at most once a second per
    /// outcome, with every replica's busy seats and the little pages each
    /// leaf could still take there, the headroom the refusal was judged
    /// against.
    fn record_refused_reservation(
        &self,
        id: RequestId,
        prompt_tokens: usize,
        max_new_tokens: usize,
        outcome: ReservationOutcome,
    ) {
        record_disagg_reservation_outcome(outcome);
        let Some(suppressed) = self.refusal_log.admit(outcome.label(), Instant::now()) else {
            return;
        };
        let degree = self.replica_count();
        let mut busy_seats = vec![0usize; degree];
        if degree == 1 {
            busy_seats[0] = self.busy_decode_seats();
        } else {
            for seated in self
                .requests
                .seated_request_ids()
                .into_iter()
                .chain(self.import_seat_ids())
            {
                if let Some(&replica) = self.dp_replicas.get(&seated) {
                    busy_seats[replica.min(degree - 1)] += 1;
                }
            }
        }
        let free_pages: Vec<Vec<u64>> = (0..degree)
            .map(|replica| {
                let r = u32::try_from(replica).expect("replica index");
                self.unified.kv.replica_pages(r, &[], false).headroom
            })
            .collect();
        info!(
            target: "engine::kv_reserve",
            request_id = id.0,
            outcome = outcome.label(),
            prompt_tokens,
            max_new_tokens,
            seats_per_replica = self.config.max_batch_size / degree,
            ?busy_seats,
            ?free_pages,
            live_reservations = self.reservations.len(),
            retained_proofs = self.expired_reservations.len(),
            suppressed,
            "decoder reservation refused"
        );
    }

    /// Imports holding or about to hold a decode seat: reserved grants,
    /// consumed ones waiting to read, and reads in flight or landed.
    fn import_seat_ids(&self) -> impl Iterator<Item = RequestId> + '_ {
        self.reservations
            .keys()
            .chain(&self.preclaimed_imports)
            .chain(
                self.imports
                    .iter()
                    .filter(|(_, state)| state.phase != ImportPhase::Planned)
                    .map(|(id, _)| id),
            )
            .copied()
    }

    /// [`Scheduler::reserved_import_seats`] bound to data-parallel `replica`.
    pub(super) fn reserved_import_seats_on(&self, replica: usize) -> usize {
        self.import_seat_ids()
            .filter(|id| self.dp_replicas.get(id) == Some(&replica))
            .count()
    }

    /// Positions a speculative step may write past a row's committed length
    /// ([`Speculation::tail`](engine_core::config::Speculation::tail)).
    fn speculative_tail(&self) -> usize {
        self.config.speculation.tail()
    }

    /// Whether the prompt and its output fit some pool now. Nothing is held:
    /// the import claims its pages when its transfer starts, and computes
    /// locally if none are left. While `budgeted` (incremental output reserve,
    /// or a downgrade draining) a replica's oldest recompute waiter keeps its
    /// demand, and a replica it closed takes no grant: `NoKvBudget` when a
    /// replica is open but none fits, `ReplicaClosed` when every one is
    /// closed.
    fn reserve_import_pages(
        &self,
        id: RequestId,
        tokens: usize,
        output: usize,
        budgeted: bool,
    ) -> Result<(), ImportRefusal> {
        let through = u32::try_from(tokens.saturating_add(output)).unwrap_or(u32::MAX);
        let replicas = self.replica_count();
        let mut closed = 0;
        for replica in 0..replicas {
            if budgeted && self.replica_closed_to(replica, Some(id)) {
                closed += 1;
                continue;
            }
            let r = u32::try_from(replica).expect("replica index");
            let mut demands = vec![self.unified.kv.demand_for(
                r,
                &KvDemandQuery::Admit {
                    through,
                    hit_pages: 0,
                    reserve: true,
                },
            )];
            if budgeted && let Some(waiting) = self.replica_waiter_demand(replica) {
                demands.push(waiting.clone());
            }
            if self.unified.kv.can_satisfy(r, &demands) {
                return Ok(());
            }
        }
        Err(if closed == replicas {
            ImportRefusal::ReplicaClosed
        } else if budgeted {
            ImportRefusal::NoKvBudget
        } else {
            ImportRefusal::NoKvPages
        })
    }

    /// Applies a downgrade the admin service asked for: from here on grants
    /// claim their whole output and requests drain priced at their cap. Rows
    /// and grants already priced incrementally keep that pricing, and grants
    /// still leave the waiters' demand until none remains.
    fn apply_output_reserve_downgrade(&mut self) {
        if !self.request_mgr.take_output_reserve_downgrade()
            || self.output_reserve == ImportOutputReserve::Full
        {
            return;
        }
        self.output_reserve = ImportOutputReserve::Full;
        self.output_reserve_draining = true;
        self.request_mgr.set_pricing_incremental_output(false);
        let startup_mode = self.config.disagg.startup_output_reserve().label();
        record_disagg_output_reserve_mode(false, startup_mode);
        info!(
            target: "engine::kv_reserve",
            startup_mode,
            "import output reserve downgraded to full; rows priced incrementally keep their pricing"
        );
    }

    /// Whether grants leave the recompute waiters' demand: under incremental
    /// output reserve, and after a downgrade until no grant or request priced
    /// incrementally remains. Then the drain ends for good and extend-OOM
    /// victims return to `full`'s order; only a grant asks, so the end is
    /// noticed at the next one.
    fn budgets_import_claims(&mut self) -> bool {
        if self.output_reserve == ImportOutputReserve::Incremental {
            return true;
        }
        if self.output_reserve_draining
            && !self
                .reservations
                .values()
                .any(|grant| grant.incremental_output)
            && !self.requests.any_incremental_output()
        {
            self.output_reserve_draining = false;
            self.incremental_victims = false;
            info!(
                target: "engine::kv_reserve",
                "import output reserve drained: no row priced incrementally remains"
            );
        }
        self.output_reserve_draining
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use engine_core::{
        Config, EngineError, KVCacheConfig, ModelParams, RequestId, SpecDecodeConfig,
        disagg::{DisaggConfig, DisaggRole, ImportRefusal},
    };
    use engine_kv::{UnifiedKvCache, pool::testing::TestSpec};
    use engine_telemetry::metrics::PendingImportPhase;
    use smallvec::smallvec;

    use super::{ExpiredReservation, Instant, Scheduler};
    use crate::{
        clock::Clock,
        scheduler::{ImportPhase, ImportState},
    };

    /// A decision clock the test moves by hand.
    #[derive(Debug)]
    struct ManualClock {
        start: Instant,
        offset: std::sync::Mutex<Duration>,
    }

    impl ManualClock {
        fn advance(&self, by: Duration) {
            *self.offset.lock().expect("clock lock") += by;
        }
    }

    impl Clock for ManualClock {
        fn now(&self) -> Instant {
            self.start + *self.offset.lock().expect("clock lock")
        }

        fn system_now(&self) -> std::time::SystemTime {
            std::time::SystemTime::now()
        }
    }

    fn import_scheduler(clock: &Arc<ManualClock>) -> Scheduler {
        let model = ModelParams {
            name: "test/llama".into(),
            kv_cache_configs: smallvec![KVCacheConfig {
                num_layers: 4,
                num_kv_heads: 2,
                head_dim: 64,
                ..Default::default()
            }],
            page_size: 16,
            vocab_size: 32_000,
            ..Default::default()
        };
        let config = Config {
            max_batch_size: 4,
            max_seq_len: 256,
            enable_prefix_caching: true,
            disagg: DisaggConfig {
                role: Some(DisaggRole::Import),
                ..DisaggConfig::default()
            },
            ..Config::default()
        };
        let kv: Arc<UnifiedKvCache> =
            Arc::new(UnifiedKvCache::for_scheduler_test(&config, &model, 64));
        Scheduler::new_with_clock(config, &model, kv, None, clock.clone())
    }

    fn manual_clock() -> Arc<ManualClock> {
        Arc::new(ManualClock {
            start: Instant::now(),
            offset: std::sync::Mutex::new(Duration::ZERO),
        })
    }

    const LEASE: Duration = Duration::from_secs(30);

    fn reserve(
        sched: &mut Scheduler,
        id: u64,
    ) -> Result<engine_core::disagg::ImportReservation, EngineError> {
        let mut reply = sched.request_mgr.reserve_kv_import(
            RequestId(id),
            (100..140).collect(),
            4,
            LEASE,
            None,
        );
        sched.drive_import_reservations();
        reply.try_recv().expect("answered")
    }

    fn reserve_and_release(sched: &mut Scheduler, id: u64) {
        let grant = reserve(sched, id).expect("granted");
        sched.request_mgr.release_kv_import(grant.token);
        sched.drive_import_reservations();
    }

    /// Prefill refusing every export releases every grant unused. Before
    /// proofs were bounded, the 100,001st reservation was refused `proof_cap`
    /// and every one after it, until the decoder restarted.
    #[test]
    fn released_grants_never_exhaust_reservations() {
        let clock = manual_clock();
        let mut sched = import_scheduler(&clock);
        for id in 0..=super::PROOF_BUDGET as u64 {
            reserve_and_release(&mut sched, id);
        }
        assert!(sched.expired_reservations.len() < super::PROOF_BUDGET);
    }

    /// At the budget the proofs that lapse first go, and the newest stay.
    #[test]
    fn a_full_ledger_drops_the_proofs_that_lapse_first() {
        let clock = manual_clock();
        let mut sched = import_scheduler(&clock);
        let seeded = super::PROOF_BUDGET as u64 - 1;
        for i in 0..seeded {
            sched.expired_reservations.insert(
                RequestId(1_000_000 + i),
                ExpiredReservation {
                    token: [0; 24],
                    prompt_digest: [0; 32],
                    max_new_tokens: 1,
                    retained_until: clock.now() + Duration::from_secs(1) + Duration::from_millis(i),
                },
            );
        }
        reserve_and_release(&mut sched, 1);
        let ledger = &sched.expired_reservations;
        assert_eq!(
            ledger.len(),
            super::PROOF_BUDGET - super::PROOF_BUDGET / 10 - 1
        );
        assert!(
            !ledger.contains_key(&RequestId(1_000_000)),
            "earliest dropped"
        );
        assert!(ledger.contains_key(&RequestId(1_000_000 + seeded - 1)));
        assert!(ledger.contains_key(&RequestId(1)), "the new proof stays");
    }

    /// A proof outlives its grant's deadline by the retention, so a late
    /// import inside it still learns its reservation expired.
    #[test]
    fn proofs_last_their_retention_and_no_longer() {
        let clock = manual_clock();
        let mut sched = import_scheduler(&clock);
        for id in 0..10 {
            reserve_and_release(&mut sched, id);
        }
        clock.advance(LEASE + super::PROOF_RETENTION.saturating_sub(Duration::from_secs(1)));
        sched.drive_import_reservations();
        assert_eq!(sched.expired_reservations.len(), 10, "inside the retention");
        clock.advance(Duration::from_secs(2));
        sched.drive_import_reservations();
        assert!(sched.expired_reservations.is_empty(), "past the retention");
    }

    /// Each pending import is in exactly one phase, and a consumed import not
    /// yet planned counts as queued without aging.
    #[test]
    fn pending_imports_are_tallied_once_in_their_phase() {
        let model = ModelParams {
            name: "test/llama".into(),
            kv_cache_configs: smallvec![KVCacheConfig {
                num_layers: 4,
                num_kv_heads: 2,
                head_dim: 64,
                ..Default::default()
            }],
            page_size: 16,
            vocab_size: 32_000,
            ..Default::default()
        };
        let config = Config {
            max_batch_size: 8,
            max_seq_len: 256,
            disagg: DisaggConfig {
                role: Some(DisaggRole::Import),
                ..DisaggConfig::default()
            },
            ..Config::default()
        };
        let kv: Arc<UnifiedKvCache> =
            Arc::new(UnifiedKvCache::for_scheduler_test(&config, &model, 64));
        let mut sched = Scheduler::new(config, &model, kv, None);
        let mut reply = sched.request_mgr.reserve_kv_import(
            RequestId(1),
            (100..140).collect(),
            4,
            Duration::from_secs(30),
            None,
        );
        sched.drive_import_reservations();
        reply.try_recv().expect("answered").expect("granted");

        let base = Instant::now();
        let import = |phase, tokens, secs| ImportState {
            phase,
            tokens,
            reused: 0,
            since: base + Duration::from_secs(secs),
            arrived: base,
            held_by: None,
        };
        sched.preclaimed_imports.insert(RequestId(2));
        sched.preclaimed_imports.insert(RequestId(3));
        sched
            .imports
            .insert(RequestId(3), import(ImportPhase::Planned, 30, 1));
        sched
            .imports
            .insert(RequestId(4), import(ImportPhase::Reading, 50, 2));
        sched
            .imports
            .insert(RequestId(5), import(ImportPhase::Reading, 70, 4));
        sched
            .imports
            .insert(RequestId(6), import(ImportPhase::Landed, 10, 3));

        let snap = sched.pending_import_snapshot(base + Duration::from_secs(10));
        let at = |phase: PendingImportPhase| {
            let i = phase.index();
            (snap.count[i], snap.tokens[i], snap.oldest[i].as_secs())
        };
        // The grant ages from its issue, a moment before `base`, so only its
        // count and tokens are exact.
        let grant = at(PendingImportPhase::Grant);
        assert_eq!((grant.0, grant.1), (1, 39));
        assert_eq!(at(PendingImportPhase::Queued), (2, 30, 9));
        assert_eq!(at(PendingImportPhase::Reading), (2, 120, 8));
        assert_eq!(at(PendingImportPhase::Landed), (1, 10, 7));
        let total: u64 = snap.count.iter().sum();
        assert_eq!(total, 6, "six imports, each in one phase");
    }

    /// A speculative import grant includes the draft loop's writes.
    #[test]
    fn a_speculative_grant_holds_the_draft_loops_writes() {
        let grant = |pool_pages| {
            let model = ModelParams {
                kv_cache_configs: smallvec![KVCacheConfig {
                    num_layers: 4,
                    num_kv_heads: 2,
                    head_dim: 64,
                    ..Default::default()
                }],
                page_size: 16,
                vocab_size: 32_000,
                ..Default::default()
            };
            let config = Config {
                max_batch_size: 4,
                max_seq_len: 80,
                spec: SpecDecodeConfig {
                    enabled: true,
                    k: 7,
                    ..SpecDecodeConfig::default()
                },
                disagg: DisaggConfig {
                    role: Some(DisaggRole::Import),
                    ..DisaggConfig::default()
                },
                ..Config::default()
            };
            let ts = TestSpec::new().full("kv", 1).max_seq_len(80).max_batch(4);
            let kv: Arc<UnifiedKvCache> = Arc::new(UnifiedKvCache::for_test(
                ts.spec(),
                ts.pool_bytes(pool_pages),
            ));
            let mut sched = Scheduler::new(config, &model, kv, None);
            sched.set_k_draft_reach_for_test();
            assert_eq!(sched.speculative_tail(), 2 * (7 + 1) + (7 - 1));
            let mut reply = sched.request_mgr.reserve_kv_import(
                RequestId(1),
                (100..140).collect(),
                4,
                Duration::from_secs(30),
                None,
            );
            sched.drive_import_reservations();
            reply.try_recv().expect("answered").err()
        };
        assert_eq!(
            grant(5),
            Some(EngineError::ImportCapacityExhausted(
                ImportRefusal::NoKvPages
            ))
        );
        assert_eq!(grant(6), None);
    }
}
