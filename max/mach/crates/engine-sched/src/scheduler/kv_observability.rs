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
//! Why a decoder holds, refuses or stalls, per data-parallel replica: the
//! per-replica page gauges, the gates that kept queued rows out of a tick, and
//! what prefill-only steps stalled decode for (main's #104109, over the
//! unified pool). Telemetry only: no scheduling decision reads any of it.
//!
//! The `class` label of the page gauges is a unified-pool leaf index.

use std::{
    sync::{Mutex, PoisonError},
    time::{Duration, Instant},
};

use engine_core::{KvSparseStats, disagg::DisaggRole, request::RequestId};
use engine_telemetry::metrics::{
    AdmissionHeldReason, DecodeStallCause, KvSparseSample, PendingImportPhase, ReplicaPageGauge,
    record_admission_held, record_decode_stall_step, record_disagg_live_reservations,
    record_disagg_pending_imports, record_disagg_reserved_import_seats,
    record_disagg_unconsumed_grants, record_hisparse, record_replica_kv_pages,
};
use hashbrown::{HashMap, HashSet};

use super::{ImportPhase, Scheduler};

/// Queued rows one tick kept out of admission, per replica, indexed by
/// [`AdmissionHeldReason::index`].
pub(super) type HeldRows = Vec<[u64; AdmissionHeldReason::ALL.len()]>;

/// `reserved_unwritten_pages` scans every seated request's pages under the
/// manager lock, so it refreshes at most this often rather than every tick.
const UNWRITTEN_REFRESH: Duration = Duration::from_secs(1);

/// How often a refusal of one kind may log. A waiting orchestrator re-asks a
/// full decoder several times a second per request, and the counter already
/// counts every refusal.
const REFUSAL_LOG_INTERVAL: Duration = Duration::from_secs(1);

/// Lets one log line per key through each [`REFUSAL_LOG_INTERVAL`] and counts
/// the lines it held back since.
#[derive(Debug, Default)]
pub(crate) struct LogThrottle(Mutex<HashMap<&'static str, (Instant, u64)>>);

impl LogThrottle {
    /// `Some(suppressed)` when a line for `key` may be written at `now`,
    /// carrying how many it held back since the last one.
    pub(crate) fn admit(&self, key: &'static str, now: Instant) -> Option<u64> {
        let mut last = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        match last.get_mut(key) {
            Some((at, suppressed)) if now.saturating_duration_since(*at) < REFUSAL_LOG_INTERVAL => {
                *suppressed += 1;
                None
            }
            Some((at, suppressed)) => {
                *at = now;
                Some(std::mem::take(suppressed))
            }
            None => {
                last.insert(key, (now, 0));
                Some(0)
            }
        }
    }
}

/// Pending imports tallied by [`PendingImportPhase::index`].
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct PendingImports {
    pub(super) count: [u64; PendingImportPhase::ALL.len()],
    pub(super) tokens: [u64; PendingImportPhase::ALL.len()],
    pub(super) oldest: [Duration; PendingImportPhase::ALL.len()],
}

impl PendingImports {
    fn add(&mut self, phase: PendingImportPhase, prompt: usize, age: Option<Duration>) {
        let i = phase.index();
        self.count[i] += 1;
        self.tokens[i] += prompt as u64;
        if let Some(age) = age {
            self.oldest[i] = self.oldest[i].max(age);
        }
    }
}

/// The value each gauge last reported, so a tick records only what changed.
#[derive(Default)]
pub(super) struct KvGauges {
    pub(super) held: HeldRows,
    live_reservations: Vec<u64>,
    /// Whether the unconsumed-grant gauges last reported a nonzero count, so
    /// an idle engine records the reset to zero once, not every tick.
    grants_reported: bool,
    /// Whether each [`PendingImportPhase`] last reported a nonzero count.
    pending_reported: [bool; PendingImportPhase::ALL.len()],
    reserved_seats: Option<u64>,
    /// `[gauge][replica][leaf]`, indexed by [`ReplicaPageGauge::index`].
    pub(super) pages: [Vec<Vec<u64>>; ReplicaPageGauge::ALL.len()],
    /// Per replica, the sparse-offload sample last reported: its gauges, and
    /// the reclaim counters the next sample takes deltas from.
    hisparse: Vec<KvSparseStats>,
    unwritten_at: Option<Instant>,
    /// Every stall step counted. Unit tests read it: the process registry
    /// binds to the no-op meter before any of them could install one.
    #[cfg(test)]
    pub(super) stall_steps: Vec<(DecodeStallCause, bool)>,
}

impl KvGauges {
    fn update_pages(&mut self, gauge: ReplicaPageGauge, next: Vec<Vec<u64>>) {
        let last = &self.pages[gauge.index()];
        for (replica, leaves) in next.iter().enumerate() {
            for (leaf, &pages) in leaves.iter().enumerate() {
                if last.get(replica).and_then(|l| l.get(leaf)) != Some(&pages) {
                    record_replica_kv_pages(gauge, replica, leaf, pages);
                }
            }
        }
        self.pages[gauge.index()] = next;
    }
}

impl Scheduler {
    pub(super) fn replica_count(&self) -> usize {
        self.unified.replicas
    }

    /// Empty tallies for [`Scheduler::record_admission_held`].
    pub(super) fn held_rows(&self) -> HeldRows {
        vec![[0; AdmissionHeldReason::ALL.len()]; self.replica_count()]
    }

    /// Sets `max.scheduler.admission_held` from this tick's tallies.
    pub(super) fn record_admission_held(&mut self, held: HeldRows) {
        for (replica, counts) in held.iter().enumerate() {
            let last = self.kv_gauges.held.get(replica);
            for reason in AdmissionHeldReason::ALL {
                let rows = counts[reason.index()];
                if last.is_none_or(|last| last[reason.index()] != rows) {
                    record_admission_held(reason, replica, rows);
                }
            }
        }
        self.kv_gauges.held = held;
    }

    /// Each pending import's phase tallied: count, prompt tokens, oldest age.
    /// The phases are exclusive by construction: a consume removes the grant
    /// before the request enters `preclaimed_imports`, and the import table
    /// holds a request only once it is planned, so a consumed request not yet
    /// in the table is `queued` with no phase stamp to age by.
    pub(super) fn pending_import_snapshot(&self, now: Instant) -> PendingImports {
        let mut out = PendingImports::default();
        for grant in self.reservations.values() {
            out.add(
                PendingImportPhase::Grant,
                grant.tokens.len().saturating_sub(1),
                Some(now.saturating_duration_since(grant.created)),
            );
        }
        for id in &self.preclaimed_imports {
            if !self.imports.contains_key(id) {
                out.add(PendingImportPhase::Queued, 0, None);
            }
        }
        for state in self.imports.values() {
            let phase = match state.phase {
                ImportPhase::Planned => PendingImportPhase::Queued,
                ImportPhase::Reading => PendingImportPhase::Reading,
                ImportPhase::Landed => PendingImportPhase::Landed,
            };
            out.add(
                phase,
                state.tokens,
                Some(now.saturating_duration_since(state.since)),
            );
        }
        out
    }

    /// Sets the per-phase pending-import gauges and the seats imports hold.
    fn record_pending_imports(&mut self, now: Instant) {
        let snapshot = self.pending_import_snapshot(now);
        for phase in PendingImportPhase::ALL {
            let i = phase.index();
            let nonzero = snapshot.count[i] > 0;
            if nonzero || self.kv_gauges.pending_reported[i] {
                record_disagg_pending_imports(
                    phase,
                    snapshot.count[i],
                    snapshot.tokens[i],
                    snapshot.oldest[i],
                );
            }
            self.kv_gauges.pending_reported[i] = nonzero;
        }
        let seats = self.reserved_import_seats() as u64;
        if self.kv_gauges.reserved_seats != Some(seats) {
            record_disagg_reserved_import_seats(seats);
            self.kv_gauges.reserved_seats = Some(seats);
        }
    }

    /// Sets the live-reservation, used-page and headroom gauges, and the
    /// unwritten-page gauge when its refresh is due. Call after the running
    /// rows were noted, so the headroom sets their decode reserve aside.
    pub(super) fn record_replica_gauges(&mut self, now: Instant) {
        let replicas = self.replica_count();
        if self.config.disagg.role.is_some_and(DisaggRole::imports) {
            let mut live = vec![0u64; replicas];
            for id in self.reservations.keys() {
                live[self
                    .dp_replicas
                    .get(id)
                    .copied()
                    .unwrap_or(0)
                    .min(replicas - 1)] += 1;
            }
            for (replica, &n) in live.iter().enumerate() {
                if self.kv_gauges.live_reservations.get(replica) != Some(&n) {
                    record_disagg_live_reservations(replica, n);
                }
            }
            self.kv_gauges.live_reservations = live;
            let oldest = self
                .reservations
                .values()
                .map(|grant| now.saturating_duration_since(grant.created))
                .max();
            if oldest.is_some() || self.kv_gauges.grants_reported {
                record_disagg_unconsumed_grants(
                    self.reservations.len() as u64,
                    oldest.unwrap_or_default(),
                );
            }
            self.kv_gauges.grants_reported = oldest.is_some();
            self.record_pending_imports(now);
        }
        let unwritten = self
            .kv_gauges
            .unwritten_at
            .is_none_or(|at| now.duration_since(at) >= UNWRITTEN_REFRESH);
        if unwritten {
            self.kv_gauges.unwritten_at = Some(now);
        }
        if self.kv_gauges.hisparse.len() < replicas {
            self.kv_gauges
                .hisparse
                .resize(replicas, KvSparseStats::default());
        }
        let mut used = Vec::with_capacity(replicas);
        let mut headroom = Vec::with_capacity(replicas);
        let mut unwritten_pages = Vec::with_capacity(replicas);
        for replica in 0..replicas {
            let r = u32::try_from(replica).expect("replica index");
            let decoding = self.unified_reserve_queries(r);
            let pages = self.unified.kv.replica_pages(r, &decoding, unwritten);
            used.push(pages.used);
            headroom.push(pages.headroom);
            if let Some(p) = pages.unwritten {
                unwritten_pages.push(p);
            }
            // Sparse offload (Hybrid HiSparse): the mirror and hot regions as
            // gauges, the reclaims as counter deltas, at this tick's sampling
            // point like the pool's own `max.kv.*` series.
            let sparse = self.unified.kv.sparse_stats(r);
            let last = self.kv_gauges.hisparse[replica];
            if sparse != last {
                record_hisparse(
                    replica,
                    &KvSparseSample {
                        host_pages_in_use: sparse.host_pages_in_use,
                        mirrored_pages: sparse.mirrored_pages,
                        hot_regions: sparse.hot_regions,
                        reclaim_calls: sparse.reclaim_calls.saturating_sub(last.reclaim_calls),
                        released_pages: sparse.released_pages.saturating_sub(last.released_pages),
                        mirror_bytes: sparse.mirror_bytes.saturating_sub(last.mirror_bytes),
                    },
                );
                self.kv_gauges.hisparse[replica] = sparse;
            }
        }
        self.kv_gauges.update_pages(ReplicaPageGauge::Used, used);
        self.kv_gauges
            .update_pages(ReplicaPageGauge::Budget, headroom);
        if unwritten {
            self.kv_gauges
                .update_pages(ReplicaPageGauge::ReservedUnwritten, unwritten_pages);
        }
    }

    /// Counts a prefill-only step that left decode rows waiting, under the
    /// highest-precedence [`DecodeStallCause`] among `prefill_ids` and whether
    /// they ran on two or more replicas.
    pub(super) fn record_decode_stall(&mut self, prefill_ids: &[RequestId]) {
        let serves_imports = self.config.disagg.role.is_some_and(DisaggRole::imports);
        let mut replicas = HashSet::new();
        let cause = prefill_ids
            .iter()
            .map(|id| {
                replicas.insert(self.dp_replicas.get(id).copied().unwrap_or(0));
                let (recompute, whole) = self.requests.get(*id).map_or((false, false), |req| {
                    (req.recompute, req.disaggregation.is_none())
                });
                if recompute {
                    DecodeStallCause::Recompute
                } else if (self.requests.state(*id)).is_some_and(|s| s.import_fallback_at.is_some())
                {
                    DecodeStallCause::ImportFallback
                } else if serves_imports && whole {
                    DecodeStallCause::ServedWhole
                } else {
                    DecodeStallCause::Other
                }
            })
            .min()
            .unwrap_or(DecodeStallCause::Other);
        let paired = replicas.len() > 1;
        #[cfg(test)]
        self.kv_gauges.stall_steps.push((cause, paired));
        record_decode_stall_step(cause, paired);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_throttle_logs_once_a_second_per_key_and_counts_the_rest() {
        let throttle = LogThrottle::default();
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        assert_eq!(throttle.admit("no_seat", at(0)), Some(0));
        assert_eq!(throttle.admit("no_seat", at(10)), None);
        assert_eq!(throttle.admit("no_seat", at(999)), None);
        assert_eq!(
            throttle.admit("no_kv_pages", at(500)),
            Some(0),
            "each key has its own window"
        );
        assert_eq!(throttle.admit("no_seat", at(1000)), Some(2));
        assert_eq!(throttle.admit("no_seat", at(1500)), None);
        assert_eq!(throttle.admit("no_seat", at(2000)), Some(1));
    }
}
