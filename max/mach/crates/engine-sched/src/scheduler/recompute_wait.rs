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
//! Bounded recompute waits under incremental output reserve on the unified
//! pool.
//!
//! A row a recompute preemption sent back to the prefill queue
//! (`Request::preempted_at`) waits to prefill `prompt + generated` again. When
//! the engine started in `incremental`, each replica's oldest such waiter has
//! its demand left by grants from its first tick, closes its replica to new
//! work after [`CLOSE_REPLICA_AFTER`], and fails at `--kv-recompute-wait-max-ms`.
//! An import that fell back to a local prefill has its demand left the same
//! way, but it neither closes its replica nor fails: it has delivered nothing.
//! A recompute waiter ranks ahead of it.

use std::time::{Duration, Instant};

use engine_core::{
    KvDemand, KvDemandQuery, RequestView, StreamError,
    disagg::{CLOSE_REPLICA_AFTER, ImportOutputReserve},
    request::RequestId,
};
use engine_telemetry::metrics::StreamTerminationReason;

use super::Scheduler;

/// A replica's oldest waiter this tick.
pub(super) struct ReplicaWaiter {
    id: RequestId,
    /// What the waiter is priced at, which grants on its replica leave.
    pub(super) demand: KvDemand,
    /// A recompute waiter that waited past [`CLOSE_REPLICA_AFTER`].
    closed: bool,
}

impl Scheduler {
    /// Fails each recompute waiter past `--kv-recompute-wait-max-ms` and
    /// records every replica's oldest remaining waiter for this tick's grants
    /// and admission, a recompute waiter ahead of any fallen-back import.
    /// Gated on the startup mode, so a runtime downgrade still bounds the
    /// waits of rows priced before it.
    pub(super) fn drive_recompute_waiters(&mut self) {
        self.replica_waiters.clear();
        if self.config.disagg.output_reserve != ImportOutputReserve::Incremental {
            return;
        }
        let waiting = self.requests.queued_waiters();
        if waiting.is_empty() {
            return;
        }
        // This tick's cancellations run after the drain; a row they end is
        // neither failed at its deadline nor left holding its replica.
        let cancelling = self.request_mgr.pending_cancellations();
        let now = self.clock.now();
        let degree = self.replica_count();
        let mut oldest: Vec<Option<(bool, Instant, RequestView)>> = vec![None; degree];
        for (view, since, stamped) in waiting {
            if cancelling.contains(&view.id) {
                continue;
            }
            let waited = now.saturating_duration_since(since);
            if stamped && waited >= self.config.disagg.recompute_wait_max {
                self.fail_recompute_waiter(view.id, waited);
                continue;
            }
            // A seated row between its chunks owns its pages: it is admitted.
            if self.unified_seated(view.id) {
                continue;
            }
            let replica = if degree == 1 {
                0
            } else if let Some(&replica) = self.dp_replicas.get(&view.id) {
                replica
            } else {
                continue;
            };
            if oldest[replica]
                .as_ref()
                .is_none_or(|(first, at, _)| (!stamped, since) < (!*first, *at))
            {
                oldest[replica] = Some((stamped, since, view));
            }
        }
        if oldest.iter().all(Option::is_none) {
            return;
        }
        self.replica_waiters = oldest
            .into_iter()
            .enumerate()
            .map(|(replica, waiter)| {
                waiter.map(|(stamped, since, view)| ReplicaWaiter {
                    id: view.id,
                    demand: self.waiter_demand(replica, &view),
                    closed: stamped && now.saturating_duration_since(since) >= CLOSE_REPLICA_AFTER,
                })
            })
            .collect();
    }

    /// What `view` is priced at on `replica`: its prompt, generated tokens and
    /// expected output, claimed whole with its decode reserve.
    fn waiter_demand(&self, replica: usize, view: &RequestView) -> KvDemand {
        let through = super::admission::priced_output_tokens(
            view,
            self.config.max_seq_len,
            self.config.disagg.output_budget_tokens,
        )
        .min(self.config.max_seq_len);
        self.unified.kv.demand_for(
            u32::try_from(replica).expect("replica index"),
            &KvDemandQuery::Admit {
                through: u32::try_from(through).unwrap_or(u32::MAX),
                hit_pages: 0,
                reserve: true,
            },
        )
    }

    /// Ends a waiter's stream at its recompute deadline through the
    /// queued-row terminal path.
    fn fail_recompute_waiter(&mut self, id: RequestId, waited: Duration) {
        let facts = self.row_facts(id);
        tracing::warn!(
            target: "engine::kv_preempt",
            request_id = id.0,
            reason = "kv_recompute_deadline",
            replica = facts.replica,
            victim_kind = facts.kind.label(),
            waited_ms = u64::try_from(waited.as_millis()).unwrap_or(u64::MAX),
            x_request_id = facts.x_request_id,
            "recompute waiter found no KV within --kv-recompute-wait-max-ms; failing it",
        );
        self.cancel_prefill_queued(
            id,
            StreamError::KvAdmissionExhausted,
            StreamTerminationReason::KvRecomputeDeadline,
        );
    }

    fn replica_waiter(&self, replica: usize) -> Option<&ReplicaWaiter> {
        self.replica_waiters.get(replica).and_then(Option::as_ref)
    }

    /// Whether `id` is `replica`'s oldest waiter this tick.
    pub(super) fn is_replica_waiter(&self, replica: usize, id: RequestId) -> bool {
        self.replica_waiter(replica)
            .is_some_and(|waiter| waiter.id == id)
    }

    /// The demand `replica`'s oldest waiter is priced at.
    pub(super) fn replica_waiter_demand(&self, replica: usize) -> Option<&KvDemand> {
        self.replica_waiter(replica).map(|waiter| &waiter.demand)
    }

    /// Whether `replica`'s oldest waiter closed it to new work. Only that
    /// waiter is still admitted there.
    pub(super) fn replica_closed_to(&self, replica: usize, id: Option<RequestId>) -> bool {
        self.replica_waiter(replica)
            .is_some_and(|waiter| waiter.closed && Some(waiter.id) != id)
    }

    /// Moves `id`'s recompute stamp `by` into the past, so a test reaches the
    /// replica closing and the deadline without waiting. `pub` only because
    /// tests in `tests/` use it. Panics if `id` is not a stamped
    /// prefill-queued row.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn backdate_recompute_wait_for_test(&mut self, id: RequestId, by: Duration) {
        assert_eq!(
            self.requests.backdate_recompute_stamps(Some(id), by).len(),
            1,
            "request is a stamped prefill-queued row",
        );
    }

    /// A stamp is set after the preempting caller released the row's KV and
    /// cleared by the row's next successful admission, so a stamped row holds
    /// no seat.
    pub(super) fn debug_assert_stamped_rows_hold_no_seat(&self) {
        if cfg!(debug_assertions) {
            for id in self.requests.stamped_prefill_queued() {
                debug_assert!(
                    !self.unified_seated(id),
                    "request {} awaits a recompute but holds a seat",
                    id.0,
                );
            }
        }
    }
}
