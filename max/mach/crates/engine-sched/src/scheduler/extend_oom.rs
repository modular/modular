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
//! Extend-OOM signals on the unified pool (main's #104110, "change P").
//!
//! Change P's behavior is the unified pool's by construction: each DP replica
//! has its own `pool::Engine`, so a victim is always on the extender's replica
//! (`youngest_non_head(replica)`); a released or preempted row's pages free at
//! once unless an unretired step stamped the row, and otherwise stay with a
//! `KvLease` until that step retires (`unified_hold_lease`); and a row that
//! cannot grow while such leases are outstanding is held out of the batch
//! instead of taking another victim (`unified_handle_oom`). What this module
//! adds is main's telemetry and log fields for those decisions.

use std::time::Instant;

use engine_core::request::{Request, RequestId};
use engine_telemetry::metrics::{RecomputeWaitOutcome, VictimKind, record_recompute_wait};

use super::Scheduler;

/// What an `engine::kv_preempt` line and `victim_kind` say about a row,
/// read before its preemption bumps `kv_preemptions`.
pub(super) struct RowFacts {
    pub(super) kind: VictimKind,
    pub(super) replica: usize,
    pub(super) x_request_id: String,
    /// Tokens a recompute re-prefills: prompt plus generated.
    pub(super) context_tokens: usize,
}

/// Ends a recompute wait: the row a preemption stamped left the prefill
/// queue with `outcome`.
pub(super) fn end_recompute_wait(stamp: Option<Instant>, outcome: RecomputeWaitOutcome) {
    if let Some(at) = stamp {
        record_recompute_wait(outcome, at.elapsed());
    }
}

impl Scheduler {
    /// End `id`'s recompute wait, if a preemption stamped it, with `outcome`.
    pub(super) fn end_recompute_wait_of(&mut self, id: RequestId, outcome: RecomputeWaitOutcome) {
        let stamp = self
            .requests
            .get_seated_or_queued_mut(id)
            .and_then(|req| req.preempted_at.take());
        end_recompute_wait(stamp, outcome);
    }

    /// The facts of row `id` an extend-OOM decision reports.
    pub(super) fn row_facts(&self, id: RequestId) -> RowFacts {
        let read = |req: &Request| {
            let kind = if req.kv_preemptions > 0 {
                VictimKind::Recompute
            } else if req.kv_import().is_some() {
                VictimKind::Import
            } else {
                VictimKind::Local
            };
            let x_request_id = req
                .tracker
                .as_ref()
                .and_then(|t| t.client_request_id().map(str::to_string))
                .unwrap_or_default();
            (
                kind,
                x_request_id,
                req.prompt_tokens.len() + req.generated_tokens.len(),
            )
        };
        let (kind, x_request_id, context_tokens) = self
            .requests
            .get_seated_or_queued(id)
            .map_or((VictimKind::Local, String::new(), 0), read);
        RowFacts {
            kind,
            replica: self.dp_replicas.get(&id).copied().unwrap_or(0),
            x_request_id,
            context_tokens,
        }
    }
}
