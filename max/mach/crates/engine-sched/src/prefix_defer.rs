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
//! Prefix-aware prefill deferral: hold a fresh request back while a request
//! with the same long prompt prefix is still computing it.
//!
//! The prefix cache is consulted once, at claim, and sees only pages a retired
//! forward has already committed. Requests that arrive together with a shared
//! prefix and are all admitted in the same step therefore each miss and each
//! recompute it. Deferring all but the first lets the leader commit the shared
//! pages chunk by chunk; the deferred requests then claim after the commit and
//! hit.

use engine_core::{RequestId, RequestView, SchedulingState};
use engine_telemetry::metrics::PrefixDeferReason;
use smallvec::SmallVec;

/// One fresh request held back this step.
#[derive(Clone, Copy, Debug)]
pub struct Deferral {
    pub id: RequestId,
    pub reason: PrefixDeferReason,
}

/// Fraction of a candidate's remaining prefill the shared prefix must cover,
/// besides one prefill chunk, before the candidate is held back.
const MIN_FRACTION: f32 = 0.5;

/// Pages of `view`'s prompt the cache can ever hold: complete pages, minus the
/// prompt's last page, which `step` never commits.
fn committable_pages(view: &RequestView, page_size: usize) -> usize {
    let keys = view.prefix_keys.as_deref().map_or(0, <[_]>::len);
    keys.min(
        view.prompt_token_count
            .div_ceil(page_size)
            .saturating_sub(1),
    )
}

fn shared_leading_pages(a: &RequestView, b: &RequestView) -> usize {
    match (&a.prefix_keys, &b.prefix_keys) {
        (Some(a), Some(b)) => a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count(),
        _ => 0,
    }
}

/// Fresh requests to hold back this step, oldest first.
///
/// A candidate is held back while some leader shares at least
/// `max(chunk_tokens, MIN_FRACTION * its remaining prefill)` leading tokens
/// with it and the cache does not yet hold all of them
/// ([`RequestView::resident_prefix_pages`]). Leaders are the in-flight
/// prefills, the queued continuations, and the earlier candidates kept this
/// step. Each is ahead of the candidate in FIFO order or already running, so
/// two requests can never hold each other back, and the hold ends as soon as
/// the leader's commits cover the shared run. A cancelled leader, or one that
/// has finished prefill, is not in any of those sets and releases the
/// candidate; so does a prefix that is resident for another reason, which
/// also keeps the followers of a kept candidate from queueing behind it.
///
/// `admissible` is the policy's own admission gate: a candidate it would not
/// admit anyway is neither deferred nor a leader, so the plan never counts a
/// request the step will not run.
pub fn plan(
    state: &SchedulingState,
    chunk_tokens: usize,
    mut admissible: impl FnMut(&RequestView) -> bool,
) -> SmallVec<[Deferral; 8]> {
    let mut deferrals = SmallVec::new();
    let page_size = state.kv_page_size;
    if page_size == 0 {
        return deferrals;
    }
    let live = |view: &&RequestView| !view.cancelled && view.prefix_keys.is_some();
    let in_flight = || state.in_flight_prefills.iter().filter(live);
    let queued = || {
        state
            .prefill_queue
            .iter()
            .filter(live)
            .filter(|view| view.has_started_prefill && !view.recompute)
    };
    // TODO(Mach): Index leaders by page key if large prefill queues make
    // pairwise prefix comparisons a scheduling bottleneck.
    let mut kept_fresh: SmallVec<[&RequestView; 8]> = SmallVec::new();

    for view in &state.prefill_queue {
        if view.cancelled
            || view.recompute
            || view.has_started_prefill
            || view.prefix_keys.as_deref().is_none_or(<[_]>::is_empty)
            || !admissible(view)
        {
            continue;
        }
        let threshold = {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let fraction = (MIN_FRACTION * view.remaining_prefill_tokens as f32).ceil() as usize;
            chunk_tokens.max(fraction)
        };
        let own = committable_pages(view, page_size);
        let holds = |leader: &&RequestView| {
            let shared = shared_leading_pages(view, leader)
                .min(own)
                .min(committable_pages(leader, page_size));
            shared > 0 && shared * page_size >= threshold && view.resident_prefix_pages < shared
        };
        let reason = if in_flight().any(|l| holds(&l)) {
            Some(PrefixDeferReason::InFlightLeader)
        } else if queued().any(|l| holds(&l)) {
            Some(PrefixDeferReason::QueuedLeader)
        } else if kept_fresh.iter().any(holds) {
            Some(PrefixDeferReason::SameStepLeader)
        } else {
            None
        };
        match reason {
            Some(reason) => deferrals.push(Deferral {
                id: view.id,
                reason,
            }),
            None => kept_fresh.push(view),
        }
    }
    deferrals
}
