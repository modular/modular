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
//! What the pipeline coordinator holds for published exports, across every
//! stage. The coordinator learns each stage's releases from its own poll
//! replies, so none of this needs a stage to export metrics.

use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use engine_telemetry::metrics::{
    ExportHoldOutcome, record_pipeline_export_hold, record_pipeline_export_retention,
};

use super::{RequestKey, RequestState};

/// A published export that some stage may still hold.
pub(super) struct ExportHold {
    pub(super) since: Instant,
    pub(super) outcome: ExportHoldOutcome,
}

/// The stages are minting the request's export. Each holds it from its mint
/// on, and one that settles at mint (the simulated export sink) can report
/// the release before the joined handle exists.
pub(super) fn mint(request: &mut RequestState) {
    request.held_stages.fill(true);
}

/// A joined handle is available: every stage may now be asked to read or
/// release the export. `abandoned` when its request is already gone. A stage
/// that released the export while it was minting stays released.
pub(super) fn begin(request: &mut RequestState, abandoned: bool, now: Instant) {
    request.hold = Some(ExportHold {
        since: now,
        outcome: if abandoned {
            ExportHoldOutcome::Abandoned
        } else {
            ExportHoldOutcome::Published
        },
    });
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Retention {
    /// Exports the stages are minting: no joined handle yet.
    pub(super) minting: u64,
    pub(super) oldest: Duration,
    /// Per stage, the published exports it still holds.
    pub(super) stage_requests: Vec<u64>,
    /// Prompt tokens of the exports any stage still holds, each counted once.
    pub(super) tokens: u64,
}

pub(super) fn snapshot(
    requests: &BTreeMap<RequestKey, RequestState>,
    stages: usize,
    now: Instant,
) -> Retention {
    let mut out = Retention {
        stage_requests: vec![0; stages],
        ..Retention::default()
    };
    for request in requests.values() {
        out.minting += u64::from(request.exporting);
        let Some(hold) = &request.hold else { continue };
        if !request.held_stages.contains(&true) {
            continue;
        }
        for (stage, held) in request.held_stages.iter().enumerate() {
            out.stage_requests[stage] += u64::from(*held);
        }
        out.tokens += request.submission.tokens.len() as u64;
        out.oldest = out.oldest.max(now.saturating_duration_since(hold.since));
    }
    out
}

/// Sets the retention gauges from the live requests.
pub(super) fn record(requests: &BTreeMap<RequestKey, RequestState>, stages: usize, now: Instant) {
    let held = snapshot(requests, stages, now);
    record_pipeline_export_retention(held.minting, held.oldest, &held.stage_requests, held.tokens);
}

/// Records each export whose last stage has released it, once, and returns
/// what it recorded.
pub(super) fn settle(
    requests: &mut BTreeMap<RequestKey, RequestState>,
    now: Instant,
) -> Vec<(ExportHoldOutcome, Duration)> {
    let mut settled = Vec::new();
    for request in requests.values_mut() {
        if request.held_stages.contains(&true) {
            continue;
        }
        if let Some(hold) = request.hold.take() {
            let held = now.saturating_duration_since(hold.since);
            record_pipeline_export_hold(hold.outcome, held);
            settled.push((hold.outcome, held));
        }
    }
    settled
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::prefill_timing_tests::request;

    fn published(at: Instant, outcome: ExportHoldOutcome) -> RequestState {
        let mut request = request(at, None);
        mint(&mut request);
        begin(&mut request, outcome == ExportHoldOutcome::Abandoned, at);
        request
    }

    fn key(id: u64) -> RequestKey {
        RequestKey { id, generation: 1 }
    }

    #[test]
    fn a_partly_released_export_stays_held_until_its_last_stage_releases() {
        let t0 = Instant::now();
        let mut requests = BTreeMap::new();
        requests.insert(key(1), published(t0, ExportHoldOutcome::Published));
        requests.insert(
            key(2),
            published(t0 + Duration::from_secs(2), ExportHoldOutcome::Abandoned),
        );
        let now = t0 + Duration::from_secs(10);

        requests.get_mut(&key(1)).unwrap().held_stages[0] = false;
        let held = snapshot(&requests, 8, now);
        assert_eq!(held.stage_requests, vec![1, 2, 2, 2, 2, 2, 2, 2]);
        assert_eq!(held.oldest, Duration::from_secs(10));
        assert_eq!(held.tokens, 4, "two held requests of two prompt tokens");
        assert!(
            settle(&mut requests, now).is_empty(),
            "stages 1-7 still hold request 1"
        );

        requests.get_mut(&key(1)).unwrap().held_stages.fill(false);
        assert_eq!(
            settle(&mut requests, now),
            vec![(ExportHoldOutcome::Published, Duration::from_secs(10))]
        );
        assert!(settle(&mut requests, now).is_empty(), "recorded once");
        let held = snapshot(&requests, 8, now);
        assert_eq!(held.stage_requests, vec![1; 8]);
        assert_eq!(held.oldest, Duration::from_secs(8));
        assert_eq!(held.tokens, 2);

        requests.get_mut(&key(2)).unwrap().held_stages.fill(false);
        assert_eq!(
            settle(&mut requests, now),
            vec![(ExportHoldOutcome::Abandoned, Duration::from_secs(8))]
        );
        assert_eq!(
            snapshot(&requests, 8, now),
            Retention {
                stage_requests: vec![0; 8],
                ..Retention::default()
            }
        );
    }

    #[test]
    fn minting_exports_are_not_held_exports() {
        let now = Instant::now();
        let mut minting = request(now, None);
        minting.exporting = true;
        mint(&mut minting);
        let mut requests = BTreeMap::new();
        requests.insert(key(1), minting);
        let held = snapshot(&requests, 8, now);
        assert_eq!(held.minting, 1);
        assert_eq!(held.stage_requests, vec![0; 8]);
        assert_eq!(held.tokens, 0);
    }

    #[test]
    fn a_release_reported_while_minting_survives_the_hold() {
        let t0 = Instant::now();
        let mut minted = request(t0, None);
        mint(&mut minted);
        // A sink settles at mint: stage 3's poll reports the release before
        // the coordinator has joined the handle.
        minted.held_stages[3] = false;
        begin(&mut minted, false, t0);
        let mut requests = BTreeMap::from([(key(1), minted)]);
        let now = t0 + Duration::from_secs(1);
        assert_eq!(snapshot(&requests, 8, now).stage_requests, {
            let mut held = vec![1; 8];
            held[3] = 0;
            held
        });
        for stage in (0..8).filter(|&stage| stage != 3) {
            requests.get_mut(&key(1)).unwrap().held_stages[stage] = false;
        }
        assert_eq!(
            settle(&mut requests, now),
            vec![(ExportHoldOutcome::Published, Duration::from_secs(1))],
            "the hold ends once the stages that released after it began do"
        );
    }
}
