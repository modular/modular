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
//! Coordinator-owned leases over the pages of published pipeline exports.

use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use engine_telemetry::metrics::{
    ExportHoldOutcome, record_pipeline_export_hold, record_pipeline_export_retention,
};

use super::RequestState;

/// A published export that some stage may still hold.
pub(super) struct ExportHold {
    since: Instant,
    expiry: Instant,
    reads: Vec<Option<engine_disagg::connector::ReadProgress>>,
}

impl ExportHold {
    /// Tracks each stage separately because Decode can finish reading them in any order.
    pub(super) fn new(since: Instant, expiry: Instant, stages: usize) -> Self {
        Self {
            since,
            expiry,
            reads: vec![Some(engine_disagg::connector::ReadProgress::default()); stages],
        }
    }
}

/// Applies a transport notice to its lease and stage. Late or duplicate completions
/// cannot settle another stage's outstanding read.
pub(super) fn notice(
    requests: &mut BTreeMap<u64, RequestState>,
    stage: usize,
    devices: usize,
    message: &[u8],
) {
    use engine_disagg::notice::{DI_PREFIX, parse};
    let Some(n) = parse(DI_PREFIX, message) else {
        return;
    };
    let Some(request) = requests.get_mut(&n.lease) else {
        return;
    };
    let Some(hold) = &mut request.hold else {
        return;
    };
    if let Some(Some(reads)) = hold.reads.get_mut(stage)
        && reads.observe(n.kind, n.value, devices).is_some()
    {
        hold.reads[stage] = None;
    }
}

pub(super) fn release(requests: &mut BTreeMap<u64, RequestState>, bytes: &[u8]) {
    for request in requests.values_mut() {
        let Some(export) = &request.submission.export else {
            continue;
        };
        if bytes.len() == 24 {
            if export.reservation != bytes {
                continue;
            }
        } else if !matches!(export.result(),Some(Ok(handle)) if handle.as_ref()==bytes) {
            continue;
        }
        if let Some(hold) = &mut request.hold {
            hold.reads.clear();
        }
        break;
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Retention {
    pub(super) oldest: Duration,
    /// Per stage, the published exports it still holds.
    pub(super) stage_requests: Vec<u64>,
    /// Prompt tokens of the exports any stage still holds, each counted once.
    pub(super) tokens: u64,
}

pub(super) fn snapshot(
    requests: &BTreeMap<u64, RequestState>,
    stages: usize,
    now: Instant,
) -> Retention {
    let mut out = Retention {
        stage_requests: vec![0; stages],
        ..Retention::default()
    };
    for request in requests.values() {
        let Some(hold) = &request.hold else { continue };
        for (stage, held) in hold.reads.iter().enumerate() {
            out.stage_requests[stage] += u64::from(held.is_some());
        }
        out.tokens += request.submission.tokens.len() as u64;
        out.oldest = out.oldest.max(now.saturating_duration_since(hold.since));
    }
    out
}

/// Sets the retention gauges from the live requests.
pub(super) fn record(requests: &BTreeMap<u64, RequestState>, stages: usize, now: Instant) {
    let held = snapshot(requests, stages, now);
    record_pipeline_export_retention(held.oldest, &held.stage_requests, held.tokens);
}

/// Retires each published hold once all readers settle or the lease expires.
pub(super) fn settle(requests: &mut BTreeMap<u64, RequestState>, now: Instant) -> usize {
    let mut settled = 0;
    for request in requests.values_mut() {
        if let Some(hold) = &request.hold
            && now < hold.expiry
            && hold.reads.iter().any(Option::is_some)
        {
            continue;
        }
        if let Some(hold) = request.hold.take() {
            if hold.reads.iter().any(Option::is_some) {
                tracing::warn!(
                    request_id = request.submission.key,
                    "pipeline export expired with outstanding readers"
                );
            }
            let held = now.saturating_duration_since(hold.since);
            record_pipeline_export_hold(ExportHoldOutcome::Published, held);
            settled += 1;
        }
    }
    settled
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::prefill_timing_tests::request;

    fn published(at: Instant) -> RequestState {
        let mut request = request(at, None);
        request.hold = Some(ExportHold::new(at, at + Duration::from_secs(60), 8));
        request
    }

    #[test]
    fn a_partly_released_export_stays_held_until_its_last_stage_releases() {
        let t0 = Instant::now();
        let mut requests = BTreeMap::new();
        requests.insert(1, published(t0));
        requests.insert(2, published(t0 + Duration::from_secs(2)));
        let now = t0 + Duration::from_secs(10);

        notice(&mut requests, 0, 1, b"mach-di/1 read 1 0");
        let held = snapshot(&requests, 8, now);
        assert_eq!(held.stage_requests, vec![1, 2, 2, 2, 2, 2, 2, 2]);
        assert_eq!(held.oldest, Duration::from_secs(10));
        assert_eq!(held.tokens, 4, "two held requests of two prompt tokens");
        assert_eq!(
            settle(&mut requests, now),
            0,
            "stages 1-7 still hold request 1"
        );

        for stage in 0..8 {
            notice(&mut requests, stage, 1, b"mach-di/1 drop 1 0");
        }
        assert_eq!(settle(&mut requests, now), 1);
        assert_eq!(settle(&mut requests, now), 0, "recorded once");
        let held = snapshot(&requests, 8, now);
        assert_eq!(held.stage_requests, vec![1; 8]);
        assert_eq!(held.oldest, Duration::from_secs(8));
        assert_eq!(held.tokens, 2);

        for stage in 0..8 {
            notice(&mut requests, stage, 1, b"mach-di/1 drop 2 0");
        }
        assert_eq!(settle(&mut requests, now), 1);
        assert_eq!(
            snapshot(&requests, 8, now),
            Retention {
                stage_requests: vec![0; 8],
                ..Retention::default()
            }
        );
    }

    #[test]
    fn a_missing_stage_holds_until_expiry_even_after_duplicate_notices() {
        let now = Instant::now();
        let mut requests = BTreeMap::from([(1, published(now))]);
        for stage in 0..7 {
            for _ in 0..2 {
                notice(&mut requests, stage, 1, b"mach-di/1 read 1 0");
            }
        }
        notice(&mut requests, 7, 1, b"mach-di/1 drop 2 0");
        notice(&mut requests, 7, 1, b"mach-di/1 renew 1 90000");
        assert_eq!(
            snapshot(&requests, 8, now).stage_requests,
            vec![0, 0, 0, 0, 0, 0, 0, 1]
        );
        assert_eq!(settle(&mut requests, now + Duration::from_secs(59)), 0);
        assert_eq!(settle(&mut requests, now + Duration::from_secs(60)), 1);
        notice(&mut requests, 7, 1, b"mach-di/1 drop 1 0");
        assert_eq!(settle(&mut requests, now + Duration::from_secs(61)), 0);
    }

    #[test]
    fn only_the_matching_unsent_handle_or_reservation_releases_pages() {
        let now = Instant::now();
        let mut req = request(now, None);
        let mut export = engine_core::disagg::KvExport::new(None);
        export.reservation = vec![7; 24];
        req.submission.export = Some(std::sync::Arc::new(export));
        let mut requests = BTreeMap::from([(1, req)]);
        let req = requests.get_mut(&1).unwrap();
        req.submission
            .export
            .as_ref()
            .unwrap()
            .publish(Ok(std::sync::Arc::from([3; 32])));
        req.done = true;
        req.hold = Some(ExportHold::new(now, now + Duration::from_secs(60), 2));
        for wrong in [&[8; 24][..], &[4; 32][..]] {
            release(&mut requests, wrong);
            assert_eq!(settle(&mut requests, now), 0);
        }
        release(&mut requests, &[7; 24]);
        assert_eq!(settle(&mut requests, now), 1);
        release(&mut requests, &[3; 32]);
        assert_eq!(settle(&mut requests, now), 0);
    }

    #[test]
    fn gather_needs_cover_and_all_reads_in_either_order() {
        let now = Instant::now();
        let mut requests = BTreeMap::from([(1, published(now))]);
        for stage in 0..8 {
            if stage % 2 == 0 {
                notice(&mut requests, stage, 1, b"mach-di/1 cover 1 2");
            }
            notice(&mut requests, stage, 1, b"mach-di/1 read 1 64");
            assert_eq!(settle(&mut requests, now), 0);
            notice(&mut requests, stage, 1, b"mach-di/1 read 1 64");
            if stage % 2 == 1 {
                assert_eq!(settle(&mut requests, now), 0);
                notice(&mut requests, stage, 1, b"mach-di/1 cover 1 2");
            }
        }
        assert_eq!(settle(&mut requests, now), 1);
    }
}
