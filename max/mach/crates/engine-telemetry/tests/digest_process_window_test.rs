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
//! The digest's window is the process lifetime, asserted through `build`.

use std::time::Duration;

use engine_telemetry::{
    digest,
    metrics::{BatchKind, record_batch_executed},
    phase::{Phase, record},
};

/// Idle that accrues after the last executed batch has to reach the verdict.
///
/// A window bounded by the first and last executed batch cannot carry it: the
/// window closes at that last batch, so a server that served a burst and then
/// went quiet keeps reporting the burst. Only `build` can show this — the span
/// the shares are taken over is chosen there, not in `classify` — and only
/// after real batches have executed, because that is what a load window needs
/// in order to exist and be wrong.
// Async for the idle wait after the last batch.
#[tokio::test]
async fn idle_after_the_last_batch_reaches_the_verdict() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry();

    // A device-bound burst: phases as the executor's guards would record them,
    // each paired with the batch completion that follows it.
    for _ in 0..20 {
        record(Phase::ExecGpuWait, Duration::from_micros(900));
        record(Phase::ExecLaunch, Duration::from_micros(60));
        record(Phase::ExecBuildInputs, Duration::from_micros(40));
        record_batch_executed(BatchKind::Decode, 1.0, 0, 16);
    }

    let burst = digest::build(registry);
    assert_eq!(
        burst.time_accounting.bound,
        Some(digest::schema::Bound::Gpu),
        "90% of the accounted total was device wait: {}",
        burst.time_accounting.bound_rationale.unwrap_or_default()
    );

    // The requests stop and the loop parks. No batch follows, so this idle sits
    // entirely outside the span the executed batches span.
    record(Phase::SchedIdle, Duration::from_millis(60));
    tokio::time::sleep(Duration::from_millis(70)).await;

    let quiet = digest::build(registry);
    assert!(
        quiet.window.since_process_start,
        "the digest covers the process, and must say which window it covers"
    );
    assert_eq!(
        quiet.time_accounting.bound,
        Some(digest::schema::Bound::IdleStarved),
        "a parked engine is starved, not still device-bound: {}",
        quiet
            .time_accounting
            .bound_rationale
            .clone()
            .unwrap_or_default()
    );

    let idle = quiet
        .time_accounting
        .host_phases
        .iter()
        .find(|p| p.phase == "sched.idle")
        .expect("the idle has to appear as a row, not only in the verdict");
    assert!(
        idle.total_ms >= 60.0,
        "the row must carry the time that accrued after the last batch, got {} ms",
        idle.total_ms
    );
    assert!(
        quiet.window.wall_ms > burst.window.wall_ms,
        "the window keeps growing with the process rather than freezing at a batch"
    );
}
