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
//! Host phase timers, scraped from a real registry, with
//! `MACH_PHASE_METRICS=1` (leaf phases only). `phase_metrics_test` covers the
//! default (off) and `phase_metrics_detail_test` the detail opt-in.
//!
//! Own binary with one test: the env var is read once, when the instruments
//! register, and the meter provider and the phase slots are
//! phase slots are process-global, so the series asserted here are exactly what
//! this test records.

mod common;

use std::time::Duration;

use common::{exposition, samples_by_label};
use engine_telemetry::{
    metrics::{BatchKind, record_batch_executed},
    phase::{self, Phase},
};

#[tokio::test]
async fn phase_timers_export_leaf_series_only_when_opted_in() {
    // SAFETY: set before any other thread reads the environment; the
    // instruments read it on first use below.
    unsafe { std::env::set_var("MACH_PHASE_METRICS", "1") };
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
    // The instruments register with the metrics registry on first use.
    record_batch_executed(BatchKind::Decode, 1.0, 0, 1);

    for _ in 0..3 {
        phase::record(Phase::SchedConstruct, Duration::from_millis(2));
    }
    phase::record(Phase::SchedConstruct, Duration::from_millis(70));
    // A detail phase: recorded, but not exported without `detail`.
    phase::record(Phase::SchedGrammarMask, Duration::from_millis(20));
    // Never timed: `record` drops it, so it must not appear.
    phase::record(Phase::EngineStep, Duration::from_millis(5));

    let time = samples_by_label(&registry, "max_phase_time_milliseconds_total", "phase");
    assert_eq!(time["sched.construct"], 76);
    assert_eq!(time.len(), 1, "only recorded leaf phases: {time:?}");

    let calls = samples_by_label(&registry, "max_phase_calls_total", "phase");
    assert_eq!(calls["sched.construct"], 4);
    assert_eq!(calls.len(), 1, "{calls:?}");

    let kinds = samples_by_label(&registry, "max_phase_calls_total", "kind");
    assert_eq!(kinds["leaf"], 4);
    assert!(!kinds.contains_key("detail"), "{kinds:?}");

    // 70 ms clears both thresholds, 2 ms neither.
    let slow = samples_by_label(&registry, "max_phase_slow_calls_total", "over_ms");
    assert_eq!(slow["16.4"], 1, "construct 70 ms only");
    assert_eq!(slow["65.5"], 1, "construct 70 ms only");

    let text = exposition(&registry);
    assert!(
        !text.contains("engine.step"),
        "Scope phases must not be exported"
    );
    assert!(
        !text.contains("grammar_mask"),
        "detail phases need MACH_PHASE_METRICS=detail: {text}"
    );
    assert!(
        !text.contains("max_ns"),
        "the since-start maximum is deliberately not exported"
    );
}
