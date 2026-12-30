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
//! The detail export (`MACH_PHASE_METRICS=detail` in production) adds the
//! detail phases.

mod common;

use std::time::Duration;

use common::samples_by_label;
use engine_telemetry::phase::{self, Phase};

#[tokio::test]
async fn detail_phases_export_when_opted_in() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::builder()
        .phase_export(Some(engine_telemetry::metrics::PhaseExport::Detail))
        .install();
    let registry = telemetry.registry();

    phase::record(Phase::SchedConstruct, Duration::from_millis(70));
    phase::record(Phase::SchedGrammarMask, Duration::from_millis(20));

    let time = samples_by_label(registry, "max_phase_time_milliseconds_total", "phase");
    assert_eq!(time["sched.construct"], 70);
    assert_eq!(time["sched.construct.grammar_mask"], 20);

    let kinds = samples_by_label(registry, "max_phase_calls_total", "kind");
    assert_eq!(kinds["leaf"], 1);
    assert_eq!(kinds["detail"], 1);

    // 70 ms clears both thresholds, 20 ms only the 16.4 ms one.
    let slow = samples_by_label(registry, "max_phase_slow_calls_total", "over_ms");
    assert_eq!(slow["16.4"], 2);
    assert_eq!(slow["65.5"], 1);
}
