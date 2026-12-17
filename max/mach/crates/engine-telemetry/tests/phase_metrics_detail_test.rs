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
//! `MACH_PHASE_METRICS=detail` adds the detail phases to the export.
//!
//! Own binary with one test: the env var is read once, when the instruments
//! register, and the meter provider and phase slots are process-global.

mod common;

use std::time::Duration;

use common::samples_by_label;
use engine_telemetry::{
    metrics::{BatchKind, record_batch_executed},
    phase::{self, Phase},
};

#[tokio::test]
async fn detail_phases_export_when_opted_in() {
    // SAFETY: set before any other thread reads the environment; the
    // instruments read it on first use below.
    unsafe { std::env::set_var("MACH_PHASE_METRICS", "detail") };
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
    record_batch_executed(BatchKind::Decode, 1.0, 0, 1);

    phase::record(Phase::SchedConstruct, Duration::from_millis(70));
    phase::record(Phase::SchedGrammarMask, Duration::from_millis(20));

    let time = samples_by_label(&registry, "max_phase_time_milliseconds_total", "phase");
    assert_eq!(time["sched.construct"], 70);
    assert_eq!(time["sched.construct.grammar_mask"], 20);

    let kinds = samples_by_label(&registry, "max_phase_calls_total", "kind");
    assert_eq!(kinds["leaf"], 1);
    assert_eq!(kinds["detail"], 1);

    // 70 ms clears both thresholds, 20 ms only the 16.4 ms one.
    let slow = samples_by_label(&registry, "max_phase_slow_calls_total", "over_ms");
    assert_eq!(slow["16.4"], 2);
    assert_eq!(slow["65.5"], 1);
}
