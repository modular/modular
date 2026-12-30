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
//! With no phase export, the default when `MACH_PHASE_METRICS` is unset, the
//! phase timers export nothing.

mod common;

use std::time::Duration;

use common::exposition;
use engine_telemetry::{
    metrics::{BatchKind, record_batch_executed},
    phase::{self, Phase},
};

#[tokio::test]
async fn phase_timers_are_off_by_default() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry();
    record_batch_executed(BatchKind::Decode, 1.0, 0, 1);

    phase::record(Phase::SchedConstruct, Duration::from_millis(70));
    phase::record(Phase::SchedGrammarMask, Duration::from_millis(20));

    let text = exposition(registry);
    assert!(
        text.contains("max_batch_executed"),
        "the registry is live: {text}"
    );
    assert!(!text.contains("max_phase_"), "{text}");
}
