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
//! Without `MACH_PHASE_METRICS` the phase timers export nothing.
//!
//! Own binary with one test: the env var is read once, when the instruments
//! register, and the meter provider and phase slots are process-global.

mod common;

use std::time::Duration;

use common::exposition;
use engine_telemetry::{
    metrics::{BatchKind, record_batch_executed},
    phase::{self, Phase},
};

#[tokio::test]
async fn phase_timers_are_off_by_default() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
    record_batch_executed(BatchKind::Decode, 1.0, 0, 1);

    phase::record(Phase::SchedConstruct, Duration::from_millis(70));
    phase::record(Phase::SchedGrammarMask, Duration::from_millis(20));

    let text = exposition(&registry);
    assert!(
        text.contains("max_batch_executed"),
        "the registry is live: {text}"
    );
    assert!(!text.contains("max_phase_"), "{text}");
}
