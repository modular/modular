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
//! Prefix-aware prefill admission telemetry, scraped from a real registry.
//!
//! Lives in its own integration binary for the same reason as
//! `external_restore_outcome_test.rs`: `install_meter_provider` is
//! process-global, so a second test here would read this one's samples.

use std::collections::BTreeMap;

use engine_telemetry::metrics::{
    PrefixDeferReason, record_prefix_defer, record_prefix_defer_claim,
};

mod common;

use common::{histogram, samples_by_label};

/// A deferral that cannot be attributed to its leader state, or a reuse that
/// cannot be tied to the wait that bought it, leaves the cluster run unable to
/// say whether the policy helped. Distinct multiplicities per reason, so two
/// swapped labels cannot pass.
#[tokio::test]
async fn deferrals_land_on_their_reason_and_claims_report_tokens_and_wait() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();

    for _ in 0..3 {
        record_prefix_defer(PrefixDeferReason::InFlightLeader);
    }
    for _ in 0..2 {
        record_prefix_defer(PrefixDeferReason::QueuedLeader);
    }
    record_prefix_defer(PrefixDeferReason::SameStepLeader);
    record_prefix_defer_claim(4096, 2);
    record_prefix_defer_claim(1024, 5);

    let deferrals = samples_by_label(&registry, "max_cache_prefix_defer_count_total", "reason");
    assert_eq!(
        deferrals,
        BTreeMap::from([
            ("in_flight_leader".to_string(), 3),
            ("queued_leader".to_string(), 2),
            ("same_step_leader".to_string(), 1),
        ]),
    );

    let saved = samples_by_label(
        &registry,
        "max_cache_prefix_defer_saved_tokens_total",
        "reason",
    );
    assert_eq!(saved.get("").copied(), Some(5120));

    let (count, sum, _) = histogram(&registry, "max_cache_prefix_defer_wait_steps");
    assert_eq!((count, sum), (2, 7));
}
