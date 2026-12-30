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
//! Owns one provider/registry so startup zeros and the phased instrument can
//! be checked before any other test records a disconnect.

mod common;

use engine_telemetry::metrics::{
    ClientDisconnectPhase, record_client_disconnect_cancellations, register_series_at_zero,
};

#[tokio::test]
async fn disconnect_phases_start_at_zero_without_an_untagged_duplicate() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry();
    register_series_at_zero(1, 1, false);
    let phases = || {
        common::samples_by_label(
            registry,
            "max_request_client_disconnect_cancellations_total",
            "phase",
        )
    };
    assert_eq!(phases().len(), 2);
    assert_eq!(phases()["before_response"], 0);
    assert_eq!(phases()["during_response"], 0);
    assert!(!phases().contains_key(""));

    record_client_disconnect_cancellations(ClientDisconnectPhase::BeforeResponse);
    record_client_disconnect_cancellations(ClientDisconnectPhase::DuringResponse);
    record_client_disconnect_cancellations(ClientDisconnectPhase::DuringResponse);
    assert_eq!(phases()["before_response"], 1);
    assert_eq!(phases()["during_response"], 2);
    assert_eq!(phases().values().sum::<u64>(), 3);
}
