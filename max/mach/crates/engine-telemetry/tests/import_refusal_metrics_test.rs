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

use engine_telemetry::metrics::{
    record_disagg_import_expiry, record_disagg_import_refusal, set_model,
};

mod common;

/// `max/mach/docs/metrics-reference.md` documents these names and label values
/// for reading why a decoder turned imports into local prefills.
#[tokio::test]
async fn refusals_and_expiries_export_their_documented_names_and_labels() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry();
    set_model("import-refusal-test");
    record_disagg_import_refusal(Some(0), "can_admit_import");
    record_disagg_import_refusal(Some(0), "can_admit_import");
    record_disagg_import_refusal(Some(2), "admit_import_reserving");
    record_disagg_import_refusal(None, "head_of_line");
    record_disagg_import_expiry("head_of_line");
    record_disagg_import_expiry("head_of_line");
    record_disagg_import_expiry("can_admit_import");

    let name = "max_disagg_import_refusals_total";
    let by_check = common::samples_by_label(registry, name, "check");
    assert_eq!(by_check.get("can_admit_import"), Some(&2));
    assert_eq!(by_check.get("admit_import_reserving"), Some(&1));
    assert_eq!(by_check.get("head_of_line"), Some(&1));
    let by_replica = common::samples_by_label(registry, name, "replica");
    assert_eq!(by_replica.get("0"), Some(&2));
    assert_eq!(by_replica.get("2"), Some(&1));
    assert_eq!(by_replica.get("none"), Some(&1));

    let expiries = common::samples_by_label(registry, "max_disagg_import_expiries_total", "cause");
    assert_eq!(expiries.get("head_of_line"), Some(&2));
    assert_eq!(expiries.get("can_admit_import"), Some(&1));
}
