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
//! Output metrics export contract; the meter provider is process-global.

use std::collections::BTreeMap;

use engine_telemetry::{
    digest,
    metrics::{
        RequestFinishReason, record_request_finish, record_request_metrics,
        record_request_output_budget, set_model,
    },
    timing::RequestTracker,
};

mod common;

#[tokio::test]
async fn output_budgets_and_finish_reasons_export_without_sentinel_values() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
    set_model("output-metrics-test");

    record_request_output_budget(None, 131_072);
    record_request_output_budget(None, 32);
    for (requested, effective) in [(16, 16), (32, 32), (128, 32)] {
        record_request_output_budget(Some(requested), effective);
    }
    for (family, expected_sum) in [
        ("requested", 131_280),
        ("effective", 131_184),
        ("clamped", 96),
    ] {
        assert_eq!(
            common::histogram_count_and_sum(
                &registry,
                &format!("max_request_{family}_output_tokens")
            ),
            (5, expected_sum),
            "{family}"
        );
    }
    // Unlabeled apart from the exporter's scope labels: total every series.
    assert_eq!(
        common::samples_by_label(
            &registry,
            "max_request_max_new_tokens_clamped_count_total",
            "model"
        )
        .values()
        .sum::<u64>(),
        1
    );

    let cases = [
        (RequestFinishReason::Stop, "stop", 3),
        (RequestFinishReason::Length, "length", 7),
        (RequestFinishReason::Cancelled, "cancelled", 0),
        (RequestFinishReason::Error, "error", 2),
    ];
    for (reason, _, tokens) in cases {
        let tracker = RequestTracker::new();
        tracker.record_osl(tokens);
        tracker.finish_request();
        record_request_metrics(&tracker, reason);
        record_request_finish(reason, None);
    }
    let expected_tokens = BTreeMap::from([
        ("stop".into(), 3),
        ("length".into(), 7),
        ("cancelled".into(), 0),
        ("error".into(), 2),
    ]);
    for name in [
        "max_request_output_tokens_total",
        "max_request_output_sequence_length_sum",
    ] {
        assert_eq!(
            common::samples_by_label(&registry, name, "reason"),
            expected_tokens,
            "{name}"
        );
        assert!(common::exposition(&registry).lines().any(|line| {
            line.starts_with(&format!("{name}{{")) && line.contains("model=\"output-metrics-test\"")
        }));
    }
    let expected_counts = cases
        .map(|(_, label, _)| (label.to_string(), 1))
        .into_iter()
        .collect::<BTreeMap<_, _>>();
    for name in [
        "max_request_output_sequence_length_count",
        "max_request_finish_count_total",
    ] {
        assert_eq!(
            common::samples_by_label(&registry, name, "reason"),
            expected_counts,
            "{name}"
        );
    }
    let osl = digest::build(&registry)
        .serving
        .output_sequence_length
        .expect("OSL merges every finish reason");
    assert_eq!(osl.n, 4);
}
