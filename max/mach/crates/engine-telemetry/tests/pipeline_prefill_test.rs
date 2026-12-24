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

use std::time::Duration;

use engine_telemetry::{
    metrics::{
        ExportHoldOutcome, RequestFinishReason, record_pipeline_export_hold,
        record_pipeline_export_retention, record_pipeline_prefill_ready, record_request_metrics,
        set_model,
    },
    timing::RequestTracker,
};

mod common;

#[tokio::test]
async fn readiness_exports_milliseconds_model_and_latency_buckets() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry();
    set_model("pipeline-prefill-test");
    record_pipeline_prefill_ready(Duration::from_secs(30), Some(Duration::from_secs(20)));
    record_pipeline_prefill_ready(Duration::from_mins(1), None);

    let ttft = "max_pipeline_prefill_ttft_milliseconds";
    let execution = "max_pipeline_prefill_execution_milliseconds";
    let (count, sum, buckets) = common::histogram(registry, ttft);
    assert_eq!((count, sum), (2, 90_000));
    let (count, sum, execution_buckets) = common::histogram(registry, execution);
    assert_eq!((count, sum), (1, 20_000));

    let tracker = RequestTracker::new();
    tracker.begin_decode_phase();
    tracker.finish_request();
    record_request_metrics(&tracker, RequestFinishReason::Stop);
    let (_, _, generic_buckets) = common::histogram(registry, "max_request_ttft_milliseconds");
    assert_eq!(
        buckets.keys().collect::<Vec<_>>(),
        generic_buckets.keys().collect::<Vec<_>>()
    );
    assert_eq!(
        buckets.keys().collect::<Vec<_>>(),
        execution_buckets.keys().collect::<Vec<_>>()
    );
    assert_eq!(buckets["32768"], 1);
    assert_eq!(buckets["65536"], 2);
    assert_eq!(buckets["1048576"], 2);

    record_pipeline_prefill_ready(Duration::from_micros(250), Some(Duration::from_micros(125)));
    for (name, expected_sum) in [(ttft, 90_000.25), (execution, 20_000.125)] {
        let family = registry
            .gather()
            .into_iter()
            .find(|family| family.name() == name)
            .unwrap();
        let histogram = family.get_metric()[0].get_histogram();
        assert!((histogram.get_sample_sum() - expected_sum).abs() < f64::EPSILON);
    }

    engine_telemetry::metrics::record_pipeline_minting(true);
    record_pipeline_export_retention(Duration::from_secs(2), &[2, 1], 256);
    record_pipeline_export_hold(ExportHoldOutcome::Published, Duration::from_secs(4));
    for (name, expected) in [
        ("max_pipeline_minting_exports", 1),
        ("max_pipeline_held_oldest_age_milliseconds", 2000),
        ("max_pipeline_held_stage_requests", 3),
        ("max_pipeline_held_tokens", 256),
    ] {
        assert_eq!(
            common::samples_by_label(registry, name, "")
                .values()
                .sum::<u64>(),
            expected,
            "{name}",
        );
    }
    let (count, sum, _) = common::histogram(registry, "max_pipeline_export_hold_milliseconds");
    assert_eq!((count, sum), (1, 4000));
    let text = common::exposition(registry);
    assert!(!text.contains("mach_pipeline_"));
    for family in [ttft, execution] {
        let sample = text
            .lines()
            .find(|line| line.starts_with(&format!("{family}_count{{")))
            .unwrap();
        assert!(sample.contains("model=\"pipeline-prefill-test\""));
        assert!(sample.contains("otel_scope_name=\"mach-engine\""));
        assert!(!sample.contains("request_id="));
        assert!(!sample.contains("stage="));
        assert!(text.contains(&format!("# TYPE {family} histogram")));
    }
}
