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

use engine_telemetry::metrics::{
    PipelineBacklog, PipelinePredictionOutcome, PipelineRefusal, record_pipeline_admission_refusal,
    record_pipeline_backlog, record_pipeline_load_delay, record_pipeline_lookup_uncached_tokens,
    record_pipeline_predicted_load_delay, record_pipeline_prefix_load_wait,
    record_pipeline_queued_eviction, set_model,
};

mod common;

/// `max/mach/docs/instrumentation.md` documents these names and label values for
/// the DI admission dashboards and the orchestrator's capacity tracker.
#[tokio::test]
async fn backlog_gauges_and_counters_export_their_documented_names() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry();
    set_model("pipeline-admission-test");
    record_pipeline_backlog(&PipelineBacklog {
        active_seats: 30,
        active_seat_cap: 32,
        queued_requests: 7,
        queued_tokens: 700_000,
        queued_uncached_tokens: 450_000,
        queued_oldest_age: Duration::from_millis(2500),
        undispatched_seats: 3,
        drain_rate: 120_000.0,
        saturated_drain_rate: 340_000.0,
        tickets_in_flight: 16,
    });
    record_pipeline_queued_eviction(4);
    record_pipeline_queued_eviction(2);
    record_pipeline_admission_refusal(PipelineRefusal::QueueFull);
    record_pipeline_admission_refusal(PipelineRefusal::QueueFull);
    record_pipeline_admission_refusal(PipelineRefusal::NeverFits);
    record_pipeline_admission_refusal(PipelineRefusal::GrowShortfall);
    record_pipeline_admission_refusal(PipelineRefusal::OverBudget);
    record_pipeline_admission_refusal(PipelineRefusal::OverBudgetAfterLookup);
    record_pipeline_predicted_load_delay(
        Duration::from_millis(12_500),
        PipelinePredictionOutcome::Queued,
    );
    record_pipeline_predicted_load_delay(
        Duration::from_secs(40),
        PipelinePredictionOutcome::Refused,
    );
    record_pipeline_load_delay(Duration::from_secs(9));
    record_pipeline_lookup_uncached_tokens(4_096, 1_024);
    record_pipeline_lookup_uncached_tokens(512, 512);
    record_pipeline_prefix_load_wait(Duration::from_millis(300));

    for (name, expected) in [
        ("max_pipeline_active_seats", 30),
        ("max_pipeline_active_seat_cap", 32),
        ("max_pipeline_queued_requests", 7),
        ("max_pipeline_queued_tokens", 700_000),
        ("max_pipeline_queued_uncached_tokens", 450_000),
        ("max_pipeline_queued_oldest_age_milliseconds", 2500),
        ("max_pipeline_undispatched_seats", 3),
        ("max_pipeline_drain_rate_per_second", 120_000),
        ("max_pipeline_saturated_drain_rate_per_second", 340_000),
        ("max_pipeline_tickets_in_flight", 16),
        ("max_pipeline_queued_evicted_pages_total", 6),
        ("max_pipeline_queued_evicted_requests_total", 2),
    ] {
        assert_eq!(
            common::samples_by_label(registry, name, "")
                .values()
                .sum::<u64>(),
            expected,
            "{name}",
        );
    }
    let refusals =
        common::samples_by_label(registry, "max_pipeline_admission_refusals_total", "reason");
    assert_eq!(refusals.get("queue_full"), Some(&2));
    assert_eq!(refusals.get("never_fits"), Some(&1));
    assert_eq!(refusals.get("grow_shortfall"), Some(&1));
    assert_eq!(refusals.get("queue_overflow"), None);
    assert_eq!(refusals.get("over_budget"), Some(&1));
    assert_eq!(refusals.get("over_budget_after_lookup"), Some(&1));
    let predicted = "max_pipeline_predicted_load_delay_milliseconds";
    let (count, sum, buckets) = common::histogram(registry, predicted);
    assert_eq!((count, sum), (2, 52_500));
    let outcomes = common::samples_by_label(registry, &format!("{predicted}_sum"), "outcome");
    assert_eq!(outcomes.get("queued"), Some(&12_500));
    assert_eq!(outcomes.get("refused"), Some(&40_000));
    for (family, expected) in [
        ("max_pipeline_load_delay_milliseconds", 9_000),
        ("max_pipeline_prefix_load_wait_milliseconds", 300),
    ] {
        let (count, sum, realized) = common::histogram(registry, family);
        assert_eq!((count, sum), (1, expected), "{family}");
        assert_eq!(
            realized.keys().collect::<Vec<_>>(),
            buckets.keys().collect::<Vec<_>>(),
            "{family} shares the prediction's bucket bounds",
        );
    }
    let priced = common::samples_by_label(
        registry,
        "max_pipeline_lookup_uncached_tokens_total",
        "price",
    );
    assert_eq!(priced.get("device"), Some(&4_608));
    assert_eq!(priced.get("joint"), Some(&1_536));
    let text = common::exposition(registry);
    let sample = text
        .lines()
        .find(|line| line.starts_with("max_pipeline_active_seats{"))
        .unwrap();
    assert!(sample.contains("model=\"pipeline-admission-test\""));
}
