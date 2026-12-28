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
//! Executor timing preserves batch composition and scheduled-work rate names.

use engine_telemetry::metrics::{BatchKind, record_batch_executed};

mod common;

#[tokio::test]
async fn completed_execution_preserves_mixed_batches_and_work_rate_names() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry();
    record_batch_executed(BatchKind::Prefill, 2.0, 31, 0);
    record_batch_executed(BatchKind::Decode, 4.0, 0, 1);
    record_batch_executed(BatchKind::Mixed, 8.0, 31, 1);
    record_batch_executed(BatchKind::Decode, 0.0, 0, 1);

    assert_eq!(
        common::histogram_count_and_sum(registry, "max_batch_execution_time_milliseconds"),
        (4, 14)
    );
    assert_eq!(
        common::histogram_count_and_sum(registry, "max_batch_generation_throughput_per_second"),
        (2, 375)
    );
    let counts = common::samples_by_label(
        registry,
        "max_batch_execution_time_milliseconds_count",
        "batch_type",
    );
    assert_eq!(counts.len(), 3);
    assert_eq!(counts.get("prefill"), Some(&1));
    assert_eq!(counts.get("decode"), Some(&2));
    assert_eq!(counts.get("mixed"), Some(&1));
    // Guard against renaming scheduled-work rates to returned-output rates.
    let text = common::exposition(registry);
    assert!(!text.contains("maxserve_batch_execution_time"));
    assert!(!text.contains("maxserve_batch_prompt_throughput"));
    assert!(!text.contains("maxserve_batch_generation_throughput"));
}
