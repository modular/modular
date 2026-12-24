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
    record_pipeline_tier_load_pages, record_pipeline_tier_load_stage_pages,
};

mod common;

/// Each stage's report of a PP dKV load is counted under its `stage`, so the
/// stage that cut a load short reads off one scrape.
#[tokio::test]
async fn tier_load_pages_count_each_stages_report() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry();
    record_pipeline_tier_load_pages(10);
    record_pipeline_tier_load_stage_pages(0, 10, 10);
    record_pipeline_tier_load_stage_pages(3, 10, 4);

    assert_eq!(
        common::samples_by_label(registry, "max_pipeline_tier_load_pages_total", "")
            .values()
            .sum::<u64>(),
        10
    );
    let text = common::exposition(registry);
    let sample = |stage: &str, outcome: &str| -> Option<f64> {
        text.lines()
            .filter(|line| line.starts_with("max_pipeline_tier_load_stage_pages_total{"))
            .find(|line| {
                line.contains(&format!("stage=\"{stage}\""))
                    && line.contains(&format!("outcome=\"{outcome}\""))
            })
            .and_then(|line| line.rsplit_once(' '))
            .and_then(|(_, value)| value.parse().ok())
    };
    assert_eq!(sample("0", "landed"), Some(10.0), "{text}");
    assert_eq!(sample("0", "short"), Some(0.0), "{text}");
    assert_eq!(sample("3", "landed"), Some(4.0), "{text}");
    assert_eq!(sample("3", "short"), Some(6.0), "{text}");
}
