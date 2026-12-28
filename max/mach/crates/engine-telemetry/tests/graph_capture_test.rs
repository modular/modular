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
//! Device graph capture/replay counters, scraped from a real registry.

use engine_telemetry::metrics::{
    record_graph_capture_replay_outcome, record_graph_captured, record_graph_captured_count,
};

/// Asserts exact Prometheus names and tags, not substrings, so a wrong exported
/// name cannot hide behind a substring match (see `batch_throughput_test.rs`).
#[tokio::test]
async fn graph_capture_counters_export_exact_names_and_tags() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry();

    // Value of the exported sample whose metric name is exactly `name` and
    // whose label set contains every `tag`. Exact name matching pins the
    // Prometheus exporter's name mangling (dots to underscores, `_total` on
    // counters) so a wrong name can't hide behind a substring match.
    let sample = |name: &str, tags: &[(&str, &str)]| -> Option<f64> {
        let mut buf = String::new();
        prometheus::TextEncoder::new()
            .encode_utf8(&registry.gather(), &mut buf)
            .unwrap();
        buf.lines()
            .filter(|line| !line.starts_with('#'))
            .find(|line| {
                line.split(['{', ' ']).next() == Some(name)
                    && tags
                        .iter()
                        .all(|(k, v)| line.contains(&format!("{k}=\"{v}\"")))
            })
            .and_then(|line| line.rsplit_once(' '))
            .and_then(|(_, value)| value.parse::<f64>().ok())
    };

    record_graph_capture_replay_outcome(true);
    record_graph_capture_replay_outcome(false);
    record_graph_capture_replay_outcome(false);
    record_graph_captured_count(6);
    record_graph_captured();

    assert_eq!(
        sample(
            "max_graph_capture_replay_outcome_count_total",
            &[("outcome", "hit")]
        ),
        Some(1.0),
    );
    assert_eq!(
        sample(
            "max_graph_capture_replay_outcome_count_total",
            &[("outcome", "miss")]
        ),
        Some(2.0),
    );
    assert_eq!(sample("max_graph_capture_captured_count", &[]), Some(6.0));
    assert_eq!(
        sample(
            "max_graph_capture_lifecycle_count_total",
            &[("event", "captured")]
        ),
        Some(1.0),
    );
    // No capture series carries the dropped `path` label.
    let mut buf = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut buf)
        .unwrap();
    let path_labeled = (buf.lines())
        .any(|line| line.starts_with("max_graph_capture_") && line.contains("path=\""));
    assert!(!path_labeled, "{buf}");
}
