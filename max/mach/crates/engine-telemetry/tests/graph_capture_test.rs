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
//!
//! Lives in its own integration binary on purpose: `install_meter_provider` is
//! process-global and the metrics registry is a `OnceLock`, so a shared test
//! binary cannot guarantee the provider is installed before first use. Here the
//! provider is installed before anything touches the registry, so the counters
//! actually export and can be asserted on. For the same reason this file holds
//! exactly one test — a second one would bind to the first test's provider.

use engine_telemetry::metrics::{record_graph_capture_replay_outcome, record_graph_captured_count};

/// Asserts exact Prometheus names and `path`/`outcome` tags, not substrings —
/// a sibling counter (`max.batch.executed_time`) once shipped under a wrong
/// exported name that a substring check would have missed entirely (see
/// `batch_throughput_test.rs`). Also covers the reason both `main` and `spec`
/// paths exist: fused-spec-capture mode makes the main-model
/// `GraphCaptureManager` dormant, so a deployment running spec decode + graph
/// capture together (mach's Gemma4 production shape) only ever emits
/// `path="spec"` — a dashboard or test that only checked `path="main"` would
/// see nothing for that configuration and could misread it as "capture never
/// replays," rather than "wrong path instrumented."
#[tokio::test]
async fn graph_capture_counters_export_exact_names_and_tags() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();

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

    record_graph_capture_replay_outcome("main", true);
    record_graph_capture_replay_outcome("main", false);
    record_graph_capture_replay_outcome("main", false);
    record_graph_capture_replay_outcome("spec", true);
    record_graph_captured_count("main", 6);
    record_graph_captured_count("spec", 12);

    assert_eq!(
        sample(
            "max_graph_capture_replay_outcome_count_total",
            &[("path", "main"), ("outcome", "hit")]
        ),
        Some(1.0),
    );
    assert_eq!(
        sample(
            "max_graph_capture_replay_outcome_count_total",
            &[("path", "main"), ("outcome", "miss")]
        ),
        Some(2.0),
    );
    assert_eq!(
        sample(
            "max_graph_capture_replay_outcome_count_total",
            &[("path", "spec"), ("outcome", "hit")]
        ),
        Some(1.0),
    );
    // The two paths' hit/miss series are independent -- a spec hit must not
    // bleed into the main path's counts.
    assert_eq!(
        sample(
            "max_graph_capture_replay_outcome_count_total",
            &[("path", "spec"), ("outcome", "miss")]
        ),
        None,
    );
    assert_eq!(
        sample("max_graph_capture_captured_count", &[("path", "main")]),
        Some(6.0),
    );
    assert_eq!(
        sample("max_graph_capture_captured_count", &[("path", "spec")]),
        Some(12.0),
    );
}
