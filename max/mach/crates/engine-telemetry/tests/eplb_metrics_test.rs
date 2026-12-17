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
//! EPLB load-balance gauges and the dropped-readings counter, scraped from a
//! real registry.
//!
//! Its own binary with one test, for the reason `graph_capture_test.rs` gives:
//! the meter provider is process-global and must be installed before the
//! registry is first touched.

use engine_telemetry::metrics::{
    EPLB_READING_DROP_REASONS, EplbWindowSample, record_eplb_reading_dropped, record_eplb_window,
    register_eplb_series_at_zero,
};

#[tokio::test]
async fn eplb_gauges_export_exact_names() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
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

    // No gauge exists before the first row; the counter exists at zero so
    // Datadog can tell a healthy collector from a missing scrape.
    assert_eq!(sample("max_eplb_balancedness", &[]), None);
    register_eplb_series_at_zero();
    for reason in EPLB_READING_DROP_REASONS {
        assert_eq!(
            sample("max_eplb_readings_dropped_total", &[("reason", reason)]),
            Some(0.0),
            "{reason} registered at zero before any drop"
        );
    }

    record_eplb_window(EplbWindowSample {
        balancedness: 0.5,
        max_gpu_imbalance: 3.0,
        max_expert_imbalance: 7.5,
        rows: 4,
        routed_tokens: 1000,
    });
    // A gauge holds the latest window, not a sum.
    record_eplb_window(EplbWindowSample {
        balancedness: 0.75,
        max_gpu_imbalance: 2.0,
        max_expert_imbalance: 6.0,
        rows: 5,
        routed_tokens: 1200,
    });
    record_eplb_reading_dropped("queue_full");
    record_eplb_reading_dropped("queue_full");
    record_eplb_reading_dropped("device");

    assert_eq!(sample("max_eplb_balancedness", &[]), Some(0.75));
    assert_eq!(sample("max_eplb_max_gpu_imbalance", &[]), Some(2.0));
    assert_eq!(sample("max_eplb_max_expert_imbalance", &[]), Some(6.0));
    // Units outside the exporter's list are not suffixed to the name.
    assert_eq!(sample("max_eplb_window_rows", &[]), Some(5.0));
    assert_eq!(sample("max_eplb_window_routed_tokens", &[]), Some(1200.0));
    assert_eq!(
        sample(
            "max_eplb_readings_dropped_total",
            &[("reason", "queue_full")]
        ),
        Some(2.0)
    );
    assert_eq!(
        sample("max_eplb_readings_dropped_total", &[("reason", "device")]),
        Some(1.0)
    );
    assert_eq!(
        sample("max_eplb_readings_dropped_total", &[("reason", "invalid")]),
        Some(0.0)
    );
}
