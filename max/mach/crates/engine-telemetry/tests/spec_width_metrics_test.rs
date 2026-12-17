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
//! Adaptive verify-width instruments, scraped from a real registry.
//!
//! Own binary on purpose: `install_meter_provider` is process-global over a
//! `OnceLock`, so a second test in this binary would read another's samples.

mod common;

use common::exposition;
use engine_telemetry::metrics::{record_spec_verify_width, record_spec_width_switch};

/// The value of the sample exported as exactly `name` and carrying every
/// entry of `tags`: exact names pin the exporter's mangling (see
/// `graph_capture_test.rs`).
fn sample(registry: &prometheus::Registry, name: &str, tags: &[(&str, &str)]) -> Option<f64> {
    exposition(registry)
        .lines()
        .filter(|line| !line.starts_with('#'))
        .find(|line| {
            line.split(['{', ' ']).next() == Some(name)
                && tags
                    .iter()
                    .all(|(k, v)| line.contains(&format!("{k}=\"{v}\"")))
        })
        .and_then(|line| line.rsplit_once(' '))
        .and_then(|(_, value)| value.parse::<f64>().ok())
}

/// Pins the exported names and the switch counter: the width histogram
/// carries no attribute, and the switch counter must carry none either.
#[tokio::test]
async fn verify_width_histogram_and_switch_counter_export_exact_names() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();

    record_spec_verify_width(3);
    record_spec_verify_width(5);
    record_spec_width_switch();

    let widths = &[] as &[(&str, &str)];
    assert_eq!(
        sample(&registry, "max_spec_decode_verify_width_count", widths),
        Some(2.0)
    );
    assert_eq!(
        sample(&registry, "max_spec_decode_verify_width_sum", widths),
        Some(8.0)
    );
    // The small-count ladder resolves each width by its own bound.
    assert_eq!(
        sample(
            &registry,
            "max_spec_decode_verify_width_bucket",
            &[("le", "3")]
        ),
        Some(1.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_spec_decode_verify_width_bucket",
            &[("le", "5")]
        ),
        Some(2.0)
    );

    assert_eq!(
        sample(&registry, "max_spec_decode_width_switch_count_total", &[]),
        Some(1.0)
    );
}
