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
//! Vision encoder counters, scraped from a real registry.
//!
//! Lives in its own integration binary because `install_meter_provider` is
//! process-global and the metrics registry is a `OnceLock`, so this test must
//! install the provider before anything touches the registry.

use engine_telemetry::metrics::{EncodedItems, record_vision_encoder_batch, set_model};

/// The value of the sample exported as exactly `name` and carrying every tag.
fn metric_value(registry: &prometheus::Registry, name: &str, tags: &[&str]) -> Option<f64> {
    let mut buf = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut buf)
        .unwrap();
    buf.lines()
        .filter(|line| !line.starts_with('#'))
        .find(|line| {
            line.split(['{', ' ']).next() == Some(name) && tags.iter().all(|tag| line.contains(tag))
        })
        .and_then(|line| line.rsplit_once(' '))
        .and_then(|(_, value)| value.parse::<f64>().ok())
}

/// Pins the exported names and the `model` attribute. The six series recorded
/// with an empty attribute set until CLIN-1911, so they were the only
/// per-model instruments a fleet dashboard could not slice.
#[tokio::test]
async fn vision_encoder_metrics_export_expected_names_tagged_by_model() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
    set_model("vision-test-model");

    record_vision_encoder_batch(
        5,
        EncodedItems {
            images: 2,
            video: 1,
        },
        1,
        1,
        128,
        4.5,
    );

    let model = "model=\"vision-test-model\"";
    assert_eq!(
        metric_value(&registry, "max_vision_items_total", &[model]),
        Some(5.0)
    );
    // Encoded items split by modality, so image figures exclude video frames.
    assert_eq!(
        metric_value(
            &registry,
            "max_vision_items_encoded_total",
            &[model, "modality=\"image\""]
        ),
        Some(2.0)
    );
    assert_eq!(
        metric_value(
            &registry,
            "max_vision_items_encoded_total",
            &[model, "modality=\"video\""]
        ),
        Some(1.0)
    );
    assert_eq!(
        metric_value(&registry, "max_vision_items_cached_total", &[model]),
        Some(1.0)
    );
    assert_eq!(
        metric_value(&registry, "max_vision_items_passthrough_total", &[model]),
        Some(1.0)
    );
    assert_eq!(
        metric_value(&registry, "max_vision_tokens_encoded_total", &[model]),
        Some(128.0)
    );
    assert_eq!(
        metric_value(
            &registry,
            "max_vision_encoding_time_milliseconds_sum",
            &[model]
        ),
        Some(4.5)
    );
}
