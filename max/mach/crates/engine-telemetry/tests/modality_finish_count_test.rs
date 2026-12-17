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
//! Per-modality request counter, scraped from a real registry.
//!
//! Lives in its own integration binary for the same reason as
//! `batch_throughput_test.rs`: `install_meter_provider` is process-global and
//! the metrics registry is a `OnceLock`, so this file holds exactly one test
//! and installs the provider before anything touches the registry.

use engine_telemetry::{
    digest,
    metrics::{RequestFinishReason, RequestModality, record_request_metrics},
    timing::RequestTracker,
};

/// A tracker that reached its first token, so it contributes a `ttft` and a
/// `prefill_wait` sample as well as a finish.
///
/// `None` builds one that never records a modality at all — the case the
/// `text` default exists for, and the only way to exercise the composition
/// of `RequestTracker::modality`'s default with the exporter's label.
fn finished(modality: Option<RequestModality>) -> RequestTracker {
    let tracker = RequestTracker::new();
    if let Some(modality) = modality {
        tracker.record_modality(modality);
    }
    tracker.begin_prefill_phase();
    tracker.begin_decode_phase();
    tracker.record_osl(4);
    tracker.finish_request();
    tracker
}

/// Pins the exported name (`max_request_modality_finish_count_total`) and the
/// `modality` label values dashboards key on, including the text default for a
/// tracker that never recorded a modality. Exact name matching pins the
/// Prometheus exporter's name mangling (dots to underscores, `_total` on
/// counters) so a typo in the instrument name cannot hide behind a substring
/// match.
///
/// Also pins the `modality` tag on `max.request.ttft` and
/// `max.request.prefill_wait`, and the property that makes that tag safe:
/// the profile digest merges every label set, so a mixed run still reports
/// one `serving.ttft` over all of its requests rather than one per modality.
#[tokio::test]
async fn modality_tags_finishes_and_first_token_latency_without_splitting_the_digest() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();

    let value = |name: &str, modality: &str| -> Option<f64> {
        let mut buf = String::new();
        prometheus::TextEncoder::new()
            .encode_utf8(&registry.gather(), &mut buf)
            .unwrap();
        let tag = format!("modality=\"{modality}\"");
        buf.lines()
            .filter(|line| !line.starts_with('#'))
            .find(|line| line.split(['{', ' ']).next() == Some(name) && line.contains(&tag))
            .and_then(|line| line.rsplit_once(' '))
            .and_then(|(_, value)| value.parse::<f64>().ok())
    };
    let finishes = |modality: &str| value("max_request_modality_finish_count_total", modality);

    let image = finished(Some(RequestModality::Image));
    record_request_metrics(&image, RequestFinishReason::Stop);
    record_request_metrics(&image, RequestFinishReason::Stop);

    record_request_metrics(
        &finished(Some(RequestModality::Video)),
        RequestFinishReason::Stop,
    );

    // Never recorded a modality: must export under the text default, not a
    // missing label. The tracker really is untouched, so this covers the
    // composition end to end rather than only `Text -> "text"`.
    record_request_metrics(&finished(None), RequestFinishReason::Stop);

    assert_eq!(finishes("image"), Some(2.0));
    assert_eq!(finishes("video"), Some(1.0));
    assert_eq!(finishes("text"), Some(1.0));
    assert_eq!(finishes("mixed"), None);

    // The same split on the two first-token latency histograms.
    assert_eq!(
        value("max_request_ttft_milliseconds_count", "image"),
        Some(2.0)
    );
    assert_eq!(
        value("max_request_ttft_milliseconds_count", "video"),
        Some(1.0)
    );
    assert_eq!(
        value("max_request_ttft_milliseconds_count", "text"),
        Some(1.0)
    );
    assert_eq!(
        value("max_request_prefill_wait_milliseconds_count", "image"),
        Some(2.0)
    );
    assert_eq!(
        value("max_request_prefill_wait_milliseconds_count", "text"),
        Some(1.0)
    );

    // The digest asks for no label filter, so its bucket merge has to put the
    // four tagsets back together: `n` is every request, not one modality's.
    let serving = digest::build(&registry).serving;
    assert_eq!(serving.ttft.expect("ttft is recorded").n, 4);
    assert_eq!(serving.prefill_wait.expect("prefill_wait is recorded").n, 4);
}
