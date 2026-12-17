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
//! Aggregate-throughput counters, scraped from a real registry.
//!
//! Lives in its own integration binary on purpose: `install_meter_provider` is
//! process-global and the metrics registry is a `OnceLock`, so a shared test
//! binary cannot guarantee the provider is installed before first use. Here the
//! provider is installed before anything touches the registry, so the counters
//! actually export and can be asserted on. For the same reason this file holds
//! exactly one test — a second one would bind to the first test's provider.

// Small fixed token counts and durations; float/int conversions here cannot
// lose anything that matters.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use engine_telemetry::metrics::{BatchKind, record_batch_executed};

/// Covers the chunked-prefill shape that made `max.batch.prompt_throughput`
/// read 6.9x low in production (one full budget chunk plus small tail chunks):
/// the counters must recover the true aggregate, far above the mean of the
/// per-batch rates. Also covers a zero-duration batch (skipped by both rate
/// histograms, must still be counted) and a mixed batch, asserting each
/// counter's exact per-`batch_type` breakdown so a regression that
/// double-counts mixed time, or attributes it to the wrong type, fails here
/// rather than only in an aggregate that happens to still add up.
#[tokio::test]
async fn executed_counters_recover_aggregate_not_mean_of_rates() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();

    // Value of the exported sample whose metric name is exactly `name` and
    // whose label set contains `batch_type="kind"`, read from the rendered
    // text exposition. Exact name matching pins the Prometheus exporter's
    // name mangling (dots to underscores, the `ms` unit becoming
    // `_milliseconds`, `_total` on counters) so a wrong name in docs/callers
    // cannot hide behind a substring match — `executed_time` is a substring
    // of both the correct `max_batch_executed_time_milliseconds_total` and
    // the wrong `max_batch_executed_time_total` this test once let through
    // silently. Going through the text encoder avoids depending on protobuf
    // field accessors.
    let counter_by_type = |name: &str, kind: &str| -> Option<f64> {
        let mut buf = String::new();
        prometheus::TextEncoder::new()
            .encode_utf8(&registry.gather(), &mut buf)
            .unwrap();
        let tag = format!("batch_type=\"{kind}\"");
        buf.lines()
            .filter(|line| !line.starts_with('#'))
            .find(|line| line.split(['{', ' ']).next() == Some(name) && line.contains(&tag))
            .and_then(|line| line.rsplit_once(' '))
            .and_then(|(_, value)| value.parse::<f64>().ok())
    };

    let prefills = [(8192u64, 210.0f64), (100, 20.0), (100, 20.0), (100, 20.0)];
    for (tokens, ms) in prefills {
        record_batch_executed(BatchKind::Prefill, ms, tokens, 0);
    }
    // Skipped by both rate histograms (zero duration, zero prefill tokens).
    record_batch_executed(BatchKind::Decode, 0.0, 0, 16);
    // Mixed: carries both token kinds under its own batch_type, so it must
    // not add to the prefill- or decode-tagged series.
    record_batch_executed(BatchKind::Mixed, 15.0, 64, 8);

    let prefill_tokens = counter_by_type("max_batch_executed_prefill_tokens_total", "prefill")
        .expect("max.batch.executed_prefill_tokens{batch_type=\"prefill\"} must be exported");
    let prefill_ms = counter_by_type("max_batch_executed_time_milliseconds_total", "prefill")
        .expect("max.batch.executed_time{batch_type=\"prefill\"} must be exported as *_milliseconds_total");

    let expected_prefill_tokens: u64 = prefills.iter().map(|(t, _)| t).sum();
    let expected_prefill_ms: f64 = prefills.iter().map(|(_, m)| m).sum();
    assert_eq!(prefill_tokens as u64, expected_prefill_tokens);
    assert!(
        (prefill_ms - expected_prefill_ms).abs() < 1e-6,
        "prefill executed_time {prefill_ms} should equal summed forward time {expected_prefill_ms}"
    );
    assert_eq!(
        counter_by_type("max_batch_executed_decode_tokens_total", "decode"),
        Some(16.0),
        "a zero-duration decode batch's tokens must still be counted"
    );

    // The mixed batch's tokens and time must land under batch_type="mixed"
    // only — not folded into the prefill or decode totals above, and not
    // dropped or double-counted.
    assert_eq!(
        counter_by_type("max_batch_executed_prefill_tokens_total", "mixed"),
        Some(64.0)
    );
    assert_eq!(
        counter_by_type("max_batch_executed_decode_tokens_total", "mixed"),
        Some(8.0)
    );
    assert_eq!(
        counter_by_type("max_batch_executed_time_milliseconds_total", "mixed"),
        Some(15.0),
        "mixed batch time must be attributed once, under its own batch_type"
    );
    assert_eq!(
        counter_by_type("max_batch_executed_time_milliseconds_total", "decode"),
        Some(0.0),
        "the zero-duration decode batch must not inherit the mixed batch's time"
    );

    let aggregate = prefill_tokens / (prefill_ms / 1000.0);
    let mean_of_rates = prefills
        .iter()
        .map(|(t, m)| *t as f64 / (m / 1000.0))
        .sum::<f64>()
        / prefills.len() as f64;
    assert!(
        aggregate > mean_of_rates * 2.0,
        "aggregate {aggregate} should far exceed mean-of-rates {mean_of_rates}"
    );
}
