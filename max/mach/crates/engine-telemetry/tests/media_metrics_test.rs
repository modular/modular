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
//! Media ingress and preprocess-pool instruments, scraped from a real
//! registry.
//!
//! Lives in its own integration binary for the same reason as
//! `batch_throughput_test.rs`: `install_meter_provider` is process-global and
//! the metrics registry is a `OnceLock`, so this file holds exactly one test
//! and installs the provider before anything touches the registry.

use engine_telemetry::metrics::{
    EncoderPullOutcome, MediaImageFormat, MediaIngestErrorReason, MediaIngressRejectReason,
    MediaItemModality, RequestModality, record_media_encoder_compat, record_media_encoder_pull,
    record_media_image_decode, record_media_image_prepare_time, record_media_ingest_error,
    record_media_ingress_reject, record_media_item_size, record_media_items,
    record_media_items_per_request, record_media_pool_threads, record_media_queue_abandoned,
    record_media_queue_wait, record_media_request_preprocess_time, record_media_video_prepare_time,
};

fn exposition(registry: &prometheus::Registry) -> String {
    let mut buf = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut buf)
        .unwrap();
    buf
}

/// The value of the sample exported as exactly `name`, restricted to the line
/// carrying `tag` (pass `""` for an untagged instrument).
///
/// Exact name matching, not a prefix: the exporter mangles dots to
/// underscores and appends the unit and `_total`, so a substring match would
/// accept `max_media_item_size` for `max_media_item_size_bytes_sum` and
/// could not see a renamed instrument at all.
fn sample(registry: &prometheus::Registry, name: &str, tag: &str) -> Option<f64> {
    exposition(registry)
        .lines()
        .filter(|line| !line.starts_with('#'))
        .find(|line| line.split(['{', ' ']).next() == Some(name) && line.contains(tag))
        .and_then(|line| line.rsplit_once(' '))
        .and_then(|(_, value)| value.parse::<f64>().ok())
}

/// How many bucket lines one histogram family exports for `tag`, i.e. its
/// boundary count plus the `+Inf` overflow.
fn bucket_lines(registry: &prometheus::Registry, family: &str, tag: &str) -> usize {
    let bucket = format!("{family}_bucket");
    exposition(registry)
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter(|line| line.split(['{', ' ']).next() == Some(bucket.as_str()))
        .filter(|line| line.contains(tag))
        .count()
}

/// Pins the exported names, the `modality` and `reason` label values, and the
/// two ladders whose bounds are load-bearing: `items_per_request` resolves
/// single items up to the per-request cap, and `item_size` spans 1 KiB to
/// 1 GiB.
#[tokio::test]
#[allow(clippy::too_many_lines)] // One binary, one provider, one test.
async fn media_instruments_export_tagged_series_and_their_ladders() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();

    record_media_items(MediaItemModality::Image, 3);
    record_media_items(MediaItemModality::Video, 1);
    for bytes in [4096u64, 8192, 16384] {
        record_media_item_size(MediaItemModality::Image, bytes);
    }
    record_media_item_size(MediaItemModality::Video, 1_048_576);

    // An ordinary request, one just past the default 16-item cap, one at
    // M3's 200-image cap and one over it: the over-cap samples are the whole
    // point of recording before the cap check.
    record_media_items_per_request(2);
    record_media_items_per_request(17);
    record_media_items_per_request(200);
    record_media_items_per_request(201);

    record_media_image_prepare_time(12.5);
    record_media_image_prepare_time(0.5);
    record_media_video_prepare_time(250.0);
    // Two modalities on the pool timers: the split is what makes the
    // prefill_wait decomposition answerable on a mixed deployment.
    record_media_request_preprocess_time(300.0, RequestModality::Image);
    record_media_request_preprocess_time(900.0, RequestModality::Video);
    record_media_queue_wait(0.25, RequestModality::Image);
    record_media_queue_wait(4.0, RequestModality::Video);
    record_media_queue_abandoned();
    record_media_pool_threads(8);
    let mut digest = [0u8; 32];
    digest[0] = 0x0a;
    digest[31] = 0xff;
    record_media_encoder_compat(&digest);

    record_media_encoder_pull(EncoderPullOutcome::HandleLandingFull);
    record_media_encoder_pull(EncoderPullOutcome::HandleLandingFull);
    record_media_encoder_pull(EncoderPullOutcome::HandleUnread);

    record_media_ingest_error(MediaIngestErrorReason::PixelBudgetExceeded);
    record_media_ingest_error(MediaIngestErrorReason::DecodeFailed);
    record_media_ingest_error(MediaIngestErrorReason::DecodeFailed);
    record_media_ingress_reject(MediaIngressRejectReason::TooManyItems);

    record_media_image_decode(MediaImageFormat::Jpeg, 4.0);
    record_media_image_decode(MediaImageFormat::Jpeg, 6.0);
    record_media_image_decode(MediaImageFormat::Gif, 100.0);

    let image = "modality=\"image\"";
    let video = "modality=\"video\"";

    assert_eq!(sample(&registry, "max_media_items_total", image), Some(3.0));
    assert_eq!(sample(&registry, "max_media_items_total", video), Some(1.0));

    assert_eq!(
        sample(&registry, "max_media_item_size_bytes_sum", image),
        Some(28_672.0)
    );
    assert_eq!(
        sample(&registry, "max_media_item_size_bytes_count", image),
        Some(3.0)
    );
    assert_eq!(
        sample(&registry, "max_media_item_size_bytes_sum", video),
        Some(1_048_576.0)
    );
    // log2_boundaries(10, 30): 21 bounds plus the +Inf overflow.
    assert_eq!(
        bucket_lines(&registry, "max_media_item_size_bytes", image),
        22
    );

    assert_eq!(
        sample(&registry, "max_media_items_per_request_count", ""),
        Some(4.0)
    );
    assert_eq!(
        sample(&registry, "max_media_items_per_request_sum", ""),
        Some(420.0)
    );
    // Cumulative buckets: each sample past 16 is resolved by its own bound,
    // 17 by 32, 200 by 200 and 201 by 256, rather than all sharing `+Inf`.
    for (le, count) in [
        ("16", 1.0),
        ("32", 2.0),
        ("128", 2.0),
        ("200", 3.0),
        ("256", 4.0),
        ("+Inf", 4.0),
    ] {
        assert_eq!(
            sample(
                &registry,
                "max_media_items_per_request_bucket",
                &format!("le=\"{le}\"")
            ),
            Some(count),
            "le={le}"
        );
    }
    // 0..=16 linear plus 32, 64, 128, 200 and 256: 22 bounds plus +Inf.
    assert_eq!(
        bucket_lines(&registry, "max_media_items_per_request", ""),
        23
    );

    assert_eq!(
        sample(
            &registry,
            "max_media_image_prepare_time_milliseconds_sum",
            ""
        ),
        Some(13.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_media_image_prepare_time_milliseconds_count",
            ""
        ),
        Some(2.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_media_video_prepare_time_milliseconds_sum",
            ""
        ),
        Some(250.0)
    );
    // Both pool timers carry `modality`, matching max.request.prefill_wait,
    // so "is video's prefill_wait high because video decode is slow, or
    // because video queues behind images" is answerable per modality rather
    // than only over the image+video aggregate.
    assert_eq!(
        sample(
            &registry,
            "max_media_request_preprocess_time_milliseconds_sum",
            image
        ),
        Some(300.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_media_request_preprocess_time_milliseconds_sum",
            video
        ),
        Some(900.0)
    );
    assert_eq!(
        sample(&registry, "max_media_queue_wait_milliseconds_sum", image),
        Some(0.25)
    );
    assert_eq!(
        sample(&registry, "max_media_queue_wait_milliseconds_sum", video),
        Some(4.0)
    );
    // A latency decomposition at one modality: the two add, because a job
    // waits and then runs. The doc's prohibition was about occupancy.
    assert_eq!(
        sample(&registry, "max_media_queue_wait_milliseconds_count", video),
        Some(1.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_media_request_preprocess_time_milliseconds_count",
            video
        ),
        Some(1.0)
    );
    assert_eq!(
        sample(&registry, "max_media_queue_abandoned_total", ""),
        Some(1.0)
    );
    assert_eq!(sample(&registry, "max_media_pool_threads", ""), Some(8.0));
    // Lowercase hex with leading zeros kept, the spelling mach-encoder's
    // `mach_encoder_compat_info` uses, so the two join on `digest`.
    assert_eq!(
        sample(
            &registry,
            "max_media_encoder_compat_info",
            &format!("digest=\"0a{}ff\"", "00".repeat(30))
        ),
        Some(1.0)
    );

    // A handle dropped for a full landing is its own series, apart from a
    // READ that failed, so an undersized landing is visible.
    assert_eq!(
        sample(
            &registry,
            "max_media_encoder_pulls_total",
            "outcome=\"handle_landing_full\""
        ),
        Some(2.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_media_encoder_pulls_total",
            "outcome=\"handle_unread\""
        ),
        Some(1.0)
    );

    // A decompression bomb stays distinguishable from a corrupt file, which
    // is the reason the reason set splits them.
    assert_eq!(
        sample(
            &registry,
            "max_media_ingest_error_count_total",
            "reason=\"pixel_budget_exceeded\""
        ),
        Some(1.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_media_ingest_error_count_total",
            "reason=\"decode_failed\""
        ),
        Some(2.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_media_ingest_error_count_total",
            "reason=\"layout_failed\""
        ),
        None
    );
    assert_eq!(
        sample(
            &registry,
            "max_media_ingress_reject_count_total",
            "reason=\"too_many_items\""
        ),
        Some(1.0)
    );

    // The decode pair: a count and a millisecond sum per format, whose
    // quotient is the per-image mean.
    let jpeg = "format=\"jpeg\"";
    assert_eq!(
        sample(&registry, "max_media_image_decodes_total", jpeg),
        Some(2.0)
    );
    assert_eq!(
        sample(&registry, "max_media_image_decode_ms_total", jpeg),
        Some(10.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_media_image_decode_ms_total",
            "format=\"gif\""
        ),
        Some(100.0)
    );
    // Neither declares a unit, deliberately: with unit="ms" the exporter
    // would publish `..._ms_milliseconds_total`, which the backend spells
    // `..._milliseconds.count` -- indistinguishable from the `.count`
    // companion of the counter beside it, while carrying milliseconds.
    assert!(
        !exposition(&registry)
            .lines()
            .filter(|line| !line.starts_with('#'))
            .any(|line| line.contains("max_media_image_decode_ms_milliseconds")),
        "the decode millisecond counter must not carry a unit suffix"
    );
    // The reason it carries none is in the instrument's description, so it
    // reaches whoever reads the scrape rather than only whoever reads this.
    assert!(
        exposition(&registry).contains("# HELP max_media_image_decode_ms_total"),
        "the decode millisecond counter must ship its own explanation"
    );
}
