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
//! `max.media.*` ingress accounting, driven through the real service handler
//! and scraped from a real registry.
//!
//! Lives in its own integration binary because `install_meter_provider` is
//! process-global and the metrics registry is a `OnceLock`, so this file
//! holds exactly one test and installs the provider before anything touches
//! the registry. The `engine-telemetry` binary of the same family pins the
//! instruments' names and ladders; this one pins *where in the handler* they
//! fire, which is the part a refactor can silently move.

use std::sync::Arc;

use engine_core::FakeEngine;
use engine_proto::{GenerateRequest, MediaItem, inference_engine_server::InferenceEngine as _};
use engine_server::{
    media::MediaPreprocessor,
    service::{InferenceServiceImpl, ModelInfo},
};
use tonic::Request;

fn exposition(registry: &prometheus::Registry) -> String {
    let mut buf = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut buf)
        .unwrap();
    buf
}

fn sample(registry: &prometheus::Registry, name: &str, tag: &str) -> Option<f64> {
    exposition(registry)
        .lines()
        .filter(|line| !line.starts_with('#'))
        .find(|line| line.split(['{', ' ']).next() == Some(name) && line.contains(tag))
        .and_then(|line| line.rsplit_once(' '))
        .and_then(|(_, value)| value.parse::<f64>().ok())
}

/// A service wired for multimodal with a gemma4 preprocessor behind it. The
/// engine is never reached by any request in this test: every one is refused
/// while its wire items are converted.
fn multimodal_service() -> InferenceServiceImpl {
    let cfg: vision_preprocess::PreprocessConfig = serde_json::from_str("{}").unwrap();
    let preproc = vision_preprocess::Preprocessor::new(multimodal::profile("gemma4").unwrap(), cfg);
    let tokens = engine_core::test_models::GEMMA4_MULTIMODAL_TOKENS;
    InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(vec![7])),
        128,
        ModelInfo {
            supports_multimodal: true,
            ..ModelInfo::default()
        },
    )
    .with_media_preprocessor(Arc::new(MediaPreprocessor::from_parts(preproc, tokens)))
}

fn media_request(token_ids: Vec<i64>, media: Vec<MediaItem>) -> Request<GenerateRequest> {
    Request::new(GenerateRequest {
        token_ids,
        max_new_tokens: 4,
        media,
        ..GenerateRequest::default()
    })
}

/// A request whose prompt carries no placeholder run, for the cases that are
/// refused before the prompt is ever scanned.
fn request_with(media: Vec<MediaItem>) -> Request<GenerateRequest> {
    media_request(vec![2, 42], media)
}

fn image_item() -> MediaItem {
    MediaItem {
        modality: engine_proto::MediaModality::Image as i32,
        payload: Some(engine_proto::media_item::Payload::Data(vec![0u8; 8])),
        token_count: 256,
        content_key: 0,
        frame_count: 1,
        layout_hint: None,
        encoder_endpoint: String::new(),
        encoder_handle: Vec::new(),
        encoder_parts: Vec::new(),
        width: 0,
        height: 0,
    }
}

/// A wire item carrying the `content_key` a well-behaved router computes, so
/// it survives ingest's key verification and reaches the preprocessor.
fn keyed_item(bytes: Vec<u8>) -> MediaItem {
    MediaItem {
        content_key: multimodal::content_key(&bytes, 0),
        payload: Some(engine_proto::media_item::Payload::Data(bytes)),
        ..image_item()
    }
}

/// A real 64x64 PNG, which gemma4 lays out as 256 soft tokens.
fn png_bytes() -> Vec<u8> {
    let img = image::RgbImage::from_pixel(64, 64, image::Rgb([1, 2, 3]));
    let mut buf = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut buf, image::ImageFormat::Png)
        .unwrap();
    buf.into_inner()
}

/// A PNG *header* declaring `w x h` and nothing else: enough for the
/// header-only dimension read the bomb guard runs, and never decoded.
fn png_header(w: u32, h: u32) -> Vec<u8> {
    let mut v = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    v.extend_from_slice(&[0, 0, 0, 13]); // IHDR length
    v.extend_from_slice(b"IHDR");
    v.extend_from_slice(&w.to_be_bytes());
    v.extend_from_slice(&h.to_be_bytes());
    v.extend_from_slice(&[8, 2, 0, 0, 0]);
    v.extend_from_slice(&[0, 0, 0, 0]); // CRC, unvalidated by the header read
    v
}

/// `prefix ++ boi ++ soft*256 ++ eoi`, the prompt shape the router splices
/// for one image.
fn prompt_with_image_run() -> Vec<i64> {
    let t = engine_core::test_models::GEMMA4_MULTIMODAL_TOKENS;
    let mut prompt = vec![2, 42, t.image.begin_token_id.unwrap()];
    prompt.extend(std::iter::repeat_n(t.image.soft_token_id, 256));
    prompt.push(t.image.end_token_id.unwrap());
    prompt
}

/// Pins the two ordering decisions the ingress accounting rests on: the media
/// family stays silent for a text-only request, and `items_per_request` is
/// recorded before the per-request cap is enforced, so the over-cap request
/// the Q3 panel exists to show is in the distribution rather than missing
/// from it.
#[tokio::test]
#[allow(clippy::too_many_lines)] // One binary, one provider, one test.
async fn ingress_counts_items_before_the_cap_and_stays_silent_on_text() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
    let svc = multimodal_service();

    // The pool publishes its size at construction, which is the one media
    // series that exists before any request does.
    let pool_threads = sample(&registry, "max_media_pool_threads", "")
        .expect("a built pool must publish its worker count");
    assert!(
        pool_threads >= 1.0,
        "a built pool reports its workers; 0 is reserved for the fallback"
    );

    // Text-only: the handler short-circuits the whole media path.
    svc.generate(request_with(vec![]))
        .await
        .expect("a text-only request must be served");
    let per_request_media_lines = exposition(&registry)
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter(|line| line.starts_with("max_media_"))
        .filter(|line| !line.starts_with("max_media_pool_threads"))
        .count();
    assert_eq!(
        per_request_media_lines, 0,
        "a text-only request must record nothing from max.media.*"
    );

    // One item over gemma4's cap of 16.
    let over_cap: Vec<MediaItem> = std::iter::repeat_with(image_item).take(17).collect();
    assert_eq!(
        svc.generate(request_with(over_cap))
            .await
            .expect_err("17 items is over the cap")
            .code(),
        tonic::Code::InvalidArgument
    );

    let mut url_item = image_item();
    url_item.payload = Some(engine_proto::media_item::Payload::Url("http://x".into()));
    assert_eq!(
        svc.generate(request_with(vec![url_item]))
            .await
            .expect_err("url payloads are not fetched")
            .code(),
        tonic::Code::Unimplemented
    );

    let mut no_payload = image_item();
    no_payload.payload = None;
    svc.generate(request_with(vec![no_payload]))
        .await
        .expect_err("an item with no payload is invalid");

    let mut unknown = image_item();
    unknown.modality = engine_proto::MediaModality::Unspecified as i32;
    svc.generate(request_with(vec![unknown]))
        .await
        .expect_err("an unspecified modality is invalid");

    let reject = "max_media_ingress_reject_count_total";
    assert_eq!(
        sample(&registry, reject, "reason=\"too_many_items\""),
        Some(1.0)
    );
    assert_eq!(
        sample(&registry, reject, "reason=\"url_unimplemented\""),
        Some(1.0)
    );
    assert_eq!(
        sample(&registry, reject, "reason=\"missing_payload\""),
        Some(1.0)
    );
    assert_eq!(
        sample(&registry, reject, "reason=\"unknown_modality\""),
        Some(1.0)
    );

    // Four media-bearing requests reached the converter: 17 + 1 + 1 + 1.
    assert_eq!(
        sample(&registry, "max_media_items_per_request_count", ""),
        Some(4.0)
    );
    assert_eq!(
        sample(&registry, "max_media_items_per_request_sum", ""),
        Some(20.0)
    );
    // Three at or below the 16-item cap, and the over-cap one above it: the
    // property that dies if the record moves after the cap check.
    assert_eq!(
        sample(&registry, "max_media_items_per_request_bucket", "le=\"16\""),
        Some(3.0)
    );

    // Every one of these requests died in the converter, before the modality
    // counts exist, so nothing reached the per-item instruments.
    assert_eq!(sample(&registry, "max_media_items_total", ""), None);
    assert_eq!(
        sample(&registry, "max_media_item_size_bytes_count", ""),
        None
    );

    // --- Past the converter, onto the pool ---------------------------------
    // The engine behind this service has no vision path, so a well-formed
    // request still fails -- but only after every media instrument has fired.
    let png = png_bytes();
    let png_len = f64::from(u32::try_from(png.len()).unwrap());
    svc.generate(media_request(
        prompt_with_image_run(),
        vec![keyed_item(png)],
    ))
    .await
    .expect_err("the fake engine serves no media");

    // Undecodable bytes and a decompression bomb must land on different
    // reasons: that split is the whole point of the reason set.
    svc.generate(media_request(
        prompt_with_image_run(),
        vec![keyed_item(vec![0u8; 8])],
    ))
    .await
    .expect_err("garbage bytes are not an image");
    svc.generate(media_request(
        prompt_with_image_run(),
        vec![keyed_item(png_header(100_000, 100_000))],
    ))
    .await
    .expect_err("10 gigapixels is over the bomb guard");

    assert_eq!(
        sample(&registry, "max_media_items_total", "modality=\"image\""),
        Some(3.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_media_item_size_bytes_count",
            "modality=\"image\""
        ),
        Some(3.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_media_item_size_bytes_sum",
            "modality=\"image\""
        ),
        Some(png_len + 8.0 + 33.0)
    );
    // All three were timed, including the two that failed inside the
    // preprocessor: the failures are the expensive ones an operator hunts, so
    // the timer must not be gated on success.
    assert_eq!(
        sample(
            &registry,
            "max_media_image_prepare_time_milliseconds_count",
            ""
        ),
        Some(3.0)
    );
    // All three reached the pool, so all three waited for a worker and all
    // three ran a preprocess job -- and both timers carry the request's
    // modality, which is what makes them subtractable from
    // prefill_wait{modality="image"} on a deployment that also serves video.
    let image = "modality=\"image\"";
    assert_eq!(
        sample(&registry, "max_media_queue_wait_milliseconds_count", image),
        Some(3.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_media_request_preprocess_time_milliseconds_count",
            image
        ),
        Some(3.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_media_queue_wait_milliseconds_count",
            "modality=\"video\""
        ),
        None,
        "an image-only run must not create a video series"
    );
    let ingest = "max_media_ingest_error_count_total";
    assert_eq!(
        sample(&registry, ingest, "reason=\"decode_failed\""),
        Some(1.0)
    );
    assert_eq!(
        sample(&registry, ingest, "reason=\"pixel_budget_exceeded\""),
        Some(1.0)
    );

    // --- The per-format decode pair ----------------------------------------
    // One decode reached the codec, and it was a PNG. The two failures never
    // got that far, so they are in neither term of the ratio.
    let png_tag = "format=\"png\"";
    assert_eq!(
        sample(&registry, "max_media_image_decodes_total", png_tag),
        Some(1.0)
    );
    let decode_ms = sample(&registry, "max_media_image_decode_ms_total", png_tag)
        .expect("a decoded image contributes codec milliseconds");
    let prepare_ms = sample(
        &registry,
        "max_media_image_prepare_time_milliseconds_sum",
        "",
    )
    .expect("the same image contributes a prepare sample");
    assert!(decode_ms > 0.0, "the codec cannot take zero time");
    assert!(
        decode_ms < prepare_ms,
        "codec {decode_ms} ms must be a proper part of the {prepare_ms} ms prepare",
    );

    // The per-request timer is a drop guard, so it must still measure the
    // job rather than an empty scope: these three requests carried one item
    // each, so the whole-job total has to contain the per-item total.
    let request_ms = sample(
        &registry,
        "max_media_request_preprocess_time_milliseconds_sum",
        image,
    )
    .expect("three jobs ran on the pool");
    assert!(
        request_ms >= prepare_ms,
        "whole-job {request_ms} ms must contain the {prepare_ms} ms of per-item work",
    );

    // The label can only ever be one of the six the allow-list admits: a
    // format off it is refused before anything decodes.
    let allowed = ["jpeg", "png", "gif", "webp", "bmp", "tiff"];
    for line in exposition(&registry)
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        if let Some((_, rest)) = line.split_once("format=\"")
            && let Some((value, _)) = rest.split_once('"')
        {
            assert!(allowed.contains(&value), "unexpected format label {value}");
        }
    }
}
