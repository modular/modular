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
use std::{
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use embedding_pull::{EmbeddingLookup, Lookup};
use engine_core::{
    Dtype, RuntimeBridge,
    media_ingest::test_support::{FixedPreprocessor, FixedVideo},
    test_util::{FakeBridge, FakeTensorMeta},
    vision_plan::test_plans,
};
use engine_disagg::{LoopbackFabric, LoopbackTransport};
use engine_encoder::{
    Counters, Drained, ReadyCounters, Service, UrlFetcher, Waiting, WarmUpError, drain, encode_job,
    handles::{Exporter, LazyExporter},
    router, serve_tower,
    store::Store,
    warm_up,
};
use engine_rt::{PlannedVisionEncoder, vision_executor::VisionEncoder};
use serde_json::{Value, json};
use tokio::{
    net::TcpListener,
    sync::{Semaphore, mpsc},
};
use tower::ServiceExt;

const IMAGE: &[u8] =
    include_bytes!("../../vision-preprocess/testdata/minimax_m3/noise_rgb_112x112.png");

const MODEL: &str = "google/gemma-4-31B-it";

/// Gemma 4 encoder inputs of `rows` rows, each pooling 9 patches.
fn gemma4_rows(rows: usize) -> engine_core::vision_plan::VisionInputs {
    test_plans::gemma4_item(rows * 9, &vec![0; rows * 9], rows, 9)
}

/// A `profile` image pipeline whose every item has the rows the service
/// sizes a 112-px image at, under `hint`.
fn images_112(profile: &str, hint: Option<i64>) -> FixedPreprocessor {
    let profile = multimodal::profile(profile).unwrap();
    let layout = profile.image_layout(112, 112, hint).unwrap();
    let merge = profile.vision().merge_size;
    FixedPreprocessor::new(
        layout.token_count as usize,
        (layout.grid_h / merge, layout.grid_w / merge),
    )
}

/// Gemma 4's 112-px images, refusing what the production decoder refuses.
fn gemma4_images() -> FixedPreprocessor {
    FixedPreprocessor {
        inputs: gemma4_rows,
        decode: multimodal::profile("gemma4"),
        ..images_112("gemma4", None)
    }
}

/// A per-frame video pipeline with a fixed plan: frames `0..frames`, each
/// `rows` rows of encoder inputs. It samples nothing and lays nothing out;
/// the service's video handling is what these tests exercise.
#[derive(Clone, Copy)]
struct FixedFrames {
    frames: usize,
    rows: usize,
}

impl FixedFrames {
    fn item(&self) -> engine_core::PreparedImageItem {
        engine_core::PreparedImageItem {
            source: engine_core::EmbeddingSource::Inputs(Arc::new(gemma4_rows(self.rows))),
            num_soft_tokens: self.rows,
            merged_grid: (1, u32::try_from(self.rows).unwrap()),
            positions: None,
            decode_time: Duration::ZERO,
        }
    }

    fn items(&self) -> Vec<(usize, engine_core::PreparedImageItem)> {
        (0..self.frames).map(|i| (i, self.item())).collect()
    }
}

impl engine_core::FrameItemPreprocessor for FixedFrames {
    fn plan_frames(
        &self,
        bytes: &[u8],
    ) -> Result<vision_preprocess::FrameClipPlan, vision_preprocess::PreprocessError> {
        Ok(vision_preprocess::FrameClipPlan {
            metadata: multimodal::parse_mp4_metadata(bytes)
                .map_err(|e| vision_preprocess::PreprocessError::Decode(e.to_string()))?,
            indices: (0..self.frames).collect(),
            tokens_per_run: self.rows,
        })
    }

    fn prepare_planned_frames(
        &self,
        _: &[u8],
        _: &vision_preprocess::FrameClipPlan,
    ) -> Result<Vec<(usize, engine_core::PreparedImageItem)>, vision_preprocess::PreprocessError>
    {
        Ok(self.items())
    }

    fn prepare_frames(
        &self,
        _: &[u8],
        _: usize,
    ) -> Result<Vec<(usize, engine_core::PreparedImageItem)>, vision_preprocess::PreprocessError>
    {
        Ok(self.items())
    }
}

impl engine_core::VideoItemPreprocessor for FixedFrames {
    fn pipeline(&self) -> engine_core::VideoPipeline<'_> {
        engine_core::VideoPipeline::PerFrame(self)
    }
}

/// `VIDEO` as 16 frames of 64 rows.
fn video_frames() -> FixedFrames {
    FixedFrames {
        frames: 16,
        rows: 64,
    }
}

/// MiniMax-M3's 112-px images at the 448-px hint, and its clips one item
/// per segment.
fn minimax_m3() -> FixedPreprocessor {
    FixedPreprocessor {
        video: FixedVideo::Segments(multimodal::profile("minimax-m3").unwrap()),
        ..images_112("minimax-m3", Some(448))
    }
}

/// A 112-px PNG of one `shade`, so each shade keys differently.
fn shade_png(shade: u8) -> Vec<u8> {
    let image = image::RgbImage::from_pixel(112, 112, image::Rgb([shade, 7, 9]));
    let mut out = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut out, image::ImageFormat::Png)
        .unwrap();
    out.into_inner()
}

/// The encoder of Gemma 4's vision graph, as MAX exports it, over `bridge`'s
/// sentinel handles.
fn gemma_encoder(bridge: &mut FakeBridge) -> PlannedVisionEncoder {
    let compiled = bridge.load_mef("fake.mef");
    let model = bridge.init_mef(&compiled);
    let plan = Arc::new(test_plans::plan("gemma4", 4));
    PlannedVisionEncoder::new(bridge, compiled, model, plan)
}

fn service() -> (Arc<Service>, mpsc::Receiver<engine_encoder::Job>) {
    let (queue, jobs) = mpsc::channel(1);
    (
        Arc::new(Service {
            video: engine_encoder::video::VideoState::default(),
            store: Arc::new(Store::new(
                1_000_000,
                Duration::from_mins(1),
                Duration::from_mins(10),
            )),
            queue,
            preprocessor: Arc::new(gemma4_images()),
            hidden: 4,
            model: MODEL.into(),
            data_endpoint: "127.0.0.1:8091".into(),
            control_endpoint: "127.0.0.1:8090".into(),
            ready: true.into(),
            draining: false.into(),
            counters: Counters::default(),
            inflight: Arc::new(Semaphore::new(4)),
            max_inflight: 4,
            compat: [0xab; 32],
            exporter: None,
            profile: multimodal::profile("gemma4"),
            waiting: Waiting::default(),
            ready_counters: ReadyCounters::default(),
            fetcher: None,
        }),
        jobs,
    )
}

async fn post(service: Arc<Service>, path: &str, body: Value) -> axum::response::Response {
    router(service)
        .oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
}

fn ensure_body(key: i64) -> Value {
    ensure_body_for("req", key)
}

fn ensure_body_for(request_id: &str, key: i64) -> Value {
    json!({"request_id": request_id, "model": MODEL,
           "items": [{"content_key": key, "data": STANDARD.encode(IMAGE)}]})
}

async fn get(service: Arc<Service>, path: &str) -> axum::response::Response {
    router(service)
        .oneshot(Request::get(path).body(Body::empty()).unwrap())
        .await
        .unwrap()
}

async fn metrics_text(service: Arc<Service>) -> String {
    let response = get(service, "/metrics").await;
    String::from_utf8(
        to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap()
}

async fn json_of(response: axum::response::Response) -> Value {
    serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap()
}

#[tokio::test]
async fn mismatch_is_rejected_and_malformed_body_is_400() {
    let (service, mut jobs) = service();
    let response = post(
        service.clone(),
        "/v1/embeddings/ensure",
        ensure_body(multimodal::content_key(IMAGE, 0).wrapping_add(1)),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
    assert_eq!(body["results"][0]["state"], "rejected");
    assert_eq!(body["results"][0]["reason"], "content_key mismatch");
    assert!(jobs.try_recv().is_err());
    assert_eq!(
        post(service, "/v1/embeddings/ensure", json!({}))
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
}

const QUEUED_FOR: Duration = Duration::from_millis(300);
const BEFORE_QUEUE: Duration = Duration::from_millis(200);

/// The instants around one image's encode in [`encoded_image_timed`]: its
/// backdated arrival and queueing, its preprocessing time, and the test's
/// clock just before and just after `encode_job`.
struct EncodeWindow {
    received: std::time::Instant,
    preprocess: Duration,
    queued: std::time::Instant,
    before: std::time::Instant,
    after: std::time::Instant,
}

async fn encoded_image() -> (Arc<Service>, i64, Arc<[u8]>) {
    let (service, key, expected, _) = encoded_image_timed().await;
    (service, key, expected)
}

async fn encoded_image_timed() -> (Arc<Service>, i64, Arc<[u8]>, EncodeWindow) {
    let (service, mut jobs) = service();
    let key = multimodal::content_key(IMAGE, 0);
    let response = post(service.clone(), "/v1/embeddings/ensure", ensure_body(key)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
    assert_eq!(body["results"][0]["state"], "accepted");
    let mut job = jobs.recv().await.unwrap();
    assert!(job.received + job.preprocess <= job.queued);
    // Backdated so the queue wait and the time before queueing each have a
    // known minimum.
    job.queued -= QUEUED_FOR;
    job.received -= QUEUED_FOR + BEFORE_QUEUE;
    let mut bridge = FakeBridge::new().with_execute_recording();
    let mut encoder = gemma_encoder(&mut bridge);
    let bytes = vec![0x35; usize::try_from(job.parts[0].meta.byte_len().unwrap()).unwrap()];
    bridge.set_map_lookup("output0", 999);
    bridge.set_tensor_meta(
        999,
        FakeTensorMeta {
            dtype: Dtype::Bfloat16,
            num_elements: bytes.len() / 2,
            data: bytes.clone(),
        },
    );
    let expected = encoder
        .encode_misses(&mut bridge, 0, &[&job.parts[0].source])
        .per_image
        .remove(0);
    let before = std::time::Instant::now();
    encode_job(
        &mut bridge,
        &mut encoder,
        &service.store,
        &service.counters.timings,
        &job,
    );
    let window = EncodeWindow {
        received: job.received,
        preprocess: job.preprocess,
        queued: job.queued,
        before,
        after: std::time::Instant::now(),
    };
    assert_eq!(&*expected, bytes);
    assert_eq!(
        post(service.clone(), "/v1/embeddings/ensure", ensure_body(key))
            .await
            .status(),
        StatusCode::OK
    );
    assert!(jobs.try_recv().is_err());
    assert_eq!(service.counters.hits.load(Ordering::Relaxed), 1);
    assert_eq!(
        post(
            service.clone(),
            "/v1/embeddings/release",
            json!({"request_id":"req"})
        )
        .await
        .status(),
        StatusCode::NO_CONTENT
    );
    (service, key, expected, window)
}

/// The one sample of label-free histogram `name` in `text`, in microseconds.
///
/// # Panics
///
/// Unless `name` has exactly one sample and every cumulative bucket, `+Inf`
/// included, holds it exactly when its bound covers it.
fn one_bucketed_sample_us(text: &str, name: &str) -> u64 {
    let count = format!("{name}_count 1");
    assert!(
        text.lines().any(|l| l == count),
        "missing `{count}` in\n{text}"
    );
    let sum = text
        .lines()
        .find_map(|l| l.strip_prefix(&format!("{name}_sum ")))
        .unwrap_or_else(|| panic!("no `{name}_sum` in\n{text}"));
    // Rendered as milliseconds with three decimals: whole microseconds.
    let (ms, frac) = sum
        .split_once('.')
        .unwrap_or_else(|| panic!("{name}_sum {sum}"));
    assert_eq!(frac.len(), 3, "{name}_sum {sum}");
    let us = ms.parse::<u64>().unwrap() * 1_000 + frac.parse::<u64>().unwrap();
    let prefix = format!("{name}_bucket{{le=\"");
    let (mut buckets, mut infinite) = (0, false);
    for line in text.lines().filter_map(|l| l.strip_prefix(&prefix)) {
        let (bound, count) = line
            .split_once("\"} ")
            .unwrap_or_else(|| panic!("bad `{name}` bucket: {line}"));
        let covered = bound == "+Inf"
            || us
                <= bound
                    .parse::<u64>()
                    .unwrap_or_else(|_| panic!("bad `{name}` bound: {line}"))
                    * 1_000;
        assert_eq!(
            count,
            if covered { "1" } else { "0" },
            "{name} le={bound} for {us} us"
        );
        infinite |= bound == "+Inf";
        buckets += 1;
    }
    assert!(
        infinite && buckets > 1,
        "`{name}` buckets cut short in\n{text}"
    );
    us
}

/// A failed encode is not a per-image timing sample: the image is answered
/// `failed` instead.
#[tokio::test]
async fn a_failed_encode_records_no_per_image_timings() {
    let (service, mut jobs) = service();
    let key = multimodal::content_key(IMAGE, 0);
    let response = post(service.clone(), "/v1/embeddings/ensure", ensure_body(key)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let job = jobs.recv().await.unwrap();
    // No output tensor is mapped, so the encode yields no rows.
    let mut bridge = FakeBridge::new();
    let mut encoder = gemma_encoder(&mut bridge);
    encode_job(
        &mut bridge,
        &mut encoder,
        &service.store,
        &service.counters.timings,
        &job,
    );
    assert!(matches!(
        service.store.wait_ready(key).await,
        Lookup::Failed | Lookup::Unknown
    ));
    let timings = &service.counters.timings;
    for histogram in [
        &timings.preprocess,
        &timings.queue_wait,
        &timings.encode,
        &timings.residence,
    ] {
        assert_eq!(histogram.count(), 0);
    }
}

#[tokio::test]
async fn ensured_image_matches_local_encoder_bytes() {
    let (service, key, expected) = encoded_image().await;
    let Lookup::Ready(meta, bytes) = service.store.wait_ready(key).await else {
        panic!("encoded image is not ready");
    };
    assert_eq!(meta.hidden, 4);
    assert_eq!(bytes, expected);
}

#[tokio::test]
async fn an_ensured_image_publishes_its_encode_timings_and_ensure_durations() {
    let (service, _, _, window) = encoded_image_timed().await;
    let timings = &service.counters.timings;
    assert_eq!(timings.queue_wait.count(), 1);
    assert_eq!(timings.encode.count(), 1);
    let text = metrics_text(Arc::clone(&service)).await;
    let queue_wait = "mach_encoder_encode_queue_wait_milliseconds";
    let encode = "mach_encoder_encode_milliseconds";
    for line in [
        // The backdated queue wait is past 250 ms however fast the test runs.
        format!("{queue_wait}_bucket{{le=\"250\"}} 0"),
        format!("{queue_wait}_count 1"),
        format!("{encode}_count 1"),
        r#"mach_encoder_ensure_duration_milliseconds_count{endpoint="ensure",cache="miss"} 1"#
            .to_owned(),
        r#"mach_encoder_ensure_duration_milliseconds_count{endpoint="ensure",cache="hit"} 1"#
            .to_owned(),
        r#"mach_encoder_ensure_duration_milliseconds_count{endpoint="ensure",cache="partial"} 0"#
            .to_owned(),
    ] {
        assert!(
            text.lines().any(|l| l == line),
            "missing `{line}` in\n{text}"
        );
    }
    // An ensure that admits no image is not timed, so it has no series.
    assert!(!text.contains(r#"cache="none""#), "{text}");
    let queue_us = one_bucketed_sample_us(&text, queue_wait);
    let encode_us = one_bucketed_sample_us(&text, encode);
    let preprocess_us = one_bucketed_sample_us(&text, "mach_encoder_preprocess_milliseconds");
    let residence_us = one_bucketed_sample_us(&text, "mach_encoder_image_residence_milliseconds");
    // Each sample is bounded by the instants the test took around the
    // encode, so the checks hold however slow the machine is.
    let us = |d: Duration| u64::try_from(d.as_micros()).unwrap();
    let encode_window = us(window.after - window.before);
    assert!(
        (us(window.before - window.queued)..=us(window.after - window.queued)).contains(&queue_us),
        "{queue_us}"
    );
    assert!(queue_us >= us(QUEUED_FOR), "{queue_us}");
    assert!(encode_us <= encode_window, "{encode_us} > {encode_window}");
    assert!(
        (us(window.before - window.received)..=us(window.after - window.received))
            .contains(&residence_us),
        "{residence_us}"
    );
    // The queue wait ends where the encode starts, and the encode where the
    // residence does, so residence less queue wait and encode is the time
    // before queueing: the backdated part, then the preprocessing and the
    // admission work around it.
    // Flooring each sample to whole microseconds can only raise the
    // difference, by at most one per subtracted sample.
    let before_queue = residence_us - queue_us - encode_us;
    let expected = us(window.queued - window.received);
    assert!(
        (expected..=expected + 2).contains(&before_queue),
        "{before_queue} us before queueing, expected {expected}"
    );
    assert_eq!(preprocess_us, us(window.preprocess));
    let bytes = text
        .lines()
        .find_map(|l| l.strip_prefix("mach_encoder_ensure_request_bytes_total "))
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap();
    assert!(bytes > 2 * IMAGE.len() as u64, "{bytes}");
}

#[tokio::test]
async fn ensured_image_is_pullable_with_local_encoder_bytes() {
    let (service, key, expected) = encoded_image().await;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = listener.local_addr().unwrap().to_string();
    let server = tokio::spawn(embedding_pull::serve(
        listener,
        service.store.clone(),
        embedding_pull::ServeLimits::with_encode_wait(Duration::from_secs(2)),
        [1; 32],
    ));
    let pulled = embedding_pull::pull(&endpoint, key, &[1; 32], 1_000_000, Duration::from_secs(3))
        .await
        .unwrap();
    assert_eq!(pulled.bytes, expected);
    server.abort();
}

#[tokio::test]
async fn readiness_and_queue_overload_return_503_with_retry_after() {
    let (service, _jobs) = service();
    service.ready.store(false, Ordering::Release);
    let ready = router(service.clone())
        .oneshot(Request::get("/readyz").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(ready.status(), StatusCode::SERVICE_UNAVAILABLE);
    let unavailable = post(service.clone(), "/v1/embeddings/ensure", ensure_body(0)).await;
    assert_eq!(unavailable.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(unavailable.headers()["retry-after"], "1");
    // Named, so a router takes it as an encoder it cannot use, not a busy one.
    assert_eq!(
        unavailable.headers()[engine_encoder::REFUSAL_HEADER],
        "not_ready"
    );
    service.ready.store(true, Ordering::Release);
    // A full encode queue rejects the item; the ensure itself still answers.
    let reservation = service.queue.reserve().await.unwrap();
    let full = post(
        service.clone(),
        "/v1/embeddings/ensure",
        ensure_body(multimodal::content_key(IMAGE, 0)),
    )
    .await;
    assert_eq!(full.status(), StatusCode::OK);
    let body = json_of(full).await;
    assert_eq!(body["results"][0]["state"], "rejected");
    assert_eq!(body["results"][0]["reason"], "encode queue full");
    drop(reservation);
}

#[tokio::test]
async fn an_ensure_for_another_model_is_refused() {
    let (service, mut jobs) = service();
    let mut body = ensure_body(multimodal::content_key(IMAGE, 0));
    body["model"] = json!("moonshotai/Kimi-K3");
    let response = post(service, "/v1/embeddings/ensure", body).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(jobs.try_recv().is_err());
}

#[tokio::test]
async fn the_reply_names_this_instance_for_the_release() {
    let (service, _jobs) = service();
    let response = post(
        service,
        "/v1/embeddings/ensure",
        ensure_body(multimodal::content_key(IMAGE, 0)),
    )
    .await;
    let body = json_of(response).await;
    assert_eq!(body["control_endpoint"], "127.0.0.1:8090");
    assert_eq!(body["data_endpoint"], "127.0.0.1:8091");
}

#[tokio::test]
async fn an_ensure_landing_after_its_release_pins_nothing() {
    let (service, mut jobs) = service();
    let released = post(
        service.clone(),
        "/v1/embeddings/release",
        json!({"request_id": "late"}),
    )
    .await;
    assert_eq!(released.status(), StatusCode::NO_CONTENT);
    let response = post(
        service,
        "/v1/embeddings/ensure",
        ensure_body_for("late", multimodal::content_key(IMAGE, 0)),
    )
    .await;
    let body = json_of(response).await;
    assert_eq!(body["results"][0]["state"], "rejected");
    assert_eq!(body["results"][0]["reason"], "request already released");
    assert!(jobs.try_recv().is_err());
}

#[tokio::test]
async fn metrics_publish_the_compat_digest_and_admission_counts() {
    let (service, _jobs) = service();
    service.ready.store(false, Ordering::Release);
    let refused = post(service.clone(), "/v1/embeddings/ensure", ensure_body(0)).await;
    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    service.ready.store(true, Ordering::Release);
    let reservation = service.queue.reserve().await.unwrap();
    post(
        service.clone(),
        "/v1/embeddings/ensure",
        ensure_body(multimodal::content_key(IMAGE, 0)),
    )
    .await;

    let response = router(service.clone())
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let text = String::from_utf8(
        to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let digest = "ab".repeat(32);
    for line in [
        format!("mach_encoder_compat_info{{digest=\"{digest}\",model=\"{MODEL}\"}} 1"),
        "mach_encoder_ready 1".to_owned(),
        "mach_encoder_ensure_items_total{outcome=\"rejected\"} 1".to_owned(),
        r#"mach_encoder_ensures_overloaded_total{reason="not_ready"} 1"#.to_owned(),
        r#"mach_encoder_ensures_overloaded_total{reason="inflight_full"} 0"#.to_owned(),
        r#"mach_encoder_ensures_overloaded_total{reason="draining"} 0"#.to_owned(),
        "mach_encoder_draining 0".to_owned(),
        "mach_encoder_encode_queue_jobs 1".to_owned(),
        "mach_encoder_encode_queue_capacity 1".to_owned(),
        "mach_encoder_max_inflight_ensures 4".to_owned(),
        "mach_encoder_store_budget_bytes 1000000".to_owned(),
    ] {
        assert!(
            text.lines().any(|l| l == line),
            "missing `{line}` in\n{text}"
        );
    }
    drop(reservation);
}

#[tokio::test]
async fn a_full_inflight_pool_is_counted_apart_from_startup() {
    let (service, _jobs) = service();
    let held = Arc::clone(&service.inflight)
        .acquire_many_owned(4)
        .await
        .unwrap();
    let refused = post(service.clone(), "/v1/embeddings/ensure", ensure_body(0)).await;
    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        refused.headers()[engine_encoder::REFUSAL_HEADER],
        "inflight_full"
    );
    drop(held);
    let text = metrics_text(service).await;
    for line in [
        r#"mach_encoder_ensures_overloaded_total{reason="not_ready"} 0"#,
        r#"mach_encoder_ensures_overloaded_total{reason="inflight_full"} 1"#,
    ] {
        assert!(
            text.lines().any(|l| l == line),
            "missing `{line}` in\n{text}"
        );
    }
}

#[tokio::test]
async fn a_draining_encoder_refuses_ensures_but_serves_pulls_and_releases() {
    let (service, key, expected) = encoded_image().await;
    // A request that pinned the image before shutdown started.
    let pinned = post(
        service.clone(),
        "/v1/embeddings/ensure",
        ensure_body_for("before", key),
    )
    .await;
    assert_eq!(json_of(pinned).await["results"][0]["state"], "accepted");

    let draining = tokio::spawn({
        let service = Arc::clone(&service);
        async move { drain(&service, Duration::from_secs(30)).await }
    });
    while !service.draining.load(Ordering::Acquire) {
        tokio::task::yield_now().await;
    }
    assert_eq!(
        get(service.clone(), "/readyz").await.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    let refused = post(
        service.clone(),
        "/v1/embeddings/ensure",
        ensure_body_for("after", key),
    )
    .await;
    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(refused.headers()["retry-after"], "1");
    assert_eq!(
        refused.headers()[engine_encoder::REFUSAL_HEADER],
        "draining"
    );
    let text = metrics_text(service.clone()).await;
    for line in [
        r#"mach_encoder_ensures_overloaded_total{reason="draining"} 1"#,
        "mach_encoder_draining 1",
    ] {
        assert!(
            text.lines().any(|l| l == line),
            "missing `{line}` in\n{text}"
        );
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = listener.local_addr().unwrap().to_string();
    let server = tokio::spawn(embedding_pull::serve(
        listener,
        service.store.clone(),
        embedding_pull::ServeLimits::with_encode_wait(Duration::from_secs(2)),
        [1; 32],
    ));
    let pulled = embedding_pull::pull(&endpoint, key, &[1; 32], 1_000_000, Duration::from_secs(3))
        .await
        .unwrap();
    assert_eq!(pulled.bytes, expected);
    assert!(!draining.is_finished(), "drained with a pin outstanding");

    assert_eq!(
        post(
            service.clone(),
            "/v1/embeddings/release",
            json!({"request_id": "before"})
        )
        .await
        .status(),
        StatusCode::NO_CONTENT
    );
    let drained = tokio::time::timeout(Duration::from_secs(5), draining)
        .await
        .expect("the drain outlived its last pin")
        .unwrap();
    assert_eq!(
        drained,
        Drained {
            ensures_at_start: 0,
            pinned_at_start: 1,
            ensures_at_end: 0,
            pinned_at_end: 0,
            leases_at_start: 0,
            leases_at_end: 0,
            timed_out: false,
        }
    );
    server.abort();
}

#[tokio::test]
async fn a_drain_ends_at_its_deadline_with_pins_outstanding() {
    let (service, _jobs) = service();
    let response = post(
        service.clone(),
        "/v1/embeddings/ensure",
        ensure_body(multimodal::content_key(IMAGE, 0)),
    )
    .await;
    assert_eq!(json_of(response).await["results"][0]["state"], "accepted");
    let drained = tokio::time::timeout(
        Duration::from_secs(5),
        drain(&service, Duration::from_millis(250)),
    )
    .await
    .expect("the drain ignored its deadline");
    assert_eq!(
        drained,
        Drained {
            ensures_at_start: 0,
            pinned_at_start: 1,
            ensures_at_end: 0,
            pinned_at_end: 1,
            leases_at_start: 0,
            leases_at_end: 0,
            timed_out: true,
        }
    );
}

#[tokio::test]
async fn a_drain_with_nothing_pinned_ends_at_once() {
    let (service, _jobs) = service();
    let drained = tokio::time::timeout(
        Duration::from_millis(50),
        drain(&service, Duration::from_secs(30)),
    )
    .await
    .expect("an idle drain waited");
    assert!(!drained.timed_out);
    assert_eq!(drained.pinned_at_start, 0);
}

/// An ensure whose body is half sent over a real connection, holding its
/// admission permit, with the rest of its bytes.
async fn ensure_mid_body(service: &Arc<Service>) -> (tokio::net::TcpStream, Vec<u8>) {
    use tokio::io::AsyncWriteExt;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(axum::serve(listener, router(Arc::clone(service))).into_future());
    let body = ensure_body(multimodal::content_key(IMAGE, 0)).to_string();
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST /v1/embeddings/ensure HTTP/1.1\r\nhost: {addr}\r\n\
         content-type: application/json\r\ncontent-length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    let (first, rest) = body.as_bytes().split_at(body.len() / 2);
    stream.write_all(first).await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while service.inflight.available_permits() == service.max_inflight {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the ensure never took its permit");
    (stream, rest.to_vec())
}

#[tokio::test]
async fn a_drain_waits_for_an_ensure_still_reading_its_body() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let (service, _jobs) = service();
    let (mut stream, rest) = ensure_mid_body(&service).await;
    let draining = tokio::spawn({
        let service = Arc::clone(&service);
        async move { drain(&service, Duration::from_secs(30)).await }
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        !draining.is_finished(),
        "drained with an ensure mid-body and nothing pinned yet"
    );

    stream.write_all(&rest).await.unwrap();
    let mut reply = Vec::new();
    let mut buf = [0_u8; 4096];
    while !String::from_utf8_lossy(&reply).contains("\"results\"") {
        let n = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf))
            .await
            .expect("no reply to the ensure")
            .unwrap();
        assert_ne!(n, 0, "connection closed before the reply");
        reply.extend_from_slice(&buf[..n]);
    }
    let reply = String::from_utf8_lossy(&reply);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(reply.contains("\"accepted\""), "{reply}");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        !draining.is_finished(),
        "drained with the ensure's pin held"
    );

    store_release(&service, "req").await;
    let drained = tokio::time::timeout(Duration::from_secs(5), draining)
        .await
        .expect("the drain outlived the ensure and its pin")
        .unwrap();
    assert_eq!(
        drained,
        Drained {
            ensures_at_start: 1,
            pinned_at_start: 0,
            ensures_at_end: 0,
            pinned_at_end: 0,
            leases_at_start: 0,
            leases_at_end: 0,
            timed_out: false,
        }
    );
}

#[tokio::test]
async fn a_drain_stops_waiting_for_a_stalled_ensure_at_its_deadline() {
    let (service, _jobs) = service();
    let (_stream, _rest) = ensure_mid_body(&service).await;
    let drained = tokio::time::timeout(
        Duration::from_secs(5),
        drain(&service, Duration::from_millis(250)),
    )
    .await
    .expect("the drain ignored its deadline");
    assert_eq!(
        drained,
        Drained {
            ensures_at_start: 1,
            pinned_at_start: 0,
            ensures_at_end: 1,
            pinned_at_end: 0,
            leases_at_start: 0,
            leases_at_end: 0,
            timed_out: true,
        }
    );
}

async fn store_release(service: &Arc<Service>, request_id: &str) {
    assert_eq!(
        post(
            Arc::clone(service),
            "/v1/embeddings/release",
            json!({"request_id": request_id})
        )
        .await
        .status(),
        StatusCode::NO_CONTENT
    );
}

/// A service whose exporter mints handles over a loopback transport.
fn service_with_exporter() -> (
    Arc<Service>,
    mpsc::Receiver<engine_encoder::Job>,
    Arc<Exporter>,
) {
    let (mut service, jobs) = service();
    // SAFETY: no test posts a read through this transport.
    let transport = unsafe { LoopbackTransport::new(LoopbackFabric::new(), 1) };
    let exporter = Exporter::new(
        Arc::new(transport),
        Duration::from_mins(2),
        Duration::from_secs(5),
    )
    .unwrap();
    Arc::get_mut(&mut service).unwrap().exporter =
        Some(Arc::new(LazyExporter::built(Arc::clone(&exporter))));
    (service, jobs, exporter)
}

fn ensure_with_handles(key: i64, transport: &str) -> Value {
    let mut body = ensure_body(key);
    body["handles"] = json!({"schema": 1, "transport": transport, "lease_ms": 30_000,
                             "wait_ms": 5_000});
    body
}

#[tokio::test]
async fn an_ensure_without_handles_gets_the_same_reply_from_an_exporter() {
    let key = multimodal::content_key(IMAGE, 0);
    let (plain, _plain_jobs) = service();
    let (exporting, _jobs, _exporter) = service_with_exporter();
    let reply = |service| async move {
        let response = post(service, "/v1/embeddings/ensure", ensure_body(key)).await;
        to_bytes(response.into_body(), 4096).await.unwrap()
    };
    let (before, after) = (reply(plain.clone()).await, reply(exporting.clone()).await);
    assert_eq!(before, after);
    assert!(!String::from_utf8_lossy(&after).contains("handle"));
    assert!(!metrics_text(plain).await.contains("mach_encoder_leases"));
    let text = metrics_text(exporting).await;
    for line in [
        "mach_encoder_leases 0",
        "mach_encoder_handles_total 0",
        r#"mach_encoder_lease_outcome_total{outcome="released_read"} 0"#,
    ] {
        assert!(
            text.lines().any(|l| l == line),
            "missing `{line}` in\n{text}"
        );
    }
}

#[tokio::test]
async fn an_encode_that_fails_while_handles_wait_is_rejected_without_one() {
    let (service, mut jobs, exporter) = service_with_exporter();
    let key = multimodal::content_key(IMAGE, 0);
    let ensure = tokio::spawn(post(
        service.clone(),
        "/v1/embeddings/ensure",
        ensure_with_handles(key, "loopback"),
    ));
    let job = jobs.recv().await.unwrap();
    service.store.finish(
        job.parts[0].key,
        job.parts[0].generation.as_ref().unwrap(),
        job.parts[0].meta,
        None,
    );
    let reply = json_of(ensure.await.unwrap()).await;
    let item = &reply["results"][0];
    assert_eq!(item["state"], "rejected");
    assert_eq!(item["reason"], "encode failed");
    assert!(item.get("handle").is_none());
    assert_eq!(exporter.leases(), 0);
}

#[tokio::test]
async fn rows_outside_registered_memory_or_another_transport_get_no_handle() {
    let (service, mut jobs, exporter) = service_with_exporter();
    let key = multimodal::content_key(IMAGE, 0);
    // Another backend is refused at once, without waiting for the encode.
    let other = json_of(
        post(
            service.clone(),
            "/v1/embeddings/ensure",
            ensure_with_handles(key, "UCX"),
        )
        .await,
    )
    .await;
    assert_eq!(other["results"][0]["state"], "accepted");
    assert!(other["results"][0].get("handle").is_none());
    let job = jobs.recv().await.unwrap();
    let bytes = vec![1; usize::try_from(job.parts[0].meta.byte_len().unwrap()).unwrap()];
    service.store.finish(
        job.parts[0].key,
        job.parts[0].generation.as_ref().unwrap(),
        job.parts[0].meta,
        Some(Arc::from(bytes)),
    );
    // Heap rows: there is nothing to lease.
    let heap = json_of(
        post(
            service.clone(),
            "/v1/embeddings/ensure",
            ensure_with_handles(key, "loopback"),
        )
        .await,
    )
    .await;
    assert_eq!(heap["results"][0]["state"], "accepted");
    assert!(heap["results"][0].get("handle").is_none());
    assert_eq!(exporter.leases(), 0);
}

#[cfg(feature = "rdma")]
#[tokio::test]
async fn an_ensure_with_handles_leases_the_registered_rows_until_settled() {
    let (mut service, mut jobs, exporter) = service_with_exporter();
    let arena = embedding_pull::rdma::Arena::unregistered(4 << 20).unwrap();
    Arc::get_mut(&mut service).unwrap().store = Arc::new(
        Store::new(1_000_000, Duration::from_mins(1), Duration::from_mins(10))
            .with_arena(Arc::clone(&arena)),
    );
    let key = multimodal::content_key(IMAGE, 0);
    let ensure = tokio::spawn(post(
        service.clone(),
        "/v1/embeddings/ensure",
        ensure_with_handles(key, "loopback"),
    ));
    let job = jobs.recv().await.unwrap();
    let len = usize::try_from(job.parts[0].meta.byte_len().unwrap()).unwrap();
    service.store.finish(
        job.parts[0].key,
        job.parts[0].generation.as_ref().unwrap(),
        job.parts[0].meta,
        Some(Arc::from(vec![7; len])),
    );
    let reply = json_of(ensure.await.unwrap()).await;
    let item = &reply["results"][0];
    assert_eq!(item["state"], "accepted");
    let bytes = STANDARD.decode(item["handle"].as_str().unwrap()).unwrap();
    let handle = engine_disagg::MediaHandle::decode_checked(&bytes).unwrap();
    assert_eq!(handle.backend, "loopback");
    assert_eq!(handle.devices.len(), 1);
    assert_eq!(handle.compat_digest, vec![0xab; 32]);
    assert_eq!(handle.content_key, key);
    assert_eq!((handle.rows, handle.hidden), (job.parts[0].meta.rows, 4));
    let region = handle.region.unwrap();
    assert_eq!(region.len, len as u64);
    assert!(region.addr >= arena.base_addr());
    assert_eq!(region.mem(), engine_disagg::media::MediaMemory::Host);
    assert_eq!(exporter.leases(), 1);
    // A release without `leases` only unpins.
    post(
        service.clone(),
        "/v1/embeddings/release",
        json!({"request_id": "req"}),
    )
    .await;
    assert_eq!(exporter.leases(), 1);
    let settled = post(
        service.clone(),
        "/v1/embeddings/release",
        json!({"request_id": "req", "leases": "settle"}),
    )
    .await;
    assert_eq!(settled.status(), StatusCode::NO_CONTENT);
    assert_eq!(exporter.leases(), 0);
    assert_eq!(exporter.stats().released_rpc, 1);
}

#[cfg(feature = "rdma")]
#[tokio::test]
async fn one_image_twice_in_an_ensure_gets_one_lease_and_one_handle() {
    let (mut service, mut jobs, exporter) = service_with_exporter();
    let arena = embedding_pull::rdma::Arena::unregistered(4 << 20).unwrap();
    Arc::get_mut(&mut service).unwrap().store = Arc::new(
        Store::new(1_000_000, Duration::from_mins(1), Duration::from_mins(10))
            .with_arena(Arc::clone(&arena)),
    );
    let key = multimodal::content_key(IMAGE, 0);
    let mut body = ensure_with_handles(key, "loopback");
    let item = body["items"][0].clone();
    body["items"] = json!([item.clone(), item]);
    let ensure = tokio::spawn(post(service.clone(), "/v1/embeddings/ensure", body));
    let job = jobs.recv().await.unwrap();
    let len = usize::try_from(job.parts[0].meta.byte_len().unwrap()).unwrap();
    service.store.finish(
        job.parts[0].key,
        job.parts[0].generation.as_ref().unwrap(),
        job.parts[0].meta,
        Some(Arc::from(vec![7; len])),
    );
    let reply = json_of(ensure.await.unwrap()).await;
    let results = reply["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    assert!(results[0]["handle"].is_string());
    assert_eq!(results[0]["handle"], results[1]["handle"]);
    assert_eq!(exporter.leases(), 1);
}

#[cfg(feature = "rdma")]
#[tokio::test]
async fn a_release_settling_a_request_still_encoding_leaves_no_lease_behind() {
    let (mut service, mut jobs, exporter) = service_with_exporter();
    let arena = embedding_pull::rdma::Arena::unregistered(4 << 20).unwrap();
    Arc::get_mut(&mut service).unwrap().store = Arc::new(
        Store::new(1_000_000, Duration::from_mins(1), Duration::from_mins(10))
            .with_arena(Arc::clone(&arena)),
    );
    let key = multimodal::content_key(IMAGE, 0);
    let ensure = tokio::spawn(post(
        service.clone(),
        "/v1/embeddings/ensure",
        ensure_with_handles(key, "loopback"),
    ));
    let job = jobs.recv().await.unwrap();
    // The router gave up and settled while the encode still ran.
    let settled = post(
        service.clone(),
        "/v1/embeddings/release",
        json!({"request_id": "req", "leases": "settle"}),
    )
    .await;
    assert_eq!(settled.status(), StatusCode::NO_CONTENT);
    let len = usize::try_from(job.parts[0].meta.byte_len().unwrap()).unwrap();
    service.store.finish(
        job.parts[0].key,
        job.parts[0].generation.as_ref().unwrap(),
        job.parts[0].meta,
        Some(Arc::from(vec![7; len])),
    );
    let reply = json_of(ensure.await.unwrap()).await;
    assert!(reply["results"][0].get("handle").is_none());
    assert_eq!(exporter.leases(), 0);
}

#[tokio::test]
async fn a_release_with_an_unknown_leases_value_is_refused() {
    let (service, _jobs, _exporter) = service_with_exporter();
    let response = post(
        service,
        "/v1/embeddings/release",
        json!({"request_id": "req", "leases": "keep"}),
    )
    .await;
    assert!(response.status().is_client_error());
}

#[cfg(feature = "rdma")]
#[tokio::test]
async fn an_ensure_past_its_deadline_mints_nothing_even_for_ready_rows() {
    let (mut service, mut jobs, exporter) = service_with_exporter();
    let arena = embedding_pull::rdma::Arena::unregistered(4 << 20).unwrap();
    // Release tombstones that age out at once, so only the deadline guards.
    Arc::get_mut(&mut service).unwrap().store = Arc::new(
        Store::new(1_000_000, Duration::from_mins(1), Duration::from_millis(1))
            .with_arena(Arc::clone(&arena)),
    );
    let key = multimodal::content_key(IMAGE, 0);
    let warm = post(
        service.clone(),
        "/v1/embeddings/ensure",
        ensure_body_for("warm", key),
    )
    .await;
    assert_eq!(warm.status(), StatusCode::OK);
    let job = jobs.recv().await.unwrap();
    let len = usize::try_from(job.parts[0].meta.byte_len().unwrap()).unwrap();
    service.store.finish(
        job.parts[0].key,
        job.parts[0].generation.as_ref().unwrap(),
        job.parts[0].meta,
        Some(Arc::from(vec![7; len])),
    );
    // The request was settled, and its tombstones have aged out.
    post(
        service.clone(),
        "/v1/embeddings/release",
        json!({"request_id": "req", "leases": "settle"}),
    )
    .await;
    exporter.drain(std::time::Instant::now() + Duration::from_hours(1));
    tokio::time::sleep(Duration::from_millis(5)).await;
    // Its ensure, admitted late, finds the rows ready but its deadline gone.
    let mut late = ensure_with_handles(key, "loopback");
    late["handles"]["wait_ms"] = json!(0);
    let reply = json_of(post(service.clone(), "/v1/embeddings/ensure", late).await).await;
    assert_eq!(reply["results"][0]["state"], "accepted");
    assert!(reply["results"][0].get("handle").is_none());
    assert_eq!(exporter.leases(), 0);
    // Within its deadline, the same rows get a lease.
    let mut timely = ensure_with_handles(key, "loopback");
    timely["request_id"] = json!("timely");
    let reply = json_of(post(service.clone(), "/v1/embeddings/ensure", timely).await).await;
    assert!(reply["results"][0]["handle"].is_string());
    assert_eq!(exporter.leases(), 1);
}

/// The encoder ends a lease and reuses its span for another image while an
/// engine's read of it is still running: the engine hands those rows to no
/// request.
#[cfg(feature = "rdma")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rows_reused_under_a_running_read_never_reach_a_request() {
    use embedding_pull::rdma::{Arena, HandleExpect, HandleMiss, KvTransport, RdmaPuller};
    use engine_encoder::handles::HandleRows;
    const LEN: usize = 64 * 32 * 2;
    let image = HandleRows {
        content_key: 3,
        rows: 64,
        hidden: 32,
    };
    let expect = HandleExpect {
        key: 3,
        compat: [9; 32],
        rows: 64,
        hidden: 32,
        max_bytes: LEN as u64,
        deadline: tokio::time::Instant::now() + Duration::from_mins(1),
    };
    let fabric = LoopbackFabric::new();
    // SAFETY: reads copy from `arena`, live for the test, into the engine's
    // landing arena.
    let (encoder, engine) = unsafe {
        (
            LoopbackTransport::new(Arc::clone(&fabric), 1),
            Arc::new(LoopbackTransport::new_async(fabric, 1)),
        )
    };
    let exporter = Exporter::new(
        Arc::new(encoder),
        Duration::from_mins(2),
        Duration::from_secs(5),
    )
    .unwrap();
    let rdma = RdmaPuller::new(16 << 20).unwrap();
    rdma.attach_transport(Arc::clone(&engine) as Arc<dyn KvTransport>)
        .unwrap();
    let arena = Arena::unregistered(4 << 20).unwrap();
    let rows = Arc::new(arena.copy_in(&[0xaa; LEN]).unwrap());
    let mint = |request: &str| {
        exporter
            .mint(request, &rows, image, [9; 32], Duration::from_secs(30))
            .unwrap()
    };
    // Warm the encoder until a read by handle lands.
    let mut warm = 0;
    loop {
        match rdma
            .read_handle(&mint(&format!("warm{warm}")), expect)
            .await
        {
            Ok(pulled) => {
                assert_eq!(pulled.row_bytes(), &[0xaa; LEN][..]);
                break;
            }
            Err(HandleMiss::Warming) => {}
            Err(miss) => panic!("{miss:?}"),
        }
        warm += 1;
        assert!(warm < 500, "the encoder never warmed");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let handle = mint("req");
    let addr = engine_disagg::MediaHandle::decode_checked(&handle)
        .unwrap()
        .region
        .unwrap()
        .addr;
    for i in 0..=warm {
        exporter.settle(&format!("warm{i}"));
    }
    // The store evicts the image: only the lease holds its rows now.
    drop(rows);
    let completed = rdma.stats().completed;
    engine.hold_posting(true);
    assert_eq!(
        rdma.read_handle(&handle, expect).await.unwrap_err(),
        HandleMiss::Unread
    );
    // The engine's drop ends the lease, and the span goes back to the arena.
    let until = std::time::Instant::now() + Duration::from_secs(5);
    while (exporter.leases() > 0 || arena.in_use() > 0) && std::time::Instant::now() < until {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!((exporter.leases(), arena.in_use()), (0, 0));
    assert_eq!(exporter.stats().released_drop, 1);
    // Another image takes the same memory, and only then does the read run.
    let reused = arena.copy_in(&[0xbb; LEN]).unwrap();
    assert_eq!(reused.addr(), addr);
    engine.hold_posting(false);
    let until = std::time::Instant::now() + Duration::from_secs(5);
    while rdma.stats().quarantined > 0 && std::time::Instant::now() < until {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let stats = rdma.stats();
    assert_eq!((stats.quarantined, stats.reclaimed), (0, 1));
    assert_eq!(
        stats.completed, completed,
        "the reused rows reached no request"
    );
    assert_eq!(rdma.landing_in_use(), 0);
}

const LA: &[u8] = include_bytes!("../../vision-preprocess/testdata/minimax_m3/la_112x112.png");
const PALETTE: &[u8] =
    include_bytes!("../../vision-preprocess/testdata/minimax_m3/palette_trns_112x112.png");

/// The bytes one 112-px test image's rows reserve.
fn image_bytes() -> usize {
    let rows = multimodal::profile("gemma4")
        .unwrap()
        .image_layout(112, 112, None)
        .unwrap()
        .token_count;
    rows as usize * 4 * 2
}

fn ready_service(
    store_bytes: usize,
    queue_depth: usize,
    waiting: Waiting,
) -> (Arc<Service>, mpsc::Receiver<engine_encoder::Job>) {
    fetching_service(store_bytes, queue_depth, waiting, None)
}

/// [`ready_service`] downloading URL items through `fetcher`.
fn fetching_service(
    store_bytes: usize,
    queue_depth: usize,
    waiting: Waiting,
    fetcher: Option<Arc<dyn UrlFetcher>>,
) -> (Arc<Service>, mpsc::Receiver<engine_encoder::Job>) {
    let (queue, jobs) = mpsc::channel(queue_depth);
    let (base, _) = service();
    let service = Arc::new(Service {
        video: engine_encoder::video::VideoState::default(),
        store: Arc::new(Store::new(
            store_bytes,
            Duration::from_mins(1),
            Duration::from_mins(10),
        )),
        queue,
        preprocessor: Arc::clone(&base.preprocessor),
        hidden: 4,
        model: MODEL.into(),
        data_endpoint: "127.0.0.1:8091".into(),
        control_endpoint: "127.0.0.1:8090".into(),
        ready: true.into(),
        draining: false.into(),
        counters: Counters::default(),
        inflight: Arc::new(Semaphore::new(4)),
        max_inflight: 4,
        compat: [0xab; 32],
        profile: multimodal::profile("gemma4"),
        waiting,
        ready_counters: ReadyCounters::default(),
        fetcher,
        exporter: None,
    });
    (service, jobs)
}

/// A tower that dequeues one job per permit of `gate` and finishes it with
/// rows of its size.
fn fake_tower(
    service: &Arc<Service>,
    mut jobs: mpsc::Receiver<engine_encoder::Job>,
    gate: Arc<Semaphore>,
) {
    let store = Arc::clone(&service.store);
    tokio::spawn(async move {
        loop {
            gate.acquire().await.unwrap().forget();
            let Some(job) = jobs.recv().await else { return };
            for part in &job.parts {
                if let Some(generation) = &part.generation {
                    let len = usize::try_from(part.meta.byte_len().unwrap()).unwrap();
                    store.finish(part.key, generation, part.meta, Some(vec![7; len].into()));
                }
            }
        }
    });
}

fn open_gate() -> Arc<Semaphore> {
    Arc::new(Semaphore::new(Semaphore::MAX_PERMITS))
}

fn ready_body(request_id: &str, images: &[&[u8]]) -> Value {
    let items: Vec<Value> = images
        .iter()
        .map(|image| {
            json!({"content_key": multimodal::content_key(image, 0),
                   "data": STANDARD.encode(image)})
        })
        .collect();
    json!({"request_id": request_id, "model": MODEL, "items": items})
}

/// Sends an `ensure_ready` on its own task and returns its reply's states.
fn ensure_ready(
    service: &Arc<Service>,
    wait_ms: u64,
    body: Value,
) -> tokio::task::JoinHandle<(StatusCode, Value)> {
    let service = Arc::clone(service);
    tokio::spawn(async move {
        let response = post(
            service,
            &format!("/v1/embeddings/ensure_ready?wait_ms={wait_ms}"),
            body,
        )
        .await;
        let status = response.status();
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
    })
}

fn states(reply: &Value) -> Vec<&str> {
    reply["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["state"].as_str().unwrap())
        .collect()
}

async fn until(what: &str, check: impl Fn() -> bool) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !check() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting until {what}"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_requests_that_each_need_the_whole_store_never_deadlock() {
    let (service, jobs) = ready_service(2 * image_bytes(), 8, Waiting::default());
    fake_tower(&service, jobs, open_gate());
    let first = ensure_ready(&service, 10_000, ready_body("a", &[IMAGE, LA])).await;
    let (status, reply) = first.unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(states(&reply), ["ready", "ready"]);
    assert_eq!(reply["compat"], "ab".repeat(32));

    let second = ensure_ready(&service, 10_000, ready_body("b", &[PALETTE, IMAGE]));
    until("the second request waits", || service.store.waiters() == 1).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!second.is_finished());
    // The waiter pinned nothing: only the first request's two entries are.
    assert_eq!(service.store.pinned(), 2);

    store_release(&service, "a").await;
    let (status, reply) = second.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(states(&reply), ["ready", "ready"]);
    assert_eq!(service.store.waiters(), 0);
    let metrics = metrics_text(Arc::clone(&service)).await;
    assert!(metrics.contains("mach_encoder_ensure_items_total{outcome=\"ready\"} 4"));
    assert!(metrics.contains("mach_encoder_ensure_wait_milliseconds_count 2"));
    // Each request queued its PALETTE or LA, so neither was all hits.
    assert!(metrics.contains(
        r#"mach_encoder_ensure_duration_milliseconds_count{endpoint="ensure_ready",cache="miss"} 2"#
    ));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_large_request_at_the_front_is_not_overtaken_by_smaller_ones() {
    let (service, jobs) = ready_service(2 * image_bytes(), 8, Waiting::default());
    fake_tower(&service, jobs, open_gate());
    let (_, held) = ensure_ready(&service, 10_000, ready_body("held", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(states(&held), ["ready"]);

    let large = ensure_ready(&service, 10_000, ready_body("large", &[LA, PALETTE]));
    until("the large request waits", || service.store.waiters() == 1).await;
    // One image would fit beside the held one, but the large request is first.
    let small = ensure_ready(&service, 10_000, ready_body("small", &[LA]));
    until("the small request waits too", || {
        service.store.waiters() == 2
    })
    .await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!small.is_finished());
    assert!(!large.is_finished());

    store_release(&service, "held").await;
    let (_, large) = large.await.unwrap();
    assert_eq!(states(&large), ["ready", "ready"]);
    let (_, small) = small.await.unwrap();
    assert_eq!(states(&small), ["ready"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ensure_ready_of_stored_images_counts_as_a_hit() {
    let (service, jobs) = ready_service(4 * image_bytes(), 8, Waiting::default());
    fake_tower(&service, jobs, open_gate());
    let (_, first) = ensure_ready(&service, 10_000, ready_body("a", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(states(&first), ["ready"]);
    let (_, again) = ensure_ready(&service, 10_000, ready_body("b", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(states(&again), ["ready"]);
    assert_eq!(service.counters.hits.load(Ordering::Relaxed), 1);
    let timings = &service.counters.timings;
    for (cache, count) in [
        (engine_encoder::Cache::Miss, 1),
        (engine_encoder::Cache::Hit, 1),
    ] {
        assert_eq!(
            timings.ensure_duration(true, cache).unwrap().count(),
            count,
            "{cache:?}"
        );
        assert_eq!(timings.ensure_duration(false, cache).unwrap().count(), 0);
    }
}

/// A key named twice in one request is one stored row, so it is one hit when
/// held and none when new, on both the image path and the by-key path.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_key_named_twice_counts_as_one_hit_at_most() {
    let (service, jobs) = ready_service(4 * image_bytes(), 8, Waiting::default());
    fake_tower(&service, jobs, open_gate());
    let hits = || service.counters.hits.load(Ordering::Relaxed);
    let (_, new) = ensure_ready(&service, 10_000, ready_body("new", &[IMAGE, IMAGE]))
        .await
        .unwrap();
    assert_eq!(states(&new), ["ready", "ready"]);
    assert_eq!(hits(), 0, "nothing was held");
    let (_, held) = ensure_ready(&service, 10_000, ready_body("held", &[IMAGE, IMAGE]))
        .await
        .unwrap();
    assert_eq!(states(&held), ["ready", "ready"]);
    assert_eq!(hits(), 1);
    let key = multimodal::content_key(IMAGE, 0);
    let by_key = json!({"request_id": "by-key", "model": MODEL,
                        "items": [{"content_key": key}, {"content_key": key}]});
    let (_, again) = ensure_ready(&service, 10_000, by_key).await.unwrap();
    assert_eq!(states(&again), ["ready", "ready"]);
    assert_eq!(hits(), 2);
}

/// An `ensure_ready` duration covers the wait for its encode: held back by a
/// closed tower, it lands past the hold, not at zero.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ensure_ready_duration_covers_its_wait_for_the_tower() {
    const HELD: Duration = Duration::from_millis(300);

    let (service, jobs) = ready_service(4 * image_bytes(), 8, Waiting::default());
    let gate = Arc::new(Semaphore::new(0));
    fake_tower(&service, jobs, Arc::clone(&gate));
    let reply = ensure_ready(&service, 10_000, ready_body("a", &[IMAGE]));
    tokio::time::sleep(HELD).await;
    gate.add_permits(1);
    let (_, reply) = reply.await.unwrap();
    assert_eq!(states(&reply), ["ready"]);
    let text = metrics_text(Arc::clone(&service)).await;
    let name = "mach_encoder_ensure_duration_milliseconds";
    let labels = r#"endpoint="ensure_ready",cache="miss""#;
    for line in [
        format!("{name}_count{{{labels}}} 1"),
        // Bounded by the hold alone, however fast the rest ran.
        format!("{name}_bucket{{{labels},le=\"250\"}} 0"),
    ] {
        assert!(
            text.lines().any(|l| l == line),
            "missing `{line}` in\n{text}"
        );
    }
}

/// An `ensure_ready` image is stamped when its request is parsed, before its
/// rows are checked and preprocessed, so residence covers that work too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ensure_ready_job_is_stamped_before_its_preprocessing() {
    let (service, mut jobs) = ready_service(4 * image_bytes(), 8, Waiting::default());
    let reply = ensure_ready(&service, 10_000, ready_body("a", &[IMAGE]));
    let job = jobs.recv().await.unwrap();
    assert!(job.preprocess > Duration::ZERO);
    assert!(job.received + job.preprocess <= job.queued);
    let len = usize::try_from(job.parts[0].meta.byte_len().unwrap()).unwrap();
    service.store.finish(
        job.parts[0].key,
        job.parts[0].generation.as_ref().unwrap(),
        job.parts[0].meta,
        Some(vec![7; len].into()),
    );
    let (_, reply) = reply.await.unwrap();
    assert_eq!(states(&reply), ["ready"]);
}

/// A request by key is a hit only if every row it names ends ready: rows not
/// held, or held but never made ready, leave it partial, or untimed when
/// none was made ready.
///
/// On a paused clock: decoding `PALETTE` runs on a blocking thread, which holds
/// the clock still, so the 50 ms wait cannot run out before the row is admitted
/// however slow the host is.
#[tokio::test(start_paused = true)]
async fn a_request_by_key_is_a_hit_only_when_its_rows_end_ready() {
    use engine_encoder::Cache;

    let (service, jobs) = ready_service(4 * image_bytes(), 8, Waiting::default());
    // Lets one encode through: IMAGE is stored, PALETTE stays encoding.
    fake_tower(&service, jobs, Arc::new(Semaphore::new(1)));
    let (_, stored) = ensure_ready(&service, 10_000, ready_body("a", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(states(&stored), ["ready"]);
    let (_, encoding) = ensure_ready(&service, 50, ready_body("b", &[PALETTE]))
        .await
        .unwrap();
    assert_eq!(states(&encoding), ["timeout"]);
    let by_key = |request_id: &str, images: &[&[u8]]| {
        let items: Vec<Value> = images
            .iter()
            .map(|image| json!({"content_key": multimodal::content_key(image, 0)}))
            .collect();
        json!({"request_id": request_id, "model": MODEL, "items": items})
    };
    for (request_id, images, expected) in [
        ("unheld", &[IMAGE, LA][..], vec!["ready", "unheld"]),
        ("late", &[IMAGE, PALETTE][..], vec!["ready", "timeout"]),
        ("none", &[LA][..], vec!["unheld"]),
        ("never_ready", &[PALETTE][..], vec!["timeout"]),
        ("hit", &[IMAGE][..], vec!["ready"]),
    ] {
        let (_, reply) = ensure_ready(&service, 50, by_key(request_id, images))
            .await
            .unwrap();
        assert_eq!(states(&reply), expected, "{request_id}");
    }
    // IMAGE came back ready by key three times; nothing else was held.
    assert_eq!(service.counters.hits.load(Ordering::Relaxed), 3);
    let timings = &service.counters.timings;
    for (cache, count) in [(Cache::Miss, 2), (Cache::Hit, 1), (Cache::Partial, 2)] {
        assert_eq!(
            timings.ensure_duration(true, cache).unwrap().count(),
            count,
            "{cache:?}"
        );
    }
    assert!(timings.ensure_duration(true, Cache::None).is_none());
}

#[tokio::test]
async fn a_request_larger_than_the_store_is_too_large_at_once() {
    let (service, mut jobs) = ready_service(image_bytes(), 8, Waiting::default());
    let (status, reply) = ensure_ready(&service, 60_000, ready_body("r", &[IMAGE, LA]))
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(states(&reply), ["too_large", "too_large"]);
    assert_eq!(service.store.pinned(), 0);
    assert!(jobs.try_recv().is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_full_encode_queue_makes_the_next_request_wait_rather_than_fail() {
    let (service, jobs) = ready_service(8 * image_bytes(), 1, Waiting::default());
    let gate = Arc::new(Semaphore::new(0));
    fake_tower(&service, jobs, Arc::clone(&gate));
    let first = ensure_ready(&service, 10_000, ready_body("a", &[IMAGE]));
    until("the first job fills the queue", || {
        service.queue.capacity() == 0
    })
    .await;
    let second = ensure_ready(&service, 10_000, ready_body("b", &[LA]));
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!first.is_finished());
    assert!(!second.is_finished());

    gate.add_permits(2);
    assert_eq!(states(&first.await.unwrap().1), ["ready"]);
    assert_eq!(states(&second.await.unwrap().1), ["ready"]);
}

#[tokio::test]
async fn a_request_still_encoding_at_its_deadline_times_out() {
    let (service, _jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let (status, reply) = ensure_ready(&service, 100, ready_body("r", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(states(&reply), ["timeout"]);
    // Pinned until the router's release.
    assert_eq!(service.store.pinned(), 1);
}

/// The gemma4 pipeline, except that it panics on [`LA`].
struct PanicsOnLa(Arc<dyn engine_core::ImageItemPreprocessor>);

impl engine_core::ImageItemPreprocessor for PanicsOnLa {
    fn prepare_image(
        &self,
        bytes: &[u8],
        hint: multimodal::minimax_m3::LayoutHint,
    ) -> Result<engine_core::PreparedImageItem, vision_preprocess::PreprocessError> {
        assert!(bytes != LA, "preprocessing panicked");
        self.0.prepare_image(bytes, hint)
    }
}

/// An image the encoder fails beside a held row still encoding answers at
/// once, and the held item `timeout`: its row is not this replica's failure,
/// so the router does not note its key as failed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_image_failing_beside_an_unsettled_held_row_answers_it_timeout() {
    let canned = Canned::serving(vec![]);
    let (base, jobs) = fetching_service(64 * image_bytes(), 64, Waiting::default(), Some(canned));
    let service = Arc::new(Service {
        video: engine_encoder::video::VideoState::default(),
        store: Arc::clone(&base.store),
        queue: base.queue.clone(),
        preprocessor: Arc::new(PanicsOnLa(Arc::clone(&base.preprocessor))),
        hidden: 4,
        model: MODEL.into(),
        data_endpoint: "127.0.0.1:8091".into(),
        control_endpoint: "127.0.0.1:8090".into(),
        ready: true.into(),
        draining: false.into(),
        counters: Counters::default(),
        inflight: Arc::new(Semaphore::new(4)),
        max_inflight: 4,
        compat: [0xab; 32],
        profile: multimodal::profile("gemma4"),
        waiting: Waiting::default(),
        ready_counters: ReadyCounters::default(),
        fetcher: base.fetcher.clone(),
        exporter: None,
    });
    let gate = Arc::new(Semaphore::new(0));
    fake_tower(&service, jobs, Arc::clone(&gate));
    let encoding = ensure_ready(&service, 30_000, ready_body("encoding", &[IMAGE]));
    until("the row is encoding", || {
        service.store.contains(multimodal::content_key(IMAGE, 0))
    })
    .await;

    let body = mixed_body("retry", &[held_url_item(IMAGE), inline_item(LA)]);
    let (status, reply) =
        tokio::time::timeout(Duration::from_secs(5), ensure_ready(&service, 20_000, body))
            .await
            .expect("answered before the held row settles")
            .unwrap();

    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(states(&reply), ["timeout", "failed"], "{reply}");
    gate.add_permits(1);
    let (_, encoded) = encoding.await.unwrap();
    assert_eq!(states(&encoded), ["ready"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_preprocessing_panic_fails_every_reserved_key_at_once() {
    let (base, mut jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let service = Arc::new(Service {
        video: engine_encoder::video::VideoState::default(),
        store: Arc::clone(&base.store),
        queue: base.queue.clone(),
        preprocessor: Arc::new(PanicsOnLa(Arc::clone(&base.preprocessor))),
        hidden: 4,
        model: MODEL.into(),
        data_endpoint: "127.0.0.1:8091".into(),
        control_endpoint: "127.0.0.1:8090".into(),
        ready: true.into(),
        draining: false.into(),
        counters: Counters::default(),
        inflight: Arc::new(Semaphore::new(4)),
        max_inflight: 4,
        compat: [0xab; 32],
        profile: multimodal::profile("gemma4"),
        waiting: Waiting::default(),
        ready_counters: ReadyCounters::default(),
        fetcher: None,
        exporter: None,
    });
    // The wait outlasts the test's own limit, so a key left pending would
    // time out the test rather than come back `timeout`.
    let (status, reply) = tokio::time::timeout(
        Duration::from_secs(5),
        ensure_ready(&service, 60_000, ready_body("r", &[IMAGE, LA])),
    )
    .await
    .expect("reserved keys were left pending")
    .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(states(&reply), ["failed", "failed"]);
    assert!(jobs.try_recv().is_err());
    // Pinned until the router's release, as for any other failure.
    assert_eq!(service.store.pinned(), 2);
}

#[tokio::test]
async fn a_full_waiting_set_is_refused_before_the_body_is_read() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let (service, _jobs) = ready_service(
        8 * image_bytes(),
        8,
        Waiting::new(1, 1 << 30, Duration::from_mins(1)),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(axum::serve(listener, router(Arc::clone(&service))).into_future());
    let body = ready_body("stalled", &[IMAGE]).to_string();
    let mut stalled = tokio::net::TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST /v1/embeddings/ensure_ready HTTP/1.1\r\nhost: {addr}\r\n\
         content-type: application/json\r\ncontent-length: {}\r\n\r\n",
        body.len()
    );
    stalled.write_all(head.as_bytes()).await.unwrap();
    stalled.write_all(&body.as_bytes()[..10]).await.unwrap();
    until("the stalled request is waiting", || {
        service.waiting.ensures() == 1
    })
    .await;

    // Never sends a byte of its body: the refusal cannot depend on it.
    let mut refused = tokio::net::TcpStream::connect(addr).await.unwrap();
    refused
        .write_all(
            format!(
                "POST /v1/embeddings/ensure_ready HTTP/1.1\r\nhost: {addr}\r\n\
                 content-type: application/json\r\ncontent-length: 100\r\n\r\n"
            )
            .as_bytes(),
        )
        .await
        .unwrap();
    let mut reply = vec![0_u8; 4096];
    let n = tokio::time::timeout(Duration::from_secs(5), refused.read(&mut reply))
        .await
        .expect("no reply before the body")
        .unwrap();
    let reply = String::from_utf8_lossy(&reply[..n]).to_lowercase();
    assert!(reply.starts_with("http/1.1 503"), "{reply}");
    assert!(reply.contains("retry-after: 1"), "{reply}");
    assert!(
        reply.contains("x-mach-encoder-refusal: waiting_full"),
        "busy, not unavailable: {reply}"
    );
    assert_eq!(
        service
            .counters
            .overloaded
            .waiting_full
            .load(Ordering::Relaxed),
        1
    );
    drop(stalled);
}

/// An `ensure_ready` with `wait_ms` whose body stops after ten bytes, once it
/// has joined the waiting set.
async fn stalled_ensure_ready(service: &Arc<Service>, wait_ms: u64) -> tokio::net::TcpStream {
    use tokio::io::AsyncWriteExt;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(axum::serve(listener, router(Arc::clone(service))).into_future());
    let body = ready_body("stalled", &[IMAGE]).to_string();
    let mut stalled = tokio::net::TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST /v1/embeddings/ensure_ready?wait_ms={wait_ms} HTTP/1.1\r\nhost: {addr}\r\n\
         content-type: application/json\r\ncontent-length: {}\r\n\r\n",
        body.len()
    );
    stalled.write_all(head.as_bytes()).await.unwrap();
    stalled.write_all(&body.as_bytes()[..10]).await.unwrap();
    until("the stalled request is waiting", || {
        service.waiting.ensures() == 1
    })
    .await;
    stalled
}

#[tokio::test]
async fn a_stalled_body_gives_up_its_waiting_slot_at_its_wait() {
    use tokio::io::AsyncReadExt;

    let (service, _jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let mut stalled = stalled_ensure_ready(&service, 100).await;
    until("the stalled request leaves the waiting set", || {
        service.waiting.ensures() == 0
    })
    .await;
    let mut reply = vec![0_u8; 4096];
    let n = tokio::time::timeout(Duration::from_secs(5), stalled.read(&mut reply))
        .await
        .expect("no reply to the stalled request")
        .unwrap();
    let reply = String::from_utf8_lossy(&reply[..n]);
    assert!(reply.starts_with("HTTP/1.1 408"), "{reply}");
}

#[tokio::test]
async fn a_drain_waits_for_an_ensure_ready_still_waiting() {
    let (service, _jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let _stalled = stalled_ensure_ready(&service, 10_000).await;
    let drained = tokio::time::timeout(
        Duration::from_secs(5),
        drain(&service, Duration::from_millis(250)),
    )
    .await
    .expect("the drain ignored its deadline");
    assert_eq!(
        drained,
        Drained {
            ensures_at_start: 1,
            pinned_at_start: 0,
            ensures_at_end: 1,
            pinned_at_end: 0,
            leases_at_start: 0,
            leases_at_end: 0,
            timed_out: true,
        }
    );
}

#[tokio::test]
async fn declared_bytes_past_the_waiting_budget_are_refused() {
    let (service, _jobs) = ready_service(
        8 * image_bytes(),
        8,
        Waiting::new(8, 16, Duration::from_mins(1)),
    );
    let (status, _) = ensure_ready(&service, 1_000, ready_body("r", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(service.waiting.ensures(), 0);
}

#[tokio::test]
async fn the_ensure_reply_is_unchanged_and_info_names_the_digest() {
    let (service, _jobs) = service();
    let key = multimodal::content_key(IMAGE, 0);
    let response = post(service.clone(), "/v1/embeddings/ensure", ensure_body(key)).await;
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    assert_eq!(
        std::str::from_utf8(&body).unwrap(),
        format!(
            "{{\"data_endpoint\":\"127.0.0.1:8091\",\"control_endpoint\":\"127.0.0.1:8090\",\
             \"results\":[{{\"content_key\":{key},\"state\":\"accepted\"}}]}}"
        )
    );
    let info = json_of(get(service, "/v1/info").await).await;
    assert_eq!(
        info,
        json!({"model": MODEL, "compat": "ab".repeat(32), "api_version": 2,
               "fetches_urls": false, "holds_by_key": true, "video_contract": 0,
               "decodes_hevc": cfg!(feature = "hevc")})
    );
}

#[tokio::test]
async fn a_bad_key_rejects_the_whole_request_and_pins_nothing() {
    let (service, mut jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let mut body = ready_body("r", &[IMAGE, LA]);
    body["items"][1]["content_key"] = json!(1);
    let (_, reply) = ensure_ready(&service, 1_000, body).await.unwrap();
    assert_eq!(states(&reply), ["rejected", "rejected"]);
    assert_eq!(reply["results"][1]["reason"], "content_key mismatch");
    assert_eq!(service.store.pinned(), 0);
    assert!(jobs.try_recv().is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_hinted_image_is_keyed_and_laid_out_by_its_hint() {
    use multimodal::minimax_m3::{LayoutHint, MediaKind};

    let (base, jobs) = ready_service(1 << 30, 8, Waiting::default());
    let profile = multimodal::profile("minimax-m3").unwrap();
    engine_telemetry::prometheus::install_meter_provider().unwrap();
    let preprocessor = Arc::new(minimax_m3());
    let service = Arc::new(Service {
        video: engine_encoder::video::VideoState::default(),
        store: Arc::clone(&base.store),
        queue: base.queue.clone(),
        preprocessor,
        hidden: 4,
        model: MODEL.into(),
        data_endpoint: "127.0.0.1:8091".into(),
        control_endpoint: "127.0.0.1:8090".into(),
        ready: true.into(),
        draining: false.into(),
        counters: Counters::default(),
        inflight: Arc::new(Semaphore::new(4)),
        max_inflight: 4,
        compat: [0xab; 32],
        profile: Some(profile),
        waiting: Waiting::default(),
        ready_counters: ReadyCounters::default(),
        fetcher: None,
        exporter: None,
    });
    fake_tower(&service, jobs, open_gate());
    let hint = LayoutHint {
        max_long_side: Some(448),
        fps: None,
    };
    let hinted_key = multimodal::content_key(IMAGE, hint.content_key_tier(MediaKind::Image));
    let body = json!({"request_id": "r", "model": MODEL, "items": [
        {"content_key": hinted_key, "data": STANDARD.encode(IMAGE), "max_long_side": 448}]});
    let (_, reply) = ensure_ready(&service, 10_000, body).await.unwrap();
    assert_eq!(states(&reply), ["ready"]);

    // The default-layout key does not verify under a hint.
    let body = json!({"request_id": "s", "model": MODEL, "items": [
        {"content_key": multimodal::content_key(IMAGE, 0), "data": STANDARD.encode(IMAGE),
         "max_long_side": 448}]});
    let (_, reply) = ensure_ready(&service, 10_000, body).await.unwrap();
    assert_eq!(reply["results"][0]["reason"], "content_key mismatch");
}

#[tokio::test]
async fn a_hint_on_a_model_that_takes_none_is_rejected() {
    let (service, mut jobs) = ready_service(1 << 30, 8, Waiting::default());
    let body = json!({"request_id": "r", "model": MODEL, "items": [
        {"content_key": multimodal::content_key(IMAGE, 448), "data": STANDARD.encode(IMAGE),
         "max_long_side": 448}]});
    let (_, reply) = ensure_ready(&service, 1_000, body).await.unwrap();
    assert_eq!(
        reply["results"][0]["reason"],
        "this model takes no layout hint"
    );
    assert!(jobs.try_recv().is_err());
}

/// [`ready_service`] whose store keeps rows in registered memory and whose
/// exporter mints handles to them, waiting at most `wait_max` for an encode.
#[cfg(feature = "rdma")]
fn ready_service_with_exporter(
    wait_max: Duration,
) -> (
    Arc<Service>,
    mpsc::Receiver<engine_encoder::Job>,
    Arc<Exporter>,
) {
    let (mut service, jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let arena = embedding_pull::rdma::Arena::unregistered(4 << 20).unwrap();
    // SAFETY: no test posts a read through this transport.
    let transport = unsafe { LoopbackTransport::new(LoopbackFabric::new(), 1) };
    let exporter = Exporter::new(Arc::new(transport), Duration::from_mins(2), wait_max).unwrap();
    let mutable = Arc::get_mut(&mut service).unwrap();
    mutable.store = Arc::new(
        Store::new(
            8 * image_bytes(),
            Duration::from_mins(1),
            Duration::from_mins(10),
        )
        .with_arena(arena),
    );
    mutable.exporter = Some(Arc::new(LazyExporter::built(Arc::clone(&exporter))));
    (service, jobs, exporter)
}

#[cfg(feature = "rdma")]
fn ready_with_handles(request_id: &str, images: &[&[u8]]) -> Value {
    let mut body = ready_body(request_id, images);
    body["handles"] = json!({"schema": 1, "transport": "loopback", "lease_ms": 30_000});
    body
}

/// The handle of each result, decoded.
#[cfg(feature = "rdma")]
fn handles_of(reply: &Value) -> Vec<Option<engine_disagg::MediaHandle>> {
    reply["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|result| {
            let handle = STANDARD.decode(result.get("handle")?.as_str()?).unwrap();
            Some(engine_disagg::MediaHandle::decode_checked(&handle).unwrap())
        })
        .collect()
}

#[cfg(feature = "rdma")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ensure_ready_mints_handles_only_when_asked_and_once_ready() {
    let (service, jobs, exporter) = ready_service_with_exporter(Duration::from_secs(5));
    fake_tower(&service, jobs, open_gate());
    let (_, plain) = ensure_ready(&service, 10_000, ready_body("plain", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(states(&plain), ["ready"]);
    assert_eq!(handles_of(&plain), [None]);
    assert_eq!(exporter.leases(), 0);

    let (status, reply) = ensure_ready(&service, 10_000, ready_with_handles("req", &[IMAGE, LA]))
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(states(&reply), ["ready", "ready"]);
    let handles = handles_of(&reply);
    for (handle, image) in handles.iter().zip([IMAGE, LA]) {
        let handle = handle.as_ref().expect("a handle per ready image");
        assert_eq!(handle.backend, "loopback");
        assert_eq!(handle.content_key, multimodal::content_key(image, 0));
        assert_eq!(handle.compat_digest, vec![0xab; 32]);
    }
    assert_eq!(exporter.leases(), 2);
    // A release without `leases` only unpins; a settle ends both leases.
    store_release(&service, "req").await;
    assert_eq!(exporter.leases(), 2);
    let settled = post(
        service.clone(),
        "/v1/embeddings/release",
        json!({"request_id": "req", "leases": "settle"}),
    )
    .await;
    assert_eq!(settled.status(), StatusCode::NO_CONTENT);
    assert_eq!(exporter.leases(), 0);
}

#[cfg(feature = "rdma")]
#[tokio::test]
async fn an_ensure_ready_that_is_not_all_ready_mints_nothing() {
    let (service, _jobs, exporter) = ready_service_with_exporter(Duration::from_secs(5));
    // No tower: the encode is still queued at the deadline.
    let (_, reply) = ensure_ready(&service, 100, ready_with_handles("req", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(states(&reply), ["timeout"]);
    assert_eq!(handles_of(&reply), [None]);
    assert_eq!(exporter.leases(), 0);
}

#[cfg(feature = "rdma")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ensure_ready_settled_while_it_waits_mints_nothing() {
    let (service, jobs, exporter) = ready_service_with_exporter(Duration::from_secs(5));
    let gate = Arc::new(Semaphore::new(0));
    fake_tower(&service, jobs, Arc::clone(&gate));
    let waiting = ensure_ready(&service, 10_000, ready_with_handles("req", &[IMAGE]));
    until("the encode is queued", || service.queue.capacity() < 8).await;
    // The router gave up on the call and settled it.
    let settled = post(
        service.clone(),
        "/v1/embeddings/release",
        json!({"request_id": "req", "leases": "settle"}),
    )
    .await;
    assert_eq!(settled.status(), StatusCode::NO_CONTENT);
    gate.add_permits(1);
    let (_, reply) = waiting.await.unwrap();
    assert_eq!(handles_of(&reply), [None]);
    assert_eq!(exporter.leases(), 0);
}

#[cfg(feature = "rdma")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ensure_ready_past_its_mint_window_gets_rows_but_no_handle() {
    // A mint window of 2 ms: the rows come ready well after it.
    let (service, jobs, exporter) = ready_service_with_exporter(Duration::from_millis(1));
    let gate = Arc::new(Semaphore::new(0));
    fake_tower(&service, jobs, Arc::clone(&gate));
    let waiting = ensure_ready(&service, 10_000, ready_with_handles("req", &[IMAGE]));
    tokio::time::sleep(Duration::from_millis(50)).await;
    gate.add_permits(1);
    let (_, reply) = waiting.await.unwrap();
    assert_eq!(states(&reply), ["ready"]);
    assert_eq!(handles_of(&reply), [None]);
    assert_eq!(exporter.leases(), 0);
}

/// An `ensure_ready` naming each of `images` by its key alone, asking for a
/// handle per image.
#[cfg(feature = "rdma")]
fn held_with_handles(request_id: &str, images: &[&[u8]]) -> Value {
    let items: Vec<Value> = images
        .iter()
        .map(|image| json!({"content_key": multimodal::content_key(image, 0)}))
        .collect();
    json!({"request_id": request_id, "model": MODEL, "items": items,
           "handles": {"schema": 1, "transport": "loopback", "lease_ms": 30_000}})
}

/// A split's decoder is leased the rows stage 0's ensure made ready by
/// naming them by key, without their image: a lease of its own, settled
/// apart, from a request a fraction of the size.
#[cfg(feature = "rdma")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn held_rows_are_leased_by_key_without_their_image() {
    let (service, jobs, exporter) = ready_service_with_exporter(Duration::from_secs(5));
    fake_tower(&service, jobs, open_gate());
    let (_, stage_0) = ensure_ready(&service, 10_000, ready_with_handles("stage-0", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(states(&stage_0), ["ready"]);
    let queued = service.queue.capacity();

    let (status, decoder) = ensure_ready(&service, 10_000, held_with_handles("decoder", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(states(&decoder), ["ready"]);
    let handle = handles_of(&decoder)[0]
        .clone()
        .expect("a handle of its own");
    assert_eq!(handle.content_key, multimodal::content_key(IMAGE, 0));
    assert_eq!(service.queue.capacity(), queued, "nothing encoded again");
    assert_eq!(exporter.leases(), 2);

    let counters = &service.ready_counters;
    let (images, held) = (
        counters.image_bytes.load(Ordering::Relaxed),
        counters.held_bytes.load(Ordering::Relaxed),
    );
    assert!(
        held > 0 && held * 10 < images,
        "held {held}, images {images}"
    );

    let settled = post(
        service.clone(),
        "/v1/embeddings/release",
        json!({"request_id": "decoder", "leases": "settle"}),
    )
    .await;
    assert_eq!(settled.status(), StatusCode::NO_CONTENT);
    assert_eq!(exporter.leases(), 1, "stage 0's lease stands");
}

/// Rows the replica does not hold, never encoded here or evicted since, are
/// answered `unheld` with no handle: nothing is leased, and the engine pulls
/// by endpoint.
#[cfg(feature = "rdma")]
#[tokio::test]
async fn held_rows_the_replica_lacks_are_unheld() {
    let (service, _jobs, exporter) = ready_service_with_exporter(Duration::from_secs(5));
    let (status, reply) = ensure_ready(&service, 1_000, held_with_handles("decoder", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(states(&reply), ["unheld"]);
    assert_eq!(handles_of(&reply), [None]);
    assert_eq!(exporter.leases(), 0);
    assert_eq!(service.ready_counters.unheld.load(Ordering::Relaxed), 1);
}

/// An item by key alone sent with image items is rejected, with the rest.
#[tokio::test]
async fn items_by_key_alone_do_not_mix_with_images() {
    let (service, mut jobs) = ready_service(1 << 30, 8, Waiting::default());
    let mut body = ready_body("mixed", &[IMAGE]);
    body["items"]
        .as_array_mut()
        .unwrap()
        .push(json!({"content_key": multimodal::content_key(LA, 0)}));
    let (_, reply) = ensure_ready(&service, 1_000, body).await.unwrap();
    assert_eq!(states(&reply), ["rejected", "rejected"]);
    assert!(
        reply["results"][1]["reason"]
            .as_str()
            .unwrap()
            .contains("carries no media"),
        "{reply}"
    );
    assert!(jobs.try_recv().is_err());
}

/// A held request for one key the replica holds and one it lacks pins only
/// the one it holds, mints no handle since not every row is ready, and
/// leaves no pin of its own once released.
#[cfg(feature = "rdma")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_partly_held_request_mints_nothing_and_its_release_unpins_what_it_pinned() {
    let (service, jobs, exporter) = ready_service_with_exporter(Duration::from_secs(5));
    fake_tower(&service, jobs, open_gate());
    let (_, stage_0) = ensure_ready(&service, 10_000, ready_with_handles("stage-0", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(states(&stage_0), ["ready"]);
    store_release(&service, "stage-0").await;
    assert_eq!(service.store.pinned(), 0);

    let (_, reply) = ensure_ready(&service, 1_000, held_with_handles("decoder", &[IMAGE, LA]))
        .await
        .unwrap();
    assert_eq!(states(&reply), ["ready", "unheld"]);
    assert_eq!(handles_of(&reply), [None, None]);
    assert_eq!(exporter.leases(), 1, "stage 0's alone");
    assert_eq!(service.store.pinned(), 1, "the held key, for the decoder");

    let settled = post(
        service.clone(),
        "/v1/embeddings/release",
        json!({"request_id": "decoder", "leases": "settle"}),
    )
    .await;
    assert_eq!(settled.status(), StatusCode::NO_CONTENT);
    assert_eq!(service.store.pinned(), 0);
    assert_eq!(exporter.leases(), 1);
    assert_eq!(service.waiting.ensures(), 0);
}

/// A held request waiting on rows still encoding, settled while it waits,
/// gets the rows but no handle, and holds no pin or waiting slot after.
#[cfg(feature = "rdma")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_held_request_settled_while_it_waits_mints_nothing_and_holds_nothing() {
    let (service, jobs, exporter) = ready_service_with_exporter(Duration::from_secs(5));
    let gate = Arc::new(Semaphore::new(0));
    fake_tower(&service, jobs, Arc::clone(&gate));
    let stage_0 = ensure_ready(&service, 10_000, ready_body("stage-0", &[IMAGE]));
    until("the encode is queued", || service.queue.capacity() < 8).await;
    let decoder = ensure_ready(&service, 10_000, held_with_handles("decoder", &[IMAGE]));
    until("both wait", || service.waiting.ensures() == 2).await;
    let settled = post(
        service.clone(),
        "/v1/embeddings/release",
        json!({"request_id": "decoder", "leases": "settle"}),
    )
    .await;
    assert_eq!(settled.status(), StatusCode::NO_CONTENT);
    gate.add_permits(1);
    let (_, reply) = decoder.await.unwrap();
    assert_eq!(handles_of(&reply), [None]);
    let (_, rows) = stage_0.await.unwrap();
    assert_eq!(states(&rows), ["ready"]);
    store_release(&service, "stage-0").await;
    assert_eq!(service.store.pinned(), 0);
    assert_eq!(exporter.leases(), 0);
    assert_eq!(service.waiting.ensures(), 0);
}

/// `IMAGE` cut in half: its header reads, its pixels do not.
fn truncated_image() -> &'static [u8] {
    &IMAGE[..IMAGE.len() / 2]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ensure_ready_image_whose_pixels_do_not_decode_is_rejected() {
    let (service, jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    fake_tower(&service, jobs, open_gate());
    let (status, reply) = ensure_ready(
        &service,
        10_000,
        ready_body("r", &[IMAGE, truncated_image()]),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(states(&reply), ["ready", "rejected"]);
    let reason = reply["results"][1]["reason"].as_str().unwrap();
    assert!(reason.contains("decode"), "{reason}");
    assert_eq!(service.counters.rejected.load(Ordering::Relaxed), 1);
    assert_eq!(service.ready_counters.failed.load(Ordering::Relaxed), 0);
}

/// The second request finds the image already pending, so only the first
/// preprocesses it; both answer for the image, not for who decoded it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_request_waiting_on_an_undecodable_image_rejects_it() {
    let (service, _jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let key = multimodal::content_key(truncated_image(), 0);
    let permits = Arc::clone(&service.inflight)
        .acquire_many_owned(4)
        .await
        .unwrap();
    let first = ensure_ready(&service, 10_000, ready_body("a", &[truncated_image()]));
    until("the first request holds the image", || {
        service.store.pins(key) == 1
    })
    .await;
    let second = ensure_ready(&service, 10_000, ready_body("b", &[truncated_image()]));
    let by_key = json!({"request_id": "c", "model": MODEL, "items": [{"content_key": key}]});
    let held = ensure_ready(&service, 10_000, by_key);
    until("all three requests hold the pending image", || {
        service.store.pins(key) == 3
    })
    .await;
    drop(permits);
    for reply in [
        first.await.unwrap().1,
        second.await.unwrap().1,
        held.await.unwrap().1,
    ] {
        assert_eq!(states(&reply), ["rejected"]);
        let reason = reply["results"][0]["reason"].as_str().unwrap();
        assert!(reason.contains("decode"), "{reason}");
    }
    assert_eq!(service.counters.rejected.load(Ordering::Relaxed), 3);
}

/// A request still waiting on its first image answers its rejected second
/// one as rejected, even after a later request replaced that failed entry
/// with a new one that never settles.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rejection_outlives_a_retry_that_replaces_the_entry() {
    let (service, jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let key = multimodal::content_key(truncated_image(), 0);
    let gate = Arc::new(Semaphore::new(0));
    fake_tower(&service, jobs, Arc::clone(&gate));
    let first = ensure_ready(
        &service,
        10_000,
        ready_body("a", &[IMAGE, truncated_image()]),
    );
    until("the first request reserves its images", || {
        service.store.pins(key) == 1
    })
    .await;
    let (lookup, rejected) = service.store.settling(key).unwrap().settled().await;
    assert!(matches!(lookup, Lookup::Failed));
    assert_eq!(rejected.map(|(code, _)| code), Some("invalid_image_data"));
    let permits = Arc::clone(&service.inflight)
        .acquire_many_owned(4)
        .await
        .unwrap();
    // The retry inserts an entry of its own, held unpreprocessed by the
    // permits, rather than answering from the first's failed one.
    let (_, retry) = ensure_ready(&service, 200, ready_body("b", &[truncated_image()]))
        .await
        .unwrap();
    assert_eq!(states(&retry), ["timeout"]);

    gate.add_permits(1);
    let (_, reply) = first.await.unwrap();
    assert_eq!(states(&reply), ["ready", "rejected"]);
    drop(permits);
}

fn by_keys(request_id: &str, images: &[&[u8]]) -> Value {
    let items: Vec<Value> = images
        .iter()
        .map(|image| json!({"content_key": multimodal::content_key(image, 0)}))
        .collect();
    json!({"request_id": request_id, "model": MODEL, "items": items})
}

/// A held request waiting on its first key still answers its second as
/// rejected when that image is rejected during the wait, and keeps doing so
/// when a retry replaces the rejected entry before the first key settles.
async fn a_held_request_keeps_a_rejection_that_lands_while_it_waits(retry: bool) {
    let (service, jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let (pending, corrupt) = (
        multimodal::content_key(IMAGE, 0),
        multimodal::content_key(truncated_image(), 0),
    );
    let gate = Arc::new(Semaphore::new(0));
    fake_tower(&service, jobs, Arc::clone(&gate));
    let permits = Arc::clone(&service.inflight)
        .acquire_many_owned(4)
        .await
        .unwrap();
    let first = ensure_ready(
        &service,
        10_000,
        ready_body("a", &[IMAGE, truncated_image()]),
    );
    until("the first request reserves both images", || {
        service.store.pins(pending) == 1 && service.store.pins(corrupt) == 1
    })
    .await;
    let held = ensure_ready(&service, 10_000, by_keys("c", &[IMAGE, truncated_image()]));
    until("the held request pins both keys", || {
        service.store.pins(pending) == 2 && service.store.pins(corrupt) == 2
    })
    .await;
    let rejected = service.store.settling(corrupt).unwrap();
    drop(permits);
    let (lookup, reason) = rejected.settled().await;
    assert!(matches!(lookup, Lookup::Failed) && reason.is_some());
    // The retry's entry stays unpreprocessed until the held request has
    // answered, so only the first entry's rejection can reach it.
    let mut replacing = None;
    if retry {
        let permits = Arc::clone(&service.inflight)
            .acquire_many_owned(4)
            .await
            .unwrap();
        let retried = ensure_ready(&service, 1_000, ready_body("b", &[truncated_image()]));
        // The rejected entry, pinned by `a` and `c`, is replaced by the
        // retry's own, pinned by `b` alone.
        until("the retry replaces the rejected entry", || {
            service.store.pins(corrupt) == 1
        })
        .await;
        assert_eq!(states(&retried.await.unwrap().1), ["timeout"]);
        replacing = Some(permits);
    }
    gate.add_permits(1);
    let (_, reply) = held.await.unwrap();
    assert_eq!(states(&reply), ["ready", "rejected"]);
    let reason = reply["results"][1]["reason"].as_str().unwrap();
    assert!(reason.contains("decode"), "{reason}");
    assert_eq!(states(&first.await.unwrap().1), ["ready", "rejected"]);
    drop(replacing);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_held_request_answers_a_key_rejected_while_it_waits_on_another() {
    a_held_request_keeps_a_rejection_that_lands_while_it_waits(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_held_request_answers_a_rejected_key_a_retry_replaced_while_it_waits() {
    a_held_request_keeps_a_rejection_that_lands_while_it_waits(true).await;
}

/// A held request for a key whose image was already rejected answers it
/// rejected, not `unheld`, so the router does not retry a bad image.
#[tokio::test]
async fn a_held_request_for_an_already_rejected_key_is_rejected() {
    let (service, _jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let (_, first) = ensure_ready(&service, 10_000, ready_body("a", &[truncated_image()]))
        .await
        .unwrap();
    assert_eq!(states(&first), ["rejected"]);
    let (_, held) = ensure_ready(&service, 10_000, by_keys("c", &[truncated_image()]))
        .await
        .unwrap();
    assert_eq!(states(&held), ["rejected"]);
    let reason = held["results"][0]["reason"].as_str().unwrap();
    assert!(reason.contains("decode"), "{reason}");
}

/// `/ensure` already rejected such an image; `ensure_ready` must match it.
#[tokio::test]
async fn an_ensure_image_whose_pixels_do_not_decode_is_rejected() {
    let (service, mut jobs) = service();
    let image = truncated_image();
    let response = post(
        service,
        "/v1/embeddings/ensure",
        json!({"request_id": "req", "model": MODEL,
               "items": [{"content_key": multimodal::content_key(image, 0),
                          "data": STANDARD.encode(image)}]}),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_of(response).await;
    assert_eq!(body["results"][0]["state"], "rejected");
    let reason = body["results"][0]["reason"].as_str().unwrap();
    assert!(reason.contains("decode"), "{reason}");
    assert!(jobs.try_recv().is_err());
}

/// A check still queued for a blocking thread at the deadline owns the
/// request's images, so its waiting charge lasts until the check ends.
#[test]
fn a_check_that_outlasts_its_wait_keeps_its_waiting_charge() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let (service, _jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
        let (release, held) = std::sync::mpsc::channel::<()>();
        let blocker = tokio::task::spawn_blocking(move || held.recv());

        let (status, reply) = ensure_ready(&service, 100, ready_body("r", &[IMAGE]))
            .await
            .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(states(&reply), ["timeout"]);
        assert_eq!(service.waiting.ensures(), 1);
        assert!(service.waiting.bytes() > IMAGE.len() as u64);

        release.send(()).unwrap();
        blocker.await.unwrap().unwrap();
        until("the check ends and drops its charge", || {
            service.waiting.ensures() == 0 && service.waiting.bytes() == 0
        })
        .await;
    });
}

/// Images still waiting to be preprocessed at the deadline stay in memory,
/// so their waiting charge lasts until they are queued.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn preprocessing_that_outlasts_its_wait_keeps_its_waiting_charge() {
    let (service, jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let permits = Arc::clone(&service.inflight)
        .acquire_many_owned(4)
        .await
        .unwrap();
    let (status, reply) = ensure_ready(&service, 100, ready_body("r", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(states(&reply), ["timeout"]);
    assert_eq!(service.waiting.ensures(), 1);
    assert!(service.waiting.bytes() > IMAGE.len() as u64);
    assert!(
        metrics_text(Arc::clone(&service))
            .await
            .lines()
            .any(|l| l == format!("mach_encoder_waiting_bytes {}", service.waiting.bytes())),
    );

    drop(permits);
    until("the image is queued and drops its charge", || {
        service.waiting.ensures() == 0 && service.waiting.bytes() == 0
    })
    .await;
    drop(jobs);
}

/// An encoder that cannot size an image's rows is at fault itself, so it
/// answers `failed` for another replica to try, never `rejected`: even beside
/// a bad key, and for a hint it cannot judge without a layout.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_encoder_that_cannot_size_rows_fails_the_request() {
    let no_profile: fn(&mut Service) = |service| service.profile = None;
    // Stands in for rows too large to address, which no real width reaches.
    let too_wide: fn(&mut Service) = |service| service.hidden = usize::MAX;
    let plain = ready_body("r", &[IMAGE, LA]);
    let mut bad_key = plain.clone();
    bad_key["items"][1]["content_key"] = json!(1);
    let mut hinted = plain.clone();
    hinted["items"][0]["max_long_side"] = json!(512);
    hinted["items"][1]["max_long_side"] = json!(512);
    let no_layout = "this encoder has no image layout to size rows by";
    for (reason, unfit, body) in [
        (no_layout, no_profile, &plain),
        (no_layout, no_profile, &bad_key),
        (no_layout, no_profile, &hinted),
        ("embedding too large", too_wide, &plain),
        ("embedding too large", too_wide, &bad_key),
    ] {
        let (service, _jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
        let mut service = Arc::into_inner(service).expect("the only owner");
        unfit(&mut service);
        let service = Arc::new(service);
        let (status, reply) = ensure_ready(&service, 10_000, body.clone()).await.unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(states(&reply), ["failed", "failed"], "{body}");
        assert_eq!(reply["results"][0]["reason"], reason, "{body}");
        let rejected = service.counters.rejected.load(Ordering::Relaxed);
        assert_eq!(rejected, 0, "{body}");
        let failed = service.ready_counters.failed.load(Ordering::Relaxed);
        assert_eq!(failed, 2, "{body}");
        assert_eq!(service.store.pinned(), 0, "{body}");
    }
}

/// An image's own fault still rejects the whole request.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_bad_key_beside_a_good_image_rejects_both() {
    let (service, _jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let mut body = ready_body("r", &[IMAGE, LA]);
    body["items"][1]["content_key"] = json!(1);
    let (_, reply) = ensure_ready(&service, 10_000, body).await.unwrap();
    assert_eq!(states(&reply), ["rejected", "rejected"]);
    assert_eq!(reply["results"][0]["reason"], "another item was rejected");
    assert_eq!(reply["results"][1]["reason"], "content_key mismatch");
    assert_eq!(service.counters.rejected.load(Ordering::Relaxed), 2);
    assert_eq!(service.ready_counters.failed.load(Ordering::Relaxed), 0);
    assert_eq!(service.store.pinned(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_full_queue_does_not_delay_a_known_rejection() {
    let (service, _jobs) = ready_service(8 * image_bytes(), 1, Waiting::default());
    // The valid images wait on the blocked queue until the wait ends; the
    // wait only has to outlast preprocessing all three on a slow CI runner.
    let (_, reply) = ensure_ready(
        &service,
        3_000,
        ready_body("r", &[IMAGE, LA, truncated_image()]),
    )
    .await
    .unwrap();
    assert_eq!(states(&reply), ["timeout", "timeout", "rejected"]);
    assert_eq!(service.counters.rejected.load(Ordering::Relaxed), 1);
}

/// Posts an `ensure_ready` with `wait_ms` and returns its whole response.
async fn ensure_ready_response(
    service: &Arc<Service>,
    wait_ms: u64,
    body: Value,
) -> axum::response::Response {
    post(
        Arc::clone(service),
        &format!("/v1/embeddings/ensure_ready?wait_ms={wait_ms}"),
        body,
    )
    .await
}

/// New images ahead of the tower: queued for it, or admitted and not yet
/// queued.
fn ahead(service: &Service) -> usize {
    service.queue.max_capacity() - service.queue.capacity() + service.waiting.pending()
}

/// A service whose tower never finishes, timed at `pace` per image.
fn stalled_tower(pace: Duration) -> Arc<Service> {
    let (service, jobs) = ready_service(64 * image_bytes(), 64, Waiting::default());
    fake_tower(&service, jobs, Arc::new(Semaphore::new(0)));
    service.counters.timings.observe_encode(pace);
    service
}

/// An `ensure_ready` is admitted only while the images ahead of its own new
/// ones, at the tower's pace, fit its wait. One that does not fit is
/// refused at once, named as an overrun the router must not retry, with a
/// `Retry-After` of when the images ahead drain, and counted apart. Images
/// count, not requests.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ensure_ready_the_queue_would_outlast_is_refused() {
    let service = stalled_tower(Duration::from_secs(1));
    let first = ensure_ready(&service, 30_000, ready_body("two", &[IMAGE, LA]));
    until("both images are ahead", || ahead(&service) == 2).await;
    until("both images are queued", || service.waiting.pending() == 0).await;

    // Two ahead and its own at a second each: 3 s against three quarters of
    // 3.5 s.
    let refused = ensure_ready_response(&service, 3_500, ready_body("late", &[PALETTE])).await;

    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        refused.headers()["retry-after"],
        "2",
        "two ahead at a second"
    );
    assert_eq!(
        refused.headers()[engine_encoder::REFUSAL_HEADER],
        "queue_overrun"
    );
    assert_eq!(ahead(&service), 2, "the refused image was not admitted");
    let text = metrics_text(Arc::clone(&service)).await;
    assert!(
        text.contains(r#"mach_encoder_ensures_overloaded_total{reason="queue_overrun"} 1"#),
        "{text}"
    );
    // A longer wait fits behind the same queue.
    let patient = ensure_ready(&service, 10_000, ready_body("patient", &[PALETTE]));
    until("the patient image is ahead", || ahead(&service) == 3).await;
    patient.abort();
    first.abort();
}

/// The `Retry-After` is when the images ahead are projected to drain, in
/// whole seconds.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refusal_says_when_the_queue_ahead_drains() {
    let service = stalled_tower(Duration::from_secs(4));
    let first = ensure_ready(&service, 30_000, ready_body("first", &[IMAGE]));
    until("the first image is ahead", || ahead(&service) == 1).await;

    // One ahead and its own at 4 s each: 8 s, past three quarters of 7 s.
    // The one ahead drains in 4 s.
    let refused = ensure_ready_response(&service, 7_000, ready_body("late", &[LA])).await;

    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(refused.headers()["retry-after"], "4");
    first.abort();
}

/// Images the store already holds or is encoding, and items named by key
/// alone, add nothing to the tower's queue and are never refused for it;
/// nor is a request with nothing ahead of it, however slow the tower.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn requests_that_add_no_queue_are_admitted_past_a_deep_one() {
    let service = stalled_tower(Duration::from_secs(10));
    let lone = ensure_ready_response(&service, 300, ready_body("lone", &[IMAGE, LA])).await;
    assert_eq!(lone.status(), StatusCode::OK, "nothing was ahead of it");
    until("both images are ahead", || ahead(&service) == 2).await;

    let cached = ensure_ready_response(&service, 300, ready_body("cached", &[IMAGE])).await;
    let key = multimodal::content_key(IMAGE, 0);
    let held = ensure_ready_response(
        &service,
        300,
        json!({"request_id": "held", "model": MODEL,
               "items": [{"content_key": key}]}),
    )
    .await;

    for (name, response) in [("cached", cached), ("held", held)] {
        assert_eq!(response.status(), StatusCode::OK, "{name}");
        let reply = json_of(response).await;
        assert_eq!(
            states(&reply),
            vec!["timeout"],
            "{name}: waited, not refused"
        );
    }
    assert_eq!(ahead(&service), 2);
}

/// Two arrivals that each fit the queue alone but not together: one is
/// admitted and one refused, whichever comes first.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_arrivals_cannot_share_the_same_room() {
    let service = stalled_tower(Duration::from_secs(1));
    let first = ensure_ready(&service, 30_000, ready_body("first", &[IMAGE]));
    until("one image is ahead", || ahead(&service) == 1).await;

    // One ahead: each fits three quarters of 3.5 s alone (2 s), not after
    // the other (3 s). Spawned, so the two admissions run on separate
    // workers at once.
    let a = ensure_ready(&service, 3_500, ready_body("a", &[LA]));
    let b = ensure_ready(&service, 3_500, ready_body("b", &[PALETTE]));
    let (a, b) = (a.await.unwrap().0, b.await.unwrap().0);

    let refused = [a, b]
        .iter()
        .filter(|status| **status == StatusCode::SERVICE_UNAVAILABLE)
        .count();
    assert_eq!(refused, 1, "{a} {b}");
    first.abort();
}

/// A queued encode that every request has given up on and released is
/// skipped: the tower's time goes to requests still waiting, and a later
/// request encodes the image again.
#[tokio::test]
async fn an_encode_every_request_released_is_skipped() {
    let (service, mut jobs) = service();
    let key = multimodal::content_key(IMAGE, 0);
    let response = post(service.clone(), "/v1/embeddings/ensure", ensure_body(key)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let job = jobs.recv().await.unwrap();
    service.store.release("req");
    let mut bridge = FakeBridge::new();
    let mut encoder = gemma_encoder(&mut bridge);

    encode_job(
        &mut bridge,
        &mut encoder,
        &service.store,
        &service.counters.timings,
        &job,
    );

    assert_eq!(
        service.counters.timings.abandoned.load(Ordering::Relaxed),
        1
    );
    assert!(
        service.counters.timings.encode_pace().is_none(),
        "never encoded"
    );
    assert!(
        !service.store.contains(key),
        "a later request encodes it again"
    );
    let text = metrics_text(Arc::clone(&service)).await;
    assert!(
        text.contains("mach_encoder_abandoned_encodes_total 1"),
        "{text}"
    );
}

/// Before the tower has timed an encode, the queue takes a few images and
/// refuses the rest, so a flood on a fresh encoder cannot queue unbounded.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fresh_encoder_queues_a_few_images_before_it_has_a_pace() {
    let shades: Vec<Vec<u8>> = (0..6).map(shade_png).collect();
    let more: Vec<&[u8]> = shades.iter().map(Vec::as_slice).collect();
    let (service, jobs) = ready_service(64 * image_bytes(), 64, Waiting::default());
    fake_tower(&service, jobs, Arc::new(Semaphore::new(0)));
    let eight: Vec<&[u8]> = [IMAGE, LA].into_iter().chain(more).collect();
    let first = ensure_ready(&service, 30_000, ready_body("eight", &eight));
    until("eight images are ahead", || ahead(&service) == 8).await;

    let refused = ensure_ready_response(&service, 30_000, ready_body("ninth", &[PALETTE])).await;

    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(refused.headers()["retry-after"], "1");
    first.abort();
}

/// The cold cap counts the arriving request's images too: five ahead and
/// four more pass eight.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fresh_encoder_counts_the_arriving_images_against_its_cap() {
    let shades: Vec<Vec<u8>> = (0..6).map(shade_png).collect();
    let more: Vec<&[u8]> = shades.iter().map(Vec::as_slice).collect();
    let (service, jobs) = ready_service(64 * image_bytes(), 64, Waiting::default());
    fake_tower(&service, jobs, Arc::new(Semaphore::new(0)));
    let five = [IMAGE, LA, more[0], more[1], more[2]];
    let first = ensure_ready(&service, 30_000, ready_body("five", &five));
    until("five images are ahead", || ahead(&service) == 5).await;

    let four = [more[3], more[4], more[5], PALETTE];
    let refused = ensure_ready_response(&service, 30_000, ready_body("four", &four)).await;

    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    first.abort();
}

/// However far the queue runs past the wait, the `Retry-After` is at most
/// the wait: the backlog drains while the client waits.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refusal_asks_for_no_more_than_the_wait() {
    let service = stalled_tower(Duration::from_secs(10));
    let first = ensure_ready(&service, 30_000, ready_body("first", &[IMAGE]));
    until("the first image is ahead", || ahead(&service) == 1).await;

    // 20 s of queue against a 2 s wait.
    let refused = ensure_ready_response(&service, 2_000, ready_body("late", &[LA])).await;

    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(refused.headers()["retry-after"], "2");
    first.abort();
}

/// Images queued for the tower now.
fn queued(service: &Service) -> usize {
    service.queue.max_capacity() - service.queue.capacity()
}

/// A tower that, as `encode_job` does, skips a job its store abandons, and
/// counts the skips. It takes one job per `gate` permit.
fn abandoning_tower(
    service: &Arc<Service>,
    mut jobs: mpsc::Receiver<engine_encoder::Job>,
    gate: Arc<Semaphore>,
) -> Arc<std::sync::atomic::AtomicUsize> {
    let abandoned = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let skipped = Arc::clone(&abandoned);
    let store = Arc::clone(&service.store);
    tokio::spawn(async move {
        loop {
            gate.acquire().await.unwrap().forget();
            let Some(job) = jobs.recv().await else { return };
            if store.abandon(job.parts[0].key, job.parts[0].generation.as_ref().unwrap()) {
                skipped.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let len = usize::try_from(job.parts[0].meta.byte_len().unwrap()).unwrap();
            store.finish(
                job.parts[0].key,
                job.parts[0].generation.as_ref().unwrap(),
                job.parts[0].meta,
                Some(vec![7; len].into()),
            );
        }
    });
    abandoned
}

/// A retry whose image is still queued reattaches to that encode by content
/// key: nothing is queued again, and the tower does not skip the encode the
/// retry now waits on. The same encode, released and never retried, is
/// skipped.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_retry_reattaches_to_its_queued_encode() {
    let (service, jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let gate = Arc::new(Semaphore::new(0));
    let abandoned = abandoning_tower(&service, jobs, Arc::clone(&gate));
    let key = multimodal::content_key(IMAGE, 0);

    let (_, gave_up) = ensure_ready(&service, 1_000, ready_body("a", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(states(&gave_up), ["timeout"]);
    until("the encode is queued", || queued(&service) == 1).await;
    store_release(&service, "a").await;
    assert_eq!(service.store.pins(key), 0, "nothing waits on the encode");

    let retry = ensure_ready(&service, 10_000, ready_body("b", &[IMAGE]));
    until("the retry pins the queued encode", || {
        service.store.pins(key) == 1
    })
    .await;
    assert_eq!(queued(&service), 1, "not queued again");
    gate.add_permits(1);
    assert_eq!(states(&retry.await.unwrap().1), ["ready"]);
    assert_eq!(abandoned.load(Ordering::Relaxed), 0);

    let (_, gave_up) = ensure_ready(&service, 1_000, ready_body("c", &[LA]))
        .await
        .unwrap();
    assert_eq!(states(&gave_up), ["timeout"]);
    until("the encode is queued", || queued(&service) == 1).await;
    store_release(&service, "c").await;
    gate.add_permits(1);
    until("the unwanted encode is skipped", || {
        abandoned.load(Ordering::Relaxed) == 1
    })
    .await;
}

/// An image admission counted as held, but gone by the time the request
/// reserves it, is checked against the queue then: past the wait, the
/// request is refused and its reservation taken back, rather than queued
/// unchecked.
#[test]
fn an_image_gone_between_admission_and_reservation_is_checked_against_the_queue() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let (mut service, _jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
        // An unpinned entry expires half a second after it was last touched.
        Arc::get_mut(&mut service).unwrap().store = Arc::new(Store::new(
            8 * image_bytes(),
            Duration::from_millis(500),
            Duration::from_mins(10),
        ));
        service
            .counters
            .timings
            .observe_encode(Duration::from_secs(2));
        let key = multimodal::content_key(IMAGE, 0);
        let first = ensure_ready(&service, 30_000, ready_body("first", &[LA]));
        until("the first image is queued", || queued(&service) == 1).await;
        let gave_up = ensure_ready(&service, 30_000, ready_body("a", &[IMAGE]));
        until("the second image is queued", || queued(&service) == 2).await;
        gave_up.abort();
        store_release(&service, "a").await;

        // The retry's check waits for the only blocking thread, while its
        // image's unpinned entry expires.
        let (release, held) = std::sync::mpsc::channel::<()>();
        let blocker = tokio::task::spawn_blocking(move || held.recv());
        assert!(service.store.contains(key));
        // Only the first queued image is still wanted: it and one new image
        // fit three quarters of 7 s. Rechecked with its cached one gone too,
        // three images no longer fit.
        let retry = {
            let service = Arc::clone(&service);
            tokio::spawn(async move {
                ensure_ready_response(&service, 7_000, ready_body("b", &[IMAGE, PALETTE])).await
            })
        };
        until("the retry is admitted with one new image", || {
            service.waiting.pending() == 1
        })
        .await;
        tokio::time::sleep(Duration::from_millis(700)).await;
        assert!(!service.store.contains(key), "expired");
        release.send(()).unwrap();
        blocker.await.unwrap().unwrap();

        let refused = retry.await.unwrap();
        assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            refused.headers()[engine_encoder::REFUSAL_HEADER],
            "queue_overrun"
        );
        assert!(
            !service.store.contains(key),
            "the reservation was taken back"
        );
        assert_eq!(service.store.pins(key), 0);
        assert!(!service.store.contains(multimodal::content_key(PALETTE, 0)));
        assert_eq!(queued(&service), 2, "nothing more was queued");
        first.abort();
    });
}

/// The recheck at reservation does not count the request's own admitted
/// images as ahead of it: on an idle tower, a request whose cached image
/// expired between admission and reservation is still admitted, however
/// slow the tower.
#[test]
fn a_lone_request_that_loses_a_cached_image_is_still_admitted() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let (mut service, jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
        Arc::get_mut(&mut service).unwrap().store = Arc::new(Store::new(
            8 * image_bytes(),
            Duration::from_millis(500),
            Duration::from_mins(10),
        ));
        fake_tower(&service, jobs, open_gate());
        service
            .counters
            .timings
            .observe_encode(Duration::from_secs(10));
        let key = multimodal::content_key(IMAGE, 0);
        let (_, cached) = ensure_ready(&service, 10_000, ready_body("a", &[IMAGE]))
            .await
            .unwrap();
        assert_eq!(states(&cached), ["ready"]);
        store_release(&service, "a").await;

        let (release, held) = std::sync::mpsc::channel::<()>();
        let blocker = tokio::task::spawn_blocking(move || held.recv());
        let lone = {
            let service = Arc::clone(&service);
            tokio::spawn(async move {
                ensure_ready_response(&service, 3_500, ready_body("b", &[IMAGE, LA])).await
            })
        };
        until("the request is admitted with one new image", || {
            service.waiting.pending() == 1
        })
        .await;
        tokio::time::sleep(Duration::from_millis(700)).await;
        assert!(!service.store.contains(key), "expired");
        release.send(()).unwrap();
        blocker.await.unwrap().unwrap();

        let admitted = lone.await.unwrap();
        assert_eq!(admitted.status(), StatusCode::OK);
        let reply = json_of(admitted).await;
        assert_eq!(states(&reply), ["ready", "ready"]);
    });
}

/// A job counts as ahead of new requests from before it is queued until it
/// is dropped after its encode, so the tower's handoff from the queue to the
/// encode leaves no moment in which a busy tower reads as idle.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_job_counts_as_ahead_from_queue_to_encode() {
    let (service, mut jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let first = ensure_ready(&service, 30_000, ready_body("first", &[IMAGE]));
    until("the image is queued", || {
        queued(&service) == 1 && service.counters.timings.in_tower() == 1
    })
    .await;

    let job = jobs.recv().await.unwrap();
    assert_eq!(queued(&service), 0, "off the queue");
    assert_eq!(service.counters.timings.in_tower(), 1, "still ahead");
    drop(job);
    assert_eq!(service.counters.timings.in_tower(), 0);
    first.abort();
}

/// Serves canned bodies by URL, a piece at a time, as the HTTP client does.
struct Canned {
    bodies: Vec<(&'static str, Result<Vec<u8>, encoder_fetch::FetchError>)>,
    calls: std::sync::atomic::AtomicUsize,
    cap: u64,
}

impl Canned {
    fn serving(
        bodies: Vec<(&'static str, Result<Vec<u8>, encoder_fetch::FetchError>)>,
    ) -> Arc<Self> {
        Self::capped(bodies, 0)
    }

    /// Serves `bodies` as a fetcher capped at `cap` bytes an image, which
    /// streams every body whole and declares no length.
    fn capped(
        bodies: Vec<(&'static str, Result<Vec<u8>, encoder_fetch::FetchError>)>,
        cap: u64,
    ) -> Arc<Self> {
        Arc::new(Self {
            bodies,
            calls: 0.into(),
            cap,
        })
    }
}

impl UrlFetcher for Canned {
    fn fetch(
        &self,
        url: &str,
        _deadline: std::time::Instant,
        stop: &dyn Fn() -> bool,
        admit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Vec<u8>, encoder_fetch::FetchError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if stop() {
            return Err(encoder_fetch::FetchError::Refused);
        }
        let body = self
            .bodies
            .iter()
            .find(|(served, _)| *served == url)
            .map_or(Err(encoder_fetch::FetchError::Status(404)), |(_, body)| {
                body.clone()
            })?;
        for piece in body.chunks(1024) {
            if !admit(piece) {
                return Err(encoder_fetch::FetchError::Refused);
            }
        }
        Ok(body)
    }

    fn max_bytes(&self) -> u64 {
        self.cap
    }
}

fn url_body(request_id: &str, urls: &[&str]) -> Value {
    let items: Vec<Value> = urls.iter().map(|url| json!({"url": url})).collect();
    json!({"request_id": request_id, "model": MODEL, "items": items})
}

/// A URL item is downloaded, keyed from its bytes and encoded; the reply
/// carries its key, dimensions and rows. A second request downloads it again
/// but finds its rows held, so nothing more is encoded.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_url_item_is_downloaded_keyed_and_reported_then_hit() {
    let canned = Canned::serving(vec![("http://origin/a.png", Ok(IMAGE.to_vec()))]);
    let (service, mut jobs) = fetching_service(
        8 * image_bytes(),
        8,
        Waiting::default(),
        Some(canned.clone()),
    );
    let info = json_of(get(Arc::clone(&service), "/v1/info").await).await;
    assert_eq!(info["fetches_urls"], true);

    let first = ensure_ready(&service, 10_000, url_body("a", &["http://origin/a.png"]));
    let job = jobs.recv().await.unwrap();
    let len = usize::try_from(job.parts[0].meta.byte_len().unwrap()).unwrap();
    service.store.finish(
        job.parts[0].key,
        job.parts[0].generation.as_ref().unwrap(),
        job.parts[0].meta,
        Some(vec![7; len].into()),
    );
    let (status, reply) = first.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(states(&reply), ["ready"]);
    let item = &reply["results"][0];
    assert_eq!(item["content_key"], multimodal::content_key(IMAGE, 0));
    let rows = multimodal::profile("gemma4")
        .unwrap()
        .image_layout(112, 112, None)
        .unwrap()
        .token_count;
    assert_eq!(
        (&item["width"], &item["height"], &item["tokens"]),
        (&json!(112), &json!(112), &json!(rows))
    );
    assert_eq!(item["downloaded_bytes"], IMAGE.len());
    store_release(&service, "a").await;

    let (_, again) = ensure_ready(&service, 10_000, url_body("b", &["http://origin/a.png"]))
        .await
        .unwrap();
    assert_eq!(states(&again), ["ready"]);
    assert_eq!(again["results"][0]["tokens"], rows);
    assert!(
        jobs.try_recv().is_err(),
        "the held rows were not encoded again"
    );
    assert_eq!(canned.calls.load(Ordering::Relaxed), 2, "no cache by URL");
    let text = metrics_text(Arc::clone(&service)).await;
    assert!(
        text.contains(r#"mach_encoder_url_fetches_total{outcome="ok"} 2"#),
        "{text}"
    );
    assert!(text.contains(&format!(
        "mach_encoder_url_fetch_bytes_total {}",
        2 * IMAGE.len()
    )));
    until("the downloads' charge is released", || {
        service.waiting.bytes() == 0
    })
    .await;
}

/// A service that fetches through `canned`, holding `IMAGE`'s rows, whose
/// tower makes no more after them.
async fn holding_image(canned: Arc<Canned>) -> Arc<Service> {
    let (service, jobs) =
        fetching_service(64 * image_bytes(), 64, Waiting::default(), Some(canned));
    fake_tower(&service, jobs, Arc::new(Semaphore::new(1)));
    let (_, made) = ensure_ready(&service, 10_000, ready_body("made", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(states(&made), ["ready"]);
    store_release(&service, "made").await;
    service
}

/// A retry held to a key: the router's `expected_key` for a URL item.
fn held_url_body(request_id: &str, url: &str, key: i64) -> Value {
    json!({"request_id": request_id, "model": MODEL,
           "items": [{"content_key": key, "url": url, "expected_key": key}]})
}

/// A URL item held to a key whose rows the replica holds is answered from
/// them, so a retry succeeds though its URL no longer answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_retry_held_to_a_key_is_answered_from_the_store_without_a_download() {
    let canned = Canned::serving(vec![]);
    let service = holding_image(Arc::clone(&canned)).await;
    let key = multimodal::content_key(IMAGE, 0);

    let (status, reply) = ensure_ready(
        &service,
        10_000,
        held_url_body("retry", "http://origin/expired.png", key),
    )
    .await
    .unwrap();

    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(states(&reply), ["ready"], "{reply}");
    assert_eq!(reply["results"][0]["content_key"], key);
    assert_eq!(
        canned.calls.load(Ordering::Relaxed),
        0,
        "nothing downloaded"
    );
}

/// The retry adds nothing to the encode queue, so a queue its wait could not
/// outlast does not refuse it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_retry_held_to_a_key_is_not_refused_by_a_full_queue() {
    let canned = Canned::serving(vec![]);
    let service = holding_image(Arc::clone(&canned)).await;
    service
        .counters
        .timings
        .observe_encode(Duration::from_secs(1));
    let ahead_of_it = ensure_ready(&service, 30_000, ready_body("ahead", &[LA, PALETTE]));
    until("both images are ahead", || ahead(&service) == 2).await;
    let key = multimodal::content_key(IMAGE, 0);

    // Two ahead at a second each, past three quarters of 1.5 s.
    let response = ensure_ready_response(
        &service,
        1_500,
        held_url_body("retry", "http://origin/expired.png", key),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(states(&json_of(response).await), ["ready"]);
    assert_eq!(
        canned.calls.load(Ordering::Relaxed),
        0,
        "nothing downloaded"
    );
    ahead_of_it.abort();
}

/// A request that also brings an image answers its URL item by its held
/// key, without a download, and does not count it as new.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_url_item_held_to_a_held_key_is_not_counted_as_new() {
    let canned = Canned::serving(vec![("http://origin/a.png", Ok(IMAGE.to_vec()))]);
    let service = holding_image(Arc::clone(&canned)).await;
    service
        .counters
        .timings
        .observe_encode(Duration::from_secs(1));
    let ahead_of_it = ensure_ready(&service, 30_000, ready_body("ahead", &[LA, PALETTE]));
    until("both images are ahead", || ahead(&service) == 2).await;
    let key = multimodal::content_key(IMAGE, 0);
    let other: &[u8] =
        include_bytes!("../../vision-preprocess/testdata/minimax_m3/rgb_trns_112x112.png");
    let mut body = ready_body("mixed", &[other]);
    body["items"]
        .as_array_mut()
        .unwrap()
        .push(json!({"content_key": key, "url": "http://origin/a.png", "expected_key": key}));

    // Two ahead and one new at a second each fit three quarters of 4.5 s;
    // counting the URL item too would not.
    let response = ensure_ready_response(&service, 4_500, body).await;

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(canned.calls.load(Ordering::Relaxed), 0, "answered by key");
    ahead_of_it.abort();
}

/// A retry that brings a clip names nothing by key: the clip's request is
/// checked item by item from its bytes, so a held image's URL beside it
/// downloads as before rather than reaching the video path keyless.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_held_image_beside_a_clip_downloads_as_before() {
    let canned = Canned::serving(vec![("http://origin/a.png", Ok(IMAGE.to_vec()))]);
    let (mut service, jobs) = video_service();
    Arc::get_mut(&mut service).unwrap().fetcher = Some(Arc::clone(&canned) as Arc<dyn UrlFetcher>);
    fake_tower(&service, jobs, open_gate());
    let (_, made) = ensure_ready(&service, 10_000, ready_body("made", &[IMAGE]))
        .await
        .unwrap();
    assert_eq!(states(&made), ["ready"]);
    store_release(&service, "made").await;
    let key = multimodal::content_key(IMAGE, 0);
    let body = mixed_body(
        "retry",
        &[
            json!({"modality": "video", "data": STANDARD.encode(VIDEO)}),
            json!({"content_key": key, "url": "http://origin/a.png", "expected_key": key}),
        ],
    );

    let (status, reply) = ensure_ready(&service, 30_000, body).await.unwrap();

    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(states(&reply), ["ready", "ready"], "{reply}");
    assert_eq!(canned.calls.load(Ordering::Relaxed), 1, "downloaded");
}

/// A service fetching through `canned` whose tower encodes on demand,
/// holding the rows of each of `images`, pinned by no request.
async fn holding(canned: Arc<Canned>, images: &[&[u8]]) -> Arc<Service> {
    let (service, jobs) =
        fetching_service(64 * image_bytes(), 64, Waiting::default(), Some(canned));
    fake_tower(&service, jobs, open_gate());
    let (_, made) = ensure_ready(&service, 10_000, ready_body("made", images))
        .await
        .unwrap();
    assert!(states(&made).iter().all(|state| *state == "ready"));
    store_release(&service, "made").await;
    service
}

/// A URL item held to `image`'s key, behind a URL that no longer answers.
fn held_url_item(image: &[u8]) -> Value {
    let key = multimodal::content_key(image, 0);
    json!({"content_key": key, "url": "http://origin/expired.png", "expected_key": key})
}

fn inline_item(image: &[u8]) -> Value {
    json!({"content_key": multimodal::content_key(image, 0), "data": STANDARD.encode(image)})
}

fn mixed_body(request_id: &str, items: &[Value]) -> Value {
    json!({"request_id": request_id, "model": MODEL, "items": items})
}

/// A retry whose held URL item comes with an inline image answers the held
/// one by key and encodes the other: the expired URL is never fetched.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_held_url_beside_an_inline_image_is_answered_by_key() {
    let canned = Canned::serving(vec![]);
    let service = holding(Arc::clone(&canned), &[IMAGE]).await;

    let hits = service.counters.hits.load(Ordering::Relaxed);
    let body = mixed_body("retry", &[held_url_item(IMAGE), inline_item(LA)]);
    let (status, reply) = ensure_ready(&service, 10_000, body).await.unwrap();

    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(states(&reply), ["ready", "ready"], "{reply}");
    assert_eq!(
        service.counters.hits.load(Ordering::Relaxed) - hits,
        1,
        "the held row, not the new image"
    );
    assert_eq!(
        canned.calls.load(Ordering::Relaxed),
        0,
        "nothing downloaded"
    );
    assert_eq!(
        reply["results"][0]["content_key"],
        multimodal::content_key(IMAGE, 0)
    );
    assert_eq!(
        reply["results"][1]["content_key"],
        multimodal::content_key(LA, 0)
    );
}

/// Every item's outcome is counted once, whichever path answers it: held
/// rows, a held row beside an image, or images alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn each_items_outcome_is_counted_once_on_every_path() {
    let canned = Canned::serving(vec![]);
    let service = holding(Arc::clone(&canned), &[IMAGE]).await;
    let counted = || {
        let c = &service.ready_counters;
        [
            &c.ready,
            &c.failed,
            &c.timeout,
            &c.too_large,
            &c.unheld,
            &service.counters.rejected,
        ]
        .iter()
        .map(|counter| counter.load(Ordering::Relaxed))
        .sum::<u64>()
    };
    let made = counted();
    let key = multimodal::content_key(IMAGE, 0);
    let bodies = [
        (held_url_body("held", "http://origin/expired.png", key), 1),
        (
            mixed_body("mixed", &[held_url_item(IMAGE), inline_item(LA)]),
            2,
        ),
        (ready_body("images", &[PALETTE]), 1),
    ];
    let mut expected = made;
    for (body, items) in bodies {
        let (status, reply) = ensure_ready(&service, 10_000, body).await.unwrap();
        assert_eq!(status, StatusCode::OK, "{reply}");
        expected += items;
        assert_eq!(counted(), expected, "{reply}");
    }
}

/// Beside a held URL item, a URL item whose rows are not held is downloaded:
/// one fetch, for it alone, reported on its own result.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_held_url_beside_an_unheld_one_downloads_only_the_unheld() {
    let canned = Canned::serving(vec![("http://origin/la.png", Ok(LA.to_vec()))]);
    let service = holding(Arc::clone(&canned), &[IMAGE]).await;

    let body = mixed_body(
        "retry",
        &[held_url_item(IMAGE), json!({"url": "http://origin/la.png"})],
    );
    let (status, reply) = ensure_ready(&service, 10_000, body).await.unwrap();

    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(states(&reply), ["ready", "ready"], "{reply}");
    assert_eq!(canned.calls.load(Ordering::Relaxed), 1);
    let (held, fetched) = (&reply["results"][0], &reply["results"][1]);
    assert_eq!(held["content_key"], multimodal::content_key(IMAGE, 0));
    assert!(held.get("downloaded_bytes").is_none(), "{reply}");
    assert_eq!(fetched["content_key"], multimodal::content_key(LA, 0));
    assert_eq!(fetched["downloaded_bytes"], LA.len());
    assert_eq!(fetched["width"], 112);
}

/// Held items between images are answered in the request's order, each
/// with its own key, and only the images carry the layout they were found
/// to have: the router reads both by position.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_mixed_request_is_answered_in_its_order() {
    let other: &[u8] =
        include_bytes!("../../vision-preprocess/testdata/minimax_m3/rgb_trns_112x112.png");
    let canned = Canned::serving(vec![]);
    let service = holding(Arc::clone(&canned), &[IMAGE, PALETTE]).await;

    let body = mixed_body(
        "retry",
        &[
            held_url_item(IMAGE),
            inline_item(LA),
            held_url_item(PALETTE),
            inline_item(other),
        ],
    );
    let (status, reply) = ensure_ready(&service, 10_000, body).await.unwrap();

    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(states(&reply), ["ready"; 4], "{reply}");
    let results = reply["results"].as_array().unwrap();
    for (result, (image, laid_out)) in
        results
            .iter()
            .zip([(IMAGE, false), (LA, true), (PALETTE, false), (other, true)])
    {
        assert_eq!(result["content_key"], multimodal::content_key(image, 0));
        assert_eq!(result.get("tokens").is_some(), laid_out, "{result}");
    }
    assert_eq!(canned.calls.load(Ordering::Relaxed), 0);
}

/// An image rejected beside a held item rejects the held one for its sake,
/// as it does its sibling images, and the held pin goes with the release.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rejected_image_rejects_the_held_items_beside_it() {
    let canned = Canned::serving(vec![]);
    let service = holding(Arc::clone(&canned), &[IMAGE]).await;
    let mut bad = inline_item(LA);
    bad["content_key"] = json!(1);
    let hits = service.counters.hits.load(Ordering::Relaxed);

    let body = mixed_body("retry", &[held_url_item(IMAGE), bad]);
    let (status, reply) = ensure_ready(&service, 10_000, body).await.unwrap();

    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(states(&reply), ["rejected", "rejected"], "{reply}");
    assert_eq!(
        service.counters.hits.load(Ordering::Relaxed),
        hits,
        "a held row answered rejected is no hit"
    );
    assert_eq!(reply["results"][0]["reason"], "another item was rejected");
    assert_eq!(reply["results"][1]["reason"], "content_key mismatch");
    assert_eq!(service.counters.rejected.load(Ordering::Relaxed), 2);
    assert_eq!(service.store.pinned(), 1, "the held key, for the retry");
    store_release(&service, "retry").await;
    assert_eq!(service.store.pinned(), 0);
}

/// A request with an item by key alone is named by key whole or not at all:
/// one unheld URL leaves every URL to download, and pins no held key.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_by_key_not_named_whole_pins_no_held_key() {
    let canned = Canned::serving(vec![]);
    let service = holding(Arc::clone(&canned), &[IMAGE, PALETTE]).await;
    let by_key = json!({"content_key": multimodal::content_key(PALETTE, 0)});

    let body = mixed_body(
        "retry",
        &[
            by_key,
            held_url_item(IMAGE),
            json!({"url": "http://origin/gone.png"}),
        ],
    );
    let (_, reply) = ensure_ready(&service, 10_000, body).await.unwrap();

    assert!(
        states(&reply).iter().all(|state| *state == "rejected"),
        "{reply}"
    );
    assert_eq!(service.store.pins(multimodal::content_key(IMAGE, 0)), 0);
}

/// A mixed retry its queue would outlast is refused whole, before any
/// download, and its held key stays pinned only until its release.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_mixed_retry_shed_by_the_queue_holds_its_pin_until_the_release() {
    let canned = Canned::serving(vec![]);
    let service = holding_image(Arc::clone(&canned)).await;
    service
        .counters
        .timings
        .observe_encode(Duration::from_secs(1));
    let ahead_of_it = ensure_ready(&service, 30_000, ready_body("ahead", &[LA, PALETTE]));
    until("both images are ahead", || ahead(&service) == 2).await;
    let other: &[u8] =
        include_bytes!("../../vision-preprocess/testdata/minimax_m3/rgb_trns_112x112.png");
    let key = multimodal::content_key(IMAGE, 0);

    // Two ahead and one new at a second each outlast three quarters of 1.5 s.
    let body = mixed_body("retry", &[held_url_item(IMAGE), inline_item(other)]);
    let response = ensure_ready_response(&service, 1_500, body).await;

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response.headers()["x-mach-encoder-refusal"],
        "queue_overrun"
    );
    assert_eq!(canned.calls.load(Ordering::Relaxed), 0);
    assert_eq!(service.store.pins(key), 1, "the held key, for the retry");
    store_release(&service, "retry").await;
    assert_eq!(service.store.pins(key), 0);
    ahead_of_it.abort();
}

/// An image rejected beside a held row still encoding is answered at once,
/// the held item rejected with it, without waiting for that row.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rejected_image_does_not_wait_for_a_held_row_still_encoding() {
    let canned = Canned::serving(vec![]);
    let (service, jobs) =
        fetching_service(64 * image_bytes(), 64, Waiting::default(), Some(canned));
    let gate = Arc::new(Semaphore::new(0));
    fake_tower(&service, jobs, Arc::clone(&gate));
    let encoding = ensure_ready(&service, 30_000, ready_body("encoding", &[IMAGE]));
    until("the row is encoding", || {
        service.store.contains(multimodal::content_key(IMAGE, 0))
    })
    .await;
    let mut bad = inline_item(LA);
    bad["content_key"] = json!(1);

    let body = mixed_body("retry", &[held_url_item(IMAGE), bad]);
    let (status, reply) =
        tokio::time::timeout(Duration::from_secs(5), ensure_ready(&service, 20_000, body))
            .await
            .expect("answered before the held row settles")
            .unwrap();

    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(states(&reply), ["rejected", "rejected"], "{reply}");
    assert_eq!(reply["results"][0]["reason"], "another item was rejected");
    assert_eq!(reply["results"][1]["reason"], "content_key mismatch");
    gate.add_permits(1);
    let (_, encoded) = encoding.await.unwrap();
    assert_eq!(states(&encoded), ["ready"]);
}

/// Each way a download fails rejects the request with the item's typed code
/// and the rest for its sake, pinning and encoding nothing. A blocked
/// address reads as any other connection failure.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn each_download_failure_rejects_the_request_with_its_typed_code() {
    use encoder_fetch::FetchError;

    for (body, code) in [
        (Err(FetchError::Status(404)), "image_fetch_status"),
        (
            Err(FetchError::TimedOut("slow".into())),
            "image_fetch_timeout",
        ),
        (Err(FetchError::ExceedsCap), "image_too_large"),
        (
            Err(FetchError::Blocked("10.0.0.1 is blocked".into())),
            "image_fetch_failed",
        ),
        (
            Err(FetchError::Fetch("connection refused".into())),
            "image_fetch_failed",
        ),
        (Err(FetchError::Empty), "image_fetch_failed"),
        (Ok(b"<html>".repeat(20)), "invalid_image_format"),
        (Ok(b"<html>".to_vec()), "invalid_image_format"),
    ] {
        let canned = Canned::serving(vec![
            ("http://origin/good.png", Ok(IMAGE.to_vec())),
            ("http://origin/bad", body),
        ]);
        let (service, mut jobs) =
            fetching_service(8 * image_bytes(), 8, Waiting::default(), Some(canned));
        let (status, reply) = ensure_ready(
            &service,
            10_000,
            url_body("r", &["http://origin/good.png", "http://origin/bad"]),
        )
        .await
        .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(states(&reply), ["rejected", "rejected"], "{code}");
        let bad = &reply["results"][1];
        assert_eq!(bad["code"], code, "{reply}");
        assert_eq!(reply["results"][0]["reason"], "another item was rejected");
        assert!(reply["results"][0].get("code").is_none());
        let reason = bad["reason"].as_str().unwrap();
        assert!(
            !reason.contains("10.0.0.1") && !reason.contains("block"),
            "{reason}"
        );
        assert_eq!(service.store.pinned(), 0);
        assert!(jobs.try_recv().is_err());
        assert_eq!(service.waiting.pending(), 0);
    }
}

/// A download the encoder could not run (no fetch thread) is the encoder's
/// fault: every item fails, retryable on another replica, and the URL is not
/// blamed with a 400 code.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_download_the_encoder_could_not_run_fails_rather_than_rejects() {
    use encoder_fetch::FetchError;

    let canned = Canned::serving(vec![
        ("http://origin/good.png", Ok(IMAGE.to_vec())),
        (
            "http://origin/bad",
            Err(FetchError::Local("no fetch thread".into())),
        ),
    ]);
    let (service, _jobs) = fetching_service(8 * image_bytes(), 8, Waiting::default(), Some(canned));
    let (status, reply) = ensure_ready(
        &service,
        10_000,
        url_body("r", &["http://origin/good.png", "http://origin/bad"]),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(states(&reply), ["failed", "failed"], "{reply}");
    assert!(reply["results"][1].get("code").is_none(), "{reply}");
}

/// A URL that is not http(s) is refused before any download.
#[tokio::test]
async fn a_url_that_is_not_http_is_an_invalid_image_url() {
    let canned = Canned::serving(Vec::new());
    let (service, _jobs) = fetching_service(
        8 * image_bytes(),
        8,
        Waiting::default(),
        Some(canned.clone()),
    );
    let (_, reply) = ensure_ready(&service, 1_000, url_body("r", &["file:///etc/passwd"]))
        .await
        .unwrap();
    assert_eq!(reply["results"][0]["code"], "invalid_image_url");
    assert_eq!(canned.calls.load(Ordering::Relaxed), 0);
}

/// The production client refuses a non-public address, and the reply says
/// only that the fetch failed.
#[tokio::test]
async fn an_ssrf_blocked_url_reads_as_a_plain_fetch_failure() {
    let (service, _jobs) = fetching_service(
        8 * image_bytes(),
        8,
        Waiting::default(),
        Some(Arc::new(engine_encoder::url_fetcher(1 << 20))),
    );
    for url in ["http://127.0.0.1:9/a.png", "http://169.254.169.254/latest"] {
        let (_, reply) = ensure_ready(&service, 5_000, url_body("r", &[url]))
            .await
            .unwrap();
        let item = &reply["results"][0];
        assert_eq!(item["code"], "image_fetch_failed", "{reply}");
        assert_eq!(item["reason"], "the image URL could not be fetched");
    }
}

/// Header fine, pixels corrupt: the image fails preprocessing, and the
/// reply names it `invalid_image_data`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn corrupt_pixels_are_invalid_image_data() {
    let corrupt = IMAGE[..200].to_vec();
    let canned = Canned::serving(vec![("http://origin/corrupt.png", Ok(corrupt))]);
    let (service, jobs) = fetching_service(8 * image_bytes(), 8, Waiting::default(), Some(canned));
    fake_tower(&service, jobs, open_gate());
    let (_, reply) = ensure_ready(
        &service,
        10_000,
        url_body("r", &["http://origin/corrupt.png"]),
    )
    .await
    .unwrap();
    assert_eq!(states(&reply), ["rejected"], "{reply}");
    assert_eq!(reply["results"][0]["code"], "invalid_image_data");
}

/// The router's expected key guards a retry: a URL whose image changed is
/// refused as `media_changed`.
#[tokio::test]
async fn a_url_whose_image_changed_is_refused_as_media_changed() {
    let canned = Canned::serving(vec![("http://origin/a.png", Ok(LA.to_vec()))]);
    let (service, mut jobs) =
        fetching_service(8 * image_bytes(), 8, Waiting::default(), Some(canned));
    let body = json!({"request_id": "r", "model": MODEL, "items": [
        {"url": "http://origin/a.png", "expected_key": multimodal::content_key(IMAGE, 0)}]});
    let (_, reply) = ensure_ready(&service, 1_000, body).await.unwrap();
    assert_eq!(reply["results"][0]["code"], "media_changed");
    assert_eq!(service.counters.rejected.load(Ordering::Relaxed), 1);
    assert!(jobs.try_recv().is_err());
}

/// Downloaded bytes are charged to `--max-waiting-bytes` as they arrive: a
/// download past it refuses the whole request as overload, not as the
/// client's fault, and leaves no charge behind.
#[tokio::test]
async fn downloads_past_the_waiting_budget_are_refused_as_overload() {
    let canned = Canned::serving(vec![("http://origin/a.png", Ok(IMAGE.to_vec()))]);
    let (service, _jobs) = fetching_service(
        8 * image_bytes(),
        8,
        Waiting::new(8, 4096, Duration::from_mins(1)),
        Some(canned),
    );
    // A declared length, so the body itself is charged only its own size.
    let body = url_body("r", &["http://origin/a.png"]).to_string();
    let response = router(Arc::clone(&service))
        .oneshot(
            Request::post("/v1/embeddings/ensure_ready?wait_ms=1000")
                .header("content-type", "application/json")
                .header("content-length", body.len())
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers()["retry-after"], "1");
    until("the charge is released", || service.waiting.bytes() == 0).await;
    let text = metrics_text(Arc::clone(&service)).await;
    assert!(
        text.contains(r#"mach_encoder_ensures_overloaded_total{reason="waiting_full"} 1"#),
        "{text}"
    );
    assert!(
        text.contains(r#"mach_encoder_url_fetches_total{outcome="overloaded"} 1"#),
        "{text}"
    );
    // The shed is an answered request: it counts in the wait histogram.
    assert!(
        text.contains("mach_encoder_ensure_wait_milliseconds_count 1"),
        "{text}"
    );
}

/// The request's images together are held to the router's budget: a
/// download that takes the request past it is the client's
/// `media_over_budget`, and the bytes it received before it stopped are
/// counted.
#[tokio::test]
async fn downloads_past_the_request_budget_are_media_over_budget() {
    let big = vec![0x89; 3 << 20];
    let mut png = IMAGE.to_vec();
    png.extend_from_slice(&big);
    let canned = Canned::serving(vec![
        ("http://origin/a.png", Ok(png.clone())),
        ("http://origin/b.png", Ok(png.clone())),
    ]);
    let (service, mut jobs) =
        fetching_service(64 * image_bytes(), 8, Waiting::default(), Some(canned));
    // Two images fit no budget smaller than both together.
    let per_request = png.len() as u64 + (1 << 20);
    let mut body = url_body("r", &["http://origin/a.png", "http://origin/b.png"]);
    body["budget_bytes"] = json!(per_request);
    let (status, reply) = ensure_ready(&service, 10_000, body).await.unwrap();
    assert_eq!(status, StatusCode::OK);
    let codes: Vec<&Value> = reply["results"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|item| item.get("code"))
        .collect();
    assert_eq!(codes, [&json!("media_over_budget")], "{reply}");
    assert!(jobs.try_recv().is_err());
    let text = metrics_text(Arc::clone(&service)).await;
    // Downloads run side by side, so more than one can cross the budget.
    let over: u64 = text
        .lines()
        .find_map(|line| {
            line.strip_prefix(r#"mach_encoder_url_fetches_total{outcome="media_over_budget"} "#)
        })
        .unwrap()
        .parse()
        .unwrap();
    assert!(over >= 1, "{text}");
    let received: u64 = text
        .lines()
        .find_map(|line| line.strip_prefix("mach_encoder_url_fetch_bytes_total "))
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        received > per_request,
        "partial downloads count: {received}"
    );
}

/// An image streamed past its per-image cap with no declared length is
/// `image_too_large`, as one that declares its length is, even when it is
/// also past the request's budget.
#[tokio::test]
async fn a_streamed_image_over_its_cap_is_too_large_not_over_budget() {
    let mut png = IMAGE.to_vec();
    png.extend_from_slice(&vec![0x89; 3 << 20]);
    let canned = Canned::capped(vec![("http://origin/a.png", Ok(png))], 1 << 20);
    let (service, mut jobs) =
        fetching_service(64 * image_bytes(), 8, Waiting::default(), Some(canned));
    let mut body = url_body("r", &["http://origin/a.png"]);
    body["budget_bytes"] = json!(2 << 20);
    let (status, reply) = ensure_ready(&service, 10_000, body).await.unwrap();
    assert_eq!(status, StatusCode::OK);
    let codes: Vec<&Value> = reply["results"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|item| item.get("code"))
        .collect();
    assert_eq!(codes, [&json!("image_too_large")], "{reply}");
    assert!(jobs.try_recv().is_err());
}

/// Serves nothing until told to stop, as a slow origin does.
struct Stalled;

impl UrlFetcher for Stalled {
    fn fetch(
        &self,
        _url: &str,
        _deadline: std::time::Instant,
        stop: &dyn Fn() -> bool,
        _admit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Vec<u8>, encoder_fetch::FetchError> {
        while !stop() {
            std::thread::sleep(Duration::from_millis(5));
        }
        Err(encoder_fetch::FetchError::Refused)
    }
}

/// Sends nothing until the deadline it was given, then times out, as an
/// origin that trickles its body does under the real fetcher.
struct Trickling;

impl UrlFetcher for Trickling {
    fn fetch(
        &self,
        _url: &str,
        deadline: std::time::Instant,
        stop: &dyn Fn() -> bool,
        _admit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Vec<u8>, encoder_fetch::FetchError> {
        while std::time::Instant::now() < deadline {
            if stop() {
                return Err(encoder_fetch::FetchError::Refused);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Err(encoder_fetch::FetchError::TimedOut(
            "timed out reading response".into(),
        ))
    }
}

/// An origin too slow to finish within the request's wait is answered, a
/// margin before the wait ends, as that image's `image_fetch_timeout`, not
/// as the request running out of time; a download left too little of the
/// wait to try the origin fairly is still the encoder's timeout.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slow_origin_is_the_items_fetch_timeout_within_the_wait() {
    let (service, _jobs) = fetching_service(
        8 * image_bytes(),
        8,
        Waiting::default(),
        Some(Arc::new(Trickling)),
    );
    let started = std::time::Instant::now();
    let (status, reply) = ensure_ready(
        &service,
        3_000,
        url_body("r", &["http://origin/good.png", "http://origin/slow.png"]),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::OK);
    let codes: Vec<&Value> = reply["results"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|item| item.get("code"))
        .collect();
    assert_eq!(codes, ["image_fetch_timeout"], "{reply}");
    assert!(
        started.elapsed() < Duration::from_millis(2_900),
        "answered before the wait ended"
    );
    let counted = r#"mach_encoder_url_fetches_total{outcome="image_fetch_timeout"}"#;
    let text = metrics_text(Arc::clone(&service)).await;
    assert!(text.contains(counted), "{text}");

    let (_, reply) = ensure_ready(&service, 300, url_body("s", &["http://origin/slow.png"]))
        .await
        .unwrap();
    assert_eq!(states(&reply), ["timeout"], "{reply}");
}

/// Panics, as a download task with a bug would.
struct Panicking;

impl UrlFetcher for Panicking {
    fn fetch(
        &self,
        _url: &str,
        _deadline: std::time::Instant,
        _stop: &dyn Fn() -> bool,
        _admit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Vec<u8>, encoder_fetch::FetchError> {
        panic!("a download task with a bug");
    }
}

/// A download stopped by the request's wait counts as `deadline`, and one
/// whose task panicked as `internal`: neither is a sibling's cancellation.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_download_cut_by_the_wait_or_a_panic_is_counted_as_such() {
    for (fetcher, outcome) in [
        (Arc::new(Stalled) as Arc<dyn UrlFetcher>, "deadline"),
        (Arc::new(Panicking) as Arc<dyn UrlFetcher>, "internal"),
    ] {
        let (service, _jobs) =
            fetching_service(8 * image_bytes(), 8, Waiting::default(), Some(fetcher));
        let _reply = ensure_ready(&service, 1_000, url_body("r", &["http://origin/a.png"]))
            .await
            .unwrap();
        let counted = format!(r#"mach_encoder_url_fetches_total{{outcome="{outcome}"}} 1"#);
        let mut text = String::new();
        for _ in 0..200 {
            text = metrics_text(Arc::clone(&service)).await;
            if text.contains(&counted) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(text.contains(&counted), "{outcome}: {text}");
    }
}

/// A request whose inline and downloaded images come to exactly its budget
/// is admitted: an inline image counts its decoded bytes, base64 padding
/// left out.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn images_exactly_at_the_budget_are_admitted() {
    let canned = Canned::serving(vec![("http://origin/la.png", Ok(LA.to_vec()))]);
    let (service, jobs) = fetching_service(8 * image_bytes(), 8, Waiting::default(), Some(canned));
    fake_tower(&service, jobs, open_gate());
    let inline = [IMAGE, &IMAGE[..IMAGE.len() - 1]]
        .into_iter()
        .find(|image| image.len() % 3 != 0)
        .unwrap();
    let body = json!({"request_id": "r", "model": MODEL,
    "budget_bytes": inline.len() + LA.len(),
    "items": [
        {"url": "http://origin/la.png"},
        {"content_key": multimodal::content_key(inline, 0), "data": STANDARD.encode(inline)},
    ]});
    let (_, reply) = ensure_ready(&service, 10_000, body).await.unwrap();
    assert!(
        reply["results"]
            .as_array()
            .unwrap()
            .iter()
            .all(|item| item.get("code").is_none()),
        "{reply}"
    );
}

/// Each URL item reports the bytes it downloaded, and an inline item of the
/// same image reports none: the count follows the item, not the image.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_a_url_item_reports_its_downloaded_bytes() {
    let canned = Canned::serving(vec![("http://origin/a.png", Ok(IMAGE.to_vec()))]);
    let (service, jobs) = fetching_service(8 * image_bytes(), 8, Waiting::default(), Some(canned));
    fake_tower(&service, jobs, open_gate());
    let body = json!({"request_id": "r", "model": MODEL, "items": [
        {"url": "http://origin/a.png"},
        {"content_key": multimodal::content_key(IMAGE, 0), "data": STANDARD.encode(IMAGE)},
    ]});
    let (_, reply) = ensure_ready(&service, 10_000, body).await.unwrap();
    assert_eq!(states(&reply), ["ready", "ready"], "{reply}");
    assert_eq!(reply["results"][0]["downloaded_bytes"], IMAGE.len());
    assert!(reply["results"][1].get("downloaded_bytes").is_none());
}

/// An inline item that carries the rows its router laid it out to is sized
/// by them, without the header read.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_inline_item_with_its_rows_is_sized_by_them() {
    let (service, mut jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let info = json_of(get(Arc::clone(&service), "/v1/info").await).await;
    assert_eq!(info["holds_by_key"], true);
    let rows = multimodal::profile("gemma4")
        .unwrap()
        .image_layout(112, 112, None)
        .unwrap()
        .token_count;
    let key = multimodal::content_key(IMAGE, 0);
    let body = json!({"request_id": "r", "model": MODEL, "items": [
        {"content_key": key, "data": STANDARD.encode(IMAGE), "tokens": rows},
    ]});
    let pending = ensure_ready(&service, 10_000, body);
    let job = jobs.recv().await.unwrap();
    assert_eq!(job.parts[0].key, key);
    assert_eq!(job.parts[0].meta.rows, u64::from(rows));
    let len = usize::try_from(job.parts[0].meta.byte_len().unwrap()).unwrap();
    service.store.finish(
        job.parts[0].key,
        job.parts[0].generation.as_ref().unwrap(),
        job.parts[0].meta,
        Some(vec![7; len].into()),
    );
    let (_, reply) = pending.await.unwrap();
    assert_eq!(states(&reply), ["ready"], "{reply}");
    assert!(reply["results"][0].get("width").is_none(), "{reply}");
}

/// Rows the router got wrong do not reach the store: preprocessing lays the
/// image out itself and fails an item whose rows differ.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_inline_item_whose_rows_disagree_with_its_pixels_fails() {
    let (service, _jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let key = multimodal::content_key(IMAGE, 0);
    let body = json!({"request_id": "r", "model": MODEL, "items": [
        {"content_key": key, "data": STANDARD.encode(IMAGE), "tokens": 1},
    ]});
    let (_, reply) = ensure_ready(&service, 10_000, body).await.unwrap();
    assert_eq!(states(&reply), ["failed"], "{reply}");
    assert!(!service.store.contains(key));
}

/// An item with its rows is still keyed: bytes sent under another image's
/// key never store rows under that key, which the store serves to anyone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_inline_item_with_its_rows_under_another_images_key_is_rejected() {
    let (service, mut jobs) = ready_service(8 * image_bytes(), 8, Waiting::default());
    let rows = multimodal::profile("gemma4")
        .unwrap()
        .image_layout(112, 112, None)
        .unwrap()
        .token_count;
    let other = multimodal::content_key(LA, 0);
    let body = json!({"request_id": "r", "model": MODEL, "items": [
        {"content_key": other, "data": STANDARD.encode(IMAGE), "tokens": rows},
    ]});
    let (_, reply) = ensure_ready(&service, 10_000, body).await.unwrap();
    assert_eq!(states(&reply), ["rejected"], "{reply}");
    assert_eq!(reply["results"][0]["reason"], "content_key mismatch");
    assert!(jobs.try_recv().is_err());
    assert!(!service.store.contains(other));
}

/// URL items count as new images before they are downloaded, so the queue
/// check sheds them before any download starts.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn url_items_are_shed_by_the_queue_check_before_downloading() {
    let canned = Canned::serving(vec![("http://origin/a.png", Ok(PALETTE.to_vec()))]);
    let (service, jobs) = fetching_service(
        64 * image_bytes(),
        64,
        Waiting::default(),
        Some(canned.clone()),
    );
    fake_tower(&service, jobs, Arc::new(Semaphore::new(0)));
    service
        .counters
        .timings
        .observe_encode(Duration::from_secs(1));
    let first = ensure_ready(&service, 30_000, ready_body("two", &[IMAGE, LA]));
    until("both images are ahead", || ahead(&service) == 2).await;
    until("both images are queued", || service.waiting.pending() == 0).await;

    let refused =
        ensure_ready_response(&service, 3_500, url_body("late", &["http://origin/a.png"])).await;
    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        refused.headers()[engine_encoder::REFUSAL_HEADER],
        "queue_overrun"
    );
    assert_eq!(
        canned.calls.load(Ordering::Relaxed),
        0,
        "nothing downloaded"
    );
    first.abort();
}

/// A URL whose host does not parse is the client's `invalid_image_url`, not
/// a failure to connect.
#[tokio::test]
async fn a_url_that_does_not_parse_is_an_invalid_image_url() {
    let (service, _jobs) = fetching_service(
        8 * image_bytes(),
        8,
        Waiting::default(),
        Some(Arc::new(engine_encoder::url_fetcher(1 << 20))),
    );
    let (_, reply) = ensure_ready(
        &service,
        5_000,
        url_body("r", &["http://[not-a-host/a.png"]),
    )
    .await
    .unwrap();
    assert_eq!(reply["results"][0]["code"], "invalid_image_url", "{reply}");
}

/// An item with both an image and a URL is refused rather than guessed at.
#[tokio::test]
async fn an_item_with_both_an_image_and_a_url_is_rejected() {
    let canned = Canned::serving(vec![("http://origin/a.png", Ok(IMAGE.to_vec()))]);
    let (service, mut jobs) = fetching_service(
        8 * image_bytes(),
        8,
        Waiting::default(),
        Some(canned.clone()),
    );
    let body = json!({"request_id": "r", "model": MODEL, "items": [{
        "content_key": multimodal::content_key(LA, 0),
        "data": STANDARD.encode(LA),
        "url": "http://origin/a.png"}]});
    let (_, reply) = ensure_ready(&service, 1_000, body).await.unwrap();
    assert_eq!(states(&reply), ["rejected"]);
    assert_eq!(service.counters.rejected.load(Ordering::Relaxed), 1);
    assert_eq!(canned.calls.load(Ordering::Relaxed), 0);
    assert!(jobs.try_recv().is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abandoned_queued_and_pending_images_do_not_refuse_new_work() {
    let (service, jobs) = ready_service(8 * image_bytes(), 1, Waiting::default());
    let gate = Arc::new(Semaphore::new(0));
    let abandoned = abandoning_tower(&service, jobs, Arc::clone(&gate));
    service
        .counters
        .timings
        .observe_encode(Duration::from_secs(1));
    let first = ensure_ready(&service, 30_000, ready_body("abandoned", &[IMAGE, LA]));
    until("one queued and one pending", || {
        queued(&service) == 1 && service.waiting.pending() == 1
    })
    .await;
    store_release(&service, "abandoned").await;

    let next = ensure_ready(&service, 1_500, ready_body("next", &[PALETTE]));
    let key = multimodal::content_key(PALETTE, 0);
    until("new work admitted despite abandoned jobs", || {
        service.store.pins(key) == 1
    })
    .await;
    gate.add_permits(3);
    let (_, reply) = next.await.unwrap();
    assert_eq!(states(&reply), ["ready"]);
    assert_eq!(abandoned.load(Ordering::Relaxed), 2);
    assert_eq!(
        service
            .counters
            .overloaded
            .queue_overrun
            .load(Ordering::Relaxed),
        0
    );
    first.abort();
}

const VIDEO: &[u8] =
    include_bytes!("../../vision-preprocess/testdata/tiny_16f_8fps_64x64_nobframes.mp4");

fn video_service() -> (Arc<Service>, mpsc::Receiver<engine_encoder::Job>) {
    let (mut service, jobs) = service();
    Arc::get_mut(&mut service).unwrap().video =
        engine_encoder::video::VideoState::new(Some(Arc::new(video_frames())), 1);
    (service, jobs)
}

fn video_body(id: &str) -> Value {
    json!({"request_id": id, "model": MODEL, "items": [{"modality": "video", "data": STANDARD.encode(VIDEO)}]})
}

#[tokio::test]
async fn video_parts_labels_cache_and_decode_permit() {
    let (service, mut jobs) = video_service();
    let request = tokio::spawn(post(
        service.clone(),
        "/v1/embeddings/ensure_ready?wait_ms=30000",
        video_body("clip"),
    ));
    let job = tokio::time::timeout(Duration::from_secs(10), jobs.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(service.video.permits.available_permits(), 0);
    assert!(job.video_permit.is_some());
    assert_eq!(job.parts.len(), 16);
    for (frame, part) in job.parts.iter().enumerate() {
        assert_eq!(
            part.key,
            multimodal::frame_content_key(
                multimodal::content_key(VIDEO, 0),
                u32::try_from(frame).unwrap()
            )
        );
        assert_eq!(part.meta.rows, 64);
    }
    let mut encoder = RecordingClipEncoder {
        expected: job
            .parts
            .iter()
            .map(|part| std::ptr::from_ref(&part.source) as usize)
            .collect(),
        calls: 0,
    };
    encode_job(
        &mut FakeBridge::new(),
        &mut encoder,
        &service.store,
        &service.counters.timings,
        &job,
    );
    assert_eq!(encoder.calls, 1);
    for (index, part) in job.parts.iter().enumerate() {
        let Lookup::Ready(_, bytes) = service.store.wait_ready(part.key).await else {
            panic!("part rows were not finished");
        };
        assert_eq!(&*bytes, vec![u8::try_from(index).unwrap(); 512]);
    }
    assert!(jobs.try_recv().is_err());
    drop(job);
    let reply = json_of(request.await.unwrap()).await;
    let item = &reply["results"][0];
    assert_eq!(item["state"], "ready");
    assert_eq!(item["runs"], 16);
    assert_eq!(item["tokens"], 64);
    assert_eq!(item["width"], 64);
    assert_eq!(item["labels"].as_array().unwrap().len(), 16);
    assert_eq!(item["parts"].as_array().unwrap().len(), 16);
    assert_eq!(service.video.permits.available_permits(), 1);
    assert_eq!(service.ready_counters.ready.load(Ordering::Relaxed), 1);
    assert_eq!(service.video.outcomes.ready.load(Ordering::Relaxed), 16);
    assert_eq!(service.counters.hits.load(Ordering::Relaxed), 0);
    let held_permit = service.video.permits.acquire().await.unwrap();
    let cached = post(
        service.clone(),
        "/v1/embeddings/ensure_ready?wait_ms=100",
        video_body("cached"),
    )
    .await;
    assert_eq!(json_of(cached).await["results"][0]["state"], "ready");
    // Each of the clip's 16 stored parts was held.
    assert_eq!(service.counters.hits.load(Ordering::Relaxed), 16);
    assert!(jobs.try_recv().is_err());
    drop(held_permit);
}

#[tokio::test]
async fn video_url_and_mixed_image_request() {
    let (mut service, mut jobs) = video_service();
    Arc::get_mut(&mut service).unwrap().fetcher = Some(Canned::serving(vec![(
        "https://video.test/clip",
        Ok(VIDEO.to_vec()),
    )]));
    let image_key = multimodal::content_key(IMAGE, 0);
    let rows = multimodal::profile("gemma4")
        .unwrap()
        .image_layout(112, 112, None)
        .unwrap()
        .token_count;
    let request = tokio::spawn(post(
        service.clone(),
        "/v1/embeddings/ensure_ready?wait_ms=30000",
        json!({
            "request_id": "mixed", "model": MODEL, "items": [
                {"modality": "video", "url": "https://video.test/clip"},
                {"data": STANDARD.encode(IMAGE), "content_key": image_key, "tokens": rows}
            ]
        }),
    ));
    for _ in 0..2 {
        let job = tokio::time::timeout(Duration::from_secs(10), jobs.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(job.video_permit.is_none(), job.parts[0].key == image_key);
        for part in &job.parts {
            if let Some(generation) = &part.generation {
                service.store.finish(
                    part.key,
                    generation,
                    part.meta,
                    Some(vec![0; usize::try_from(part.meta.byte_len().unwrap()).unwrap()].into()),
                );
            }
        }
    }
    let reply = json_of(request.await.unwrap()).await;
    assert_eq!(reply["results"][0]["state"], "ready");
    assert_eq!(reply["results"][1]["state"], "ready");
    assert_eq!(reply["results"][0]["downloaded_bytes"], VIDEO.len());
    assert_eq!(reply["results"][1]["content_key"], image_key);
    assert!(reply["results"][1].get("width").is_none());
    assert!(reply["results"][1].get("downloaded_bytes").is_none());
}

#[tokio::test]
async fn video_key_only_broken_clip_and_store_bound() {
    let (mut service, mut jobs) = video_service();
    let response = post(service.clone(), "/v1/embeddings/ensure_ready", json!({"request_id":"key", "model":MODEL, "items":[{"modality":"video", "content_key":123}]})).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let broken = json!({"request_id":"broken", "model":MODEL, "items":[{"modality":"video", "data":STANDARD.encode(b"broken clip")} ]});
    for _ in 0..2 {
        let reply = json_of(
            post(
                service.clone(),
                "/v1/embeddings/ensure_ready",
                broken.clone(),
            )
            .await,
        )
        .await;
        assert_eq!(reply["results"][0]["code"], "invalid_video_data");
    }
    assert!(jobs.try_recv().is_err());
    Arc::get_mut(&mut service).unwrap().store = Arc::new(Store::new(
        100,
        Duration::from_secs(60),
        Duration::from_secs(60),
    ));
    let reply =
        json_of(post(service, "/v1/embeddings/ensure_ready", video_body("large")).await).await;
    assert_eq!(reply["results"][0]["code"], "video_too_large");
}

#[tokio::test]
async fn video_fetch_codes_are_modality_specific() {
    use encoder_fetch::FetchError;
    let cases = [
        (FetchError::Status(404), "video_fetch_status"),
        (FetchError::ExceedsCap, "video_too_large"),
        (FetchError::Empty, "video_fetch_failed"),
        (
            FetchError::Blocked("private address".into()),
            "video_fetch_failed",
        ),
        (
            FetchError::TimedOut("read timed out".into()),
            "video_fetch_timeout",
        ),
        (FetchError::UnsupportedScheme, "invalid_video_url"),
    ];
    for (failure, code) in cases {
        let (mut service, _jobs) = video_service();
        Arc::get_mut(&mut service).unwrap().fetcher = Some(Canned::serving(vec![(
            "https://video.test/fail",
            Err(failure),
        )]));
        let reply = json_of(post(service, "/v1/embeddings/ensure_ready", json!({"request_id":"fetch", "model":MODEL, "items":[{"modality":"video", "url":"https://video.test/fail"}]})).await).await;
        assert_eq!(reply["results"][0]["code"], code);
    }
}

#[tokio::test]
async fn video_downloads_preserve_the_request_budget_error() {
    let (mut service, mut jobs) = video_service();
    Arc::get_mut(&mut service).unwrap().fetcher = Some(Canned::serving(vec![(
        "https://video.test/clip",
        Ok(VIDEO.to_vec()),
    )]));
    let reply = json_of(
        tokio::time::timeout(
            Duration::from_secs(5),
            post(
                service.clone(),
                "/v1/embeddings/ensure_ready",
                json!({"request_id": "budget", "model": MODEL, "budget_bytes": 1,
            "items": [{"modality": "video", "url": "https://video.test/clip"}]}),
            ),
        )
        .await
        .expect("over-budget video must be rejected before encoding"),
    )
    .await;
    assert_eq!(reply["results"][0]["code"], "media_over_budget");
    assert!(jobs.try_recv().is_err());
    assert!(service.counters.fetches.bytes.load(Ordering::Relaxed) > 1);
}

struct BrokenVideoDecoder {
    failure: &'static str,
    frames: FixedFrames,
    decodes: Arc<std::sync::atomic::AtomicUsize>,
    plans: Arc<std::sync::atomic::AtomicUsize>,
}

impl engine_core::media_ingest::FrameItemPreprocessor for BrokenVideoDecoder {
    fn plan_frames(
        &self,
        bytes: &[u8],
    ) -> Result<vision_preprocess::FrameClipPlan, vision_preprocess::PreprocessError> {
        self.plans.fetch_add(1, Ordering::Relaxed);
        if self.failure == "plan" {
            return Err(vision_preprocess::PreprocessError::Layout(
                "a zero frame width".into(),
            ));
        }
        if self.failure == "codec" {
            return Err(vision_preprocess::PreprocessError::UnsupportedVideoCodec(
                "mp4v is neither H.264 nor H.265".into(),
            ));
        }
        engine_core::media_ingest::FrameItemPreprocessor::plan_frames(&self.frames, bytes)
    }

    fn prepare_frames(
        &self,
        _bytes: &[u8],
        _count: usize,
    ) -> Result<Vec<(usize, engine_core::PreparedImageItem)>, vision_preprocess::PreprocessError>
    {
        panic!("planned decode required")
    }

    fn prepare_planned_frames(
        &self,
        _bytes: &[u8],
        _plan: &vision_preprocess::FrameClipPlan,
    ) -> Result<Vec<(usize, engine_core::PreparedImageItem)>, vision_preprocess::PreprocessError>
    {
        self.decodes.fetch_add(1, Ordering::Relaxed);
        match self.failure {
            "internal" => Err(vision_preprocess::PreprocessError::Internal(
                "server failed".into(),
            )),
            "config" => Err(vision_preprocess::PreprocessError::Config(
                "bad pipeline".into(),
            )),
            "backend" => Err(vision_preprocess::PreprocessError::Backend(
                "swscale: out of memory".into(),
            )),
            "count" => Ok(Vec::new()),
            "join" => panic!("decode worker failed"),
            _ => Err(vision_preprocess::PreprocessError::Decode(
                "damaged sample".into(),
            )),
        }
    }
}

impl engine_core::VideoItemPreprocessor for BrokenVideoDecoder {
    fn pipeline(&self) -> engine_core::VideoPipeline<'_> {
        engine_core::VideoPipeline::PerFrame(self)
    }
}

/// A planner's codec refusal reaches the client as the clip's format
/// error, before any decode.
#[tokio::test]
async fn video_unsupported_codec_is_a_format_error() {
    let (mut service, _jobs) = video_service();
    let decodes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    Arc::get_mut(&mut service).unwrap().video.pipeline = Some(Arc::new(BrokenVideoDecoder {
        failure: "codec",
        frames: video_frames(),
        decodes: decodes.clone(),
        plans: Arc::default(),
    }));
    let reply = json_of(
        post(
            service,
            "/v1/embeddings/ensure_ready",
            json!({"request_id": "codec", "model": MODEL,
                "items": [{"modality": "video", "data": STANDARD.encode(VIDEO)}]}),
        )
        .await,
    )
    .await;
    assert_eq!(reply["results"][0]["state"], "rejected", "{reply}");
    assert_eq!(
        reply["results"][0]["code"], "invalid_video_format",
        "{reply}"
    );
    assert!(
        reply["results"][0]["reason"]
            .as_str()
            .unwrap()
            .contains("neither H.264 nor H.265"),
        "{reply}"
    );
    assert_eq!(decodes.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn negative_video_cache_rejects_without_another_decode() {
    let (mut service, mut jobs) = video_service();
    let decodes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    Arc::get_mut(&mut service).unwrap().video.pipeline = Some(Arc::new(BrokenVideoDecoder {
        failure: "decode",
        frames: video_frames(),
        decodes: decodes.clone(),
        plans: Arc::default(),
    }));
    let first = json_of(
        post(
            service.clone(),
            "/v1/embeddings/ensure_ready?wait_ms=30000",
            video_body("broken-first"),
        )
        .await,
    )
    .await;
    assert_eq!(first["results"][0]["code"], "invalid_video_data");
    assert_eq!(decodes.load(Ordering::Relaxed), 1);
    let _permit = service.video.permits.acquire().await.unwrap();
    let second = tokio::time::timeout(
        Duration::from_secs(1),
        post(
            service.clone(),
            "/v1/embeddings/ensure_ready?wait_ms=30000",
            video_body("broken-second"),
        ),
    )
    .await
    .unwrap();
    assert_eq!(
        json_of(second).await["results"][0]["code"],
        "invalid_video_data"
    );
    assert_eq!(decodes.load(Ordering::Relaxed), 1);
    assert!(jobs.try_recv().is_err());
}

/// A clip its planner refuses, as for a zero frame width, is the clip's
/// fault: a cached `invalid_video_format`, planned once, never a server
/// failure.
#[tokio::test]
async fn a_clip_declaring_a_zero_width_is_a_cached_format_error() {
    let (mut service, mut jobs) = video_service();
    let decodes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let plans = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    Arc::get_mut(&mut service).unwrap().video.pipeline = Some(Arc::new(BrokenVideoDecoder {
        failure: "plan",
        frames: video_frames(),
        decodes: decodes.clone(),
        plans: plans.clone(),
    }));
    // The visual sample entry's width sits 28 bytes past its `avc1` tag.
    let mut clip = VIDEO.to_vec();
    let entry = clip.windows(4).rposition(|tag| tag == b"avc1").unwrap();
    clip[entry + 28..entry + 30].copy_from_slice(&[0, 0]);
    for attempt in 1..=2 {
        let reply = json_of(
            post(
                service.clone(),
                "/v1/embeddings/ensure_ready",
                json!({"request_id": format!("zero-{attempt}"), "model": MODEL,
                    "items": [{"modality": "video", "data": STANDARD.encode(&clip)}]}),
            )
            .await,
        )
        .await;
        assert_eq!(reply["results"][0]["state"], "rejected", "{reply}");
        assert_eq!(
            reply["results"][0]["code"], "invalid_video_format",
            "{reply}"
        );
        assert_eq!(plans.load(Ordering::Relaxed), 1);
    }
    assert_eq!(decodes.load(Ordering::Relaxed), 0);
    assert!(jobs.try_recv().is_err());
}

#[tokio::test]
async fn video_queue_estimate_counts_parts() {
    let (service, _jobs) = video_service();
    service
        .counters
        .timings
        .observe_encode(Duration::from_millis(50));
    let image = ensure_ready(&service, 30_000, ready_body("ahead", &[IMAGE]));
    until("image queued", || ahead(&service) > 0).await;
    let refused = post(
        service.clone(),
        "/v1/embeddings/ensure_ready?wait_ms=500",
        video_body("parts"),
    )
    .await;
    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        refused.headers()[engine_encoder::REFUSAL_HEADER],
        "queue_overrun"
    );
    assert!(!service.store.contains(multimodal::frame_content_key(
        multimodal::content_key(VIDEO, 0),
        0
    )));
    image.abort();
}

struct SlowVideoCheck(Arc<dyn engine_core::VideoItemPreprocessor>);

impl engine_core::VideoItemPreprocessor for SlowVideoCheck {
    fn pipeline(&self) -> engine_core::VideoPipeline<'_> {
        std::thread::sleep(Duration::from_millis(200));
        self.0.pipeline()
    }
}

#[tokio::test]
async fn video_check_timeout_is_an_item_reply_and_keeps_its_charge() {
    let (mut service, mut jobs) = video_service();
    let video = &mut Arc::get_mut(&mut service).unwrap().video;
    video.pipeline = Some(Arc::new(SlowVideoCheck(video.pipeline.take().unwrap())));
    let response = post(
        service.clone(),
        "/v1/embeddings/ensure_ready?wait_ms=50",
        json!({"request_id": "slow-check", "model": MODEL, "items": [
            {"modality": "video", "data": STANDARD.encode(VIDEO)},
            {"data": STANDARD.encode(IMAGE), "content_key": 42}
        ]}),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let reply = json_of(response).await;
    assert_eq!(states(&reply), ["timeout", "timeout"]);
    assert_eq!(reply["results"][0]["content_key"], 0);
    assert_eq!(reply["results"][1]["content_key"], 42);
    assert_eq!(service.ready_counters.timeout.load(Ordering::Relaxed), 2);
    assert_eq!(service.waiting.ensures(), 1);
    until("check releases its waiting charge", || {
        service.waiting.ensures() == 0
    })
    .await;
    assert_eq!(service.waiting.bytes(), 0);
    assert_eq!(service.waiting.pending(), 0);
    assert!(jobs.try_recv().is_err());
}

#[tokio::test]
async fn duplicate_video_reservations_count_only_new_parts() {
    let (service, mut jobs) = video_service();
    let permit = service.video.permits.acquire().await.unwrap();
    let mut body = video_body("duplicate-clips");
    let duplicate = body["items"][0].clone();
    body["items"].as_array_mut().unwrap().push(duplicate);
    let request = tokio::spawn(post(
        service.clone(),
        "/v1/embeddings/ensure_ready?wait_ms=30000",
        body,
    ));
    until("unique parts reserved", || service.waiting.pending() == 16).await;
    drop(permit);
    {
        let job = tokio::time::timeout(Duration::from_secs(10), jobs.recv())
            .await
            .unwrap()
            .unwrap();
        for part in &job.parts {
            if let Some(generation) = &part.generation {
                service.store.finish(
                    part.key,
                    generation,
                    part.meta,
                    Some(vec![0; usize::try_from(part.meta.byte_len().unwrap()).unwrap()].into()),
                );
            }
        }
    }
    let reply = json_of(request.await.unwrap()).await;
    assert_eq!(states(&reply), ["ready", "ready"]);
    assert_eq!(reply["results"][0]["parts"], reply["results"][1]["parts"]);
    // The clip's 16 parts are counted once, not once per copy of the clip.
    assert_eq!(service.video.outcomes.ready.load(Ordering::Relaxed), 16);
    assert_eq!(
        service.counters.hits.load(Ordering::Relaxed),
        0,
        "a new clip named twice is no hit"
    );
    assert_eq!(service.waiting.pending(), 0);
    assert!(jobs.try_recv().is_err());
}

#[tokio::test]
async fn video_permit_wait_expires_and_releases_the_second_clip() {
    let (service, mut jobs) = video_service();
    service
        .counters
        .timings
        .observe_encode(Duration::from_millis(1));
    let first = tokio::spawn(post(
        service.clone(),
        "/v1/embeddings/ensure_ready?wait_ms=30000",
        video_body("first"),
    ));
    let held = {
        let job = tokio::time::timeout(Duration::from_secs(10), jobs.recv())
            .await
            .unwrap()
            .unwrap();
        for part in &job.parts {
            if let Some(generation) = &part.generation {
                service.store.finish(
                    part.key,
                    generation,
                    part.meta,
                    Some(vec![0; usize::try_from(part.meta.byte_len().unwrap()).unwrap()].into()),
                );
            }
        }
        job
    };
    assert_eq!(
        json_of(first.await.unwrap()).await["results"][0]["state"],
        "ready"
    );
    assert_eq!(service.video.permits.available_permits(), 0);
    let mut bytes = VIDEO.to_vec();
    bytes.extend_from_slice(&[0, 0, 0, 8, b'f', b'r', b'e', b'e']);
    let body = json!({"request_id":"second", "model":MODEL,
        "items":[{"modality":"video", "data":STANDARD.encode(&bytes)}]});
    let waiting = tokio::spawn(post(
        service.clone(),
        "/v1/embeddings/ensure_ready?wait_ms=500",
        body.clone(),
    ));
    until("second clip waiting for decode", || {
        service.waiting.pending() == 16
    })
    .await;
    let response = tokio::time::timeout(Duration::from_secs(2), waiting)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(json_of(response).await["results"][0]["state"], "timeout");
    until("expired clip accounting released", || {
        service.waiting.pending() == 0 && service.waiting.bytes() == 0
    })
    .await;
    assert!(jobs.try_recv().is_err());
    drop(held);
    let retry = tokio::spawn(post(
        service.clone(),
        "/v1/embeddings/ensure_ready?wait_ms=30000",
        body,
    ));
    {
        let job = tokio::time::timeout(Duration::from_secs(10), jobs.recv())
            .await
            .unwrap()
            .unwrap();
        for part in &job.parts {
            if let Some(generation) = &part.generation {
                service.store.finish(
                    part.key,
                    generation,
                    part.meta,
                    Some(vec![0; usize::try_from(part.meta.byte_len().unwrap()).unwrap()].into()),
                );
            }
        }
    }
    assert_eq!(
        json_of(retry.await.unwrap()).await["results"][0]["state"],
        "ready"
    );
}

#[cfg(feature = "rdma")]
#[tokio::test]
async fn video_ensure_mints_handles_on_parts_only() {
    let (mut service, jobs, exporter) = ready_service_with_exporter(Duration::from_secs(30));
    let (video, _) = video_service();
    Arc::get_mut(&mut service).unwrap().video =
        engine_encoder::video::VideoState::new(video.video.pipeline.clone(), 1);
    Arc::get_mut(&mut service).unwrap().store = Arc::new(
        Store::new(1_000_000, Duration::from_mins(1), Duration::from_mins(10)).with_arena(
            embedding_pull::rdma::Arena::unregistered(16 * engine_disagg::landing::CHUNK).unwrap(),
        ),
    );
    fake_tower(&service, jobs, open_gate());
    let mut body = video_body("video-handles");
    body["handles"] = json!({"schema":1, "transport":"loopback", "lease_ms":30000});
    let (_, reply) = ensure_ready(&service, 30_000, body).await.unwrap();
    let clip = &reply["results"][0];
    assert_eq!(clip["state"], "ready");
    assert!(clip.get("handle").is_none());
    let parts = clip["parts"].as_array().unwrap();
    assert_eq!(parts.len(), 16);
    for part in parts {
        let bytes = STANDARD.decode(part["handle"].as_str().unwrap()).unwrap();
        engine_disagg::MediaHandle::decode_checked(&bytes).unwrap();
    }
    assert_eq!(exporter.stats().minted, 16);
    assert_eq!(service.ready_counters.ready.load(Ordering::Relaxed), 1);
    assert_eq!(service.video.outcomes.ready.load(Ordering::Relaxed), 16);
}

#[tokio::test]
async fn url_streams_enforce_each_modality_cap() {
    let profile = multimodal::profile(if cfg!(feature = "hevc") {
        "minimax-m3"
    } else {
        "gemma4"
    })
    .unwrap();
    let image_cap = if profile.max_image_bytes() == 0 {
        64 << 20
    } else {
        profile.max_image_bytes()
    };
    let ceiling = image_cap.max(profile.max_video_bytes());
    for (video, cap) in [(false, image_cap), (true, profile.max_video_bytes())] {
        assert!(cap > 0);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0; 4096];
            let mut head = Vec::new();
            while !head.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                let count = stream.read(&mut request).await.unwrap();
                assert!(count > 0);
                head.extend_from_slice(&request[..count]);
            }
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                cap + 1
            );
            stream.write_all(head.as_bytes()).await.unwrap();
            stream.write_all(IMAGE).await.unwrap();
            let chunk = vec![0; 65536];
            let mut left = cap + 1 - IMAGE.len() as u64;
            while left > 0 {
                let size = usize::try_from(left.min(chunk.len() as u64)).unwrap();
                if stream.write_all(&chunk[..size]).await.is_err() {
                    break;
                }
                left -= size as u64;
            }
        });
        let (mut service, _jobs) = video_service();
        Arc::get_mut(&mut service).unwrap().profile = Some(profile);
        if cfg!(feature = "hevc") {
            Arc::get_mut(&mut service).unwrap().video =
                engine_encoder::video::VideoState::new(Some(Arc::new(minimax_m3())), 1)
                    .with_segmented_video(true);
        }
        Arc::get_mut(&mut service).unwrap().fetcher = Some(Arc::new(
            encoder_fetch::HttpFetcher::builder(ceiling + 1, Duration::from_secs(30))
                .allow_loopback()
                .build(),
        ));
        let reply = json_of(post(service, "/v1/embeddings/ensure_ready?wait_ms=30000",
            json!({"request_id":"cap", "model":MODEL, "items":[{
                "modality":if video {"video"} else {"image"}, "url":format!("http://{address}/media")
            }]})).await).await;
        server.abort();
        let item = &reply["results"][0];
        assert_eq!(item["state"], "rejected");
        assert_eq!(
            item["code"],
            if video {
                "video_too_large"
            } else {
                "image_too_large"
            }
        );
        assert!(
            item["reason"]
                .as_str()
                .unwrap()
                .contains(if video { "video" } else { "image" })
        );
    }
}

#[tokio::test]
async fn video_server_failures_settle_without_negative_caching() {
    for failure in ["internal", "config", "backend", "count", "join"] {
        let (mut service, mut jobs) = video_service();
        let decodes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        Arc::get_mut(&mut service).unwrap().video.pipeline = Some(Arc::new(BrokenVideoDecoder {
            failure,
            frames: video_frames(),
            decodes: decodes.clone(),
            plans: Arc::default(),
        }));
        for attempt in 1..=2 {
            let response = post(
                service.clone(),
                "/v1/embeddings/ensure_ready?wait_ms=30000",
                video_body(&format!("{failure}-{attempt}")),
            )
            .await;
            assert_eq!(
                json_of(response).await["results"][0]["state"],
                "failed",
                "{failure}"
            );
            until("failed clip accounting released", || {
                service.waiting.pending() == 0 && service.waiting.bytes() == 0
            })
            .await;
            assert_eq!(decodes.load(Ordering::Relaxed), attempt);
            assert!(jobs.try_recv().is_err());
        }
    }
}

#[tokio::test]
async fn video_closed_permits_and_queue_settle_all_parts() {
    for closed_permits in [true, false] {
        let (service, mut jobs) = video_service();
        if closed_permits {
            service.video.permits.close();
        } else {
            jobs.close();
        }
        let reply = json_of(
            post(
                service.clone(),
                "/v1/embeddings/ensure_ready?wait_ms=30000",
                video_body("closed"),
            )
            .await,
        )
        .await;
        assert_eq!(reply["results"][0]["state"], "failed");
        until("closed clip accounting released", || {
            service.waiting.pending() == 0 && service.waiting.bytes() == 0
        })
        .await;
    }
}

/// On a paused clock: checking the clip runs on a blocking thread, which holds
/// the clock still, so the 50 ms wait runs out in the store, not in the check.
#[tokio::test(start_paused = true)]
async fn video_store_pressure_uses_busy_refusal_and_observes_wait() {
    let (service, _jobs) = video_service();
    service
        .store
        .admit("full", 42, 999_000, |_| Ok(()))
        .unwrap();
    let response = post(
        service.clone(),
        "/v1/embeddings/ensure_ready?wait_ms=50",
        video_body("busy"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers()["retry-after"], "1");
    assert!(
        engine_encoder::render_metrics(&service)
            .contains("mach_encoder_ensure_wait_milliseconds_count 1\n")
    );
    assert_eq!(service.waiting.pending(), 0);
}

struct RecordingClipEncoder {
    expected: Vec<usize>,
    calls: usize,
}

impl VisionEncoder for RecordingClipEncoder {
    fn encode_misses(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _batch_id: u64,
        sources: &[&engine_core::EmbeddingSource],
    ) -> engine_rt::vision_executor::EncodedMisses {
        self.calls += 1;
        assert_eq!(
            sources
                .iter()
                .map(|source| std::ptr::from_ref(*source) as usize)
                .collect::<Vec<_>>(),
            self.expected
        );
        engine_rt::vision_executor::EncodedMisses {
            per_image: sources
                .iter()
                .enumerate()
                .map(|(index, _)| vec![u8::try_from(index).unwrap(); 64 * 4 * 2].into())
                .collect(),
            device_output: None,
        }
    }
}

#[tokio::test]
async fn unsupported_video_url_is_rejected_without_fetching() {
    let (mut service, _jobs) = service();
    let fetcher = Canned::serving(vec![]);
    Arc::get_mut(&mut service).unwrap().fetcher = Some(fetcher.clone());
    let reply = json_of(
        post(
            service,
            "/v1/embeddings/ensure_ready",
            json!({
                "request_id": "unsupported-video", "model": MODEL,
                "items": [{"modality": "video", "url": "https://video.test/clip"}]
            }),
        )
        .await,
    )
    .await;
    assert_eq!(reply["results"][0]["code"], "invalid_video_format");
    assert_eq!(
        reply["results"][0]["reason"],
        "this encoder does not serve video"
    );
    assert_eq!(fetcher.calls.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn each_invalid_video_reports_its_own_rejection() {
    let (service, _jobs) = video_service();
    let reply = json_of(
        post(
            service,
            "/v1/embeddings/ensure_ready",
            json!({
                "request_id": "bad-videos", "model": MODEL,
                "items": [
                    {"modality": "video", "data": STANDARD.encode(b"broken clip")},
                    {"modality": "video", "data": "not base64!"}
                ]
            }),
        )
        .await,
    )
    .await;
    for item in reply["results"].as_array().unwrap() {
        assert_eq!(item["code"], "invalid_video_data");
    }
    assert_ne!(reply["results"][0]["reason"], reply["results"][1]["reason"]);
}

#[tokio::test]
async fn clip_encode_keeps_unheld_parts_in_the_launch() {
    let (service, _jobs) = service();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
    let reservation = service
        .store
        .reserve_all("clip", &[(1, 512), (2, 512)], deadline)
        .await
        .unwrap();
    service
        .store
        .reserve_all("keep", &[(2, 512)], deadline)
        .await
        .unwrap();
    service.store.release("clip");
    let job = engine_encoder::Job {
        received: std::time::Instant::now(),
        preprocess: Duration::ZERO,
        queued: std::time::Instant::now(),
        in_tower: engine_encoder::InTower::new(&service.counters.timings),
        video_permit: None,
        parts: reservation
            .new
            .into_iter()
            .map(|(key, generation)| engine_encoder::JobPart {
                key,
                source: engine_core::EmbeddingSource::HostBytes(Arc::from([])),
                meta: embedding_pull::Meta {
                    dtype: embedding_pull::DTYPE_BF16,
                    rows: 64,
                    hidden: 4,
                    compat: [0; 32],
                },
                generation: Some(generation),
            })
            .collect(),
    };
    let mut encoder = RecordingClipEncoder {
        expected: job
            .parts
            .iter()
            .map(|part| std::ptr::from_ref(&part.source) as usize)
            .collect(),
        calls: 0,
    };
    encode_job(
        &mut FakeBridge::new(),
        &mut encoder,
        &service.store,
        &service.counters.timings,
        &job,
    );
    assert_eq!(encoder.calls, 1);
    assert_eq!(
        service.counters.timings.abandoned.load(Ordering::Relaxed),
        1
    );
    assert!(matches!(service.store.wait_ready(1).await, Lookup::Unknown));
    assert!(matches!(
        service.store.wait_ready(2).await,
        Lookup::Ready(_, _)
    ));
}

/// A clip whose track is neither H.264 nor H.265 is the clip's fault, as
/// the production M3 planner refuses it.
#[cfg(feature = "hevc")]
#[tokio::test]
async fn video_unsupported_codec_is_typed() {
    let (mut service, _jobs) = video_service();
    let profile = multimodal::profile("minimax-m3").unwrap();
    let mutable = Arc::get_mut(&mut service).unwrap();
    mutable.profile = Some(profile);
    mutable.video = engine_encoder::video::VideoState::new(Some(Arc::new(minimax_m3())), 1)
        .with_segmented_video(true);
    let mut clip = VIDEO.to_vec();
    let codec = clip.windows(4).rposition(|tag| tag == b"avc1").unwrap();
    clip[codec..codec + 4].copy_from_slice(b"mp4v");
    let reply = json_of(
        post(
            service,
            "/v1/embeddings/ensure_ready",
            json!({"request_id": "codec", "model": MODEL,
                "items": [{"modality": "video", "data": STANDARD.encode(clip)}]}),
        )
        .await,
    )
    .await;
    assert_eq!(
        reply["results"][0]["code"], "invalid_video_format",
        "{reply}"
    );
    assert!(
        reply["results"][0]["reason"]
            .as_str()
            .unwrap()
            .contains("neither H.264 nor H.265"),
        "{reply}"
    );
}

#[cfg(feature = "hevc")]
#[tokio::test]
async fn m3_url_video_can_exceed_the_inline_budget() {
    let (mut service, _jobs) = video_service();
    let profile = multimodal::profile("minimax-m3").unwrap();
    let mutable = Arc::get_mut(&mut service).unwrap();
    mutable.profile = Some(profile);
    mutable.video = engine_encoder::video::VideoState::new(Some(Arc::new(minimax_m3())), 1)
        .with_segmented_video(true);
    mutable.waiting = Waiting::new(16, 1 << 30, Duration::from_secs(30));
    mutable.fetcher = Some(Canned::serving(vec![(
        "https://video.test/large",
        Ok(vec![0; 300 << 20]),
    )]));
    let response = post(
        service.clone(),
        "/v1/embeddings/ensure_ready?wait_ms=30000",
        json!({
            "request_id": "large-m3", "model": MODEL,
            "items": [{"modality": "video", "url": "https://video.test/large"}]
        }),
    )
    .await;
    let reply = json_of(response).await;
    assert_eq!(reply["results"][0]["code"], "invalid_video_data", "{reply}");
    assert_eq!(
        service.counters.fetches.bytes.load(Ordering::Relaxed),
        300 << 20
    );
    assert_eq!(service.waiting.bytes(), 0);
}

/// A tower stand-in that answers one row per image after the call's delay,
/// and counts its encodes, or panics as a broken tower would.
struct CountingTower {
    encodes: usize,
    delays: Vec<Duration>,
    panics: bool,
}

impl CountingTower {
    fn new(delays: &[Duration]) -> Self {
        Self {
            encodes: 0,
            delays: delays.to_vec(),
            panics: false,
        }
    }

    fn broken() -> Self {
        Self {
            panics: true,
            ..Self::new(&[])
        }
    }
}

impl VisionEncoder for CountingTower {
    fn encode_misses(
        &mut self,
        _: &mut dyn RuntimeBridge,
        _: u64,
        sources: &[&engine_core::EmbeddingSource],
    ) -> engine_rt::vision_executor::EncodedMisses {
        assert!(!self.panics, "the tower failed");
        if let Some(delay) = self.delays.get(self.encodes) {
            std::thread::sleep(*delay);
        }
        self.encodes += 1;
        engine_rt::vision_executor::EncodedMisses {
            per_image: sources.iter().map(|_| Arc::from(vec![0u8; 8])).collect(),
            device_output: None,
        }
    }
}

/// Warm-up encodes twice and seeds the pace with the second time, not the
/// first, which pays one-time setup no request pays.
#[test]
fn warm_up_seeds_the_pace_with_its_second_encode() {
    let (service, _jobs) = service();
    let timings = &service.counters.timings;
    let mut tower = CountingTower::new(&[Duration::from_millis(300), Duration::ZERO]);
    let pace = warm_up(
        &mut FakeBridge::new(),
        &mut tower,
        service.preprocessor.as_ref(),
        timings,
    )
    .unwrap();
    assert_eq!(tower.encodes, 2);
    assert!(pace < Duration::from_millis(150), "{pace:?}");
    let us = u64::try_from(pace.as_micros()).unwrap().max(1);
    assert_eq!(timings.encode_pace(), Some(Duration::from_micros(us)));
    assert_eq!(timings.encode.count(), 0, "no request was encoded");
}

/// The tower thread's startup times the tower before it marks the encoder
/// ready, so a fresh replica plans its first burst by a pace, then serves.
#[test]
fn a_served_tower_is_paced_before_it_is_ready() {
    let (service, _jobs) = service();
    // Fresh from startup: the helper's service is ready already.
    service.ready.store(false, Ordering::Release);
    let (queue, jobs) = mpsc::channel(1);
    let tower = {
        let service = Arc::clone(&service);
        std::thread::spawn(move || {
            serve_tower(
                &service,
                &mut FakeBridge::new(),
                &mut CountingTower::new(&[]),
                jobs,
            )
        })
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !service.ready.load(Ordering::Acquire) {
        assert!(std::time::Instant::now() < deadline, "never ready");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(service.counters.timings.encode_pace().is_some());
    drop(queue);
    tower.join().unwrap().unwrap();
}

/// A tower that fails its warm-up never serves: `serve_tower` returns the
/// failure for the process to exit on, with the encoder still not ready.
#[test]
fn a_tower_that_fails_its_warm_up_never_serves() {
    let (service, _jobs) = service();
    service.ready.store(false, Ordering::Release);
    let (_queue, jobs) = mpsc::channel(1);
    let error = serve_tower(
        &service,
        &mut FakeBridge::new(),
        &mut CountingTower::broken(),
        jobs,
    )
    .unwrap_err();
    assert!(matches!(error, WarmUpError::Tower(_)), "{error}");
    assert!(error.to_string().contains("panicked"), "{error}");
    assert!(!service.ready.load(Ordering::Acquire));
    assert!(service.counters.timings.encode_pace().is_none());
}
