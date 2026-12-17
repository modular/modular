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

use std::io::Cursor;

use engine_core::{
    EmbeddingSource, MediaModality,
    media_ingest::test_support::{FixedPreprocessor, FixedVideo},
    test_models::GEMMA4_MULTIMODAL_TOKENS,
};
use multimodal::minimax_m3::{LayoutHint, MediaKind, video::ClipError};

use super::*;

/// The vision warmup's image is the largest still image the profile lays
/// out within the row bound: each budgeted profile's own ceiling when the
/// bound is past it (MiniMax-M3's only at its largest hinted tier), and
/// the largest that fits a smaller bound.
#[test]
fn the_warmup_layout_is_the_largest_image_within_the_bound() {
    for name in ["gemma4", "minimax-m3", "qwen3_5"] {
        let profile = multimodal::profile(name).unwrap();
        let ceiling = profile.vision().max_soft_tokens().unwrap();
        let largest = largest_image_layout(profile, usize::MAX).unwrap();
        assert_eq!(largest.rows, ceiling, "{name}");
        let bounded = largest_image_layout(profile, 1000).unwrap();
        assert!(
            bounded.rows <= 1000 && bounded.rows >= ceiling.min(900),
            "{name}: {bounded:?}"
        );
    }
    let m3 = largest_image_layout(multimodal::profile("minimax-m3").unwrap(), 16_384).unwrap();
    assert_eq!(m3.hint.max_long_side, Some(3584), "{m3:?}");
    assert!(largest_image_layout(multimodal::profile("gemma4").unwrap(), 0).is_none());
}

/// Of the layouts with the most rows, the warmup takes the one of the most
/// patches. Only DeepSeek-V4.1's rows do not fix its patches: 252x6132
/// and its span-cap strip both take 1024 rows, from 7,884 and 9,189
/// patches, and the strip lies past the square search. Every other
/// profile keeps the first layout of the most rows.
#[test]
fn the_warmup_layout_has_the_most_patches_of_the_most_rows() {
    let pick = |name: &str| {
        let l = largest_image_layout(multimodal::profile(name).unwrap(), usize::MAX).unwrap();
        (l.width, l.height, l.hint.max_long_side, l.rows, l.patches)
    };
    assert_eq!(pick("deepseek-v41"), (42 * 1021, 42, None, 1024, 3 * 3063));
    for (name, picked) in [
        ("minimax-m3", (3584, 3584, Some(3584), 16_384, 65_536)),
        ("gemma4", (48, 3360, None, 280, 2520)),
        ("qwen3_5", (2048, 8192, None, 16_384, 65_536)),
        ("muse", (448, 7168, None, 4096, 16_384)),
        ("inkling", (8160, 8160, None, 41_820, 41_820)),
        ("glm5_next", (896, 7000, None, 8000, 32_000)),
    ] {
        assert_eq!(pick(name), picked, "{name}");
    }
}

/// The warmup image is the served pipeline's item.
#[test]
fn the_warmup_image_is_preprocessed_by_the_served_pipeline() {
    let mp = gemma4_media_preprocessor();
    let image = mp.warmup_image().unwrap().expect("gemma4 lays out images");
    assert_eq!(image.num_tokens, 256);
    assert!(matches!(image.source, EmbeddingSource::Inputs(_)));
    assert_eq!(
        image.grid,
        engine_core::request::MediaGrid::Image { h: 16, w: 16 }
    );
}

/// Gemma 4's vision token ids over a pipeline that prepares every image as
/// a square one: 256 rows on a 16x16 merged grid.
fn gemma4_media_preprocessor() -> MediaPreprocessor {
    MediaPreprocessor::new(
        multimodal::profile("gemma4").unwrap(),
        GEMMA4_MULTIMODAL_TOKENS,
        Arc::new(FixedPreprocessor::new(256, (16, 16))),
        None,
    )
}

/// A gemma4 per-frame video pipeline that decodes nothing: the pulled-video
/// tests take every frame's rows from the encoder.
struct PulledFramesOnly;

impl engine_core::FrameItemPreprocessor for PulledFramesOnly {
    fn prepare_frames(
        &self,
        _: &[u8],
        _: usize,
    ) -> Result<Vec<(usize, engine_core::PreparedImageItem)>, vision_preprocess::PreprocessError>
    {
        Err(vision_preprocess::PreprocessError::Decode(
            "pulled frames only".into(),
        ))
    }
}

impl engine_core::VideoItemPreprocessor for PulledFramesOnly {
    fn pipeline(&self) -> engine_core::VideoPipeline<'_> {
        engine_core::VideoPipeline::PerFrame(self)
    }
}

fn png_bytes(width: u32, height: u32) -> Arc<[u8]> {
    let img = image::RgbImage::from_pixel(width, height, image::Rgb([9, 9, 9]));
    let mut buf = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut buf, image::ImageFormat::Png)
        .unwrap();
    buf.into_inner().into()
}

/// `boi + soft*n + eoi` prompt span for the gemma4 ids.
fn prompt_with_run(tokens: MultimodalTokens, n: usize) -> Vec<i64> {
    let mut prompt = vec![2, 42];
    prompt.push(tokens.image.begin_token_id.unwrap());
    prompt.extend(std::iter::repeat_n(tokens.image.soft_token_id, n));
    prompt.push(tokens.image.end_token_id.unwrap());
    prompt
}

/// A disaggregated encoder holding fixed blobs, on an ephemeral port.
/// Keys it does not hold never resolve, like an encode that never ends.
struct FixedEncoder(std::collections::HashMap<i64, embedding_pull::Lookup>);

impl embedding_pull::EmbeddingLookup for FixedEncoder {
    fn wait_ready(
        &self,
        key: i64,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = embedding_pull::Lookup> + Send + '_>>
    {
        let found = self.0.get(&key).cloned();
        Box::pin(async move {
            match found {
                Some(found) => found,
                None => std::future::pending().await,
            }
        })
    }
}

const COMPAT: [u8; 32] = [5; 32];

async fn start_encoder_as(blobs: Vec<(i64, u64, u64)>, compat: [u8; 32]) -> String {
    let map = blobs
        .into_iter()
        .map(|(key, rows, hidden)| {
            let bytes: Vec<u8> = (0..rows * hidden * 2).map(|i| (i % 13) as u8).collect();
            let meta = embedding_pull::Meta {
                dtype: embedding_pull::DTYPE_BF16,
                rows,
                hidden,
                compat: [0; 32],
            };
            (key, embedding_pull::Lookup::Ready(meta, bytes.into()))
        })
        .collect();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    tokio::spawn(embedding_pull::serve(
        listener,
        Arc::new(FixedEncoder(map)),
        embedding_pull::ServeLimits::with_encode_wait(Duration::from_secs(30)),
        compat,
    ));
    addr
}

async fn start_encoder(blobs: Vec<(i64, u64, u64)>) -> String {
    start_encoder_as(blobs, COMPAT).await
}

/// A [`FixedEncoder`] whose lookups take `delay`, then wait until `gate`
/// has permits, so a test holds pulls, and the slots they take, in flight.
struct GatedEncoder {
    inner: FixedEncoder,
    gate: Arc<Semaphore>,
    delay: Duration,
}

impl embedding_pull::EmbeddingLookup for GatedEncoder {
    fn wait_ready(
        &self,
        key: i64,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = embedding_pull::Lookup> + Send + '_>>
    {
        Box::pin(async move {
            tokio::time::sleep(self.delay).await;
            let _open = self.gate.acquire().await;
            self.inner.wait_ready(key).await
        })
    }
}

/// An encoder holding a `rows`-row blob for each of `keys`, whose lookups
/// take `delay` and then wait for the returned gate.
async fn start_gated_encoder(keys: &[i64], rows: u64, delay: Duration) -> (String, Arc<Semaphore>) {
    let map = keys
        .iter()
        .map(|&key| {
            let bytes: Vec<u8> = (0..rows * u64::from(HIDDEN) * 2)
                .map(|i| (i % 13) as u8)
                .collect();
            let meta = embedding_pull::Meta {
                dtype: embedding_pull::DTYPE_BF16,
                rows,
                hidden: u64::from(HIDDEN),
                compat: [0; 32],
            };
            (key, embedding_pull::Lookup::Ready(meta, bytes.into()))
        })
        .collect();
    let gate = Arc::new(Semaphore::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    tokio::spawn(embedding_pull::serve(
        listener,
        Arc::new(GatedEncoder {
            inner: FixedEncoder(map),
            gate: Arc::clone(&gate),
            delay,
        }),
        embedding_pull::ServeLimits::with_encode_wait(Duration::from_secs(30)),
        COMPAT,
    ));
    (addr, gate)
}

async fn dead_endpoint() -> String {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    l.local_addr().unwrap().to_string()
}

/// An item's encoder at `endpoint`, without a media handle.
#[allow(
    clippy::unnecessary_wraps,
    reason = "an item's encoder slot is an Option"
)]
fn at(endpoint: String) -> Option<EncoderSource> {
    Some(EncoderSource {
        endpoint,
        handle: None,
    })
}

const HIDDEN: u32 = 8;

fn keyed_image(width: u32) -> MediaInput {
    let bytes = png_bytes(width, width);
    MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        content_key: multimodal::content_key(&bytes, 0),
        bytes,
        declared_token_count: 256,
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    }
}

fn pulling_preprocessor_with(timeout: Duration) -> MediaPreprocessor {
    gemma4_media_preprocessor().with_encoder_pulls(HIDDEN, timeout, COMPAT, 4, 2, 0)
}

fn pulling_preprocessor() -> MediaPreprocessor {
    pulling_preprocessor_with(Duration::from_secs(2))
}

/// Each way a handle reads nothing is its own outcome, so a landing too
/// small for the images in flight shows on the dashboard.
#[cfg(feature = "rdma")]
#[test]
fn a_handle_dropped_for_a_full_landing_is_counted_as_such() {
    use embedding_pull::rdma::HandleMiss;
    assert_eq!(
        handle_miss_outcome(HandleMiss::LandingFull),
        EncoderPullOutcome::HandleLandingFull
    );
    assert_eq!(
        handle_miss_outcome(HandleMiss::Unread),
        EncoderPullOutcome::HandleUnread
    );
    assert_eq!(
        handle_miss_outcome(HandleMiss::Refused),
        EncoderPullOutcome::HandleRefused
    );
    assert_eq!(
        handle_miss_outcome(HandleMiss::Warming),
        EncoderPullOutcome::Warming
    );
}

/// The engine lends pulls that READ its transport, and builds none for
/// pulls that never read, so no fabric comes up for them.
#[cfg(feature = "rdma")]
#[tokio::test]
async fn pulls_that_read_borrow_the_engines_transport_and_others_build_none() {
    let pulls = || {
        gemma4_media_preprocessor().with_encoder_pulls(
            HIDDEN,
            Duration::from_secs(2),
            COMPAT,
            4,
            2,
            1 << 20,
        )
    };
    let loopback = || -> Result<Arc<dyn embedding_pull::rdma::KvTransport>, String> {
        // SAFETY: nothing posts a read through it.
        Ok(Arc::new(unsafe {
            engine_disagg::LoopbackTransport::new(engine_disagg::LoopbackFabric::new(), 1)
        }))
    };
    let reads = pulls().with_encoder_handles(true);
    assert!(reads.lend_media_transport(loopback));
    assert_eq!(reads.encoder_import().as_deref(), Some("loopback"));
    reads.detach_media_transport().await;

    let tcp = pulls().with_encoder_handles(false);
    assert!(!tcp.lend_media_transport(|| panic!("built a transport for pulls that never read")));

    let broken = pulls().with_encoder_handles(true);
    assert!(!broken.lend_media_transport(|| Err("no fabric".into())));
    assert_eq!(broken.encoder_import(), None);
}

#[cfg(feature = "rdma")]
#[tokio::test]
async fn encoder_import_is_advertised_with_handles_on_and_a_transport_attached() {
    let pulls = || {
        gemma4_media_preprocessor().with_encoder_pulls(
            HIDDEN,
            Duration::from_secs(2),
            COMPAT,
            4,
            2,
            1 << 20,
        )
    };
    let (on, off) = (pulls().with_encoder_handles(true), pulls());
    assert_eq!(on.encoder_import(), None, "no transport yet");
    // Without handles nothing is READ, so no transport is wanted, and
    // turning them off drops the landing memory with the RDMA side.
    assert!(on.wants_media_transport());
    assert!(!off.wants_media_transport());
    let dropped = pulls().with_encoder_handles(false);
    assert!(!dropped.wants_media_transport());
    assert!(dropped.pulls.as_ref().unwrap().puller.rdma().is_none());
    // SAFETY: nothing posts a read through it.
    let transport: Arc<dyn embedding_pull::rdma::KvTransport> = Arc::new(unsafe {
        engine_disagg::LoopbackTransport::new(engine_disagg::LoopbackFabric::new(), 1)
    });
    on.attach_media_transport(Arc::clone(&transport)).unwrap();
    off.attach_media_transport(transport).unwrap();
    assert_eq!(on.encoder_import().as_deref(), Some("loopback"));
    assert_eq!(off.encoder_import(), None);
    on.detach_media_transport().await;
    assert_eq!(on.encoder_import(), None);
}

#[tokio::test]
async fn pulled_rows_reach_ingest_and_never_the_cache() {
    let item = keyed_image(64);
    let addr = start_encoder(vec![(item.content_key, 256, u64::from(HIDDEN))]).await;
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(1 << 20)));
    let mp = pulling_preprocessor();
    let prompt = prompt_with_run(mp.tokens, 256);
    let prepared = mp
        .prepare(
            &prompt,
            vec![item.clone()],
            RequestModality::Image,
            Some(Arc::clone(&cache)),
            &[at(addr)],
        )
        .await
        .unwrap();
    let EmbeddingSource::HostBytes(bytes) = &prepared.images[0].source else {
        panic!("expected pulled rows, got {:?}", prepared.images[0].source);
    };
    assert_eq!(bytes.len(), 256 * HIDDEN as usize * 2);
    // The encoder holds the rows; only locally encoded rows are shared.
    assert!(cache.lock().unwrap().lookup(item.content_key).is_none());
}

#[tokio::test(start_paused = true)]
async fn image_handles_and_tcp_fallback_share_the_pull_deadline() {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let read = async {
        tokio::time::sleep(Duration::from_secs(2)).await;
        None
    };
    let pull = std::future::pending();
    let result = tokio::time::timeout(Duration::from_secs(10), read_or_pull(read, pull, deadline))
        .await
        .expect("the fallback must obey the deadline the read spent from");
    assert!(matches!(result, Err(PullError::Timeout)));
    assert_eq!(tokio::time::Instant::now(), deadline);
}

/// A READ posted in time whose rows land, or finish their copy out of the
/// landing, just past the deadline is used, not discarded for a timeout.
#[tokio::test(start_paused = true)]
async fn a_read_posted_in_time_is_not_lost_to_the_deadline() {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let overrun = Duration::from_millis(100);
    let read = async move {
        tokio::time::sleep_until(deadline + overrun).await;
        Some(embedding_pull::PulledEmbedding {
            rows: 1,
            hidden: 2,
            bytes: Arc::from(vec![7; 4]),
            transport: embedding_pull::Transport::Rdma,
            device: None,
        })
    };
    let pulled = read_or_pull(read, std::future::pending(), deadline)
        .await
        .expect("the READ's rows");
    assert_eq!(&pulled.bytes[..], &[7; 4]);
    assert_eq!(tokio::time::Instant::now(), deadline + overrun);
}

/// Past the deadline no READ is posted: the item times out at once.
#[tokio::test(start_paused = true)]
async fn no_read_is_posted_past_the_deadline() {
    let deadline = tokio::time::Instant::now();
    let posted = std::sync::atomic::AtomicBool::new(false);
    let read = async {
        posted.store(true, Ordering::Relaxed);
        None
    };
    let result = read_or_pull(read, std::future::pending(), deadline).await;
    assert!(matches!(result, Err(PullError::Timeout)));
    assert!(!posted.load(Ordering::Relaxed));
}

/// Whatever the handle, an item that carries one beside its endpoint
/// still gets its rows from the endpoint when the handle reads nothing:
/// handles off, no transport, or a handle the engine refuses.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unread_handle_pulls_by_endpoint() {
    let item = keyed_image(64);
    let addr = start_encoder(vec![(item.content_key, 256, u64::from(HIDDEN))]).await;
    #[cfg(not(feature = "rdma"))]
    let handled = pulling_preprocessor().with_encoder_handles(true);
    #[cfg(feature = "rdma")]
    let handled = {
        let handled = gemma4_media_preprocessor()
            .with_encoder_pulls(HIDDEN, Duration::from_secs(2), COMPAT, 4, 2, 1 << 20)
            .with_encoder_handles(true);
        // SAFETY: the garbage handle below is refused before any read.
        handled
            .attach_media_transport(Arc::new(unsafe {
                engine_disagg::LoopbackTransport::new(engine_disagg::LoopbackFabric::new(), 1)
            }))
            .unwrap();
        handled
    };
    for mp in [pulling_preprocessor(), handled] {
        let prompt = prompt_with_run(mp.tokens, 256);
        let prepared = mp
            .prepare(
                &prompt,
                vec![item.clone()],
                RequestModality::Image,
                None,
                &[Some(EncoderSource {
                    endpoint: addr.clone(),
                    handle: Some(vec![0xde, 0xad]),
                })],
            )
            .await
            .unwrap();
        let EmbeddingSource::HostBytes(bytes) = &prepared.images[0].source else {
            panic!("expected pulled rows, got {:?}", prepared.images[0].source);
        };
        assert_eq!(bytes.len(), 256 * HIDDEN as usize * 2);
    }
}

#[tokio::test]
async fn a_failed_pull_still_encodes_the_item_locally() {
    let item = keyed_image(64);
    let mp = pulling_preprocessor();
    let prompt = prompt_with_run(mp.tokens, 256);
    let prepared = mp
        .prepare(
            &prompt,
            vec![item],
            RequestModality::Image,
            None,
            &[at(dead_endpoint().await)],
        )
        .await
        .unwrap();
    assert!(matches!(
        prepared.images[0].source,
        EmbeddingSource::Inputs(_)
    ));
}

/// An image pipeline a test fails through if it ever runs: an
/// encoder-only engine must refuse before any preprocessing.
struct NoLocalEncode;

impl ImageItemPreprocessor for NoLocalEncode {
    fn prepare_image(
        &self,
        _bytes: &[u8],
        _hint: LayoutHint,
    ) -> Result<engine_core::PreparedImageItem, PreprocessError> {
        panic!("an encoder-only engine preprocessed an image");
    }
}

fn required_preprocessor(timeout: Duration, concurrency: usize) -> MediaPreprocessor {
    MediaPreprocessor::new(
        multimodal::profile("gemma4").unwrap(),
        GEMMA4_MULTIMODAL_TOKENS,
        Arc::new(NoLocalEncode),
        None,
    )
    .with_encoder_pulls(HIDDEN, timeout, COMPAT, concurrency, 2, 0)
    .with_pull_mode(PullMode::Required)
}

async fn refusal(
    mp: &MediaPreprocessor,
    item: MediaInput,
    endpoint: Option<String>,
) -> Vec<(i64, &'static str)> {
    let prompt = prompt_with_run(mp.tokens, 256);
    match mp
        .prepare(
            &prompt,
            vec![item],
            RequestModality::Image,
            None,
            &[endpoint.and_then(at)],
        )
        .await
    {
        Err(MediaPrepareError::Unpulled(items)) => items,
        other => panic!("expected an unpulled refusal, got {other:?}"),
    }
}

/// Every way a pull fails refuses the request before preprocessing,
/// naming the key and why; the same call serves whole requests and every
/// disaggregated leg, imports included.
#[tokio::test]
async fn an_encoder_only_engine_refuses_every_image_it_cannot_pull() {
    let item = keyed_image(64);
    let key = item.content_key;
    let mp = required_preprocessor(Duration::from_millis(200), 4);
    assert_eq!(refusal(&mp, item.clone(), None).await, [(key, "missing")]);
    let stalled = start_encoder(vec![]).await;
    assert_eq!(
        refusal(&mp, item.clone(), Some(stalled)).await,
        [(key, "timeout")]
    );
    let other = start_encoder_as(vec![(key, 256, u64::from(HIDDEN))], [9; 32]).await;
    assert_eq!(
        refusal(&mp, item.clone(), Some(other)).await,
        [(key, "incompatible")]
    );
    let wrong_shape = start_encoder(vec![(key, 255, u64::from(HIDDEN))]).await;
    assert_eq!(
        refusal(&mp, item.clone(), Some(wrong_shape)).await,
        [(key, "shape")]
    );
    let dead = dead_endpoint().await;
    let mut reasons = Vec::new();
    for _ in 0..=BREAKER_FAILURES {
        reasons.push(refusal(&mp, item.clone(), Some(dead.clone())).await[0].1);
    }
    assert_eq!(reasons, ["io", "io", "io", "breaker"]);

    let mut video = item;
    video.modality = MediaModality::Video;
    assert_eq!(refusal(&mp, video, None).await, [(key, "video")]);
}

/// `item` as a router sends it to an engine that takes images without
/// their bytes.
fn bare(item: &MediaInput, width: u32, height: u32) -> MediaInput {
    MediaInput {
        bytes: Arc::from([]),
        dimensions: Some((width, height)),
        ..item.clone()
    }
}

/// Only an engine that pulls takes an image without its bytes.
#[test]
fn only_an_engine_that_pulls_accepts_pulled_images() {
    assert!(!gemma4_media_preprocessor().accepts_pulled_images());
    assert!(pulling_preprocessor().accepts_pulled_images());
    assert!(required_preprocessor(Duration::from_secs(1), 1).accepts_pulled_images());
    let unpulling = gemma4_media_preprocessor().with_pull_mode(PullMode::Required);
    assert!(!unpulling.accepts_pulled_images());
}

/// Three distinct images on a preferred engine with two pull slots, the
/// first two pulls held at the encoder until `release` after a while.
async fn three_pulls_over_two_slots(
    timeout: Duration,
    bare_images: bool,
    release: Option<Duration>,
) -> Result<Vec<Option<ExternalEmbedding>>, MediaPrepareError> {
    let items: Vec<MediaInput> = [64, 66, 68].map(keyed_image).into();
    let keys: Vec<i64> = items.iter().map(|item| item.content_key).collect();
    let (endpoint, gate) = start_gated_encoder(&keys, 256, Duration::ZERO).await;
    let mp = gemma4_media_preprocessor().with_encoder_pulls(HIDDEN, timeout, COMPAT, 2, 2, 0);
    let media: Vec<MediaInput> = items
        .iter()
        .map(|item| {
            if bare_images {
                let (width, height) = item.image_dimensions().unwrap();
                bare(item, width, height)
            } else {
                item.clone()
            }
        })
        .collect();
    if let Some(after) = release {
        let gate = Arc::clone(&gate);
        tokio::spawn(async move {
            tokio::time::sleep(after).await;
            gate.add_permits(Semaphore::MAX_PERMITS / 2);
        });
    }
    let endpoints = vec![at(endpoint); media.len()];
    mp.pull_preferred(&media, &endpoints, None).await
}

/// An image sent without its bytes has no local encode to fall back to,
/// so a preferred engine whose pull slots are all busy waits for one
/// rather than refusing it: a request with more such images than slots
/// is served.
#[tokio::test]
async fn a_bare_image_waits_for_a_pull_slot_on_a_preferred_engine() {
    let pulled = three_pulls_over_two_slots(
        Duration::from_secs(5),
        true,
        Some(Duration::from_millis(100)),
    )
    .await
    .expect("every image is pulled");
    assert!(pulled.iter().all(Option::is_some), "{pulled:?}");
}

/// The wait is bounded by the pull deadline: an image whose slot never
/// frees in time is refused as unpulled, not held.
#[tokio::test]
async fn a_bare_image_that_waits_out_the_deadline_is_refused() {
    let started = tokio::time::Instant::now();
    let refused = three_pulls_over_two_slots(Duration::from_millis(200), true, None).await;
    assert!(
        matches!(&refused, Err(MediaPrepareError::Unpulled(items)) if items.len() == 3),
        "{refused:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(2));
}

/// `count` distinct bare images on a preferred engine with two pull
/// slots, each pull taking `delay` at the encoder.
async fn bare_pulls_over_two_slots(
    count: u32,
    timeout: Duration,
    delay: Duration,
) -> Result<Vec<Option<ExternalEmbedding>>, MediaPrepareError> {
    let items: Vec<MediaInput> = (0..count).map(|i| keyed_image(64 + 2 * i)).collect();
    let keys: Vec<i64> = items.iter().map(|item| item.content_key).collect();
    let (endpoint, gate) = start_gated_encoder(&keys, 256, delay).await;
    gate.add_permits(Semaphore::MAX_PERMITS / 2);
    let mp = gemma4_media_preprocessor().with_encoder_pulls(HIDDEN, timeout, COMPAT, 2, 2, 0);
    let media: Vec<MediaInput> = items
        .iter()
        .map(|item| {
            let (width, height) = item.image_dimensions().unwrap();
            bare(item, width, height)
        })
        .collect();
    let endpoints = vec![at(endpoint); media.len()];
    mp.pull_preferred(&media, &endpoints, None).await
}

/// The slot wait grows with the queue: seven bare images over two slots,
/// each pull taking 40% of the timeout, are all pulled though the last
/// slot frees past one timeout.
#[tokio::test]
async fn bare_images_queued_past_one_timeout_are_all_pulled() {
    let timeout = Duration::from_secs(1);
    let started = tokio::time::Instant::now();
    let pulled = bare_pulls_over_two_slots(7, timeout, Duration::from_millis(400))
        .await
        .expect("no image is refused");
    assert!(pulled.iter().all(Option::is_some), "{pulled:?}");
    assert!(
        started.elapsed() > timeout,
        "the last slot frees past one timeout"
    );
}

/// A longer slot wait never lengthens a transfer: a pull slower than the
/// timeout is refused, even when the request's wait budget would cover it.
#[tokio::test]
async fn a_pull_slower_than_the_timeout_is_refused_however_long_the_wait() {
    let refused =
        bare_pulls_over_two_slots(3, Duration::from_millis(250), Duration::from_millis(400)).await;
    assert!(
        matches!(&refused, Err(MediaPrepareError::Unpulled(items)) if items.len() == 3),
        "{refused:?}"
    );
}

/// An image that came with its bytes still gives up a busy pool at once,
/// to encode locally.
#[tokio::test]
async fn an_image_with_bytes_does_not_wait_for_a_pull_slot() {
    let started = tokio::time::Instant::now();
    let pulled = three_pulls_over_two_slots(
        Duration::from_secs(5),
        false,
        Some(Duration::from_millis(500)),
    )
    .await
    .expect("images with bytes are never refused");
    assert!(pulled[0].is_some() && pulled[1].is_some());
    assert!(pulled[2].is_none(), "the third encodes locally");
    assert!(started.elapsed() < Duration::from_secs(5));
}

/// A preferred engine pulls a bare image as it pulls any other, and lays
/// it out the same as one with bytes.
#[tokio::test]
async fn a_preferred_engine_lays_out_a_pulled_bare_image_as_one_with_bytes() {
    let item = keyed_image(64);
    let addr = start_encoder(vec![(item.content_key, 256, u64::from(HIDDEN))]).await;
    let mp = pulling_preprocessor();
    let prompt = prompt_with_run(mp.tokens, 256);
    let mut prepared = Vec::new();
    for item in [item.clone(), bare(&item, 64, 64)] {
        prepared.push(
            mp.prepare(
                &prompt,
                vec![item],
                RequestModality::Image,
                None,
                &[at(addr.clone())],
            )
            .await
            .unwrap(),
        );
    }
    assert_eq!(prepared[1].images, prepared[0].images);
    assert!(matches!(
        prepared[1].images[0].source,
        EmbeddingSource::HostBytes(_)
    ));
}

/// A preferred engine has no pixels to fall back to for a bare image: a
/// failed pull refuses it as an encoder-only engine would, so the router
/// makes it ready again. An image that came with its bytes in the same
/// request still encodes locally, and is not named.
#[tokio::test]
async fn a_preferred_engine_refuses_a_bare_image_it_cannot_pull() {
    let with_bytes = keyed_image(64);
    let bare_item = bare(&keyed_image(96), 96, 96);
    let key = bare_item.content_key;
    let mp = pulling_preprocessor_with(Duration::from_millis(200));
    let mut prompt = prompt_with_run(mp.tokens, 256);
    prompt.extend(prompt_with_run(mp.tokens, 256));
    let dead = dead_endpoint().await;
    let stalled = start_encoder(vec![]).await;
    for (endpoint, reason) in [(dead, "io"), (stalled, "timeout")] {
        let err = mp
            .prepare(
                &prompt,
                vec![with_bytes.clone(), bare_item.clone()],
                RequestModality::Image,
                None,
                &[at(endpoint.clone()), at(endpoint)],
            )
            .await
            .unwrap_err();
        let MediaPrepareError::Unpulled(items) = err else {
            panic!("expected an unpulled refusal, got {err:?}");
        };
        assert_eq!(items, [(key, reason)]);
    }
    // Rows of the wrong count pull fine but cannot stand in for the item.
    let wrong = start_encoder(vec![(key, 255, u64::from(HIDDEN))]).await;
    let err = mp
        .prepare(
            &prompt_with_run(mp.tokens, 256),
            vec![bare_item],
            RequestModality::Image,
            None,
            &[at(wrong)],
        )
        .await
        .unwrap_err();
    assert!(
        matches!(&err, MediaPrepareError::Unpulled(items) if items == &[(key, "shape")]),
        "{err:?}"
    );
}

/// The wire dimensions size the pull and the layout exactly as the bytes'
/// header does, so the rows land where they would have.
#[tokio::test]
async fn an_encoder_only_engine_lays_out_a_bare_image_as_one_with_bytes() {
    let item = keyed_image(64);
    let addr = start_encoder(vec![(item.content_key, 256, u64::from(HIDDEN))]).await;
    let mp = required_preprocessor(Duration::from_secs(2), 4);
    let prompt = prompt_with_run(mp.tokens, 256);
    let mut prepared = Vec::new();
    for item in [item.clone(), bare(&item, 64, 64)] {
        prepared.push(
            mp.prepare(
                &prompt,
                vec![item],
                RequestModality::Image,
                None,
                &[at(addr.clone())],
            )
            .await
            .unwrap(),
        );
    }
    assert_eq!(prepared[1].images, prepared[0].images);
    assert_eq!(prepared[1].content_keys, prepared[0].content_keys);
}

/// A bare image that cannot be pulled is refused like any other, and one
/// whose count its own dimensions contradict is a client error, never a
/// pull sized from the wire count.
#[tokio::test]
async fn an_encoder_only_engine_refuses_a_bare_image_it_cannot_pull() {
    let item = bare(&keyed_image(64), 64, 64);
    let key = item.content_key;
    let mp = required_preprocessor(Duration::from_millis(200), 4);
    assert_eq!(refusal(&mp, item.clone(), None).await, [(key, "missing")]);
    let stalled = start_encoder(vec![]).await;
    assert_eq!(
        refusal(&mp, item.clone(), Some(stalled)).await,
        [(key, "timeout")]
    );
    let wrong_shape = start_encoder(vec![(key, 255, u64::from(HIDDEN))]).await;
    assert_eq!(
        refusal(&mp, item.clone(), Some(wrong_shape)).await,
        [(key, "shape")]
    );
    let mut lying = item;
    lying.declared_token_count = 255;
    let addr = start_encoder(vec![(key, 255, u64::from(HIDDEN))]).await;
    let prompt = prompt_with_run(mp.tokens, 255);
    let err = mp
        .prepare(
            &prompt,
            vec![lying],
            RequestModality::Image,
            None,
            &[at(addr)],
        )
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            MediaPrepareError::Ingest(MediaIngestError::TokenCountMismatch { .. })
        ),
        "{err:?}"
    );
}

#[tokio::test]
async fn an_encoder_only_engine_waits_for_a_pull_slot() {
    let item = keyed_image(64);
    let addr = start_encoder(vec![(item.content_key, 256, u64::from(HIDDEN))]).await;
    let mp = required_preprocessor(Duration::from_secs(5), 1);
    let held = Arc::clone(&mp.pulls.as_ref().unwrap().slots)
        .acquire_owned()
        .await
        .unwrap();
    let prompt = prompt_with_run(mp.tokens, 256);
    let endpoints = [at(addr)];
    let (prepared, ()) = tokio::join!(
        mp.prepare(
            &prompt,
            vec![item],
            RequestModality::Image,
            None,
            &endpoints,
        ),
        async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            drop(held);
        }
    );
    let prepared = prepared.unwrap();
    assert!(matches!(
        prepared.images[0].source,
        EmbeddingSource::HostBytes(_)
    ));
}

#[tokio::test]
async fn a_stalled_encoder_times_out_to_local_encoding() {
    let item = keyed_image(64);
    // The encoder accepts the connection but never finishes this key.
    let addr = start_encoder(vec![]).await;
    let mp = pulling_preprocessor_with(Duration::from_millis(200));
    let prompt = prompt_with_run(mp.tokens, 256);
    let started = Instant::now();
    let prepared = mp
        .prepare(
            &prompt,
            vec![item],
            RequestModality::Image,
            None,
            &[at(addr)],
        )
        .await
        .unwrap();
    assert!(started.elapsed() >= Duration::from_millis(150));
    assert!(matches!(
        prepared.images[0].source,
        EmbeddingSource::Inputs(_)
    ));
}

#[tokio::test]
async fn a_pull_in_flight_holds_no_decode_permit() {
    let item = keyed_image(64);
    let addr = start_encoder(vec![]).await;
    let mp = Arc::new(pulling_preprocessor_with(Duration::from_secs(5)));
    let before = mp.inflight.available_permits();
    let prompt = prompt_with_run(mp.tokens, 256);
    let pending = {
        let mp = Arc::clone(&mp);
        tokio::spawn(async move {
            mp.prepare(
                &prompt,
                vec![item],
                RequestModality::Image,
                None,
                &[at(addr)],
            )
            .await
        })
    };
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(mp.inflight.available_permits(), before);
    pending.abort();
}

#[tokio::test]
async fn a_failing_encoder_trips_its_breaker() {
    let items: Vec<MediaInput> = (0..4).map(|i| keyed_image(64 + 8 * i)).collect();
    let addr = start_encoder(vec![]).await;
    let mp = pulling_preprocessor_with(Duration::from_millis(100));
    for item in &items[..3] {
        let out = mp
            .pull_external(std::slice::from_ref(item), &[at(addr.clone())], None)
            .await;
        assert_eq!(out, vec![None]);
    }
    // The fourth skips the encoder instead of paying its timeout again.
    let started = Instant::now();
    let out = mp.pull_external(&items[3..], &[at(addr)], None).await;
    assert_eq!(out, vec![None]);
    assert!(started.elapsed() < Duration::from_millis(50));
}

#[tokio::test]
async fn an_encoder_with_another_identity_is_not_used() {
    let item = keyed_image(64);
    let addr = start_encoder_as(vec![(item.content_key, 256, u64::from(HIDDEN))], [6; 32]).await;
    let out = pulling_preprocessor()
        .pull_external(std::slice::from_ref(&item), &[at(addr)], None)
        .await;
    assert_eq!(out, vec![None]);
}

#[tokio::test]
async fn rows_of_the_wrong_shape_that_fit_the_buffer_are_refused() {
    // 128 x 16 is exactly the bytes of 256 x 8, so only the engine's own
    // shape check, not the allocation bound, can catch it.
    let item = keyed_image(64);
    let addr = start_encoder(vec![(item.content_key, 128, 16)]).await;
    let out = pulling_preprocessor()
        .pull_external(std::slice::from_ref(&item), &[at(addr)], None)
        .await;
    assert_eq!(out, vec![None]);
}

#[tokio::test]
async fn a_lying_declared_count_never_sizes_a_pull() {
    let mut item = keyed_image(64);
    item.declared_token_count = u32::MAX;
    let out = pulling_preprocessor()
        .pull_external(
            std::slice::from_ref(&item),
            &[at(dead_endpoint().await)],
            None,
        )
        .await;
    assert_eq!(out, vec![None]);
}

#[tokio::test]
async fn items_sharing_a_key_pull_once() {
    let item = keyed_image(64);
    let addr = start_encoder(vec![(item.content_key, 256, u64::from(HIDDEN))]).await;
    let out = pulling_preprocessor()
        .pull_external(&[item.clone(), item], &[at(addr.clone()), at(addr)], None)
        .await;
    assert!(out[0].is_some());
    assert_eq!(out[0], out[1]);
}

#[tokio::test]
async fn pulls_are_skipped_when_off_and_for_videos() {
    let item = keyed_image(64);
    let addr = start_encoder(vec![(item.content_key, 256, u64::from(HIDDEN))]).await;
    let off = gemma4_media_preprocessor()
        .pull_external(std::slice::from_ref(&item), &[at(addr.clone())], None)
        .await;
    assert_eq!(off, vec![None]);
    let mut video = item;
    video.modality = MediaModality::Video;
    let out = pulling_preprocessor()
        .pull_external(&[video], &[at(addr)], None)
        .await;
    assert_eq!(out, vec![None]);
}

#[tokio::test]
async fn a_hinted_image_is_pulled_at_its_hinted_layout() {
    let profile = multimodal::profile("minimax-m3").unwrap();
    let bytes = png_bytes(1000, 1000);
    let hint = LayoutHint {
        max_long_side: Some(448),
        fps: None,
    };
    let hinted_rows = profile
        .image_layout(1000, 1000, hint.max_long_side_pixel())
        .unwrap()
        .token_count;
    let default_rows = profile.image_layout(1000, 1000, None).unwrap().token_count;
    assert_ne!(hinted_rows, default_rows);
    let item = MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        content_key: multimodal::content_key(&bytes, hint.content_key_tier(MediaKind::Image)),
        bytes,
        declared_token_count: hinted_rows,
        frame_count: 1,
        layout_hint: hint,
        dimensions: None,
    };
    let addr = start_encoder(vec![(
        item.content_key,
        u64::from(hinted_rows),
        u64::from(HIDDEN),
    )])
    .await;
    let mp = m3_pipeline().with_encoder_pulls(HIDDEN, Duration::from_secs(2), COMPAT, 4, 2, 0);
    // Sent without its bytes, the wire dimensions size the pull under the
    // same hint the header would have.
    let bare_item = bare(&item, 1000, 1000);
    for item in [item, bare_item] {
        let out = mp.pull_external(&[item], &[at(addr.clone())], None).await;
        assert_eq!(out[0].as_ref().map(|e| e.rows), Some(hinted_rows));
    }
}

#[tokio::test]
async fn a_local_cache_hit_stands_in_without_a_pull() {
    let item = keyed_image(64);
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(1 << 20)));
    let rows: Arc<[u8]> = Arc::from(vec![5u8; 4]);
    cache
        .lock()
        .unwrap()
        .insert(item.content_key, Arc::clone(&rows), 256);
    let out = pulling_preprocessor()
        .pull_external(
            std::slice::from_ref(&item),
            &[at(dead_endpoint().await)],
            Some(&cache),
        )
        .await;
    assert_eq!(
        out,
        vec![Some(ExternalEmbedding {
            rows: 256,
            bytes: rows,
            device: None,
        })]
    );
}

#[test]
fn pool_builds_by_default() {
    assert!(build_media_pool().is_some());
}

#[test]
fn queue_depth_from_env() {
    const EXPECTED: &str = "MACH_TEST_EXPECTED_MEDIA_QUEUE_DEPTH";
    if let Ok(expected) = std::env::var(EXPECTED) {
        let mp = gemma4_media_preprocessor();
        assert_eq!(
            mp.queue_depth,
            expected.parse::<usize>().ok().filter(|n| *n > 0)
        );
        assert_eq!(mp.inflight.available_permits(), 2 * MEDIA_QUEUE_FACTOR);
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(prepare_burst(mp));
        return;
    }
    // Child processes isolate environment overrides from parallel tests.
    for (value, expected) in [
        (None, 0),
        (Some("64"), 64),
        (Some("1"), 1),
        (Some("129"), 129),
        (Some("0"), 0),
        (Some("invalid"), 0),
        (Some("-1"), 0),
        (Some(""), 0),
        (Some("999999999999999999999999999999999999999"), 0),
    ] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", "media::tests::queue_depth_from_env"])
            .env("MACH_ENGINE_MEDIA_THREADS", "2")
            .env(EXPECTED, expected.to_string());
        if let Some(value) = value {
            child.env("MACH_ENGINE_MEDIA_QUEUE_DEPTH", value);
        } else {
            child.env_remove("MACH_ENGINE_MEDIA_QUEUE_DEPTH");
        }
        let output = child.output().unwrap();
        assert!(output.status.success(), "{value:?}: {output:?}");
    }
}

#[tokio::test]
async fn prepare_burst_queues_by_default() {
    let mut mp = gemma4_media_preprocessor();
    mp.queue_depth = None;
    prepare_burst(mp).await;
}

#[tokio::test]
async fn prepare_burst_sheds_beyond_optional_limit() {
    for depth in [1, 4, 64, 129] {
        let mut mp = gemma4_media_preprocessor();
        mp.queue_depth = Some(depth);
        prepare_burst(mp).await;
    }
}

async fn prepare_burst(mut mp: MediaPreprocessor) {
    use std::{
        future::Future,
        task::{Context, Poll, Waker},
    };

    let limit = mp.queue_depth;
    let burst = limit.unwrap_or(8) + 3;
    mp.pool = Some(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap(),
    );
    mp.inflight = Arc::new(Semaphore::new(MEDIA_QUEUE_FACTOR));
    let (release, blocked) = std::sync::mpsc::channel::<()>();
    let (started, ready) = oneshot::channel();
    mp.pool.as_ref().unwrap().spawn(move || {
        started.send(()).unwrap();
        let _ = blocked.recv_timeout(Duration::from_secs(30));
    });
    ready.await.unwrap();
    let prompt = prompt_with_run(mp.tokens, 256);
    let bytes = png_bytes(64, 64);
    let media = vec![MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        content_key: multimodal::content_key(&bytes, 0),
        bytes,
        declared_token_count: 256,
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    }];
    let mut pending = Vec::new();
    let mut shed = 0;
    // Poll every call while the worker is held, avoiding timing-dependent admission.
    for _ in 0..burst {
        let mut call =
            Box::pin(mp.prepare(&prompt, media.clone(), RequestModality::Image, None, &[]));
        match call.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Pending => pending.push(call),
            Poll::Ready(Err(MediaPrepareError::Overloaded)) => shed += 1,
            Poll::Ready(other) => panic!("unexpected result: {other:?}"),
        }
    }
    let accepted = limit.unwrap_or(burst);
    assert_eq!(shed, burst - accepted);
    assert_eq!(pending.len(), accepted);
    assert_eq!(mp.admitted.load(Ordering::Relaxed), accepted);
    assert_eq!(
        mp.inflight.available_permits(),
        MEDIA_QUEUE_FACTOR.saturating_sub(accepted)
    );
    drop(release);
    for call in pending {
        assert_eq!(call.await.unwrap().images.len(), 1);
    }
    assert_eq!(mp.inflight.available_permits(), MEDIA_QUEUE_FACTOR);
    assert_eq!(mp.admitted.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn prepare_runs_ingestion_on_the_pool() {
    let mp = gemma4_media_preprocessor();
    // Any square image maps to gemma4's 256 soft tokens.
    let prompt = prompt_with_run(mp.tokens, 256);
    let bytes = png_bytes(64, 64);
    let key = multimodal::content_key(&bytes, 0);
    let media = vec![MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        bytes,
        declared_token_count: 256,
        content_key: key,
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    }];
    let prepared = mp
        .prepare(&prompt, media, RequestModality::Image, None, &[])
        .await
        .expect("prepare");
    assert_eq!(prepared.content_keys.as_slice(), &[key]);
    assert_eq!(prepared.images.len(), 1);
    assert!(matches!(
        prepared.images[0].source,
        EmbeddingSource::Inputs(_)
    ));
}

#[tokio::test]
async fn prepare_surfaces_ingest_errors() {
    let mp = gemma4_media_preprocessor();
    let prompt = prompt_with_run(mp.tokens, 256);
    let bytes = png_bytes(64, 64);
    let key = multimodal::content_key(&bytes, 0);
    let media = vec![MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        bytes,
        declared_token_count: 9, // disagrees with the computed 256
        content_key: key,
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    }];
    let err = mp
        .prepare(&prompt, media, RequestModality::Image, None, &[])
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            MediaPrepareError::Ingest(MediaIngestError::TokenCountMismatch { .. })
        ),
        "{err:?}"
    );
}

/// An image preprocessor that refuses every image.
struct Refuse;

impl ImageItemPreprocessor for Refuse {
    fn prepare_image(
        &self,
        _bytes: &[u8],
        _hint: LayoutHint,
    ) -> Result<engine_core::media_ingest::PreparedImageItem, PreprocessError> {
        Err(PreprocessError::Layout("refused by the override".into()))
    }
}

#[tokio::test]
async fn the_image_pipeline_given_prepares_images() {
    let g4 = gemma4_media_preprocessor();
    let mp = MediaPreprocessor::new(g4.profile, g4.tokens, Arc::new(Refuse), None);
    let prompt = prompt_with_run(mp.tokens, 256);
    let bytes = png_bytes(64, 64);
    let key = multimodal::content_key(&bytes, 0);
    let media = vec![MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        bytes,
        declared_token_count: 256,
        content_key: key,
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    }];
    let err = mp
        .prepare(&prompt, media, RequestModality::Image, None, &[])
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("refused by the override"),
        "{err:?}"
    );
    assert!(
        mp.image_preprocessor()
            .prepare_image(&[], LayoutHint::NONE)
            .is_err()
    );
}

#[tokio::test]
async fn prepare_falls_back_inline_without_a_pool() {
    let mut mp = gemma4_media_preprocessor();
    mp.pool = None; // simulate pool-build failure
    let prompt = prompt_with_run(mp.tokens, 256);
    let bytes = png_bytes(64, 64);
    let key = multimodal::content_key(&bytes, 0);
    let media = vec![MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        bytes,
        declared_token_count: 256,
        content_key: key,
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    }];
    let prepared = mp
        .prepare(&prompt, media, RequestModality::Image, None, &[])
        .await
        .expect("prepare");
    assert_eq!(prepared.images.len(), 1);
}

#[tokio::test]
async fn dropped_waiter_releases_admission_without_submitting_work() {
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    let mut mp = gemma4_media_preprocessor();
    mp.queue_depth = Some(1);
    let before = mp.inflight.available_permits();
    let all = mp
        .inflight
        .acquire_many(u32::try_from(mp.inflight.available_permits()).unwrap())
        .await
        .unwrap();
    let prompt = prompt_with_run(mp.tokens, 256);
    let bytes = png_bytes(64, 64);
    let key = multimodal::content_key(&bytes, 0);
    let media = vec![MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        bytes,
        declared_token_count: 256,
        content_key: key,
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    }];
    let mut waiter = Box::pin(mp.prepare(&prompt, media, RequestModality::Image, None, &[]));
    assert!(
        waiter
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending()
    );
    assert_eq!(mp.admitted.load(Ordering::Relaxed), 1);
    assert_eq!(mp.inflight.available_permits(), 0);
    drop(waiter);
    assert_eq!(mp.admitted.load(Ordering::Relaxed), 0);
    assert_eq!(mp.inflight.available_permits(), 0);
    drop(all);
    assert_eq!(mp.inflight.available_permits(), before);
}

/// A completed `prepare` returns its permit; the bound tracks in-flight
/// work, not lifetime request count.
#[tokio::test]
async fn prepare_releases_its_permit_when_done() {
    let mp = gemma4_media_preprocessor();
    let before = mp.inflight.available_permits();
    assert!(before > 0);
    let prompt = prompt_with_run(mp.tokens, 256);
    let bytes = png_bytes(64, 64);
    let key = multimodal::content_key(&bytes, 0);
    let media = vec![MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        bytes,
        declared_token_count: 256,
        content_key: key,
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    }];
    mp.prepare(&prompt, media, RequestModality::Image, None, &[])
        .await
        .expect("prepare");
    assert_eq!(mp.inflight.available_permits(), before);
}

/// M3's ids over a pipeline that prepares every image as 25 rows on a 5x5
/// merged grid and each clip segment as its plan's rows.
fn m3_pipeline() -> MediaPreprocessor {
    let profile = multimodal::profile("minimax-m3").unwrap();
    let fixed = FixedPreprocessor {
        video: FixedVideo::Segments(profile),
        ..FixedPreprocessor::new(25, (5, 5))
    };
    MediaPreprocessor::new(
        profile,
        engine_core::test_models::MINIMAX_M3_MULTIMODAL_TOKENS,
        Arc::new(fixed),
        Some(Arc::new(fixed)),
    )
}

#[tokio::test]
async fn m3_prepare_uses_cached_rows_without_decoding_pixels() {
    let mp = m3_pipeline();
    let bytes: Arc<[u8]> = Arc::from(&png_bytes(140, 140)[..33]);
    let key = multimodal::content_key(&bytes, LayoutHint::NONE.content_key_tier(MediaKind::Image));
    let embedding: Arc<[u8]> = Arc::from(vec![0u8; 50]);
    let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(50)));
    cache.lock().unwrap().insert(key, embedding.clone(), 25);
    let item = MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        bytes,
        declared_token_count: 25,
        content_key: key,
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    };
    let prompt = prompt_with_run(mp.tokens, 25);
    let prepared = mp
        .prepare(
            &prompt,
            vec![item.clone()],
            RequestModality::Image,
            Some(cache),
            &[],
        )
        .await
        .unwrap();
    assert_eq!(
        prepared.images[0].source,
        EmbeddingSource::HostBytes(embedding)
    );
    // Uncached, the item goes to the image pipeline, which refuses it.
    let refusing = MediaPreprocessor::new(mp.profile, mp.tokens, Arc::new(Refuse), None);
    assert!(
        refusing
            .prepare(&prompt, vec![item], RequestModality::Image, None, &[])
            .await
            .is_err()
    );
}

/// End to end through the pool: an M3 clip at the 5 fps hint (32 frames
/// of 64x64 at 8 fps, so 17 sampled frames in nine groups of 16 tokens)
/// becomes three segment items keyed off the clip key, and a clip whose
/// timing the engine cannot select frames from is `INVALID_ARGUMENT`
/// material, typed.
#[tokio::test]
async fn m3_prepare_expands_a_clip_into_segment_items() {
    const CLIP: &[u8] =
        include_bytes!("../../vision-preprocess/testdata/tiny_32f_g4_8fps_64x64_nobframes.mp4");
    let mp = m3_pipeline();
    let hint = LayoutHint {
        max_long_side: None,
        fps: Some(5.0),
    };
    let v = mp.tokens.video.expect("M3 declares its video ids");
    let mut prompt = vec![2];
    for _ in 0..9 {
        prompt.extend([7, 8, v.begin_token_id.unwrap()]);
        prompt.extend(std::iter::repeat_n(v.soft_token_id, 16));
        prompt.push(v.end_token_id.unwrap());
    }
    let item = |bytes: &[u8]| MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Video,
        content_key: multimodal::content_key(bytes, hint.content_key_tier(MediaKind::Video)),
        bytes: Arc::from(bytes),
        declared_token_count: 16,
        frame_count: 9,
        layout_hint: hint,
        dimensions: None,
    };
    let clip_key = item(CLIP).content_key;
    let prepared = mp
        .prepare(&prompt, vec![item(CLIP)], RequestModality::Video, None, &[])
        .await
        .expect("prepare");
    let rows: Vec<u32> = prepared.images.iter().map(|i| i.num_tokens).collect();
    assert_eq!(rows, [64, 64, 16]);
    let keys: Vec<i64> = (0..3)
        .map(|i| multimodal::frame_content_key(clip_key, i))
        .collect();
    assert_eq!(prepared.content_keys.as_slice(), keys.as_slice());
    assert!(
        prepared
            .images
            .iter()
            .all(|i| matches!(i.source, EmbeddingSource::Inputs(_)))
    );

    // An edit list that starts past the first frame.
    let mut shifted = CLIP.to_vec();
    let at = shifted.windows(4).position(|w| w == b"elst").unwrap();
    shifted[at + 16..at + 20].copy_from_slice(&512u32.to_be_bytes());
    let err = mp
        .prepare(
            &prompt,
            vec![item(&shifted)],
            RequestModality::Video,
            None,
            &[],
        )
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            MediaPrepareError::Ingest(MediaIngestError::Preprocess {
                index: 0,
                source: PreprocessError::Clip(ClipError::IrregularTiming(_)),
            })
        ),
        "{err:?}"
    );

    // A video pipeline that serves no video stands in for M3's.
    let m3 = m3_pipeline();
    let mp = MediaPreprocessor::new(m3.profile, m3.tokens, m3.image, Some(Arc::new(NoVideo)));
    let err = mp
        .prepare(&prompt, vec![item(CLIP)], RequestModality::Video, None, &[])
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            MediaPrepareError::Ingest(MediaIngestError::VideoUnsupported { index: 0 })
        ),
        "{err:?}"
    );
}

struct NoVideo;

impl VideoItemPreprocessor for NoVideo {
    fn pipeline(&self) -> VideoPipeline<'_> {
        VideoPipeline::None
    }
}

struct GatedVideoEncoder {
    gate: Semaphore,
    calls: AtomicUsize,
}

impl embedding_pull::EmbeddingLookup for GatedVideoEncoder {
    fn wait_ready(
        &self,
        _key: i64,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = embedding_pull::Lookup> + Send + '_>>
    {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let _permit = self.gate.acquire().await.unwrap();
            embedding_pull::Lookup::Ready(
                embedding_pull::Meta {
                    dtype: embedding_pull::DTYPE_BF16,
                    rows: 64,
                    hidden: u64::from(HIDDEN),
                    compat: [0; 32],
                },
                vec![0; 64 * HIDDEN as usize * 2].into(),
            )
        })
    }
}

#[tokio::test]
async fn a_video_request_leaves_pull_slots_for_images() {
    let encoder = Arc::new(GatedVideoEncoder {
        gate: Semaphore::new(0),
        calls: AtomicUsize::new(0),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = listener.local_addr().unwrap().to_string();
    let server = tokio::spawn(embedding_pull::serve(
        listener,
        encoder.clone(),
        embedding_pull::ServeLimits::with_encode_wait(Duration::from_secs(5)),
        COMPAT,
    ));
    let mp = Arc::new(video_pulling_preprocessor());
    let pulling = {
        let mp = Arc::clone(&mp);
        tokio::spawn(async move {
            let mut clip = bare_video(100);
            clip.frame_count = 8;
            clip.encoder_parts = (0..8)
                .map(|part_id| engine_core::media_ingest::PulledVideoPart {
                    part_id,
                    content_key: multimodal::frame_content_key(100, part_id),
                    rows: 64,
                    handle: Vec::new(),
                    embedding: None,
                })
                .collect();
            mp.pull_videos(&mut [clip], &[at(endpoint)], None).await
        })
    };
    tokio::time::timeout(Duration::from_secs(1), async {
        while encoder.calls.load(Ordering::Relaxed) < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let pulls = mp.pulls.as_ref().unwrap();
    assert_eq!(pulls.slots.available_permits(), 2);
    let image_slot = pulls
        .slot(false, tokio::time::Instant::now())
        .await
        .unwrap();
    assert_eq!(encoder.calls.load(Ordering::Relaxed), 2);
    encoder.gate.add_permits(2);
    pulling.await.unwrap().unwrap();
    assert_eq!(encoder.calls.load(Ordering::Relaxed), 8);
    drop(image_slot);
    assert_eq!(pulls.slots.available_permits(), 4);
    server.abort();
}

#[test]
fn video_pull_share_rounds_down_with_at_least_one_slot() {
    for (slots, video) in [(1, 1), (2, 1), (3, 1), (4, 2), (9, 4)] {
        let mp = required_preprocessor(Duration::from_secs(1), slots);
        assert_eq!(mp.pulls.as_ref().unwrap().video_concurrency, video);
    }
}

struct ConcurrentVideoEncoder {
    barrier: tokio::sync::Barrier,
    calls: AtomicUsize,
}

impl embedding_pull::EmbeddingLookup for ConcurrentVideoEncoder {
    fn wait_ready(
        &self,
        _key: i64,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = embedding_pull::Lookup> + Send + '_>>
    {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.barrier.wait().await;
            embedding_pull::Lookup::Ready(
                embedding_pull::Meta {
                    dtype: embedding_pull::DTYPE_BF16,
                    rows: 64,
                    hidden: u64::from(HIDDEN),
                    compat: [0; 32],
                },
                vec![0; 64 * HIDDEN as usize * 2].into(),
            )
        })
    }
}

fn video_pulling_preprocessor() -> MediaPreprocessor {
    let mut mp = gemma4_media_preprocessor().with_encoder_pulls(
        HIDDEN,
        Duration::from_secs(2),
        COMPAT,
        4,
        4,
        0,
    );
    mp.video = Some(Arc::new(PulledFramesOnly));
    mp
}

fn bare_video(key: i64) -> MediaInput {
    MediaInput {
        modality: MediaModality::Video,
        bytes: Arc::from([]),
        declared_token_count: 64,
        content_key: key,
        frame_count: 2,
        layout_hint: LayoutHint::NONE,
        dimensions: Some((64, 64)),
        encoder_parts: (0..2)
            .map(|part_id| engine_core::media_ingest::PulledVideoPart {
                part_id,
                content_key: multimodal::frame_content_key(key, part_id),
                rows: 64,
                handle: Vec::new(),
                embedding: None,
            })
            .collect(),
    }
}

#[tokio::test]
async fn video_parts_and_clips_pull_concurrently_and_deduplicate() {
    let encoder = Arc::new(ConcurrentVideoEncoder {
        barrier: tokio::sync::Barrier::new(2),
        calls: AtomicUsize::new(0),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = listener.local_addr().unwrap().to_string();
    let server = tokio::spawn(embedding_pull::serve(
        listener,
        encoder.clone(),
        embedding_pull::ServeLimits::with_encode_wait(Duration::from_secs(5)),
        COMPAT,
    ));
    let mp = video_pulling_preprocessor();
    let mut media = vec![bare_video(100), bare_video(200), bare_video(100)];
    let result = mp
        .pull_videos(&mut media, &vec![at(endpoint); 3], None)
        .await;
    server.abort();
    result.unwrap();
    assert_eq!(encoder.calls.load(Ordering::Relaxed), 4);
    assert_eq!(mp.pulls.as_ref().unwrap().slots.available_permits(), 4);
    assert!(
        media
            .iter()
            .flat_map(|item| &item.encoder_parts)
            .all(|part| part.embedding.is_some())
    );
}

struct FailingVideoEncoder {
    started: tokio::sync::Barrier,
    calls: AtomicUsize,
}

impl embedding_pull::EmbeddingLookup for FailingVideoEncoder {
    fn wait_ready(
        &self,
        key: i64,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = embedding_pull::Lookup> + Send + '_>>
    {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let first = multimodal::frame_content_key(100, 0);
            let second = multimodal::frame_content_key(100, 1);
            if key == first || key == second {
                self.started.wait().await;
            }
            if key == second {
                return std::future::pending().await;
            }
            let rows = if key == first { 1 } else { 64 };
            embedding_pull::Lookup::Ready(
                embedding_pull::Meta {
                    dtype: embedding_pull::DTYPE_BF16,
                    rows,
                    hidden: u64::from(HIDDEN),
                    compat: COMPAT,
                },
                vec![0; usize::try_from(rows).unwrap() * HIDDEN as usize * 2].into(),
            )
        })
    }
}

#[tokio::test]
async fn failed_video_cancels_active_and_queued_parts_but_other_clips_finish() {
    let encoder = Arc::new(FailingVideoEncoder {
        started: tokio::sync::Barrier::new(2),
        calls: AtomicUsize::new(0),
    });
    let mut servers = JoinSet::new();
    let mut endpoints = Vec::new();
    for _ in 0..2 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        endpoints.push(at(listener.local_addr().unwrap().to_string()));
        servers.spawn(embedding_pull::serve(
            listener,
            encoder.clone(),
            embedding_pull::ServeLimits::with_encode_wait(Duration::from_secs(5)),
            COMPAT,
        ));
    }
    let mp = video_pulling_preprocessor();
    let mut failed = bare_video(100);
    failed.frame_count = 8;
    failed.encoder_parts = (0..8)
        .map(|part_id| engine_core::media_ingest::PulledVideoPart {
            part_id,
            content_key: multimodal::frame_content_key(100, part_id),
            rows: 64,
            handle: Vec::new(),
            embedding: None,
        })
        .collect();
    let mut media = [failed, bare_video(200)];
    let result = tokio::time::timeout(
        Duration::from_secs(1),
        mp.pull_videos(&mut media, &endpoints, None),
    )
    .await
    .expect("failed clip releases its slots");
    assert!(matches!(result, Err(MediaPrepareError::Unpulled(ref items))
        if items == &vec![(100, "shape")]));
    assert_eq!(encoder.calls.load(Ordering::Relaxed), 4);
    assert!(
        media[1]
            .encoder_parts
            .iter()
            .all(|part| part.embedding.is_some())
    );
    let pulls = mp.pulls.as_ref().unwrap();
    assert_eq!(pulls.slots.available_permits(), 4);
    assert_eq!(
        pulls.breakers.lock().unwrap()[&endpoints[0].as_ref().unwrap().endpoint].failures,
        1
    );
}

#[tokio::test]
async fn cancelled_shared_video_part_refuses_the_dependent_clip() {
    let encoder = Arc::new(FailingVideoEncoder {
        started: tokio::sync::Barrier::new(2),
        calls: AtomicUsize::new(0),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = listener.local_addr().unwrap().to_string();
    let server = tokio::spawn(embedding_pull::serve(
        listener,
        encoder.clone(),
        embedding_pull::ServeLimits::with_encode_wait(Duration::from_secs(5)),
        COMPAT,
    ));
    let mp = video_pulling_preprocessor();
    let source = bare_video(100);
    let mut dependent = source.clone();
    dependent.frame_count = 1;
    dependent.encoder_parts.remove(0);
    let mut media = [source, dependent];
    let result = tokio::time::timeout(
        Duration::from_secs(1),
        mp.pull_videos(&mut media, &[at(endpoint.clone()), at(endpoint)], None),
    )
    .await
    .expect("cancelled shared pull finishes");
    server.abort();
    assert!(matches!(result, Err(MediaPrepareError::Unpulled(ref items))
        if items == &vec![(100, "io"), (100, "shape")]));
    assert_eq!(encoder.calls.load(Ordering::Relaxed), 2);
    assert!(media[1].encoder_parts[0].embedding.is_none());
}

#[tokio::test]
async fn video_parts_of_one_wave_share_a_deadline_and_honor_breakers() {
    let mut mp = video_pulling_preprocessor();
    let pulls = mp.pulls.as_mut().unwrap();
    pulls.timeout = Duration::from_millis(200);
    let permits = pulls.slots.clone().acquire_many_owned(4).await.unwrap();
    let mut media = vec![bare_video(100), bare_video(200)];
    let start = tokio::time::Instant::now();
    let result = mp
        .pull_videos(
            &mut media,
            &[at("blocked".into()), at("blocked".into())],
            None,
        )
        .await;
    assert!(
        matches!(result, Err(MediaPrepareError::Unpulled(ref items)) if items == &vec![(100, "timeout"), (200, "timeout")])
    );
    // Both clips' first parts are one wave of the two video slots; per-clip
    // deadlines would take at least twice the timeout.
    assert!(start.elapsed() < Duration::from_millis(400));
    drop(permits);
    let pulls = mp.pulls.as_ref().unwrap();
    for _ in 0..BREAKER_FAILURES {
        pulls.record("blocked", false);
    }
    let result = mp
        .pull_videos(
            &mut media,
            &[at("blocked".into()), at("blocked".into())],
            None,
        )
        .await;
    assert!(
        matches!(result, Err(MediaPrepareError::Unpulled(ref items)) if items == &vec![(100, "breaker"), (200, "breaker")])
    );
}

#[tokio::test]
async fn video_part_slot_waits_scale_by_wave_and_each_transfer_gets_a_timeout() {
    let encoder = Arc::new(ConcurrentVideoEncoder {
        barrier: tokio::sync::Barrier::new(2),
        calls: AtomicUsize::new(0),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = listener.local_addr().unwrap().to_string();
    let server = tokio::spawn(embedding_pull::serve(
        listener,
        encoder.clone(),
        embedding_pull::ServeLimits::with_encode_wait(Duration::from_secs(5)),
        COMPAT,
    ));
    let mut mp = video_pulling_preprocessor();
    let pulls = mp.pulls.as_mut().unwrap();
    pulls.slots = Arc::new(Semaphore::new(1));
    pulls.timeout = Duration::from_millis(100);
    let mut media = vec![bare_video(100), bare_video(200)];
    let start = tokio::time::Instant::now();
    let result = mp
        .pull_videos(&mut media, &[at(endpoint.clone()), at(endpoint)], None)
        .await;
    server.abort();
    assert!(matches!(result, Err(MediaPrepareError::Unpulled(ref items))
        if items == &vec![(100, "timeout"), (200, "timeout")]));
    // Four parts over two video slots wait two waves at most.
    assert!(start.elapsed() < Duration::from_millis(350));
    // The second clip's first part waits into its own wave and still
    // dials once the first clip's transfer times out.
    assert!(encoder.calls.load(Ordering::Relaxed) >= 2);
    // A timed-out pull task returns its slot when it unwinds, which can
    // trail the refusal by a scheduler tick.
    let slots = Arc::clone(&mp.pulls.as_ref().unwrap().slots);
    tokio::time::timeout(Duration::from_secs(1), async {
        while slots.available_permits() != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the pull slot is returned");
}

#[tokio::test]
async fn pulled_video_refusals_name_the_clip_in_both_modes() {
    for mode in [PullMode::Preferred, PullMode::Required] {
        let mut mp = pulling_preprocessor().with_pull_mode(mode);
        mp.video = Some(Arc::new(PulledFramesOnly));
        assert_eq!(mp.pulled_video_contract(), 1);
        let key = 123;
        let part_key = multimodal::frame_content_key(key, 7);
        let item = MediaInput {
            modality: MediaModality::Video,
            bytes: Arc::from([]),
            declared_token_count: 64,
            content_key: key,
            frame_count: 1,
            layout_hint: LayoutHint::NONE,
            dimensions: Some((64, 64)),
            encoder_parts: vec![engine_core::media_ingest::PulledVideoPart {
                part_id: 7,
                content_key: part_key,
                rows: 64,
                handle: Vec::new(),
                embedding: None,
            }],
        };
        let endpoint = start_encoder(vec![(part_key, 64, u64::from(HIDDEN))]).await;
        let mut pulled = item.clone();
        mp.pull_videos(
            std::slice::from_mut(&mut pulled),
            &[at(endpoint.clone())],
            None,
        )
        .await
        .unwrap();
        assert_eq!(pulled.encoder_parts[0].embedding.as_ref().unwrap().rows, 64);
        for mutation in 0..4 {
            let mut invalid = item.clone();
            match mutation {
                0 => invalid.encoder_parts[0].rows += 1,
                1 => invalid.encoder_parts[0].content_key += 1,
                2 => invalid.encoder_parts.clear(),
                _ => invalid.declared_token_count += 1,
            }
            let refused = refusal(&mp, invalid, Some(endpoint.clone())).await;
            assert_eq!(refused, vec![(key, "layout")]);
        }
        let refused = refusal(&mp, item, Some(dead_endpoint().await)).await;
        assert_eq!(refused[0].0, key);
    }
}
