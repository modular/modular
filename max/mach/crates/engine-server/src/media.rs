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
//! Media preprocessing queues by default on a bounded CPU pool, off tokio workers.
//! Encoded bytes are already received; decoded pixel memory is bounded by workers.
//!
//! Rayon holds at most workers x [`MEDIA_QUEUE_FACTOR`] jobs; excess requests wait
//! asynchronously. Ingress limits belong to transport and router configuration.
//!
//! `MACH_ENGINE_MEDIA_QUEUE_DEPTH` optionally caps waiting-or-running requests,
//! returning `RESOURCE_EXHAUSTED` so a router can retry another replica.
//!
//! Dropping a waiter submits no job. Once submitted, a job holds its admission
//! and pool slots until it finishes or skips work for a disconnected client.

use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use embedding_pull::PullError;
use engine_core::{
    ImageItemPreprocessor, MediaIngestError, MediaInput, MultimodalTokens, PreparedMedia,
    QwenClipPreprocessor, QwenImagePreprocessor, VideoItemPreprocessor, VideoPipeline,
    VisionEmbeddingCache, VisionFamily,
    media_ingest::{ExternalEmbedding, MediaModality, prepare_request_media_with_external},
};
use engine_telemetry::metrics::{
    EncoderPullOutcome, RequestModality, record_media_encoder_pull, record_media_encoder_pull_time,
    record_media_ingest_error, record_media_pool_threads, record_media_queue_abandoned,
    record_media_queue_wait, record_media_request_preprocess_time,
};
use multimodal::Profile;
use tokio::{
    sync::{Semaphore, oneshot},
    task::JoinSet,
};
use tracing::{info, warn};
use vision_preprocess::{
    MiniMaxM3Preprocessor, PreprocessConfig, PreprocessError, Preprocessor, QwenPreprocessor,
};

/// Hard cap on the media preprocess pool, however large the env override.
const MAX_MEDIA_THREADS: usize = 16;

/// Default pool bound: host parallelism, but no more than this.
const DEFAULT_MEDIA_THREADS: usize = 8;

/// Maximum submitted pool jobs per worker, including queued work.
const MEDIA_QUEUE_FACTOR: usize = 2;

/// Why [`MediaPreprocessor::prepare`] failed.
#[derive(Debug)]
pub enum MediaPrepareError {
    /// The request's media was rejected by ingestion (a client error; maps
    /// to `INVALID_ARGUMENT`).
    Ingest(MediaIngestError),
    /// The media path is at its in-flight bound; the request is shed before
    /// any decode work (retryable — maps to `RESOURCE_EXHAUSTED`).
    Overloaded,
    /// The preprocess worker went away before answering (maps to
    /// `INTERNAL`; should not happen in practice).
    WorkerLost,
    /// The engine could not pull these images' rows, as
    /// `(content_key, reason)`, and will not encode them: it is encoder-only,
    /// or it was sent them without their bytes. Raised before any
    /// preprocessing; maps to `FAILED_PRECONDITION`, so the router can make
    /// the keys ready again, or send their bytes, and retry.
    Unpulled(Vec<(i64, &'static str)>),
}

impl std::fmt::Display for MediaPrepareError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ingest(e) => e.fmt(f),
            Self::Overloaded => {
                f.write_str("media preprocess queue is full; retry against a less loaded replica")
            }
            Self::WorkerLost => f.write_str("media preprocess worker terminated unexpectedly"),
            Self::Unpulled(items) => {
                f.write_str("media this engine could not pull or encode; unpulled:")?;
                for (key, reason) in items {
                    write!(f, " {key} ({reason})")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for MediaPrepareError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ingest(e) => Some(e),
            Self::Overloaded | Self::WorkerLost | Self::Unpulled(_) => None,
        }
    }
}

/// Whether an engine may encode an image it could not pull.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PullMode {
    /// A failed pull encodes the image locally.
    #[default]
    Preferred,
    /// Every image is pulled, and one that cannot be is refused: the engine
    /// never runs its vision tower, so images cannot slow its text rows.
    Required,
}

/// Bounded pool + preprocessor + the served model's vision token ids: the
/// service-side owner of the media ingestion path.
pub struct MediaPreprocessor {
    /// `None` when the pool failed to build (logged); [`Self::prepare`] then
    /// falls back to `spawn_blocking` so decode still stays off the async
    /// workers.
    pool: Option<rayon::ThreadPool>,
    /// A pipeline artifact's `vision_preprocess` graph, or a bare vision
    /// MEF's family preprocessor.
    image: Arc<dyn ImageItemPreprocessor>,
    /// As [`Self::image`] for clips; `None` makes a video request a typed
    /// rejection.
    video: Option<Arc<dyn VideoItemPreprocessor>>,
    /// The bound layout profile, for model-level facts (per-item run
    /// ceilings, whether items may carry a layout hint).
    profile: &'static Profile,
    tokens: MultimodalTokens,
    /// Bounds submitted jobs; async waiters hold no pool slot.
    inflight: Arc<Semaphore>,
    queue_depth: Option<usize>,
    admitted: Arc<AtomicUsize>,
    /// How items that name a disaggregated encoder are pulled; `None` leaves
    /// pulls off and every item encodes locally.
    pulls: Option<EncoderPulls>,
}

/// The disaggregated encoder a router named for one media item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderSource {
    /// Where the item's rows are pulled from.
    pub endpoint: String,
    /// The encoder's media handle, read before pulling from `endpoint`. Only
    /// an image carries one.
    pub handle: Option<Vec<u8>>,
}

/// The engine's puller: striped TCP, plus NIXL READs through the engine's
/// own transport once [`MediaPreprocessor::attach_media_transport`] hands it
/// in, when this build has the `rdma` feature.
fn encoder_puller(stripes: usize, rdma_landing_bytes: usize) -> embedding_pull::Puller {
    #[cfg(feature = "rdma")]
    if rdma_landing_bytes > 0 {
        match embedding_pull::rdma::RdmaPuller::new(rdma_landing_bytes) {
            Ok(rdma) => return embedding_pull::Puller::with_rdma(stripes, rdma),
            Err(error) => {
                warn!(%error, "RDMA unavailable; embedding pulls use TCP only");
            }
        }
    }
    let _ = rdma_landing_bytes;
    embedding_pull::Puller::new(stripes)
}

/// Reads an item's rows through its media handle, or `None` to pull them by
/// endpoint instead.
#[cfg(feature = "rdma")]
#[allow(
    clippy::too_many_arguments,
    reason = "one item's identity, shape and bounds, as the read takes them"
)]
async fn read_handle(
    puller: &embedding_pull::Puller,
    handle: Option<Vec<u8>>,
    key: i64,
    compat: [u8; 32],
    rows: u32,
    hidden: u64,
    max_bytes: u64,
    deadline: tokio::time::Instant,
) -> Option<embedding_pull::PulledEmbedding> {
    use embedding_pull::rdma::HandleExpect;
    let (handle, rdma) = (handle?, puller.rdma()?);
    let expect = HandleExpect {
        key,
        compat,
        rows: u64::from(rows),
        hidden,
        max_bytes,
        deadline,
    };
    rdma.read_handle(&handle, expect)
        .await
        .inspect(|_| record_media_encoder_pull(EncoderPullOutcome::HandleRead))
        .inspect_err(|miss| record_media_encoder_pull(handle_miss_outcome(*miss)))
        .ok()
}

/// How a media handle that read nothing is counted.
#[cfg(feature = "rdma")]
fn handle_miss_outcome(miss: embedding_pull::rdma::HandleMiss) -> EncoderPullOutcome {
    use embedding_pull::rdma::HandleMiss;
    match miss {
        HandleMiss::Refused => EncoderPullOutcome::HandleRefused,
        HandleMiss::Warming => EncoderPullOutcome::Warming,
        HandleMiss::LandingFull => EncoderPullOutcome::HandleLandingFull,
        HandleMiss::Unread => EncoderPullOutcome::HandleUnread,
    }
}

/// One item's rows: read through its media handle when it carries one that
/// reads, else pulled from `endpoint`.
#[allow(
    clippy::too_many_arguments,
    reason = "one item's identity, shape and bounds, as the two reads take them"
)]
async fn pull_one(
    puller: &embedding_pull::Puller,
    handle: Option<Vec<u8>>,
    endpoint: &str,
    key: i64,
    compat: [u8; 32],
    rows: u32,
    hidden: u64,
    max_bytes: u64,
    deadline: tokio::time::Instant,
) -> Result<embedding_pull::PulledEmbedding, PullError> {
    read_or_pull(
        read_handle(
            puller, handle, key, compat, rows, hidden, max_bytes, deadline,
        ),
        async {
            puller
                .pull(
                    endpoint,
                    key,
                    &compat,
                    max_bytes,
                    deadline.saturating_duration_since(tokio::time::Instant::now()),
                )
                .await
        },
        deadline,
    )
    .await
}

/// A handle read and its TCP fallback spend the same transfer budget.
///
/// The read is not cut off here: it bounds itself by the deadline up to a
/// landed READ (see `RdmaPuller::read_handle`), then finishes copying the
/// rows out, which a timeout here would discard for a TCP pull that can no
/// longer finish either. No read starts once the deadline has passed.
async fn read_or_pull(
    read: impl std::future::Future<Output = Option<embedding_pull::PulledEmbedding>>,
    pull: impl std::future::Future<Output = Result<embedding_pull::PulledEmbedding, PullError>>,
    deadline: tokio::time::Instant,
) -> Result<embedding_pull::PulledEmbedding, PullError> {
    if tokio::time::Instant::now() < deadline
        && let Some(pulled) = read.await
    {
        return Ok(pulled);
    }
    tokio::time::timeout_at(deadline, pull)
        .await
        .unwrap_or(Err(PullError::Timeout))
}

/// Without the `rdma` feature a handle is never read.
#[cfg(not(feature = "rdma"))]
#[allow(clippy::unused_async, clippy::too_many_arguments)]
async fn read_handle(
    _puller: &embedding_pull::Puller,
    _handle: Option<Vec<u8>>,
    _key: i64,
    _compat: [u8; 32],
    _rows: u32,
    _hidden: u64,
    _max_bytes: u64,
    _deadline: tokio::time::Instant,
) -> Option<embedding_pull::PulledEmbedding> {
    None
}

/// Consecutive failed pulls from one encoder that open its breaker.
const BREAKER_FAILURES: u32 = 3;
/// How long an open breaker skips its encoder before trying it again.
const BREAKER_COOLDOWN: Duration = Duration::from_secs(10);

/// The engine side of disaggregated encoding: what pulled rows must match,
/// and the limits that keep a slow encoder from stalling local work.
struct EncoderPulls {
    /// Hidden size every pulled row must have.
    hidden: u32,
    /// Bound on one pull's transfer, including the encoder's wait for its own
    /// encode.
    timeout: Duration,
    /// Identity the encoder must report (see `engine_core::vision_compat`).
    compat: [u8; 32],
    /// Pulls in flight across all requests. Separate from the decode permits
    /// so a stalled encoder never starves requests that encode locally.
    slots: Arc<Semaphore>,
    /// The size of `slots`, kept here because a tokio `Semaphore` cannot
    /// report its capacity.
    slot_count: usize,
    video_concurrency: usize,
    /// Per-endpoint failure streaks; an open breaker skips its encoder.
    breakers: Mutex<HashMap<String, Breaker>>,
    /// Pooled connections to every encoder, shared by all pulls.
    puller: Arc<embedding_pull::Puller>,
    /// Whether items' media handles are read before their endpoints.
    handles: bool,
    /// Whether an image that cannot be pulled is encoded here or refused.
    mode: PullMode,
    /// Whether the executor's GPU landing has been handed to the puller.
    #[cfg(feature = "rdma")]
    device_landing: std::sync::Once,
}

#[derive(Default)]
struct Breaker {
    failures: u32,
    open_until: Option<Instant>,
}

impl EncoderPulls {
    /// Hands the executor's GPU landing region to the RDMA puller, once the
    /// executor has published one; until then READs land in host memory.
    #[cfg(feature = "rdma")]
    fn attach_device_landing(&self) {
        let (Some(rdma), Some(landing)) = (self.puller.rdma(), engine_core::device_rows::landing())
        else {
            return;
        };
        self.device_landing.call_once(|| {
            match rdma.set_device_landing(landing.base, landing.len, landing.device) {
                Ok(()) => tracing::info!(
                    bytes = landing.len,
                    device = landing.device,
                    "embedding pulls take the GPU landing; it registers in the background"
                ),
                Err(error) => warn!(%error, "GPU landing unusable; GPU rows land in host memory"),
            }
        });
    }

    /// When one request's slot waits give up: a pull timeout per wave of
    /// `waiters` over the slots, so a queue the slots drain in time is served.
    fn wait_deadline(&self, waiters: usize) -> tokio::time::Instant {
        self.wave_deadline(tokio::time::Instant::now(), waiters, self.slot_count)
    }

    /// A pull timeout after `start` per wave of `waiters` over `slots`.
    fn wave_deadline(
        &self,
        start: tokio::time::Instant,
        waiters: usize,
        slots: usize,
    ) -> tokio::time::Instant {
        let waves = waiters.div_ceil(slots.max(1)).max(1);
        let waves = u32::try_from(waves).unwrap_or(u32::MAX);
        start
            .checked_add(self.timeout.saturating_mul(waves))
            .unwrap_or_else(|| start + self.timeout)
    }

    fn breaker_open(&self, endpoint: &str) -> bool {
        let breakers = self.breakers.lock().unwrap_or_else(PoisonError::into_inner);
        breakers
            .get(endpoint)
            .and_then(|b| b.open_until)
            .is_some_and(|until| Instant::now() < until)
    }

    /// A pull slot. `wait` waits for one until `deadline`, for an item with no
    /// other way to its rows; otherwise a busy pool gives the item up at
    /// once, to encode locally.
    async fn slot(
        &self,
        wait: bool,
        deadline: tokio::time::Instant,
    ) -> Result<tokio::sync::OwnedSemaphorePermit, &'static str> {
        let slots = Arc::clone(&self.slots);
        if wait {
            let slot = tokio::time::timeout_at(deadline, slots.acquire_owned()).await;
            let slot = slot.ok().and_then(Result::ok).ok_or_else(|| {
                record_media_encoder_pull(EncoderPullOutcome::SlotTimeout);
                "timeout"
            })?;
            // A slot freed only as the deadline passed must not dial: the
            // pull could not finish, and the encoder would still serve it.
            if tokio::time::Instant::now() >= deadline {
                record_media_encoder_pull(EncoderPullOutcome::Timeout);
                return Err("timeout");
            }
            Ok(slot)
        } else {
            slots.try_acquire_owned().map_err(|_| {
                record_media_encoder_pull(EncoderPullOutcome::NoSlot);
                "no_slot"
            })
        }
    }

    /// Records one pull's health: success closes the breaker, a run of
    /// failures opens it for [`BREAKER_COOLDOWN`].
    fn record(&self, endpoint: &str, healthy: bool) {
        let mut breakers = self.breakers.lock().unwrap_or_else(PoisonError::into_inner);
        let breaker = breakers.entry(endpoint.to_owned()).or_default();
        if healthy {
            *breaker = Breaker::default();
            return;
        }
        breaker.failures += 1;
        if breaker.failures >= BREAKER_FAILURES {
            warn!(%endpoint, "disaggregated encoder keeps failing; skipping its media pulls for a while");
            breaker.failures = 0;
            breaker.open_until = Some(Instant::now() + BREAKER_COOLDOWN);
        }
    }

    /// Classifies one finished pull: usable rows come back (ingest then
    /// records whether it used them), anything else is counted and fed to the
    /// endpoint's breaker.
    fn settle(
        &self,
        endpoint: &str,
        rows: u32,
        elapsed: Duration,
        result: Result<embedding_pull::PulledEmbedding, PullError>,
    ) -> Result<ExternalEmbedding, &'static str> {
        let hidden = u64::from(self.hidden);
        let (outcome, reason) = match result {
            Ok(p) if pull_shape_matches(&p, rows, hidden) => {
                self.record(endpoint, true);
                record_media_encoder_pull_time(elapsed.as_secs_f64() * 1000.0, p.transport_label());
                let device = p.device.map(|d| {
                    engine_core::device_rows::DeviceRows::new(d.offset, d.len, d.keepalive())
                });
                return Ok(ExternalEmbedding {
                    rows,
                    bytes: p.bytes,
                    device,
                });
            }
            Ok(p) => {
                warn!(
                    %endpoint,
                    rows = p.rows,
                    hidden = p.hidden,
                    expected_rows = rows,
                    expected_hidden = hidden,
                    "encoder returned rows of the wrong shape; encoding locally"
                );
                self.record(endpoint, false);
                (EncoderPullOutcome::BadShape, "shape")
            }
            Err(err) => {
                warn!(%endpoint, %err, "embedding pull failed");
                let (outcome, reason) = match err {
                    PullError::Timeout | PullError::Status(embedding_pull::status::TIMEOUT) => {
                        (EncoderPullOutcome::Timeout, "timeout")
                    }
                    PullError::Io(_) | PullError::Protocol => (EncoderPullOutcome::Io, "io"),
                    PullError::Incompatible => (EncoderPullOutcome::Incompatible, "incompatible"),
                    PullError::Status(embedding_pull::status::UNKNOWN) => {
                        (EncoderPullOutcome::Refused, "unknown")
                    }
                    PullError::Status(embedding_pull::status::FAILED) => {
                        (EncoderPullOutcome::Refused, "failed")
                    }
                    PullError::Status(_) => (EncoderPullOutcome::Refused, "refused"),
                    PullError::BadMeta(_) => (EncoderPullOutcome::BadShape, "shape"),
                };
                // An unknown key is the encoder working as designed (an
                // eviction or a rejected ensure), not a sick encoder.
                self.record(endpoint, outcome == EncoderPullOutcome::Refused);
                (outcome, reason)
            }
        };
        record_media_encoder_pull(outcome);
        Err(reason)
    }
}

fn pull_shape_matches(pulled: &embedding_pull::PulledEmbedding, rows: u32, hidden: u64) -> bool {
    pulled.rows == u64::from(rows) && pulled.hidden == hidden
}

/// Counts the pulls a request still has in flight, so a request that goes
/// away mid-pull is recorded as `cancelled` rather than vanishing.
struct InFlightPulls(usize);

impl Drop for InFlightPulls {
    fn drop(&mut self) {
        for _ in 0..self.0 {
            record_media_encoder_pull(EncoderPullOutcome::Cancelled);
        }
    }
}

impl MediaPreprocessor {
    /// Builds the preprocessor for one served model from its image and video
    /// pipelines, the [`multimodal`] profile they lay items out under, and
    /// the model's [`MultimodalTokens`].
    #[must_use]
    pub fn new(
        profile: &'static Profile,
        tokens: MultimodalTokens,
        image: Arc<dyn ImageItemPreprocessor>,
        video: Option<Arc<dyn VideoItemPreprocessor>>,
    ) -> Self {
        let pool = build_media_pool();
        let workers = pool.as_ref().map_or(
            DEFAULT_MEDIA_THREADS,
            rayon::ThreadPool::current_num_threads,
        );
        let queue_depth = std::env::var("MACH_ENGINE_MEDIA_QUEUE_DEPTH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|n| *n > 0);
        tracing::info!(workers, ?queue_depth, "media preprocess pool configured");
        // This is the first metric mach emits at CONSTRUCTION rather than on
        // a request, so it is where the process-global instrument set binds
        // to whatever meter provider exists. `global::meter` does not pick up
        // a provider installed later and `install_meter_provider` never
        // reinstalls, so a boot that builds the pool first would serve and
        // scrape normally while exporting an empty registry -- no error, no
        // log. Not compiled for this crate's own unit tests: two of them
        // deliberately build a preprocessor with no provider, because what
        // they assert is ingest behaviour.
        #[cfg(not(test))]
        debug_assert!(
            engine_telemetry::prometheus::installed_registry().is_some(),
            "install the meter provider before building the media pool: the \
             pool-size gauge binds the process-global instruments here"
        );
        // The fallback has no dedicated pool whose saturation we can measure.
        record_media_pool_threads(if pool.is_some() { workers as u64 } else { 0 });
        Self {
            pool,
            image,
            video,
            profile,
            tokens,
            inflight: Arc::new(Semaphore::new(workers * MEDIA_QUEUE_FACTOR)),
            queue_depth,
            admitted: Arc::new(AtomicUsize::new(0)),
            pulls: None,
        }
    }

    /// Builds a bare vision MEF's preprocessor: the registry's
    /// [`VisionFamily`] selects the Rust pipeline, whose pixel parameters
    /// come from the checkpoint's config file and whose sizing math comes
    /// from `profile`.
    ///
    /// Two file conventions exist, with different schemas (defaults disagree
    /// where it matters — see `vision_preprocess::config`). The Gemma-4
    /// family prefers `<weights_dir>/processor_config.json` (MAX convention),
    /// falling back to `<weights_dir>/preprocessor_config.json` (Hugging Face
    /// convention) — preferring the MAX file keeps a checkpoint that ships
    /// both parsing exactly as before. The Qwen3.5 family reads ONLY the HF
    /// file (its checkpoints ship no MAX-style file, and parsing a stray one
    /// under the gemma schema would silently skip normalization) plus
    /// `config.json`'s `vision_config` for the position-embedding grid. The
    /// MiniMax-M3 family reads no file: its pixel constants are MAX's.
    ///
    /// # Errors
    ///
    /// Returns [`PreprocessError::Config`] when the family's config file is
    /// missing or cannot be read/parsed under its schema.
    pub fn for_family(
        weights_dir: &Path,
        profile: &'static Profile,
        tokens: MultimodalTokens,
        family: VisionFamily,
    ) -> Result<Self, PreprocessError> {
        let hf_preprocessor = weights_dir.join("preprocessor_config.json");
        let (image, video): (
            Arc<dyn ImageItemPreprocessor>,
            Option<Arc<dyn VideoItemPreprocessor>>,
        ) = match family {
            VisionFamily::Gemma4 => {
                let cfg = gemma4_preprocess_config(weights_dir)?;
                // A profile without a video config simply serves no video;
                // the absence is explicit on the profile, not a name lookup.
                let video = Preprocessor::new_video(profile, cfg.clone())
                    .map(|video| Arc::new(video) as Arc<dyn VideoItemPreprocessor>);
                (Arc::new(Preprocessor::new(profile, cfg)), video)
            }
            VisionFamily::Qwen3_5 => {
                let cfg = PreprocessConfig::from_hf_preprocessor_json(&hf_preprocessor)?;
                let temporal_patch_size =
                    read_json_u32(&hf_preprocessor, &["temporal_patch_size"])?;
                let num_position_embeddings = read_json_u32(
                    &weights_dir.join("config.json"),
                    &["vision_config", "num_position_embeddings"],
                )?;
                let merge_size = cfg.pooling_kernel_size;
                let preproc = QwenPreprocessor::new(
                    profile,
                    cfg.clone(),
                    num_position_embeddings,
                    temporal_patch_size,
                )?;
                // The video config's pixel knobs are the same as the image
                // ones for this family -- `video_preprocessor_config.json`
                // differs from `preprocessor_config.json` only in `size`,
                // which lives on the registry's video config, not here. So the
                // same `PreprocessConfig` binds both; `new_video` re-validates
                // its geometry against the video tower.
                //
                // `None` when the profile declares no per-clip video config,
                // which keeps a video request a typed rejection rather than a
                // panic.
                let clip = QwenPreprocessor::new_video(
                    profile,
                    cfg,
                    num_position_embeddings,
                    temporal_patch_size,
                )
                .inspect_err(|error| tracing::error!(%error, "video pipeline unavailable"))
                .ok()
                .map(|p| {
                    Arc::new(QwenClipPreprocessor::new(p, merge_size))
                        as Arc<dyn VideoItemPreprocessor>
                });
                (
                    Arc::new(QwenImagePreprocessor::new(preproc, merge_size)),
                    clip,
                )
            }
            // MAX hardcodes M3's pixel constants and both shipped processor
            // configs disagree with them, so no file is read; boot checks the
            // checkpoint's `vision_config` against the same constants.
            VisionFamily::MiniMaxM3 => {
                let preproc = Arc::new(MiniMaxM3Preprocessor::new(profile)?);
                (Arc::clone(&preproc) as _, Some(preproc))
            }
        };
        Ok(Self::new(profile, tokens, image, video))
    }

    /// Builds from an already-constructed [`Preprocessor`] (tests, callers
    /// that resolve config/profile themselves).
    #[must_use]
    pub fn from_parts(preproc: Preprocessor, tokens: MultimodalTokens) -> Self {
        Self::from_parts_with_video(preproc, None, tokens)
    }

    /// As [`Self::from_parts`], plus the video-profile preprocessor used for a
    /// clip's frames.
    #[must_use]
    pub fn from_parts_with_video(
        preproc: Preprocessor,
        video_preproc: Option<Preprocessor>,
        tokens: MultimodalTokens,
    ) -> Self {
        let profile = preproc.profile();
        Self::new(
            profile,
            tokens,
            Arc::new(preproc),
            video_preproc.map(|video| Arc::new(video) as _),
        )
    }

    /// Lets items that name a disaggregated encoder pull their rows from it
    /// instead of encoding locally. Pulled rows must have `hidden` columns and
    /// come from an encoder reporting `compat`; at most `concurrency` pulls run
    /// at once across all requests, each striped over up to `stripes` pooled
    /// connections. With the `rdma` feature, `rdma_landing_bytes > 0` and
    /// [`Self::with_encoder_handles`] on, items' media handles are READ over
    /// NIXL into that much registered landing memory; otherwise every pull
    /// goes over TCP.
    #[must_use]
    pub fn with_encoder_pulls(
        mut self,
        hidden: u32,
        timeout: Duration,
        compat: [u8; 32],
        concurrency: usize,
        stripes: usize,
        rdma_landing_bytes: usize,
    ) -> Self {
        let puller = encoder_puller(stripes, rdma_landing_bytes);
        self.pulls = (hidden > 0 && !timeout.is_zero() && concurrency > 0).then(|| EncoderPulls {
            hidden,
            timeout,
            compat,
            slots: Arc::new(Semaphore::new(concurrency)),
            slot_count: concurrency,
            video_concurrency: (concurrency / 2).max(1),
            breakers: Mutex::new(HashMap::new()),
            // Every pull slot striped at once is the most this engine ever
            // needs open to one encoder; the cap keeps idle ones inside it.
            puller: Arc::new(
                puller.max_connections_per_endpoint(concurrency.saturating_mul(stripes)),
            ),
            handles: false,
            mode: PullMode::Preferred,
            #[cfg(feature = "rdma")]
            device_landing: std::sync::Once::new(),
        });
        self
    }

    /// Reads the rows of items that carry an encoder's media handle through
    /// the engine's transport before pulling them by endpoint. Off by
    /// default; needs encoder pulls and, to read anything, the `rdma`
    /// feature and an attached transport.
    #[must_use]
    pub fn with_encoder_handles(mut self, on: bool) -> Self {
        if let Some(pulls) = &mut self.pulls {
            pulls.handles = on;
            // Without handles nothing is READ, so the landing memory goes.
            #[cfg(feature = "rdma")]
            if !on && let Some(puller) = Arc::get_mut(&mut pulls.puller) {
                puller.drop_rdma();
            }
        }
        self
    }

    /// Sets whether an image that cannot be pulled is encoded here or
    /// refused. Needs encoder pulls: an engine that pulls nothing encodes
    /// every image.
    #[must_use]
    pub fn with_pull_mode(mut self, mode: PullMode) -> Self {
        if let Some(pulls) = &mut self.pulls {
            pulls.mode = mode;
        }
        self
    }

    /// Whether every image is pulled and one that cannot be is refused.
    fn pulls_required(&self) -> bool {
        self.pulls
            .as_ref()
            .is_some_and(|pulls| pulls.mode == PullMode::Required)
    }

    /// The transport backend items' media handles are read through, for
    /// `GetModelInfo`'s `encoder_import`; `None` unless handles are on and a
    /// transport is attached.
    #[must_use]
    pub fn encoder_import(&self) -> Option<String> {
        let pulls = self.pulls.as_ref().filter(|pulls| pulls.handles)?;
        #[cfg(feature = "rdma")]
        return pulls.puller.rdma().and_then(|rdma| rdma.encoder_import());
        #[cfg(not(feature = "rdma"))]
        {
            let _ = pulls;
            None
        }
    }

    /// Whether encoder pulls wait on [`Self::attach_media_transport`] to READ.
    #[cfg(feature = "rdma")]
    #[must_use]
    pub fn wants_media_transport(&self) -> bool {
        self.pulls
            .as_ref()
            .is_some_and(|p| p.handles && p.puller.rdma().is_some())
    }

    /// Hands encoder pulls the engine's transport, the one P/D imports read
    /// through, so READs from encoders add no agents or post workers of their
    /// own. Until it is attached, pulls go over TCP. Pair it with
    /// [`Self::detach_media_transport`] before the engine shuts down.
    ///
    /// # Errors
    ///
    /// Returns why the transport could not take the pulls' landing memory, or
    /// that pulls have no RDMA puller.
    #[cfg(feature = "rdma")]
    pub fn attach_media_transport(
        &self,
        transport: Arc<dyn embedding_pull::rdma::KvTransport>,
    ) -> Result<(), String> {
        let rdma = self
            .pulls
            .as_ref()
            .and_then(|p| p.puller.rdma())
            .ok_or("encoder pulls have no RDMA puller")?;
        rdma.attach_transport(transport)
    }

    /// Lets encoder pulls go of the engine's transport, which the engine must
    /// be able to drop with its fabric while its device is still up, waiting
    /// a moment for READs still running or pending; later pulls go over TCP.
    #[cfg(feature = "rdma")]
    pub async fn detach_media_transport(&self) {
        // As long as the engine itself waits for its KV tier to drain.
        const WAIT: Duration = Duration::from_secs(2);
        if let Some(rdma) = self.pulls.as_ref().and_then(|p| p.puller.rdma()) {
            rdma.detach_transport(WAIT).await;
        }
    }

    /// Pulls the rows of every image item whose `encoders[i]` names a
    /// disaggregated encoder, concurrently and off the preprocess pool. Slot
    /// `i` stays `None`, and the item encodes locally, when pulls are off, the
    /// item is not pullable, its encoder's breaker is open, no pull slot is
    /// free, or the pull fails in any way. A local cache hit fills the slot
    /// without a pull. Pulled rows never enter the cache: the encoder holds
    /// them, and only rows this engine encoded itself are shared there.
    #[cfg(test)]
    async fn pull_external(
        &self,
        media: &[MediaInput],
        encoders: &[Option<EncoderSource>],
        cache: Option<&Arc<Mutex<VisionEmbeddingCache>>>,
    ) -> Vec<Option<ExternalEmbedding>> {
        self.pull_items(media, encoders, cache, PullMode::Preferred)
            .await
            .into_iter()
            .map(|pulled| pulled.ok().flatten())
            .collect()
    }

    /// A `Preferred` engine's pulls: the rows of each image that names an
    /// encoder, `None` for an image that came with its bytes and
    /// encodes locally instead. An image sent without its bytes that cannot be
    /// pulled has no pixels to fall back to, so it is refused as unpulled and
    /// the router makes it ready again at the encoder and resends it bare.
    async fn pull_preferred(
        &self,
        media: &[MediaInput],
        encoders: &[Option<EncoderSource>],
        cache: Option<&Arc<Mutex<VisionEmbeddingCache>>>,
    ) -> Result<Vec<Option<ExternalEmbedding>>, MediaPrepareError> {
        let pulled = self
            .pull_items(media, encoders, cache, PullMode::Preferred)
            .await;
        let refused = unpulled_where(media, &pulled, MediaInput::is_pulled_only);
        if !refused.is_empty() {
            return Err(MediaPrepareError::Unpulled(refused));
        }
        Ok(pulled.into_iter().map(|p| p.ok().flatten()).collect())
    }

    /// Pulls the rows of every image item whose `encoders[i]` names a
    /// disaggregated encoder, concurrently and off the preprocess pool, with
    /// why each item was not pulled:
    /// `Ok(None)` for an item not tried, `Err(reason)` for one that was, or
    /// that `Required` mode needed and lacked an endpoint. An item that cannot
    /// encode locally, in `Required` mode or sent without its bytes, waits
    /// for a free pull slot until [`EncoderPulls::wait_deadline`] rather than
    /// giving the item up.
    #[allow(
        clippy::too_many_lines,
        reason = "keeps slot waits, deduplication and settlement together"
    )]
    async fn pull_items(
        &self,
        media: &[MediaInput],
        encoders: &[Option<EncoderSource>],
        cache: Option<&Arc<Mutex<VisionEmbeddingCache>>>,
        mode: PullMode,
    ) -> Vec<Result<Option<ExternalEmbedding>, &'static str>> {
        let required = mode == PullMode::Required;
        let mut out = untried(media, required);
        let Some(pulls) = &self.pulls else {
            return out;
        };
        let hidden = u64::from(pulls.hidden);
        #[cfg(feature = "rdma")]
        pulls.attach_device_landing();
        let bare = bare_keys(media);
        let deadline = pulls.wait_deadline(waiting_pulls(media, encoders, required, &bare));
        // Items sharing a key pull once; the rest copy the first's result.
        let mut by_key: HashMap<i64, Vec<usize>> = HashMap::new();
        let mut tasks = JoinSet::new();
        for (index, item) in media.iter().enumerate() {
            let Some(EncoderSource { endpoint, handle }) =
                encoders.get(index).and_then(Option::as_ref)
            else {
                continue;
            };
            let Some(rows) = self.pullable_rows(item) else {
                // A video's parts are pulled and counted by `pull_videos`.
                if item.encoder_parts.is_empty() {
                    record_media_encoder_pull(EncoderPullOutcome::Skipped);
                }
                // Ingest refuses a count its header contradicts.
                if item.modality == MediaModality::Image {
                    out[index] = Ok(None);
                }
                continue;
            };
            if let Some(group) = by_key.get_mut(&item.content_key) {
                record_media_encoder_pull(EncoderPullOutcome::Deduped);
                group.push(index);
                continue;
            }
            by_key.insert(item.content_key, vec![index]);
            if let Some(bytes) = cached_rows(cache, item.content_key, rows) {
                record_media_encoder_pull(EncoderPullOutcome::LocalHit);
                out[index] = Ok(Some(ExternalEmbedding {
                    rows,
                    bytes,
                    device: None,
                }));
                continue;
            }
            if pulls.breaker_open(endpoint) {
                record_media_encoder_pull(EncoderPullOutcome::BreakerOpen);
                out[index] = Err("breaker");
                continue;
            }
            let wait = required || bare.contains(&item.content_key);
            let slot = match pulls.slot(wait, deadline).await {
                Ok(slot) => slot,
                Err(reason) => {
                    out[index] = Err(reason);
                    continue;
                }
            };
            // Bounded by the header-derived layout, never the wire count
            // alone, so a lying peer cannot size this allocation.
            let max_bytes = u64::from(rows).saturating_mul(hidden).saturating_mul(2);
            let endpoint = endpoint.clone();
            let key = item.content_key;
            let compat = pulls.compat;
            let pull_deadline = tokio::time::Instant::now() + pulls.timeout;
            let puller = Arc::clone(&pulls.puller);
            let handle = handle.clone().filter(|_| pulls.handles);
            tasks.spawn(async move {
                let _slot = slot;
                let started = Instant::now();
                let result = pull_one(
                    &puller,
                    handle,
                    &endpoint,
                    key,
                    compat,
                    rows,
                    hidden,
                    max_bytes,
                    pull_deadline,
                )
                .await;
                (index, rows, endpoint, started.elapsed(), result)
            });
        }
        let mut in_flight = InFlightPulls(tasks.len());
        while let Some(joined) = tasks.join_next().await {
            in_flight.0 -= 1;
            let Ok((index, rows, endpoint, elapsed, result)) = joined else {
                warn!("embedding pull task failed");
                record_media_encoder_pull(EncoderPullOutcome::Io);
                continue;
            };
            out[index] = pulls.settle(&endpoint, rows, elapsed, result).map(Some);
        }
        for group in by_key.values() {
            let first = group[0];
            for &dup in &group[1..] {
                let shared = out[first].clone();
                out[dup] = shared;
            }
        }
        out
    }

    /// The rows an item's pulled embedding must have, under its layout hint,
    /// or `None` when the item cannot be pulled: a video, or an image whose
    /// declared count disagrees with its header, which ingest is about to
    /// reject anyway. A header read only: the key check is ingest's, on the
    /// pool, not here on the async worker.
    fn pullable_rows(&self, item: &MediaInput) -> Option<u32> {
        if item.modality != MediaModality::Image {
            return None;
        }
        let (width, height) = item.image_dimensions().ok()?;
        let rows = self
            .profile
            .image_layout(width, height, item.layout_hint.max_long_side_pixel())
            .ok()?
            .token_count;
        (rows == item.declared_token_count && rows > 0).then_some(rows)
    }

    /// How this engine uses the encoder endpoints a router names on media
    /// items, as `GetModelInfo` reports it.
    #[must_use]
    pub fn encoder_pulls(&self) -> engine_proto::EncoderPulls {
        match self.pulls.as_ref().map(|pulls| pulls.mode) {
            None => engine_proto::EncoderPulls::None,
            Some(PullMode::Preferred) => engine_proto::EncoderPulls::Preferred,
            Some(PullMode::Required) => engine_proto::EncoderPulls::Required,
        }
    }

    /// Whether this engine takes an image without its bytes beside an encoder
    /// endpoint, for `GetModelInfo`'s `accepts_pulled_images`: any engine with
    /// pulls on, required or preferred, which refuses such an image it cannot
    /// pull rather than encoding it.
    #[must_use]
    pub fn accepts_pulled_images(&self) -> bool {
        self.pulls.is_some()
    }

    /// Contract version for supported video pipelines with pulls enabled.
    #[must_use]
    pub fn pulled_video_contract(&self) -> u32 {
        if self.pulls.is_none() {
            return 0;
        }
        engine_core::video_contract(
            self.profile,
            self.video
                .as_ref()
                .map_or(VideoPipeline::None, |video| video.pipeline()),
        )
    }

    /// The bound video pipeline shared with the disaggregated encoder.
    #[must_use]
    pub fn video_preprocessor(&self) -> Option<Arc<dyn VideoItemPreprocessor>> {
        self.video.clone()
    }

    #[allow(
        clippy::too_many_lines,
        reason = "keeps request deduplication and settlement together"
    )]
    async fn pull_videos(
        &self,
        media: &mut [MediaInput],
        encoders: &[Option<EncoderSource>],
        cache: Option<&Arc<Mutex<VisionEmbeddingCache>>>,
    ) -> Result<(), MediaPrepareError> {
        // Video parts share image slots; one request leaves half for other media.
        let limit = Arc::new(Semaphore::new(
            self.pulls
                .as_ref()
                .map_or(1, |pulls| pulls.video_concurrency),
        ));
        let mut by_key: HashMap<i64, Vec<(usize, usize)>> = HashMap::new();
        let mut outcomes = HashMap::new();
        let mut clips = HashMap::new();
        let mut tasks = JoinSet::new();
        let mut refused = Vec::new();
        let started = tokio::time::Instant::now();
        let mut queued = 0usize;
        for (index, item) in media.iter().enumerate() {
            if item.modality != MediaModality::Video || !item.bytes.is_empty() {
                continue;
            }
            let parts = if self.pulled_video_contract() == 1 {
                engine_core::media_ingest::video_plan::pulled_parts(item, self.profile)
                    .ok_or("layout")
            } else {
                Err("video")
            };
            let endpoint = encoders
                .get(index)
                .and_then(Option::as_ref)
                .map(|encoder| &encoder.endpoint);
            let (parts, endpoint) = match (parts, endpoint) {
                (Err(reason), _) => {
                    refused.push((item.content_key, reason));
                    continue;
                }
                (_, None) => {
                    refused.push((item.content_key, "missing"));
                    continue;
                }
                (Ok(parts), Some(endpoint)) => (parts, endpoint),
            };
            let pulls = self.pulls.as_ref().expect("video contract requires pulls");
            #[cfg(feature = "rdma")]
            pulls.attach_device_landing();
            let failed = clips
                .entry(item.content_key)
                .or_insert_with(|| tokio::sync::watch::channel(false).0);
            for (part_index, (part, wire)) in parts.iter().zip(&item.encoder_parts).enumerate() {
                if *failed.borrow() {
                    break;
                }
                if let Some(group) = by_key.get_mut(&part.key) {
                    record_media_encoder_pull(EncoderPullOutcome::Deduped);
                    group.push((index, part_index));
                    continue;
                }
                by_key.insert(part.key, vec![(index, part_index)]);
                if let Some(bytes) = cached_rows(cache, part.key, part.rows) {
                    record_media_encoder_pull(EncoderPullOutcome::LocalHit);
                    outcomes.insert(
                        part.key,
                        Ok(ExternalEmbedding {
                            rows: part.rows,
                            bytes,
                            device: None,
                        }),
                    );
                    continue;
                }
                if pulls.breaker_open(endpoint) {
                    record_media_encoder_pull(EncoderPullOutcome::BreakerOpen);
                    outcomes.insert(part.key, Err("breaker"));
                    failed.send_replace(true);
                    break;
                }
                // As for images, the slot wait grows by a pull timeout per wave
                // of this request's parts over the slots it may hold.
                let deadline = pulls.wave_deadline(started, queued + 1, pulls.video_concurrency);
                queued += 1;
                let mut cancelled = failed.subscribe();
                let slots = async {
                    let request_slot =
                        tokio::time::timeout_at(deadline, Arc::clone(&limit).acquire_owned())
                            .await
                            .map_err(|_| "timeout")?
                            .map_err(|_| "timeout")?;
                    let slot = pulls.slot(true, deadline).await?;
                    Ok::<_, &'static str>((request_slot, slot))
                };
                let slots = tokio::select! {
                    biased;
                    _ = cancelled.wait_for(|failed| *failed) => {
                        outcomes.insert(part.key, Err("cancelled"));
                        break;
                    },
                    slots = slots => slots,
                };
                let (request_slot, slot) = match slots {
                    Ok(slots) => slots,
                    Err(reason) => {
                        outcomes.insert(part.key, Err(reason));
                        failed.send_replace(true);
                        break;
                    }
                };
                // A slot freed only as the deadline passed must not dial: the
                // pull could not finish, and the encoder would still serve it.
                if tokio::time::Instant::now() >= deadline {
                    record_media_encoder_pull(EncoderPullOutcome::Timeout);
                    outcomes.insert(part.key, Err("timeout"));
                    failed.send_replace(true);
                    break;
                }
                let hidden = u64::from(pulls.hidden);
                let handle = pulls
                    .handles
                    .then(|| wire.handle.clone())
                    .filter(|h| !h.is_empty());
                let puller = Arc::clone(&pulls.puller);
                let endpoint = endpoint.clone();
                let (key, rows, compat) = (part.key, part.rows, pulls.compat);
                let failed = failed.clone();
                let deadline = tokio::time::Instant::now() + pulls.timeout;
                tasks.spawn(async move {
                    let _request_slot = request_slot;
                    let _slot = slot;
                    let started = Instant::now();
                    // `pull_one` keeps the deadline itself, past it only to
                    // copy out a READ that landed in time; a second deadline
                    // here would discard that copy.
                    let pulling = pull_one(
                        &puller,
                        handle,
                        &endpoint,
                        key,
                        compat,
                        rows,
                        hidden,
                        u64::from(rows).saturating_mul(hidden).saturating_mul(2),
                        deadline,
                    );
                    let result = tokio::select! {
                        biased;
                        _ = cancelled.wait_for(|failed| *failed) => None,
                        result = pulling => {
                            if result.as_ref().ok().is_none_or(|p| {
                                !pull_shape_matches(p, rows, hidden)
                            }) {
                                // Only the first failed part charges the endpoint breaker.
                                if !failed.send_if_modified(|failed| {
                                    if *failed {
                                        return false;
                                    }
                                    *failed = true;
                                    true
                                }) {
                                    return (key, rows, endpoint, started.elapsed(), None);
                                }
                            }
                            Some(result)
                        }
                    };
                    (key, rows, endpoint, started.elapsed(), result)
                });
            }
        }
        let mut in_flight = InFlightPulls(tasks.len());
        while let Some(joined) = tasks.join_next().await {
            in_flight.0 -= 1;
            let Ok((key, rows, endpoint, elapsed, result)) = joined else {
                warn!("video embedding pull task failed");
                record_media_encoder_pull(EncoderPullOutcome::Io);
                continue;
            };
            let pulls = self.pulls.as_ref().expect("video contract requires pulls");
            let outcome = if let Some(result) = result {
                pulls.settle(&endpoint, rows, elapsed, result)
            } else {
                record_media_encoder_pull(EncoderPullOutcome::Cancelled);
                Err("cancelled")
            };
            outcomes.insert(key, outcome);
        }
        for (key, group) in by_key {
            let outcome = outcomes.remove(&key).unwrap_or(Err("io"));
            let source = group.first().map(|(index, _)| *index);
            for (index, part_index) in group {
                match &outcome {
                    Ok(embedding) => {
                        media[index].encoder_parts[part_index].embedding = Some(embedding.clone());
                    }
                    Err("cancelled") => {
                        if Some(index) != source {
                            refused.push((media[index].content_key, "io"));
                        }
                    }
                    Err(reason) => refused.push((media[index].content_key, *reason)),
                }
            }
        }
        refused.sort_unstable();
        refused.dedup();
        if refused.is_empty() {
            Ok(())
        } else {
            Err(MediaPrepareError::Unpulled(refused))
        }
    }

    /// The vision compat digest pulled rows must carry, when this engine pulls.
    #[must_use]
    pub fn vision_compat_digest(&self) -> Option<[u8; 32]> {
        self.pulls.as_ref().map(|pulls| pulls.compat)
    }

    /// The image pipeline ingest runs, shared so a disaggregated encoder lays
    /// images out and patchifies them exactly as this engine would.
    #[must_use]
    pub fn image_preprocessor(&self) -> Arc<dyn ImageItemPreprocessor> {
        Arc::clone(&self.image)
    }

    /// The largest placeholder run a single media item can produce under the
    /// bound model's profile (`Profile::max_item_rows`), or `None` when the
    /// profile has no static per-item ceiling. Sizes the engine's
    /// inject-buffer capacity bound at boot.
    #[must_use]
    pub fn max_item_rows(&self) -> Option<u32> {
        self.profile.max_item_rows()
    }

    /// The layout profile items are laid out under, which a caller that
    /// splices the prompt itself lays its items out by.
    #[must_use]
    pub fn profile(&self) -> &'static Profile {
        self.profile
    }

    /// How many images and videos one request may carry under the bound
    /// model's profile (`Profile::media_count_caps`).
    #[must_use]
    pub fn media_count_caps(&self) -> multimodal::MediaCountCaps {
        self.profile.media_count_caps()
    }

    /// The image the engine's vision warmup fills a prefill step with: the
    /// still image of the most embedding rows the served profile lays out,
    /// and of those the most patches, preprocessed by this engine's own image
    /// pipeline from a blank PNG of that size. Not bounded by the inject
    /// capacity: an item longer than a prefill chunk is admitted and spans
    /// chunks, and the step that first reaches it encodes it whole. `None`
    /// when the profile lays out no image.
    ///
    /// # Errors
    /// Any [`PreprocessError`] from encoding or preprocessing the image.
    pub fn warmup_image(&self) -> Result<Option<engine_core::RequestImage>, PreprocessError> {
        let Some(largest) = largest_image_layout(self.profile, usize::MAX) else {
            return Ok(None);
        };
        info!(
            width = largest.width,
            height = largest.height,
            rows = largest.rows,
            patches = largest.patches,
            "vision warmup image laid out"
        );
        let bytes = vision_preprocess::blank_png(largest.width, largest.height)?;
        let item = self.image.prepare_image(&bytes, largest.hint)?;
        let num_tokens = u32::try_from(item.num_soft_tokens)
            .map_err(|_| PreprocessError::Layout("image rows overflow u32".to_owned()))?;
        let (h, w) = item.merged_grid;
        Ok(Some(engine_core::RequestImage {
            // No request carries it; the warmup clears what it cached.
            content_key: 0,
            image_token_indices: std::iter::empty().collect(),
            num_tokens,
            source: item.source,
            grid: engine_core::request::MediaGrid::Image { h, w },
            positions: item.positions.map(|run| Arc::from([run])),
        }))
    }

    /// The clip the engine's vision warmup encodes, for a family that lays a
    /// clip out as ONE item ([`VideoPipeline::PerClip`], `qwen3_5`): the clip
    /// of the most embedding rows its video config lays out (which can pass
    /// the largest image's), preprocessed by this engine's own clip pipeline
    /// from blank frames. `None` for a family that serves no video, and for
    /// one whose video items are frames (gemma4) or segments (MiniMax-M3):
    /// those are bounded by the same per-item ceiling as an image, which the
    /// image warmup already measures.
    ///
    /// # Errors
    /// Any [`PreprocessError`] from preprocessing the clip, including a clip
    /// pipeline that cannot build one from frames.
    pub fn warmup_clip(&self) -> Result<Option<engine_core::RequestImage>, PreprocessError> {
        let (Some(video), Some(config)) = (self.video.as_ref(), self.profile.video()) else {
            return Ok(None);
        };
        let VideoPipeline::PerClip(clips) = video.pipeline() else {
            return Ok(None);
        };
        let Some(largest) = largest_clip_layout(&config) else {
            return Ok(None);
        };
        let clip = clips.prepare_blank_clip(largest.frames, largest.width, largest.height)?;
        let num_tokens = u32::try_from(clip.num_soft_tokens)
            .map_err(|_| PreprocessError::Layout("clip rows overflow u32".to_owned()))?;
        let (h, w) = clip.merged_grid;
        Ok(Some(engine_core::RequestImage {
            content_key: 0,
            image_token_indices: std::iter::empty().collect(),
            num_tokens,
            source: clip.source,
            grid: engine_core::request::MediaGrid::VideoClip {
                t: clip.grid_t,
                h,
                w,
            },
            positions: clip.positions,
        }))
    }
}

/// One candidate for the vision warmup's clip: its frame count and frame
/// size, and the rows the whole clip expands to.
#[derive(Debug, Clone, Copy)]
struct WarmupClip {
    frames: u32,
    width: u32,
    height: u32,
    rows: u32,
}

/// Most frames [`largest_clip_layout`] tries. A per-clip budget spans the
/// whole clip, so more frames only shrink each one; the ceiling is reached
/// within the first temporal patches (one frame pads to a full one).
const WARMUP_CLIP_MAX_FRAMES: u32 = 4;

/// The clip of the most rows a per-clip video `config` lays out: up to
/// [`WARMUP_CLIP_MAX_FRAMES`] frames of every size in whole resize factors up
/// to the source pixel cap. Ties go to the fewest frames, the cheapest to
/// build.
fn largest_clip_layout(config: &multimodal::VisionConfig) -> Option<WarmupClip> {
    let factor = (config.patch_size * config.merge_size).max(1);
    let max_side = u32::try_from(vision_preprocess::MAX_IMAGE_PIXELS.isqrt()).unwrap_or(u32::MAX);
    let mut best: Option<WarmupClip> = None;
    for frames in 1..=WARMUP_CLIP_MAX_FRAMES {
        for width in (factor..=max_side).step_by(factor as usize) {
            for height in (factor..=max_side).step_by(factor as usize) {
                let Ok(layout) = config.clip_layout(frames, width, height) else {
                    continue;
                };
                if best.is_none_or(|b| layout.token_count > b.rows) {
                    best = Some(WarmupClip {
                        frames,
                        width,
                        height,
                        rows: layout.token_count,
                    });
                }
            }
        }
    }
    best.filter(|b| b.rows > 0)
}

/// One candidate for the vision warmup's image: its pixel size, the layout
/// hint it is laid out under, and the rows and patches it expands to.
#[derive(Debug, Clone, Copy)]
struct WarmupLayout {
    width: u32,
    height: u32,
    hint: multimodal::minimax_m3::LayoutHint,
    rows: u32,
    patches: u64,
}

/// The still image of the most rows, at most `max_rows`, that `profile` lays
/// out, and of those the most patches, since the encoder's activations grow
/// with its patches: every size in whole resize factors up to the square of
/// the source pixel cap's side, and the widest strip at a span cap
/// (DeepSeek-V4.1), which lies past that square. Each size is tried with no
/// hint and with its own long side as the hint where the wire accepts it
/// (only a hinted profile, MiniMax-M3, reads it; its largest tier is past
/// the default). Ties go to the first found, so an unhinted layout wins over
/// an equal hinted one.
fn largest_image_layout(profile: &Profile, max_rows: usize) -> Option<WarmupLayout> {
    use multimodal::minimax_m3::LayoutHint;
    let vision = profile.vision();
    let factor = (vision.patch_size * vision.merge_size).max(1);
    let max_side = u32::try_from(vision_preprocess::MAX_IMAGE_PIXELS.isqrt()).unwrap_or(u32::MAX);
    let sides = (factor..=max_side).step_by(factor as usize);
    let squares = sides
        .clone()
        .flat_map(|width| sides.clone().map(move |height| (width, height)));
    let mut best: Option<WarmupLayout> = None;
    for (width, height) in squares.chain(vision.span_cap_strip()) {
        let long = width.max(height);
        let hinted = LayoutHint {
            max_long_side: Some(long),
            fps: None,
        };
        // A hint the wire would refuse (a long side out of range) is no
        // item a request can bring.
        let hints = [LayoutHint::NONE, hinted];
        for hint in hints
            .into_iter()
            .filter(|h| h.validate(multimodal::minimax_m3::MediaKind::Image).is_ok())
        {
            let Ok(layout) = profile.image_layout(width, height, hint.max_long_side_pixel()) else {
                continue;
            };
            let fits = usize::try_from(layout.token_count).is_ok_and(|r| r <= max_rows);
            let patches =
                u64::from(layout.grid_t) * u64::from(layout.grid_h) * u64::from(layout.grid_w);
            if fits && best.is_none_or(|b| (layout.token_count, patches) > (b.rows, b.patches)) {
                best = Some(WarmupLayout {
                    width,
                    height,
                    hint,
                    rows: layout.token_count,
                    patches,
                });
            }
        }
    }
    best.filter(|b| b.rows > 0)
}

impl MediaPreprocessor {
    /// Prepares one request on the pool without blocking the async runtime.
    /// `cache` shares the executor cache for lookup before pixel preprocessing.
    ///
    /// # Errors
    ///
    /// [`MediaPrepareError::Ingest`] for any media rejection (see
    /// [`MediaIngestError`]); [`MediaPrepareError::Overloaded`] when the
    /// optional admission limit is reached (before any decode work);
    /// [`MediaPrepareError::WorkerLost`] if the worker disappeared before
    /// answering.
    ///
    /// `modality` tags the pool's queue and job timers so their sum is
    /// comparable with `max.request.prefill_wait` at the same modality; on
    /// a deployment serving both images and video the aggregate cannot
    /// answer which one is slow.
    ///
    /// Items whose `encoders[i]` names a disaggregated encoder first get
    /// their rows from it (reading its media handle, when handles are on,
    /// before pulling from its endpoint), so they skip preprocessing and the
    /// local tower. The pulls hold their own slots, never the decode permits.
    /// The optional shed limit includes these pulls.
    pub async fn prepare(
        &self,
        prompt: &[i64],
        mut media: Vec<MediaInput>,
        modality: RequestModality,
        cache: Option<Arc<Mutex<VisionEmbeddingCache>>>,
        encoders: &[Option<EncoderSource>],
    ) -> Result<PreparedMedia, MediaPrepareError> {
        self.admitted
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                if self.queue_depth.is_some_and(|limit| count >= limit) {
                    None
                } else {
                    count.checked_add(1)
                }
            })
            .map_err(|_| MediaPrepareError::Overloaded)?;
        let admission = MediaAdmission(Arc::clone(&self.admitted));
        self.pull_videos(&mut media, encoders, cache.as_ref())
            .await?;
        let required = self.pulls_required();
        let external = if required {
            let pulled = self
                .pull_items(&media, encoders, cache.as_ref(), PullMode::Required)
                .await;
            let unpulled = unpulled(&media, &pulled);
            if !unpulled.is_empty() {
                return Err(MediaPrepareError::Unpulled(unpulled));
            }
            pulled.into_iter().map(|p| p.ok().flatten()).collect()
        } else if encoders.iter().any(Option::is_some) {
            self.pull_preferred(&media, encoders, cache.as_ref())
                .await?
        } else {
            Vec::new()
        };
        // Bytes are already received; wait here to keep the rayon backlog bounded.
        // Cancellation drops admission without submitting a job or holding a permit.
        let queued_at = Instant::now();
        let permit = Arc::clone(&self.inflight)
            .acquire_owned()
            .await
            .map_err(|_| MediaPrepareError::WorkerLost)?;
        let prompt = prompt.to_vec();
        let image = self.image_preprocessor();
        let video = self.video.clone();
        let tokens = self.tokens;
        let profile = self.profile;
        let work = move || {
            // The permit rides the job: the queue slot frees when the decode
            // finishes (or the job is skipped), not when the caller stops
            // waiting.
            let _permit = permit;
            let _admission = admission;
            // A drop guard rather than a call after the work: a decoder can
            // panic on adversarial bytes (which is why the `catch_unwind`
            // below exists), and those are among the most expensive jobs the
            // pool runs. Recording on unwind too keeps this timer's
            // population the same as the per-item timers'.
            let _timer = PreprocessTimer::start(modality);
            prepare_request_media_with_external(
                &prompt,
                &media,
                image.as_ref(),
                video
                    .as_deref()
                    .map_or(VideoPipeline::None, VideoItemPreprocessor::pipeline),
                &tokens,
                profile,
                cache.as_deref(),
                &external,
            )
        };
        let result = match &self.pool {
            Some(pool) => {
                let (tx, rx) = oneshot::channel();
                pool.spawn(move || {
                    // The guard wraps the WHOLE body, not just `work`: a
                    // panicking `spawn` job ABORTS the process under rayon's
                    // default handler, so nothing inside here may reach it —
                    // including the telemetry calls, which have no business
                    // being able to take the server down. Catching turns any
                    // residual panic (decoder bugs on adversarial bytes) into
                    // a dropped `tx` and so WorkerLost — an INTERNAL for one
                    // request, like the spawn_blocking arm, where tokio
                    // catches the panic as a JoinError.
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                        // Read before the disconnect check below, so the
                        // longest wait the pool ever serves - the one whose
                        // client gave up - is counted rather than dropped.
                        record_media_queue_wait(
                            queued_at.elapsed().as_secs_f64() * 1000.0,
                            modality,
                        );
                        // The client may have gone away while this job
                        // queued; skip the (potentially expensive) decode
                        // entirely then. (`work` is dropped unrun, releasing
                        // its permit.)
                        if tx.is_closed() {
                            record_media_queue_abandoned();
                            return;
                        }
                        // The receiver may have been dropped (client gone);
                        // the send failure is then irrelevant.
                        let _ = tx.send(work());
                    }));
                });
                rx.await.map_err(|_| MediaPrepareError::WorkerLost)?
            }
            None => tokio::task::spawn_blocking(work)
                .await
                .map_err(|_| MediaPrepareError::WorkerLost)?,
        };
        let prepared = result.map_err(ingest_failure)?;
        if required {
            // Rows ingest could not use leave an image for the tower, which
            // this engine never runs.
            let unusable: Vec<(i64, &'static str)> = prepared
                .images
                .iter()
                .filter(|image| image.source.needs_encoder())
                .map(|image| (image.content_key, "unusable"))
                .collect();
            if !unusable.is_empty() {
                return Err(MediaPrepareError::Unpulled(unusable));
            }
        }
        Ok(prepared)
    }
}

/// `err` as the request's failure, counted. Rows missing for an image sent
/// without its bytes refuse it like a failed pull, which the router retries.
fn ingest_failure(err: MediaIngestError) -> MediaPrepareError {
    if let MediaIngestError::RowsUnavailable { content_key, .. } = err {
        return MediaPrepareError::Unpulled(vec![(content_key, "unusable")]);
    }
    if let Some(reason) = err.metric_reason() {
        record_media_ingest_error(reason);
    }
    MediaPrepareError::Ingest(err)
}

/// The keys some item sends without its bytes: such a key has no pixels to
/// fall back to, whichever of its items pulls it.
fn bare_keys(media: &[MediaInput]) -> HashSet<i64> {
    media
        .iter()
        .filter_map(|item| item.is_pulled_only().then_some(item.content_key))
        .collect()
}

/// How many distinct images would wait for a pull slot: those with an
/// encoder that cannot encode locally, in `required` mode or `bare`.
fn waiting_pulls(
    media: &[MediaInput],
    encoders: &[Option<EncoderSource>],
    required: bool,
    bare: &HashSet<i64>,
) -> usize {
    media
        .iter()
        .zip(encoders)
        .filter(|(item, encoder)| {
            encoder.is_some()
                && item.modality == MediaModality::Image
                && (required || bare.contains(&item.content_key))
        })
        .map(|(item, _)| item.content_key)
        .collect::<HashSet<_>>()
        .len()
}

/// Each item's pull result before any is tried: none for `Preferred`, and
/// for `Required`, which needs every one, why it is not pulled yet.
fn untried(
    media: &[MediaInput],
    required: bool,
) -> Vec<Result<Option<ExternalEmbedding>, &'static str>> {
    media
        .iter()
        .map(|item| match (required, item.modality) {
            (false, _) => Ok(None),
            (true, MediaModality::Image) => Err("missing"),
            (true, _)
                if !item.encoder_parts.is_empty()
                    && item
                        .encoder_parts
                        .iter()
                        .all(|part| part.embedding.is_some()) =>
            {
                Ok(None)
            }
            (true, _) => Err("video"),
        })
        .collect()
}

/// The engine cache's rows for `key`, when it holds `rows` of them.
fn cached_rows(
    cache: Option<&Arc<Mutex<VisionEmbeddingCache>>>,
    key: i64,
    rows: u32,
) -> Option<Arc<[u8]>> {
    let mut cache = cache?.lock().unwrap_or_else(PoisonError::into_inner);
    cache
        .lookup(key)
        .filter(|hit| hit.rows == rows)
        .map(|hit| Arc::clone(&hit.bytes))
}

/// The `(content_key, reason)` of every item `pulled` lacks rows for, each
/// key once.
fn unpulled(
    media: &[MediaInput],
    pulled: &[Result<Option<ExternalEmbedding>, &'static str>],
) -> Vec<(i64, &'static str)> {
    unpulled_where(media, pulled, |_| true)
}

/// [`unpulled`], over the items `which` selects.
fn unpulled_where(
    media: &[MediaInput],
    pulled: &[Result<Option<ExternalEmbedding>, &'static str>],
    which: impl Fn(&MediaInput) -> bool,
) -> Vec<(i64, &'static str)> {
    let mut seen = std::collections::HashSet::new();
    media
        .iter()
        .zip(pulled)
        .filter(|(item, _)| which(item))
        .filter_map(|(item, pulled)| pulled.as_ref().err().map(|r| (item.content_key, *r)))
        .filter(|(key, _)| seen.insert(*key))
        .collect()
}

/// Transfers admission from the waiting future to the submitted job.
struct MediaAdmission(Arc<AtomicUsize>);

impl Drop for MediaAdmission {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Records `max.media.request_preprocess_time` when the preprocess job's
/// scope ends, INCLUDING an unwind, so a decoder panic does not quietly
/// remove the most expensive jobs from the distribution.
struct PreprocessTimer {
    started: Instant,
    modality: RequestModality,
}

impl PreprocessTimer {
    fn start(modality: RequestModality) -> Self {
        Self {
            started: Instant::now(),
            modality,
        }
    }
}

impl Drop for PreprocessTimer {
    fn drop(&mut self) {
        record_media_request_preprocess_time(
            self.started.elapsed().as_secs_f64() * 1000.0,
            self.modality,
        );
    }
}

/// Builds supported disaggregated video independently of image preprocessing.
///
/// # Errors
/// Returns the video pipeline's configuration failure.
pub fn disaggregated_video_pipeline(
    weights_dir: &Path,
    profile: &'static Profile,
    family: VisionFamily,
) -> Result<Option<Arc<dyn VideoItemPreprocessor>>, PreprocessError> {
    match family {
        VisionFamily::Gemma4 => {
            let cfg = gemma4_preprocess_config(weights_dir)?;
            Ok(Preprocessor::new_video(profile, cfg)
                .map(|video| Arc::new(video) as Arc<dyn VideoItemPreprocessor>))
        }
        VisionFamily::MiniMaxM3 => Ok(Some(Arc::new(MiniMaxM3Preprocessor::new(profile)?))),
        VisionFamily::Qwen3_5 => Ok(None),
    }
}

fn gemma4_preprocess_config(weights_dir: &Path) -> Result<PreprocessConfig, PreprocessError> {
    let processor = weights_dir.join("processor_config.json");
    let hf_preprocessor = weights_dir.join("preprocessor_config.json");
    if processor.is_file() {
        PreprocessConfig::from_processor_json(&processor)
    } else if hf_preprocessor.is_file() {
        PreprocessConfig::from_hf_preprocessor_json(&hf_preprocessor)
    } else {
        Err(PreprocessError::Config(format!(
            "no pixel-preprocessing config beside the weights: expected {} or {}",
            processor.display(),
            hf_preprocessor.display()
        )))
    }
}

/// Reads one nested unsigned integer out of a JSON file (e.g.
/// `vision_config.num_position_embeddings` from `config.json`). A path walk
/// over `serde_json::Value` rather than a typed schema: these are single
/// checkpoint facts read once at boot, and a full-file schema would have to
/// track every unrelated key HF ships.
fn read_json_u32(path: &Path, keys: &[&str]) -> Result<u32, PreprocessError> {
    let bytes = std::fs::read(path)
        .map_err(|e| PreprocessError::Config(format!("read {}: {e}", path.display())))?;
    let root: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| PreprocessError::Config(format!("parse {}: {e}", path.display())))?;
    let mut value = &root;
    for key in keys {
        value = value.get(key).ok_or_else(|| {
            PreprocessError::Config(format!(
                "{} is missing {:?}",
                path.display(),
                keys.join(".")
            ))
        })?;
    }
    value
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| {
            PreprocessError::Config(format!(
                "{}: {:?} is not an unsigned 32-bit integer",
                path.display(),
                keys.join(".")
            ))
        })
}

/// Builds the media preprocess thread pool, sized from
/// `MACH_ENGINE_MEDIA_THREADS` (clamped to `1..=16`) or host parallelism
/// capped at 8. Returns `None` when the pool fails to build (logged; the
/// caller falls back to `spawn_blocking`). Mirrors the scheduler's
/// grammar-mask pool construction.
fn build_media_pool() -> Option<rayon::ThreadPool> {
    let num_threads = std::env::var("MACH_ENGINE_MEDIA_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| *n > 0)
        .map_or_else(
            || {
                std::thread::available_parallelism()
                    .map_or(DEFAULT_MEDIA_THREADS, std::num::NonZero::get)
                    .min(DEFAULT_MEDIA_THREADS)
            },
            |n| n.min(MAX_MEDIA_THREADS),
        );
    match rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .thread_name(|i| format!("media-preprocess-{i}"))
        .build()
    {
        Ok(pool) => Some(pool),
        Err(err) => {
            warn!("failed to build media preprocess thread pool, using spawn_blocking: {err}");
            None
        }
    }
}

#[cfg(test)]
#[path = "media_tests.rs"]
mod tests;
