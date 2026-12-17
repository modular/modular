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
//! The disaggregated vision encoder: an HTTP control plane that admits
//! images for encoding, and the jobs a single GPU thread encodes one by one.

pub mod handles;
pub mod model;
pub mod preprocess;
pub mod store;
pub mod video;

use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence},
    },
    time::{Duration, Instant},
};

use axum::{
    Json, Router,
    body::{Body, to_bytes},
    extract::{DefaultBodyLimit, Query, State, rejection::JsonRejection},
    http::{
        Request, StatusCode,
        header::{CONTENT_LENGTH, HeaderName, RETRY_AFTER},
    },
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use embedding_pull::{DTYPE_BF16, EmbeddingLookup, Lookup, Meta};
use encoder_fetch::{Bounds, FetchError, HttpFetcher};
use engine_core::{EmbeddingSource, ImageItemPreprocessor};
use handles::{Exporter, HandleAsk, HandleRows, LazyExporter};
use multimodal::minimax_m3::{LayoutHint, MediaKind};
use serde::{Deserialize, Serialize};
use store::{AdmitError, Reservation, Settling, Store};
use tokio::sync::{Semaphore, mpsc};
use vision_preprocess::PreprocessError;

/// The largest ensure body accepted: 256 MiB of raw media bytes, base64'd.
pub const MAX_ENSURE_BYTES: usize = 256 * 1024 * 1024 * 4 / 3 + 64 * 1024;

/// Downloads one `ensure_ready` runs at once, so a request at the item cap
/// does not stack its timeouts end to end, nor hold the blocking pool alone.
const REQUEST_FETCHES: usize = 8;

/// The whole-fetch ceiling of one image download; the request's own wait
/// usually ends it first.
const FETCH_TIMEOUT: Duration = Duration::from_secs(30);

/// How long before the request's deadline a download must end, at most, so
/// that one the origin is too slow to finish is answered as the origin's
/// timeout, naming its item, before the router stops waiting. A short wait
/// keeps a quarter of what is left instead.
const FETCH_REPLY_MARGIN: Duration = Duration::from_secs(1);

/// The least time a download needs before its bound to count as a fair try
/// of the origin. One left less, by downloads ahead of it, is the encoder's
/// timeout.
const MIN_FETCH_WINDOW: Duration = Duration::from_millis(250);

/// How long a connect the download's bound abandoned may run on, so a dead
/// origin does not hold a thread for the whole fetch timeout.
const FETCH_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Redirects one download follows, the request itself included.
const FETCH_REDIRECTS: u32 = 10;

/// Some hosts refuse a library User-Agent outright.
const FETCH_USER_AGENT: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 \
                                (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36";

/// The head of a body that settles its image container: WebP's tag, the
/// deepest, ends at byte 12.
const SNIFF_BYTES: usize = 64;

/// Downloads the bytes behind an image URL. A trait so tests serve canned
/// bodies; production uses [`HttpFetcher`], whose SSRF guard refuses any
/// non-public address.
pub trait UrlFetcher: Send + Sync {
    /// Fetches `url` by `deadline`, offering each piece of the body to
    /// `admit` before it is kept and stopping once `stop` says so.
    ///
    /// # Errors
    ///
    /// As [`HttpFetcher::fetch_metered_by`].
    fn fetch(
        &self,
        url: &str,
        deadline: Instant,
        stop: &dyn Fn() -> bool,
        admit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Vec<u8>, FetchError>;

    /// The cap on one image's body, `0` for none.
    fn max_bytes(&self) -> u64 {
        0
    }
}

impl UrlFetcher for HttpFetcher {
    fn fetch(
        &self,
        url: &str,
        deadline: Instant,
        stop: &dyn Fn() -> bool,
        admit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Vec<u8>, FetchError> {
        self.fetch_metered_by(
            url,
            Bounds {
                deadline: Some(deadline),
                stop,
            },
            admit,
        )
    }

    fn max_bytes(&self) -> u64 {
        HttpFetcher::max_bytes(self)
    }
}

/// The production image downloader, capping each image at `max_bytes`: the
/// policy the orchestrator fetched URL images under before the encoder did.
#[must_use]
pub fn url_fetcher(max_bytes: u64) -> HttpFetcher {
    HttpFetcher::builder(max_bytes, FETCH_TIMEOUT)
        .connect_timeout(FETCH_CONNECT_TIMEOUT)
        .redirects(FETCH_REDIRECTS)
        .user_agent(FETCH_USER_AGENT)
        .require_ok()
        .reject_empty()
        .refuse_declared_over_cap()
        .build()
}

/// The downloader for a model laid out by `profile`, capped at the model's
/// larger image/video limit. Each item's cap is enforced on the stream.
/// A model with none is held to what one ensure body could carry before the
/// encoder downloaded, so no origin can make it buffer more.
#[must_use]
pub fn url_fetcher_for(profile: &multimodal::Profile) -> Arc<dyn UrlFetcher> {
    Arc::new(url_fetcher(
        profile
            .max_video_bytes()
            .max(profile.max_image_bytes())
            .max(UNCAPPED_MODEL_IMAGE_BYTES),
    ))
}

/// The per-image download cap of a model that declares none: the raw image
/// bytes one ensure body was sized for.
pub const UNCAPPED_MODEL_IMAGE_BYTES: u64 = 64 << 20;

/// The raw image bytes one request may bring, inline and downloaded
/// together: what the router sends in one ensure at most
/// (`MAX_ENSURE_RAW_BYTES`), which it answers 413 past.
pub const ENSURE_REQUEST_BYTES: u64 = 64 << 20;

/// What URL downloads came to, by outcome, and the bytes they kept.
#[derive(Default)]
pub struct FetchCounters {
    outcomes: [AtomicU64; FetchOutcome::ALL.len()],
    /// Body bytes received, by downloads that completed and by those that
    /// stopped part way.
    pub bytes: AtomicU64,
}

impl FetchCounters {
    fn observe(&self, fetched: &Result<Vec<u8>, UrlFailure>) {
        let outcome = match fetched {
            Ok(_) => FetchOutcome::Ok,
            Err(UrlFailure::Rejected(code, _)) => FetchOutcome::ALL
                .into_iter()
                .find(|outcome| outcome.label() == *code)
                .unwrap_or(FetchOutcome::Internal),
            Err(UrlFailure::Overloaded) => FetchOutcome::Overloaded,
            Err(UrlFailure::TimedOut) => FetchOutcome::Deadline,
            Err(UrlFailure::Cancelled) => FetchOutcome::Cancelled,
            Err(UrlFailure::Internal) => FetchOutcome::Internal,
        };
        self.outcomes[outcome as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// Downloads that ended as `outcome`.
    #[must_use]
    pub fn count(&self, outcome: FetchOutcome) -> u64 {
        self.outcomes[outcome as usize].load(Ordering::Relaxed)
    }
}

/// How one image download ended: fetched, the client's image's fault (its
/// typed code), or the encoder's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FetchOutcome {
    Ok,
    InvalidUrl,
    Status,
    Timeout,
    Failed,
    TooLarge,
    InvalidFormat,
    /// Stopped because a sibling failed or the request's wait ran out.
    Cancelled,
    /// Refused because `--max-waiting-bytes` was reached.
    Overloaded,
    /// Stopped because the request's images together passed its byte budget.
    OverBudget,
    /// Stopped because the request's wait ran out first.
    Deadline,
    /// The encoder's own fault, such as a download task that failed.
    Internal,
}

impl FetchOutcome {
    const ALL: [Self; 12] = [
        Self::Ok,
        Self::InvalidUrl,
        Self::Status,
        Self::Timeout,
        Self::Failed,
        Self::TooLarge,
        Self::InvalidFormat,
        Self::OverBudget,
        Self::Deadline,
        Self::Cancelled,
        Self::Overloaded,
        Self::Internal,
    ];

    /// The metric label, the client-facing code where the image is at fault.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::InvalidUrl => codes::INVALID_IMAGE_URL,
            Self::Status => codes::IMAGE_FETCH_STATUS,
            Self::Timeout => codes::IMAGE_FETCH_TIMEOUT,
            Self::Failed => codes::IMAGE_FETCH_FAILED,
            Self::TooLarge => codes::IMAGE_TOO_LARGE,
            Self::InvalidFormat => codes::INVALID_IMAGE_FORMAT,
            Self::OverBudget => codes::MEDIA_OVER_BUDGET,
            Self::Deadline => "deadline",
            Self::Internal => "internal",
            Self::Cancelled => "cancelled",
            Self::Overloaded => "overloaded",
        }
    }
}

/// The typed codes an `ensure_ready` item is rejected with, which the router
/// hands the client as its error's `code`.
pub mod codes {
    pub const INVALID_IMAGE_URL: &str = "invalid_image_url";
    pub const IMAGE_FETCH_STATUS: &str = "image_fetch_status";
    pub const IMAGE_FETCH_TIMEOUT: &str = "image_fetch_timeout";
    pub const IMAGE_FETCH_FAILED: &str = "image_fetch_failed";
    pub const IMAGE_TOO_LARGE: &str = "image_too_large";
    pub const INVALID_IMAGE_FORMAT: &str = "invalid_image_format";
    pub const INVALID_IMAGE_DATA: &str = "invalid_image_data";
    /// The URL's image is not the one the router expected: not the client's
    /// fault, so the router answers 503.
    pub const MEDIA_CHANGED: &str = "media_changed";
    /// One ensure's images together are over its byte budget: the router's,
    /// and at most what one ensure body carries.
    pub const MEDIA_OVER_BUDGET: &str = "media_over_budget";
}

pub struct Job {
    /// Keeps prepared clip memory bounded until its tower job retires.
    pub video_permit: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    pub parts: Vec<JobPart>,
    /// When the encoder parsed the ensure that brought the image.
    pub received: Instant,
    /// How long the image's preprocessing took.
    pub preprocess: Duration,
    /// When the job began waiting for the tower, slot wait included.
    pub queued: Instant,
    /// Counts the job in [`Timings::in_tower`] from before it is queued until
    /// it is dropped, after its encode: no handoff leaves it uncounted.
    pub in_tower: InTower,
}

pub struct JobPart {
    pub key: i64,
    pub source: EmbeddingSource,
    pub meta: Meta,
    pub generation: Option<Arc<()>>,
}

/// One job in [`Timings::in_tower`], for as long as it lives.
#[derive(Debug)]
pub struct InTower(Arc<AtomicUsize>);

impl InTower {
    /// Counts a job until its guard is dropped.
    pub fn new(timings: &Timings) -> Self {
        Self::count(&timings.in_tower)
    }

    fn count(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}

impl Drop for InTower {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Default)]
pub struct Counters {
    pub accepted: AtomicU64,
    pub rejected: AtomicU64,
    pub hits: AtomicU64,
    /// Ensures refused whole, before reading the body. The router encodes
    /// those images locally, so these count silent fallbacks, split by cause.
    pub overloaded: Overloaded,
    /// Body bytes of the parsed `/ensure` requests.
    pub ensure_bytes: AtomicU64,
    pub timings: Timings,
    /// `ensure_ready`'s URL image downloads.
    pub fetches: FetchCounters,
}

/// Upper bounds, in milliseconds, of the latency histograms' buckets. Dense
/// below 100 ms for small images, through 150-750 ms where large encodes land,
/// and around 5 s, a common admission budget for queue waits.
const LATENCY_BUCKETS_MS: [u64; 35] = [
    1, 2, 3, 4, 5, 7, 10, 13, 16, 20, 25, 32, 40, 50, 75, 100, 150, 200, 250, 300, 400, 500, 750,
    1_000, 1_500, 2_500, 3_000, 4_000, 4_500, 5_000, 6_000, 7_500, 10_000, 30_000, 60_000,
];

/// A latency histogram over [`LATENCY_BUCKETS_MS`]. Lock-free, so a scrape
/// never stalls the tower thread that observes it. Summed in microseconds so
/// sub-millisecond waits still add up.
pub struct Histogram {
    /// Per-bucket counts, not cumulative; the last slot is past every bound.
    buckets: [AtomicU64; LATENCY_BUCKETS_MS.len() + 1],
    sum_us: AtomicU64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            sum_us: AtomicU64::new(0),
        }
    }
}

impl Histogram {
    pub fn observe(&self, elapsed: Duration) {
        let us = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
        let index = LATENCY_BUCKETS_MS
            .iter()
            .position(|bound| us <= bound * 1_000)
            .unwrap_or(LATENCY_BUCKETS_MS.len());
        self.buckets[index].fetch_add(1, Ordering::Relaxed);
        self.sum_us.fetch_add(us, Ordering::Relaxed);
    }

    /// Observations so far.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.buckets.iter().map(|b| b.load(Ordering::Relaxed)).sum()
    }

    /// Appends the histogram's samples in the Prometheus text format, with
    /// `labels` (already formatted, possibly empty) on every sample.
    fn write(&self, out: &mut String, name: &str, labels: &str) {
        use std::fmt::Write as _;

        let sep = if labels.is_empty() { "" } else { "," };
        // Counts come from the bucket loads alone, so `+Inf` and `_count`
        // agree even while observations land mid-scrape.
        let mut cumulative = 0;
        for (bound, bucket) in LATENCY_BUCKETS_MS.iter().zip(&self.buckets) {
            cumulative += bucket.load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "{name}_bucket{{{labels}{sep}le=\"{bound}\"}} {cumulative}"
            );
        }
        cumulative += self.buckets[LATENCY_BUCKETS_MS.len()].load(Ordering::Relaxed);
        let _ = writeln!(
            out,
            "{name}_bucket{{{labels}{sep}le=\"+Inf\"}} {cumulative}"
        );
        let braced = if labels.is_empty() {
            String::new()
        } else {
            format!("{{{labels}}}")
        };
        let sum_us = self.sum_us.load(Ordering::Relaxed);
        let _ = writeln!(
            out,
            "{name}_sum{braced} {}.{:03}",
            sum_us / 1_000,
            sum_us % 1_000
        );
        let _ = writeln!(out, "{name}_count{braced} {cumulative}");
    }
}

/// How an ensure's images were found: already held, or needing the tower.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cache {
    /// Every image was admitted, and each was already stored or encoding.
    Hit,
    /// The request queued at least one image for the tower.
    Miss,
    /// Some images were already held and none was queued, but others were
    /// not admitted: rejected, or, for a request by key, not held or not
    /// made ready.
    Partial,
    /// No image was admitted. Not timed: such a reply is a refusal, instant
    /// or after the deadline, and says nothing about the encoder's speed.
    None,
}

impl Cache {
    /// The labels an ensure's duration is published under.
    const TIMED: [Self; 3] = [Self::Hit, Self::Miss, Self::Partial];

    /// Classifies a request from what its images came to.
    fn of(held: usize, queued: usize, unadmitted: usize) -> Self {
        match (held, queued, unadmitted) {
            (_, 1.., _) => Self::Miss,
            (0, 0, _) => Self::None,
            (_, 0, 0) => Self::Hit,
            _ => Self::Partial,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Miss => "miss",
            Self::Partial => "partial",
            Self::None => "none",
        }
    }

    fn index(self) -> Option<usize> {
        match self {
            Self::Hit => Some(0),
            Self::Miss => Some(1),
            Self::Partial => Some(2),
            Self::None => None,
        }
    }
}

/// Per-image tower timings and per-request ensure durations.
#[derive(Default)]
pub struct Timings {
    /// From a job's queueing to its encode starting.
    pub queue_wait: Histogram,
    /// One image's encode launch, D2H copy included.
    pub encode: Histogram,
    /// One image's preprocessing, before it is queued.
    pub preprocess: Histogram,
    /// From an image's ensure being parsed to its encode ending.
    pub residence: Histogram,
    /// `/ensure` from its parsed body to reply, by timed [`Cache`].
    pub ensure: [Histogram; 3],
    /// `ensure_ready` from its parsed body to reply, by timed [`Cache`].
    pub ensure_ready: [Histogram; 3],
    /// Recent encode time per image in microseconds, weighted toward the
    /// latest; 0 before the first. Admission reads it, so it follows the
    /// current image mix rather than the process's whole history.
    encode_pace_us: AtomicU64,
    /// Queued encodes skipped because every request that wanted them had
    /// given up and released them.
    pub abandoned: AtomicU64,
    /// Jobs queued for the tower or being encoded: ahead of a new request.
    in_tower: Arc<AtomicUsize>,
    active: Arc<AtomicUsize>,
}

impl Timings {
    /// Folds one image's encode into the pace.
    pub fn observe_encode(&self, elapsed: Duration) {
        let us = u64::try_from(elapsed.as_micros())
            .unwrap_or(u64::MAX)
            .max(1);
        let _always =
            self.encode_pace_us
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |pace| {
                    Some(if pace == 0 {
                        us
                    } else {
                        // A quarter of the way toward the latest encode.
                        pace - pace / 4 + us / 4
                    })
                });
    }

    /// Jobs queued for the tower or being encoded now.
    #[must_use]
    pub fn in_tower(&self) -> usize {
        self.in_tower.load(Ordering::Acquire)
    }

    /// The recent encode time per image, `None` before the first encode.
    #[must_use]
    pub fn encode_pace(&self) -> Option<Duration> {
        match self.encode_pace_us.load(Ordering::Relaxed) {
            0 => None,
            us => Some(Duration::from_micros(us)),
        }
    }

    /// The `/ensure` (`ready` false) or `ensure_ready` duration histogram
    /// for `cache`; none for [`Cache::None`], which is not timed.
    #[must_use]
    pub fn ensure_duration(&self, ready: bool, cache: Cache) -> Option<&Histogram> {
        let index = cache.index()?;
        Some(if ready {
            &self.ensure_ready[index]
        } else {
            &self.ensure[index]
        })
    }
}

/// Ensures refused whole with a 503, by why.
#[derive(Default)]
pub struct Overloaded {
    /// The tower has not loaded yet.
    pub not_ready: AtomicU64,
    /// Every `--max-inflight-ensures` slot was taken: an undersized pool.
    pub inflight_full: AtomicU64,
    /// The process is draining for shutdown.
    pub draining: AtomicU64,
    /// `ensure_ready` found `--max-waiting-ensures` or `--max-waiting-bytes`
    /// reached.
    pub waiting_full: AtomicU64,
    /// `ensure_ready` whose new images the encode queue would have held past
    /// its wait.
    pub queue_overrun: AtomicU64,
    /// `ensure_ready` refused before the tower had timed an encode, past
    /// [`COLD_ADMIT_IMAGES`].
    pub queue_cold: AtomicU64,
}

/// `ensure_ready` outcomes per item, and how long each request waited.
#[derive(Default)]
pub struct ReadyCounters {
    pub ready: AtomicU64,
    pub failed: AtomicU64,
    pub timeout: AtomicU64,
    pub too_large: AtomicU64,
    /// Items named by key alone whose rows this replica did not hold.
    pub unheld: AtomicU64,
    /// Body bytes of the parsed `ensure_ready` requests that sent images.
    pub image_bytes: AtomicU64,
    /// Body bytes of the parsed `ensure_ready` requests that named rows by
    /// key alone.
    pub held_bytes: AtomicU64,
    wait: Mutex<WaitHistogram>,
}

/// Upper bounds, in milliseconds, of the wait histogram's buckets.
const WAIT_BUCKETS_MS: [u64; 12] = [
    10, 50, 100, 250, 500, 1_000, 2_500, 5_000, 10_000, 30_000, 60_000, 120_000,
];

#[derive(Default)]
struct WaitHistogram {
    buckets: [u64; WAIT_BUCKETS_MS.len()],
    count: u64,
    sum_ms: u64,
}

impl ReadyCounters {
    fn observe_wait(&self, waited: Duration) {
        let ms = u64::try_from(waited.as_millis()).unwrap_or(u64::MAX);
        let mut wait = self
            .wait
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (bucket, bound) in wait.buckets.iter_mut().zip(WAIT_BUCKETS_MS) {
            if ms <= bound {
                *bucket += 1;
            }
        }
        wait.count += 1;
        wait.sum_ms = wait.sum_ms.saturating_add(ms);
    }
}

/// The `ensure_ready` requests between arrival and reply, and their bounds.
pub struct Waiting {
    /// `--max-waiting-ensures`.
    pub max_ensures: usize,
    /// `--max-waiting-bytes`, counted from each request's `Content-Length`.
    pub max_bytes: u64,
    /// `--max-ensure-wait-ms`: the longest any request waits, whatever it
    /// asks for.
    pub max_wait: Duration,
    ensures: AtomicUsize,
    bytes: AtomicU64,
    peak: AtomicUsize,
    /// New images admitted and not yet queued for the tower or failed.
    pending: AtomicUsize,
    unreserved: AtomicUsize,
    /// Held across one request's queue check and its charge to `pending`,
    /// so two arrivals cannot both take the same room.
    admitting: Mutex<()>,
}

impl Waiting {
    /// Adds `bytes` to the waiting total if they fit under `--max-waiting-bytes`.
    /// Only a charge that fits is ever applied: an add-then-undo would let two
    /// downloads near the cap each see the other's bytes, and both refuse.
    fn charge_bytes(&self, bytes: u64) -> bool {
        self.bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |total| {
                total
                    .checked_add(bytes)
                    .filter(|&total| total <= self.max_bytes)
            })
            .is_ok()
    }

    #[must_use]
    pub fn new(max_ensures: usize, max_bytes: u64, max_wait: Duration) -> Self {
        Self {
            max_ensures,
            max_bytes,
            max_wait,
            ensures: AtomicUsize::new(0),
            bytes: AtomicU64::new(0),
            peak: AtomicUsize::new(0),
            pending: AtomicUsize::new(0),
            unreserved: AtomicUsize::new(0),
            admitting: Mutex::new(()),
        }
    }

    /// New images admitted and not yet queued for the tower or failed.
    /// Acquire pairs with the decrement after a send, so a reader that no
    /// longer sees an image here sees it in the queue.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.pending.load(Ordering::Acquire)
    }

    /// Requests waiting now.
    #[must_use]
    pub fn ensures(&self) -> usize {
        self.ensures.load(Ordering::Relaxed)
    }

    /// Declared body bytes of the requests waiting now.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
}

impl Default for Waiting {
    fn default() -> Self {
        Self::new(256, 4 << 30, Duration::from_mins(1))
    }
}

/// One request's charge against [`Waiting`]. Shared with the work that still
/// holds the request's images, so the charge outlives a reply sent before that
/// work ends.
struct WaitingSlot {
    service: Arc<Service>,
    /// The declared body, then every downloaded byte this request keeps.
    bytes: AtomicU64,
    /// This request's share of [`Waiting::pending`].
    pending: AtomicUsize,
    unreserved: AtomicUsize,
}

impl WaitingSlot {
    /// Joins the waiting set with `bytes` of body, or `None` when it is full.
    fn enter(service: &Arc<Service>, bytes: u64) -> Option<Arc<Self>> {
        let waiting = &service.waiting;
        let ensures = waiting.ensures.fetch_add(1, Ordering::AcqRel) + 1;
        let total = waiting.bytes.fetch_add(bytes, Ordering::AcqRel) + bytes;
        let slot = Self {
            service: Arc::clone(service),
            bytes: AtomicU64::new(bytes),
            pending: AtomicUsize::new(0),
            unreserved: AtomicUsize::new(0),
        };
        if ensures > waiting.max_ensures || total > waiting.max_bytes {
            return None;
        }
        waiting.peak.fetch_max(ensures, Ordering::Relaxed);
        Some(Arc::new(slot))
    }
}

impl WaitingSlot {
    /// Counts `images` new images as this request's, pending until queued.
    fn expect(&self, images: usize) {
        let was = self.pending.swap(images, Ordering::AcqRel);
        let pending = &self.service.waiting.pending;
        pending.fetch_add(images, Ordering::AcqRel);
        pending.fetch_sub(was, Ordering::AcqRel);
    }

    fn admit(&self, images: usize) {
        self.expect(images);
        let was = self.unreserved.swap(images, Ordering::AcqRel);
        let unreserved = &self.service.waiting.unreserved;
        unreserved.fetch_add(images, Ordering::AcqRel);
        unreserved.fetch_sub(was, Ordering::AcqRel);
    }

    fn reserved(&self) {
        let images = self.unreserved.swap(0, Ordering::AcqRel);
        self.service
            .waiting
            .unreserved
            .fetch_sub(images, Ordering::AcqRel);
    }

    /// Charges `bytes` more of this request's downloads against
    /// `--max-waiting-bytes`, or refuses them, charging nothing, once that is
    /// reached. Released with the slot.
    fn charge(&self, bytes: u64) -> bool {
        let fits = self.service.waiting.charge_bytes(bytes);
        if fits {
            self.bytes.fetch_add(bytes, Ordering::AcqRel);
        }
        fits
    }

    /// One of this request's new images was queued for the tower or failed.
    fn settled_one(&self) {
        if self
            .pending
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
            .is_ok()
        {
            self.service.waiting.pending.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for WaitingSlot {
    fn drop(&mut self) {
        let waiting = &self.service.waiting;
        waiting.ensures.fetch_sub(1, Ordering::AcqRel);
        waiting
            .bytes
            .fetch_sub(self.bytes.load(Ordering::Acquire), Ordering::AcqRel);
        waiting
            .unreserved
            .fetch_sub(self.unreserved.load(Ordering::Acquire), Ordering::AcqRel);
        waiting
            .pending
            .fetch_sub(self.pending.load(Ordering::Acquire), Ordering::AcqRel);
    }
}

pub struct Service {
    pub video: video::VideoState,
    pub store: Arc<Store>,
    pub queue: mpsc::Sender<Job>,
    pub preprocessor: Arc<dyn ImageItemPreprocessor>,
    pub hidden: usize,
    /// The model name ensures must name; anything else is refused, so a
    /// router can never send one model's images to another model's tower.
    pub model: String,
    /// `host:port` engines pull from.
    pub data_endpoint: String,
    /// `host:port` of this instance's HTTP surface, where the router sends
    /// the release for what this instance pinned.
    pub control_endpoint: String,
    pub ready: AtomicBool,
    /// Set once shutdown starts: ensures and readiness are refused while
    /// pulls and releases keep serving what is already pinned.
    pub draining: AtomicBool,
    pub counters: Counters,
    pub inflight: Arc<Semaphore>,
    /// The size `inflight` was created with.
    pub max_inflight: usize,
    /// The vision compat digest engines check before using pulled rows.
    /// Published on `/metrics` to join with the engines'
    /// `max_media_encoder_compat_info`, so a mismatch shows before any pull is
    /// refused.
    pub compat: [u8; 32],
    /// Mints media handles for ensures that ask for them; `None` when this
    /// encoder has no registered memory to lease.
    pub exporter: Option<Arc<LazyExporter>>,
    /// The multimodal profile images are laid out under, which sizes an
    /// image's rows from its header before any preprocessing. `None` refuses
    /// every `ensure_ready` item.
    pub profile: Option<&'static multimodal::Profile>,
    pub waiting: Waiting,
    pub ready_counters: ReadyCounters,
    /// Downloads `ensure_ready`'s URL items; `None` refuses them, and
    /// `/v1/info` does not advertise `fetches_urls`.
    pub fetcher: Option<Arc<dyn UrlFetcher>>,
}

#[derive(Deserialize)]
pub struct Ensure {
    request_id: String,
    model: String,
    items: Vec<Item>,
    /// Asks for a handle per image, once its rows exist. On `ensure_ready`,
    /// once every image's rows exist, under the request's own wait.
    #[serde(default)]
    handles: Option<HandleAsk>,
    /// The router's media byte budget for the request, which its URL
    /// downloads and inline media together are held to.
    #[serde(default)]
    budget_bytes: Option<u64>,
}

#[derive(Default, Deserialize)]
struct Item {
    #[serde(default)]
    modality: Option<String>,
    #[serde(default)]
    fps: Option<f32>,
    /// The key the image's bytes hash to. For a URL item, set once its
    /// download is keyed.
    #[serde(default)]
    content_key: i64,
    /// The image, as base64. Absent with no `url`, the item names rows this
    /// replica holds by key alone, and only a lease is asked for them.
    #[serde(default)]
    data: Option<String>,
    /// An `http(s)` URL this encoder downloads the image from.
    #[serde(default)]
    url: Option<String>,
    /// The key a URL item's image had when the router last saw it: a
    /// download that keys otherwise is refused as `media_changed`.
    #[serde(default)]
    expected_key: Option<i64>,
    /// A URL item's downloaded bytes, until the check takes them.
    #[serde(skip)]
    fetched: Option<Vec<u8>>,
    /// The rows a router laid an inline image out to, having read its
    /// header: the image is sized by them, and its key is still checked.
    #[serde(default)]
    tokens: Option<u32>,
    /// The item's layout hint: the long side, in pixels, it is laid out at
    /// when that differs from the profile default. Folded into its key.
    #[serde(default)]
    max_long_side: Option<u32>,
}

impl Item {
    fn is_video(&self) -> bool {
        self.modality.as_deref() == Some("video")
    }
    fn kind(&self) -> MediaKind {
        if self.is_video() {
            MediaKind::Video
        } else {
            MediaKind::Image
        }
    }

    /// Whether the item brings an image, inline or by URL, rather than
    /// naming held rows by key.
    fn brings_image(&self) -> bool {
        self.data.is_some() || self.url.is_some()
    }

    /// The validated layout hint.
    fn hint(&self, profile: Option<&multimodal::Profile>) -> Result<LayoutHint, String> {
        let hint = LayoutHint {
            max_long_side: self.max_long_side,
            fps: self.fps,
        };
        hint.validate(self.kind()).map_err(|e| e.to_string())?;
        if hint != LayoutHint::NONE
            && !profile.is_some_and(multimodal::minimax_m3::takes_layout_hints)
        {
            return Err("this model takes no layout hint".into());
        }
        Ok(hint)
    }

    /// The validated layout hint, and the key the item's bytes must have
    /// under it.
    fn hint_and_key(
        &self,
        bytes: &[u8],
        profile: Option<&multimodal::Profile>,
    ) -> Result<LayoutHint, String> {
        let hint = self.hint(profile)?;
        if multimodal::content_key(bytes, hint.content_key_tier(self.kind())) != self.content_key {
            return Err("content_key mismatch".into());
        }
        Ok(hint)
    }
}

#[derive(Default, Serialize)]
struct ItemResult {
    #[serde(skip_serializing_if = "Option::is_none")]
    runs: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    labels: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parts: Option<Vec<video::PartResult>>,
    content_key: i64,
    state: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
    /// A rejection's typed cause (see [`codes`]), where it has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    code: Option<&'static str>,
    /// A base64 media handle to the image's rows.
    #[serde(skip_serializing_if = "Option::is_none")]
    handle: Option<String>,
    /// The image's header dimensions and the rows it lays out to, once
    /// checked: what a router that sent only a URL lays its prompt out by.
    #[serde(skip_serializing_if = "Option::is_none")]
    width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tokens: Option<u32>,
    /// The bytes the encoder downloaded for an item sent by URL, which the
    /// router counts as this request's download hop.
    #[serde(skip_serializing_if = "Option::is_none")]
    downloaded_bytes: Option<u64>,
}

#[derive(Serialize)]
struct EnsureReply {
    data_endpoint: String,
    control_endpoint: String,
    results: Vec<ItemResult>,
}

/// As [`EnsureReply`], with the digest the rows carry: the router pairs the
/// request with engines of that digest, and a replica restarted at the same
/// address with another artifact shows here first.
#[derive(Serialize)]
struct ReadyReply {
    data_endpoint: String,
    control_endpoint: String,
    compat: String,
    results: Vec<ItemResult>,
}

#[derive(Deserialize)]
struct ReadyParams {
    wait_ms: Option<u64>,
}

/// What `GET /v1/info` reports. `api_version` 2 serves `ensure_ready`.
#[derive(Serialize)]
struct Info {
    video_contract: u32,
    decodes_hevc: bool,
    model: String,
    compat: String,
    api_version: u32,
    /// `ensure_ready` takes URL items and downloads them itself.
    fetches_urls: bool,
    /// `ensure_ready` takes items by key alone, a request of its own.
    holds_by_key: bool,
}

#[derive(Deserialize)]
struct Release {
    request_id: String,
    /// What becomes of the request's leases; without it, only its pins go.
    #[serde(default)]
    leases: Option<ReleaseLeases>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ReleaseLeases {
    /// End them, and mint none for the request from here.
    Settle,
}

pub fn router(service: Arc<Service>) -> Router {
    Router::new()
        .route("/healthz", get(|| async { StatusCode::OK }))
        .route("/readyz", get(ready))
        .route("/v1/embeddings/ensure", post(ensure))
        .route("/v1/embeddings/ensure_ready", post(ensure_ready))
        .route("/v1/info", get(info))
        .route("/v1/embeddings/release", post(release))
        .route("/metrics", get(metrics))
        .layer(DefaultBodyLimit::max(MAX_ENSURE_BYTES))
        .with_state(service)
}

async fn ready(State(service): State<Arc<Service>>) -> StatusCode {
    if service.ready.load(Ordering::Acquire) && !service.draining.load(Ordering::Acquire) {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

/// Prometheus text: this encoder's own state, then whatever the process's
/// OpenTelemetry registry holds (the preprocess pool, for one).
async fn metrics(State(service): State<Arc<Service>>) -> Response {
    let mut body = render_metrics(&service);
    if let Some(registry) = engine_telemetry::prometheus::installed_registry() {
        let _ = prometheus::TextEncoder::new().encode_utf8(&registry.gather(), &mut body);
    }
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        body,
    )
        .into_response()
}

/// The encoder's own metrics in the Prometheus text format.
#[must_use]
pub fn render_metrics(service: &Service) -> String {
    let digest = hex(&service.compat);
    let model = service.model.replace('\\', "\\\\").replace('"', "\\\"");
    let counters = &service.counters;
    let ready = &service.ready_counters;
    let mut out = String::new();
    write_video_metrics(&mut out, service);
    write_metric(
        &mut out,
        "mach_encoder_compat_info",
        "gauge",
        "The vision compat digest engines must match to use this encoder's rows.",
        &[(&format!("{{digest=\"{digest}\",model=\"{model}\"}}"), 1)],
    );
    write_metric(
        &mut out,
        "mach_encoder_ensure_items_total",
        "counter",
        "Ensured request items, counting each video clip once.",
        &[
            (
                "{outcome=\"accepted\"}",
                counters.accepted.load(Ordering::Relaxed),
            ),
            (
                "{outcome=\"rejected\"}",
                counters.rejected.load(Ordering::Relaxed),
            ),
            ("{outcome=\"ready\"}", ready.ready.load(Ordering::Relaxed)),
            ("{outcome=\"failed\"}", ready.failed.load(Ordering::Relaxed)),
            (
                "{outcome=\"timeout\"}",
                ready.timeout.load(Ordering::Relaxed),
            ),
            (
                "{outcome=\"too_large\"}",
                ready.too_large.load(Ordering::Relaxed),
            ),
            ("{outcome=\"unheld\"}", ready.unheld.load(Ordering::Relaxed)),
        ],
    );
    write_metric(
        &mut out,
        "mach_encoder_ensure_ready_request_bytes_total",
        "counter",
        "Body bytes of ensure_ready requests, by whether they sent images or named held rows by key.",
        &[
            (
                "{items=\"images\"}",
                ready.image_bytes.load(Ordering::Relaxed),
            ),
            ("{items=\"held\"}", ready.held_bytes.load(Ordering::Relaxed)),
        ],
    );
    write_overloaded(&mut out, &counters.overloaded);
    write_metric(
        &mut out,
        "mach_encoder_ensure_request_bytes_total",
        "counter",
        "Body bytes of parsed /ensure requests.",
        &[("", counters.ensure_bytes.load(Ordering::Relaxed))],
    );
    let fetches = &counters.fetches;
    let outcomes: Vec<(String, u64)> = FetchOutcome::ALL
        .into_iter()
        .map(|outcome| {
            (
                format!("{{outcome=\"{}\"}}", outcome.label()),
                fetches.count(outcome),
            )
        })
        .collect();
    write_metric(
        &mut out,
        "mach_encoder_url_fetches_total",
        "counter",
        "Media URL downloads by ensure_ready, by how the download ended: ok, the typed code of media at fault (a check after the download is not counted here), deadline (the request's wait ran out), cancelled (a sibling failed first), overloaded, or internal (the encoder's own fault).",
        &outcomes
            .iter()
            .map(|(labels, count)| (labels.as_str(), *count))
            .collect::<Vec<_>>(),
    );
    write_metric(
        &mut out,
        "mach_encoder_url_fetch_bytes_total",
        "counter",
        "Body bytes media URL downloads received, a download that stopped part way included.",
        &[("", fetches.bytes.load(Ordering::Relaxed))],
    );
    write_wait_histogram(&mut out, ready);
    write_timings(&mut out, &counters.timings);
    for (name, kind, help, value) in single_metrics(service) {
        write_metric(&mut out, name, kind, help, &[("", value)]);
    }
    if let Some(exporter) = service.exporter.as_ref().and_then(|e| e.get()) {
        write_lease_metrics(&mut out, &exporter.stats());
    }
    out
}

fn write_timings(out: &mut String, timings: &Timings) {
    use std::fmt::Write as _;

    let header = |out: &mut String, name: &str, help: &str| {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
    };
    let name = "mach_encoder_encode_queue_wait_milliseconds";
    header(
        out,
        name,
        "How long each image waited for the tower, from queueing to its encode starting.",
    );
    timings.queue_wait.write(out, name, "");
    let name = "mach_encoder_encode_milliseconds";
    header(
        out,
        name,
        "How long each image's encode took on the tower, one image per launch.",
    );
    timings.encode.write(out, name, "");
    let name = "mach_encoder_preprocess_milliseconds";
    header(
        out,
        name,
        "How long each encoded image's preprocessing took, before it was queued.",
    );
    timings.preprocess.write(out, name, "");
    let name = "mach_encoder_image_residence_milliseconds";
    header(
        out,
        name,
        "How long each encoded image spent in the encoder, from its parsed ensure to its encode's end.",
    );
    timings.residence.write(out, name, "");
    let name = "mach_encoder_ensure_duration_milliseconds";
    header(
        out,
        name,
        "How long ensures that admitted an image took from their parsed body to reply, by endpoint and by whether their images were held.",
    );
    for (endpoint, ready) in [("ensure", false), ("ensure_ready", true)] {
        for cache in Cache::TIMED {
            let labels = format!("endpoint=\"{endpoint}\",cache=\"{}\"", cache.label());
            if let Some(histogram) = timings.ensure_duration(ready, cache) {
                histogram.write(out, name, &labels);
            }
        }
    }
    write_metric(
        out,
        "mach_encoder_abandoned_encodes_total",
        "counter",
        "Queued encodes skipped because every request that wanted the image had released it, or its entry was gone.",
        &[("", timings.abandoned.load(Ordering::Relaxed))],
    );
}

fn write_video_metrics(out: &mut String, service: &Service) {
    let parts = &service.video.outcomes;
    write_metric(
        out,
        "mach_encoder_video_parts_total",
        "counter",
        "Video parts answered by ensure_ready, separate from request items.",
        &[
            ("{outcome=\"ready\"}", parts.ready.load(Ordering::Relaxed)),
            ("{outcome=\"failed\"}", parts.failed.load(Ordering::Relaxed)),
            (
                "{outcome=\"timeout\"}",
                parts.timeout.load(Ordering::Relaxed),
            ),
            (
                "{outcome=\"rejected\"}",
                service.video.rejected.load(Ordering::Relaxed),
            ),
        ],
    );
    for (name, kind, help, value) in [
        (
            "mach_encoder_max_inflight_video_decodes",
            "gauge",
            "Configured clip decode limit.",
            service.video.max_decodes as u64,
        ),
        (
            "mach_encoder_inflight_video_decodes",
            "gauge",
            "Clips holding a decode permit, including queued tower jobs.",
            service
                .video
                .max_decodes
                .saturating_sub(service.video.permits.available_permits()) as u64,
        ),
        (
            "mach_encoder_video_items_total",
            "counter",
            "Video items ensured; a cache hit counts and takes no decode permit.",
            service.video.items.load(Ordering::Relaxed),
        ),
    ] {
        write_metric(out, name, kind, help, &[("", value)]);
    }
}

/// Kept out of `max.disagg.*`, so dashboards summing DI leases by model never
/// count an encoder's.
fn write_lease_metrics(out: &mut String, stats: &handles::ExportStats) {
    write_metric(
        out,
        "mach_encoder_leases",
        "gauge",
        "Media handle leases holding rows for an engine's read.",
        &[("", stats.leases)],
    );
    write_metric(
        out,
        "mach_encoder_lease_outcome_total",
        "counter",
        "Media handle leases ended, by how.",
        &[
            ("{outcome=\"released_read\"}", stats.released_read),
            ("{outcome=\"released_drop\"}", stats.released_drop),
            ("{outcome=\"released_rpc\"}", stats.released_rpc),
            ("{outcome=\"expired\"}", stats.expired),
        ],
    );
    write_metric(
        out,
        "mach_encoder_handles_total",
        "counter",
        "Media handles minted.",
        &[("", stats.minted)],
    );
    write_metric(
        out,
        "mach_encoder_handle_bytes_total",
        "counter",
        "Bytes of the media handles minted; over mach_encoder_handles_total, the mean handle size.",
        &[("", stats.handle_bytes)],
    );
}

fn write_wait_histogram(out: &mut String, counters: &ReadyCounters) {
    use std::fmt::Write as _;

    let name = "mach_encoder_ensure_wait_milliseconds";
    let wait = counters
        .wait
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = writeln!(
        out,
        "# HELP {name} How long ensure_ready requests took, from arrival to reply.\n\
         # TYPE {name} histogram"
    );
    for (bound, count) in WAIT_BUCKETS_MS.iter().zip(wait.buckets) {
        let _ = writeln!(out, "{name}_bucket{{le=\"{bound}\"}} {count}");
    }
    let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {}", wait.count);
    let _ = writeln!(out, "{name}_sum {}", wait.sum_ms);
    let _ = writeln!(out, "{name}_count {}", wait.count);
}

/// `mach_encoder_ensures_overloaded_total`, by reason.
fn write_overloaded(out: &mut String, overloaded: &Overloaded) {
    write_metric(
        out,
        "mach_encoder_ensures_overloaded_total",
        "counter",
        "Ensures refused whole with a 503, by reason.",
        &[
            (
                "{reason=\"not_ready\"}",
                overloaded.not_ready.load(Ordering::Relaxed),
            ),
            (
                "{reason=\"inflight_full\"}",
                overloaded.inflight_full.load(Ordering::Relaxed),
            ),
            (
                "{reason=\"draining\"}",
                overloaded.draining.load(Ordering::Relaxed),
            ),
            (
                "{reason=\"waiting_full\"}",
                overloaded.waiting_full.load(Ordering::Relaxed),
            ),
            (
                "{reason=\"queue_overrun\"}",
                overloaded.queue_overrun.load(Ordering::Relaxed),
            ),
            (
                "{reason=\"queue_cold\"}",
                overloaded.queue_cold.load(Ordering::Relaxed),
            ),
        ],
    );
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    bytes.iter().fold(String::new(), |mut hex, b| {
        let _ = write!(hex, "{b:02x}");
        hex
    })
}

/// The metrics with one unlabelled sample: name, type, help and value.
#[allow(clippy::too_many_lines)] // One row per metric.
fn single_metrics(service: &Service) -> [(&'static str, &'static str, &'static str, u64); 17] {
    let counters = &service.counters;
    let usage = service.store.usage();
    let as_u64 = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    [
        (
            "mach_encoder_ready",
            "gauge",
            "1 once the tower serves.",
            u64::from(service.ready.load(Ordering::Acquire)),
        ),
        (
            "mach_encoder_ensure_hits_total",
            "counter",
            "Admitted images already encoded or encoding.",
            counters.hits.load(Ordering::Relaxed),
        ),
        (
            "mach_encoder_draining",
            "gauge",
            "1 once shutdown starts and ensures are refused.",
            u64::from(service.draining.load(Ordering::Acquire)),
        ),
        (
            "mach_encoder_inflight_ensures",
            "gauge",
            "Ensures being admitted.",
            as_u64(
                service
                    .max_inflight
                    .saturating_sub(service.inflight.available_permits()),
            ),
        ),
        (
            "mach_encoder_max_inflight_ensures",
            "gauge",
            "--max-inflight-ensures.",
            as_u64(service.max_inflight),
        ),
        (
            "mach_encoder_encode_queue_jobs",
            "gauge",
            "Images queued for the tower.",
            as_u64(service.queue.max_capacity() - service.queue.capacity()),
        ),
        (
            "mach_encoder_encode_queue_capacity",
            "gauge",
            "--encode-queue-depth.",
            as_u64(service.queue.max_capacity()),
        ),
        (
            "mach_encoder_store_entries",
            "gauge",
            "Embeddings held in the store.",
            as_u64(usage.entries),
        ),
        (
            "mach_encoder_store_bytes",
            "gauge",
            "Bytes the store's embeddings reserve.",
            as_u64(usage.bytes),
        ),
        (
            "mach_encoder_store_budget_bytes",
            "gauge",
            "--store-bytes.",
            as_u64(usage.budget),
        ),
        (
            "mach_encoder_hidden_size",
            "gauge",
            "Width of each embedding row.",
            as_u64(service.hidden),
        ),
        (
            "mach_encoder_waiting_ensures",
            "gauge",
            "ensure_ready requests from arrival until the reply and the work still holding their images end.",
            as_u64(service.waiting.ensures()),
        ),
        (
            "mach_encoder_waiting_bytes",
            "gauge",
            "Declared body bytes of the ensure_ready requests in mach_encoder_waiting_ensures.",
            service.waiting.bytes(),
        ),
        (
            "mach_encoder_waiting_ensures_peak",
            "gauge",
            "The most ensure_ready requests ever waiting at once.",
            as_u64(service.waiting.peak.load(Ordering::Relaxed)),
        ),
        (
            "mach_encoder_max_waiting_ensures",
            "gauge",
            "--max-waiting-ensures.",
            as_u64(service.waiting.max_ensures),
        ),
        (
            "mach_encoder_max_waiting_bytes",
            "gauge",
            "--max-waiting-bytes.",
            service.waiting.max_bytes,
        ),
        (
            "mach_encoder_store_waiters",
            "gauge",
            "ensure_ready requests waiting for store room, pinning nothing.",
            as_u64(service.store.waiters()),
        ),
    ]
}

fn write_metric(out: &mut String, name: &str, kind: &str, help: &str, samples: &[(&str, u64)]) {
    use std::fmt::Write as _;

    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    for (labels, value) in samples {
        let _ = writeln!(out, "{name}{labels} {value}");
    }
}

/// A 503 refusing an ensure whole for `reason`, named in [`REFUSAL_HEADER`]:
/// a router takes `draining` and `not_ready` as an encoder it cannot use,
/// and the rest, with their `Retry-After`, as a busy one.
fn overloaded(reason: &'static str) -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        [
            (RETRY_AFTER, "1"),
            (HeaderName::from_static(REFUSAL_HEADER), reason),
        ],
        "encoder unavailable",
    )
        .into_response()
}

/// The share of a request's remaining wait its queue may be planned to
/// fill.
const ADMIT_SHARE: f64 = 0.75;

/// Images the queue may hold before the tower has timed an encode: a cold
/// flood once admitted 64, a 20 s backlog behind a 5 s wait. [`warm_up`]
/// times one at startup, so this applies only when it could not build its
/// image.
const COLD_ADMIT_IMAGES: usize = 8;

/// Names why a 503 refused: `queue_overrun` ([`queue_overrun`]: the request
/// cannot be ready within its wait, so a router does not retry it, whatever
/// the `Retry-After`), `draining` or `not_ready` (this replica takes no work
/// now), or `inflight_full` or `waiting_full` (busy).
pub const REFUSAL_HEADER: &str = "x-mach-encoder-refusal";

/// The 503 for a request [`queue_overrun`] refuses. `Retry-After` is when
/// the images ahead of it are projected to drain, in whole seconds rounded
/// up, at most the request's `wait` and at least one: a request that finds
/// nothing ahead is always admitted.
fn queue_overrun_refusal(drain: Duration, wait: Duration) -> Response {
    let seconds = (drain.as_secs() + u64::from(drain.subsec_nanos() > 0))
        .min(wait.as_secs())
        .max(1);
    (
        StatusCode::SERVICE_UNAVAILABLE,
        [
            (RETRY_AFTER, seconds.to_string()),
            (
                HeaderName::from_static(REFUSAL_HEADER),
                "queue_overrun".to_owned(),
            ),
        ],
        "encoder queue runs past the wait",
    )
        .into_response()
}

/// Counts `request`'s new images against the queue, or refuses it when the
/// queue would hold them past `deadline`: admitted, they would be encoded
/// after their router gave up, ahead of requests that fit. Images the store
/// holds or is encoding cost the tower nothing more.
fn admit_new_images(
    service: &Service,
    request: &Ensure,
    slot: &WaitingSlot,
    wait: Duration,
    deadline: tokio::time::Instant,
) -> Option<Response> {
    // Only an item carrying its image can start an encode; one named by key
    // alone that the store lacks is answered without one.
    let mut new: Vec<i64> = request
        .items
        .iter()
        .filter(|item| item.data.is_some())
        .map(|item| item.content_key)
        .filter(|key| !service.store.contains(*key))
        .collect();
    new.sort_unstable();
    new.dedup();
    // A URL's key is known only once it is downloaded, so each counts as new
    // here, unless the rows of the key an image must have are held: no
    // download starts on a queue that would outlast the wait. The reservation
    // recounts the request by its real keys.
    let urls = request
        .items
        .iter()
        .filter(|item| {
            item.url.is_some()
                && (item.is_video()
                    || !item
                        .expected_key
                        .is_some_and(|key| service.store.contains(key)))
        })
        .count();
    let new = new.len() + urls;
    let _admitting = service
        .waiting
        .admitting
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(drain) = queue_overrun(service, new, 0, &[], deadline) {
        return Some(refuse_overrun(service, drain, wait));
    }
    slot.admit(new);
    None
}

/// Names each URL item of `request` by its `expected_key` alone when this
/// replica holds its rows, so a router's retry is answered from the store
/// without a download that may no longer succeed. An item whose rows are not
/// held keeps its URL and downloads as before. A request that arrives with
/// items by key alone is named by key whole or not at all: those items go
/// only beside other held rows.
///
/// Each key is pinned before its URL is dropped, so its rows cannot be
/// evicted before the request is answered with no URL left to download them
/// from; a request not named by key pins nothing. Returns whether the
/// request's held items may go beside its images.
///
/// A clip's rows are held by part, never by the clip's key, and a request
/// with a clip is checked item by item from its bytes, so it names nothing
/// by key: its URL items download as before.
fn by_key_when_held(service: &Service, request: &mut Ensure) -> bool {
    let Ensure {
        request_id, items, ..
    } = request;
    if items.iter().any(Item::is_video) {
        return false;
    }
    let whole = items.iter().any(|item| !item.brings_image());
    let held: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(_, item)| {
            item.data.is_none()
                && item.url.is_some()
                && item
                    .expected_key
                    .is_some_and(|key| service.store.contains(key))
        })
        .map(|(index, _)| index)
        .collect();
    if whole && held.len() < items.iter().filter(|item| item.brings_image()).count() {
        return false;
    }
    for index in held {
        let item = &mut items[index];
        // Rows evicted since the check leave the item its URL.
        if let Some(key) = item.expected_key
            && service.store.pin_if_present(request_id, key) == Ok(true)
        {
            item.url = None;
            item.content_key = key;
        }
    }
    !whole
}

/// Counts a [`queue_overrun`] refusal and answers it.
fn refuse_overrun(service: &Service, drain: Duration, wait: Duration) -> Response {
    let overloaded = &service.counters.overloaded;
    if service.counters.timings.encode_pace().is_some() {
        &overloaded.queue_overrun
    } else {
        &overloaded.queue_cold
    }
    .fetch_add(1, Ordering::Relaxed);
    queue_overrun_refusal(drain, wait)
}

/// When the images ahead would drain, if the tower would finish `new` more
/// images past `deadline`: those queued for it or being encoded and those
/// admitted and not yet queued go first, at its recent encode pace;
/// `own` of the admitted ones are the request's, not ahead of it.
/// `None` when they fit, and when nothing is ahead of them: their own
/// encodes cannot be cut shorter, and refusing a lone request on a cold
/// tower would leave it with no pace to admit it by. Before the tower has
/// timed an encode, a request that finds images ahead is refused once they
/// and its own pass [`COLD_ADMIT_IMAGES`], so a flood on a fresh encoder
/// does not queue unbounded.
fn queue_overrun(
    service: &Service,
    new: usize,
    own: usize,
    reserved: &[(i64, Arc<()>)],
    deadline: tokio::time::Instant,
) -> Option<Duration> {
    if new == 0 {
        return None;
    }
    // Read in handoff order: reservation precedes removing the unreserved
    // charge, and an active encode is charged before leaving the store queue.
    // Released queued images cost no encode time, but a running encode does.
    let unreserved = service
        .waiting
        .unreserved
        .load(Ordering::Acquire)
        .saturating_sub(own);
    let queued = service.store.queued(reserved);
    let active = service.counters.timings.active.load(Ordering::Acquire);
    let ahead = unreserved + queued + active;
    if ahead == 0 {
        return None;
    }
    let Some(pace) = service.counters.timings.encode_pace() else {
        // No pace to measure an overrun by: a placeholder second, the hint's
        // floor.
        return (ahead + new > COLD_ADMIT_IMAGES).then_some(Duration::from_secs(1));
    };
    let times = |images: usize| pace.saturating_mul(u32::try_from(images).unwrap_or(u32::MAX));
    // Headroom, chosen by hand: encode times spread (a flood measured 213 ms
    // at p50 and 425 ms at p90), and a queue planned to end right at the
    // deadline left most of its images late.
    let left = deadline
        .saturating_duration_since(tokio::time::Instant::now())
        .mul_f64(ADMIT_SHARE);
    (times(ahead + new) > left).then(|| times(ahead))
}

fn malformed(error: &JsonRejection) -> Response {
    let status = if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        StatusCode::PAYLOAD_TOO_LARGE
    } else {
        StatusCode::BAD_REQUEST
    };
    (status, error.body_text()).into_response()
}

/// Admits before reading the body, so an overloaded encoder refuses an ensure
/// without first buffering and decoding megabytes of images.
async fn ensure(State(service): State<Arc<Service>>, request: Request<Body>) -> Response {
    // The router's own bound on this call runs from its send, so a wait for
    // handles is measured from here, not from after admission.
    let arrived = tokio::time::Instant::now();
    let refused = &service.counters.overloaded;
    if service.draining.load(Ordering::Acquire) {
        refused.draining.fetch_add(1, Ordering::Relaxed);
        return overloaded("draining");
    }
    if !service.ready.load(Ordering::Acquire) {
        refused.not_ready.fetch_add(1, Ordering::Relaxed);
        return overloaded("not_ready");
    }
    let Ok(permit) = Arc::clone(&service.inflight).try_acquire_owned() else {
        refused.inflight_full.fetch_add(1, Ordering::Relaxed);
        return overloaded("inflight_full");
    };
    // Pairs with the fence in `drain`: either this sees the drain, or the
    // drain sees this permit taken and waits for it.
    fence(Ordering::SeqCst);
    if service.draining.load(Ordering::SeqCst) {
        refused.draining.fetch_add(1, Ordering::Relaxed);
        return overloaded("draining");
    }
    let Ok(body) = to_bytes(request.into_body(), MAX_ENSURE_BYTES).await else {
        return (StatusCode::PAYLOAD_TOO_LARGE, "ensure body too large").into_response();
    };
    let request: Ensure = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    // Timed from here, so the client's upload stays out of the encoder's
    // own latency.
    let parsed = Instant::now();
    service
        .counters
        .ensure_bytes
        .fetch_add(body.len() as u64, Ordering::Relaxed);
    drop(body);
    if request.model != service.model {
        return (
            StatusCode::BAD_REQUEST,
            format!(
                "this encoder serves `{}`, not `{}`",
                service.model, request.model
            ),
        )
            .into_response();
    }
    if request.items.iter().any(Item::is_video) {
        return (StatusCode::BAD_REQUEST, "video requires ensure_ready").into_response();
    }
    let ask = request.handles.clone();
    let request_id = request.request_id.clone();
    let admitting = Arc::clone(&service);
    // The permit goes with admission, so an ensure waiting for its handles
    // never holds up another's admission.
    let admitted = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let results = admit_items(&admitting, &request, parsed);
        tracing::info!(
            accepted = admitting.counters.accepted.load(Ordering::Relaxed),
            rejected = admitting.counters.rejected.load(Ordering::Relaxed),
            hits = admitting.counters.hits.load(Ordering::Relaxed),
            "encoder admission totals",
        );
        results
    })
    .await;
    let Ok((mut results, cache)) = admitted else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    if let (Some(ask), Some(lazy)) = (ask, &service.exporter)
        && lazy.accepts(&ask)
        && let Some(exporter) = built_exporter(lazy).await
    {
        let deadline = arrived + exporter.wait(&ask);
        attach_handles(
            &service,
            &exporter,
            &request_id,
            &ask,
            deadline,
            ("accepted", "rejected"),
            &mut results,
        )
        .await;
    }
    if let Some(histogram) = service.counters.timings.ensure_duration(false, cache) {
        histogram.observe(parsed.elapsed());
    }
    Json(EnsureReply {
        data_endpoint: service.data_endpoint.clone(),
        control_endpoint: service.control_endpoint.clone(),
        results,
    })
    .into_response()
}

/// Waits, up to `deadline`, for each image in `state` to finish encoding,
/// and mints one handle per image whose rows are in registered memory. An
/// image whose encode failed meanwhile takes the `failed` state: on
/// `/ensure`, `rejected`, the one state besides `accepted` every router
/// reads.
async fn attach_handles(
    service: &Service,
    exporter: &Exporter,
    request_id: &str,
    ask: &HandleAsk,
    deadline: tokio::time::Instant,
    (state, failed): (&str, &'static str),
    results: &mut [ItemResult],
) {
    let lease = exporter.lease(ask);
    let mut by_key: HashMap<i64, Option<Option<String>>> = HashMap::new();
    for result in results.iter_mut().filter(|r| r.state == state) {
        let key = result.content_key;
        let outcome = if let Some(outcome) = by_key.get(&key) {
            outcome.clone()
        } else {
            let lookup = tokio::time::timeout_at(deadline, service.store.wait_ready(key)).await;
            let outcome = if let Ok(Lookup::Failed) = lookup {
                None
            } else {
                Some(
                    lookup
                        .ok()
                        .and_then(registered_rows)
                        // `timeout_at` polls the lookup before the clock, so
                        // rows already ready come back past the deadline: an
                        // ensure that sat in admission that long may outlive
                        // its request's settle, and must mint nothing.
                        .filter(|_| tokio::time::Instant::now() < deadline)
                        .and_then(|(meta, span)| {
                            let image = HandleRows {
                                content_key: key,
                                rows: meta.rows,
                                hidden: meta.hidden,
                            };
                            exporter
                                .mint(request_id, &span, image, service.compat, lease)
                                .map(|handle| STANDARD.encode(handle))
                        }),
                )
            };
            by_key.insert(key, outcome.clone());
            outcome
        };
        if let Some(handle) = outcome {
            result.handle = handle;
        } else {
            result.state = failed;
            result.reason = Some("encode failed".to_owned());
        }
    }
}

/// The exporter, built off the async workers on first use.
async fn built_exporter(lazy: &Arc<LazyExporter>) -> Option<Arc<Exporter>> {
    if let Some(exporter) = lazy.get() {
        return Some(Arc::clone(exporter));
    }
    let lazy = Arc::clone(lazy);
    tokio::task::spawn_blocking(move || lazy.get_or_build().cloned())
        .await
        .ok()
        .flatten()
}

/// The rows a finished lookup holds in registered memory.
#[cfg(feature = "rdma")]
fn registered_rows(lookup: Lookup) -> Option<(Meta, Arc<engine_disagg::landing::Span>)> {
    match lookup {
        Lookup::Registered(meta, span) | Lookup::Device(meta, span, _) => Some((meta, span)),
        _ => None,
    }
}

/// Without the `rdma` feature the store keeps no rows in registered memory.
#[cfg(not(feature = "rdma"))]
fn registered_rows(_lookup: Lookup) -> Option<(Meta, Arc<engine_disagg::landing::Span>)> {
    None
}

async fn info(State(service): State<Arc<Service>>) -> Json<Info> {
    Json(Info {
        video_contract: service.video.contract(service.profile),
        decodes_hevc: cfg!(feature = "hevc"),
        model: service.model.clone(),
        compat: hex(&service.compat),
        api_version: 2,
        fetches_urls: service.fetcher.is_some() && service.profile.is_some(),
        holds_by_key: true,
    })
}

fn validate_ready_items(request: &Ensure) -> Option<Response> {
    if request.items.iter().any(|item| {
        item.modality
            .as_deref()
            .is_some_and(|m| m != "video" && m != "image")
            || item.is_video() && !item.brings_image()
    }) {
        return Some(
            (
                StatusCode::BAD_REQUEST,
                "video requires data or url; modality must be image or video",
            )
                .into_response(),
        );
    }
    let mut inline_total = 0usize;
    for item in &request.items {
        if let Some(data) = &item.data {
            let raw = (data.len() / 4)
                .saturating_mul(3)
                .saturating_sub(data.bytes().rev().take_while(|&byte| byte == b'=').count());
            inline_total = inline_total.saturating_add(raw);
            if inline_total > 256 << 20 {
                return Some(
                    (
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "inline media exceeds 256 MiB",
                    )
                        .into_response(),
                );
            }
        }
    }
    None
}

/// Admits a request's images all or nothing and answers once every row is
/// ready, or the request's wait ends. Requests wait in arrival order and hold
/// no pins while they wait, so a full store queues vision work here rather
/// than sending it back to the engines.
///
/// Bounded before the body is read: past `--max-waiting-ensures` requests or
/// `--max-waiting-bytes` of declared bodies the encoder answers 503, so a
/// burst never buffers more images than it was sized for.
#[allow(
    clippy::too_many_lines,
    reason = "one admission lifecycle including media checks and replies"
)]
async fn ensure_ready(
    State(service): State<Arc<Service>>,
    Query(params): Query<ReadyParams>,
    request: Request<Body>,
) -> Response {
    let arrived = tokio::time::Instant::now();
    let refused = &service.counters.overloaded;
    if service.draining.load(Ordering::Acquire) {
        refused.draining.fetch_add(1, Ordering::Relaxed);
        return overloaded("draining");
    }
    if !service.ready.load(Ordering::Acquire) {
        refused.not_ready.fetch_add(1, Ordering::Relaxed);
        return overloaded("not_ready");
    }
    // A body without a length is charged the largest one accepted.
    let declared = request
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(MAX_ENSURE_BYTES as u64);
    let Some(slot) = WaitingSlot::enter(&service, declared) else {
        refused.waiting_full.fetch_add(1, Ordering::Relaxed);
        return overloaded("waiting_full");
    };
    // Pairs with the fence in `drain`, as for `/ensure`'s permit.
    fence(Ordering::SeqCst);
    if service.draining.load(Ordering::SeqCst) {
        refused.draining.fetch_add(1, Ordering::Relaxed);
        return overloaded("draining");
    }
    let wait = params
        .wait_ms
        .map_or(service.waiting.max_wait, Duration::from_millis)
        .min(service.waiting.max_wait);
    let deadline = arrived + wait;
    // A slow upload holds a waiting slot, so it gets no longer than the wait.
    let body =
        match tokio::time::timeout_at(deadline, to_bytes(request.into_body(), MAX_ENSURE_BYTES))
            .await
        {
            Ok(Ok(body)) => body,
            Ok(Err(_)) => {
                return (StatusCode::PAYLOAD_TOO_LARGE, "ensure body too large").into_response();
            }
            Err(_) => {
                return (
                    StatusCode::REQUEST_TIMEOUT,
                    "ensure body not received in time",
                )
                    .into_response();
            }
        };
    let request: Ensure = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let parsed = Instant::now();
    if let Some(refusal) = validate_ready_items(&request) {
        return refusal;
    }
    let mut request = request;
    let mixes = by_key_when_held(&service, &mut request);
    let held = !request.items.is_empty() && request.items.iter().all(|i| !i.brings_image());
    if held {
        &service.ready_counters.held_bytes
    } else {
        &service.ready_counters.image_bytes
    }
    .fetch_add(body.len() as u64, Ordering::Relaxed);
    drop(body);
    if request.model != service.model {
        return (
            StatusCode::BAD_REQUEST,
            format!(
                "this encoder serves `{}`, not `{}`",
                service.model, request.model
            ),
        )
            .into_response();
    }
    if !held && let Some(refusal) = admit_new_images(&service, &request, &slot, wait, deadline) {
        service.ready_counters.observe_wait(arrived.elapsed());
        return refusal;
    }
    let downloaded = match fetch_counted(&service, &mut request, &slot, arrived, deadline).await {
        Ok(downloaded) => downloaded,
        Err(refusal) => return *refusal,
    };
    if request.items.iter().any(Item::is_video) {
        return video::ensure(
            &service,
            request,
            &slot,
            arrived,
            deadline,
            parsed,
            &downloaded,
        )
        .await;
    }
    let ask = request.handles.clone();
    let request_id = request.request_id.clone();
    let (mut results, cache) = if held {
        held_ready(&service, &request, deadline).await
    } else {
        match mixed_ready(&service, request, mixes, &slot, parsed, wait, deadline).await {
            Ok(admitted) => admitted,
            Err(refusal) => return answered(&service, arrived, *refusal),
        }
    };
    if let Some(ask) = ask {
        ready_handles(&service, &request_id, &ask, arrived, deadline, &mut results).await;
    }
    report_downloads(&mut results, &downloaded);
    service.ready_counters.observe_wait(arrived.elapsed());
    if let Some(histogram) = service.counters.timings.ensure_duration(true, cache) {
        histogram.observe(parsed.elapsed());
    }
    ready_reply(&service, results)
}

/// `response`, counted in the wait histogram: a shed after its downloads or
/// at admission is still an answered request, often the slowest kind.
fn answered(service: &Service, arrived: tokio::time::Instant, response: Response) -> Response {
    service.ready_counters.observe_wait(arrived.elapsed());
    response
}

fn ready_reply(service: &Service, results: Vec<ItemResult>) -> Response {
    for result in &results {
        count_outcome(
            &service.ready_counters,
            &service.counters.rejected,
            result.state,
        );
    }
    Json(ReadyReply {
        data_endpoint: service.data_endpoint.clone(),
        control_endpoint: service.control_endpoint.clone(),
        compat: hex(&service.compat),
        results,
    })
    .into_response()
}

/// Why [`fetch_urls`] answered the request without admitting it.
enum Unfetched {
    /// Per-item results: one item's typed rejection, or every item timed out.
    Reply(Vec<ItemResult>),
    /// A refusal of the whole request, before any reply body.
    Response(Box<Response>),
}

impl Unfetched {
    fn into_response(self, service: &Service, downloaded: &[Option<u64>]) -> Response {
        match self {
            Unfetched::Reply(mut results) => {
                report_downloads(&mut results, downloaded);
                ready_reply(service, results)
            }
            Unfetched::Response(response) => *response,
        }
    }
}

/// Downloads `request`'s URL items, with the bytes each brought, or the
/// answer to a request whose download failed.
async fn fetch_counted(
    service: &Arc<Service>,
    request: &mut Ensure,
    slot: &Arc<WaitingSlot>,
    arrived: tokio::time::Instant,
    deadline: tokio::time::Instant,
) -> Result<Vec<Option<u64>>, Box<Response>> {
    let fetched = fetch_urls(service, request, slot, deadline).await;
    let downloaded = downloaded_bytes(request);
    if let Err(refusal) = fetched {
        // Nothing of the request was admitted: none of its images is pending.
        slot.expect(0);
        return Err(Box::new(answered(
            service,
            arrived,
            refusal.into_response(service, &downloaded),
        )));
    }
    Ok(downloaded)
}

/// Puts each item's downloaded bytes on its result: results follow the
/// request's items, one each.
fn report_downloads(results: &mut [ItemResult], downloaded: &[Option<u64>]) {
    for (result, bytes) in results.iter_mut().zip(downloaded) {
        result.downloaded_bytes = *bytes;
    }
}

/// How one URL item's download failed.
enum UrlFailure {
    /// The image's own fault: its typed code and a client-safe reason.
    Rejected(&'static str, String),
    /// `--max-waiting-bytes` was reached: the encoder's load, not the image.
    Overloaded,
    /// The request's wait ran out first.
    TimedOut,
    /// Stopped because a sibling failed first.
    Cancelled,
    /// The download task itself failed: the encoder's fault, which another
    /// replica may not share.
    Internal,
}

/// Whether `next` is the failure to report instead of `first`, the one kept
/// so far. A cancelled sibling says nothing of its own, and the client's own
/// fault outranks the encoder's: a panicked download joined first must not
/// hide a sibling's 404 behind a retryable "failed".
fn replaces(first: Option<&UrlFailure>, next: &UrlFailure) -> bool {
    match first {
        None | Some(UrlFailure::Cancelled) => true,
        Some(UrlFailure::Internal) => matches!(next, UrlFailure::Rejected(..)),
        Some(_) => false,
    }
}

/// Downloads every URL item of `request` and keys it, at most
/// [`REQUEST_FETCHES`] at once, each piece charged to the request's waiting
/// slot as it arrives. The first failure stops the rest and answers the
/// request: nothing is reserved or pinned before every image is keyed.
#[allow(
    clippy::too_many_lines,
    reason = "bounded concurrent downloads share cancellation and byte accounting"
)]
async fn fetch_urls(
    service: &Arc<Service>,
    request: &mut Ensure,
    slot: &Arc<WaitingSlot>,
    deadline: tokio::time::Instant,
) -> Result<(), Unfetched> {
    if request.items.iter().all(|item| item.url.is_none()) {
        return Ok(());
    }
    let fetcher = url_fetcher_of(service, request)?;
    let video_cap = match service
        .profile
        .map_or(256 << 20, multimodal::Profile::max_video_bytes)
    {
        0 => u64::MAX,
        cap => cap,
    };
    let budget = Arc::new(RequestBudget::of(request, video_cap));
    let stop = Arc::new(AtomicBool::new(false));
    let limit = Arc::new(Semaphore::new(REQUEST_FETCHES));
    let mut downloads = tokio::task::JoinSet::new();
    for (index, item) in request.items.iter().enumerate() {
        let Some(url) = item.url.clone() else {
            continue;
        };
        let (fetcher, stop, limit, slot, budget) = (
            Arc::clone(&fetcher),
            Arc::clone(&stop),
            Arc::clone(&limit),
            Arc::clone(slot),
            Arc::clone(&budget),
        );
        let video = item.is_video();
        let cap = service
            .profile
            .map_or(if video { 256 << 20 } else { 64 << 20 }, |profile| {
                if video {
                    profile.max_video_bytes()
                } else if profile.max_image_bytes() == 0 {
                    64 << 20
                } else {
                    profile.max_image_bytes()
                }
            });
        let service = Arc::clone(service);
        downloads.spawn(async move {
            let Ok(_permit) = limit.acquire_owned().await else {
                return (index, Err(UrlFailure::Cancelled));
            };
            let observer = Arc::clone(&service);
            let download = tokio::task::spawn_blocking(move || {
                let outcome = fetch_one(
                    fetcher.as_ref(),
                    &url,
                    Charges {
                        slot: &slot,
                        budget: &budget,
                        received: &service.counters.fetches.bytes,
                    },
                    deadline.into_std(),
                    &stop,
                    video,
                    cap,
                );
                if outcome.is_err() {
                    stop.store(true, Ordering::Release);
                }
                service.counters.fetches.observe(&outcome);
                outcome
            })
            .await
            .unwrap_or_else(|_panicked| {
                let failed = Err(UrlFailure::Internal);
                observer.counters.fetches.observe(&failed);
                failed
            });
            (index, download)
        });
    }
    let mut failed: Option<(usize, UrlFailure)> = None;
    loop {
        let next = match tokio::time::timeout_at(deadline, downloads.join_next()).await {
            Ok(Some(Ok(next))) => next,
            Ok(Some(Err(_))) => (usize::MAX, Err(UrlFailure::Internal)),
            Ok(None) => break,
            Err(_) => (usize::MAX, Err(UrlFailure::TimedOut)),
        };
        match next {
            (index, Ok(bytes)) => {
                if let Some(item) = request.items.get_mut(index) {
                    item.fetched = Some(bytes);
                }
            }
            // A sibling stopped by another's failure says nothing of its own,
            // whichever of the two is joined first.
            (_, Err(UrlFailure::Cancelled))
                if failed
                    .as_ref()
                    .is_some_and(|(_, first)| !matches!(first, UrlFailure::Cancelled)) => {}
            (index, Err(failure)) => {
                stop.store(true, Ordering::Release);
                let timed_out = matches!(failure, UrlFailure::TimedOut);
                if replaces(failed.as_ref().map(|(_, first)| first), &failure) {
                    failed = Some((index, failure));
                }
                if timed_out {
                    break;
                }
            }
        }
    }
    // Downloads still running keep their share of the slot until they see
    // the stop.
    downloads.detach_all();
    if let Some((index, failure)) = failed {
        return Err(unfetched(service, request, index, failure));
    }
    key_downloads(service, request)
}

/// Each checked image's header dimensions and rows, by its key; none for an
/// image sized by its router's rows, whose header was not read here.
fn facts_of(checked: &[Checked]) -> HashMap<i64, (u32, u32, u32)> {
    checked
        .iter()
        .filter(|c| c.width > 0 && c.height > 0)
        .map(|c| {
            let rows = u32::try_from(c.meta.rows).unwrap_or(u32::MAX);
            (c.key, (c.width, c.height, rows))
        })
        .collect()
}

/// The bytes each of `request`'s items downloaded, by position: `None` for an
/// item not sent by URL or not downloaded whole.
fn downloaded_bytes(request: &Ensure) -> Vec<Option<u64>> {
    request
        .items
        .iter()
        .map(|item| {
            item.url
                .as_ref()
                .and(item.fetched.as_ref())
                .map(|bytes| bytes.len() as u64)
        })
        .collect()
}

/// What one download charges each received piece to.
#[derive(Clone, Copy)]
struct Charges<'a> {
    /// The waiting set's byte bound, shared by every request.
    slot: &'a WaitingSlot,
    /// The request's own byte budget.
    budget: &'a RequestBudget,
    /// Every byte received, whole download or not.
    received: &'a AtomicU64,
}

/// One ensure's router budget for inline and downloaded media together,
/// within the ensure-body bound widened by each video's own byte cap, which
/// the item check already holds every clip to.
struct RequestBudget {
    cap: u64,
    used: AtomicU64,
}

impl RequestBudget {
    /// `video_cap` is the model's per-video byte cap, `u64::MAX` when it
    /// has none.
    fn of(request: &Ensure, video_cap: u64) -> Self {
        let videos = request.items.iter().filter(|item| item.is_video()).count() as u64;
        let limit = ENSURE_REQUEST_BYTES.saturating_add(videos.saturating_mul(video_cap));
        let cap = request
            .budget_bytes
            .map_or(limit, |budget| budget.min(limit));
        // An inline image travels base64: four characters to three bytes,
        // less a byte for each `=` of padding.
        let inline: u64 = request
            .items
            .iter()
            .filter_map(|item| item.data.as_ref())
            .map(|data| {
                let padding = data.bytes().rev().take_while(|byte| *byte == b'=').count();
                (data.len() as u64 / 4 * 3).saturating_sub(padding as u64)
            })
            .sum();
        Self {
            cap,
            used: AtomicU64::new(inline),
        }
    }

    /// Charges `bytes`, or `false` when they take the request past its cap.
    fn charge(&self, bytes: u64) -> bool {
        self.used
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|total| *total <= self.cap)
            })
            .is_ok()
    }
}

/// The downloader for `request`'s URL items, or why it gets none.
fn url_fetcher_of(service: &Service, request: &Ensure) -> Result<Arc<dyn UrlFetcher>, Unfetched> {
    if service.video.contract(service.profile) == 0
        && let Some(index) = request
            .items
            .iter()
            .position(|item| item.is_video() && item.url.is_some())
    {
        return Err(Unfetched::Reply(rejected_at(
            request,
            index,
            Some("invalid_video_format"),
            "this encoder does not serve video".into(),
        )));
    }
    // Which of the two is the image would be a guess.
    if let Some(index) = request
        .items
        .iter()
        .position(|item| item.url.is_some() && item.data.is_some())
    {
        return Err(Unfetched::Reply(rejected_at(
            request,
            index,
            None,
            "an item carries both media bytes and a URL".to_owned(),
        )));
    }
    service
        .fetcher
        .clone()
        .filter(|_| service.profile.is_some())
        .ok_or_else(|| {
            Unfetched::Response(Box::new(
                (
                    StatusCode::BAD_REQUEST,
                    "this encoder does not download media URLs",
                )
                    .into_response(),
            ))
        })
}

/// The answer to a request whose download of item `index` failed.
fn unfetched(service: &Service, request: &Ensure, index: usize, failure: UrlFailure) -> Unfetched {
    match failure {
        UrlFailure::Overloaded => {
            service
                .counters
                .overloaded
                .waiting_full
                .fetch_add(1, Ordering::Relaxed);
            Unfetched::Response(Box::new(overloaded("waiting_full")))
        }
        UrlFailure::Internal => Unfetched::Reply(every_item(
            request,
            "failed",
            Some("downloading media failed in the encoder"),
        )),
        UrlFailure::TimedOut | UrlFailure::Cancelled => Unfetched::Reply(every_item(
            request,
            "timeout",
            Some("downloading the media outlasted the wait"),
        )),
        UrlFailure::Rejected(code, reason) => {
            let code = if request.items.get(index).is_some_and(Item::is_video) {
                video::video_code(code)
            } else {
                code
            };
            Unfetched::Reply(rejected_at(request, index, Some(code), reason))
        }
    }
}

/// Every item `rejected`: the one at `index` for `reason`, under `code`, the
/// rest for its sake. Nothing was admitted, so nothing is pinned.
fn rejected_at(
    request: &Ensure,
    index: usize,
    code: Option<&'static str>,
    reason: String,
) -> Vec<ItemResult> {
    let mut reason = Some(reason);
    request
        .items
        .iter()
        .enumerate()
        .map(|(at, item)| ItemResult {
            content_key: item.content_key,
            state: "rejected",
            reason: if at == index {
                reason.take()
            } else {
                Some(SIBLING_REJECTED.to_owned())
            },
            code: code.filter(|_| at == index),
            ..ItemResult::default()
        })
        .collect()
}

/// The reason an item is refused only because another of its request was,
/// which routers read to find the item at fault.
const SIBLING_REJECTED: &str = "another item was rejected";

/// Keys each downloaded image under its layout hint, refusing one whose key
/// is not the router's `expected_key`.
fn key_downloads(service: &Service, request: &mut Ensure) -> Result<(), Unfetched> {
    for index in 0..request.items.len() {
        let Some(item) = request.items.get(index).filter(|item| item.url.is_some()) else {
            continue;
        };
        let refusal = match item.hint(service.profile) {
            Err(reason) => (None, reason),
            Ok(hint) => match item.fetched.as_deref() {
                // The encoder's own slip, which no code may blame on the image.
                None => (None, "the media was not downloaded".to_owned()),
                Some(bytes) => {
                    let key = multimodal::content_key(bytes, hint.content_key_tier(item.kind()));
                    if item.expected_key.is_some_and(|expected| expected != key) {
                        (
                            Some(codes::MEDIA_CHANGED),
                            "the media behind the URL changed".to_owned(),
                        )
                    } else {
                        if let Some(item) = request.items.get_mut(index) {
                            item.content_key = key;
                        }
                        continue;
                    }
                }
            },
        };
        return Err(Unfetched::Reply(rejected_at(
            request, index, refusal.0, refusal.1,
        )));
    }
    Ok(())
}

/// Downloads one image or video, ending a margin before the request's
/// `deadline` (see [`FETCH_REPLY_MARGIN`]). The fetcher refuses a declared
/// length over the cap before the body; this refuses a body whose first
/// bytes are no image container. The reasons name neither the host nor the
/// SSRF guard.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "one metered download maps each stopping condition to its typed error"
)]
fn fetch_one(
    fetcher: &dyn UrlFetcher,
    url: &str,
    charges: Charges<'_>,
    deadline: Instant,
    stop: &AtomicBool,
    video: bool,
    cap: u64,
) -> Result<Vec<u8>, UrlFailure> {
    let kind = if video { "video" } else { "image" };
    let scheme = url.split_once("://").map(|(scheme, _)| scheme);
    if !scheme.is_some_and(|scheme| {
        scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
    }) {
        return Err(UrlFailure::Rejected(
            codes::INVALID_IMAGE_URL,
            format!("the {kind} URL is not an http or https URL"),
        ));
    }
    // Measured here, where the blocking work starts, so a download that
    // queued behind others is not charged to its origin.
    if stop.load(Ordering::Acquire) {
        return Err(UrlFailure::Cancelled);
    }
    let left = deadline.saturating_duration_since(Instant::now());
    let window = left.saturating_sub(FETCH_REPLY_MARGIN.min(left / 4));
    if window < MIN_FETCH_WINDOW {
        return Err(UrlFailure::TimedOut);
    }
    let bound = Instant::now() + window;
    let mut head: Vec<u8> = Vec::with_capacity(SNIFF_BYTES);
    // The tighter of the item's own cap and the fetcher's, `0` being none.
    let cap = [cap, fetcher.max_bytes()]
        .into_iter()
        .filter(|cap| *cap > 0)
        .min()
        .unwrap_or(u64::MAX);
    let mut kept = 0u64;
    let (mut not_image, mut over_cap, mut over_budget, mut over_request) =
        (false, false, false, false);
    let download = fetcher.fetch(url, bound, &|| stop.load(Ordering::Acquire), &mut |piece| {
        let len = piece.len() as u64;
        charges.received.fetch_add(len, Ordering::Relaxed);
        if stop.load(Ordering::Acquire) {
            return false;
        }
        if !video && head.len() < SNIFF_BYTES {
            let room = SNIFF_BYTES - head.len();
            head.extend_from_slice(piece.get(..room).unwrap_or(piece));
            if head.len() == SNIFF_BYTES && multimodal::image_format(&head).is_err() {
                not_image = true;
                return false;
            }
        }
        // The item's own cap is checked first, so a body that streams past
        // it is `image_too_large` as a declared one is, not the request's.
        kept = kept.saturating_add(len);
        if kept > cap {
            over_cap = true;
            return false;
        }
        if !charges.budget.charge(len) {
            over_request = true;
            return false;
        }
        if !charges.slot.charge(len) {
            over_budget = true;
            return false;
        }
        true
    });
    let not_an_image = || {
        UrlFailure::Rejected(
            codes::INVALID_IMAGE_FORMAT,
            format!("the URL's body is not an {kind} this model reads"),
        )
    };
    let too_large = || {
        UrlFailure::Rejected(
            codes::IMAGE_TOO_LARGE,
            format!("the {kind} is over the model's per-{kind} size cap"),
        )
    };
    match download {
        Ok(bytes) if !video && multimodal::image_format(&bytes).is_err() => Err(not_an_image()),
        Ok(bytes) => Ok(bytes),
        Err(FetchError::Refused) if over_cap => Err(too_large()),
        Err(FetchError::Refused) if over_request => Err(UrlFailure::Rejected(
            codes::MEDIA_OVER_BUDGET,
            "the request's media together are over its byte budget".to_owned(),
        )),
        Err(FetchError::Refused) if over_budget => Err(UrlFailure::Overloaded),
        Err(FetchError::Refused) if not_image => Err(not_an_image()),
        // The request's own wait stopped the fetch: the encoder ran out of
        // time, not the origin, and no sibling stopped it. A fetch that ran
        // out its own bound ends a margin earlier, as the origin's timeout.
        Err(FetchError::Refused | FetchError::TimedOut(_))
            if Instant::now() + DEADLINE_SLACK >= deadline =>
        {
            Err(UrlFailure::TimedOut)
        }
        Err(FetchError::Refused) => Err(UrlFailure::Cancelled),
        Err(FetchError::Status(status)) => Err(UrlFailure::Rejected(
            codes::IMAGE_FETCH_STATUS,
            format!("the {kind} URL answered HTTP {status}"),
        )),
        Err(FetchError::TimedOut(_)) => Err(UrlFailure::Rejected(
            codes::IMAGE_FETCH_TIMEOUT,
            format!("the {kind} URL did not answer in time"),
        )),
        Err(FetchError::ExceedsCap) => Err(too_large()),
        Err(FetchError::InvalidUrl(_) | FetchError::UnsupportedScheme) => {
            Err(UrlFailure::Rejected(
                codes::INVALID_IMAGE_URL,
                format!("the {kind} URL is not a valid http or https URL"),
            ))
        }
        // The encoder's own fault: another replica may fetch the same URL.
        Err(FetchError::Local(error)) => {
            tracing::warn!(error, "image URL download could not run");
            Err(UrlFailure::Internal)
        }
        Err(FetchError::Empty) => Err(UrlFailure::Rejected(
            codes::IMAGE_FETCH_FAILED,
            format!("the {kind} URL returned no bytes"),
        )),
        Err(
            error @ (FetchError::Fetch(_)
            | FetchError::Blocked(_)
            | FetchError::Unreachable(_)
            | FetchError::NoFetcher
            | FetchError::NotDataUrl
            | FetchError::MalformedDataUrl
            | FetchError::Base64
            | FetchError::PercentDecode),
        ) => {
            // The detail stays in the log: a blocked address must read to the
            // client as any other failure to connect.
            tracing::info!(?error, kind, "media URL download failed");
            Err(UrlFailure::Rejected(
                codes::IMAGE_FETCH_FAILED,
                format!("the {kind} URL could not be fetched"),
            ))
        }
    }
}

/// The typed code of a preprocessing failure that is the image's own fault.
/// Its header was read already, so most are the pixels'.
fn preprocess_code(error: &PreprocessError) -> &'static str {
    match error {
        PreprocessError::TooLarge(_) => codes::IMAGE_TOO_LARGE,
        PreprocessError::UnsupportedFormat
        | PreprocessError::UnsupportedVideoCodec(_)
        | PreprocessError::Layout(_) => codes::INVALID_IMAGE_FORMAT,
        PreprocessError::Decode(_)
        | PreprocessError::Resize(_)
        | PreprocessError::Clip(_)
        | PreprocessError::Internal(_)
        | PreprocessError::Backend(_)
        | PreprocessError::Config(_) => codes::INVALID_IMAGE_DATA,
    }
}

/// How close to the request's deadline a fetch timeout counts as the
/// request's wait running out rather than the origin's slowness.
const DEADLINE_SLACK: Duration = Duration::from_millis(50);

/// Pins each item's rows for `request` if this replica still holds them,
/// stored or encoding, and waits for them: no image bytes came, so rows it
/// does not hold are answered `unheld`, for the router to leave the engine
/// pulling by endpoint. Whatever was pinned is unpinned by the release.
async fn held_ready(
    service: &Service,
    request: &Ensure,
    deadline: tokio::time::Instant,
) -> (Vec<ItemResult>, Cache) {
    let results = held_rows(service, request, deadline).await;
    // Held only once ready: a pinned row that fails or outlasts the wait
    // leaves the request partial or untimed, not a hit.
    count_held_hits(service, &results);
    let outcomes: HashMap<i64, &str> = results.iter().map(|r| (r.content_key, r.state)).collect();
    let ready_keys = outcomes.values().filter(|state| **state == "ready").count();
    let other_keys = outcomes.len() - ready_keys;
    (results, Cache::of(ready_keys, 0, other_keys))
}

/// Counts each distinct key named alone whose rows came back ready as a hit,
/// as the cache label counts them: only rows this replica held can be ready
/// without their image.
fn count_held_hits(service: &Service, results: &[ItemResult]) {
    let ready: HashSet<i64> = results
        .iter()
        .filter(|r| r.state == "ready")
        .map(|r| r.content_key)
        .collect();
    service
        .counters
        .hits
        .fetch_add(ready.len() as u64, Ordering::Relaxed);
}

/// What each of `request`'s held rows came to, uncounted.
///
/// Every key is pinned and subscribed before any wait, so a rejection that
/// lands while an earlier key settles still answers `rejected`.
async fn held_rows(
    service: &Service,
    request: &Ensure,
    deadline: tokio::time::Instant,
) -> Vec<ItemResult> {
    let keys: Vec<i64> = request.items.iter().map(|item| item.content_key).collect();
    let mut outcomes: HashMap<i64, Settled> = HashMap::new();
    match service.store.pin_all_settling(&request.request_id, &keys) {
        Ok(mut settling) => {
            for &key in &keys {
                if outcomes.contains_key(&key) {
                    continue;
                }
                let outcome = match settling.remove(&key) {
                    Some(subscribed) => settle(Some(subscribed), deadline).await,
                    None => ("unheld", None, None),
                };
                outcomes.insert(key, outcome);
            }
        }
        Err(_) => {
            for &key in &keys {
                outcomes.insert(key, ("failed", None, None));
            }
        }
    }
    request
        .items
        .iter()
        .map(|item| {
            let (state, reason, code) = outcomes[&item.content_key].clone();
            ItemResult {
                content_key: item.content_key,
                state,
                code,
                reason,
                ..ItemResult::default()
            }
        })
        .collect()
}

/// Answers a request that brings images beside URL items named by key: the
/// images are admitted as a request of their own while the held rows settle,
/// both under the one deadline, and each item is answered at its place in
/// the request, as the router reads them. Images not all made ready answer
/// at once, the held items with them: rejected for a rejected image's sake,
/// otherwise `timeout` for a row not yet settled. A
/// request with no held item, or one whose items may not mix, is admitted
/// whole.
async fn mixed_ready(
    service: &Arc<Service>,
    request: Ensure,
    mixes: bool,
    slot: &Arc<WaitingSlot>,
    received: Instant,
    wait: Duration,
    deadline: tokio::time::Instant,
) -> Result<(Vec<ItemResult>, Cache), Box<Response>> {
    if !mixes || request.items.iter().all(Item::brings_image) {
        return admit_ready(service, request, slot, received, wait, deadline).await;
    }
    let Ensure {
        request_id,
        model,
        items,
        handles,
        budget_bytes,
    } = request;
    let brings: Vec<bool> = items.iter().map(Item::brings_image).collect();
    let (image_items, held_items) = items.into_iter().partition(Item::brings_image);
    let held = Ensure {
        request_id: request_id.clone(),
        model: model.clone(),
        items: held_items,
        handles: None,
        budget_bytes: None,
    };
    let images = Ensure {
        request_id,
        model,
        items: image_items,
        handles,
        budget_bytes,
    };
    let settling = held_rows(service, &held, deadline);
    let admitting = admit_ready(service, images, slot, received, wait, deadline);
    tokio::pin!(settling, admitting);
    // The held rows' pins outlive their dropped wait until the release.
    let (held_results, admitted) = tokio::select! {
        biased;
        held_results = &mut settling => (Some(held_results), admitting.await),
        admitted = &mut admitting => {
            let all_ready = admitted
                .as_ref()
                .is_ok_and(|(results, _)| results.iter().all(|r| r.state == "ready"));
            if all_ready {
                (Some(settling.await), admitted)
            } else {
                (None, admitted)
            }
        }
    };
    let (image_results, image_cache) = admitted?;
    // An unsettled row is not this replica's failure, so it reads as a wait.
    let mut held_results = held_results.unwrap_or_else(|| {
        held.items
            .iter()
            .map(|item| ItemResult {
                content_key: item.content_key,
                state: "timeout",
                ..ItemResult::default()
            })
            .collect()
    });
    if image_results.iter().any(|r| r.state == "rejected") {
        for result in &mut held_results {
            result.state = "rejected";
            result.reason = Some(SIBLING_REJECTED.to_owned());
            result.code = None;
        }
    }
    // Counted even when the images were refused whole (`too_large`,
    // `timeout`) and the request goes unlabeled: the rows were still held.
    count_held_hits(service, &held_results);
    let all_held = held_results.iter().all(|r| r.state == "ready");
    let cache = match image_cache {
        Cache::Hit if all_held => Cache::Hit,
        Cache::Hit | Cache::Partial => Cache::Partial,
        other => other,
    };
    let (mut held_results, mut image_results) =
        (held_results.into_iter(), image_results.into_iter());
    let results: Option<Vec<ItemResult>> = brings
        .into_iter()
        .map(|image| {
            if image {
                image_results.next()
            } else {
                held_results.next()
            }
        })
        .collect();
    match results {
        Some(results) if held_results.next().is_none() && image_results.next().is_none() => {
            Ok((results, cache))
        }
        _ => Err(Box::new(
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "an item was answered out of place",
            )
                .into_response(),
        )),
    }
}

/// Mints a handle per image of an `ensure_ready` that asked for them, once
/// every image is ready and before its deadline: a reply that is not all
/// ready is one the router releases, so it leases nothing.
///
/// Minted only within [`Exporter::mint_window`] of the request's arrival
/// too, so a release that settled it while it waited is still remembered:
/// rows that took longer get no handle, and the engine pulls them.
async fn ready_handles(
    service: &Service,
    request_id: &str,
    ask: &HandleAsk,
    arrived: tokio::time::Instant,
    deadline: tokio::time::Instant,
    results: &mut [ItemResult],
) {
    let Some(lazy) = &service.exporter else {
        return;
    };
    if !lazy.accepts(ask) || results.is_empty() || results.iter().any(|r| r.state != "ready") {
        return;
    }
    let Some(exporter) = built_exporter(lazy).await else {
        return;
    };
    let deadline = deadline.min(arrived + exporter.mint_window());
    attach_handles(
        service,
        &exporter,
        request_id,
        ask,
        deadline,
        ("ready", "failed"),
        results,
    )
    .await;
}

/// The image `item` carries, decoded.
fn item_bytes(item: &Item) -> Result<Vec<u8>, String> {
    let data = item.data.as_deref().ok_or(
        "the item carries no media; items by key alone go only in an ensure_ready of their own",
    )?;
    STANDARD.decode(data).map_err(|e| e.to_string())
}

/// An item whose key and header checked out, sized before preprocessing.
struct Checked {
    key: i64,
    bytes: Vec<u8>,
    hint: LayoutHint,
    meta: Meta,
    len: usize,
    /// The header's dimensions, which the reply reports with the row count.
    width: u32,
    height: u32,
}

/// Why [`check_item`] refused an item: for the image's own fault, with its
/// typed code where it has one, or for the encoder's, which another replica
/// may not share.
enum Unchecked {
    Rejected(Option<&'static str>, String),
    Failed(String),
}

/// Decodes `item` (or takes its download), checks its key, and sizes its rows
/// by the router's count or from the image header, as an engine sizes a pull.
fn check_item(service: &Service, item: &mut Item) -> Result<Checked, Unchecked> {
    // First, so a hint this encoder cannot judge without a layout is not
    // blamed on the client.
    let profile = service.profile.ok_or_else(|| {
        Unchecked::Failed("this encoder has no image layout to size rows by".into())
    })?;
    let rejected = |reason| Unchecked::Rejected(None, reason);
    let format = |reason: String| Unchecked::Rejected(Some(codes::INVALID_IMAGE_FORMAT), reason);
    // A download was keyed from these same bytes as it landed.
    let (bytes, hint) = if let Some(bytes) = item.fetched.take() {
        let hint = item.hint(service.profile).map_err(rejected)?;
        (bytes, hint)
    } else if let Some(rows) = item.tokens.filter(|rows| *rows > 0) {
        // The router read the header, so its rows skip that read. The key is
        // still checked, since the shared store serves rows by key alone.
        let bytes = item_bytes(item).map_err(rejected)?;
        let hint = item
            .hint_and_key(&bytes, service.profile)
            .map_err(rejected)?;
        return checked(service, item, bytes, hint, rows, (0, 0));
    } else {
        let bytes = item_bytes(item).map_err(rejected)?;
        let hint = item
            .hint_and_key(&bytes, service.profile)
            .map_err(rejected)?;
        (bytes, hint)
    };
    let (width, height) =
        multimodal::image_dimensions(&bytes).map_err(|e| format(e.to_string()))?;
    let rows = profile
        .image_layout(width, height, hint.max_long_side_pixel())
        .map_err(|e| format(e.to_string()))?
        .token_count;
    checked(service, item, bytes, hint, rows, (width, height))
}

/// `item`'s image, sized to `rows` of the tower's width.
fn checked(
    service: &Service,
    item: &Item,
    bytes: Vec<u8>,
    hint: LayoutHint,
    rows: u32,
    (width, height): (u32, u32),
) -> Result<Checked, Unchecked> {
    if item.data.is_some() && bytes.len() > 64 << 20 {
        return Err(Unchecked::Rejected(
            Some(codes::IMAGE_TOO_LARGE),
            "inline image exceeds 64 MiB".into(),
        ));
    }
    let meta = Meta {
        dtype: DTYPE_BF16,
        rows: u64::from(rows),
        hidden: service.hidden as u64,
        compat: [0; 32],
    };
    let len = meta
        .byte_len()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| Unchecked::Failed("embedding too large".into()))?;
    Ok(Checked {
        key: item.content_key,
        bytes,
        hint,
        meta,
        len,
        width,
        height,
    })
}

fn every_item(request: &Ensure, state: &'static str, reason: Option<&str>) -> Vec<ItemResult> {
    request
        .items
        .iter()
        .map(|item| ItemResult {
            content_key: item.content_key,
            state,
            reason: reason.map(str::to_owned),
            ..ItemResult::default()
        })
        .collect()
}

/// Checks every item off the runtime, or answers each `timeout` when that
/// outlasts the request's wait.
///
/// The check owns the request's images until it ends, so its charge must
/// outlive a `timeout` reply.
async fn check_items<T: Send + 'static>(
    service: &Arc<Service>,
    request: Ensure,
    slot: &Arc<WaitingSlot>,
    deadline: tokio::time::Instant,
    check: fn(&Service, &mut Item) -> Result<T, Unchecked>,
    timeout_reason: &'static str,
) -> Result<(Ensure, Vec<Result<T, Unchecked>>), Vec<ItemResult>> {
    let keys: Vec<i64> = request.items.iter().map(|i| i.content_key).collect();
    let shared = Arc::clone(service);
    let slot = Arc::clone(slot);
    let task = tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let mut request = request;
        let checked: Vec<_> = request
            .items
            .iter_mut()
            .map(|item| check(&shared, item))
            .collect();
        (request, checked)
    });
    checked_items(task, keys, deadline, timeout_reason).await
}

async fn checked_items<T: Send + 'static>(
    task: tokio::task::JoinHandle<(Ensure, Vec<Result<T, Unchecked>>)>,
    keys: Vec<i64>,
    deadline: tokio::time::Instant,
    timeout_reason: &'static str,
) -> Result<(Ensure, Vec<Result<T, Unchecked>>), Vec<ItemResult>> {
    let checked = tokio::time::timeout_at(deadline, task).await;
    match checked {
        Ok(Ok(checked)) => Ok(checked),
        Ok(Err(error)) => {
            tracing::error!(%error, "image header check failed");
            Err(keys
                .into_iter()
                .map(|content_key| ItemResult {
                    content_key,
                    state: "failed",
                    reason: Some("image header check failed".into()),
                    ..ItemResult::default()
                })
                .collect())
        }
        Err(_) => Err(keys
            .into_iter()
            .map(|content_key| ItemResult {
                content_key,
                state: "timeout",
                reason: Some(timeout_reason.into()),
                ..ItemResult::default()
            })
            .collect()),
    }
}

async fn reserve_ready(
    service: &Service,
    request: &Ensure,
    sizes: &[(i64, usize)],
    deadline: tokio::time::Instant,
) -> Result<Reservation, AdmitError> {
    let reservation = service
        .store
        .reserve_all(&request.request_id, sizes, deadline)
        .await?;
    Ok(reservation)
}

async fn admit_ready(
    service: &Arc<Service>,
    request: Ensure,
    slot: &Arc<WaitingSlot>,
    received: Instant,
    wait: Duration,
    deadline: tokio::time::Instant,
) -> Result<(Vec<ItemResult>, Cache), Box<Response>> {
    let (request, checked) = match check_items(
        service,
        request,
        slot,
        deadline,
        check_item,
        "checking the images outlasted the wait",
    )
    .await
    {
        Ok(checked) => checked,
        Err(timed_out) => return Ok((timed_out, Cache::None)),
    };
    // The encoder's own fault fails the whole request, so the router tries
    // another replica rather than blaming the client.
    if let Some(reason) = checked.iter().find_map(|c| match c {
        Err(Unchecked::Failed(reason)) => Some(reason.clone()),
        _ => None,
    }) {
        return Ok((every_item(&request, "failed", Some(&reason)), Cache::None));
    }
    if checked.iter().any(Result::is_err) {
        let results = request
            .items
            .iter()
            .zip(checked)
            .map(|(item, checked)| {
                let (code, reason) = match checked {
                    Err(Unchecked::Rejected(code, reason)) => (code, reason),
                    _ => (None, SIBLING_REJECTED.into()),
                };
                ItemResult {
                    content_key: item.content_key,
                    state: "rejected",
                    reason: Some(reason),
                    code,
                    ..ItemResult::default()
                }
            })
            .collect();
        return Ok((results, Cache::None));
    }
    let checked: Vec<Checked> = checked.into_iter().flatten().collect();
    let facts = facts_of(&checked);
    let with_facts = |mut results: Vec<ItemResult>| {
        for result in &mut results {
            if let Some(&(width, height, tokens)) = facts.get(&result.content_key) {
                (result.width, result.height, result.tokens) =
                    (Some(width), Some(height), Some(tokens));
            }
        }
        results
    };
    let sizes: Vec<(i64, usize)> = checked.iter().map(|c| (c.key, c.len)).collect();
    let mut reservation = match reserve_ready(service, &request, &sizes, deadline).await {
        Ok(reservation) => reservation,
        Err(AdmitError::TooLarge) => {
            let results = every_item(&request, "too_large", Some("request exceeds the store"));
            return Ok((with_facts(results), Cache::None));
        }
        Err(AdmitError::Timeout) => {
            let results = every_item(&request, "timeout", Some("waited for store room"));
            return Ok((with_facts(results), Cache::None));
        }
        Err(other) => {
            let results = every_item(&request, "failed", Some(&other.to_string()));
            return Ok((with_facts(results), Cache::None));
        }
    };
    if let Some(refusal) = admit_unexpected(service, &request, &reservation, slot, wait, deadline) {
        return Err(Box::new(refusal));
    }
    slot.reserved();
    let queued = reservation.new.len();
    let held = reservation.hits.len();
    service
        .counters
        .hits
        .fetch_add(held as u64, Ordering::Relaxed);
    let cache = Cache::of(held, queued, 0);
    let settling = std::mem::take(&mut reservation.settling);
    // Spawned so a router that hangs up mid-wait cannot strand the pending
    // entries this request inserted: every one is encoded or failed.
    tokio::spawn(encode_reserved(
        Arc::clone(service),
        reservation,
        checked,
        Arc::clone(slot),
        received,
    ));
    Ok((
        with_facts(await_rows(&request, settling, deadline).await),
        cache,
    ))
}

/// Checks against the queue the new images `reservation` found beyond what
/// admission counted, such as a cached image evicted, or an abandoned encode
/// dropped, between the two, and charges them. Refused, the reservation is
/// taken back when no other request waits on its new entries.
fn admit_unexpected(
    service: &Service,
    request: &Ensure,
    reservation: &Reservation,
    slot: &WaitingSlot,
    wait: Duration,
    deadline: tokio::time::Instant,
) -> Option<Response> {
    let new = reservation.new.len();
    let admitted = slot.pending.load(Ordering::Acquire);
    if new <= admitted {
        // Fewer than admitted: the surplus is no longer ahead of anyone.
        slot.admit(new);
        return None;
    }
    let _admitting = service
        .waiting
        .admitting
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // Checked whole, with this request's own admitted images not ahead of it.
    if let Some(drain) = queue_overrun(service, new, admitted, &reservation.new, deadline)
        && service.store.unreserve(&request.request_id, reservation)
    {
        return Some(refuse_overrun(service, drain, wait));
    }
    slot.admit(new);
    None
}

const STORE_TIMEOUT: &str = "timeout";

/// What a reserved or pinned row came to by `deadline`. A row failed for its
/// image's own fault is `rejected`, whichever request preprocessed it.
async fn settle(settling: Option<Settling>, deadline: tokio::time::Instant) -> Settled {
    let Some(settling) = settling else {
        return ("failed", None, None);
    };
    match tokio::time::timeout_at(deadline, settling.settled()).await {
        Err(_) => ("timeout", None, None),
        Ok((Lookup::Failed, Some((STORE_TIMEOUT, reason)))) => ("timeout", Some(reason), None),
        Ok((Lookup::Failed, Some((code, reason)))) => ("rejected", Some(reason), Some(code)),
        Ok((Lookup::Failed | Lookup::Unknown, _)) => ("failed", None, None),
        Ok(_) => ("ready", None, None),
    }
}

/// What a row came to: its state, the reason, and a rejection's typed code.
type Settled = (&'static str, Option<String>, Option<&'static str>);

/// Waits for each of `request`'s rows, subscribed in `settling`, until
/// `deadline`, and answers each item. A key with no subscription is `failed`.
async fn await_rows(
    request: &Ensure,
    mut settling: HashMap<i64, Settling>,
    deadline: tokio::time::Instant,
) -> Vec<ItemResult> {
    let mut outcomes: HashMap<i64, Settled> = HashMap::new();
    for item in &request.items {
        if outcomes.contains_key(&item.content_key) {
            continue;
        }
        let subscribed = settling.remove(&item.content_key);
        outcomes.insert(item.content_key, settle(subscribed, deadline).await);
    }
    request
        .items
        .iter()
        .map(|item| {
            let (state, reason, code) = outcomes[&item.content_key].clone();
            ItemResult {
                content_key: item.content_key,
                state,
                code,
                reason,
                ..ItemResult::default()
            }
        })
        .collect()
}

fn count_outcome(counters: &ReadyCounters, rejected: &AtomicU64, state: &str) {
    match state {
        "ready" => &counters.ready,
        "failed" => &counters.failed,
        "timeout" => &counters.timeout,
        "too_large" => &counters.too_large,
        "unheld" => &counters.unheld,
        _ => rejected,
    }
    .fetch_add(1, Ordering::Relaxed);
}

/// A reservation's pending entries, failed on drop unless handed off first,
/// so no exit from [`encode_reserved`] leaves them pending until their pins
/// expire.
struct Unfinished {
    service: Arc<Service>,
    entries: Vec<(i64, Arc<()>, Meta)>,
}

impl Unfinished {
    /// Leaves every entry to the caller to finish or queue.
    fn disarm(mut self) {
        self.entries.clear();
    }
}

impl Drop for Unfinished {
    fn drop(&mut self) {
        for (key, generation, meta) in self.entries.drain(..) {
            self.service.store.finish(key, &generation, meta, None);
        }
    }
}

/// Preprocesses a reservation's new images under an `--max-inflight-ensures`
/// permit, then, without it, queues each for the tower as a slot frees. Queue slots go in
/// arrival order, so a request queued behind others is not overtaken.
///
/// Holds the request's `slot` until every image is queued or failed: they
/// stay in memory that long, even after the request's reply.
async fn encode_reserved(
    service: Arc<Service>,
    reservation: Reservation,
    checked: Vec<Checked>,
    slot: Arc<WaitingSlot>,
    received: Instant,
) {
    let mut checked: HashMap<i64, Checked> = checked.into_iter().map(|c| (c.key, c)).collect();
    let jobs: Vec<(Arc<()>, Checked)> = reservation
        .new
        .into_iter()
        .filter_map(|(key, generation)| checked.remove(&key).map(|c| (generation, c)))
        .collect();
    // Kept outside the preprocessing task so a panic in it still fails these
    // entries.
    let unfinished = Unfinished {
        service: Arc::clone(&service),
        entries: jobs
            .iter()
            .map(|(generation, item)| (item.key, Arc::clone(generation), item.meta))
            .collect(),
    };
    // The reservation, not the admission's look at the store, says which
    // images are new.
    let Ok(permit) = Arc::clone(&service.inflight).acquire_owned().await else {
        return;
    };
    let prepared = {
        let service = Arc::clone(&service);
        tokio::task::spawn_blocking(move || {
            jobs.into_iter()
                .map(|(generation, item)| {
                    let _span =
                        tracing::info_span!("encoder.admit", content_key = item.key).entered();
                    let started = Instant::now();
                    // `Err(Some(reason))` is the image's fault; `Err(None)` the
                    // encoder's, which another replica may not share.
                    let image = match service.preprocessor.prepare_image(&item.bytes, item.hint) {
                        Ok(image) if image.num_soft_tokens as u64 == item.meta.rows => Ok(image),
                        // The header sizing, the encoder's own or the rows the
                        // router sent, and the pipeline disagree: the rows
                        // would be the wrong size.
                        Ok(image) => {
                            tracing::warn!(
                                content_key = item.key,
                                header_rows = item.meta.rows,
                                rows = image.num_soft_tokens,
                                "preprocessed rows differ from the header layout"
                            );
                            Err(None)
                        }
                        Err(
                            PreprocessError::Internal(_)
                            | PreprocessError::Config(_)
                            | PreprocessError::Backend(_),
                        ) => Err(None),
                        Err(e) => Err(Some((preprocess_code(&e), e.to_string()))),
                    };
                    (item.key, generation, item.meta, image, started.elapsed())
                })
                .collect::<Vec<_>>()
        })
        .await
    };
    // Only preprocessing needs the permit: waiting for tower slots under it
    // would starve the legacy `/ensure` admissions that share the pool.
    drop(permit);
    let prepared = match prepared {
        Ok(prepared) => prepared,
        Err(error) => {
            tracing::error!(
                %error,
                keys = unfinished.entries.len(),
                "image preprocessing failed; failing its reserved keys"
            );
            // `unfinished` fails them all on return, so none is pending.
            for _ in &unfinished.entries {
                slot.settled_one();
            }
            return;
        }
    };
    // Each entry is finished or queued below. Once queued, the tower owns it,
    // and a late failure here would overwrite its rows.
    unfinished.disarm();
    // Taken before any slot wait: waiting on a full queue is queueing too.
    let queued = Instant::now();
    let mut valid = Vec::new();
    for (key, generation, meta, image, preprocess) in prepared {
        match image {
            Ok(image) => valid.push((key, generation, meta, image, preprocess)),
            Err(reason) => {
                match reason {
                    Some((code, reason)) => service.store.reject(key, &generation, code, reason),
                    None => service.store.finish(key, &generation, meta, None),
                }
                slot.settled_one();
            }
        }
    }
    // Known failures must be visible even while valid images wait for room.
    for (key, generation, meta, image, preprocess) in valid {
        match service.queue.reserve().await {
            Ok(permit) => permit.send(Job {
                video_permit: None,
                parts: vec![JobPart {
                    key,
                    source: image.source,
                    meta,
                    generation: Some(generation),
                }],
                in_tower: InTower::new(&service.counters.timings),
                received,
                preprocess,
                queued,
            }),
            Err(_) => service.store.finish(key, &generation, meta, None),
        }
        slot.settled_one();
    }
}

/// Admits each item in order. A stored or encoding image is pinned without
/// any preprocessing. A full encode queue or store, or a release, rejects that
/// item and every later one unread, while the items already admitted keep
/// their pins.
fn admit_items(service: &Service, request: &Ensure, received: Instant) -> (Vec<ItemResult>, Cache) {
    let mut results = Vec::with_capacity(request.items.len());
    let (mut held, mut queued, mut unadmitted) = (0, 0, 0);
    let mut stopped: Option<String> = None;
    for item in &request.items {
        let outcome = if let Some(reason) = &stopped {
            Err(reason.clone())
        } else {
            admit_item(service, &request.request_id, item, received).inspect_err(|reason| {
                if matches!(
                    reason.as_str(),
                    "encode queue full" | "store full" | "request already released"
                ) {
                    stopped = Some(reason.clone());
                }
            })
        };
        let (state, reason) = match outcome {
            Ok(new) => {
                service.counters.accepted.fetch_add(1, Ordering::Relaxed);
                if new {
                    queued += 1;
                } else {
                    held += 1;
                    service.counters.hits.fetch_add(1, Ordering::Relaxed);
                }
                ("accepted", None)
            }
            Err(reason) => {
                unadmitted += 1;
                service.counters.rejected.fetch_add(1, Ordering::Relaxed);
                ("rejected", Some(reason))
            }
        };
        results.push(ItemResult {
            content_key: item.content_key,
            state,
            reason,
            ..ItemResult::default()
        });
    }
    (results, Cache::of(held, queued, unadmitted))
}

/// Admits one item; `Ok(false)` when it was already stored or encoding.
fn admit_item(
    service: &Service,
    request_id: &str,
    item: &Item,
    received: Instant,
) -> Result<bool, String> {
    let _span = tracing::info_span!("encoder.admit", content_key = item.content_key).entered();
    let bytes = item_bytes(item)?;
    if bytes.len() > 64 << 20 {
        return Err("inline image exceeds 64 MiB".into());
    }
    let hint = item.hint_and_key(&bytes, service.profile)?;
    if service
        .store
        .pin_if_present(request_id, item.content_key)
        .map_err(|e| e.to_string())?
    {
        return Ok(false);
    }
    let started = Instant::now();
    let image = service
        .preprocessor
        .prepare_image(&bytes, hint)
        .map_err(|e| e.to_string())?;
    let preprocess = started.elapsed();
    let meta = Meta {
        dtype: DTYPE_BF16,
        rows: image.num_soft_tokens as u64,
        hidden: service.hidden as u64,
        compat: [0; 32],
    };
    let len = meta
        .byte_len()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("embedding too large")?;
    service
        .store
        .admit(request_id, item.content_key, len, |generation| {
            service
                .queue
                .try_send(Job {
                    video_permit: None,
                    parts: vec![JobPart {
                        key: item.content_key,
                        source: image.source,
                        meta,
                        generation: Some(generation),
                    }],
                    in_tower: InTower::new(&service.counters.timings),
                    received,
                    preprocess,
                    queued: Instant::now(),
                })
                .map_err(|_| "encode queue full".to_owned())
        })
        .map_err(|e| match e {
            AdmitError::Queue(reason) => reason,
            other => other.to_string(),
        })
}

/// How a [`drain`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drained {
    /// Ensures being admitted when the drain started.
    pub ensures_at_start: usize,
    /// Entries pinned when the drain started.
    pub pinned_at_start: usize,
    /// Ensures still being admitted when it ended; nonzero only past the
    /// deadline.
    pub ensures_at_end: usize,
    /// Entries still pinned when it ended; nonzero only past the deadline.
    pub pinned_at_end: usize,
    /// Leases held when it started.
    pub leases_at_start: usize,
    /// Leases still held when it ended; nonzero only past the deadline.
    pub leases_at_end: usize,
    /// Whether the deadline ended it with work outstanding.
    pub timed_out: bool,
}

/// How often a drain checks for outstanding work.
const DRAIN_POLL: Duration = Duration::from_millis(100);

/// Ensures being admitted, `/ensure`'s holding a permit and `ensure_ready`'s
/// waiting for room or rows, then entries pinned, then leases, in that
/// order: an ensure pins before it lets go, so one seen gone here has its
/// pins visible to the count that follows, and it mints only while its pins
/// hold.
fn outstanding(service: &Service) -> (usize, usize, usize) {
    let ensures = service
        .max_inflight
        .saturating_sub(service.inflight.available_permits())
        + service.waiting.ensures();
    let pinned = service.store.pinned();
    let leases = service
        .exporter
        .as_ref()
        .and_then(|e| e.get())
        .map_or(0, |e| e.leases());
    (ensures, pinned, leases)
}

/// Stops admitting ensures, then waits until no ensure is mid-admission, no
/// entry is pinned and no engine read holds a lease, or `timeout` passes. Pulls and releases keep serving
/// meanwhile, so routers can finish the requests they already pinned rows for
/// instead of encoding locally.
pub async fn drain(service: &Service, timeout: Duration) -> Drained {
    service.draining.store(true, Ordering::SeqCst);
    fence(Ordering::SeqCst);
    let started = tokio::time::Instant::now();
    let (ensures_at_start, pinned_at_start, leases_at_start) = outstanding(service);
    tracing::info!(
        ensures = ensures_at_start,
        pinned = pinned_at_start,
        leases = leases_at_start,
        timeout_ms = timeout.as_millis(),
        "draining: refusing new ensures until admitted ones finish and pinned rows are released"
    );
    let deadline = started + timeout;
    let (mut ensures, mut pinned, mut leases) =
        (ensures_at_start, pinned_at_start, leases_at_start);
    while (ensures > 0 || pinned > 0 || leases > 0) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep_until(deadline.min(tokio::time::Instant::now() + DRAIN_POLL)).await;
        (ensures, pinned, leases) = outstanding(service);
    }
    let drained = Drained {
        ensures_at_start,
        pinned_at_start,
        ensures_at_end: ensures,
        pinned_at_end: pinned,
        leases_at_start,
        leases_at_end: leases,
        timed_out: ensures > 0 || pinned > 0 || leases > 0,
    };
    tracing::info!(
        ensures_at_start,
        pinned_at_start,
        leases_at_start,
        ensures_at_end = ensures,
        pinned_at_end = pinned,
        leases_at_end = leases,
        timed_out = drained.timed_out,
        elapsed_ms = started.elapsed().as_millis(),
        "drained"
    );
    drained
}

async fn release(
    State(service): State<Arc<Service>>,
    body: Result<Json<Release>, JsonRejection>,
) -> Response {
    let Json(request) = match body {
        Ok(body) => body,
        Err(e) => return malformed(&e),
    };
    // Built if need be: an ensure of this request still waiting for its
    // encodes must find it settled.
    if request.leases == Some(ReleaseLeases::Settle)
        && let Some(lazy) = &service.exporter
        && let Some(exporter) = built_exporter(lazy).await
    {
        exporter.settle(&request.request_id);
    }
    service.store.release(&request.request_id);
    StatusCode::NO_CONTENT.into_response()
}

/// Side in pixels of the synthetic image [`warm_up`] times: a typical
/// request image, so the first pace is close to the one traffic settles on.
const WARM_UP_SIDE: u32 = 1024;

/// Why [`warm_up`] could not time the tower.
#[derive(Debug)]
pub enum WarmUpError {
    /// The synthetic image could not be built or preprocessed. The tower was
    /// never tried, so the encoder may still serve, with the cold cap.
    Image(String),
    /// The tower panicked or answered the wrong number of images on a valid
    /// image: real images would fail the same way.
    Tower(String),
}

impl core::fmt::Display for WarmUpError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Image(why) | Self::Tower(why) => f.write_str(why),
        }
    }
}

/// Times the tower on a synthetic image before the encoder takes traffic, so
/// admission plans by a measured pace from the first request instead of
/// refusing any burst past [`COLD_ADMIT_IMAGES`]. Encodes twice and keeps the
/// second time: the first pays one-time setup that no request pays. Nothing
/// is stored and no per-image histogram moves.
///
/// # Errors
/// [`WarmUpError::Image`] when the image could not be prepared, and
/// [`WarmUpError::Tower`] when the tower failed it.
pub fn warm_up(
    bridge: &mut dyn engine_core::RuntimeBridge,
    encoder: &mut dyn engine_rt::vision_executor::VisionEncoder,
    preprocessor: &dyn ImageItemPreprocessor,
    timings: &Timings,
) -> Result<Duration, WarmUpError> {
    let png = warm_up_image().map_err(WarmUpError::Image)?;
    let image = preprocessor
        .prepare_image(&png, LayoutHint::NONE)
        .map_err(|e| WarmUpError::Image(format!("the warm-up image did not preprocess: {e}")))?;
    let mut elapsed = Duration::ZERO;
    for _ in 0..2 {
        let started = Instant::now();
        let output = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            encoder.encode_misses(bridge, 0, &[&image.source])
        }))
        .map_err(|_| WarmUpError::Tower("the warm-up encode panicked".into()))?;
        elapsed = started.elapsed();
        if output.per_image.len() != 1 {
            return Err(WarmUpError::Tower(format!(
                "the warm-up encode returned {} images, not 1",
                output.per_image.len()
            )));
        }
    }
    timings.observe_encode(elapsed);
    Ok(elapsed)
}

/// Runs a loaded tower: times it with [`warm_up`], marks `service` ready, then
/// encodes `jobs` until the channel closes.
///
/// # Errors
/// The tower failed its warm-up, so the encoder must not serve. A warm-up
/// that could not build its image leaves the tower untried: the encoder
/// serves, and admission keeps the cold cap until its first encode.
pub fn serve_tower(
    service: &Service,
    bridge: &mut dyn engine_core::RuntimeBridge,
    encoder: &mut dyn engine_rt::vision_executor::VisionEncoder,
    mut jobs: mpsc::Receiver<Job>,
) -> Result<(), WarmUpError> {
    match warm_up(
        bridge,
        encoder,
        service.preprocessor.as_ref(),
        &service.counters.timings,
    ) {
        Ok(pace) => tracing::info!(?pace, "vision tower warmed up"),
        Err(WarmUpError::Image(error)) => tracing::warn!(
            %error,
            "vision tower not warmed up; admission stays cold until the first encode"
        ),
        Err(failed) => return Err(failed),
    }
    service.ready.store(true, Ordering::Release);
    while let Some(job) = jobs.blocking_recv() {
        encode_job(
            bridge,
            encoder,
            &service.store,
            &service.counters.timings,
            &job,
        );
    }
    Ok(())
}

/// A PNG with detail across the whole frame, so no codec or resize shortcut
/// makes it cheaper than a photo of the same size.
fn warm_up_image() -> Result<Vec<u8>, String> {
    let image = image::RgbImage::from_fn(WARM_UP_SIDE, WARM_UP_SIDE, |x, y| {
        image::Rgb([
            x.to_le_bytes()[0],
            y.to_le_bytes()[0],
            (x ^ y).to_le_bytes()[0],
        ])
    });
    let mut png = Vec::new();
    image
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| format!("the warm-up image did not encode: {e}"))?;
    Ok(png)
}

/// Encodes one image or all parts of a clip with the engine's launch splitting.
pub fn encode_job(
    bridge: &mut dyn engine_core::RuntimeBridge,
    encoder: &mut dyn engine_rt::vision_executor::VisionEncoder,
    store: &Store,
    timings: &Timings,
    job: &Job,
) {
    let _span = tracing::info_span!("encoder.encode", parts = job.parts.len()).entered();
    let _active = InTower::count(&timings.active);
    let active: Vec<_> = job
        .parts
        .iter()
        .map(|part| {
            part.generation.as_ref().is_some_and(|generation| {
                if store.abandon(part.key, generation) {
                    timings.abandoned.fetch_add(1, Ordering::Relaxed);
                    false
                } else {
                    true
                }
            })
        })
        .collect();
    if !active.iter().any(|active| *active) {
        return;
    }
    // Keep even cached or abandoned parts in the call to preserve clip geometry. The
    // encoder splits it into launches of `VISION_LAUNCH_ROW_BUDGET` rows, bounding memory.
    let sources: Vec<_> = job.parts.iter().map(|part| &part.source).collect();
    let started = Instant::now();
    let output = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        encoder.encode_misses(bridge, 0, &sources)
    }));
    let ended = Instant::now();
    let output = output
        .ok()
        .filter(|output| output.per_image.len() == job.parts.len());
    if output.is_some() {
        timings.preprocess.observe(job.preprocess);
        timings
            .queue_wait
            .observe(started.saturating_duration_since(job.queued));
        timings.encode.observe(ended - started);
        timings
            .residence
            .observe(ended.saturating_duration_since(job.received));
        timings.observe_encode(ended - started);
    }
    for (index, (part, active)) in job.parts.iter().zip(active).enumerate() {
        if !active {
            continue;
        }
        let generation = part.generation.as_ref().expect("active reservation");
        if store.abandon(part.key, generation) {
            timings.abandoned.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let bytes = output
            .as_ref()
            .map(|output| Arc::clone(&output.per_image[index]));
        // The D2H copy waited for the forward. A packed or padded device tensor
        // cannot stand in for one part's host rows.
        let rows_len = bytes.as_ref().map_or(0, |bytes| bytes.len());
        let device_src = output
            .as_ref()
            .and_then(|output| output.device_output.as_ref())
            .filter(|_| job.parts.len() == 1)
            .filter(|tensor| !tensor.is_null())
            .filter(|tensor| {
                bridge.tensor_num_elements(tensor) * bridge.tensor_dtype(tensor).size_bytes()
                    == rows_len
            })
            // SAFETY: a live device tensor; its address is only read.
            .map(|tensor| unsafe { bridge.tensor_data(tensor) } as u64);
        store.finish_with_device(part.key, generation, part.meta, bytes, device_src);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_video_widens_the_request_bound_by_its_own_cap_only() {
        const CAP: u64 = 1 << 20;
        let ensure = |inline: u64, video: bool| -> Ensure {
            let data = "A".repeat(usize::try_from(inline / 3 * 4).expect("fits"));
            let mut items = vec![serde_json::json!({ "data": data })];
            if video {
                items.push(serde_json::json!({"modality": "video", "url": "https://v.test/c"}));
            }
            serde_json::from_value(serde_json::json!({
                "request_id": "r", "model": "m", "items": items,
            }))
            .expect("an ensure")
        };
        // Inline images past the ensure-body bound and the clip's cap leave
        // a small clip beside them no room, as they would with no clip.
        let over = ENSURE_REQUEST_BYTES + CAP + 3;
        assert!(!RequestBudget::of(&ensure(over, true), CAP).charge(1));
        assert!(!RequestBudget::of(&ensure(over, false), CAP).charge(1));
        let used = ENSURE_REQUEST_BYTES / 3 * 3;
        let room = ENSURE_REQUEST_BYTES + CAP - used;
        assert!(RequestBudget::of(&ensure(used, true), CAP).charge(room));
        assert!(!RequestBudget::of(&ensure(used, true), CAP).charge(room + 1));
        let budget = RequestBudget::of(&ensure(used, true), u64::MAX);
        assert_eq!(budget.cap, u64::MAX);
    }

    #[test]
    fn a_client_fault_outranks_a_panicked_download() {
        let rejected = || UrlFailure::Rejected(codes::IMAGE_FETCH_STATUS, "404".into());
        assert!(replaces(Some(&UrlFailure::Internal), &rejected()));
        assert!(replaces(
            Some(&UrlFailure::Cancelled),
            &UrlFailure::Internal
        ));
        assert!(replaces(None, &UrlFailure::TimedOut));
        assert!(!replaces(Some(&rejected()), &UrlFailure::Internal));
        assert!(!replaces(Some(&rejected()), &UrlFailure::TimedOut));
        assert!(!replaces(
            Some(&UrlFailure::Internal),
            &UrlFailure::TimedOut
        ));
    }

    #[test]
    fn a_charge_over_the_cap_never_refuses_one_that_fits() {
        const SMALL: u64 = 20_000;
        let waiting = Arc::new(Waiting::new(1, SMALL, Duration::from_secs(1)));
        let done = Arc::new(AtomicBool::new(false));
        let big = {
            let (waiting, done) = (Arc::clone(&waiting), Arc::clone(&done));
            std::thread::spawn(move || {
                while !done.load(Ordering::Acquire) {
                    assert!(!waiting.charge_bytes(SMALL + 1));
                }
            })
        };
        let small: Vec<_> = (0..4)
            .map(|_| {
                let waiting = Arc::clone(&waiting);
                std::thread::spawn(move || {
                    (0..SMALL / 4).filter(|_| !waiting.charge_bytes(1)).count()
                })
            })
            .collect();
        let refused: usize = small.into_iter().map(|t| t.join().expect("small")).sum();
        done.store(true, Ordering::Release);
        big.join().expect("big");
        assert_eq!(refused, 0, "charges that fit were refused");
        assert_eq!(waiting.bytes.load(Ordering::Acquire), SMALL);
    }

    #[tokio::test]
    async fn a_panicked_header_check_fails_every_item() {
        let task = tokio::task::spawn_blocking(|| panic!("header check panicked"));
        let Err(results) = checked_items::<Checked>(
            task,
            vec![17, 23],
            tokio::time::Instant::now() + Duration::from_secs(5),
            "checking the images outlasted the wait",
        )
        .await
        else {
            panic!("a panic cannot check the images");
        };
        assert_eq!(
            results
                .iter()
                .map(|item| item.content_key)
                .collect::<Vec<_>>(),
            [17, 23]
        );
        assert!(
            results
                .iter()
                .all(|item| item.state == "failed" && item.handle.is_none())
        );
    }

    #[test]
    fn a_running_encode_stays_charged_after_release_and_eviction() {
        let store = Store::new(4, Duration::from_secs(60), Duration::from_secs(60));
        let mut generation = None;
        store
            .admit("running", 1, 4, |g| {
                generation = Some(g);
                Ok(())
            })
            .unwrap();
        let generation = generation.unwrap();
        assert_eq!(store.queued(&[]), 1);
        let timings = Timings::default();
        let active = InTower::count(&timings.active);
        assert!(!store.abandon(1, &generation));
        assert_eq!(store.queued(&[]), 0);
        store.release("running");
        store.admit("next", 2, 4, |_| Ok(())).unwrap();
        assert!(!store.contains(1), "the released entry was evicted");
        assert_eq!(
            store.queued(&[]) + timings.active.load(Ordering::Acquire),
            2
        );
        drop(active);
        assert_eq!(
            store.queued(&[]) + timings.active.load(Ordering::Acquire),
            1
        );
    }

    #[test]
    fn refused_downloads_do_not_consume_request_budget() {
        let budget = RequestBudget {
            cap: 10,
            used: AtomicU64::new(3),
        };
        assert!(!budget.charge(8));
        assert!(budget.charge(7));
        assert_eq!(budget.used.load(Ordering::Acquire), 10);
        assert!(!budget.charge(u64::MAX));
        assert_eq!(budget.used.load(Ordering::Acquire), 10);
    }

    fn rendered(histogram: &Histogram, labels: &str) -> String {
        let mut out = String::new();
        histogram.write(&mut out, "h", labels);
        out
    }

    fn has(text: &str, line: &str) -> bool {
        text.lines().any(|l| l == line)
    }

    #[test]
    fn an_observation_on_a_bound_lands_in_that_bucket() {
        let histogram = Histogram::default();
        histogram.observe(Duration::from_millis(1));
        histogram.observe(Duration::from_micros(1_001));
        histogram.observe(Duration::from_millis(7));
        histogram.observe(Duration::from_secs(61));
        let text = rendered(&histogram, "");
        for line in [
            "h_bucket{le=\"1\"} 1",
            "h_bucket{le=\"2\"} 2",
            "h_bucket{le=\"5\"} 2",
            "h_bucket{le=\"7\"} 3",
            "h_bucket{le=\"60000\"} 3",
            "h_bucket{le=\"+Inf\"} 4",
            "h_count 4",
        ] {
            assert!(has(&text, line), "missing `{line}` in\n{text}");
        }
        assert_eq!(histogram.count(), 4);
    }

    #[test]
    fn the_sum_keeps_microseconds_as_fractional_milliseconds() {
        let histogram = Histogram::default();
        histogram.observe(Duration::from_micros(250));
        histogram.observe(Duration::from_micros(1_007));
        let text = rendered(&histogram, "a=\"b\"");
        assert!(has(&text, "h_sum{a=\"b\"} 1.257"), "{text}");
        assert!(has(&text, "h_bucket{a=\"b\",le=\"1\"} 1"), "{text}");
        assert!(has(&text, "h_count{a=\"b\"} 2"), "{text}");
        let empty = rendered(&Histogram::default(), "");
        assert!(has(&empty, "h_sum 0.000"), "{empty}");
    }

    #[test]
    fn a_request_is_classified_by_what_its_images_came_to() {
        assert_eq!(Cache::of(2, 0, 0), Cache::Hit);
        assert_eq!(Cache::of(1, 1, 0), Cache::Miss);
        assert_eq!(Cache::of(0, 1, 1), Cache::Miss);
        assert_eq!(Cache::of(1, 0, 1), Cache::Partial);
        assert_eq!(Cache::of(0, 0, 2), Cache::None);
        assert_eq!(Cache::of(0, 0, 0), Cache::None);
    }

    /// A preprocessing failure after the header checked out is the image's
    /// own, typed by what failed: the pixels, the size, or the format.
    #[test]
    fn each_preprocessing_refusal_has_its_code() {
        assert_eq!(
            preprocess_code(&PreprocessError::Decode("bad".into())),
            codes::INVALID_IMAGE_DATA
        );
        assert_eq!(
            preprocess_code(&PreprocessError::UnsupportedFormat),
            codes::INVALID_IMAGE_FORMAT
        );
        assert_eq!(
            preprocess_code(&PreprocessError::TooLarge("big".into())),
            codes::IMAGE_TOO_LARGE
        );
    }

    /// A service over `store` that nothing encodes for.
    fn store_service(store: Store) -> Service {
        Service {
            video: video::VideoState::default(),
            store: Arc::new(store),
            queue: mpsc::channel(1).0,
            preprocessor: Arc::new(vision_preprocess::Preprocessor::new(
                multimodal::profile("gemma4").unwrap(),
                serde_json::from_str::<vision_preprocess::PreprocessConfig>("{}").unwrap(),
            )),
            hidden: 2,
            model: "model".into(),
            data_endpoint: "127.0.0.1:8091".into(),
            control_endpoint: "127.0.0.1:8090".into(),
            ready: true.into(),
            draining: false.into(),
            counters: Counters::default(),
            inflight: Arc::new(Semaphore::new(1)),
            max_inflight: 1,
            compat: [0; 32],
            exporter: None,
            profile: multimodal::profile("gemma4"),
            waiting: Waiting::default(),
            ready_counters: ReadyCounters::default(),
            fetcher: None,
        }
    }

    /// Stores finished rows under `key` that no request pins.
    fn hold(store: &Store, key: i64) {
        let mut generation = None;
        assert!(
            store
                .admit("made", key, 4, |g| {
                    generation = Some(g);
                    Ok(())
                })
                .unwrap()
        );
        let meta = Meta {
            dtype: DTYPE_BF16,
            rows: 1,
            hidden: 2,
            compat: [0; 32],
        };
        store.finish(
            key,
            &generation.unwrap(),
            meta,
            Some(Arc::from([1, 2, 3, 4])),
        );
        store.release("made");
    }

    /// A retry's held URL item keeps its rows from the moment it is named by
    /// key: rows the reaper would have expired before the answer still
    /// answer it `ready`, with no URL left to download.
    #[tokio::test]
    async fn held_rows_of_a_retry_cannot_expire_before_its_answer() {
        let service = store_service(Store::new(
            1 << 20,
            Duration::from_millis(500),
            Duration::from_mins(10),
        ));
        hold(&service.store, 7);
        let mut request: Ensure = serde_json::from_value(serde_json::json!({
            "request_id": "retry", "model": "model",
            "items": [{"content_key": 7, "url": "http://origin/a.png", "expected_key": 7}]
        }))
        .unwrap();

        by_key_when_held(&service, &mut request);
        assert!(request.items[0].url.is_none(), "named by key");
        tokio::time::sleep(Duration::from_secs(1)).await;
        service.store.reap();

        let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
        let (results, _) = held_ready(&service, &request, deadline).await;
        assert_eq!(results[0].state, "ready");
    }
}
