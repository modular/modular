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
use std::{sync::Arc, time::Duration};

use engine_telemetry::timing::RequestTracker;

use crate::{
    async_token_stream::AsyncTokenStream,
    config::{SamplerConfigError, SamplerOverrides},
    diffusion::{
        AudioVideoRequestBounds, DiffusionRequestError, GeneratedAudioVideo, GeneratedImage,
        ImagePresentation,
    },
    diffusion_condition::{ConditionError, DiffusionCondition},
    disagg::{DecodeOccupancy, DisaggCapabilities, Disaggregation, ImportReservation},
    label_scoring::LabelScoring,
    media_ingest::PreparedMedia,
    request::{GrammarSpec, RequestId},
};

/// Reason an engine-side call (`submit`, `poll`) could not complete.
///
/// Maps onto gRPC status codes at the service boundary:
/// - [`Self::EngineShuttingDown`] → `UNAVAILABLE`
/// - [`Self::EngineLoopStopped`] → `UNAVAILABLE`
/// - [`Self::InvalidSampling`] → `INVALID_ARGUMENT`
/// - [`Self::SamplingUnsupported`] → `INVALID_ARGUMENT`
/// - [`Self::QueueFull`] → `RESOURCE_EXHAUSTED`
/// - [`Self::PrefillRefused`] → `RESOURCE_EXHAUSTED`, with the refusal's
///   reason, retry hint and capacity as `mach-*` metadata
///
/// Deliberately *exhaustive*: adding a
/// variant breaks `engine_error_to_status` at compile time so the
/// service layer can't silently swallow novel errors as `Unknown`.
// No `Eq`: `InvalidSampling` carries a `SamplerConfigError`, which holds `f32`.
#[derive(Debug, Clone, PartialEq)]
pub enum EngineError {
    /// The engine has shut down (or is mid-shutdown) and will not
    /// accept new requests. In-flight requests may still complete.
    EngineShuttingDown,
    /// The loop driving forward passes exited while the engine was still
    /// running. Terminal: the replica must be restarted.
    EngineLoopStopped,
    /// The request's resolved per-request sampling parameters were invalid
    /// (see [`SamplerConfigError`]). Rejected at admission before the request
    /// claims any resources. Maps to `INVALID_ARGUMENT` at the service
    /// boundary.
    InvalidSampling(SamplerConfigError),
    /// The request asked to sample (`temperature > 0`) but the active sampler
    /// reads no sampling parameter. Refused, not answered greedily: to a
    /// client, a silently ignored temperature is indistinguishable from the
    /// model preferring that token. Maps to `INVALID_ARGUMENT`: the client can
    /// resend with `temperature = 0`.
    SamplingUnsupported,
    /// The request carries media but this engine cannot attach it (no vision
    /// executor wired). Maps to `FAILED_PRECONDITION` at the service
    /// boundary; the service's capability guard normally rejects such
    /// requests before submit, so reaching this is a wiring bug.
    MediaNotSupported,
    /// The request asked for image generation but this engine serves no
    /// diffusion bundle. Maps to `FAILED_PRECONDITION` at the service
    /// boundary; the service's capability guard normally rejects such
    /// requests before submit, so reaching this is a wiring bug.
    DiffusionNotSupported,
    /// The request asked for audio-video generation but this replica serves
    /// no audio-video bundle. Maps to `FAILED_PRECONDITION` at the service.
    AudioVideoNotSupported,
    /// The diffusion request's parameters fall outside the served bundle's bounds
    /// (see [`DiffusionRequestError`]). Rejected at admission before the
    /// request claims any resources. Maps to `INVALID_ARGUMENT` at the
    /// service boundary.
    InvalidDiffusion(DiffusionRequestError),
    /// The audio-video request's conditions break the keyframe rules, or the
    /// replica serves no keyframes (see [`ConditionError`]). Rejected at
    /// admission. Maps to `INVALID_ARGUMENT`, or `FAILED_PRECONDITION` for
    /// [`ConditionError::KeyframesUnsupported`] and
    /// [`ConditionError::KeyframesNeedImagePresentation`].
    InvalidCondition(ConditionError),
    /// The request asked to export or import KV, which this replica's
    /// disaggregation role does not serve. Maps to `FAILED_PRECONDITION`.
    DisaggregationNotSupported,
    /// Exports already hold as many pages as the replica lets them, so a new
    /// one is refused rather than queued. Maps to `RESOURCE_EXHAUSTED`, which
    /// the router answers by serving the request locally.
    ExportCapacityExhausted,
    /// The decoder cannot reserve another seat or the requested KV footprint,
    /// for the reason given. Maps to `RESOURCE_EXHAUSTED`, whose message names
    /// the reason.
    ImportCapacityExhausted(crate::disagg::ImportRefusal),
    /// An unused reservation expired; this submission never posted a read.
    ImportReservationExpired,
    /// A capability combination the selected execution path has not qualified,
    /// where the refusal comes from the engine's own state rather than from
    /// anything the request asked for.
    FeatureNotSupported(String),
    /// A request parameter the selected execution path has not qualified, such
    /// as a penalty on a graph that applies none. The client can resend the
    /// request without it.
    RequestNotSupported(String),
    /// A `watermark` object the deployment's profile refuses. The message
    /// names the rule and never quotes a key or payload. Maps to
    /// `INVALID_ARGUMENT`.
    InvalidWatermark(&'static str),
    /// An encoder-only engine was handed images that still need its vision
    /// tower, as `(content_key, reason)`. Maps to `FAILED_PRECONDITION` with
    /// the keys, as an unpulled image refused at ingest does.
    MediaUnpulled(Vec<(i64, &'static str)>),
    /// The grammar is one this engine already failed to compile, so a request
    /// carrying it would be refused. Maps to `INVALID_ARGUMENT` with the
    /// compiler's message, the status the request itself would end with.
    InvalidGrammar(String),
    /// Load shed: `queued` requests were already waiting for admission, at
    /// `--max-queue-size`. Returned before the request's stream exists,
    /// so no response byte has been written and a router may retry the
    /// request on another replica. Maps to `RESOURCE_EXHAUSTED`.
    QueueFull {
        /// Requests waiting for admission when this one arrived.
        queued: usize,
        /// The configured cap that was met.
        max_queue_size: usize,
    },
    /// Load shed by a pipeline prefill coordinator: its admission queue was
    /// full, or the work ahead already put the request past its load-delay
    /// budget. Returned before the request's stream exists and before any
    /// per-token work, so a router can try another prefill engine or answer
    /// 429. Maps to `RESOURCE_EXHAUSTED`.
    PrefillRefused(PrefillRefusal),
}

/// Why a pipeline prefill engine refused a request for capacity, as the
/// `mach-refusal` token a router reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillRefusalReason {
    /// Its admission queue was full.
    QueueFull,
    /// Its predicted load delay was over the budget (`--pp-max-load-delay-ms`).
    OverBudget,
}

impl PrefillRefusalReason {
    /// The `mach-refusal` metadata value.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Self::QueueFull => "prefill_queue_full",
            Self::OverBudget => "prefill_over_budget",
        }
    }
}

/// A pipeline prefill engine's capacity refusal, before any compute: at
/// submission ([`EngineError::PrefillRefused`]) or on the request's stream
/// once its arrival-time lookup priced it
/// ([`StreamError::PrefillRefused`](crate::StreamError::PrefillRefused)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillRefusal {
    pub reason: PrefillRefusalReason,
    /// When the engine expects room for the request.
    pub retry_after: Duration,
    /// What it held when it refused.
    pub capacity: CapacitySnapshot,
}

impl std::fmt::Display for PrefillRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let what = match self.reason {
            PrefillRefusalReason::QueueFull => "pipeline prefill queue is full",
            PrefillRefusalReason::OverBudget => {
                "pipeline prefill would start this request past its load-delay budget"
            }
        };
        write!(
            f,
            "{what} ({} requests, {} uncached prompt tokens waiting); retry in about {} ms \
             or against another prefill replica",
            self.capacity.queued,
            self.capacity.queued_uncached,
            self.retry_after.as_millis()
        )
    }
}

/// A pipeline prefill coordinator's room, as its loop last published it. A
/// router reads it from every export's response metadata and every refusal
/// (`mach-capacity`) to decide where the next prefill fits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CapacitySnapshot {
    /// Requests counted against the active-seat cap: loading their prefix,
    /// computing, or minting their export. Held exports are not counted.
    pub active: u64,
    /// The active-seat cap (`--pp-active-seats`, or the compiled seat count).
    pub cap: u64,
    /// Requests accepted and not yet seated. They hold no KV pages.
    pub queued: u64,
    /// Prompt tokens of the queued requests.
    pub queued_tokens: u64,
    /// Prompt tokens of the queued requests past each one's arrival-time
    /// prefix hit: the whole prompt until the coordinator sees the request,
    /// and an expected count while the stages' dKV lookup is in flight.
    pub queued_uncached: u64,
    /// Prompt tokens computed per second the pipeline is busy (has a ticket
    /// in flight), a moving average over committed chunks; 0 before the first
    /// estimate.
    pub drain_tps: u64,
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EngineShuttingDown => f.write_str("engine is shutting down"),
            Self::EngineLoopStopped => {
                f.write_str("engine scheduler loop has stopped; the replica cannot serve requests")
            }
            Self::InvalidSampling(e) => write!(f, "invalid sampling parameters: {e}"),
            Self::SamplingUnsupported => f.write_str(
                "this replica cannot honor sampling parameters: it is running the host \
                 argmax fallback, which reads none, so temperature / top_k / top_p would be \
                 ignored. Route sampled requests to a replica started with --sampler, or \
                 send temperature = 0.",
            ),
            Self::MediaNotSupported => f.write_str("engine cannot attach media to requests"),
            Self::DiffusionNotSupported => {
                f.write_str("this replica serves no diffusion bundle; it cannot generate images")
            }
            Self::AudioVideoNotSupported => {
                f.write_str("this replica does not serve audio-video requests")
            }
            Self::InvalidDiffusion(e) => write!(f, "invalid diffusion request: {e}"),
            Self::InvalidCondition(e) => write!(f, "invalid audio-video condition: {e}"),
            Self::DisaggregationNotSupported => f.write_str(
                "this replica's disaggregation role does not serve this KV export or import",
            ),
            Self::ExportCapacityExhausted => {
                f.write_str("KV exports already hold this replica's page cap")
            }
            Self::ImportCapacityExhausted(reason) => {
                write!(
                    f,
                    "decoder import seats or KV capacity exhausted ({reason})"
                )
            }
            Self::ImportReservationExpired => f.write_str("unused decoder reservation expired"),
            Self::FeatureNotSupported(feature) | Self::RequestNotSupported(feature) => {
                write!(f, "execution path does not support {feature}")
            }
            Self::InvalidGrammar(message) => f.write_str(message),
            Self::InvalidWatermark(message) => f.write_str(message),
            Self::MediaUnpulled(items) => {
                write!(
                    f,
                    "{} image(s) need a local encode on an encoder-only engine",
                    items.len()
                )
            }
            Self::QueueFull {
                queued,
                max_queue_size,
            } => write!(
                f,
                "request queue is full ({queued} requests waiting, --max-queue-size \
                 {max_queue_size}); retry against a less loaded replica"
            ),
            Self::PrefillRefused(refusal) => refusal.fmt(f),
        }
    }
}

impl std::error::Error for EngineError {}

/// Admission depth check behind `--max-queue-size`: `queued` requests
/// are already waiting, and `0` disables the cap.
///
/// # Errors
/// [`EngineError::QueueFull`] when the cap is set and `queued` has reached it.
pub fn check_queue_depth(queued: usize, max_queue_size: usize) -> Result<(), EngineError> {
    if max_queue_size == 0 || queued < max_queue_size {
        return Ok(());
    }
    Err(EngineError::QueueFull {
        queued,
        max_queue_size,
    })
}

/// One request handed to [`EngineHandle::submit`]: the already-tokenized
/// prompt, its per-request tracker, and what to do with it.
pub struct Submission<'a> {
    pub tokens: &'a [i64],
    /// Where the engine records what the server reports on the wire: the
    /// finish reason, the prefix-cache hit and the watermark decision.
    pub tracker: Option<Arc<RequestTracker>>,
    pub kind: SubmitKind,
}

impl<'a> Submission<'a> {
    /// A text request with no grammar, tracker, sampling overrides, media,
    /// cache hint or hand-off.
    #[must_use]
    pub fn text(tokens: &'a [i64], max_new_tokens: usize, ignore_eos: bool) -> Self {
        Self {
            tokens,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens,
                ignore_eos,
                ..TextSubmit::default()
            }),
        }
    }
}

/// What a [`Submission`] asks of the engine.
// Built once per request and moved straight into admission, so the text
// variant's inline media is not worth a box.
#[allow(clippy::large_enum_variant)]
pub enum SubmitKind {
    /// Generate text.
    Text(TextSubmit),
    /// Text-to-image: the stream yields one token per completed denoise step
    /// until the `num_denoise_steps` countdown finishes, and the image is collected
    /// via [`ImageGenerationHandle::take_generated_image`]. An omitted `seed` or
    /// `guidance` resolves to the engine's and the bundle's defaults.
    /// `conditioning_images` carries decoded conditioning, empty for plain
    /// text-to-image.
    Image {
        width: u32,
        height: u32,
        num_denoise_steps: u32,
        seed: Option<u64>,
        guidance: Option<f32>,
        conditioning_images: Arc<[crate::diffusion::ConditioningImage]>,
    },
    /// Text-to-audio-video against a schema v2 diffusion bundle, streamed as
    /// [`Self::Image`] is and collected via
    /// [`AudioVideoHandle::take_generated_audio_video`]. The output geometry is
    /// the bundle's; `duration_s` sets the clip length (aligned up to the
    /// model's frame grid) and `skip_video` delivers the audio alone.
    /// `conditions` are the request's keyframes, empty for
    /// text-to-audio-video; the engine admits them with
    /// [`admit_keyframes`](crate::diffusion_condition::admit_keyframes),
    /// which builds one image block per keyframe ahead of the prompt.
    AudioVideo {
        duration_s: f64,
        num_denoise_steps: u32,
        seed: Option<u64>,
        conditions: Vec<DiffusionCondition>,
        skip_video: bool,
    },
    /// A validated silent-video request for the ordinary engine loop; the
    /// prompt rides in the job.
    Video(crate::tensor_program::VideoJob),
    /// Score the candidate tokens at the end of the prompt instead of
    /// generating: one greedy prefill step whose sampled token the caller
    /// discards, with the log-probabilities published on the [`LabelScoring`]
    /// before the stream completes.
    LabelScoring(Arc<LabelScoring>),
}

/// A text-generation request's parameters.
#[derive(Default)]
pub struct TextSubmit {
    pub max_new_tokens: usize,
    /// The fewest tokens to generate before an EOS id may be sampled; `None`
    /// takes the engine's default.
    pub min_new_tokens: Option<usize>,
    pub ignore_eos: bool,
    pub grammar: Option<GrammarSpec>,
    /// Per-request overrides, resolved against the engine's sampler defaults;
    /// an invalid resolved value is [`EngineError::InvalidSampling`].
    pub sampling: SamplerOverrides,
    /// Images and content keys to encode and inject at prefill.
    pub media: PreparedMedia,
    /// The client's cache salt. Requests share prefix-cache pages only with
    /// requests that carry the same salt; `None` or empty is unsalted.
    pub cache_salt: Option<String>,
    /// Opaque bytes naming the instances that already hold parts of the KV
    /// prefix, for the external KV tier to lease from. The engine never
    /// parses them, and a dropped hint costs at most a cache miss.
    pub dkv_cache_hint: Option<Arc<[u8]>>,
    /// The request's part in a prefill/decode hand-off: an export computes
    /// and holds the prompt's KV and reports a handle on the stream's
    /// completion; an import reads the KV through a handle, then decodes.
    pub disaggregation: Option<Disaggregation>,
    /// The request's explicit choice, before deployment defaults.
    pub watermark: Option<crate::watermark::WatermarkRequest>,
}

impl SubmitKind {
    /// The error a handle with no path for this request answers.
    #[must_use]
    pub fn unsupported(&self) -> EngineError {
        match self {
            Self::Text(text) if text.disaggregation.is_some() => {
                EngineError::DisaggregationNotSupported
            }
            Self::Text(_) => EngineError::MediaNotSupported,
            Self::Image { .. } => EngineError::DiffusionNotSupported,
            Self::AudioVideo { .. } => EngineError::AudioVideoNotSupported,
            Self::Video(_) => {
                EngineError::FeatureNotSupported("video generation is unavailable".into())
            }
            Self::LabelScoring(_) => {
                EngineError::FeatureNotSupported("this replica does not score labels".into())
            }
        }
    }

    /// The text request, for a handle that serves text with no media or
    /// hand-off; anything else is refused with [`Self::unsupported`].
    ///
    /// # Errors
    /// [`Self::unsupported`] for any other request.
    pub fn text_only(&self) -> Result<&TextSubmit, EngineError> {
        match self {
            Self::Text(text)
                if text.disaggregation.is_none()
                    && text.media.images.is_empty()
                    && text.media.content_keys.is_empty() =>
            {
                Ok(text)
            }
            _ => Err(self.unsupported()),
        }
    }
}

/// The core text-generation surface every engine serves: submit, cancel,
/// ingress geometry, liveness and the prefix-cache reset. A KV hand-off role
/// is served through [`KvExportHandle`] and [`KvImportHandle`], and a
/// diffusion bundle through [`ImageGenerationHandle`] or
/// [`AudioVideoHandle`], each handed to the service only on a replica that
/// serves it.
///
/// Lives in `engine-core` (not `engine-driver`) so that `engine-server` can
/// compile and test against `FakeEngine` without depending on
/// `engine-driver`.
pub trait EngineHandle: Send + Sync {
    /// Submit a request. Returns an [`AsyncTokenStream`] yielding generated
    /// tokens (or, for a diffusion request, one completed denoise step index
    /// per token), or an [`EngineError`] when the engine refuses it. A handle
    /// with no path for the request's [`SubmitKind`] answers
    /// [`SubmitKind::unsupported`].
    ///
    /// # Errors
    /// See [`EngineError`] for the exhaustive list.
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError>;

    fn cancel(&self, id: RequestId);

    /// Model vocabulary size, used to validate request token IDs at ingress.
    /// A test stub may return `0` to opt out.
    #[must_use]
    fn vocab_size(&self) -> usize;

    /// Longest sequence a request may reach, used to validate request
    /// geometry at ingress: the compiled `max_seq_len`, less the tail a
    /// speculative step writes past a row's committed length on a spec boot.
    /// A test stub may return `0` to opt out.
    #[must_use]
    fn max_seq_len(&self) -> usize;

    /// Whether this replica can still serve traffic. `false` is terminal.
    #[must_use]
    fn is_serving(&self) -> bool;

    /// Drop every cached page no request holds. The reply carries how many,
    /// summed across cache classes, and closes unanswered if the engine loop
    /// stops first. `None` if the handle has no prefix cache at all.
    fn reset_prefix_cache(&self) -> Option<tokio::sync::oneshot::Receiver<usize>>;
}

/// Which export lease a `ReleaseKvExport` names.
#[derive(Clone, Copy, Debug)]
pub enum ExportRelease<'a> {
    /// A handle that may have reached a decoder; released before its lease
    /// runs out.
    Sent(&'a [u8]),
    /// A single-use handle proven never to have been sent to a decoder.
    Unsent(&'a [u8]),
    /// An unsent pipeline export whose terminal handle was lost, named by
    /// its decoder reservation.
    UnsentReservation(&'a [u8]),
}

/// The export side of a KV hand-off, on a replica whose
/// [`DisaggCapabilities::kv_export`] is set.
pub trait KvExportHandle: Send + Sync {
    /// Release the lease `release` names. Returns whether a held lease was
    /// dropped; idempotent.
    fn release_kv_export(&self, release: ExportRelease<'_>) -> bool;

    /// A pipeline prefill coordinator's capacity, read without waiting on its
    /// loop; `None` for an engine that has no admission queue to report. The
    /// service attaches it to every export's response metadata.
    fn capacity_snapshot(&self) -> Option<CapacitySnapshot>;
}

/// The import side of a KV hand-off, on a replica whose
/// [`DisaggCapabilities::kv_import`] is set.
pub trait KvImportHandle: Send + Sync {
    /// Requests a decoder seat and initial KV allocation on the engine loop.
    /// `grammar` is the wire frame the import will carry, if any.
    fn reserve_kv_import(
        &self,
        tokens: Vec<i64>,
        max_new_tokens: usize,
        lease: Duration,
        grammar: Option<String>,
    ) -> tokio::sync::oneshot::Receiver<Result<ImportReservation, EngineError>>;

    /// The decode seats the scheduler last published, summed over its
    /// replicas. `None` before it has published any.
    fn decode_occupancy(&self) -> Option<DecodeOccupancy>;

    /// Refuses a reservation asked now `no_seat` from the seats the scheduler
    /// last published, without queueing it to the engine loop, and counts it.
    /// `Some` with the occupancy it refused on, or `None` when the ask must go
    /// to [`Self::reserve_kv_import`].
    fn refuse_kv_import_for_seats(&self) -> Option<DecodeOccupancy>;

    /// Releases an unused decoder grant. Consumption and release are ordered.
    fn release_kv_import(&self, token: Vec<u8>);

    /// Retires an unused grant and proves no import consumed it, ordered with
    /// admission.
    fn retire_kv_import(&self, token: Vec<u8>) -> tokio::sync::oneshot::Receiver<bool>;
}

/// A replica's part in a KV hand-off, handed to the service at boot.
#[derive(Clone)]
pub struct DisaggRoles {
    pub capabilities: DisaggCapabilities,
    /// Set exactly when [`DisaggCapabilities::kv_export`] is.
    pub export: Option<Arc<dyn KvExportHandle>>,
    /// Set exactly when [`DisaggCapabilities::kv_import`] is.
    pub import: Option<Arc<dyn KvImportHandle>>,
}

impl DisaggRoles {
    /// The roles `capabilities` advertises, each served by `engine`.
    #[must_use]
    pub fn of<E: KvExportHandle + KvImportHandle + 'static>(
        engine: &Arc<E>,
        capabilities: DisaggCapabilities,
    ) -> Self {
        Self {
            export: capabilities
                .kv_export
                .then(|| Arc::clone(engine) as Arc<dyn KvExportHandle>),
            import: capabilities
                .kv_import
                .then(|| Arc::clone(engine) as Arc<dyn KvImportHandle>),
            capabilities,
        }
    }
}

/// The surface of a replica booted on a text-to-image diffusion bundle.
/// Requests go through [`EngineHandle::submit`] with [`SubmitKind::Image`];
/// this collects their output.
pub trait ImageGenerationHandle: EngineHandle {
    /// Remove and return the finished image for `id`, once its progress
    /// stream has completed. `None` if the request is unknown or the image
    /// was already taken.
    #[must_use]
    fn take_generated_image(&self, id: RequestId) -> Option<GeneratedImage>;
}

/// The surface of a replica booted on a schema v2 (text-to-audio-video)
/// diffusion bundle. Requests go through [`EngineHandle::submit`] with
/// [`SubmitKind::AudioVideo`]; this bounds them and collects their output.
pub trait AudioVideoHandle: EngineHandle {
    /// The bounds an audio-video request is admitted against, so the service
    /// can reject a misrouted request before it allocates a stream. `None` on
    /// a bundle whose video decode is a placeholder, since the surface asks
    /// for full clips and the engine refuses every one of those; that is also
    /// the answer `GetModelInfo` advertises as
    /// `supports_audio_video_generation`.
    #[must_use]
    fn audio_video_bounds(&self) -> Option<AudioVideoRequestBounds>;

    /// How a keyframe request's prompt presents its images, or why an
    /// audio-video request may carry no keyframes: the served bundle lacks the
    /// stages, the `image_presentation` or the `image_preprocess`.
    ///
    /// # Errors
    /// Why this replica serves no keyframes.
    fn keyframe_presentation(&self) -> Result<ImagePresentation, ConditionError>;

    /// Remove and return the finished audio-video clip for `id`, once its
    /// progress stream has completed. `None` if the request is unknown or the
    /// clip was already taken.
    #[must_use]
    fn take_generated_audio_video(&self, id: RequestId) -> Option<GeneratedAudioVideo>;
}

/// Test stub implementing [`EngineHandle`] with a canned token list.
///
/// `submit()` returns a pre-loaded [`AsyncTokenStream`] that yields the
/// configured tokens then marks done. `cancel()` is a no-op.
pub struct FakeEngine {
    tokens: Vec<i64>,
}

impl FakeEngine {
    #[must_use]
    pub fn new(tokens: Vec<i64>) -> Self {
        Self { tokens }
    }
}

impl EngineHandle for FakeEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        for &tok in &self.tokens {
            stream.push_token(tok).expect("FakeEngine: buffer full");
        }
        stream.mark_done();
        Ok(stream)
    }

    fn cancel(&self, _id: RequestId) {}

    // Test stub: `0` opts out of ingress geometry validation.
    fn vocab_size(&self) -> usize {
        0
    }

    fn max_seq_len(&self) -> usize {
        0
    }

    fn is_serving(&self) -> bool {
        true
    }

    fn reset_prefix_cache(&self) -> Option<tokio::sync::oneshot::Receiver<usize>> {
        None
    }
}

/// Test spy implementing [`EngineHandle`] that records whether `cancel` was called.
///
/// `submit()` behaves like [`FakeEngine`]: returns a pre-loaded stream with the
/// configured tokens. `cancel()` sets an atomic flag so tests can assert
/// that cancellation occurred after a client disconnects mid-stream.
pub struct CancelSpyEngine {
    tokens: Vec<i64>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
}

impl CancelSpyEngine {
    /// Create a new spy engine with the given canned token list.
    #[must_use]
    pub fn new(tokens: Vec<i64>) -> Self {
        Self {
            tokens,
            cancelled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    /// Returns `true` if [`cancel`](EngineHandle::cancel) has been called at least once.
    #[must_use]
    pub fn was_cancelled(&self) -> bool {
        self.cancelled.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl EngineHandle for CancelSpyEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        // The stream is pre-loaded and marked done before returning, so tests
        // relying on cancel() must use more tokens than the server's channel
        // capacity to guarantee the streaming task observes the disconnect.
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        for &tok in &self.tokens {
            stream
                .push_token(tok)
                .expect("CancelSpyEngine: buffer full");
        }
        stream.mark_done();
        Ok(stream)
    }

    fn cancel(&self, _id: RequestId) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Release);
    }

    // Test stub: `0` opts out of ingress geometry validation.
    fn vocab_size(&self) -> usize {
        0
    }

    fn max_seq_len(&self) -> usize {
        0
    }

    fn is_serving(&self) -> bool {
        true
    }

    fn reset_prefix_cache(&self) -> Option<tokio::sync::oneshot::Receiver<usize>> {
        None
    }
}

#[cfg(test)]
mod tests {
    use smallvec::smallvec;

    use super::*;

    #[test]
    fn queue_depth_check_is_unbounded_at_zero_and_refuses_at_the_cap() {
        assert_eq!(check_queue_depth(usize::MAX, 0), Ok(()));
        assert_eq!(check_queue_depth(3, 4), Ok(()));
        let full = check_queue_depth(4, 4).expect_err("at the cap");
        assert_eq!(
            full,
            EngineError::QueueFull {
                queued: 4,
                max_queue_size: 4,
            }
        );
        assert!(full.to_string().contains("--max-queue-size 4"), "{full}");
        assert!(check_queue_depth(9, 4).is_err());
    }

    /// A text-only handle serves text with empty media, and refuses media,
    /// image generation and a hand-off loudly rather than dropping them.
    #[test]
    fn text_only_handle_refuses_what_it_cannot_serve() {
        let engine = FakeEngine::new(vec![7]);
        let stream = engine
            .submit(Submission::text(&[1, 2], 4, false))
            .expect("plain text is served");
        assert_eq!(stream.try_pop(), Some(7));

        let mut with_media = TextSubmit::default();
        with_media.media.content_keys = smallvec![42];
        let refused = |kind| {
            engine
                .submit(Submission {
                    tokens: &[1, 2],
                    tracker: None,
                    kind,
                })
                .unwrap_err()
        };
        assert_eq!(
            refused(SubmitKind::Text(with_media)),
            EngineError::MediaNotSupported
        );
        assert_eq!(
            refused(SubmitKind::Image {
                width: 512,
                height: 512,
                num_denoise_steps: 4,
                seed: None,
                guidance: None,
                conditioning_images: Arc::default(),
            }),
            EngineError::DiffusionNotSupported
        );
    }
}
