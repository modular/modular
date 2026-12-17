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
    disagg::{DisaggCapabilities, Disaggregation},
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
/// New variants land here as the engine surfaces additional rejection
/// modes (capacity, validation). Deliberately *exhaustive*: adding a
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
    /// The request asked to sample (`temperature > 0`) but the active sampler is
    /// the host argmax fallback, which reads no sampling parameter. Refused, not
    /// answered greedily: to a client, a silently ignored temperature is
    /// indistinguishable from the model preferring that token. Maps to
    /// `INVALID_ARGUMENT`: the client can resend with `temperature = 0`.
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
    /// An encoder-only engine was handed images that still need its vision
    /// tower, as `(content_key, reason)`. Maps to `FAILED_PRECONDITION` with
    /// the keys, as an unpulled image refused at ingest does.
    MediaUnpulled(Vec<(i64, &'static str)>),
    /// The grammar is one this engine already failed to compile, so a request
    /// carrying it would be refused. Maps to `INVALID_ARGUMENT` with the
    /// compiler's message, the status the request itself would end with.
    InvalidGrammar(String),
    /// Load shed: `queued` requests were already waiting for admission, at
    /// `Config::max_queue_size`. Returned before the request's stream exists,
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

/// Admission depth check behind `Config::max_queue_size`: `queued` requests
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

/// Abstraction over the engine submission interface.
///
/// Lives in `engine-core` (not `engine-driver`) so that `engine-server` can
/// compile and test against `FakeEngine` without depending on
/// `engine-driver`.
/// One request handed to [`EngineHandle::submit`]: the already-tokenized
/// prompt, its per-request tracker, and what to do with it.
pub struct Submission<'a> {
    pub tokens: &'a [i64],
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
    /// via [`EngineHandle::take_generated_image`]. An omitted `seed` or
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
    /// [`EngineHandle::take_generated_audio_video`]. The output geometry is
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

pub trait EngineHandle: Send + Sync {
    /// Shares the in-engine vision cache with media ingestion, if enabled.
    fn vision_embedding_cache(
        &self,
    ) -> Option<std::sync::Arc<std::sync::Mutex<crate::VisionEmbeddingCache>>> {
        None
    }

    /// Submit a request. Returns an [`AsyncTokenStream`] yielding generated
    /// tokens (or, for a diffusion request, one completed denoise step index
    /// per token), or an [`EngineError`] when the engine refuses it. A handle
    /// with no path for the request's [`SubmitKind`] answers
    /// [`SubmitKind::unsupported`].
    ///
    /// # Errors
    /// See [`EngineError`] for the exhaustive list.
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError>;

    /// The exact image tensor-program recipe, if one is configured.
    fn image_program(&self) -> Option<Arc<crate::image_program::ImageProgramManifest>> {
        None
    }

    /// How a keyframe request's prompt presents its images, or why an
    /// audio-video request may carry no keyframes: the served bundle lacks the
    /// stages, the `image_presentation` or the `image_preprocess`. The
    /// default answers [`ConditionError::KeyframesUnsupported`].
    ///
    /// # Errors
    /// Why this replica serves no keyframes.
    fn keyframe_presentation(&self) -> Result<ImagePresentation, ConditionError> {
        Err(ConditionError::KeyframesUnsupported)
    }

    /// The bounds an audio-video request is admitted against, so the service
    /// can reject a misrouted request before it allocates a stream. `None`
    /// when this replica serves no schema v2 bundle -- which is also the
    /// answer `GetModelInfo` advertises as
    /// `supports_audio_video_generation` -- and on a schema v2 bundle whose
    /// video decode is a placeholder, since the surface asks for full clips and
    /// the engine refuses every one of those.
    #[must_use]
    fn audio_video_bounds(&self) -> Option<AudioVideoRequestBounds> {
        None
    }

    /// The exact frame-count video recipe served by this replica.
    fn video_program(&self) -> Option<Arc<crate::tensor_program::VideoProgramManifest>> {
        None
    }

    /// Consume a finished video exactly once, after its denoise stream ends.
    fn take_generated_video(&self, _id: RequestId) -> Option<crate::tensor_program::FinishedVideo> {
        None
    }

    /// Whether this replica was booted on a diffusion bundle (text-to-image or
    /// text-to-audio-video).
    ///
    /// `Generate` answers token requests only and a diffusion replica has no
    /// token model behind the submit path -- the denoise executor panics on a
    /// sequence that carries no diffusion job -- so the service refuses text
    /// admission on this rather than on the advertised capabilities alone: a
    /// schema v2 bundle advertises no image capability, and one whose video
    /// decode is a placeholder advertises no audio-video bounds either.
    ///
    /// The default answers `false`, so token-serving implementors need no
    /// change.
    #[must_use]
    fn serves_diffusion(&self) -> bool {
        false
    }

    /// Whether a [`SubmitKind::LabelScoring`] request can be answered. Reported as
    /// `supports_label_scoring` over `GetModelInfo`. Default `false`.
    fn supports_label_scoring(&self) -> bool {
        false
    }

    /// A pipeline prefill coordinator's capacity, read without waiting on its
    /// loop; `None` for an engine that has no admission queue to report. The
    /// service attaches it to every export's response metadata.
    fn capacity_snapshot(&self) -> Option<CapacitySnapshot> {
        None
    }

    /// What this replica supports in a hand-off. `None` when it serves neither
    /// role.
    fn disagg_capabilities(&self) -> Option<DisaggCapabilities> {
        None
    }

    /// Requests a decoder seat and initial KV allocation on the engine loop.
    /// `grammar` is the wire frame the import will carry, if any.
    fn reserve_kv_import(
        &self,
        tokens: Vec<i64>,
        max_new_tokens: usize,
        lease: std::time::Duration,
        grammar: Option<String>,
    ) -> tokio::sync::oneshot::Receiver<Result<crate::disagg::ImportReservation, EngineError>> {
        let _ = (tokens, max_new_tokens, lease, grammar);
        let (tx, rx) = tokio::sync::oneshot::channel();
        let _ = tx.send(Err(EngineError::DisaggregationNotSupported));
        rx
    }

    /// The decode seats an import-role engine's scheduler last published,
    /// summed over its replicas. `None` when the engine does not import.
    fn decode_occupancy(&self) -> Option<crate::disagg::DecodeOccupancy> {
        None
    }

    /// Refuses a reservation asked now `no_seat` from the seats the scheduler
    /// last published, without queueing it to the engine loop, and counts it.
    /// `Some` with the occupancy it refused on, or `None` when the ask must go
    /// to [`Self::reserve_kv_import`].
    fn refuse_kv_import_for_seats(&self) -> Option<crate::disagg::DecodeOccupancy> {
        None
    }

    /// Releases an unused decoder grant. Consumption and release are ordered.
    fn release_kv_import(&self, token: Vec<u8>) {
        let _ = token;
    }

    /// Retires an unused grant and proves no import consumed it, ordered with admission.
    fn retire_kv_import(&self, token: Vec<u8>) -> tokio::sync::oneshot::Receiver<bool> {
        let _ = token;
        let (reply, receiver) = tokio::sync::oneshot::channel();
        let _ = reply.send(false);
        receiver
    }

    /// Release the export `handle` names before its lease runs out. Returns
    /// whether a held lease was dropped; idempotent.
    fn release_kv_export(&self, handle: &[u8]) -> bool {
        let _ = handle;
        false
    }

    /// Releases a single-use handoff proven never to have been sent to decode.
    fn release_unused_kv_export(&self, handle: &[u8]) -> bool {
        self.release_kv_export(handle)
    }

    /// Releases an unsent pipeline export whose terminal handle was lost.
    fn release_unused_kv_reservation(&self, _reservation: &[u8]) -> bool {
        false
    }

    /// Remove and return the finished image for `id`, once its progress
    /// stream has completed. `None` if the engine has no diffusion path, the
    /// request is unknown, or the image was already taken.
    #[must_use]
    fn take_generated_image(&self, id: RequestId) -> Option<GeneratedImage> {
        let _ = id;
        None
    }

    /// Remove and return the finished audio-video clip for `id`, once its
    /// progress stream has completed. `None` if the engine serves no schema v2
    /// bundle, the request is unknown, or the clip was already taken.
    #[must_use]
    fn take_generated_audio_video(&self, id: RequestId) -> Option<GeneratedAudioVideo> {
        let _ = id;
        None
    }

    fn cancel(&self, id: RequestId);

    /// Model vocabulary size, used to validate request token IDs at ingress.
    /// Mandatory (no default) so an impl can't silently disable validation;
    /// a test stub may return `0` to opt out.
    #[must_use]
    fn vocab_size(&self) -> usize;

    /// Longest sequence a request may reach, used to validate request
    /// geometry at ingress: the compiled `max_seq_len`, less the tail a
    /// speculative step writes past a row's committed length on a spec boot.
    /// Mandatory (see [`Self::vocab_size`]); a test stub may return `0` to opt out.
    #[must_use]
    fn max_seq_len(&self) -> usize;

    /// Whether this replica can still serve traffic. `false` is terminal.
    /// Defaulted: a handle with no loop to lose has nothing to report.
    #[must_use]
    fn is_serving(&self) -> bool {
        true
    }

    /// Drop every cached page no request holds. The reply carries how many,
    /// summed across cache classes, and closes unanswered if the engine loop
    /// stops first. `None` if the handle has no prefix cache at all.
    fn reset_prefix_cache(&self) -> Option<tokio::sync::oneshot::Receiver<usize>> {
        None
    }

    /// Downgrade the import output reserve to `full` at the engine loop's
    /// next scheduling pass, waking an idle loop for it. Not queued behind
    /// other controls. A no-op on a handle with no scheduler.
    fn downgrade_import_output_reserve(&self) {}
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
        assert!(engine.take_generated_image(RequestId(1)).is_none());
    }
}
