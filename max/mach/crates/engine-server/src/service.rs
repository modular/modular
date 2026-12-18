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
//! `InferenceServiceImpl` — tonic gRPC Generate handler.
//!
//! Implements the `InferenceEngine` service trait generated in `engine-proto`.
//! Validates requests, calls [`EngineHandle::submit`], and streams
//! tokens back via an mpsc channel + [`ReceiverStream`]. Client disconnects are
//! detected via `tx.closed()` or failed sends and trigger [`EngineHandle::cancel`]
//! to free KV-cache slots promptly.

use std::{
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::{
    AdmittedPrompt, AsyncTokenStream, CapacitySnapshot, ConditionError, ConditionKind,
    ConditionRole, DiffusionCondition, DiffusionRequestBounds, DiffusionRequestError, EngineError,
    EngineHandle, GrammarSpec, ImagePresentation, LabelScoring, LabelScoringError, MediaInput,
    MediaModality, PrefillRefusal, PrefillRefusalReason, PreparedMedia, RequestId,
    SamplerOverrides, StreamError, Submission, SubmitKind, TextSubmit, admit_keyframes,
    disagg::{
        DecodeOccupancy, DisaggCapabilities, Disaggregation, ImportRefusal, KvExport, KvImport,
        KvTransferError,
    },
    engine_handle::{
        AudioVideoHandle, DisaggRoles, ExportRelease, ImageGenerationHandle, KvExportHandle,
        KvImportHandle,
    },
    watermark::{WatermarkParameters, WatermarkRequest},
};
use engine_proto::{
    DisaggregationCapabilities, FinishReason, GenerateAudioVideoRequest,
    GenerateAudioVideoResponse, GenerateImageRequest, GenerateImageResponse, GenerateRequest,
    GenerateResponse, GetModelInfoRequest, GetModelInfoResponse, ImageProgress, LabelScores,
    ReleaseKvExportRequest, ReleaseKvExportResponse, ResetPrefixCacheRequest,
    ResetPrefixCacheResponse, WatermarkStatus, disaggregation_params,
    generate_audio_video_response, generate_image_response,
    inference_engine_server::InferenceEngine,
};
use engine_telemetry::{
    metrics::{
        ClientDisconnectPhase, EncoderPullOutcome, MediaIngressRejectReason, MediaItemModality,
        RequestFinishReason, RequestModality, RequestRejectionReason, ReservationOutcome,
        record_disagg_reservation_outcome, record_media_encoder_pull, record_media_ingress_reject,
        record_media_item_size, record_media_items, record_media_items_per_request,
        record_oversized_cache_hint, record_request_output_budget, record_request_rejection,
    },
    timing::{RequestTracker, WatermarkAdmission},
};
use multimodal::{MediaCountCaps, minimax_m3::LayoutHint};
use opentelemetry::{propagation::TextMapPropagator as _, trace::TraceContextExt as _};
use opentelemetry_sdk::propagation::TraceContextPropagator;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{
    Request, Response, Status,
    metadata::{Ascii, MetadataValue},
};
use tracing::{Instrument as _, debug, error, info, warn};
use tracing_opentelemetry::OpenTelemetrySpanExt as _;

use crate::{
    instrumentation::{
        build_request_span, record_generate_geometry, record_generate_media,
        record_generate_summary, spawn_deferred_metrics, stream_error_kind,
    },
    media::{EncoderSource, MediaPrepareError, MediaPreprocessor},
};

/// Capacity of the per-request mpsc channel (in tokens).
///
/// Large enough not to back-pressure the streaming task under typical
/// network conditions, but bounded so that a slow client cannot force
/// unbounded memory allocation.
const CHANNEL_CAPACITY: usize = 128;

/// Most candidate tokens one `score_labels` request may carry. A decision model
/// asks about a handful of labels, so this bounds the terminal message and the
/// host gather per row, not a real use.
const MAX_SCORE_LABELS: usize = 64;

/// Map an engine-side error to the corresponding gRPC status code so
/// clients can distinguish "retry later" from "stop trying".
/// `EngineError` is exhaustive on purpose: new variants break this
/// match at compile time.
fn engine_error_to_status(err: &EngineError) -> Status {
    match err {
        EngineError::EngineShuttingDown => {
            Status::unavailable("engine is shutting down; retry against another replica")
        }
        EngineError::EngineLoopStopped => Status::unavailable(err.to_string()),
        EngineError::InvalidSampling(e) => {
            Status::invalid_argument(format!("invalid sampling parameters: {e}"))
        }
        EngineError::MediaNotSupported => Status::failed_precondition(
            "engine cannot attach media to requests; route multimodal requests to a \
             vision-capable replica",
        ),
        EngineError::DiffusionNotSupported => Status::failed_precondition(
            "this replica serves no diffusion bundle; route image-generation requests \
             to a diffusion replica",
        ),
        EngineError::AudioVideoNotSupported => Status::failed_precondition(
            "this replica does not serve audio-video requests; route audio-video requests \
             to an audio-video replica",
        ),
        EngineError::InvalidDiffusion(
            DiffusionRequestError::NotAudioVideo
            | DiffusionRequestError::GeometryMismatch { .. }
            | DiffusionRequestError::StepsOutOfBounds { .. }
            | DiffusionRequestError::PromptTooLong { .. }
            | DiffusionRequestError::EmptyPrompt
            | DiffusionRequestError::TokenOutOfVocab { .. }
            | DiffusionRequestError::NonFiniteGuidance
            | DiffusionRequestError::DurationOutOfBounds { .. },
        ) => Status::invalid_argument(err.to_string()),
        EngineError::InvalidCondition(e) => condition_status(e),
        EngineError::ExportCapacityExhausted | EngineError::ImportCapacityExhausted(_) => {
            Status::resource_exhausted(err.to_string())
        }
        EngineError::ImportReservationExpired => {
            let mut status = Status::failed_precondition(err.to_string());
            status.metadata_mut().insert(
                "mach-import-not-started",
                "true".parse().expect("literal metadata"),
            );
            status
        }
        EngineError::DisaggregationNotSupported | EngineError::FeatureNotSupported(_) => {
            Status::failed_precondition(err.to_string())
        }
        // `SamplingUnsupported` is raised only for a request that asked to
        // sample, and its message tells the client to send `temperature = 0`.
        EngineError::SamplingUnsupported | EngineError::RequestNotSupported(_) => {
            Status::invalid_argument(err.to_string())
        }
        EngineError::InvalidGrammar(message) => Status::invalid_argument(message.clone()),
        EngineError::InvalidWatermark(message) => Status::invalid_argument(*message),
        EngineError::MediaUnpulled(items) => unpulled_status(items),
        // Before any stream exists, so the orchestrator answers 429 or retries
        // the request on another replica.
        EngineError::QueueFull { .. } => Status::resource_exhausted(err.to_string()),
        EngineError::PrefillRefused(refusal) => prefill_refusal_status(refusal),
    }
}

fn diffusion_rejection_reason(e: &DiffusionRequestError) -> RequestRejectionReason {
    match e {
        DiffusionRequestError::PromptTooLong { .. } => RequestRejectionReason::InputTooLong,
        DiffusionRequestError::EmptyPrompt => RequestRejectionReason::EmptyInput,
        DiffusionRequestError::TokenOutOfVocab { .. } => RequestRejectionReason::TokenOutOfVocab,
        DiffusionRequestError::NotAudioVideo => {
            RequestRejectionReason::AudioVideoGenerationUnavailable
        }
        DiffusionRequestError::GeometryMismatch { .. }
        | DiffusionRequestError::StepsOutOfBounds { .. }
        | DiffusionRequestError::NonFiniteGuidance
        | DiffusionRequestError::DurationOutOfBounds { .. } => {
            RequestRejectionReason::InvalidDiffusionBounds
        }
    }
}

/// A refused condition: a replica without keyframes is a routing error, like
/// an audio-video request on a text replica; anything else is the client's.
fn condition_status(e: &ConditionError) -> Status {
    match e {
        ConditionError::KeyframesUnsupported | ConditionError::KeyframesNeedImagePresentation => {
            Status::failed_precondition(format!("invalid audio-video condition: {e}"))
        }
        _ => Status::invalid_argument(format!("invalid audio-video condition: {e}")),
    }
}

fn condition_rejection_reason(e: &ConditionError) -> RequestRejectionReason {
    match e {
        ConditionError::KeyframesUnsupported | ConditionError::KeyframesNeedImagePresentation => {
            RequestRejectionReason::KeyframesUnsupported
        }
        _ => RequestRejectionReason::InvalidCondition,
    }
}

/// How a refusal names a wire enum value this build does not map.
fn wire_enum_label(value: i32) -> String {
    if value == 0 {
        "unspecified".to_string()
    } else {
        format!("unknown ({value})")
    }
}

/// The request's conditions as the engine admits them, in keyframe order,
/// and the prompt it builds from the plain `tokens`. A kind or role the wire
/// leaves unset, or one this build does not know, is refused by the rule it
/// breaks.
fn admit_conditions(
    conditions: Vec<engine_proto::Condition>,
    tokens: &[i64],
    presentation: Result<ImagePresentation, ConditionError>,
) -> Result<AdmittedPrompt<'_>, ConditionError> {
    use engine_proto::{ConditionKind as WireKind, ConditionRole as WireRole};
    if conditions.is_empty() {
        return admit_keyframes(Vec::new(), tokens, presentation.as_ref());
    }
    let presentation = presentation?;
    let converted = conditions
        .into_iter()
        .enumerate()
        .map(|(index, c)| {
            let kind = match WireKind::try_from(c.kind) {
                Ok(WireKind::Image) => ConditionKind::Image,
                Ok(WireKind::Video) => ConditionKind::Video,
                Ok(WireKind::VideoAudio) => ConditionKind::VideoAudio,
                Ok(WireKind::Audio) => ConditionKind::Audio,
                Ok(WireKind::Unspecified) | Err(_) => {
                    return Err(ConditionError::NotImage {
                        index,
                        kind: wire_enum_label(c.kind),
                    });
                }
            };
            let role = match WireRole::try_from(c.role) {
                Ok(WireRole::Keyframe) => ConditionRole::Keyframe,
                Ok(WireRole::Reference) => ConditionRole::Reference,
                Ok(WireRole::Unspecified) | Err(_) => {
                    return Err(ConditionError::NotKeyframe {
                        index,
                        role: wire_enum_label(c.role),
                    });
                }
            };
            Ok(DiffusionCondition {
                kind,
                media_type: c.media_type,
                role,
                frame_index: c.frame_index,
                data: Arc::from(c.data),
                params: c.params.into_iter().collect(),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    admit_keyframes(converted, tokens, Ok(&presentation))
}

/// Names the images an engine could not pull, as `<content_key>=<reason>`
/// pairs joined by commas, so the router retries only those keys.
const UNPULLED_METADATA: &str = "mach-media-unpulled";

/// An engine's refusal of images it could not pull and will not encode, at
/// call open: `FAILED_PRECONDITION`, which a router answers by making the
/// named keys ready again, or sending their bytes, and retrying.
fn unpulled_status(items: &[(i64, &'static str)]) -> Status {
    let named = items
        .iter()
        .map(|(key, reason)| format!("{key}={reason}"))
        .collect::<Vec<_>>()
        .join(",");
    let mut status = Status::failed_precondition(format!(
        "this engine could not pull or encode these images; unpulled: {named}"
    ));
    let metadata = status.metadata_mut();
    if let Ok(value) = named.parse() {
        metadata.insert(UNPULLED_METADATA, value);
    }
    metadata.insert(
        REFUSAL_METADATA,
        "media_unpulled".parse().expect("literal metadata"),
    );
    status
}

/// The metadata a capacity refusal carries: why, when to retry, and the
/// prefill engine's capacity (also on every export's response headers).
const REFUSAL_METADATA: &str = "mach-refusal";
const RETRY_AFTER_METADATA: &str = "mach-retry-after-ms";
const CAPACITY_METADATA: &str = "mach-capacity";
/// The metadata every `Generate` answer carries when `--model-version` is
/// set. A router sends it on to API clients.
pub const MODEL_VERSION_METADATA: &str = "mach-model-version";

/// A pipeline prefill engine's capacity refusal as a router reads it, before
/// the response stream exists or as the stream's terminal status (where the
/// metadata travels in the trailers).
fn prefill_refusal_status(refusal: &PrefillRefusal) -> Status {
    let mut status = Status::resource_exhausted(refusal.to_string());
    let metadata = status.metadata_mut();
    metadata.insert(
        REFUSAL_METADATA,
        MetadataValue::from_static(refusal.reason.token()),
    );
    metadata.insert(
        RETRY_AFTER_METADATA,
        u64::try_from(refusal.retry_after.as_millis())
            .unwrap_or(u64::MAX)
            .into(),
    );
    metadata.insert(CAPACITY_METADATA, capacity_metadata(&refusal.capacity));
    status
}

/// A pipeline prefill engine's capacity as the `mach-capacity` metadata a
/// router parses: space-separated `key=value` pairs of decimal integers.
fn capacity_metadata(capacity: &CapacitySnapshot) -> MetadataValue<Ascii> {
    let CapacitySnapshot {
        active,
        cap,
        queued,
        queued_tokens,
        queued_uncached,
        drain_tps,
    } = capacity;
    format!(
        "active={active} cap={cap} queued={queued} queued_tokens={queued_tokens} \
         queued_uncached={queued_uncached} drain_tps={drain_tps}"
    )
    .parse()
    .expect("ASCII keys and decimal values")
}

/// Metadata carrying the decoder's [`DecodeOccupancy`] on a grant or a
/// capacity refusal.
const OCCUPANCY_METADATA: &str = "mach-decode-occupancy";

fn insert_decode_occupancy(
    metadata: &mut tonic::metadata::MetadataMap,
    occupancy: Option<DecodeOccupancy>,
) {
    if let Some(value) = occupancy.and_then(|occupancy| occupancy.to_string().parse().ok()) {
        metadata.insert(OCCUPANCY_METADATA, value);
    }
}

/// A reservation's refusal status. A capacity refusal also names its reason
/// and carries the decoder's occupancy in metadata, so a router can skip a
/// full decoder without parsing the message.
fn reservation_refusal_status(err: &EngineError, occupancy: Option<DecodeOccupancy>) -> Status {
    let mut status = engine_error_to_status(err);
    if let EngineError::ImportCapacityExhausted(refusal) = err {
        let metadata = status.metadata_mut();
        metadata.insert(
            REFUSAL_METADATA,
            tonic::metadata::MetadataValue::from_static(refusal.outcome().label()),
        );
        insert_decode_occupancy(metadata, occupancy);
    }
    status
}

/// Largest KV handle a `KvImport` may carry. It matches the exporter's bound
/// (`MAX_HANDLE_BYTES` in `engine-disagg`), since a handle lists every page of
/// the request.
const MAX_KV_HANDLE_BYTES: usize = 64 * 1024 * 1024;

struct ImportSubmissionGuard {
    engine: Arc<dyn EngineHandle>,
    owner: Arc<engine_core::disagg::ImportAdmission>,
    id: engine_core::RequestId,
    armed: bool,
}

impl Drop for ImportSubmissionGuard {
    fn drop(&mut self) {
        if self.armed && self.owner.cancel() {
            self.engine.cancel(self.id);
        }
    }
}

/// Whether a replica advertising handle `schema` serves pipeline hand-offs,
/// which carry a decoder grant: schema 2 on the class-based pool, 3 on the
/// unified pool (`engine_disagg::pipeline::PIPELINE_SCHEMA_VERSION`).
fn pipeline_schema(schema: u32) -> bool {
    schema >= 2
}

/// The request's part in a prefill/decode hand-off, from the wire.
fn disaggregation_from_proto(
    params: Option<engine_proto::DisaggregationParams>,
) -> Result<Option<Disaggregation>, Status> {
    match params.and_then(|params| params.role) {
        None => Ok(None),
        Some(disaggregation_params::Role::KvExport(export)) => {
            let lease =
                (export.lease_ms > 0).then(|| Duration::from_millis(u64::from(export.lease_ms)));
            let mut kv = KvExport::new(lease);
            kv.reservation = export.reservation;
            Ok(Some(Disaggregation::Export(Arc::new(kv))))
        }
        Some(disaggregation_params::Role::KvImport(import)) => {
            if import.kv_handle.is_empty() || import.kv_handle.len() > MAX_KV_HANDLE_BYTES {
                record_request_rejection(RequestRejectionReason::InvalidKvHandle);
                return Err(Status::invalid_argument(format!(
                    "kv_handle must hold 1 to {MAX_KV_HANDLE_BYTES} bytes, got {}",
                    import.kv_handle.len()
                )));
            }
            let mut kv = KvImport::new(Arc::from(import.kv_handle));
            kv.reservation = import.reservation;
            Ok(Some(Disaggregation::Import(Arc::new(kv))))
        }
    }
}

fn disaggregation_capabilities_to_proto(caps: DisaggCapabilities) -> DisaggregationCapabilities {
    DisaggregationCapabilities {
        kv_export: caps.kv_export,
        kv_import: caps.kv_import,
        schema_version: caps.schema_version,
        transport: caps.transport,
        compat_digest: caps.compat_digest,
        tp_degree: caps.tp_degree,
        page_size: caps.page_size,
        media: caps.media,
        dcp_size: caps.dcp_size,
        dcp_interleave: caps.dcp_interleave,
        page_geometry: caps.page_geometry,
    }
}

/// Why an export finished without a handle, as the status its router reads:
/// every one of them means "serve this request locally".
fn export_error_to_status(err: &KvTransferError) -> Status {
    match err {
        KvTransferError::NoCapacity => Status::resource_exhausted(err.to_string()),
        KvTransferError::Unsupported => Status::failed_precondition(err.to_string()),
        _ => Status::unavailable(format!("KV export failed: {err}")),
    }
}

/// A scoring failure as a status: an unscorable candidate is the client's to
/// fix, an unusable logits row is the engine's.
fn label_scoring_error_to_status(err: &LabelScoringError) -> Status {
    match err {
        LabelScoringError::CandidateOutOfVocab(_) => Status::invalid_argument(err.to_string()),
        LabelScoringError::UnusableLogits => Status::internal(err.to_string()),
    }
}

/// Imported prompt tokens for a terminal message: set only for an import.
fn terminal_imported_prompt_tokens(tracker: &RequestTracker) -> Option<u32> {
    tracker
        .imported_prompt_tokens()
        .map(|tokens| u32::try_from(tokens).unwrap_or(u32::MAX))
}

/// Replaces the served model's per-request media-count caps
/// (`Profile::media_count_caps`) with one cap of N items of either kind. The
/// orchestrator is the only intended client, but the gRPC surface is
/// reachable by anything in-cluster, so the engine enforces its own bound
/// rather than paying decode cost for work it would refuse. Set it together
/// with the orchestrator's `MAMMOTH_ORCHESTRATOR_MAX_MEDIA_ITEMS`: whichever
/// side is lower refuses the request.
const MAX_MEDIA_ITEMS_ENV: &str = "MACH_ENGINE_MAX_MEDIA_ITEMS";

/// The operator's override of the per-request media-count caps, read from the
/// environment once; `None` leaves the served model's caps in force.
fn media_items_override() -> Option<usize> {
    static CAP: OnceLock<Option<usize>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let raw = std::env::var(MAX_MEDIA_ITEMS_ENV).ok()?;
        let cap = parse_max_media_items(&raw);
        if let Some(cap) = cap {
            info!(
                name = MAX_MEDIA_ITEMS_ENV,
                cap, "per-request media-item cap overrides the model's"
            );
        } else {
            warn!(
                name = MAX_MEDIA_ITEMS_ENV,
                value = raw,
                "not a positive integer; keeping the model's media-count caps"
            );
        }
        cap
    })
}

/// `model`'s caps, unless [`MAX_MEDIA_ITEMS_ENV`] overrides them.
fn media_count_caps(model: MediaCountCaps) -> MediaCountCaps {
    media_items_override().map_or(model, MediaCountCaps::uniform)
}

/// A positive integer, so a typo cannot disable the bound.
fn parse_max_media_items(raw: &str) -> Option<usize> {
    raw.trim().parse::<usize>().ok().filter(|cap| *cap > 0)
}

/// Each item's disaggregated encoder, if the router named one. Only an image
/// can be pulled; an endpoint on a video is ignored (the engine demuxes and
/// encodes video itself), never a reason to fail the request. Only an image
/// carries a media handle beside its endpoint.
fn encoder_sources(items: &[engine_proto::MediaItem]) -> Vec<Option<EncoderSource>> {
    if items.iter().all(|item| item.encoder_endpoint.is_empty()) {
        return Vec::new();
    }
    items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            if item.encoder_endpoint.is_empty() {
                return None;
            }
            let image = item.modality == engine_proto::MediaModality::Image as i32;
            let bare_video = item.modality == engine_proto::MediaModality::Video as i32
                && item.payload.is_none();
            if !image && !bare_video {
                warn!(
                    index = i,
                    "ignoring an encoder endpoint on a non-image media item"
                );
                record_media_encoder_pull(EncoderPullOutcome::Skipped);
                return None;
            }
            Some(EncoderSource {
                endpoint: item.encoder_endpoint.clone(),
                handle: (image && !item.encoder_handle.is_empty())
                    .then(|| item.encoder_handle.clone()),
            })
        })
        .collect()
}

/// Converts wire `MediaItem`s into engine-core [`MediaInput`]s. Accepts BOTH
/// image and video modalities — video bytes do reach the ingest layer and
/// its demuxer, and are gated there (a model without a video preprocessor
/// rejects the request) — and rejects over-cap item counts,
/// unspecified/unknown modalities, URL payloads (`UNIMPLEMENTED` in phase 1),
/// and missing payloads (`INVALID_ARGUMENT`), except, when `pulls_bare`, an
/// image with an encoder endpoint, a width and a height, which ingest lays
/// out from those two once its rows are pulled. A layout hint passes through
/// as sent; ingest checks it against the served profile.
fn media_inputs_from_proto(
    items: Vec<engine_proto::MediaItem>,
    caps: MediaCountCaps,
    pulls_bare: bool,
) -> Result<Vec<MediaInput>, Status> {
    // Before the cap check on purpose: an over-cap request is exactly the one
    // the items-per-request panel exists to show, and recording after the
    // check would make it the one request that never appears.
    record_media_items_per_request(items.len() as u64);
    let videos = items
        .iter()
        .filter(|item| item.modality == engine_proto::MediaModality::Video as i32)
        .count();
    // An item of an unknown modality counts as an image here; the conversion
    // below refuses it.
    if let Err(over) = caps.check(items.len() - videos, videos) {
        record_media_ingress_reject(MediaIngressRejectReason::TooManyItems);
        // The knob is named here and not in the status, which the
        // orchestrator relays verbatim to an API client that cannot set it.
        warn!(
            count = over.count,
            limit = over.limit,
            kind = over.kind.noun(),
            overridden = media_items_override().is_some(),
            "refused a request over the per-request media-count cap: the served model's, \
             or {MAX_MEDIA_ITEMS_ENV} when overridden"
        );
        return Err(Status::invalid_argument(format!(
            "request carries {} {}; at most {} are accepted per request",
            over.count,
            over.kind.noun(),
            over.limit,
        )));
    }
    items
        .into_iter()
        .enumerate()
        .map(|(i, item)| {
            let modality = match engine_proto::MediaModality::try_from(item.modality) {
                Ok(engine_proto::MediaModality::Image) => MediaModality::Image,
                Ok(engine_proto::MediaModality::Video) => MediaModality::Video,
                Ok(engine_proto::MediaModality::Unspecified) | Err(_) => {
                    record_media_ingress_reject(MediaIngressRejectReason::UnknownModality);
                    return Err(Status::invalid_argument(format!(
                        "media item {i}: modality must be MEDIA_MODALITY_IMAGE or \
                         MEDIA_MODALITY_VIDEO"
                    )));
                }
            };
            let mut dimensions = None;
            let bytes: Arc<[u8]> = match item.payload {
                Some(engine_proto::media_item::Payload::Data(data)) => data.into(),
                Some(engine_proto::media_item::Payload::Url(_)) => {
                    record_media_ingress_reject(MediaIngressRejectReason::UrlUnimplemented);
                    return Err(Status::unimplemented(format!(
                        "media item {i}: url payloads are not supported yet; send raw \
                         encoded bytes"
                    )));
                }
                None if pulls_bare
                    && !item.encoder_endpoint.is_empty()
                    && item.width > 0
                    && item.height > 0 =>
                {
                    dimensions = Some((item.width, item.height));
                    Arc::from([])
                }
                None => {
                    record_media_ingress_reject(MediaIngressRejectReason::MissingPayload);
                    let why = if pulls_bare {
                        "; only an image with an encoder_endpoint, a width and a height may \
                         omit it"
                    } else {
                        ""
                    };
                    return Err(Status::invalid_argument(format!(
                        "media item {i}: missing payload{why}"
                    )));
                }
            };
            Ok(MediaInput {
                modality,
                bytes,
                declared_token_count: item.token_count,
                content_key: item.content_key,
                frame_count: item.frame_count,
                layout_hint: layout_hint_from_proto(item.layout_hint),
                dimensions,
                encoder_parts: item
                    .encoder_parts
                    .into_iter()
                    .map(|part| engine_core::media_ingest::PulledVideoPart {
                        part_id: part.part_id,
                        content_key: part.content_key,
                        rows: part.rows,
                        handle: part.encoder_handle,
                        embedding: None,
                    })
                    .collect(),
            })
        })
        .collect()
}

/// An absent hint and one with no field set are both the default layout.
fn layout_hint_from_proto(hint: Option<engine_proto::LayoutHint>) -> LayoutHint {
    hint.map_or(LayoutHint::NONE, |h| LayoutHint {
        max_long_side: h.max_long_side,
        fps: h.fps,
    })
}

/// Records the accepted media mix and each item's encoded size, at the one
/// point where both modalities are still visible as wire items. Ahead of the
/// preprocess call, so an item rejected or shed downstream still counts: this
/// is what arrived, and the rejection counters say what became of it.
fn record_media_ingress(inputs: &[MediaInput], image_items: usize, video_items: usize) {
    record_media_items(MediaItemModality::Image, image_items as u64);
    record_media_items(MediaItemModality::Video, video_items as u64);
    // An image sent without its bytes has no encoded size to record.
    for input in inputs.iter().filter(|input| !input.is_pulled_only()) {
        let modality = match input.modality {
            MediaModality::Image => MediaItemModality::Image,
            MediaModality::Video => MediaItemModality::Video,
        };
        record_media_item_size(modality, input.bytes.len() as u64);
    }
}

/// Per-modality media-item counts `(images, videos)` as declared on the wire.
/// A video counts once regardless of how many frames ingest expands it to.
fn media_modality_counts(inputs: &[MediaInput]) -> (usize, usize) {
    let mut images = 0;
    let mut videos = 0;
    for input in inputs {
        // Exhaustive on purpose: a future modality must not silently count as
        // an existing one.
        match input.modality {
            MediaModality::Image => images += 1,
            MediaModality::Video => videos += 1,
        }
    }
    (images, videos)
}

/// Decode the proto `StructuredOutput` message into the engine-core
/// [`GrammarSpec`].
fn grammar_spec_from_proto(so: engine_proto::StructuredOutput) -> GrammarSpec {
    GrammarSpec {
        grammar: so.grammar,
    }
}

/// Extract a validated W3C trace-id from a `traceparent` header value.
fn parse_w3c_trace_id(traceparent: &str) -> Option<String> {
    let carrier =
        std::collections::HashMap::from([("traceparent".to_string(), traceparent.to_string())]);
    let root = opentelemetry::Context::new();
    let context = TraceContextPropagator::new().extract_with_context(&root, &carrier);
    let span = context.span();
    let span_context = span.span_context();
    if !span_context.is_valid() {
        return None;
    }
    Some(span_context.trace_id().to_string())
}

/// W3C Trace Context trace-id from inbound gRPC metadata, or `None` if the
/// `traceparent` header is absent or invalid.
fn trace_id_from_metadata(md: &tonic::metadata::MetadataMap) -> Option<String> {
    let traceparent = md.get("traceparent")?.to_str().ok()?;
    parse_w3c_trace_id(traceparent)
}

/// External client-facing request id (`x-request-id` gRPC metadata), or `None`.
/// Distinct from the engine-internal `RequestId`; the join key a client uses to
/// follow one request across the whole stack.
fn client_request_id_from_metadata(md: &tonic::metadata::MetadataMap) -> Option<String> {
    Some(md.get("x-request-id")?.to_str().ok()?.to_string())
}

/// Per-request kernel-trace detail requested by the caller. `x-mach-trace-level`
/// (`off`/`batch`/`op`/`kernel-sampled`/`kernel`/`full`) takes precedence; else
/// `x-mach-trace` is a shorthand (`on` ⇒ `op`, `off` ⇒ `off`). Returns `None`
/// when neither header is present or the value is unparseable.
fn kernel_trace_level_from_metadata(
    md: &tonic::metadata::MetadataMap,
) -> Option<engine_telemetry::kernel_export::KernelTraceLevel> {
    use engine_telemetry::kernel_export::KernelTraceLevel;
    if let Some(v) = md.get("x-mach-trace-level").and_then(|v| v.to_str().ok()) {
        return KernelTraceLevel::parse(v);
    }
    let v = md.get("x-mach-trace").and_then(|v| v.to_str().ok())?;
    match KernelTraceLevel::parse(v)? {
        KernelTraceLevel::Off => Some(KernelTraceLevel::Off),
        // `on`/`true` (and any other on-value) → the cheap default detail.
        _ => Some(KernelTraceLevel::Op),
    }
}

/// The scheduler's recorded reason when it ended the request cleanly, else
/// `guess`.
fn terminal_finish_reason(
    tracker: &RequestTracker,
    guess: RequestFinishReason,
) -> RequestFinishReason {
    match tracker.finish_reason() {
        Some(reason @ (RequestFinishReason::Stop | RequestFinishReason::Length)) => reason,
        _ => guess,
    }
}

fn proto_finish_reason(reason: RequestFinishReason) -> FinishReason {
    if reason == RequestFinishReason::Length {
        FinishReason::Length
    } else {
        FinishReason::Stop
    }
}

/// The prefix-cache hit to report on a terminal `GenerateResponse`.
///
/// Always a number: the scheduler records one at admission for every request it
/// claims, and a request that never got that far reused nothing, which is 0.
/// Absence on the wire is reserved for an engine build that does not report the
/// figure at all, so this must not borrow it to mean zero.
///
/// Saturating rather than wrapping: a prompt long enough to overflow a `u32` is
/// already impossible, and a wrapped count would read as a plausible small hit.
fn terminal_cached_prompt_tokens(tracker: &RequestTracker) -> u32 {
    u32::try_from(tracker.cached_prompt_tokens().unwrap_or(0)).unwrap_or(u32::MAX)
}

/// Decode both wire fields together so an explicit false still conflicts
/// with an object. A protobuf oneof would silently keep the last field.
fn take_watermark(req: &mut GenerateRequest) -> Result<Option<WatermarkRequest>, Status> {
    match (req.watermark_request_enabled, req.watermark.take()) {
        (Some(_), Some(_)) => Err(Status::invalid_argument(
            "cannot supply both watermark and watermark_request_enabled",
        )),
        (enabled, None) => Ok(enabled.map(WatermarkRequest::Deployment)),
        (None, Some(_)) if req.score_labels.is_some() => Err(Status::invalid_argument(
            "watermark parameters require text generation",
        )),
        (None, Some(params)) => Ok(Some(WatermarkRequest::Parameters(Box::new(
            WatermarkParameters {
                enabled: params.enabled,
                version: params.version,
                message: params.message,
                key: params.key,
                hash_key: params.hash_key,
                delta: params.delta,
                reasoning: params.reasoning,
                context_window: params.context_window,
            },
        )))),
    }
}

/// An answer-only watermark starts on the token after the reasoning delimiter.
/// A response can end at the delimiter, including on a client stop sequence.
#[derive(Clone, Copy)]
enum WatermarkSegment {
    Waiting(i64),
    Ready,
    Fixed(WatermarkStatus),
}

impl WatermarkSegment {
    fn new(tracker: &RequestTracker) -> Self {
        match tracker.watermark() {
            None => Self::Fixed(WatermarkStatus::Unspecified),
            Some(WatermarkAdmission::NotRequested) => Self::Fixed(WatermarkStatus::NotWatermarked),
            Some(WatermarkAdmission::Greedy) => Self::Fixed(WatermarkStatus::Skipped),
            Some(WatermarkAdmission::Applied { marker }) => {
                marker.map_or(Self::Ready, Self::Waiting)
            }
        }
    }

    fn observe(&mut self, token: i64) {
        match *self {
            Self::Waiting(marker) if token == marker => *self = Self::Ready,
            Self::Ready => *self = Self::Fixed(WatermarkStatus::Watermarked),
            _ => {}
        }
    }

    fn status(self) -> i32 {
        match self {
            Self::Waiting(_) | Self::Ready => WatermarkStatus::Skipped as i32,
            Self::Fixed(status) => status as i32,
        }
    }
}

/// Map a terminal stream error (the engine force-failed the request) to
/// the gRPC status that ends the response stream. `StreamError` is
/// exhaustive on purpose: new variants break this match at compile time.
fn stream_error_to_status(err: &StreamError) -> Status {
    match err {
        StreamError::InvalidGrammar(msg)
        | StreamError::InvalidRequest(msg)
        | StreamError::MediaContentKeyMismatch(msg)
        | StreamError::VisionRowsExceedCapacity(msg) => Status::invalid_argument(msg.clone()),
        // Engine-side: no retry gives the client a different answer.
        StreamError::GrammarEnforcementFailed(msg)
        | StreamError::NumericalError(msg)
        | StreamError::ExecutionFailed(msg)
        | StreamError::DecodeStalled(msg)
        // The scheduler's backstop: ingest already refused every unpulled
        // image at call open, so reaching it is a bug, not a refusal a router
        // could answer by re-ensuring keys it is not told.
        | StreamError::MediaUnpulled(msg) => Status::internal(msg.clone()),
        StreamError::Cancelled => Status::cancelled("request cancelled"),
        StreamError::SlowConsumer => {
            Status::resource_exhausted("stream consumer too slow; output buffer full")
        }
        // All three are load-dependent, so retryable rather than client errors.
        // `KvPressureOverloaded` is intentionally retryable: the orchestrator
        // can redispatch to a less-loaded replica instead of treating the
        // request as permanently unservable.
        StreamError::KvAdmissionExhausted
        | StreamError::KvPressureOverloaded(_)
        | StreamError::GrammarCompileTimeout(_) => Status::resource_exhausted(err.to_string()),
        // Not retryable, unlike the three above: a retry loop keyed on
        // RESOURCE_EXHAUSTED would spin forever.
        StreamError::KvFootprintUnservable(msg) => Status::failed_precondition(msg.clone()),
        StreamError::EmbeddingPullUnsupported(msg) => Status::unimplemented(msg.clone()),
        StreamError::PrefillRefused(refusal) => prefill_refusal_status(refusal),
    }
}

/// Static identity and capability data reported by `GetModelInfo`.
///
/// Computed once at startup by the binary wiring the server (it knows the
/// model ID, the tokenizer location, and which sampler is active) and held
/// immutably for the lifetime of the service.
#[derive(Clone, Debug, Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent capabilities, each reported as its own GetModelInfo field"
)]
pub struct ModelInfo {
    /// Real model identifier the engine was started with (`--model-id`, e.g. a
    /// `HuggingFace` ID). Internal identity: feeds the trace-span `model` label
    /// and param resolution, not what clients see.
    pub model_id: String,
    /// Client-facing model id returned by `GetModelInfo`, set from
    /// `--served-model-name` (defaults to `model_id`). The only place the
    /// advertised name appears.
    pub served_model_name: String,
    /// Vocab fingerprint per the definition on `GetModelInfoResponse`;
    /// empty when the tokenizer could not be loaded.
    pub vocab_fingerprint: Vec<u8>,
    /// True only when a grammar backend built for this model and the active
    /// sampler applies token masks.
    pub supports_grammar: bool,
    /// True only when a vision model is loaded and the served model declares
    /// vision input slots, so requests carrying media can be embedded.
    pub supports_multimodal: bool,
    /// True only when the replica was booted with a diffusion bundle, so
    /// `GenerateImage` requests can be served.
    pub supports_image_generation: bool,
    /// Image-request bounds from the served bundle's manifest, set alongside
    /// `supports_image_generation` at boot. `None` on text replicas.
    pub diffusion: Option<DiffusionInfo>,
    /// The served artifact's `vision_config.json` and its hex sha256, sent to
    /// routers as is; `None` without media from an artifact.
    pub vision_config: Option<(Vec<u8>, String)>,
    /// Whether a [`SubmitKind::LabelScoring`] request can be answered.
    pub supports_label_scoring: bool,
    /// The watermark profile the engine applies; `None` when it watermarks
    /// nothing.
    pub watermark_profile: Option<&'static str>,
}

/// Per-request bounds for `GenerateImage`, read from the served bundle's
/// manifest by the binary at boot. The service enforces them at ingress so an
/// invalid request is rejected before any stream allocation; the engine's own
/// admission wall re-checks them for embedders that skip the service.
#[derive(Clone, Copy, Debug)]
pub struct DiffusionInfo {
    /// Compiled output width in pixels; requests must match exactly.
    pub width: u32,
    /// Compiled output height in pixels; requests must match exactly.
    pub height: u32,
    /// Steps to run when the request leaves `num_steps` at 0.
    pub default_steps: u32,
    /// Inclusive lower step bound from the bundle schedule.
    pub min_steps: u32,
    /// Inclusive upper step bound from the bundle schedule.
    pub max_steps: u32,
    /// Prompt capacity the text encoder was compiled at; longer prompts are
    /// rejected, shorter ones padded engine-side.
    pub max_prompt_tokens: u32,
}

impl DiffusionInfo {
    /// The engine's admission wall over the boot-time snapshot: delegates to
    /// the shared [`DiffusionRequestBounds::check_request`] impl, so the two
    /// walls cannot drift. `num_denoise_steps` must already be resolved (0 replaced
    /// by [`Self::default_steps`]).
    fn check_request(
        &self,
        width: u32,
        height: u32,
        num_denoise_steps: u32,
        prompt_tokens: usize,
    ) -> Result<(), DiffusionRequestError> {
        DiffusionRequestBounds {
            width: self.width,
            height: self.height,
            min_steps: self.min_steps,
            max_steps: self.max_steps,
            max_prompt_tokens: self.max_prompt_tokens,
        }
        .check_request(width, height, num_denoise_steps, prompt_tokens)
    }
}

/// Per-request geometry limits enforced at ingress, derived from the engine.
/// A field left `0` disables its check (test stubs only; production geometry is
/// always non-zero).
#[derive(Clone, Copy, Debug, Default)]
pub struct RequestLimits {
    /// Token IDs must lie in `[0, vocab_size)`. `0` disables the check.
    pub vocab_size: usize,
    /// ISL + committed OSL must not exceed this. `0` disables the check.
    pub max_seq_len: usize,
}

/// Largest `dkv_cache_hint` the engine will carry for a request.
///
/// Sized from the hint's own shape rather than from the transport: a hint
/// carries one packed hash per cached block, so its length tracks context
/// length, and the largest legitimate one measured is 175 KiB (a hybrid
/// model's two attention groups at 1M context). A megabyte is roughly six
/// times that, which leaves room for a longer context or a fatter instance
/// table while staying far below the transport's `MAX_GRPC_MESSAGE_BYTES`.
///
/// Worth checking at all because this is the one client-supplied field the
/// engine RETAINS, held per request until it finishes and multiplied by
/// in-flight concurrency. The connector owns the schema, so length is the only
/// property the engine can check.
const MAX_CACHE_HINT_BYTES: usize = 1024 * 1024;

/// tonic service implementation for the `InferenceEngine` gRPC service.
pub struct InferenceServiceImpl {
    engine: Arc<dyn EngineHandle>,
    /// The text-to-image bundle this replica serves, if any.
    image: Option<Arc<dyn ImageGenerationHandle>>,
    /// The text-to-audio-video bundle this replica serves, if any.
    audio_video: Option<Arc<dyn AudioVideoHandle>>,
    /// The KV hand-off roles this replica serves; `None` when it serves none.
    disagg: Option<DisaggRoles>,
    /// The in-engine vision cache media ingestion shares, if enabled.
    vision_cache: Option<Arc<std::sync::Mutex<engine_core::VisionEmbeddingCache>>>,
    default_max_new_tokens: usize,
    model_info: ModelInfo,
    request_limits: RequestLimits,
    request_counter: AtomicU64,
    /// Media ingestion pipeline; `None` when the served model has no vision
    /// path (media-bearing requests are then rejected by the
    /// `supports_multimodal` guard, or `FAILED_PRECONDITION` as a backstop).
    media: Option<Arc<MediaPreprocessor>>,
    /// Whether a full decoder refuses a reservation from its published seats
    /// before the scheduler sees it (`--disagg-reserve-fast-refusal`).
    reserve_fast_refusal: bool,
    /// `--model-version`, already checked as metadata. `None` sends nothing.
    model_version: Option<MetadataValue<Ascii>>,
}

impl InferenceServiceImpl {
    /// Construct a new service wrapping the given engine handle.
    ///
    /// Ingress geometry limits are read from the engine's mandatory
    /// [`EngineHandle::vocab_size`] / [`EngineHandle::max_seq_len`] accessors,
    /// so a production embedder validates without separate wiring.
    pub fn new(
        engine: Arc<dyn EngineHandle>,
        default_max_new_tokens: usize,
        model_info: ModelInfo,
    ) -> Self {
        let request_limits = RequestLimits {
            vocab_size: engine.vocab_size(),
            max_seq_len: engine.max_seq_len(),
        };
        Self {
            engine,
            image: None,
            audio_video: None,
            disagg: None,
            vision_cache: None,
            default_max_new_tokens,
            model_info,
            request_limits,
            request_counter: AtomicU64::new(0),
            media: None,
            reserve_fast_refusal: true,
            model_version: None,
        }
    }

    /// Whether a full decoder refuses a reservation `no_seat` on the RPC
    /// thread, from the seats its scheduler published (on by default). Off,
    /// every ask goes to the scheduler, which refuses it there.
    #[must_use]
    pub fn with_reserve_fast_refusal(mut self, on: bool) -> Self {
        self.reserve_fast_refusal = on;
        self
    }

    /// Tags every `Generate` answer, its refusals included, with
    /// [`MODEL_VERSION_METADATA`]. API clients see the value.
    #[must_use]
    pub fn with_model_version(mut self, version: MetadataValue<Ascii>) -> Self {
        self.model_version = Some(version);
        self
    }

    /// Attach the media ingestion pipeline (built by the binary when the
    /// served model has vision metadata and vision is enabled).
    #[must_use]
    pub fn with_media_preprocessor(mut self, media: Arc<MediaPreprocessor>) -> Self {
        // Resolved here, at startup, so a mistyped override warns before the
        // first image arrives rather than on it.
        media_items_override();
        self.media = Some(media);
        self
    }

    /// Serve `GenerateImage` from the text-to-image bundle `image` was booted
    /// on, and refuse text `Generate` requests.
    #[must_use]
    pub fn with_image_generation(mut self, image: Arc<dyn ImageGenerationHandle>) -> Self {
        self.image = Some(image);
        self
    }

    /// Serve `GenerateAudioVideo` from the schema v2 bundle `audio_video` was
    /// booted on, and refuse text `Generate` requests.
    #[must_use]
    pub fn with_audio_video(mut self, audio_video: Arc<dyn AudioVideoHandle>) -> Self {
        self.audio_video = Some(audio_video);
        self
    }

    /// Whether this replica was booted on a diffusion bundle, which has no
    /// token model behind `Generate`.
    fn serves_diffusion(&self) -> bool {
        self.image.is_some() || self.audio_video.is_some()
    }

    /// Serve the KV hand-off roles `disagg` names.
    #[must_use]
    pub fn with_disagg(mut self, disagg: DisaggRoles) -> Self {
        self.disagg = Some(disagg);
        self
    }

    /// Share the in-engine vision cache with media ingestion.
    #[must_use]
    pub fn with_vision_embedding_cache(
        mut self,
        cache: Option<Arc<std::sync::Mutex<engine_core::VisionEmbeddingCache>>>,
    ) -> Self {
        self.vision_cache = cache;
        self
    }

    /// What this replica advertises for a KV hand-off; `None` when it serves
    /// no role.
    fn disagg_capabilities(&self) -> Option<&DisaggCapabilities> {
        self.disagg.as_ref().map(|disagg| &disagg.capabilities)
    }

    /// The export role, when this replica serves one.
    fn kv_export(&self) -> Option<&Arc<dyn KvExportHandle>> {
        self.disagg.as_ref()?.export.as_ref()
    }

    /// The import role, when this replica serves one.
    fn kv_import(&self) -> Option<&Arc<dyn KvImportHandle>> {
        self.disagg.as_ref()?.import.as_ref()
    }

    /// Override the engine-derived ingress limits (test-only).
    #[cfg(test)]
    #[must_use]
    pub fn with_limits(mut self, limits: RequestLimits) -> Self {
        self.request_limits = limits;
        self
    }

    /// `UNAVAILABLE` unless the engine can still serve, so a dead replica
    /// answers no request that implies it is healthy.
    fn ensure_serving(&self) -> Result<(), Status> {
        if self.engine.is_serving() {
            return Ok(());
        }
        Err(Status::unavailable(
            "engine cannot serve requests; the replica must be restarted",
        ))
    }

    /// Reject any token id outside `[0, vocab_size)` with `INVALID_ARGUMENT`,
    /// before any stream allocation. A `0` vocab limit skips the check.
    fn validate_vocab(&self, token_ids: &[i64]) -> Result<(), Status> {
        let vocab_size = self.request_limits.vocab_size;
        if vocab_size > 0
            && let Some(&bad) = token_ids
                .iter()
                .find(|&&t| !engine_core::token::in_vocab(t, vocab_size))
        {
            record_request_rejection(RequestRejectionReason::TokenOutOfVocab);
            return Err(Status::invalid_argument(format!(
                "token id {bad} out of range [0, {vocab_size})"
            )));
        }
        Ok(())
    }

    /// Validate request geometry before any stream allocation. Returns the
    /// effective `max_new_tokens` (clamped so `ISL + OSL <= max_seq_len`), or
    /// `INVALID_ARGUMENT` for an out-of-vocab token or a prompt with no
    /// generation position. A `0` limit skips its check.
    fn validate_geometry(&self, token_ids: &[i64], max_new_tokens: usize) -> Result<usize, Status> {
        self.validate_vocab(token_ids)?;
        let limits = self.request_limits;
        if limits.max_seq_len == 0 {
            return Ok(max_new_tokens);
        }
        let isl = token_ids.len();
        if isl >= limits.max_seq_len {
            record_request_rejection(RequestRejectionReason::InputTooLong);
            // "context length" is what clients look for to tell an overflow
            // from other 400s; the orchestrator's pre-flight check says the same.
            return Err(Status::invalid_argument(format!(
                "input length {isl} exceeds the model's context length: it leaves no \
                 generation position (max_seq_len {})",
                limits.max_seq_len
            )));
        }
        // Clamp OSL to the remaining context so the stream ends with Length at the boundary.
        Ok(max_new_tokens.min(limits.max_seq_len - isl))
    }
}

/// Finalize a disconnected media request off the RPC task: drain the step
/// stream to real engine completion first — recording inline would race
/// `finish_request()`, the same race `spawn_deferred_metrics` exists for —
/// then discard any output the engine finished for the dead client, so a
/// completed image's (or clip's) lifetime follows its response stream rather
/// than the output store's capacity backstop. `discard` is the modality's
/// store drain: it removes the finished output and says whether there was one.
fn spawn_deferred_finalize<H: EngineHandle + ?Sized + 'static>(
    engine: Arc<H>,
    stream: Arc<AsyncTokenStream>,
    tracker: Arc<RequestTracker>,
    req_id: u64,
    steps_completed: u32,
    span: tracing::Span,
    discard: fn(&H, RequestId) -> bool,
) {
    tokio::spawn(
        async move {
            let mut steps_completed = steps_completed;
            while stream.pop().await.is_some() {
                steps_completed += 1;
            }
            let id = stream.id();
            if discard(engine.as_ref(), id) {
                debug!(
                    req_id,
                    "discarded the finished output of a disconnected client"
                );
            }
            tracker.record_osl(steps_completed as usize);
            engine_telemetry::metrics::record_request_metrics(
                &tracker,
                RequestFinishReason::Cancelled,
            );
        }
        .instrument(span),
    );
}

/// [`spawn_deferred_finalize`]'s image drain.
fn discard_generated_image(engine: &dyn ImageGenerationHandle, id: RequestId) -> bool {
    engine.take_generated_image(id).is_some()
}

/// [`spawn_deferred_finalize`]'s audio-video drain.
fn discard_generated_audio_video(engine: &dyn AudioVideoHandle, id: RequestId) -> bool {
    engine.take_generated_audio_video(id).is_some()
}

/// Keep disconnect cleanup and metrics identical for both diffusion RPCs.
#[allow(clippy::too_many_arguments)]
fn spawn_diffusion_stream<R: Send + 'static, H: EngineHandle + ?Sized + 'static>(
    engine: Arc<H>,
    stream: Arc<AsyncTokenStream>,
    tracker: Arc<RequestTracker>,
    req_id: u64,
    num_denoise_steps: u32,
    span: tracing::Span,
    wrap_progress: fn(ImageProgress) -> R,
    finish: impl FnOnce(&H, RequestId) -> Result<R, Status> + Send + 'static,
    discard: fn(&H, RequestId) -> bool,
) -> ReceiverStream<Result<R, Status>> {
    span.record(
        "max.request.engine_id",
        i64::try_from(stream.id().0).unwrap_or(-1),
    );
    tracker.record_span_context(span.context().span().span_context().clone());
    let (tx, rx) = mpsc::channel(CHANNEL_CAPACITY);
    let stream_task = async move {
        let mut steps_completed: u32 = 0;
        let mut finish_reason = RequestFinishReason::Stop;
        let mut disconnect_phase = ClientDisconnectPhase::BeforeResponse;
        loop {
            // Cancel even while queued or prefilling, before progress exists.
            let popped = tokio::select! {
                biased;
                () = tx.closed() => {
                    engine_telemetry::metrics::record_client_disconnect_cancellations(disconnect_phase);
                    engine.cancel(stream.id());
                    spawn_deferred_finalize(
                        engine,
                        stream,
                        tracker,
                        req_id,
                        steps_completed,
                        tracing::Span::current(),
                        discard,
                    );
                    return;
                }
                maybe = stream.pop() => maybe,
            };
            if let Some(_step) = popped {
                steps_completed += 1;
                if steps_completed == 1 {
                    debug!(
                        req_id,
                        ttft_ms = tracker.ttft_ms().unwrap_or_default(),
                        "diffusion: first step"
                    );
                }
                let resp = wrap_progress(ImageProgress {
                    steps_completed,
                    total_steps: num_denoise_steps,
                });
                if tx.send(Ok(resp)).await.is_err() {
                    engine_telemetry::metrics::record_client_disconnect_cancellations(
                        disconnect_phase,
                    );
                    engine.cancel(stream.id());
                    spawn_deferred_finalize(
                        engine,
                        stream,
                        tracker,
                        req_id,
                        steps_completed,
                        tracing::Span::current(),
                        discard,
                    );
                    return;
                }
                disconnect_phase = ClientDisconnectPhase::DuringResponse;
            } else {
                let result = if let Some(err) = stream.error() {
                    Err(stream_error_to_status(err))
                } else {
                    finish(engine.as_ref(), stream.id())
                };
                if let Err(err) = &result {
                    warn!(req_id, %err, "diffusion: failed");
                    finish_reason = RequestFinishReason::Error;
                }
                // Best-effort send; the client may have already gone away.
                let _ = tx.send(result).await;
                break;
            }
        }
        tracker.record_osl(steps_completed as usize);
        engine_telemetry::metrics::record_request_metrics(&tracker, finish_reason);
    };
    tokio::spawn(stream_task.instrument(span));
    ReceiverStream::new(rx)
}

/// Implement the tonic-generated service trait.
#[tonic::async_trait]
impl InferenceEngine for InferenceServiceImpl {
    type GenerateStream = ReceiverStream<Result<GenerateResponse, Status>>;

    async fn reserve_kv_import(
        &self,
        request: Request<engine_proto::ReserveKvImportRequest>,
    ) -> Result<Response<engine_proto::ReserveKvImportResponse>, Status> {
        let import = match &self.disagg {
            Some(DisaggRoles {
                capabilities,
                import: Some(import),
                ..
            }) if self.engine.is_serving() && pipeline_schema(capabilities.schema_version) => {
                Arc::clone(import)
            }
            _ => {
                return Err(Status::failed_precondition(
                    "PP decoder reservation is unavailable",
                ));
            }
        };
        // A full decoder is asked again and again while a router searches for
        // room, so it refuses here, before the prompt is validated or queued to
        // the engine loop. The scheduler counts the same seats and would
        // refuse it too; `engine_sched::decode_seats` says how far that holds.
        if self.reserve_fast_refusal
            && let Some(occupancy) = import.refuse_kv_import_for_seats()
        {
            return Err(reservation_refusal_status(
                &EngineError::ImportCapacityExhausted(ImportRefusal::NoSeat),
                Some(occupancy),
            ));
        }
        let request = request.into_inner();
        let requested = if request.max_new_tokens == 0 {
            self.default_max_new_tokens
        } else {
            request.max_new_tokens as usize
        };
        let max_new = self
            .validate_geometry(&request.token_ids, requested)
            .inspect_err(|status| {
                record_disagg_reservation_outcome(ReservationOutcome::Invalid);
                info!(
                    target: "engine::kv_reserve",
                    outcome = ReservationOutcome::Invalid.label(),
                    prompt_tokens = request.token_ids.len(),
                    "decoder reservation refused: {}",
                    status.message()
                );
            })?;
        let lease = Duration::from_millis(u64::from(if request.lease_ms == 0 {
            30_000
        } else {
            request.lease_ms
        }));
        let grammar = request
            .structured_output
            .map(|output| output.grammar)
            .filter(|grammar| !grammar.is_empty());
        // A grammar frame can run to megabytes, and screening decodes it, so
        // that stays off the async workers a full decoder is asked on again.
        let receiver = if grammar.is_some() {
            let import = Arc::clone(&import);
            tokio::task::spawn_blocking(move || {
                import.reserve_kv_import(request.token_ids, max_new, lease, grammar)
            })
            .await
            .map_err(|error| {
                Status::internal(format!("decoder reservation screening failed: {error}"))
            })?
        } else {
            import.reserve_kv_import(request.token_ids, max_new, lease, grammar)
        };
        let answer = receiver
            .await
            .map_err(|_| Status::unavailable("decoder scheduler stopped"))?;
        // Read after the answer: the scheduler publishes the count it decided
        // on before it replies.
        let occupancy = import.decode_occupancy();
        let grant = answer.map_err(|error| reservation_refusal_status(&error, occupancy))?;
        let mut response = Response::new(engine_proto::ReserveKvImportResponse {
            reservation: grant.token,
            expires_unix_ms: grant.expires_unix_ms,
        });
        insert_decode_occupancy(response.metadata_mut(), occupancy);
        Ok(response)
    }

    async fn release_kv_import(
        &self,
        request: Request<engine_proto::ReleaseKvImportRequest>,
    ) -> Result<Response<engine_proto::ReleaseKvImportResponse>, Status> {
        if let Some(import) = self.kv_import() {
            import.release_kv_import(request.into_inner().reservation);
        }
        Ok(Response::new(engine_proto::ReleaseKvImportResponse {}))
    }

    // Long end-to-end request handler; token counts/limits convert to
    // usize/f64 for clamping and tokens-per-second reporting.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    async fn generate(
        &self,
        request: Request<GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        let reservation = request
            .get_ref()
            .disaggregation
            .as_ref()
            .and_then(|params| match params.role.as_ref() {
                Some(disaggregation_params::Role::KvImport(import))
                    if import.reservation.len() == 24 =>
                {
                    Some(import.reservation.clone())
                }
                _ => None,
            });
        let mut result = async {
            let request_received = Instant::now();
            // Read all gRPC metadata and build the request span before
            // `into_inner()` consumes the request.
            let trace_id = trace_id_from_metadata(request.metadata());
            let client_request_id = client_request_id_from_metadata(request.metadata());
            let kernel_trace_level = if engine_telemetry::kernel_export::headers_allowed() {
                kernel_trace_level_from_metadata(request.metadata())
            } else {
                None
            };
            let req_id = self.request_counter.fetch_add(1, Ordering::Relaxed);
            let token_count = request.get_ref().token_ids.len();
            let span = build_request_span(
                self.model_info.model_id.as_str(),
                request.metadata(),
                req_id,
                token_count,
            );
            // `mut` so the media payload can be moved out rather than cloned.
            let mut req = request.into_inner();

            // --- Validation ---
            let watermark = take_watermark(&mut req)?;
            if req.token_ids.is_empty() {
                record_request_rejection(RequestRejectionReason::EmptyInput);
                return Err(Status::invalid_argument("token_ids must not be empty"));
            }
            if req.max_new_tokens < 0 {
                record_request_rejection(RequestRejectionReason::NegativeMaxNewTokens);
                return Err(Status::invalid_argument(
                    "max_new_tokens must be >= 0 (0 = use server default)",
                ));
            }

            let client_max_new_tokens =
                (req.max_new_tokens > 0).then_some(req.max_new_tokens as usize);
            let requested_max_new_tokens =
                client_max_new_tokens.unwrap_or(self.default_max_new_tokens);

            // Validate and clamp before submit() allocates a stream.
            let max_new_tokens =
                self.validate_geometry(&req.token_ids, requested_max_new_tokens)?;
            // Debug, not warn: agent clients routinely ask for more than the
            // context has left (MXSERV-875). The rate is in
            // `max.request.max_new_tokens_clamped_count` and the clamped
            // amount in `max.request.clamped_output_tokens`.
            if max_new_tokens < requested_max_new_tokens {
                debug!(
                    req_id,
                    requested = requested_max_new_tokens,
                    effective = max_new_tokens,
                    "generate: clamped max_new_tokens to remaining context"
                );
            }

            let token_count = req.token_ids.len();
            // Debug level under its own target, so a canary pod enables just
            // this line (`RUST_LOG=info,engine::request_receipt=debug`). The
            // KV canary prober joins on the message and `x_request_id`, the
            // field name `engine::kv_preempt` lines use too.
            debug!(
                target: "engine::request_receipt",
                req_id,
                token_count,
                max_new_tokens,
                trace_id = trace_id.as_deref().unwrap_or(""),
                x_request_id = client_request_id.as_deref().unwrap_or(""),
                "generate: received"
            );

            let mut sampling = SamplerOverrides {
                repetition_penalty: req.repetition_penalty,
                temperature: req.temperature,
                top_k: req.top_k,
                top_p: req.top_p,
                min_p: req.min_p,
                seed: req.seed,
                presence_penalty: req.presence_penalty,
                frequency_penalty: req.frequency_penalty,
                thinking_temperature: req.thinking_temperature,
            };
            let mut grammar = req.structured_output.map(grammar_spec_from_proto);
            let disaggregation = disaggregation_from_proto(req.disaggregation.take())?;
            let admission = if self
                .disagg_capabilities()
                .is_some_and(|caps| pipeline_schema(caps.schema_version))
            {
                match &disaggregation {
                    Some(Disaggregation::Import(import)) => {
                        if import.reservation.len() != 24 {
                            return Err(Status::failed_precondition(
                                "PP import requires a decoder reservation",
                            ));
                        }
                        let (reply, receiver) = tokio::sync::oneshot::channel();
                        *import.admission.lock().expect("import admission lock") = Some(reply);
                        Some(receiver)
                    }
                    Some(Disaggregation::Export(export)) if export.reservation.len() != 24 => {
                        return Err(Status::failed_precondition(
                            "PP export requires a decoder reservation",
                        ));
                    }
                    _ => None,
                }
            } else {
                None
            };

            // The inverse of GenerateImage's capability guard: a replica booted
            // on a diffusion bundle has no token model behind Generate, so fail
            // loud instead of feeding a text request to the denoise executor,
            // which panics on a sequence that carries no diffusion job. Keyed on
            // the engine's bundle and on the advertised image capability: an
            // audio-video bundle advertises no image capability, and one whose
            // video decode is a placeholder advertises no audio-video bounds
            // either, yet neither has a token spine.
            if self.model_info.supports_image_generation || self.serves_diffusion() {
                warn!(
                    req_id,
                    "generate: rejected text request; this replica serves diffusion generation"
                );
                record_request_rejection(RequestRejectionReason::TextGenerationUnavailable);
                return Err(Status::failed_precondition(
                    "this replica serves diffusion generation (images or audio-video); route \
                     Generate requests to a text replica",
                ));
            }

            let mut max_new_tokens = max_new_tokens;
            let mut min_new_tokens = req.min_new_tokens.map(|n| n as usize);
            // A scoring request is answered by one greedy prefill step on the
            // terminal message, so it carries no grammar, media or hand-off, and
            // each candidate must be a real token id. The engine pins greedy.
            let scoring = match req.score_labels.take() {
                None => None,
                Some(labels) => {
                    let count = labels.token_ids.len();
                    if count == 0 || count > MAX_SCORE_LABELS {
                        return Err(Status::invalid_argument(format!(
                            "score_labels needs 1 to {MAX_SCORE_LABELS} token ids, got {count}"
                        )));
                    }
                    if grammar.is_some() || !req.media.is_empty() || disaggregation.is_some() {
                        return Err(Status::invalid_argument(
                            "score_labels cannot be combined with structured_output, media or \
                             disaggregation",
                        ));
                    }
                    self.validate_vocab(&labels.token_ids)?;
                    max_new_tokens = 1;
                    Some(Arc::new(LabelScoring::new(labels.token_ids)))
                }
            };

            // The decoder samples the client-visible token, so exports bypass
            // grammar enforcement and run one greedy step.
            if let Some(disaggregation) = &disaggregation {
                let supported = match disaggregation {
                    Disaggregation::Export(_) => self.kv_export().is_some(),
                    Disaggregation::Import(_) => self.kv_import().is_some(),
                };
                if !supported {
                    record_request_rejection(RequestRejectionReason::DisaggregationUnavailable);
                    return Err(Status::failed_precondition(
                        "this replica's disaggregation role does not serve this request's KV \
                     export or import",
                    ));
                }
                if disaggregation.export().is_some() {
                    max_new_tokens = 1;
                    min_new_tokens = Some(0);
                    grammar = None;
                    sampling = SamplerOverrides {
                        repetition_penalty: None,
                        temperature: Some(0.0),
                        top_k: None,
                        top_p: None,
                        min_p: None,
                        seed: sampling.seed,
                        presence_penalty: None,
                        frequency_penalty: None,
                        thinking_temperature: Some(0.0),
                    };
                }
            }

            // Grammar-bearing requests must never run unconstrained: when the engine
            // cannot enforce grammars (no grammar vocabulary for this model, or the
            // active sampler ignores token masks), reject up front instead of
            // silently generating free-form output.
            if grammar.is_some() && !self.model_info.supports_grammar {
                record_request_rejection(RequestRejectionReason::GrammarUnavailable);
                warn!(
                    req_id,
                    "generate: rejected structured_output request; grammar enforcement unavailable"
                );
                return Err(Status::failed_precondition(
                    "engine cannot enforce grammars (no grammar vocabulary for this model, or the \
                 active sampler ignores token masks); route structured_output requests to a \
                 grammar-capable replica",
                ));
            }

            // Media-bearing requests must never run media-blind: without a vision
            // model the prompt's placeholder tokens would have no embeddings and
            // the model would generate from garbage. Reject up front.
            if !req.media.is_empty() && !self.model_info.supports_multimodal {
                record_request_rejection(RequestRejectionReason::MultimodalUnavailable);
                warn!(
                    req_id,
                    "generate: rejected media-bearing request; no vision model loaded"
                );
                return Err(Status::failed_precondition(
                    "engine cannot embed media (no vision model loaded); route multimodal requests \
                 to a vision-capable replica",
                ));
            }

            // Decode and preprocess media on the bounded pool before touching the
            // engine: an invalid item rejects the request here, never mid-stream.
            let mut image_items = 0usize;
            let mut video_items = 0usize;
            let prepared_media: Option<PreparedMedia> = if req.media.is_empty() {
                None
            } else {
                let Some(media_preproc) = &self.media else {
                    // supports_multimodal was advertised without wiring the
                    // ingestion pipeline — a deployment bug, not a client error.
                    warn!(
                        req_id,
                        "generate: rejected media-bearing request; multimodal advertised but no \
                     media preprocessor is configured"
                    );
                    return Err(Status::failed_precondition(
                        "engine advertises multimodal support but has no media preprocessor; \
                     route multimodal requests to a vision-capable replica",
                    ));
                };
                let encoders = encoder_sources(&req.media);
                let inputs = media_inputs_from_proto(
                    std::mem::take(&mut req.media),
                    media_count_caps(media_preproc.media_count_caps()),
                    media_preproc.accepts_pulled_images(),
                )
                .inspect_err(|_| {
                    record_request_rejection(RequestRejectionReason::InvalidMedia);
                })?;
                (image_items, video_items) = media_modality_counts(&inputs);
                record_media_ingress(&inputs, image_items, video_items);
                let prepared = media_preproc
                    .prepare(
                        &req.token_ids,
                        inputs,
                        RequestModality::from_counts(image_items, video_items),
                        self.vision_cache.clone(),
                        &encoders,
                    )
                    .await
                    .map_err(|e| match e {
                        MediaPrepareError::Ingest(err) if err.is_server_fault() => {
                            record_request_rejection(RequestRejectionReason::MediaPreprocessFailed);
                            error!(req_id, %err, "generate: media preprocessing failed");
                            Status::internal(format!("media preprocessing failed: {err}"))
                        }
                        MediaPrepareError::Ingest(err) => {
                            record_request_rejection(RequestRejectionReason::InvalidMedia);
                            warn!(req_id, %err, "generate: rejected invalid media");
                            Status::invalid_argument(format!("invalid media: {err}"))
                        }
                        MediaPrepareError::Overloaded => {
                            record_request_rejection(RequestRejectionReason::MediaOverloaded);
                            warn!(req_id, "generate: media preprocess queue full; shedding");
                            Status::resource_exhausted(
                                "media preprocess queue is full; retry against a less \
                             loaded replica",
                            )
                        }
                        MediaPrepareError::Unpulled(items) => {
                            record_request_rejection(RequestRejectionReason::MediaUnpulled);
                            warn!(req_id, ?items, "generate: refused images it could not pull");
                            unpulled_status(&items)
                        }
                        MediaPrepareError::WorkerLost => {
                            // A decoder panic caught by the pool's unwind guard
                            // reaches here and nowhere else: no ingest error was
                            // raised, so without this the only trace of an
                            // adversarial payload that crashes a codec is a 500
                            // and a log line.
                            record_request_rejection(RequestRejectionReason::MediaWorkerLost);
                            warn!(req_id, "generate: media preprocess worker was lost");
                            Status::internal("media preprocess worker terminated unexpectedly")
                        }
                    })?;
                Some(prepared)
            };

            record_generate_geometry(
                &span,
                requested_max_new_tokens,
                max_new_tokens,
                self.request_limits.max_seq_len,
            );
            // Total placeholder tokens the media expands to (per sampled frame for
            // videos) — the embedding rows the vision encoder will produce.
            let vision_tokens: u64 = prepared_media.as_ref().map_or(0, |media| {
                media
                    .images
                    .iter()
                    .map(|image| u64::from(image.num_tokens))
                    .sum()
            });
            record_generate_media(&span, image_items, video_items, vision_tokens);

            // --- Submit to engine ---
            // Per-request tracker, anchored to the boundary receive time so all
            // derived timings (TTFT, queue wait, total) share one origin.
            let tracker = Arc::new(RequestTracker::new_at(request_received));
            tracker.record_isl(token_count);
            tracker.record_modality(RequestModality::from_counts(image_items, video_items));
            if let Some(trace_id) = trace_id {
                tracker.record_trace_id(trace_id);
            }
            if let Some(level) = kernel_trace_level {
                tracker.record_kernel_trace_level(level);
            }
            if let Some(client_request_id) = client_request_id {
                tracker.record_client_request_id(client_request_id);
            }
            tracker.begin_queue_phase(span.clone());
            // Converted once, here, because the tier holds it for the request's
            // whole life. Absent and empty mean the same thing: a client that sets
            // the field to no bytes carried no hint. Bounded by
            // `MAX_CACHE_HINT_BYTES` rather than by the transport's own limit, and
            // an over-long one is dropped rather than rejected, because an absent
            // hint costs exactly the cache miss a malformed one already costs.
            let hint_bytes = std::mem::take(&mut req.dkv_cache_hint);
            let dkv_cache_hint: Option<Arc<[u8]>> = if hint_bytes.len() > MAX_CACHE_HINT_BYTES {
                record_oversized_cache_hint();
                warn!(
                    req_id,
                    hint_bytes = hint_bytes.len(),
                    limit = MAX_CACHE_HINT_BYTES,
                    "generate: dropping an oversized dKV cache hint; serving without it"
                );
                None
            } else {
                (!hint_bytes.is_empty()).then(|| Arc::from(hint_bytes))
            };
            // The synchronous admission runs inside the request span, so the
            // engine's admission events are recorded under `max.generate`.
            let export = disaggregation
                .as_ref()
                .and_then(|d| d.export().map(Arc::clone));
            let admission_owner = disaggregation
                .as_ref()
                .and_then(|d| d.import())
                .map(|import| Arc::clone(&import.admission_owner));
            let kind = match &scoring {
                Some(scoring) => SubmitKind::LabelScoring(Arc::clone(scoring)),
                None => SubmitKind::Text(TextSubmit {
                    max_new_tokens,
                    min_new_tokens,
                    ignore_eos: req.ignore_eos,
                    grammar,
                    sampling,
                    media: prepared_media.unwrap_or_default(),
                    // The gRPC request has no cache salt field.
                    cache_salt: None,
                    dkv_cache_hint,
                    disaggregation,
                    watermark,
                }),
            };
            let stream = span
                .in_scope(|| {
                    self.engine.submit(Submission {
                        tokens: &req.token_ids,
                        tracker: Some(Arc::clone(&tracker)),
                        kind,
                    })
                })
                .map_err(|e| {
                    if matches!(
                        e,
                        EngineError::QueueFull { .. }
                            | EngineError::PrefillRefused(PrefillRefusal {
                                reason: PrefillRefusalReason::QueueFull,
                                ..
                            })
                    ) {
                        record_request_rejection(RequestRejectionReason::QueueFull);
                    }
                    engine_error_to_status(&e)
                })?;
            // Only once the engine accepted it: these series count accepted
            // requests, and a shed under `--max-queue-size` is routine.
            record_request_output_budget(client_max_new_tokens, max_new_tokens);

            let mut admission_guard =
                admission_owner
                    .filter(|_| admission.is_some())
                    .map(|owner| ImportSubmissionGuard {
                        engine: Arc::clone(&self.engine),
                        owner,
                        id: stream.id(),
                        armed: true,
                    });
            if let Some(receiver) = admission {
                receiver
                    .await
                    .map_err(|_| Status::unavailable("decoder scheduler stopped"))?
                    .map_err(|error| engine_error_to_status(&error))?;
            }

            // The engine `RequestId` exists only after submit: stamp it on the span
            // separately from the client-facing id, and publish the span context
            // on the tracker so batch spans can link back to this request.
            span.record(
                "max.request.engine_id",
                i64::try_from(stream.id().0).unwrap_or(-1),
            );
            tracker.record_span_context(span.context().span().span_context().clone());

            // Read once the engine accepted it, so it counts this request.
            let capacity = export
                .as_ref()
                .and(self.kv_export())
                .and_then(|export| export.capacity_snapshot());

            // --- Spawn streaming task ---
            let (tx, rx) = mpsc::channel::<Result<GenerateResponse, Status>>(CHANNEL_CAPACITY);
            let engine_clone = Arc::clone(&self.engine);
            let mut generated_count: usize = 0;
            let mut ttft_logged = false;
            let mut disconnect_phase = ClientDisconnectPhase::BeforeResponse;
            let mut watermark = WatermarkSegment::new(&tracker);
            let stream_task = async move {
                // Terminal outcome for the span summary on the normal/error path
                // (the two early-return paths carry their own via the deferred drain).
                let mut finish_reason = RequestFinishReason::Stop;
                let mut error_kind: Option<&'static str> = None;
                loop {
                    // Race the next token against the client dropping the response
                    // stream. Watching `tx.closed()` (not only `tx.send()` failure)
                    // catches a disconnect BEFORE the first token — e.g. while the
                    // request is still queued / prefilling / awaiting grammar
                    // compilation — which a send-only check would miss, leaving the
                    // request running after its client is gone (DISTINF-199).
                    let popped = tokio::select! {
                        biased;
                        () = tx.closed() => {
                            engine_telemetry::metrics::record_client_disconnect_cancellations(disconnect_phase);
                            engine_clone.cancel(stream.id());
                            spawn_deferred_metrics(
                                stream,
                                tracker,
                                req_id,
                                generated_count,
                                tracing::Span::current(),
                                RequestFinishReason::Cancelled,
                                true,
                            );
                            return;
                        }
                        maybe = stream.pop() => maybe,
                    };
                    if let Some(token) = popped {
                        // An export's token is computed and discarded: the decode
                        // leg samples the first token the client sees. A scoring
                        // request's is too: its answer is the scores. Either
                        // terminal message waits for the engine to finish and
                        // publish.
                        if export.is_some() || scoring.is_some() {
                            continue;
                        }
                        generated_count += 1;
                        watermark.observe(token);
                        if !ttft_logged {
                            debug!(
                                req_id,
                                ttft_ms = tracker.ttft_ms().unwrap_or_default(),
                                "generate: first token"
                            );
                            ttft_logged = true;
                        }
                        let resp = GenerateResponse {
                            token,
                            done: false,
                            finish_reason: FinishReason::Unspecified as i32,
                            cached_prompt_tokens: None,
                            kv_handle: Vec::new(),
                            imported_prompt_tokens: None,
                            label_scores: None,
                            watermark_status: watermark.status(),
                        };
                        if tx.send(Ok(resp)).await.is_err() {
                            // Receiver dropped (client disconnected); cancel the request.
                            engine_telemetry::metrics::record_client_disconnect_cancellations(disconnect_phase);
                            engine_clone.cancel(stream.id());
                            spawn_deferred_metrics(
                                stream,
                                tracker,
                                req_id,
                                generated_count,
                                tracing::Span::current(),
                                RequestFinishReason::Cancelled,
                                true,
                            );
                            return;
                        }
                        disconnect_phase = ClientDisconnectPhase::DuringResponse;
                        // Enforce max_new_tokens at the service layer: if we have
                        // reached the limit, send the terminal done=true message and
                        // stop — don't wait for the engine to drain.
                        if generated_count >= max_new_tokens {
                            let reason =
                                terminal_finish_reason(&tracker, RequestFinishReason::Length);
                            let elapsed = request_received.elapsed();
                            let elapsed_secs = elapsed.as_secs_f64();
                            let toks_per_sec = if elapsed_secs > 0.0 {
                                generated_count as f64 / elapsed_secs
                            } else {
                                0.0
                            };
                            info!(
                                req_id,
                                generated_count,
                                elapsed_ms = elapsed.as_millis(),
                                toks_per_sec,
                                finish_reason = proto_finish_reason(reason).as_str_name(),
                                "generate: done"
                            );
                            let resp = GenerateResponse {
                                token: 0,
                                done: true,
                                finish_reason: proto_finish_reason(reason) as i32,
                                cached_prompt_tokens: Some(terminal_cached_prompt_tokens(&tracker)),
                                kv_handle: Vec::new(),
                                imported_prompt_tokens: terminal_imported_prompt_tokens(&tracker),
                                label_scores: None,
                                watermark_status: watermark.status(),
                            };
                            let _ = tx.send(Ok(resp)).await;
                            engine_clone.cancel(stream.id());
                            spawn_deferred_metrics(
                                stream,
                                tracker,
                                req_id,
                                generated_count,
                                tracing::Span::current(),
                                reason,
                                false,
                            );
                            return;
                        }
                    } else {
                        // Stream exhausted. If the engine force-failed the
                        // request (e.g. grammar compile failure or a dead
                        // grammar state), terminate the RPC with the mapped
                        // status instead of a normal done message.
                        if let Some(err) = stream.error() {
                            warn!(req_id, %err, "generate: failed");
                            finish_reason = RequestFinishReason::Error;
                            error_kind = Some(stream_error_kind(err));
                            let _ = tx.send(Err(stream_error_to_status(err))).await;
                            break;
                        }
                        if let Some(export) = &export {
                            let resp = match export.result() {
                                Some(Ok(handle)) => Ok(GenerateResponse {
                                    token: 0,
                                    done: true,
                                    finish_reason: FinishReason::Stop as i32,
                                    cached_prompt_tokens: Some(terminal_cached_prompt_tokens(
                                        &tracker,
                                    )),
                                    kv_handle: handle.to_vec(),
                                    imported_prompt_tokens: None,
                                    label_scores: None,
                                    watermark_status: watermark.status(),
                                }),
                                Some(Err(err)) => {
                                    warn!(req_id, %err, "generate: KV export failed");
                                    finish_reason = RequestFinishReason::Error;
                                    error_kind = Some("kv_export");
                                    Err(export_error_to_status(err))
                                }
                                None => {
                                    finish_reason = RequestFinishReason::Error;
                                    error_kind = Some("kv_export");
                                    Err(Status::internal("KV export finished without a handle"))
                                }
                            };
                            let _ = tx.send(resp).await;
                            break;
                        }
                        if let Some(scoring) = &scoring {
                            let resp = match scoring.result() {
                                Some(Ok(log_probs)) => Ok(GenerateResponse {
                                    token: 0,
                                    done: true,
                                    finish_reason: FinishReason::Stop as i32,
                                    cached_prompt_tokens: Some(terminal_cached_prompt_tokens(
                                        &tracker,
                                    )),
                                    kv_handle: Vec::new(),
                                    imported_prompt_tokens: None,
                                    label_scores: Some(LabelScores {
                                        log_probs: log_probs.clone(),
                                    }),
                                    watermark_status: watermark.status(),
                                }),
                                Some(Err(err)) => {
                                    warn!(req_id, %err, "generate: label scoring failed");
                                    finish_reason = RequestFinishReason::Error;
                                    error_kind = Some("label_scoring");
                                    Err(label_scoring_error_to_status(err))
                                }
                                None => {
                                    finish_reason = RequestFinishReason::Error;
                                    error_kind = Some("label_scoring");
                                    Err(Status::internal("label scoring finished without scores"))
                                }
                            };
                            let _ = tx.send(resp).await;
                            break;
                        }
                        // Zero tokens with a positive budget is not a successful
                        // stop. A done=STOP stream with no token messages is
                        // indistinguishable from a clean EOS at the orchestrator,
                        // which then emits HTTP 200 empty choices.
                        if generated_count == 0 && max_new_tokens > 0 {
                            warn!(req_id, max_new_tokens, "generate: completed with no tokens");
                            finish_reason = RequestFinishReason::Error;
                            error_kind = Some("empty_generate");
                            let _ = tx
                                .send(Err(Status::internal("generate completed with no tokens")))
                                .await;
                            break;
                        }
                        finish_reason =
                            terminal_finish_reason(&tracker, RequestFinishReason::Stop);
                        let elapsed = request_received.elapsed();
                        let elapsed_secs = elapsed.as_secs_f64();
                        let toks_per_sec = if elapsed_secs > 0.0 {
                            generated_count as f64 / elapsed_secs
                        } else {
                            0.0
                        };
                        info!(
                            req_id,
                            generated_count,
                            elapsed_ms = elapsed.as_millis(),
                            toks_per_sec,
                            finish_reason = proto_finish_reason(finish_reason).as_str_name(),
                            "generate: done"
                        );
                        let resp = GenerateResponse {
                            token: 0,
                            done: true,
                            finish_reason: proto_finish_reason(finish_reason) as i32,
                            cached_prompt_tokens: Some(terminal_cached_prompt_tokens(&tracker)),
                            kv_handle: Vec::new(),
                            imported_prompt_tokens: terminal_imported_prompt_tokens(&tracker),
                            label_scores: None,
                            watermark_status: watermark.status(),
                        };
                        // Best-effort send; client may have already gone away.
                        let _ = tx.send(Ok(resp)).await;
                        break;
                    }
                }

                tracker.record_osl(generated_count);
                engine_telemetry::metrics::record_request_metrics(&tracker, finish_reason);
                record_generate_summary(
                    &tracing::Span::current(),
                    &tracker,
                    generated_count,
                    finish_reason,
                    false,
                    error_kind,
                );
                let (cached_tokens, computed_tokens) =
                    crate::instrumentation::prompt_token_split(&tracker);
                info!(
                    req_id,
                    ttft_ms = tracker.ttft_ms().unwrap_or_default(),
                    tpot_ms = tracker.tpot_ms().unwrap_or_default(),
                    total_ms = tracker.total_time_ms().unwrap_or_default(),
                    osl = generated_count,
                    cached_tokens,
                    computed_tokens,
                    "generate: metrics"
                );
            };
            // Run the generation under `max.generate` so its events are recorded there.
            tokio::spawn(stream_task.instrument(span));
            if let Some(guard) = admission_guard.as_mut() {
                guard.armed = false;
            }
            let mut response = Response::new(ReceiverStream::new(rx));
            // A router learns the prefill engine's room from every export it
            // places, in the response headers, before any message.
            if let Some(capacity) = capacity {
                response
                    .metadata_mut()
                    .insert(CAPACITY_METADATA, capacity_metadata(&capacity));
            }
            Ok(response)
        }
        .await;
        if let (Err(status), Some(token), Some(import)) =
            (&mut result, reservation, self.kv_import())
        {
            // A rejected request may race a replay that consumed the same grant.
            // Only the scheduler can prove the source is safe to release.
            if matches!(
                tokio::time::timeout(Duration::from_secs(2), import.retire_kv_import(token)).await,
                Ok(Ok(true))
            ) {
                status.metadata_mut().insert(
                    "mach-import-not-started",
                    "true".parse().expect("literal metadata"),
                );
            }
        }
        if let Some(version) = &self.model_version {
            let metadata = match &mut result {
                Ok(response) => response.metadata_mut(),
                Err(status) => status.metadata_mut(),
            };
            metadata.insert(MODEL_VERSION_METADATA, version.clone());
        }
        result
    }

    type GenerateImageStream = ReceiverStream<Result<GenerateImageResponse, Status>>;
    type GenerateAudioVideoStream = ReceiverStream<Result<GenerateAudioVideoResponse, Status>>;

    // Long end-to-end request handler, like `generate` above.
    #[allow(clippy::too_many_lines)]
    async fn generate_image(
        &self,
        request: Request<GenerateImageRequest>,
    ) -> Result<Response<Self::GenerateImageStream>, Status> {
        let request_received = Instant::now();
        self.ensure_serving()?;
        let req_id = self.request_counter.fetch_add(1, Ordering::Relaxed);
        let span = build_request_span(
            self.model_info.model_id.as_str(),
            request.metadata(),
            req_id,
            request.get_ref().token_ids.len(),
        );
        let req = request.into_inner();

        // Image requests must never run against a text replica: it has no
        // diffusion executor, so there is nothing correct to answer.
        if !self.model_info.supports_image_generation {
            record_request_rejection(RequestRejectionReason::ImageGenerationUnavailable);
            return Err(Status::failed_precondition(
                "engine cannot generate images (no diffusion bundle loaded); route \
                 GenerateImage requests to an image-generation replica",
            ));
        }
        let Some(bounds) = self.model_info.diffusion else {
            // supports_image_generation was advertised without the bundle
            // bounds -- a deployment bug, not a client error.
            warn!(
                req_id,
                "generate_image: rejected request; image generation advertised but no \
                 diffusion bounds are configured"
            );
            return Err(Status::failed_precondition(
                "engine advertises image generation but has no diffusion bounds; route \
                 GenerateImage requests to an image-generation replica",
            ));
        };
        let Some(image) = self.image.clone() else {
            // Advertised without the engine's diffusion handle -- the same
            // deployment bug as missing bounds.
            warn!(
                req_id,
                "generate_image: rejected request; image generation advertised but no \
                 diffusion bundle is served"
            );
            return Err(Status::failed_precondition(
                "engine advertises image generation but serves no diffusion bundle; route \
                 GenerateImage requests to an image-generation replica",
            ));
        };

        // --- Validation, all before any stream allocation ---
        if req.token_ids.is_empty() {
            record_request_rejection(RequestRejectionReason::EmptyInput);
            return Err(Status::invalid_argument("token_ids must not be empty"));
        }
        self.validate_vocab(&req.token_ids)?;
        // Protobuf floats admit NaN/inf; the engine wall re-checks, but
        // rejecting here keeps the rejection metric and the error uniform.
        if req.guidance.is_some_and(|g| !g.is_finite()) {
            record_request_rejection(RequestRejectionReason::InvalidDiffusionBounds);
            return Err(engine_error_to_status(&EngineError::InvalidDiffusion(
                DiffusionRequestError::NonFiniteGuidance,
            )));
        }
        // 0 = the bundle default; the resolved value is what the engine runs
        // and what every ImageProgress reports as total_steps.
        let num_denoise_steps = if req.num_steps == 0 {
            bounds.default_steps
        } else {
            req.num_steps
        };
        if let Err(e) = bounds.check_request(
            req.width,
            req.height,
            num_denoise_steps,
            req.token_ids.len(),
        ) {
            record_request_rejection(diffusion_rejection_reason(&e));
            return Err(engine_error_to_status(&EngineError::InvalidDiffusion(e)));
        }

        let token_count = req.token_ids.len();
        debug!(
            req_id,
            token_count,
            num_denoise_steps,
            width = req.width,
            height = req.height,
            "generate_image: received"
        );

        // --- Submit to engine ---
        let tracker = Arc::new(RequestTracker::new_at(request_received));
        tracker.record_isl(token_count);
        tracker.begin_queue_phase(span.clone());
        let stream = span
            .in_scope(|| {
                image.submit(Submission {
                    tokens: &req.token_ids,
                    tracker: Some(Arc::clone(&tracker)),
                    kind: SubmitKind::Image {
                        width: req.width,
                        height: req.height,
                        num_denoise_steps,
                        seed: req.seed,
                        guidance: req.guidance,
                        conditioning_images: Arc::default(),
                    },
                })
            })
            .map_err(|e| engine_error_to_status(&e))?;
        let rx = spawn_diffusion_stream(
            image,
            stream,
            tracker,
            req_id,
            num_denoise_steps,
            span,
            |progress| GenerateImageResponse {
                msg: Some(generate_image_response::Msg::Progress(progress)),
            },
            move |engine, id| {
                let image = engine.take_generated_image(id).ok_or_else(|| {
                    Status::internal("denoise completed but no image was stored for this request")
                })?;
                info!(
                    req_id,
                    elapsed_ms = request_received.elapsed().as_millis(),
                    seed = image.seed,
                    "generate_image: done"
                );
                Ok(GenerateImageResponse {
                    msg: Some(generate_image_response::Msg::Image(
                        engine_proto::GeneratedImage {
                            rgb8: image.rgb8,
                            width: image.width,
                            height: image.height,
                            seed: image.seed,
                        },
                    )),
                })
            },
            discard_generated_image,
        );
        Ok(Response::new(rx))
    }

    // Long end-to-end request handler, like `generate_image` above; the
    // wire's duration is an f32.
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    async fn generate_audio_video(
        &self,
        request: Request<GenerateAudioVideoRequest>,
    ) -> Result<Response<Self::GenerateAudioVideoStream>, Status> {
        let request_received = Instant::now();
        self.ensure_serving()?;
        let req_id = self.request_counter.fetch_add(1, Ordering::Relaxed);
        let span = build_request_span(
            self.model_info.model_id.as_str(),
            request.metadata(),
            req_id,
            request.get_ref().token_ids.len(),
        );
        let req = request.into_inner();

        // An audio-video request must never run against a text or an image
        // replica: neither has a schema v2 executor, so there is nothing
        // correct to answer. The bounds are the served bundle's, read from the
        // engine (the same source `GetModelInfo` advertises the capability
        // from), so an embedder cannot advertise one without the other.
        let Some((audio_video, bounds)) = self.audio_video.as_ref().and_then(|audio_video| {
            audio_video
                .audio_video_bounds()
                .map(|bounds| (Arc::clone(audio_video), bounds))
        }) else {
            record_request_rejection(RequestRejectionReason::AudioVideoGenerationUnavailable);
            return Err(engine_error_to_status(&EngineError::AudioVideoNotSupported));
        };

        // --- Validation, all before any stream allocation ---
        if req.token_ids.is_empty() {
            record_request_rejection(RequestRejectionReason::EmptyInput);
            return Err(Status::invalid_argument("token_ids must not be empty"));
        }
        self.validate_vocab(&req.token_ids)?;
        // 0 = the bundle default; the resolved value is what the engine runs
        // and what every ImageProgress reports as total_steps.
        let num_denoise_steps = if req.num_steps == 0 {
            bounds.default_steps
        } else {
            req.num_steps
        };
        let duration_s = f64::from(req.duration_seconds);

        debug!(
            req_id,
            conditions = ?req
                .conditions
                .iter()
                .map(|c| (c.kind, c.role, c.frame_index, c.media_type.as_str(), c.data.len()))
                .collect::<Vec<_>>(),
            "generate_audio_video: conditions (kind, role, frame_index, media_type, bytes)"
        );
        let AdmittedPrompt {
            conditions,
            tokens: built,
        } = admit_conditions(
            req.conditions,
            &req.token_ids,
            audio_video.keyframe_presentation(),
        )
        .map_err(|e| {
            record_request_rejection(condition_rejection_reason(&e));
            condition_status(&e)
        })?;
        // The cap applies to what the text encoder reads, image blocks
        // included; the engine builds them again from the plain prompt.
        let token_count = built.len();
        if let Err(e) = bounds
            .check_geometry(req.width, req.height)
            .and_then(|()| bounds.check_request(duration_s, num_denoise_steps, token_count))
            .map_err(|e| e.with_image_block_rows(token_count - req.token_ids.len()))
        {
            record_request_rejection(diffusion_rejection_reason(&e));
            return Err(Status::invalid_argument(format!(
                "invalid audio-video request: {e}"
            )));
        }

        debug!(
            req_id,
            token_count,
            num_denoise_steps,
            width = req.width,
            height = req.height,
            duration_s,
            keyframes = conditions.len(),
            "generate_audio_video: received"
        );

        // --- Submit to engine ---
        let tracker = Arc::new(RequestTracker::new_at(request_received));
        tracker.record_isl(token_count);
        tracker.begin_queue_phase(span.clone());
        // The gRPC surface always asks for the full clip; audio-only is an
        // in-process caller's option (`skip_video`), not a wire one.
        let stream = span
            .in_scope(|| {
                audio_video.submit(Submission {
                    tokens: &req.token_ids,
                    tracker: Some(Arc::clone(&tracker)),
                    kind: SubmitKind::AudioVideo {
                        duration_s,
                        num_denoise_steps,
                        seed: req.seed,
                        conditions,
                        skip_video: false,
                    },
                })
            })
            .map_err(|e| {
                if let EngineError::InvalidCondition(c) = &e {
                    record_request_rejection(condition_rejection_reason(c));
                }
                engine_error_to_status(&e)
            })?;
        let rx = spawn_diffusion_stream(
            audio_video,
            stream,
            tracker,
            req_id,
            num_denoise_steps,
            span,
            |progress| GenerateAudioVideoResponse {
                msg: Some(generate_audio_video_response::Msg::Progress(progress)),
            },
            move |engine, id| {
                let clip = engine.take_generated_audio_video(id).ok_or_else(|| {
                    Status::internal(
                        "denoise completed but no audio-video clip was stored for this request",
                    )
                })?;
                let engine_core::GeneratedAudioVideo {
                    container,
                    container_mime_type,
                    width,
                    height,
                    fps,
                    duration_seconds,
                    audio_sample_rate,
                    audio_channels,
                    seed,
                    ..
                } = clip;
                // Full-video RPCs must never return an unmuxed clip.
                let container = container.ok_or_else(|| {
                    Status::internal("denoise completed but the clip carries no media container")
                })?;
                info!(
                    req_id,
                    elapsed_ms = request_received.elapsed().as_millis(),
                    seed,
                    bytes = container.len(),
                    "generate_audio_video: done"
                );
                Ok(GenerateAudioVideoResponse {
                    msg: Some(generate_audio_video_response::Msg::Media(
                        engine_proto::GeneratedAudioVideo {
                            container,
                            container_mime_type: container_mime_type.to_string(),
                            width,
                            height,
                            fps,
                            duration_seconds: duration_seconds as f32,
                            audio_sample_rate,
                            audio_channels: u32::from(audio_channels),
                            seed,
                        },
                    )),
                })
            },
            discard_generated_audio_video,
        );
        Ok(Response::new(rx))
    }

    async fn get_model_info(
        &self,
        _request: Request<GetModelInfoRequest>,
    ) -> Result<Response<GetModelInfoResponse>, Status> {
        // Doubles as the readiness probe; a dead replica must not answer.
        self.ensure_serving()?;
        // The wire `model_id` carries the client-facing served name, falling
        // back to the real model_id when unset.
        let served = if self.model_info.served_model_name.is_empty() {
            self.model_info.model_id.clone()
        } else {
            self.model_info.served_model_name.clone()
        };
        Ok(Response::new(GetModelInfoResponse {
            model_id: served,
            vocab_fingerprint: self.model_info.vocab_fingerprint.clone(),
            supports_grammar: self.model_info.supports_grammar,
            supports_multimodal: self.model_info.supports_multimodal,
            supports_image_generation: self.model_info.supports_image_generation,
            supports_audio_video_generation: self
                .audio_video
                .as_ref()
                .is_some_and(|audio_video| audio_video.audio_video_bounds().is_some()),
            disaggregation: self
                .disagg_capabilities()
                .filter(|caps| caps.kv_export || caps.kv_import)
                .map(|caps| {
                    let mut caps = disaggregation_capabilities_to_proto(caps.clone());
                    caps.media &= self.media.is_some() && self.model_info.supports_multimodal;
                    caps
                }),
            // Saturating, so a limit past the wire's range reads as one the
            // client cannot reach rather than as a small one.
            max_seq_len: u32::try_from(self.request_limits.max_seq_len).unwrap_or(u32::MAX),
            vision_config: self
                .model_info
                .vision_config
                .as_ref()
                .map(|(bytes, _)| bytes.clone())
                .unwrap_or_default(),
            vision_config_sha256: self
                .model_info
                .vision_config
                .as_ref()
                .map(|(_, sha)| sha.clone())
                .unwrap_or_default(),
            encoder_import: self
                .media
                .as_ref()
                .and_then(|media| media.encoder_import())
                .unwrap_or_default(),
            encoder_pulls: self
                .media
                .as_ref()
                .filter(|_| self.model_info.supports_multimodal)
                .map_or(engine_proto::EncoderPulls::None, |media| {
                    media.encoder_pulls()
                })
                .into(),
            vision_compat_digest: self
                .media
                .as_ref()
                .filter(|_| self.model_info.supports_multimodal)
                .and_then(|media| media.vision_compat_digest())
                .map(Vec::from)
                .unwrap_or_default(),
            supports_label_scoring: self.model_info.supports_label_scoring,
            pulled_video_contract: self
                .media
                .as_ref()
                .filter(|_| self.model_info.supports_multimodal)
                .map_or(0, |media| media.pulled_video_contract()),
            accepts_pulled_images: self
                .media
                .as_ref()
                .filter(|_| self.model_info.supports_multimodal)
                .is_some_and(|media| media.accepts_pulled_images()),
            watermark_profile: self
                .model_info
                .watermark_profile
                .unwrap_or_default()
                .to_owned(),
        }))
    }

    async fn reset_prefix_cache(
        &self,
        _request: Request<ResetPrefixCacheRequest>,
    ) -> Result<Response<ResetPrefixCacheResponse>, Status> {
        self.ensure_serving()?;
        // Not the same as "nothing to drop": answering OK would let a caller
        // measuring from cold keep a warm cache and never learn it had one.
        // Not UNIMPLEMENTED either, which a build without this call answers.
        let Some(reply) = self.engine.reset_prefix_cache() else {
            return Err(Status::failed_precondition(
                "this engine has no prefix cache to reset",
            ));
        };
        let dropped = reply
            .await
            .map_err(|_| Status::unavailable("engine stopped before it reset its prefix cache"))?;
        info!(pages_dropped = dropped, "prefix cache reset");
        Ok(Response::new(ResetPrefixCacheResponse {
            pages_dropped: dropped as u64,
        }))
    }

    async fn release_kv_export(
        &self,
        request: Request<ReleaseKvExportRequest>,
    ) -> Result<Response<ReleaseKvExportResponse>, Status> {
        self.ensure_serving()?;
        let Some(export) = self.kv_export() else {
            return Err(Status::unimplemented("this replica does not export KV"));
        };
        let request = request.into_inner();
        let released = export.release_kv_export(
            if request.no_import_sent && !request.reservation.is_empty() {
                ExportRelease::UnsentReservation(&request.reservation)
            } else if request.no_import_sent {
                ExportRelease::Unsent(&request.kv_handle)
            } else {
                ExportRelease::Sent(&request.kv_handle)
            },
        );
        Ok(Response::new(ReleaseKvExportResponse { released }))
    }
}

#[cfg(test)]
#[path = "service_tests.rs"]
mod tests;
