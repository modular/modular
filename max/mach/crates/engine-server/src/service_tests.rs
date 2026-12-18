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

use std::sync::Arc;

use engine_core::{
    AsyncTokenStream, CancelSpyEngine, EngineHandle, FakeEngine, RequestId, StreamError,
};
use engine_proto::{FinishReason, StructuredOutput};
use formatspec_engine::{CompileRejectReason, GrammarAdmissionError};
use tokio_stream::StreamExt as _;
use tonic::Code;

use super::*;
use crate::instrumentation::drain_and_record_metrics;

#[test]
fn a_watermark_starts_after_the_reasoning_delimiter() {
    let tracker = RequestTracker::new();
    tracker.record_watermark(WatermarkAdmission::Applied { marker: Some(9) });
    let mut segment = WatermarkSegment::new(&tracker);
    for token in [7, 9] {
        segment.observe(token);
        assert_eq!(segment.status(), WatermarkStatus::Skipped as i32);
    }
    for token in [8, 9] {
        segment.observe(token);
        assert_eq!(segment.status(), WatermarkStatus::Watermarked as i32);
    }
}

#[test]
fn a_pipeline_hand_off_carries_a_grant_on_either_pool() {
    // Schema 1 is a complete engine's handle; 2 the class-based pipeline's,
    // 3 the unified pool's.
    assert!(!pipeline_schema(1));
    assert!(pipeline_schema(2));
    assert!(pipeline_schema(3));
}

/// `EngineHandle` accessors for a fake that opts out of geometry validation
/// (`0`), never stops serving and has no prefix cache.
macro_rules! inert_engine {
    () => {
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
    };
}

fn make_service(tokens: Vec<i64>) -> InferenceServiceImpl {
    InferenceServiceImpl::new(Arc::new(FakeEngine::new(tokens)), 128, ModelInfo::default())
}

/// Stands in for the engine's `submit`, which records the watermark decision
/// on the request's tracker before it returns the stream.
struct WatermarkEngine {
    admission: WatermarkAdmission,
    tokens: Vec<i64>,
}

impl EngineHandle for WatermarkEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let Submission { tracker, kind, .. } = request;
        kind.text_only()?;
        if let Some(tracker) = &tracker {
            tracker.record_watermark(self.admission);
        }
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        for &token in &self.tokens {
            stream
                .push_token(token)
                .expect("WatermarkEngine: buffer full");
        }
        stream.mark_done();
        Ok(stream)
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

#[tokio::test]
async fn a_watermarked_answer_reports_its_status_on_every_frame() {
    let engine = Arc::new(WatermarkEngine {
        admission: WatermarkAdmission::Applied { marker: Some(9) },
        tokens: vec![7, 9, 8],
    });
    let info = ModelInfo {
        watermark_profile: Some("synthid_dual_key"),
        ..ModelInfo::default()
    };
    let svc = InferenceServiceImpl::new(engine, 128, info);
    let frames = collect(&svc, generate_request(vec![1, 2, 3]))
        .await
        .expect("generate");
    let (skipped, marked) = (
        WatermarkStatus::Skipped as i32,
        WatermarkStatus::Watermarked as i32,
    );
    // The answer starts after the delimiter 9, and the terminal frame reports
    // the text the stream ended on.
    let statuses: Vec<i32> = frames.iter().map(|frame| frame.watermark_status).collect();
    assert_eq!(statuses, [skipped, skipped, marked, marked]);
    assert!(frames.last().is_some_and(|frame| frame.done));
    let info = svc
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .expect("get_model_info")
        .into_inner();
    assert_eq!(info.watermark_profile, "synthid_dual_key");
}

#[test]
fn media_modality_counts_splits_by_wire_modality() {
    let item = |modality: MediaModality| MediaInput {
        encoder_parts: Vec::new(),
        modality,
        bytes: Arc::from(&b"payload"[..]),
        declared_token_count: 16,
        content_key: 0,
        frame_count: 4,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    };
    assert_eq!(media_modality_counts(&[]), (0, 0));
    assert_eq!(
        media_modality_counts(&[item(MediaModality::Image), item(MediaModality::Image)]),
        (2, 0)
    );
    // A video counts once, not per frame.
    assert_eq!(media_modality_counts(&[item(MediaModality::Video)]), (0, 1));
    assert_eq!(
        media_modality_counts(&[item(MediaModality::Image), item(MediaModality::Video)]),
        (1, 1)
    );
}

/// The wire hint reaches ingest field for field, and an empty message is
/// the same default layout as an absent one.
#[test]
fn media_inputs_carry_the_wire_layout_hint() {
    let item = |layout_hint| engine_proto::MediaItem {
        modality: engine_proto::MediaModality::Image as i32,
        payload: Some(engine_proto::media_item::Payload::Data(vec![1, 2, 3])),
        layout_hint,
        ..Default::default()
    };
    let hint = |max_long_side, fps| engine_proto::LayoutHint { max_long_side, fps };
    let inputs = media_inputs_from_proto(
        vec![
            item(None),
            item(Some(hint(None, None))),
            item(Some(hint(Some(672), None))),
            item(Some(hint(Some(1288), Some(0.5)))),
        ],
        MediaCountCaps::DEFAULT,
        false,
    )
    .unwrap();
    let hints: Vec<_> = inputs.iter().map(|input| input.layout_hint).collect();
    assert_eq!(
        hints,
        [
            LayoutHint::NONE,
            LayoutHint::NONE,
            LayoutHint {
                max_long_side: Some(672),
                fps: None,
            },
            LayoutHint {
                max_long_side: Some(1288),
                fps: Some(0.5),
            },
        ]
    );
}

#[test]
fn parse_w3c_trace_id_extracts_valid_trace_id() {
    assert_eq!(
        parse_w3c_trace_id("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"),
        Some("0af7651916cd43dd8448eb211c80319c".to_string())
    );
}

#[test]
fn parse_w3c_trace_id_rejects_uppercase() {
    // The spec mandates lowercase hex; uppercase is invalid and must be
    // discarded, not silently lowercased.
    assert_eq!(
        parse_w3c_trace_id("00-0AF7651916CD43DD8448EB211C80319C-b7ad6b7169203331-01"),
        None
    );
    // Uppercase in any single field invalidates the whole context.
    assert_eq!(
        parse_w3c_trace_id("00-0af7651916cd43dd8448eb211c80319c-B7AD6B7169203331-01"),
        None
    );
}

#[test]
fn parse_w3c_trace_id_rejects_malformed() {
    // All-zero trace-id is the spec's "invalid" sentinel.
    assert_eq!(
        parse_w3c_trace_id("00-00000000000000000000000000000000-b7ad6b7169203331-01"),
        None
    );
    // Over-length trace-id (>32 hex digits overflows the 128-bit id).
    assert_eq!(
        parse_w3c_trace_id("00-0af7651916cd43dd8448eb211c80319cff-b7ad6b7169203331-01"),
        None
    );
    // Non-hex.
    assert_eq!(
        parse_w3c_trace_id("00-zzf7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"),
        None
    );
    // Too few fields.
    assert_eq!(parse_w3c_trace_id("00"), None);
    assert_eq!(parse_w3c_trace_id(""), None);
}

#[test]
fn parse_w3c_trace_id_zero_pads_short_fields() {
    // The standard OpenTelemetry propagator validates hex/format but not
    // exact field length: a short, non-zero trace-id is left-zero-padded
    // to 32 digits rather than rejected. Documented here so the behavior
    // is explicit and reviewable.
    assert_eq!(
        parse_w3c_trace_id("00-abc123-b7ad6b7169203331-01"),
        Some("00000000000000000000000000abc123".to_string())
    );
}

#[test]
fn parse_w3c_trace_id_rejects_invalid_full_context() {
    let valid = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
    // Sanity: the baseline is accepted.
    assert_eq!(
        parse_w3c_trace_id(valid),
        Some("0af7651916cd43dd8448eb211c80319c".to_string())
    );

    // Missing parent-id and flags (only version + trace-id present).
    assert_eq!(
        parse_w3c_trace_id("00-0af7651916cd43dd8448eb211c80319c"),
        None
    );
    // Missing flags field.
    assert_eq!(
        parse_w3c_trace_id("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331"),
        None
    );
    // Reserved/invalid version ff.
    assert_eq!(
        parse_w3c_trace_id("ff-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"),
        None
    );
    // All-zero parent-id is the spec's "invalid" sentinel.
    assert_eq!(
        parse_w3c_trace_id("00-0af7651916cd43dd8448eb211c80319c-0000000000000000-01"),
        None
    );
    // Non-hex trace-flags.
    assert_eq!(
        parse_w3c_trace_id("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-zz"),
        None
    );
    // Trailing data after trace-flags (invalid for version 00).
    assert_eq!(
        parse_w3c_trace_id("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01-extra"),
        None
    );
}

#[test]
fn trace_id_from_metadata_reads_traceparent() {
    let mut md = tonic::metadata::MetadataMap::new();
    md.insert(
        "traceparent",
        "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
            .parse()
            .unwrap(),
    );
    assert_eq!(
        trace_id_from_metadata(&md),
        Some("0af7651916cd43dd8448eb211c80319c".to_string())
    );

    // Absent header → None.
    let empty = tonic::metadata::MetadataMap::new();
    assert_eq!(trace_id_from_metadata(&empty), None);
}

#[test]
fn client_request_id_from_metadata_reads_x_request_id() {
    let mut md = tonic::metadata::MetadataMap::new();
    md.insert("x-request-id", "req-abc-123".parse().unwrap());
    assert_eq!(
        client_request_id_from_metadata(&md),
        Some("req-abc-123".to_string())
    );

    // Absent header → None.
    assert_eq!(
        client_request_id_from_metadata(&tonic::metadata::MetadataMap::new()),
        None
    );
}

#[test]
fn kernel_trace_level_from_metadata_precedence() {
    use engine_telemetry::kernel_export::KernelTraceLevel;
    let with_level = |v: &str| {
        let mut md = tonic::metadata::MetadataMap::new();
        md.insert("x-mach-trace-level", v.parse().unwrap());
        kernel_trace_level_from_metadata(&md)
    };
    let with_shorthand = |v: &str| {
        let mut md = tonic::metadata::MetadataMap::new();
        md.insert("x-mach-trace", v.parse().unwrap());
        kernel_trace_level_from_metadata(&md)
    };
    // Explicit level header.
    assert_eq!(with_level("kernel"), Some(KernelTraceLevel::Kernel));
    assert_eq!(
        with_level("kernel-sampled"),
        Some(KernelTraceLevel::KernelSampled)
    );
    assert_eq!(with_level("off"), Some(KernelTraceLevel::Off));
    assert_eq!(with_level("bogus"), None);
    // Shorthand: `on` ⇒ Op, `off` ⇒ Off.
    assert_eq!(with_shorthand("on"), Some(KernelTraceLevel::Op));
    assert_eq!(with_shorthand("off"), Some(KernelTraceLevel::Off));
    // Level header wins over the shorthand.
    let mut both = tonic::metadata::MetadataMap::new();
    both.insert("x-mach-trace", "on".parse().unwrap());
    both.insert("x-mach-trace-level", "full".parse().unwrap());
    assert_eq!(
        kernel_trace_level_from_metadata(&both),
        Some(KernelTraceLevel::Full)
    );
    // Absent → None.
    assert_eq!(
        kernel_trace_level_from_metadata(&tonic::metadata::MetadataMap::new()),
        None
    );
}

/// Engine fake that unconditionally reports itself as shutting
/// down. Used to verify the service layer maps the typed error
/// to gRPC `UNAVAILABLE`.
struct ShuttingDownEngine;

impl EngineHandle for ShuttingDownEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        Err(EngineError::EngineShuttingDown)
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

/// Engine fake that applies `--max-queue-size` to requests that are never
/// admitted, so the first `cap` submissions queue and the rest are shed.
struct QueueingEngine {
    cap: usize,
    waiting: std::sync::atomic::AtomicUsize,
}

impl EngineHandle for QueueingEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        let waiting = self.waiting.load(Ordering::Relaxed);
        engine_core::check_queue_depth(waiting, self.cap)?;
        self.waiting.store(waiting + 1, Ordering::Relaxed);
        Ok(Arc::new(AsyncTokenStream::new(RequestId(waiting as u64))))
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

/// Engine fake that refuses every submission with one error.
struct RefusingEngine(EngineError);

impl EngineHandle for RefusingEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        Err(self.0.clone())
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

/// Engine fake whose stream delivers `tokens` and then terminates
/// with `error`, simulating the scheduler force-failing a request.
struct FailingStreamEngine {
    tokens: Vec<i64>,
    error: StreamError,
}

impl EngineHandle for FailingStreamEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        for &tok in &self.tokens {
            stream
                .push_token(tok)
                .expect("FailingStreamEngine: buffer full");
        }
        stream.fail(self.error.clone());
        Ok(stream)
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

/// Engine fake whose stream never produces a token and never finishes,
/// so the streaming task parks on `pop()`. Exercises the early-disconnect
/// path where only `tx.closed()` — not a failing `send` — can observe the
/// client going away. Records whether `cancel` was called.
struct SilentEngine {
    cancelled: Arc<std::sync::atomic::AtomicBool>,
}

impl SilentEngine {
    fn new() -> Self {
        Self {
            cancelled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    fn was_cancelled(&self) -> bool {
        self.cancelled.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl EngineHandle for SilentEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        // Neither push a token nor mark done: the stream stays open and empty.
        Ok(Arc::new(AsyncTokenStream::new(RequestId(0))))
    }

    fn cancel(&self, _: RequestId) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Release);
    }
    inert_engine!();
}

/// Engine fake that delivers `tokens` immediately but defers marking
/// the stream done — and finalizing the tracker — by `delay`, mimicking
/// the scheduler catching up on its own schedule after the service
/// layer has already decided to stop reading (client disconnect or the
/// `max_new_tokens` cap).
struct DelayedFinalizeEngine {
    tokens: Vec<i64>,
    delay: std::time::Duration,
    /// Captures the tracker the real service passed into `submit()`, so
    /// tests can inspect it from outside — the service never exposes it
    /// directly.
    captured_tracker: Arc<std::sync::Mutex<Option<Arc<RequestTracker>>>>,
}

impl EngineHandle for DelayedFinalizeEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let Submission { tracker, kind, .. } = request;
        kind.text_only()?;
        *self.captured_tracker.lock().unwrap() = tracker.clone();
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        for &tok in &self.tokens {
            stream
                .push_token(tok)
                .expect("DelayedFinalizeEngine: buffer full");
        }
        let stream_clone = Arc::clone(&stream);
        let delay = self.delay;
        tokio::spawn(async move {
            tokio::time::sleep(delay).await;
            // Only finalize the finish timestamp here — `record_osl`
            // deliberately stays the SERVICE's job (via
            // `drain_and_record_metrics`), so the test below can tell
            // whether the service recorded it early (regression) or
            // only after this delay (correct).
            if let Some(t) = tracker {
                t.finish_request();
            }
            stream_clone.mark_done();
        });
        Ok(stream)
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

/// Engine spy that records the `GrammarSpec` passed to `submit` so
/// tests can assert the proto → engine-core enforcement mapping.
struct GrammarSpyEngine {
    // Outer Option: was `submit` called at all. Inner: whether a grammar
    // spec was provided. Both levels are meaningful for the assertions.
    #[allow(clippy::option_option)]
    seen: Arc<std::sync::Mutex<Option<Option<GrammarSpec>>>>,
}

impl GrammarSpyEngine {
    fn new() -> Self {
        Self {
            seen: Arc::new(std::sync::Mutex::new(None)),
        }
    }
}

impl EngineHandle for GrammarSpyEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let TextSubmit { grammar, .. } = request.kind.text_only()?;
        *self.seen.lock().unwrap() = Some(grammar.clone());
        Ok(completed_stream_with_token())
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

/// Engine spy that records sampling overrides and resolves them against
/// the normal sampler defaults, mirroring production admission.
struct SamplingSpyEngine {
    seen: Arc<std::sync::Mutex<Vec<SamplerOverrides>>>,
}

impl SamplingSpyEngine {
    fn new() -> Self {
        Self {
            seen: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }

    fn seen(&self) -> Vec<SamplerOverrides> {
        self.seen.lock().unwrap().clone()
    }
}

impl EngineHandle for SamplingSpyEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let TextSubmit { sampling, .. } = request.kind.text_only()?;
        self.seen.lock().unwrap().push(sampling.clone());
        sampling
            .resolve(&engine_core::SamplerConfig::default())
            .map_err(EngineError::InvalidSampling)?;
        Ok(completed_stream_with_token())
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

/// Engine spy capturing the non-empty [`PreparedMedia`] a submission
/// carries, to prove the service plumbs prepared images into the engine.
struct MediaSpyEngine {
    seen: Arc<std::sync::Mutex<Option<PreparedMedia>>>,
}

impl MediaSpyEngine {
    fn new() -> Self {
        Self {
            seen: Arc::new(std::sync::Mutex::new(None)),
        }
    }
}

impl EngineHandle for MediaSpyEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let SubmitKind::Text(text) = request.kind else {
            return Err(request.kind.unsupported());
        };
        if !text.media.images.is_empty() || !text.media.content_keys.is_empty() {
            *self.seen.lock().unwrap() = Some(text.media);
        }
        Ok(completed_stream_with_token())
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

/// Engine spy capturing the cache hints submissions carry, to prove the
/// service forwards the wire field into the engine and adds none to an
/// unhinted request. One entry per hinted submission. Named because
/// `clippy::type_complexity` rejects the nesting inline.
type SeenHints = Arc<std::sync::Mutex<Vec<Option<Arc<[u8]>>>>>;

struct HintSpyEngine {
    /// Empty means no submission carried a hint, which is what an
    /// unhinted request must produce.
    seen: SeenHints,
}

impl HintSpyEngine {
    fn new() -> Self {
        Self {
            seen: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }
}

impl EngineHandle for HintSpyEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let SubmitKind::Text(text) = request.kind else {
            return Err(request.kind.unsupported());
        };
        if text.dkv_cache_hint.is_some() {
            self.seen.lock().unwrap().push(text.dkv_cache_hint);
        }
        Ok(completed_stream_with_token())
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

/// Engine spy counting `submit` calls, to prove validation rejects before submit.
struct SubmitCountingEngine {
    submits: Arc<std::sync::atomic::AtomicUsize>,
}

impl SubmitCountingEngine {
    fn new() -> Self {
        Self {
            submits: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }

    fn submit_count(&self) -> usize {
        self.submits.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl EngineHandle for SubmitCountingEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        self.submits
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        stream.mark_done();
        Ok(stream)
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

/// Engine fake reporting geometry via the `EngineHandle` accessors (no `with_limits()`).
struct GeometryEngine {
    vocab_size: usize,
    max_seq_len: usize,
}

impl EngineHandle for GeometryEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        stream.mark_done();
        Ok(stream)
    }

    fn cancel(&self, _: RequestId) {}

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn is_serving(&self) -> bool {
        true
    }

    fn reset_prefix_cache(&self) -> Option<tokio::sync::oneshot::Receiver<usize>> {
        None
    }
}

/// Helper: collect all responses from the stream or return the error status.
async fn collect(
    svc: &InferenceServiceImpl,
    req: GenerateRequest,
) -> Result<Vec<GenerateResponse>, Status> {
    let resp = svc.generate(Request::new(req)).await?;
    let mut stream = resp.into_inner();
    let mut responses = Vec::new();
    while let Some(item) = stream.next().await {
        responses.push(item?);
    }
    Ok(responses)
}

/// DISTINF-564: what the scheduler records on the tracker at admission is
/// what the terminal response must carry. This engine stands in for the
/// scheduler — it records the figure on the tracker the service handed it,
/// then streams `tokens` and finishes.
///
/// `cached_prompt_tokens: None` records nothing on the tracker, the shape
/// of a request no admission ever measured: the service must still report
/// a number.
struct PrefixHitEngine {
    tokens: Vec<i64>,
    cached_prompt_tokens: Option<usize>,
}

impl EngineHandle for PrefixHitEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let Submission { tracker, kind, .. } = request;
        kind.text_only()?;
        if let (Some(t), Some(cached)) = (tracker.as_ref(), self.cached_prompt_tokens) {
            t.record_cached_prompt_tokens(cached);
        }
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        for &tok in &self.tokens {
            stream
                .push_token(tok)
                .expect("PrefixHitEngine: buffer full");
        }
        stream.mark_done();
        Ok(stream)
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

/// Tokens every prefix-hit case streams, and the cached prefix the stand-in
/// scheduler reports. `CACHED` exceeds `u16::MAX` and is odd, so it survives
/// neither a narrowing nor a re-derivation in page units: either leaves a
/// wrong number rather than a coincidence.
const PREFIX_HIT_TOKENS: [i64; 3] = [7, 8, 9];
const CACHED: usize = 70_017;

async fn generate_with_prefix_hit(
    cached_prompt_tokens: Option<usize>,
    max_new_tokens: i64,
) -> Vec<GenerateResponse> {
    let engine = Arc::new(PrefixHitEngine {
        tokens: PREFIX_HIT_TOKENS.to_vec(),
        cached_prompt_tokens,
    });
    let svc = InferenceServiceImpl::new(engine, 128, ModelInfo::default());
    collect(
        &svc,
        GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens,
            ignore_eos: false,
            structured_output: None,
            ..Default::default()
        },
    )
    .await
    .expect("prefix-hit stream")
}

/// The `Stop` terminal: the engine drains on its own. Both halves of the
/// convention are asserted together — the figure on the terminal message,
/// and absence on the token-bearing ones — because a field set everywhere
/// would satisfy the first assertion alone while telling a streaming client
/// it has a cache hit on every chunk.
#[tokio::test]
async fn terminal_stop_response_carries_the_cached_prompt_tokens() {
    let responses = generate_with_prefix_hit(Some(CACHED), 16).await;

    let terminal = responses.last().expect("a terminal message");
    assert!(terminal.done, "the last message must be the terminal one");
    assert_eq!(terminal.finish_reason, FinishReason::Stop as i32);
    assert_eq!(
        terminal.cached_prompt_tokens,
        Some(u32::try_from(CACHED).unwrap())
    );

    let first = responses.first().expect("a token-bearing message");
    assert!(!first.done);
    assert_eq!(
        first.cached_prompt_tokens, None,
        "only the terminal message carries the cached prefix"
    );
}

/// The `Length` terminal: the service caps the stream at `max_new_tokens`
/// and builds its own terminal message, a separate construction site from
/// the `Stop` one above.
#[tokio::test]
async fn terminal_length_response_carries_the_cached_prompt_tokens() {
    let cap = i64::try_from(PREFIX_HIT_TOKENS.len()).unwrap();
    let responses = generate_with_prefix_hit(Some(CACHED), cap).await;

    let terminal = responses.last().expect("a terminal message");
    assert!(terminal.done);
    assert_eq!(terminal.finish_reason, FinishReason::Length as i32);
    assert_eq!(
        terminal.cached_prompt_tokens,
        Some(u32::try_from(CACHED).unwrap())
    );
}

/// A request that reused nothing reports a present 0, not absence. The
/// distinction is the whole point of the field carrying presence: absent
/// means "this engine does not report the figure", and an engine that does
/// report it must not borrow that meaning to say "zero". `Some(0)` and
/// `None` are therefore asserted apart, here and above.
#[tokio::test]
async fn a_request_that_reused_nothing_reports_a_present_zero() {
    let responses = generate_with_prefix_hit(None, 16).await;

    let terminal = responses.last().expect("a terminal message");
    assert!(terminal.done);
    assert_eq!(terminal.cached_prompt_tokens, Some(0));
}

/// Spy engines that only inspect `submit` still need a successful RPC.
/// A done stream with no tokens fails generate, so emit one dummy.
fn completed_stream_with_token() -> Arc<AsyncTokenStream> {
    let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
    stream.push_token(1).expect("test spy: buffer full");
    stream.mark_done();
    stream
}

#[tokio::test]
async fn shutting_down_engine_returns_unavailable() {
    let svc = InferenceServiceImpl::new(Arc::new(ShuttingDownEngine), 128, ModelInfo::default());
    let req = GenerateRequest {
        token_ids: vec![1, 2, 3],
        max_new_tokens: 4,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let err = svc.generate(Request::new(req)).await.unwrap_err();
    assert_eq!(err.code(), Code::Unavailable);
    assert!(err.message().contains("shutting down"));
}

/// A shed must fail the RPC itself, not open a stream that errors later:
/// the orchestrator retries or answers 429 only before any byte is sent.
#[tokio::test]
async fn a_full_queue_sheds_with_resource_exhausted_before_any_stream() {
    let engine = Arc::new(QueueingEngine {
        cap: 2,
        waiting: std::sync::atomic::AtomicUsize::new(0),
    });
    let svc = InferenceServiceImpl::new(engine, 128, ModelInfo::default());
    let req = || GenerateRequest {
        token_ids: vec![1, 2, 3],
        max_new_tokens: 4,
        ..Default::default()
    };
    let _queued = [
        svc.generate(Request::new(req()))
            .await
            .expect("under the cap"),
        svc.generate(Request::new(req()))
            .await
            .expect("under the cap"),
    ];
    let err = svc.generate(Request::new(req())).await.unwrap_err();
    assert_eq!(err.code(), Code::ResourceExhausted);
    assert!(err.message().contains("--max-queue-size 2"), "{err:?}");
}

/// A pipeline prefill engine's full queue fails the RPC itself, carrying
/// the reason, the retry hint and the capacity a router reads.
#[test]
fn an_unpulled_refusal_names_each_key_and_why() {
    let status = unpulled_status(&[(-5, "timeout"), (7, "missing")]);
    assert_eq!(status.code(), tonic::Code::FailedPrecondition);
    let value = |key: &str| {
        status
            .metadata()
            .get(key)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned()
    };
    assert_eq!(value("mach-media-unpulled"), "-5=timeout,7=missing");
    assert_eq!(value("mach-refusal"), "media_unpulled");
    let engine = engine_error_to_status(&EngineError::MediaUnpulled(vec![(3, "unusable")]));
    assert_eq!(engine.code(), tonic::Code::FailedPrecondition);
    assert_eq!(
        engine.metadata().get("mach-media-unpulled").unwrap(),
        "3=unusable"
    );
    let backstop = stream_error_to_status(&StreamError::MediaUnpulled("key 3".into()));
    assert_eq!(backstop.code(), tonic::Code::Internal);
    assert!(backstop.metadata().get("mach-media-unpulled").is_none());
}

#[tokio::test]
async fn a_full_prefill_queue_refuses_with_its_capacity_before_any_stream() {
    let capacity = CapacitySnapshot {
        active: 32,
        cap: 32,
        queued: 8,
        queued_tokens: 900_000,
        queued_uncached: 600_000,
        drain_tps: 150_000,
    };
    let engine = Arc::new(RefusingEngine(EngineError::PrefillRefused(
        PrefillRefusal {
            reason: PrefillRefusalReason::QueueFull,
            retry_after: Duration::from_millis(4250),
            capacity,
        },
    )));
    let svc = InferenceServiceImpl::new(engine, 128, ModelInfo::default());
    let err = svc
        .generate(Request::new(GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 1,
            ..Default::default()
        }))
        .await
        .unwrap_err();
    assert_eq!(err.code(), Code::ResourceExhausted);
    let metadata = err.metadata();
    let value = |key| metadata.get(key).unwrap().to_str().unwrap();
    assert_eq!(value("mach-refusal"), "prefill_queue_full");
    assert_eq!(value("mach-retry-after-ms"), "4250");
    assert_eq!(
        value("mach-capacity"),
        "active=32 cap=32 queued=8 queued_tokens=900000 queued_uncached=600000 \
             drain_tps=150000"
    );
    assert!(err.message().contains("pipeline prefill queue is full"));
}

/// A refusal decided after the stream exists ends it with the same status
/// and metadata as a refusal at submission.
#[tokio::test]
async fn a_prefill_refusal_on_the_stream_carries_its_metadata() {
    let refusal = PrefillRefusal {
        reason: PrefillRefusalReason::OverBudget,
        retry_after: Duration::from_millis(2500),
        capacity: CapacitySnapshot {
            active: 120,
            cap: 128,
            queued: 0,
            ..CapacitySnapshot::default()
        },
    };
    let engine = Arc::new(FailingStreamEngine {
        tokens: vec![],
        error: StreamError::PrefillRefused(refusal),
    });
    let svc = InferenceServiceImpl::new(engine, 128, ModelInfo::default());
    let err = collect(
        &svc,
        GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 1,
            ..Default::default()
        },
    )
    .await
    .unwrap_err();
    assert_eq!(err.code(), Code::ResourceExhausted);
    let value = |key| err.metadata().get(key).unwrap().to_str().unwrap();
    assert_eq!(value("mach-refusal"), "prefill_over_budget");
    assert_eq!(value("mach-retry-after-ms"), "2500");
    assert!(value("mach-capacity").starts_with("active=120 cap=128 queued=0 "));
    assert!(err.message().contains("load-delay budget"), "{err:?}");
}

#[tokio::test]
async fn sampling_overrides_preserve_presence_and_omission() {
    let engine = Arc::new(SamplingSpyEngine::new());
    let svc = InferenceServiceImpl::new(engine.clone(), 128, ModelInfo::default());

    let explicit = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 1,
        ignore_eos: false,
        temperature: Some(0.0),
        top_k: Some(17),
        top_p: Some(0.75),
        min_p: Some(0.0),
        seed: Some(0),
        thinking_temperature: Some(0.0),
        structured_output: None,
        ..Default::default()
    };
    collect(&svc, explicit).await.expect("explicit overrides");

    let omitted = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 1,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    collect(&svc, omitted).await.expect("omitted overrides");

    // Repetition is presence-preserving: an explicit 1 disables a
    // checkpoint default and must not collapse into the omitted case.
    for repetition in [Some(1.05), Some(1.0)] {
        let request = GenerateRequest {
            token_ids: vec![1],
            max_new_tokens: 1,
            ignore_eos: false,
            repetition_penalty: repetition,
            ..Default::default()
        };
        collect(&svc, request).await.expect("repetition override");
    }

    assert_eq!(
        engine.seen(),
        vec![
            SamplerOverrides {
                repetition_penalty: None,
                presence_penalty: None,
                frequency_penalty: None,
                temperature: Some(0.0),
                top_k: Some(17),
                top_p: Some(0.75),
                min_p: Some(0.0),
                seed: Some(0),
                thinking_temperature: Some(0.0),
            },
            SamplerOverrides::default(),
            SamplerOverrides {
                repetition_penalty: Some(1.05),
                ..SamplerOverrides::default()
            },
            SamplerOverrides {
                repetition_penalty: Some(1.0),
                ..SamplerOverrides::default()
            },
        ]
    );
}

/// Log lines a test subscriber wrote.
#[derive(Clone, Default)]
struct CapturedLogs(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for CapturedLogs {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl tracing_subscriber::fmt::MakeWriter<'_> for CapturedLogs {
    type Writer = Self;

    fn make_writer(&self) -> Self {
        self.clone()
    }
}

/// A canary pod turns on the debug-level receipt line by its target alone,
/// and the KV canary prober joins it on `x_request_id`, the
/// `x-request-id` metadata.
#[tokio::test]
async fn the_receipt_line_carries_x_request_id_under_its_own_target() {
    let logs = CapturedLogs::default();
    let subscriber = tracing_subscriber::fmt()
        .json()
        .flatten_event(true)
        .with_env_filter(tracing_subscriber::EnvFilter::new(
            "info,engine::request_receipt=debug",
        ))
        .with_writer(logs.clone())
        .finish();
    // A second live dispatcher keeps a parallel test that reaches the
    // receipt callsite first from caching `never` for this capture.
    let _second = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _guard = tracing::subscriber::set_default(subscriber);

    let svc = InferenceServiceImpl::new(
        Arc::new(SamplingSpyEngine::new()),
        128,
        ModelInfo::default(),
    );
    let mut request = Request::new(GenerateRequest {
        token_ids: vec![1, 2, 3],
        max_new_tokens: 1,
        ..Default::default()
    });
    request
        .metadata_mut()
        .insert("x-request-id", "kvcanary-run-7".parse().unwrap());
    let mut stream = svc.generate(request).await.expect("generate").into_inner();
    while let Some(item) = stream.next().await {
        item.expect("response");
    }

    let written = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
    let receipts: Vec<serde_json::Value> = written
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|line| line["message"] == "generate: received")
        .collect();
    assert_eq!(receipts.len(), 1, "{written}");
    assert_eq!(receipts[0]["target"], "engine::request_receipt");
    assert_eq!(receipts[0]["level"], "DEBUG");
    assert_eq!(receipts[0]["x_request_id"], "kvcanary-run-7");
}

/// The wire field reaches the engine unread. These bytes are the dKV
/// connector's to parse, so the service's whole job is to hand over what
/// arrived.
#[tokio::test]
async fn a_cache_hint_on_the_wire_reaches_the_engine_submit_path() {
    let hint = br#"{"version":2,"instances":[],"groups":[]}"#.to_vec();
    let spy = Arc::new(HintSpyEngine::new());
    let seen = Arc::clone(&spy.seen);
    let svc = InferenceServiceImpl::new(spy, 128, ModelInfo::default());

    collect(
        &svc,
        GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 1,
            dkv_cache_hint: hint.clone(),
            ..Default::default()
        },
    )
    .await
    .expect("a hinted request succeeds");

    assert_eq!(
        seen.lock().unwrap().as_slice(),
        [Some(Arc::<[u8]>::from(hint))],
        "the engine must receive the hint bytes verbatim"
    );
}

/// A request without the field carries no hint, so every client that
/// predates the hint behaves exactly as before.
#[tokio::test]
async fn a_request_without_a_cache_hint_carries_none() {
    let spy = Arc::new(HintSpyEngine::new());
    let seen = Arc::clone(&spy.seen);
    let svc = InferenceServiceImpl::new(spy, 128, ModelInfo::default());

    collect(
        &svc,
        GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 1,
            ..Default::default()
        },
    )
    .await
    .expect("an unhinted request succeeds");

    assert!(seen.lock().unwrap().is_empty());
}

/// An empty hint is not a hint. A client that sets the field to no bytes
/// must not be routed differently from one that omits it, or the engine
/// would store an empty entry it can only release at request end.
#[tokio::test]
async fn an_empty_cache_hint_is_treated_as_no_hint() {
    let spy = Arc::new(HintSpyEngine::new());
    let seen = Arc::clone(&spy.seen);
    let svc = InferenceServiceImpl::new(spy, 128, ModelInfo::default());

    collect(
        &svc,
        GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 1,
            dkv_cache_hint: Vec::new(),
            ..Default::default()
        },
    )
    .await
    .expect("a request with an empty hint succeeds");

    assert!(seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn conflicting_watermark_fields_are_invalid_even_for_opt_out() {
    let svc = make_service(vec![1]);
    for enabled in [false, true] {
        let req = GenerateRequest {
            watermark_request_enabled: Some(enabled),
            watermark: Some(engine_proto::WatermarkRequest {
                key: Some("secret-sentinel".into()),
                ..Default::default()
            }),
            ..generate_request(vec![1])
        };
        let err = collect(&svc, req).await.unwrap_err();
        assert_eq!(err.code(), Code::InvalidArgument);
        assert!(!err.message().contains("secret-sentinel"));
    }
}

#[test]
fn watermark_intent_distinguishes_omission_opt_out_and_parameters() {
    let mut req = generate_request(vec![1]);
    assert!(take_watermark(&mut req).unwrap().is_none());
    req.watermark_request_enabled = Some(false);
    assert!(matches!(
        take_watermark(&mut req).unwrap(),
        Some(WatermarkRequest::Deployment(false))
    ));
    req.watermark_request_enabled = None;
    req.watermark = Some(engine_proto::WatermarkRequest {
        enabled: Some(true),
        hash_key: Some(u64::MAX),
        message: Some("001".into()),
        ..Default::default()
    });
    let Some(WatermarkRequest::Parameters(params)) = take_watermark(&mut req).unwrap() else {
        panic!("expected typed parameters");
    };
    assert_eq!(params.enabled, Some(true));
    assert_eq!(params.hash_key, Some(u64::MAX));
    assert_eq!(params.message.as_deref(), Some("001"));
}

#[tokio::test]
async fn invalid_sampling_returns_invalid_argument_with_context() {
    let svc = InferenceServiceImpl::new(
        Arc::new(SamplingSpyEngine::new()),
        128,
        ModelInfo::default(),
    );
    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 1,
        ignore_eos: false,
        temperature: None,
        top_k: None,
        top_p: Some(0.0),
        seed: None,
        structured_output: None,
        ..Default::default()
    };
    let err = collect(&svc, req).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("invalid sampling parameters"));
    assert!(err.message().contains("top_p"));
}

#[tokio::test]
async fn empty_token_ids_returns_invalid_argument() {
    let svc = make_service(vec![10, 20, 30]);
    let req = GenerateRequest {
        token_ids: vec![],
        max_new_tokens: 5,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let err = svc.generate(Request::new(req)).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("token_ids"));
}

#[tokio::test]
async fn max_new_tokens_zero_uses_default() {
    // default_max_new_tokens = 128; FakeEngine has 3 tokens → Stop
    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(vec![1, 2, 3])),
        128,
        ModelInfo::default(),
    );
    let req = GenerateRequest {
        token_ids: vec![99],
        max_new_tokens: 0,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let responses = collect(&svc, req).await.expect("should succeed");
    // 3 token responses + 1 done response
    assert_eq!(responses.len(), 4);
    let done = responses.last().unwrap();
    assert!(done.done);
    assert_eq!(done.finish_reason, FinishReason::Stop as i32);
}

#[tokio::test]
async fn happy_path_five_tokens_stop() {
    let tokens: Vec<i64> = vec![10, 20, 30, 40, 50];
    let svc = make_service(tokens.clone());
    let req = GenerateRequest {
        token_ids: vec![1, 2, 3],
        max_new_tokens: 100, // more than 5 → STOP
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let responses = collect(&svc, req).await.expect("should succeed");
    // 5 token responses + 1 terminal done=true
    assert_eq!(responses.len(), 6);
    for (i, resp) in responses[..5].iter().enumerate() {
        assert!(!resp.done, "response {i} should not be done");
        assert_eq!(resp.token, tokens[i]);
        assert_eq!(resp.finish_reason, FinishReason::Unspecified as i32);
    }
    let terminal = &responses[5];
    assert!(terminal.done);
    assert_eq!(terminal.finish_reason, FinishReason::Stop as i32);
}

#[tokio::test]
async fn empty_generate_returns_internal() {
    // The engine completed with a positive output budget and no tokens.
    // That is not STOP: the orchestrator would turn done=STOP + zero
    // messages into HTTP 200 empty choices.
    let svc =
        InferenceServiceImpl::new(Arc::new(FakeEngine::new(vec![])), 128, ModelInfo::default());
    let req = GenerateRequest {
        token_ids: vec![1, 2, 3],
        max_new_tokens: 8,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let err = collect(&svc, req).await.unwrap_err();
    assert_eq!(err.code(), Code::Internal);
    assert!(err.message().contains("no tokens"));
}

#[tokio::test]
async fn length_limit_triggers_finish_reason_length() {
    // FakeEngine has 10 tokens but max_new_tokens=5. The service layer must stop
    // after exactly 5 tokens and send a terminal done=true + LENGTH message —
    // not wait for FakeEngine to drain all 10.
    let tokens: Vec<i64> = (0..10).collect();
    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(tokens.clone())),
        128,
        ModelInfo::default(),
    );
    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 5,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let responses = collect(&svc, req).await.expect("should succeed");
    // 5 token responses + 1 terminal done=true
    assert_eq!(responses.len(), 6);
    for (i, resp) in responses[..5].iter().enumerate() {
        assert!(!resp.done, "response {i} should not be done");
        assert_eq!(resp.token, tokens[i]);
        assert_eq!(resp.finish_reason, FinishReason::Unspecified as i32);
    }
    let terminal = responses.last().unwrap();
    assert!(terminal.done);
    assert_eq!(terminal.finish_reason, FinishReason::Length as i32);
}

/// Stands in for the scheduler: records `reason` on the tracker, streams
/// `tokens`, and finishes.
struct FinishReasonEngine {
    tokens: Vec<i64>,
    reason: RequestFinishReason,
}

impl EngineHandle for FinishReasonEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let Submission { tracker, kind, .. } = request;
        kind.text_only()?;
        if let Some(t) = tracker {
            t.record_finish_reason(self.reason);
        }
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        for &tok in &self.tokens {
            stream
                .push_token(tok)
                .expect("FinishReasonEngine: buffer full");
        }
        stream.mark_done();
        Ok(stream)
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

async fn terminal_finish_reason_for(reason: RequestFinishReason, max_new_tokens: i64) -> i32 {
    let engine = Arc::new(FinishReasonEngine {
        tokens: vec![7, 8, 9],
        reason,
    });
    let svc = InferenceServiceImpl::new(engine, 128, ModelInfo::default());
    let responses = collect(
        &svc,
        GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens,
            ..Default::default()
        },
    )
    .await
    .expect("finish-reason stream");
    let terminal = responses.last().expect("a terminal message");
    assert!(terminal.done);
    terminal.finish_reason
}

#[tokio::test]
async fn eos_on_the_last_budgeted_token_finishes_with_stop() {
    assert_eq!(
        terminal_finish_reason_for(RequestFinishReason::Stop, 3).await,
        FinishReason::Stop as i32
    );
}

#[tokio::test]
async fn the_context_length_finishes_with_length() {
    assert_eq!(
        terminal_finish_reason_for(RequestFinishReason::Length, 16).await,
        FinishReason::Length as i32
    );
}

/// `drain_and_record_metrics` must not return until the producer has
/// actually finalized the tracker: awaiting it inline (not spawned)
/// against a stream that isn't marked done until after a delayed
/// `finish_request()` proves the await blocks on real completion, not on
/// the client-visible token count. A regression that returns once
/// `is_done()`-without-draining, or before waiting on `pop()` at all,
/// would resolve before the delay and fail the elapsed-time check.
#[tokio::test]
async fn drain_and_record_metrics_waits_for_producer_finalize() {
    let delay = std::time::Duration::from_millis(50);
    let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
    stream.push_token(1).expect("buffer full");
    let tracker = Arc::new(RequestTracker::new());

    let stream_clone = Arc::clone(&stream);
    let tracker_clone = Arc::clone(&tracker);
    tokio::spawn(async move {
        tokio::time::sleep(delay).await;
        tracker_clone.record_osl(1);
        tracker_clone.finish_request();
        stream_clone.mark_done();
    });

    assert!(tracker.total_time_ms().is_none());
    let start = std::time::Instant::now();
    drain_and_record_metrics(
        stream,
        Arc::clone(&tracker),
        0,
        0,
        tracing::Span::none(),
        RequestFinishReason::Stop,
        false,
    )
    .await;
    let elapsed = start.elapsed();

    assert!(
        elapsed >= delay,
        "drain_and_record_metrics returned before the producer finalized \
             (after {elapsed:?}, expected >= {delay:?})"
    );
    assert!(
        tracker.total_time_ms().is_some(),
        "finish_request() must have run before drain_and_record_metrics returns"
    );
}

/// The `max_new_tokens` cap path sends the terminal message and closes
/// the client's stream immediately — it must not block on the producer
/// (scheduler) side finalizing the tracker, which happens on its own
/// schedule (here, simulated by `DelayedFinalizeEngine`'s delay). This
/// guards the `spawn_deferred_metrics` split: metrics finalization runs
/// off the RPC-serving task instead of racing/blocking it.
#[tokio::test]
async fn length_limit_does_not_block_client_on_producer_finalize() {
    let delay = std::time::Duration::from_millis(300);
    let tokens: Vec<i64> = (0..5).collect();
    let captured_tracker = Arc::new(std::sync::Mutex::new(None));
    let svc = InferenceServiceImpl::new(
        Arc::new(DelayedFinalizeEngine {
            tokens: tokens.clone(),
            delay,
            captured_tracker: Arc::clone(&captured_tracker),
        }),
        128,
        ModelInfo::default(),
    );
    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 5,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };

    let start = std::time::Instant::now();
    let responses = collect(&svc, req).await.expect("should succeed");
    let elapsed = start.elapsed();

    assert!(responses.last().expect("at least one response").done);
    assert!(
        elapsed < delay / 2,
        "client stream must close well before the producer's delayed \
             finalize completes, got {elapsed:?} (delay {delay:?})"
    );

    // The service's own `record_osl(generated_count)` only happens
    // inside `drain_and_record_metrics`, after the stream reports done.
    // A regression back to the old inline call (before returning) would
    // make this already non-zero here, since the client stream has
    // already fully closed above.
    let tracker = captured_tracker.lock().unwrap().clone().expect("tracker");
    assert_eq!(
        tracker.osl_tokens(),
        0,
        "service must not record osl before the producer finalizes"
    );

    tokio::time::sleep(delay * 2).await;
    assert_eq!(
        tracker.osl_tokens(),
        tokens.len() as u64,
        "deferred drain must record osl once the producer finalizes"
    );
}

/// Verify that dropping the response stream mid-way triggers `engine.cancel()`.
///
/// The spy engine provides 100 tokens.  We read exactly one, then drop the
/// stream.  The spawned streaming task detects the broken channel on the next
/// `tx.send()` and must call `engine.cancel()`.  We give it a short grace
/// period (50 ms) before asserting.
#[tokio::test]
async fn client_disconnect_triggers_cancel() {
    // Use > CHANNEL_CAPACITY (128) tokens so the spawned task blocks on send #129,
    // making disconnect detectable before the stream drains.
    let tokens: Vec<i64> = (0..200).collect();
    let spy = Arc::new(CancelSpyEngine::new(tokens));
    let svc = InferenceServiceImpl::new(
        Arc::clone(&spy) as Arc<dyn EngineHandle>,
        128,
        ModelInfo::default(),
    );

    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 200,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let resp = svc
        .generate(Request::new(req))
        .await
        .expect("should not fail");
    let mut stream = resp.into_inner();

    // Read exactly 1 token then drop the stream (simulates client disconnect).
    let _ = stream.next().await;
    drop(stream);

    // Give the spawned task time to detect the send failure and call cancel.
    tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;

    assert!(
        spy.was_cancelled(),
        "cancel should have been called on disconnect"
    );
}

#[tokio::test]
async fn early_disconnect_before_first_token_triggers_cancel() {
    // The stream never yields a token, so the streaming task parks on
    // `pop()`. Only the `tx.closed()` branch of the select can observe
    // the client leaving — the send-failure path never fires here.
    let engine = Arc::new(SilentEngine::new());
    let svc = InferenceServiceImpl::new(
        Arc::clone(&engine) as Arc<dyn EngineHandle>,
        128,
        ModelInfo::default(),
    );

    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 8,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let resp = svc
        .generate(Request::new(req))
        .await
        .expect("should not fail");
    let stream = resp.into_inner();

    // Disconnect without reading any token.
    drop(stream);

    tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;

    assert!(
        engine.was_cancelled(),
        "cancel should fire via tx.closed() even before the first token"
    );
}

#[tokio::test]
async fn invalid_grammar_stream_error_maps_to_invalid_argument() {
    // The mapping is generic: whatever text the engine carried in the
    // `InvalidGrammar` stream error becomes the `INVALID_ARGUMENT`
    // message, verbatim. This row's text is its own — the wire contract
    // for a refused grammar is pinned by
    // `uncompilable_grammar_rejection_maps_to_invalid_argument` below.
    let svc = InferenceServiceImpl::new(
        Arc::new(FailingStreamEngine {
            tokens: vec![],
            error: StreamError::InvalidGrammar("refused by the test engine".into()),
        }),
        128,
        ModelInfo::default(),
    );
    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 8,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let err = collect(&svc, req).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert_eq!(err.message(), "refused by the test engine");
}

#[tokio::test]
async fn uncompilable_grammar_rejection_maps_to_invalid_argument() {
    // DISTINF-657: the orchestrator's grammar-failure classifier keys on
    // this refusal text — matched by `contains`, under
    // `INVALID_ARGUMENT` — so `CompileRejectReason::Uncompilable`'s
    // `Display` is a cross-component contract, not a local detail. The
    // rejection is built from the real admission type and routed the way
    // the scheduler routes one (`grammar_stream_error`: a `Reject`
    // becomes an `InvalidGrammar` stream error carrying the error's own
    // `Display`), so only the admission error's own text can pass.
    let refusal = GrammarAdmissionError::from(CompileRejectReason::Uncompilable(
        "xgrammar StructuralTag compilation failed: unsupported schema \
             keyword: patternProperties"
            .to_owned(),
    ));
    let svc = InferenceServiceImpl::new(
        Arc::new(FailingStreamEngine {
            tokens: vec![],
            error: StreamError::InvalidGrammar(refusal.to_string()),
        }),
        128,
        ModelInfo::default(),
    );
    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 8,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let err = collect(&svc, req).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("grammar does not compile"));
}

#[tokio::test]
async fn grammar_compile_timeout_stream_error_maps_to_resource_exhausted() {
    // DISTINF-657: the orchestrator's grammar-failure classifier keys on
    // this text — matched by `contains`, under `RESOURCE_EXHAUSTED`, not
    // by equality — so the timeout message is a cross-component
    // contract, not a local detail.
    let svc = InferenceServiceImpl::new(
        Arc::new(FailingStreamEngine {
            tokens: vec![],
            error: StreamError::GrammarCompileTimeout(30),
        }),
        128,
        ModelInfo::default(),
    );
    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 8,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let err = collect(&svc, req).await.unwrap_err();
    assert_eq!(err.code(), Code::ResourceExhausted);
    assert_eq!(err.message(), "grammar compilation timed out after 30s");
}

#[tokio::test]
async fn slow_consumer_stream_error_maps_to_resource_exhausted() {
    let svc = InferenceServiceImpl::new(
        Arc::new(FailingStreamEngine {
            tokens: vec![],
            error: StreamError::SlowConsumer,
        }),
        128,
        ModelInfo::default(),
    );
    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 8,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let err = collect(&svc, req).await.unwrap_err();
    assert_eq!(err.code(), Code::ResourceExhausted);
    assert!(err.message().contains("too slow"));
}

#[tokio::test]
async fn enforcement_failure_streams_tokens_then_internal_status() {
    // Tokens generated before the failure still reach the client;
    // the stream then ends with INTERNAL instead of a done message.
    let svc = InferenceServiceImpl::new(
        Arc::new(FailingStreamEngine {
            tokens: vec![10, 20],
            error: StreamError::GrammarEnforcementFailed("grammar reached a dead state".into()),
        }),
        128,
        ModelInfo::default(),
    );
    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 8,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let resp = svc.generate(Request::new(req)).await.expect("submit ok");
    let mut stream = resp.into_inner();
    let mut tokens = Vec::new();
    let mut status = None;
    while let Some(item) = stream.next().await {
        match item {
            Ok(r) => tokens.push(r.token),
            Err(s) => {
                status = Some(s);
                break;
            }
        }
    }
    assert_eq!(tokens, vec![10, 20]);
    let status = status.expect("stream must end with an error status");
    assert_eq!(status.code(), Code::Internal);
    assert!(status.message().contains("dead state"));
}

#[tokio::test]
async fn structured_output_rejected_when_grammar_unsupported() {
    // supports_grammar=false (e.g. GPU MEF sampler active, which ignores
    // token masks): a grammar-bearing request must fail loud up front
    // instead of generating unconstrained output.
    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(vec![10, 20])),
        128,
        ModelInfo {
            model_id: "google/gemma-4-31B".to_string(),
            served_model_name: "google/gemma-4-31B".to_string(),
            vocab_fingerprint: Vec::new(),
            supports_grammar: false,
            supports_multimodal: false,
            supports_image_generation: false,
            diffusion: None,
            vision_config: None,
            supports_label_scoring: false,
            watermark_profile: None,
        },
    );
    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 8,
        ignore_eos: false,
        structured_output: Some(StructuredOutput {
            grammar: r#"{"xgrammar":{"schema_version":1,"tag":{}}}"#.to_string(),
        }),
        ..Default::default()
    };
    let err = svc.generate(Request::new(req)).await.unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition);
    assert!(err.message().contains("cannot enforce grammars"));
}

#[tokio::test]
async fn media_rejected_when_multimodal_unsupported() {
    // supports_multimodal=false (no vision model loaded): a media-bearing
    // request must fail loud up front instead of generating from a prompt
    // whose placeholder tokens have no embeddings.
    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(vec![10, 20])),
        128,
        ModelInfo::default(),
    );
    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 8,
        ignore_eos: false,
        media: vec![engine_proto::MediaItem {
            modality: engine_proto::MediaModality::Image as i32,
            payload: Some(engine_proto::media_item::Payload::Data(vec![0xFF, 0xD8])),
            token_count: 252,
            content_key: 7,
            frame_count: 1,
            layout_hint: None,
            encoder_endpoint: String::new(),
            encoder_handle: Vec::new(),
            encoder_parts: Vec::new(),
            width: 0,
            height: 0,
        }],
        ..Default::default()
    };
    let err = svc.generate(Request::new(req)).await.unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition);
    assert!(err.message().contains("cannot embed media"));
}

#[tokio::test]
async fn structured_output_accepted_when_grammar_supported() {
    // supports_grammar=true: grammar-bearing requests submit and stream normally.
    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(vec![10, 20])),
        128,
        ModelInfo {
            model_id: "google/gemma-4-31B".to_string(),
            served_model_name: "google/gemma-4-31B".to_string(),
            vocab_fingerprint: vec![1, 2, 3, 4],
            supports_grammar: true,
            supports_multimodal: false,
            supports_image_generation: false,
            diffusion: None,
            vision_config: None,
            supports_label_scoring: false,
            watermark_profile: None,
        },
    );
    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 8,
        ignore_eos: false,
        structured_output: Some(StructuredOutput {
            grammar: r#"{"xgrammar":{"schema_version":1,"tag":{}}}"#.to_string(),
        }),
        ..Default::default()
    };
    let responses = collect(&svc, req).await.expect("should succeed");
    // 2 token responses + 1 terminal done=true
    assert_eq!(responses.len(), 3);
    assert_eq!(responses[0].token, 10);
    assert_eq!(responses[1].token, 20);
    let terminal = responses.last().unwrap();
    assert!(terminal.done);
    assert_eq!(terminal.finish_reason, FinishReason::Stop as i32);
}

#[tokio::test]
async fn the_grammar_frame_is_forwarded_verbatim() {
    // The frame is the client's to author and the engine's to read; nothing
    // in between re-derives any of it, so the service must not touch it.
    let spy = Arc::new(GrammarSpyEngine::new());
    let seen = Arc::clone(&spy.seen);
    let svc = InferenceServiceImpl::new(
        spy,
        128,
        ModelInfo {
            model_id: "google/gemma-4-31B".to_string(),
            served_model_name: "google/gemma-4-31B".to_string(),
            vocab_fingerprint: vec![1, 2, 3, 4],
            supports_grammar: true,
            supports_multimodal: false,
            supports_image_generation: false,
            diffusion: None,
            vision_config: None,
            supports_label_scoring: false,
            watermark_profile: None,
        },
    );
    let frame = r#"{"xgrammar":{"schema_version":1,"tag":{},"gate":{"trigger":[48]}}}"#;
    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 8,
        ignore_eos: false,
        structured_output: Some(StructuredOutput {
            grammar: frame.to_string(),
        }),
        ..Default::default()
    };
    collect(&svc, req).await.expect("should succeed");
    let submitted = seen.lock().unwrap().clone().expect("submit was called");
    let spec = submitted.expect("grammar spec forwarded");
    assert_eq!(spec.grammar, frame);
}

#[tokio::test]
async fn unconstrained_request_unaffected_by_grammar_capability() {
    // supports_grammar=false must only gate grammar-bearing requests;
    // plain generation is unchanged.
    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(vec![7])),
        128,
        ModelInfo {
            model_id: "google/gemma-4-31B".to_string(),
            served_model_name: "google/gemma-4-31B".to_string(),
            vocab_fingerprint: Vec::new(),
            supports_grammar: false,
            supports_multimodal: false,
            supports_image_generation: false,
            diffusion: None,
            vision_config: None,
            supports_label_scoring: false,
            watermark_profile: None,
        },
    );
    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 8,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let responses = collect(&svc, req).await.expect("should succeed");
    assert_eq!(responses.len(), 2);
    assert_eq!(responses[0].token, 7);
    assert!(responses.last().unwrap().done);
}

#[tokio::test]
async fn out_of_vocab_token_rejected() {
    let svc = make_service(vec![1]).with_limits(RequestLimits {
        vocab_size: 100,
        max_seq_len: 0,
    });
    let req = GenerateRequest {
        token_ids: vec![1, 100], // 100 == vocab_size → out of range
        max_new_tokens: 4,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let err = svc.generate(Request::new(req)).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("out of range"));
}

fn versioned(svc: InferenceServiceImpl) -> InferenceServiceImpl {
    svc.with_model_version(MetadataValue::from_static("org/model-1209-nvfp4"))
}

fn generate_request(token_ids: Vec<i64>) -> GenerateRequest {
    GenerateRequest {
        token_ids,
        max_new_tokens: 4,
        ..Default::default()
    }
}

#[tokio::test]
async fn a_served_answer_carries_the_model_version() {
    let svc = versioned(make_service(vec![7]));
    let response = svc
        .generate(Request::new(generate_request(vec![1, 2])))
        .await
        .expect("served");
    assert_eq!(
        response.metadata().get(MODEL_VERSION_METADATA),
        Some(&MetadataValue::from_static("org/model-1209-nvfp4"))
    );
}

/// A refusal names the version too, so a client can tell which model
/// refused it.
#[tokio::test]
async fn a_refusal_carries_the_model_version() {
    let svc = versioned(make_service(vec![1])).with_limits(RequestLimits {
        vocab_size: 100,
        max_seq_len: 0,
    });
    let err = svc
        .generate(Request::new(generate_request(vec![1, 100])))
        .await
        .unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert_eq!(
        err.metadata().get(MODEL_VERSION_METADATA),
        Some(&MetadataValue::from_static("org/model-1209-nvfp4"))
    );
}

/// Unset is the default, and it sends nothing: the version is opt-in
/// because API clients see it.
#[tokio::test]
async fn no_model_version_sends_no_metadata() {
    let svc = make_service(vec![7]);
    let response = svc
        .generate(Request::new(generate_request(vec![1, 2])))
        .await
        .expect("served");
    assert!(response.metadata().get(MODEL_VERSION_METADATA).is_none());
    let refused = svc
        .with_limits(RequestLimits {
            vocab_size: 100,
            max_seq_len: 0,
        })
        .generate(Request::new(generate_request(vec![100])))
        .await
        .unwrap_err();
    assert!(refused.metadata().get(MODEL_VERSION_METADATA).is_none());
}

#[tokio::test]
async fn negative_token_rejected() {
    let svc = make_service(vec![1]).with_limits(RequestLimits {
        vocab_size: 100,
        max_seq_len: 0,
    });
    let req = GenerateRequest {
        token_ids: vec![1, -5],
        max_new_tokens: 4,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let err = svc.generate(Request::new(req)).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
}

#[tokio::test]
async fn isl_at_or_past_max_seq_len_rejected() {
    let svc = make_service(vec![1]).with_limits(RequestLimits {
        vocab_size: 0,
        max_seq_len: 4,
    });
    let req = GenerateRequest {
        token_ids: vec![1, 2, 3, 4], // ISL == max_seq_len → no gen position
        max_new_tokens: 4,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let err = svc.generate(Request::new(req)).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("no generation position"));
    assert!(err.message().contains("context length"));
}

#[tokio::test]
async fn osl_clamped_to_remaining_context_reports_length() {
    // max_seq_len 8, ISL 3 → remaining 5: OSL 100 clamps to 5, reports LENGTH.
    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new((0..10).collect())),
        128,
        ModelInfo::default(),
    )
    .with_limits(RequestLimits {
        vocab_size: 0,
        max_seq_len: 8,
    });
    let req = GenerateRequest {
        token_ids: vec![1, 2, 3],
        max_new_tokens: 100,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let responses = collect(&svc, req).await.expect("should succeed");
    // 5 token responses + 1 terminal done=true (Length).
    assert_eq!(responses.len(), 6);
    let terminal = responses.last().unwrap();
    assert!(terminal.done);
    assert_eq!(terminal.finish_reason, FinishReason::Length as i32);
}

#[tokio::test]
async fn within_limits_unaffected() {
    // ISL 2, remaining 6, OSL 5 → no clamp; stops naturally with Stop.
    // Tokens 0 and 99 are the in-range boundaries of [0, vocab_size).
    let svc = make_service(vec![0, 99]).with_limits(RequestLimits {
        vocab_size: 100,
        max_seq_len: 8,
    });
    let req = GenerateRequest {
        token_ids: vec![0, 99], // boundary token IDs must be accepted
        max_new_tokens: 5,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let responses = collect(&svc, req).await.expect("should succeed");
    assert_eq!(responses.len(), 3);
    assert!(responses.last().unwrap().done);
    assert_eq!(
        responses.last().unwrap().finish_reason,
        FinishReason::Stop as i32
    );
}

#[tokio::test]
async fn invalid_request_never_reaches_submit() {
    // Invalid input must be rejected before submit(): out-of-vocab token
    // and over-long prompt.
    for token_ids in [
        vec![1, 500],        // 500 >= vocab_size 100
        vec![1, 2, 3, 4, 5], // ISL 5 > max_seq_len 4
    ] {
        let spy = Arc::new(SubmitCountingEngine::new());
        let svc = InferenceServiceImpl::new(
            Arc::clone(&spy) as Arc<dyn EngineHandle>,
            128,
            ModelInfo::default(),
        )
        .with_limits(RequestLimits {
            vocab_size: 100,
            max_seq_len: 4,
        });
        let req = GenerateRequest {
            token_ids,
            max_new_tokens: 4,
            ignore_eos: false,
            structured_output: None,
            ..Default::default()
        };
        let err = svc.generate(Request::new(req)).await.unwrap_err();
        assert_eq!(err.code(), Code::InvalidArgument);
        assert_eq!(
            spy.submit_count(),
            0,
            "submit must not run for invalid input"
        );
    }
}

#[tokio::test]
async fn engine_derived_limits_validate_without_with_limits() {
    // A production embedder never calls with_limits(): the service must
    // still validate using the engine's reported geometry (fail-closed).
    let svc = InferenceServiceImpl::new(
        Arc::new(GeometryEngine {
            vocab_size: 50,
            max_seq_len: 16,
        }),
        128,
        ModelInfo::default(),
    );
    let req = GenerateRequest {
        token_ids: vec![50], // == vocab_size → out of range
        max_new_tokens: 4,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let err = svc.generate(Request::new(req)).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
}

#[tokio::test]
async fn get_model_info_reports_configured_capability() {
    let info = ModelInfo {
        model_id: "google/gemma-4-31B".to_string(),
        served_model_name: "google/gemma-4-31B".to_string(),
        vocab_fingerprint: vec![1, 2, 3, 4],
        supports_grammar: true,
        supports_multimodal: false,
        supports_image_generation: false,
        diffusion: None,
        vision_config: None,
        supports_label_scoring: false,
        watermark_profile: None,
    };
    let svc = InferenceServiceImpl::new(Arc::new(FakeEngine::new(vec![])), 128, info).with_limits(
        RequestLimits {
            vocab_size: 0,
            max_seq_len: 262_144,
        },
    );
    let resp = svc
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .expect("get_model_info should succeed")
        .into_inner();
    assert_eq!(resp.model_id, "google/gemma-4-31B");
    assert_eq!(resp.vocab_fingerprint, vec![1, 2, 3, 4]);
    assert!(resp.supports_grammar);
    assert!(!resp.supports_image_generation);
    assert_eq!(resp.max_seq_len, 262_144);
}

#[tokio::test]
async fn get_model_info_sends_the_artifact_vision_config_verbatim() {
    let config = br#"{"image": {}}"#.to_vec();
    let info = ModelInfo {
        model_id: "RadixArk/Qwen3.8-27B-NVFP4".to_string(),
        supports_multimodal: true,
        vision_config: Some((config.clone(), "ab".repeat(32))),
        ..ModelInfo::default()
    };
    let svc = InferenceServiceImpl::new(Arc::new(FakeEngine::new(vec![])), 128, info);
    let resp = svc
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .expect("get_model_info should succeed")
        .into_inner();
    assert_eq!(resp.vision_config, config);
    assert_eq!(resp.vision_config_sha256, "ab".repeat(32));
    let text_only = make_service(vec![1])
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .expect("get_model_info should succeed")
        .into_inner();
    assert!(text_only.vision_config.is_empty() && text_only.vision_config_sha256.is_empty());
}

#[tokio::test]
async fn generate_image_rejected_without_image_generation_support() {
    let svc = make_service(vec![1]);
    let req = GenerateImageRequest {
        token_ids: vec![1, 2, 3],
        width: 512,
        height: 512,
        num_steps: 4,
        seed: None,
        guidance: None,
    };
    let err = svc.generate_image(Request::new(req)).await.unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition);
    assert!(err.message().contains("diffusion bundle"));
}

/// Bundle bounds shared by the image tests: 8x8 output, steps 1..=8
/// (default 4), prompts up to 77 tokens.
fn test_diffusion_info() -> DiffusionInfo {
    DiffusionInfo {
        width: 8,
        height: 8,
        default_steps: 4,
        min_steps: 1,
        max_steps: 8,
        max_prompt_tokens: 77,
    }
}

fn image_model_info() -> ModelInfo {
    ModelInfo {
        supports_image_generation: true,
        diffusion: Some(test_diffusion_info()),
        ..ModelInfo::default()
    }
}

fn image_request(num_steps: u32) -> GenerateImageRequest {
    GenerateImageRequest {
        token_ids: vec![1, 2, 3],
        width: 8,
        height: 8,
        num_steps,
        seed: None,
        guidance: None,
    }
}

/// Seed the fake engine resolves when the request omits one.
const FAKE_ENGINE_SEED: u64 = 1234;

/// `(width, height, num_denoise_steps, seed, guidance)` of each image submission.
type SubmittedImageArgs = (u32, u32, u32, Option<u64>, Option<f32>);

/// Engine fake serving the image path: each image submission records its
/// arguments, streams one step index per denoise step, and stores a
/// finished image for pickup — or, when `silent`, returns an open empty
/// stream so disconnect tests can park the service on `pop()`.
struct FakeImageEngine {
    submitted: Arc<std::sync::Mutex<Vec<SubmittedImageArgs>>>,
    image: Arc<std::sync::Mutex<Option<engine_core::GeneratedImage>>>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    /// Complete the denoise but "forget" to store the image, to prove the
    /// service maps the missing-image engine bug to INTERNAL.
    skip_store: bool,
    /// Never produce a step or finish, parking the service on `pop()`.
    silent: bool,
    /// Push this many steps then stay open (no `mark_done`), parking the
    /// service mid-stream; the test later finishes the stream by hand.
    park_after: Option<u32>,
    /// The last stream an image submission got, so a test can finish
    /// it engine-side after a disconnect.
    last_stream: Arc<std::sync::Mutex<Option<Arc<AsyncTokenStream>>>>,
}

impl FakeImageEngine {
    fn new() -> Self {
        Self {
            submitted: Arc::new(std::sync::Mutex::new(Vec::new())),
            image: Arc::new(std::sync::Mutex::new(None)),
            cancelled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            skip_store: false,
            silent: false,
            park_after: None,
            last_stream: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    fn submitted(&self) -> Vec<SubmittedImageArgs> {
        self.submitted.lock().unwrap().clone()
    }

    fn was_cancelled(&self) -> bool {
        self.cancelled.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl EngineHandle for FakeImageEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let SubmitKind::Image {
            width,
            height,
            num_denoise_steps,
            seed,
            guidance,
            ..
        } = request.kind
        else {
            return Err(request.kind.unsupported());
        };
        self.submitted
            .lock()
            .unwrap()
            .push((width, height, num_denoise_steps, seed, guidance));
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        *self.last_stream.lock().unwrap() = Some(Arc::clone(&stream));
        if self.silent {
            return Ok(stream);
        }
        if let Some(park_after) = self.park_after {
            for step in 0..park_after {
                stream
                    .push_token(i64::from(step))
                    .expect("FakeImageEngine: buffer full");
            }
            return Ok(stream);
        }
        for step in 0..num_denoise_steps {
            stream
                .push_token(i64::from(step))
                .expect("FakeImageEngine: buffer full");
        }
        if !self.skip_store {
            *self.image.lock().unwrap() = Some(engine_core::GeneratedImage {
                rgb8: vec![0xAB; (width * height * 3) as usize],
                width,
                height,
                seed: seed.unwrap_or(FAKE_ENGINE_SEED),
            });
        }
        stream.mark_done();
        Ok(stream)
    }

    fn cancel(&self, _: RequestId) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Release);
    }
    inert_engine!();
}

impl ImageGenerationHandle for FakeImageEngine {
    fn take_generated_image(&self, _id: RequestId) -> Option<engine_core::GeneratedImage> {
        self.image.lock().unwrap().take()
    }
}

/// A service whose image generation `engine` serves.
fn image_service(engine: Arc<FakeImageEngine>, info: ModelInfo) -> InferenceServiceImpl {
    InferenceServiceImpl::new(engine.clone(), 128, info).with_image_generation(engine)
}

/// Helper: collect all image responses from the stream or return the
/// error status.
async fn collect_images(
    svc: &InferenceServiceImpl,
    req: GenerateImageRequest,
) -> Result<Vec<GenerateImageResponse>, Status> {
    let resp = svc.generate_image(Request::new(req)).await?;
    let mut stream = resp.into_inner();
    let mut responses = Vec::new();
    while let Some(item) = stream.next().await {
        responses.push(item?);
    }
    Ok(responses)
}

#[tokio::test]
async fn generate_image_streams_progress_then_image() {
    let engine = Arc::new(FakeImageEngine::new());
    let svc = image_service(engine.clone(), image_model_info());
    let req = GenerateImageRequest {
        seed: Some(42),
        guidance: Some(3.5),
        ..image_request(4)
    };
    let responses = collect_images(&svc, req).await.expect("should succeed");
    // 4 progress messages + 1 terminal image.
    assert_eq!(responses.len(), 5);
    for (i, resp) in responses[..4].iter().enumerate() {
        let Some(generate_image_response::Msg::Progress(p)) = &resp.msg else {
            panic!("response {i} should be progress");
        };
        assert_eq!(p.steps_completed as usize, i + 1);
        assert_eq!(p.total_steps, 4);
    }
    let Some(generate_image_response::Msg::Image(image)) = &responses[4].msg else {
        panic!("terminal response should be the image");
    };
    assert_eq!((image.width, image.height), (8, 8));
    assert_eq!(image.rgb8.len(), 8 * 8 * 3);
    assert_eq!(image.seed, 42, "the request's seed is echoed back");
    // The resolved arguments reached the engine untouched.
    assert_eq!(engine.submitted(), vec![(8, 8, 4, Some(42), Some(3.5))]);
}

#[tokio::test]
async fn generate_image_num_steps_zero_uses_bundle_default() {
    let engine = Arc::new(FakeImageEngine::new());
    let svc = image_service(engine.clone(), image_model_info());
    let responses = collect_images(&svc, image_request(0))
        .await
        .expect("should succeed");
    // default_steps = 4: 4 progress + 1 image, each progress reporting the
    // RESOLVED total, never the wire's 0.
    assert_eq!(responses.len(), 5);
    let Some(generate_image_response::Msg::Progress(first)) = &responses[0].msg else {
        panic!("first response should be progress");
    };
    assert_eq!(first.total_steps, 4);
    assert_eq!(engine.submitted(), vec![(8, 8, 4, None, None)]);
}

#[tokio::test]
async fn generate_image_omitted_seed_reports_engine_choice() {
    let engine = Arc::new(FakeImageEngine::new());
    let svc = image_service(engine, image_model_info());
    let responses = collect_images(&svc, image_request(1))
        .await
        .expect("should succeed");
    let Some(generate_image_response::Msg::Image(image)) = &responses[1].msg else {
        panic!("terminal response should be the image");
    };
    // The engine resolved the omitted seed; the response reports it so
    // the client can reproduce the image.
    assert_eq!(image.seed, FAKE_ENGINE_SEED);
}

#[test]
fn audio_video_refusal_maps_to_failed_precondition() {
    let status = engine_error_to_status(&EngineError::AudioVideoNotSupported);
    assert_eq!(status.code(), Code::FailedPrecondition);
    assert!(
        status
            .message()
            .contains("route audio-video requests to an audio-video replica")
    );
}

#[tokio::test]
async fn generate_image_rejects_wrong_geometry_before_submit() {
    let engine = Arc::new(FakeImageEngine::new());
    let svc = image_service(engine.clone(), image_model_info());
    let req = GenerateImageRequest {
        width: 16,
        ..image_request(4)
    };
    let err = collect_images(&svc, req).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("compile-fixed"));
    assert!(engine.submitted().is_empty(), "must reject before submit");
}

#[tokio::test]
async fn generate_image_rejects_out_of_bounds_steps_before_submit() {
    let engine = Arc::new(FakeImageEngine::new());
    let svc = image_service(engine.clone(), image_model_info());
    let err = collect_images(&svc, image_request(99)).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("num_steps 99"));
    assert!(engine.submitted().is_empty(), "must reject before submit");
}

#[tokio::test]
async fn generate_image_rejects_long_prompt_before_submit() {
    let engine = Arc::new(FakeImageEngine::new());
    let svc = image_service(engine.clone(), image_model_info());
    let req = GenerateImageRequest {
        token_ids: vec![1; 78],
        ..image_request(4)
    };
    let err = collect_images(&svc, req).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("max_prompt_tokens"));
    assert!(engine.submitted().is_empty(), "must reject before submit");
}

#[tokio::test]
async fn generate_image_rejects_empty_prompt() {
    let svc = image_service(Arc::new(FakeImageEngine::new()), image_model_info());
    let req = GenerateImageRequest {
        token_ids: vec![],
        ..image_request(4)
    };
    let err = collect_images(&svc, req).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("token_ids"));
}

#[tokio::test]
async fn generate_image_rejects_out_of_vocab_token() {
    let svc = image_service(Arc::new(FakeImageEngine::new()), image_model_info()).with_limits(
        RequestLimits {
            vocab_size: 100,
            max_seq_len: 0,
        },
    );
    let req = GenerateImageRequest {
        token_ids: vec![1, 500],
        ..image_request(4)
    };
    let err = collect_images(&svc, req).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("out of range"));
}

/// `supports_image_generation` advertised without the bundle bounds is a
/// deployment bug: fail closed rather than guess at limits.
#[tokio::test]
async fn image_generation_advertised_without_bounds_fails_closed() {
    let svc = image_service(
        Arc::new(FakeImageEngine::new()),
        ModelInfo {
            supports_image_generation: true,
            diffusion: None,
            ..ModelInfo::default()
        },
    );
    let err = collect_images(&svc, image_request(4)).await.unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition);
    assert!(err.message().contains("diffusion bounds"));
}

/// A service advertising image generation over an engine with no
/// diffusion path (the rejecting trait default) is a wiring bug; the
/// typed engine error must surface as `FAILED_PRECONDITION`, not `UNKNOWN`.
#[tokio::test]
async fn engine_without_image_support_maps_to_failed_precondition() {
    let svc = InferenceServiceImpl::new(Arc::new(FakeEngine::new(vec![])), 128, image_model_info());
    let err = collect_images(&svc, image_request(4)).await.unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition);
    assert!(err.message().contains("diffusion"));
}

#[tokio::test]
async fn generate_image_done_without_stored_image_is_internal() {
    let engine = Arc::new(FakeImageEngine {
        skip_store: true,
        ..FakeImageEngine::new()
    });
    let svc = image_service(engine, image_model_info());
    let err = collect_images(&svc, image_request(2)).await.unwrap_err();
    assert_eq!(err.code(), Code::Internal);
    assert!(err.message().contains("no image was stored"));
}

/// A client that disconnects while the request is still denoising (here:
/// parked before the first step) must cancel the engine-side request, so
/// the seat frees instead of denoising for a dead stream.
#[tokio::test]
async fn generate_image_disconnect_triggers_cancel() {
    let engine = Arc::new(FakeImageEngine {
        silent: true,
        ..FakeImageEngine::new()
    });
    let svc = image_service(engine.clone(), image_model_info());
    let resp = svc
        .generate_image(Request::new(image_request(4)))
        .await
        .expect("should not fail");
    // Drop the response stream before any message arrives.
    drop(resp);
    for _ in 0..100 {
        if engine.was_cancelled() {
            break;
        }
        tokio::time::sleep(tokio::time::Duration::from_millis(5)).await;
    }
    assert!(
        engine.was_cancelled(),
        "cancel should have been called on disconnect"
    );
}

/// The mid-stream mirror of the disconnect test above (`generate()`
/// carries both): a client that drops AFTER progress has streamed must
/// still
/// cancel — and when the engine's in-flight step then finishes the image
/// anyway, the deferred finalizer discards it, so a dead client's image
/// follows its response stream instead of lingering for the store's
/// capacity backstop.
#[tokio::test]
async fn generate_image_mid_stream_disconnect_cancels_and_discards() {
    let engine = Arc::new(FakeImageEngine {
        park_after: Some(2),
        ..FakeImageEngine::new()
    });
    let svc = image_service(engine.clone(), image_model_info());
    let resp = svc
        .generate_image(Request::new(image_request(4)))
        .await
        .expect("should not fail");
    let mut stream = resp.into_inner();
    for expected in 1..=2u32 {
        let msg = stream
            .next()
            .await
            .expect("progress arrives")
            .expect("no error mid-stream");
        match msg.msg {
            Some(generate_image_response::Msg::Progress(p)) => {
                assert_eq!(p.steps_completed, expected);
            }
            other => panic!("expected progress, got {other:?}"),
        }
    }
    drop(stream);
    for _ in 0..100 {
        if engine.was_cancelled() {
            break;
        }
        tokio::time::sleep(tokio::time::Duration::from_millis(5)).await;
    }
    assert!(engine.was_cancelled(), "mid-stream disconnect must cancel");

    // Engine side: the controlled forward after cancel completes the
    // request and stores its image; the service's deferred finalizer
    // must take and discard it once the stream drains.
    *engine.image.lock().unwrap() = Some(engine_core::GeneratedImage {
        rgb8: vec![0xCD; 12],
        width: 2,
        height: 2,
        seed: 9,
    });
    let last = engine
        .last_stream
        .lock()
        .unwrap()
        .clone()
        .expect("an image was submitted");
    last.mark_done();
    for _ in 0..100 {
        if engine.image.lock().unwrap().is_none() {
            break;
        }
        tokio::time::sleep(tokio::time::Duration::from_millis(5)).await;
    }
    assert!(
        engine.image.lock().unwrap().is_none(),
        "the disconnected client's finished image must be discarded",
    );
}

/// The reverse of the image capability guard: a text Generate against an
/// image replica must fail loud, never reach the denoise executor.
#[tokio::test]
async fn generate_rejected_on_image_replica() {
    let svc = image_service(Arc::new(FakeImageEngine::new()), image_model_info());
    let req = GenerateRequest {
        token_ids: vec![1, 2, 3],
        max_new_tokens: 4,
        ignore_eos: false,
        ..Default::default()
    };
    let err = svc.generate(Request::new(req)).await.unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition);
    assert!(err.message().contains("diffusion generation"));
}

/// The same guard covers an audio-video replica, whose advertised
/// capabilities name no image generation -- and, on a bundle whose video
/// decode is still a placeholder, no audio-video bounds either. Text
/// admission keyed on those capabilities alone would let a `Generate` through
/// to the audio-video executor, which panics on a sequence with no diffusion job.
#[tokio::test]
async fn generate_rejected_on_audio_video_replica() {
    let engine = Arc::new(FakeAudioVideoEngine::without_av(None));
    let svc = audio_video_service(&engine);
    let req = GenerateRequest {
        token_ids: vec![1, 2, 3],
        max_new_tokens: 1,
        ignore_eos: false,
        ..Default::default()
    };
    let err = svc.generate(Request::new(req)).await.unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition);
    assert!(err.message().contains("diffusion generation"));
    assert!(
        engine.submitted().is_empty(),
        "no denoise job may be scheduled for a text request",
    );
}

#[tokio::test]
async fn get_model_info_reports_image_generation_when_configured() {
    let svc = image_service(
        Arc::new(FakeImageEngine::new()),
        ModelInfo {
            model_id: "flux2-klein".to_string(),
            served_model_name: "flux2-klein".to_string(),
            ..image_model_info()
        },
    );
    let resp = svc
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .expect("get_model_info should succeed")
        .into_inner();
    assert!(resp.supports_image_generation);
    assert!(!resp.supports_grammar);
    assert!(!resp.supports_multimodal);
}

#[tokio::test]
async fn reset_prefix_cache_refuses_a_cacheless_engine() {
    let svc =
        InferenceServiceImpl::new(Arc::new(FakeEngine::new(vec![])), 128, ModelInfo::default());
    let err = svc
        .reset_prefix_cache(Request::new(ResetPrefixCacheRequest {}))
        .await
        .expect_err("FakeEngine has no prefix cache");
    assert_eq!(err.code(), Code::FailedPrecondition);
}

struct ResettableEngine(usize);

impl EngineHandle for ResettableEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        stream.mark_done();
        Ok(stream)
    }

    fn cancel(&self, _: RequestId) {}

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
        let (reply, dropped) = tokio::sync::oneshot::channel();
        let _ = reply.send(self.0);
        Some(dropped)
    }
}

/// Zero dropped is a normal answer, not an error.
#[tokio::test]
async fn reset_prefix_cache_reports_what_it_dropped() {
    for dropped in [0_usize, 37] {
        let svc = InferenceServiceImpl::new(
            Arc::new(ResettableEngine(dropped)),
            128,
            ModelInfo::default(),
        );
        let resp = svc
            .reset_prefix_cache(Request::new(ResetPrefixCacheRequest {}))
            .await
            .expect("a cache-bearing engine resets")
            .into_inner();
        assert_eq!(resp.pages_dropped, dropped as u64);
    }
}

/// Engine fake whose loop stops before it answers a reset.
struct StoppingEngine;

impl EngineHandle for StoppingEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        Err(EngineError::EngineLoopStopped)
    }

    fn cancel(&self, _: RequestId) {}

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
        Some(tokio::sync::oneshot::channel().1)
    }
}

#[tokio::test]
async fn reset_prefix_cache_is_unavailable_when_the_loop_stops_first() {
    let svc = InferenceServiceImpl::new(Arc::new(StoppingEngine), 128, ModelInfo::default());
    let status = svc
        .reset_prefix_cache(Request::new(ResetPrefixCacheRequest {}))
        .await
        .expect_err("an unanswered reset must not report zero dropped");
    assert_eq!(status.code(), tonic::Code::Unavailable);
}

/// Engine fake whose driving loop is gone.
struct DeadLoopEngine;

impl EngineHandle for DeadLoopEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        Err(EngineError::EngineLoopStopped)
    }

    fn cancel(&self, _: RequestId) {}

    fn vocab_size(&self) -> usize {
        0
    }

    fn max_seq_len(&self) -> usize {
        0
    }

    fn is_serving(&self) -> bool {
        false
    }

    fn reset_prefix_cache(&self) -> Option<tokio::sync::oneshot::Receiver<usize>> {
        None
    }
}

/// A supervisor polling `GetModelInfo` must not be told a dead engine is fine.
#[tokio::test]
async fn get_model_info_is_unavailable_once_the_loop_is_gone() {
    let info = ModelInfo {
        model_id: "google/gemma-4-31B".to_string(),
        served_model_name: "google/gemma-4-31B".to_string(),
        vocab_fingerprint: vec![1, 2, 3, 4],
        supports_grammar: true,
        supports_multimodal: false,
        supports_image_generation: false,
        diffusion: None,
        vision_config: None,
        supports_label_scoring: false,
        watermark_profile: None,
    };
    let svc = InferenceServiceImpl::new(Arc::new(DeadLoopEngine), 128, info);
    let status = svc
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .expect_err("a dead engine must not report ready");
    assert_eq!(status.code(), tonic::Code::Unavailable);
}

/// `UNAVAILABLE` outranks the `UNIMPLEMENTED` its absent cache would earn.
#[tokio::test]
async fn reset_prefix_cache_is_unavailable_once_the_loop_is_gone() {
    let svc = InferenceServiceImpl::new(Arc::new(DeadLoopEngine), 128, ModelInfo::default());
    let status = svc
        .reset_prefix_cache(Request::new(ResetPrefixCacheRequest {}))
        .await
        .expect_err("a dead engine must not report a reset");
    assert_eq!(status.code(), tonic::Code::Unavailable);
}

/// `GetModelInfo` reports the client-facing `served_model_name`, not the
/// real `model_id` (which stays internal to telemetry).
#[tokio::test]
async fn get_model_info_reports_served_name() {
    let info = ModelInfo {
        model_id: "google/gemma-4-31B".to_string(),
        served_model_name: "public/obfuscated-name".to_string(),
        vocab_fingerprint: vec![9, 9],
        supports_grammar: true,
        supports_multimodal: false,
        supports_image_generation: false,
        diffusion: None,
        vision_config: None,
        supports_label_scoring: false,
        watermark_profile: None,
    };
    let svc = InferenceServiceImpl::new(Arc::new(FakeEngine::new(vec![])), 128, info);
    let resp = svc
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .expect("get_model_info should succeed")
        .into_inner();
    assert_eq!(resp.model_id, "public/obfuscated-name");
}

// ---- Media path -------------------------------------------------------

/// Gemma-4 vision ids, shared by the media-path tests.
fn gemma4_tokens() -> engine_core::MultimodalTokens {
    engine_core::test_models::GEMMA4_MULTIMODAL_TOKENS
}

/// A gemma4 media preprocessor that prepares every image as a square one:
/// 256 rows on a 16x16 merged grid.
fn gemma4_media() -> crate::media::MediaPreprocessor {
    let fixed = engine_core::media_ingest::test_support::FixedPreprocessor::new(256, (16, 16));
    crate::media::MediaPreprocessor::new(
        multimodal::profile("gemma4").unwrap(),
        gemma4_tokens(),
        Arc::new(fixed),
        None,
    )
}

/// Service wired for multimodal: capability flag on + gemma4 media
/// preprocessor attached.
fn multimodal_service(engine: Arc<dyn EngineHandle>) -> InferenceServiceImpl {
    InferenceServiceImpl::new(
        engine,
        128,
        ModelInfo {
            supports_multimodal: true,
            ..ModelInfo::default()
        },
    )
    .with_media_preprocessor(Arc::new(gemma4_media()))
}

/// A replica reports pulling only when its media preprocessor pulls, so a
/// router can skip asking encoders for one that never reads them.
#[tokio::test]
async fn get_model_info_reports_whether_media_is_pulled() {
    let pulls = |svc: InferenceServiceImpl| async move {
        svc.get_model_info(Request::new(GetModelInfoRequest {}))
            .await
            .expect("get_model_info should succeed")
            .into_inner()
            .encoder_pulls()
    };
    let text =
        InferenceServiceImpl::new(Arc::new(FakeEngine::new(vec![])), 128, ModelInfo::default());
    assert_eq!(pulls(text).await, engine_proto::EncoderPulls::None);
    let local = multimodal_service(Arc::new(FakeEngine::new(vec![])));
    assert_eq!(pulls(local).await, engine_proto::EncoderPulls::None);
    let pulling = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(vec![])),
        128,
        ModelInfo {
            supports_multimodal: true,
            ..ModelInfo::default()
        },
    )
    .with_media_preprocessor(Arc::new(gemma4_media().with_encoder_pulls(
        8,
        Duration::from_secs(1),
        [0; 32],
        1,
        1,
        0,
    )));
    assert_eq!(pulls(pulling).await, engine_proto::EncoderPulls::Preferred);
}

/// An encoder-only replica reports so, with the digest a router pairs it
/// with encoders by.
#[tokio::test]
async fn get_model_info_reports_an_encoder_only_replica_and_its_digest() {
    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(vec![])),
        128,
        ModelInfo {
            supports_multimodal: true,
            ..ModelInfo::default()
        },
    )
    .with_media_preprocessor(Arc::new(
        gemma4_media()
            .with_encoder_pulls(8, Duration::from_secs(1), [7; 32], 1, 1, 0)
            .with_pull_mode(crate::media::PullMode::Required),
    ));
    let info = svc
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.encoder_pulls(), engine_proto::EncoderPulls::Required);
    assert_eq!(info.vision_compat_digest, [7; 32]);
    assert!(info.accepts_pulled_images);
    let text =
        InferenceServiceImpl::new(Arc::new(FakeEngine::new(vec![])), 128, ModelInfo::default());
    let info = text
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .unwrap()
        .into_inner();
    assert!(info.vision_compat_digest.is_empty());
    assert!(!info.accepts_pulled_images);
}

/// A replica that pulls takes images without their bytes, refusing those
/// it cannot pull rather than encoding them; one that never pulls does not.
#[tokio::test]
async fn a_preferred_replica_accepts_pulled_images() {
    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(vec![])),
        128,
        ModelInfo {
            supports_multimodal: true,
            ..ModelInfo::default()
        },
    )
    .with_media_preprocessor(Arc::new(gemma4_media().with_encoder_pulls(
        8,
        Duration::from_secs(1),
        [7; 32],
        1,
        1,
        0,
    )));
    let info = svc
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.encoder_pulls(), engine_proto::EncoderPulls::Preferred);
    assert!(info.accepts_pulled_images);
    let local = multimodal_service(Arc::new(FakeEngine::new(vec![])))
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(local.encoder_pulls(), engine_proto::EncoderPulls::None);
    assert!(!local.accepts_pulled_images);
}

/// An engine that pulls every image takes one without its bytes when it
/// names an encoder and its dimensions; anything else without a payload
/// is refused at the boundary.
#[test]
fn only_a_pulling_engine_takes_a_bare_image_and_only_a_pullable_one() {
    let bare = || {
        let mut item = png_media_item(256);
        item.payload = None;
        item.encoder_endpoint = "10.0.0.1:9000".into();
        item
    };
    let inputs = media_inputs_from_proto(vec![bare()], MediaCountCaps::DEFAULT, true).unwrap();
    assert!(inputs[0].is_pulled_only());
    assert_eq!(inputs[0].dimensions, Some((64, 64)));
    assert_eq!(inputs[0].content_key, bare().content_key);
    // An item that keeps its payload is read from it.
    let with_bytes =
        media_inputs_from_proto(vec![png_media_item(256)], MediaCountCaps::DEFAULT, true).unwrap();
    assert!(!with_bytes[0].is_pulled_only());
    assert_eq!(with_bytes[0].dimensions, None);

    let no_endpoint = engine_proto::MediaItem {
        encoder_endpoint: String::new(),
        ..bare()
    };
    let no_width = engine_proto::MediaItem { width: 0, ..bare() };
    let no_height = engine_proto::MediaItem {
        height: 0,
        ..bare()
    };
    let video = engine_proto::MediaItem {
        modality: engine_proto::MediaModality::Video as i32,
        ..bare()
    };
    let video_inputs = media_inputs_from_proto(vec![video], MediaCountCaps::DEFAULT, true).unwrap();
    assert!(video_inputs[0].is_pulled_only());
    for (item, pulls_bare) in [
        (bare(), false),
        (no_endpoint, true),
        (no_width, true),
        (no_height, true),
    ] {
        let status =
            media_inputs_from_proto(vec![item], MediaCountCaps::DEFAULT, pulls_bare).unwrap_err();
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(status.message().contains("missing payload"), "{status:?}");
    }
}

/// A wire item carrying a well-behaved router's `content_key` — computed
/// from the payload bytes, as ingest verifies.
fn encoder_at(endpoint: &str, handle: Option<Vec<u8>>) -> EncoderSource {
    EncoderSource {
        endpoint: endpoint.to_owned(),
        handle,
    }
}

#[test]
fn encoder_endpoints_are_read_per_item_and_ignored_on_video() {
    let mut image = png_media_item(256);
    image.encoder_endpoint = "10.0.0.1:9000".into();
    let plain = png_media_item(256);
    assert_eq!(
        encoder_sources(&[image.clone(), plain.clone()]),
        vec![Some(encoder_at("10.0.0.1:9000", None)), None]
    );
    assert!(encoder_sources(&[plain]).is_empty());
    let mut video = image;
    video.modality = engine_proto::MediaModality::Video as i32;
    assert_eq!(encoder_sources(&[video.clone()]), vec![None]);
    video.payload = None;
    video.encoder_handle = vec![5];
    assert_eq!(
        encoder_sources(&[video]),
        vec![Some(encoder_at("10.0.0.1:9000", None))]
    );
}

#[test]
fn encoder_handles_ride_only_images_beside_an_endpoint() {
    let mut handled = png_media_item(256);
    handled.encoder_endpoint = "10.0.0.1:9000".into();
    handled.encoder_handle = vec![1, 2, 3];
    let mut bare = png_media_item(256);
    bare.encoder_handle = vec![4];
    let plain = png_media_item(256);
    let mut video = handled.clone();
    video.modality = engine_proto::MediaModality::Video as i32;
    video.payload = None;
    assert_eq!(
        encoder_sources(&[handled, bare, plain.clone(), video]),
        vec![
            Some(encoder_at("10.0.0.1:9000", Some(vec![1, 2, 3]))),
            None,
            None,
            Some(encoder_at("10.0.0.1:9000", None)),
        ]
    );
    assert!(encoder_sources(&[plain]).is_empty());
}

fn png_media_item(token_count: u32) -> engine_proto::MediaItem {
    let img = image::RgbImage::from_pixel(64, 64, image::Rgb([1, 2, 3]));
    let mut buf = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut buf, image::ImageFormat::Png)
        .unwrap();
    let bytes = buf.into_inner();
    let content_key = multimodal::content_key(&bytes, 0);
    engine_proto::MediaItem {
        modality: engine_proto::MediaModality::Image as i32,
        payload: Some(engine_proto::media_item::Payload::Data(bytes)),
        token_count,
        content_key,
        frame_count: 1,
        layout_hint: None,
        encoder_endpoint: String::new(),
        encoder_handle: Vec::new(),
        encoder_parts: Vec::new(),
        width: 64,
        height: 64,
    }
}

/// `prefix ++ boi ++ soft*n ++ eoi`, the prompt shape the router splices.
/// Any square image maps to gemma4's 256 soft tokens.
fn prompt_with_run(n: usize) -> Vec<i64> {
    let t = gemma4_tokens();
    let mut prompt = vec![2, 42, t.image.begin_token_id.unwrap()];
    prompt.extend(std::iter::repeat_n(t.image.soft_token_id, n));
    prompt.push(t.image.end_token_id.unwrap());
    prompt
}

fn media_request(token_ids: Vec<i64>, media: Vec<engine_proto::MediaItem>) -> GenerateRequest {
    GenerateRequest {
        token_ids,
        max_new_tokens: 4,
        ignore_eos: false,
        structured_output: None,
        media,
        ..Default::default()
    }
}

/// A hint past the accepted size is dropped and the request is still
/// served. The transport accepts up to `MAX_GRPC_MESSAGE_BYTES` (576 MiB)
/// and the engine retains whatever it is handed for the request's whole
/// life, so length is the one property it can check on bytes it must not
/// interpret. Dropping is free: an absent hint is the same cache miss a
/// malformed one already costs.
#[tokio::test]
async fn an_oversized_cache_hint_is_dropped_and_the_request_still_served() {
    let spy = Arc::new(HintSpyEngine::new());
    let seen = Arc::clone(&spy.seen);
    let svc = InferenceServiceImpl::new(spy, 128, ModelInfo::default());

    let responses = collect(
        &svc,
        GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 1,
            dkv_cache_hint: vec![b'x'; MAX_CACHE_HINT_BYTES + 1],
            ..Default::default()
        },
    )
    .await
    .expect("an oversized hint must not fail the request");

    assert!(responses.last().unwrap().done);
    assert!(
        seen.lock().unwrap().is_empty(),
        "an oversized hint must not reach the engine"
    );
}

/// The bound is inclusive: a hint of exactly the limit is carried, so the
/// constant reads as the largest accepted size rather than one below it.
#[tokio::test]
async fn a_cache_hint_at_exactly_the_limit_is_carried() {
    let spy = Arc::new(HintSpyEngine::new());
    let seen = Arc::clone(&spy.seen);
    let svc = InferenceServiceImpl::new(spy, 128, ModelInfo::default());

    collect(
        &svc,
        GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 1,
            dkv_cache_hint: vec![b'x'; MAX_CACHE_HINT_BYTES],
            ..Default::default()
        },
    )
    .await
    .expect("a hint at the limit succeeds");

    assert_eq!(
        seen.lock().unwrap().len(),
        1,
        "a hint at exactly the limit must still be carried"
    );
}

/// A hinted request that ALSO carries media keeps its hint. A vision
/// request is exactly the long-prompt shape a cache hint is worth the most
/// on.
#[tokio::test]
async fn a_cache_hint_survives_the_media_submit_path() {
    let hint = br#"{"version":2,"instances":[],"groups":[]}"#.to_vec();
    let spy = Arc::new(HintSpyEngine::new());
    let seen = Arc::clone(&spy.seen);
    let svc = multimodal_service(spy);

    let mut req = media_request(prompt_with_run(256), vec![png_media_item(256)]);
    req.dkv_cache_hint = hint.clone();
    collect(&svc, req)
        .await
        .expect("a hinted media request succeeds");

    assert_eq!(
        seen.lock().unwrap().as_slice(),
        [Some(Arc::<[u8]>::from(hint))],
        "a media request must forward the hint too"
    );
}

#[tokio::test]
async fn media_flows_through_preprocessor_to_submit() {
    let spy = Arc::new(MediaSpyEngine::new());
    let seen = Arc::clone(&spy.seen);
    let svc = multimodal_service(spy);
    let item = png_media_item(256);
    let key = item.content_key;
    let req = media_request(prompt_with_run(256), vec![item]);
    collect(&svc, req).await.expect("media request succeeds");

    let media = seen
        .lock()
        .unwrap()
        .clone()
        .expect("media reached the engine");
    assert_eq!(media.content_keys.as_slice(), &[key]);
    assert_eq!(media.images.len(), 1);
    assert_eq!(media.images[0].content_key, key);
    assert_eq!(media.images[0].num_tokens, 256);
    // The run starts right after `[2, 42, boi]`.
    assert_eq!(media.images[0].image_token_indices[0], 3);
}

#[tokio::test]
async fn media_url_payload_is_unimplemented() {
    let svc = multimodal_service(Arc::new(MediaSpyEngine::new()));
    let mut item = png_media_item(256);
    item.payload = Some(engine_proto::media_item::Payload::Url(
        "https://example.com/a.png".into(),
    ));
    let err = collect(&svc, media_request(prompt_with_run(256), vec![item]))
        .await
        .unwrap_err();
    assert_eq!(err.code(), Code::Unimplemented);
    assert!(err.message().contains("url"));
}

/// The engine enforces its own item cap so it
/// never pays decode cost for a request it would refuse; without it, the
/// only per-request bound is the 576 MiB message cap, which admits
/// thousands of small items.
#[tokio::test]
async fn media_item_count_over_cap_is_invalid() {
    // gemma4 declares no count caps, so it keeps the default 16.
    let svc = multimodal_service(Arc::new(MediaSpyEngine::new()));
    let items: Vec<_> = (0..17).map(|_| png_media_item(256)).collect();
    let err = collect(&svc, media_request(prompt_with_run(256), items))
        .await
        .unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert_eq!(
        err.message(),
        "request carries 17 media items; at most 16 are accepted per request"
    );
    assert!(
        !err.message().contains(MAX_MEDIA_ITEMS_ENV),
        "the deployment knob stays out of the client's message: {}",
        err.message()
    );
}

fn video_item() -> engine_proto::MediaItem {
    engine_proto::MediaItem {
        modality: engine_proto::MediaModality::Video as i32,
        ..png_media_item(16)
    }
}

/// Images and videos are counted apart, each against its own cap, before
/// any item is converted: M3 takes 200 images and 20 videos, and a model
/// that declares no caps takes 16 items of either kind together.
#[test]
fn media_counts_are_checked_per_kind_against_the_models_caps() {
    let m3 = multimodal::profile("minimax-m3")
        .unwrap()
        .media_count_caps();
    let items = |images: usize, videos: usize| {
        let mut items: Vec<_> = (0..images).map(|_| png_media_item(16)).collect();
        items.extend((0..videos).map(|_| video_item()));
        items
    };
    let refused = |images, videos, caps| {
        media_inputs_from_proto(items(images, videos), caps, false)
            .unwrap_err()
            .message()
            .to_owned()
    };
    assert_eq!(
        media_inputs_from_proto(items(200, 20), m3, false)
            .unwrap()
            .len(),
        220
    );
    assert_eq!(
        refused(201, 0, m3),
        "request carries 201 images; at most 200 are accepted per request"
    );
    assert_eq!(
        refused(0, 21, m3),
        "request carries 21 videos; at most 20 are accepted per request"
    );
    assert_eq!(
        refused(201, 21, m3),
        "request carries 201 images; at most 200 are accepted per request"
    );
    let default = MediaCountCaps::DEFAULT;
    assert_eq!(
        media_inputs_from_proto(items(16, 0), default, false)
            .unwrap()
            .len(),
        16
    );
    assert_eq!(
        media_inputs_from_proto(items(0, 16), default, false)
            .unwrap()
            .len(),
        16
    );
    assert_eq!(
        refused(10, 7, default),
        "request carries 17 media items; at most 16 are accepted per request"
    );
    // The override replaces the model's caps with one cap on the sum.
    assert_eq!(
        refused(3, 2, MediaCountCaps::uniform(4)),
        "request carries 5 media items; at most 4 are accepted per request"
    );
}

/// 200 M3 images, each with its placeholder run, pass the count gate and
/// preprocessing and reach the engine's media submit.
#[tokio::test]
async fn m3_takes_200_images_through_ingest() {
    let profile = multimodal::profile("minimax-m3").unwrap();
    let layout = profile.image_layout(56, 56, None).unwrap();
    let rows = layout.token_count;
    let fixed = engine_core::media_ingest::test_support::FixedPreprocessor::new(
        rows as usize,
        (layout.grid_h / 2, layout.grid_w / 2),
    );
    let tokens = engine_core::test_models::MINIMAX_M3_MULTIMODAL_TOKENS;
    let media = crate::media::MediaPreprocessor::new(profile, tokens, Arc::new(fixed), None);
    let spy = Arc::new(MediaSpyEngine::new());
    let seen = Arc::clone(&spy.seen);
    let svc = InferenceServiceImpl::new(
        spy,
        128,
        ModelInfo {
            supports_multimodal: true,
            ..ModelInfo::default()
        },
    )
    .with_media_preprocessor(Arc::new(media));

    let tier = LayoutHint::NONE.content_key_tier(multimodal::minimax_m3::MediaKind::Image);
    let mut prompt = vec![2];
    let items: Vec<_> = (0..200u32)
        .map(|i| {
            let px = u8::try_from(i).unwrap();
            let img = image::RgbImage::from_pixel(56, 56, image::Rgb([px, 7, 9]));
            let mut buf = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgb8(img)
                .write_to(&mut buf, image::ImageFormat::Png)
                .unwrap();
            let bytes = buf.into_inner();
            prompt.push(tokens.image.begin_token_id.unwrap());
            prompt.extend(std::iter::repeat_n(
                tokens.image.soft_token_id,
                rows as usize,
            ));
            prompt.extend([tokens.image.end_token_id.unwrap(), 3]);
            engine_proto::MediaItem {
                content_key: multimodal::content_key(&bytes, tier),
                payload: Some(engine_proto::media_item::Payload::Data(bytes)),
                token_count: rows,
                ..png_media_item(rows)
            }
        })
        .collect();
    collect(&svc, media_request(prompt, items))
        .await
        .expect("200 images are within M3's cap");
    let media = seen
        .lock()
        .unwrap()
        .clone()
        .expect("media reached the engine");
    assert_eq!(media.images.len(), 200);
}

/// The cap override takes only a positive integer, so a typo or a zero
/// falls back to the default rather than disabling the bound.
#[test]
fn the_media_item_cap_override_takes_only_a_positive_integer() {
    assert_eq!(parse_max_media_items("64"), Some(64));
    assert_eq!(parse_max_media_items(" 128 "), Some(128));
    for bad in ["0", "-1", "", "sixteen", "1e3", "32.5"] {
        assert_eq!(parse_max_media_items(bad), None, "{bad:?}");
    }
}

#[tokio::test]
async fn media_unspecified_and_unknown_modalities_are_invalid() {
    for modality in [engine_proto::MediaModality::Unspecified as i32, 999] {
        let svc = multimodal_service(Arc::new(MediaSpyEngine::new()));
        let mut item = png_media_item(256);
        item.modality = modality;
        let err = collect(&svc, media_request(prompt_with_run(256), vec![item]))
            .await
            .unwrap_err();
        assert_eq!(err.code(), Code::InvalidArgument, "modality {modality}");
        assert!(err.message().contains("modality"), "{}", err.message());
    }
}

/// The SERVICE accepts video items — their bytes reach the ingest layer
/// (and its demuxer) — and the gating lives there: this service binds no
/// video preprocessor, so ingest rejects the request. Auditors of the
/// video attack surface must not conclude from the modality check above
/// that video bytes never reach ingest.
#[tokio::test]
async fn media_video_is_accepted_by_the_service_and_gated_by_ingest() {
    let svc = multimodal_service(Arc::new(MediaSpyEngine::new()));
    let mut item = png_media_item(256);
    item.modality = engine_proto::MediaModality::Video as i32;
    let err = collect(&svc, media_request(prompt_with_run(256), vec![item]))
        .await
        .unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("invalid media"), "{}", err.message());
}

/// gemma4 takes no layout hint, so a hinted item is refused at the
/// service boundary like any other invalid media, before submit.
#[tokio::test]
async fn a_layout_hint_for_a_family_without_hints_is_invalid_argument() {
    let spy = Arc::new(MediaSpyEngine::new());
    let seen = Arc::clone(&spy.seen);
    let svc = multimodal_service(spy);
    let mut item = png_media_item(256);
    item.layout_hint = Some(engine_proto::LayoutHint {
        max_long_side: Some(672),
        fps: None,
    });
    let err = collect(&svc, media_request(prompt_with_run(256), vec![item]))
        .await
        .unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(
        err.message().contains("takes no layout_hint"),
        "{}",
        err.message()
    );
    assert!(seen.lock().unwrap().is_none());
}

#[tokio::test]
async fn invalid_media_maps_to_invalid_argument_with_message() {
    // Declared token_count 9 disagrees with the computed 256.
    let spy = Arc::new(MediaSpyEngine::new());
    let seen = Arc::clone(&spy.seen);
    let svc = multimodal_service(spy);
    let err = collect(
        &svc,
        media_request(prompt_with_run(256), vec![png_media_item(9)]),
    )
    .await
    .unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    // The orchestrator reads the item index from this prefix to name the
    // client's field (`orchestrator_engine::media::engine_media_param`).
    assert!(
        err.message().starts_with("invalid media: media item 0: "),
        "{}",
        err.message()
    );
    assert!(err.message().contains("token_count 9"), "{}", err.message());
    assert!(
        seen.lock().unwrap().is_none(),
        "invalid media must never reach submit"
    );
}

/// A preprocessing graph that fails is the server's fault: the request
/// fails as `INTERNAL`, not as the client's invalid media.
#[tokio::test]
async fn a_failed_preprocessing_graph_maps_to_internal() {
    struct BrokenGraph;
    impl engine_core::ImageItemPreprocessor for BrokenGraph {
        fn prepare_image(
            &self,
            _bytes: &[u8],
            _hint: multimodal::minimax_m3::LayoutHint,
        ) -> Result<engine_core::media_ingest::PreparedImageItem, vision_preprocess::PreprocessError>
        {
            Err(vision_preprocess::PreprocessError::Internal(
                "the preprocessing graph failed".into(),
            ))
        }
    }
    let svc = InferenceServiceImpl::new(
        Arc::new(MediaSpyEngine::new()),
        128,
        ModelInfo {
            supports_multimodal: true,
            ..ModelInfo::default()
        },
    )
    .with_media_preprocessor(Arc::new(crate::media::MediaPreprocessor::new(
        multimodal::profile("gemma4").unwrap(),
        gemma4_tokens(),
        Arc::new(BrokenGraph),
        None,
    )));
    let err = collect(
        &svc,
        media_request(prompt_with_run(256), vec![png_media_item(256)]),
    )
    .await
    .unwrap_err();
    assert_eq!(err.code(), Code::Internal, "{}", err.message());
    assert!(
        err.message().contains("media preprocessing failed"),
        "{}",
        err.message()
    );
}

#[tokio::test]
async fn multimodal_advertised_without_preprocessor_fails_closed() {
    // supports_multimodal=true but no media preprocessor wired: a
    // deployment bug that must fail loud, not decode on the async runtime.
    let svc = InferenceServiceImpl::new(
        Arc::new(MediaSpyEngine::new()),
        128,
        ModelInfo {
            supports_multimodal: true,
            ..ModelInfo::default()
        },
    );
    let err = collect(
        &svc,
        media_request(prompt_with_run(256), vec![png_media_item(256)]),
    )
    .await
    .unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition);
    assert!(err.message().contains("no media preprocessor"));
}

/// A parameter the deployment cannot serve is the client's to change, so
/// it is `INVALID_ARGUMENT` with the engine's message; the engine's own
/// state stays `FAILED_PRECONDITION`. A sampled request to a sampler that
/// reads no sampling parameter is the same kind of refusal.
#[test]
fn request_caused_refusal_is_invalid_argument_and_engine_state_is_not() {
    let sampled = engine_error_to_status(&EngineError::SamplingUnsupported);
    assert_eq!(sampled.code(), Code::InvalidArgument);
    assert!(sampled.message().contains("temperature = 0"));

    let refused = EngineError::RequestNotSupported(
        "nonzero presence_penalty or frequency_penalty on the M3 speculative graph".into(),
    );
    let status = engine_error_to_status(&refused);
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(
        status.message(),
        "execution path does not support nonzero presence_penalty or frequency_penalty \
             on the M3 speculative graph"
    );

    let state = EngineError::FeatureNotSupported("reserved import".into());
    assert_eq!(
        engine_error_to_status(&state).code(),
        Code::FailedPrecondition
    );
}

#[tokio::test]
async fn engine_without_media_support_maps_to_failed_precondition() {
    // FakeEngine serves text only and rejects media: the typed
    // EngineError must surface as FAILED_PRECONDITION.
    let svc = multimodal_service(Arc::new(FakeEngine::new(vec![7])));
    let err = collect(
        &svc,
        media_request(prompt_with_run(256), vec![png_media_item(256)]),
    )
    .await
    .unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition);
    assert!(err.message().contains("cannot attach media"));
}

#[tokio::test]
async fn text_only_request_carries_no_media() {
    // A media-capable service must submit a text-only request with no
    // media (MediaSpyEngine records only non-empty media).
    let spy = Arc::new(MediaSpyEngine::new());
    let seen = Arc::clone(&spy.seen);
    let svc = multimodal_service(spy);
    let responses = collect(&svc, media_request(vec![1, 2, 3], vec![]))
        .await
        .expect("text-only request succeeds");
    assert!(responses.last().unwrap().done);
    assert!(seen.lock().unwrap().is_none());
}

#[tokio::test]
async fn get_model_info_without_grammar_support() {
    let info = ModelInfo {
        model_id: "google/gemma-4-31B".to_string(),
        served_model_name: "google/gemma-4-31B".to_string(),
        vocab_fingerprint: Vec::new(),
        supports_grammar: false,
        supports_multimodal: false,
        supports_image_generation: false,
        diffusion: None,
        vision_config: None,
        supports_label_scoring: false,
        watermark_profile: None,
    };
    let svc = InferenceServiceImpl::new(Arc::new(FakeEngine::new(vec![])), 128, info);
    let resp = svc
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .expect("get_model_info should succeed")
        .into_inner();
    assert!(resp.vocab_fingerprint.is_empty());
    assert!(!resp.supports_grammar);
}

/// Stands in for an engine with a disaggregation role: it records what each
/// disaggregated submit asked for, streams `tokens`, and, like the
/// scheduler, publishes the export's outcome before the stream completes.
/// Per disaggregated submit: `(max_new_tokens, has grammar, temperature, role)`.
type SeenDisagg = Arc<std::sync::Mutex<Vec<(usize, bool, Option<f32>, Option<f32>, &'static str)>>>;

struct DisaggSpyEngine {
    capabilities: Option<engine_core::disagg::DisaggCapabilities>,
    export_outcome: Option<Result<Arc<[u8]>, KvTransferError>>,
    imported: Option<usize>,
    unused_grant: bool,
    retired: std::sync::Mutex<Vec<Vec<u8>>>,
    reserved_budgets: std::sync::Mutex<Vec<usize>>,
    reserved_grammars: std::sync::Mutex<Vec<Option<String>>>,
    tokens: Vec<i64>,
    seen: SeenDisagg,
    media: std::sync::Mutex<Option<PreparedMedia>>,
    released: Arc<std::sync::Mutex<Vec<Vec<u8>>>>,
    tracker: Arc<std::sync::Mutex<Option<Arc<RequestTracker>>>>,
    capacity: Option<CapacitySnapshot>,
}

impl DisaggSpyEngine {
    fn new(kv_export: bool, kv_import: bool) -> Self {
        Self {
            capabilities: Some(engine_core::disagg::DisaggCapabilities {
                kv_export,
                kv_import,
                schema_version: 1,
                transport: "loopback".into(),
                compat_digest: vec![7; 32],
                tp_degree: 2,
                page_size: 128,
                media: true,
                ..engine_core::disagg::DisaggCapabilities::default()
            }),
            export_outcome: Some(Ok(Arc::from(&b"handle"[..]))),
            imported: None,
            unused_grant: false,
            retired: std::sync::Mutex::default(),
            reserved_budgets: std::sync::Mutex::default(),
            reserved_grammars: std::sync::Mutex::default(),
            tokens: vec![41],
            seen: Arc::new(std::sync::Mutex::new(Vec::new())),
            media: std::sync::Mutex::new(None),
            released: Arc::new(std::sync::Mutex::new(Vec::new())),
            tracker: Arc::new(std::sync::Mutex::new(None)),
            capacity: None,
        }
    }
}

impl EngineHandle for DisaggSpyEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let SubmitKind::Text(TextSubmit {
            max_new_tokens,
            grammar,
            sampling,
            media,
            disaggregation: Some(disaggregation),
            ..
        }) = request.kind
        else {
            request.kind.text_only()?;
            return Ok(completed_stream_with_token());
        };
        let tracker = request.tracker;
        *self.media.lock().unwrap() = Some(media);
        sampling
            .resolve(&engine_core::SamplerConfig::default())
            .map_err(EngineError::InvalidSampling)?;
        let role = if disaggregation.export().is_some() {
            "export"
        } else {
            "import"
        };
        self.seen.lock().unwrap().push((
            max_new_tokens,
            grammar.is_some(),
            sampling.temperature,
            sampling.thinking_temperature,
            role,
        ));
        if let (Some(tracker), Some(imported)) = (&tracker, self.imported) {
            tracker.record_imported_prompt_tokens(imported);
        }
        self.tracker.lock().unwrap().clone_from(&tracker);
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        for &token in &self.tokens {
            stream.push_token(token).unwrap();
        }
        if let (Some(export), Some(outcome)) = (disaggregation.export(), &self.export_outcome) {
            export.publish(outcome.clone());
        }
        stream.mark_done();
        Ok(stream)
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

impl KvExportHandle for DisaggSpyEngine {
    fn release_kv_export(&self, release: ExportRelease<'_>) -> bool {
        let ExportRelease::Sent(handle) = release else {
            return false;
        };
        self.released.lock().unwrap().push(handle.to_vec());
        true
    }

    fn capacity_snapshot(&self) -> Option<CapacitySnapshot> {
        self.capacity
    }
}

impl KvImportHandle for DisaggSpyEngine {
    fn reserve_kv_import(
        &self,
        _tokens: Vec<i64>,
        max_new_tokens: usize,
        _lease: Duration,
        grammar: Option<String>,
    ) -> tokio::sync::oneshot::Receiver<Result<engine_core::disagg::ImportReservation, EngineError>>
    {
        self.reserved_budgets.lock().unwrap().push(max_new_tokens);
        let refused = grammar.as_deref() == Some("bad");
        self.reserved_grammars.lock().unwrap().push(grammar);
        let (reply, receiver) = tokio::sync::oneshot::channel();
        let _ = reply.send(if refused {
            Err(EngineError::InvalidGrammar(
                "grammar does not compile: unsupported schema keyword".into(),
            ))
        } else {
            Ok(engine_core::disagg::ImportReservation {
                token: vec![7; 24],
                expires_unix_ms: u64::MAX,
            })
        });
        receiver
    }

    fn decode_occupancy(&self) -> Option<DecodeOccupancy> {
        None
    }

    fn refuse_kv_import_for_seats(&self) -> Option<DecodeOccupancy> {
        None
    }

    fn release_kv_import(&self, _: Vec<u8>) {}

    fn retire_kv_import(&self, token: Vec<u8>) -> tokio::sync::oneshot::Receiver<bool> {
        self.retired.lock().unwrap().push(token);
        let (reply, receiver) = tokio::sync::oneshot::channel();
        let _ = reply.send(self.unused_grant);
        receiver
    }
}

/// A fake that serves the KV hand-off roles it advertises.
trait DisaggFake: EngineHandle + 'static {
    fn roles(self: &Arc<Self>) -> Option<DisaggRoles>;
}

impl DisaggFake for DisaggSpyEngine {
    fn roles(self: &Arc<Self>) -> Option<DisaggRoles> {
        let capabilities = self.capabilities.clone()?;
        Some(DisaggRoles::of(self, capabilities))
    }
}

/// `svc` serving the roles `fake` advertises.
fn serving_roles<E: DisaggFake>(svc: InferenceServiceImpl, fake: &Arc<E>) -> InferenceServiceImpl {
    match fake.roles() {
        Some(roles) => svc.with_disagg(roles),
        None => svc,
    }
}

/// A service over `fake`, serving the roles it advertises.
fn disagg_service<E: DisaggFake>(fake: Arc<E>, info: ModelInfo) -> InferenceServiceImpl {
    let roles = fake.roles();
    let svc = InferenceServiceImpl::new(fake, 128, info);
    match roles {
        Some(roles) => svc.with_disagg(roles),
        None => svc,
    }
}

fn export_request(lease_ms: u32) -> GenerateRequest {
    GenerateRequest {
        token_ids: vec![1, 2, 3],
        max_new_tokens: 64,
        temperature: Some(0.8),
        thinking_temperature: Some(0.6),
        structured_output: Some(StructuredOutput {
            grammar: r#"{"xgrammar":{"schema_version":1,"tag":{}}}"#.to_string(),
        }),
        disaggregation: Some(engine_proto::DisaggregationParams {
            role: Some(disaggregation_params::Role::KvExport(
                engine_proto::KvExport {
                    lease_ms,
                    reservation: Vec::new(),
                },
            )),
        }),
        ..Default::default()
    }
}

fn import_request(handle: Vec<u8>) -> GenerateRequest {
    GenerateRequest {
        token_ids: vec![1, 2, 3, 4],
        max_new_tokens: 8,
        disaggregation: Some(engine_proto::DisaggregationParams {
            role: Some(disaggregation_params::Role::KvImport(
                engine_proto::KvImport {
                    kv_handle: handle,
                    reservation: Vec::new(),
                },
            )),
        }),
        ..Default::default()
    }
}

/// Stands in for an engine that scores labels: it records each scoring
/// submit's candidates, streams one token the service must discard, and
/// publishes `outcome` before the stream completes, as the scheduler does.
struct ScoringEngine {
    outcome: Option<Result<Vec<f32>, LabelScoringError>>,
    seen: Arc<std::sync::Mutex<Vec<Vec<i64>>>>,
}

impl ScoringEngine {
    fn new(outcome: Option<Result<Vec<f32>, LabelScoringError>>) -> Self {
        Self {
            outcome,
            seen: Arc::default(),
        }
    }
}

impl EngineHandle for ScoringEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let SubmitKind::LabelScoring(scoring) = request.kind else {
            request.kind.text_only()?;
            return Ok(completed_stream_with_token());
        };
        self.seen.lock().unwrap().push(scoring.token_ids().to_vec());
        if let Some(outcome) = &self.outcome {
            scoring.publish(outcome.clone());
        }
        Ok(completed_stream_with_token())
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

/// A service over `engine`, advertising label scoring.
fn scoring_service(engine: Arc<ScoringEngine>, info: ModelInfo) -> InferenceServiceImpl {
    InferenceServiceImpl::new(
        engine,
        128,
        ModelInfo {
            supports_label_scoring: true,
            watermark_profile: None,
            ..info
        },
    )
}

fn scoring_request(token_ids: Vec<i64>) -> GenerateRequest {
    GenerateRequest {
        token_ids: vec![1, 2, 3],
        // A client budget the scoring step must not be cut short by.
        max_new_tokens: 64,
        score_labels: Some(engine_proto::ScoreLabels { token_ids }),
        ..Default::default()
    }
}

#[tokio::test]
async fn label_scores_ride_the_terminal_message_and_no_token_is_streamed() {
    let engine = ScoringEngine::new(Some(Ok(vec![-0.5, -2.0])));
    let seen = Arc::clone(&engine.seen);
    let svc = scoring_service(Arc::new(engine), ModelInfo::default());

    let responses = collect(&svc, scoring_request(vec![7, 9])).await.unwrap();

    assert_eq!(
        responses.len(),
        1,
        "no token message, only the terminal one"
    );
    let terminal = &responses[0];
    assert!(terminal.done);
    assert_eq!(terminal.token, 0);
    assert_eq!(terminal.finish_reason, FinishReason::Stop as i32);
    assert_eq!(
        terminal.label_scores.as_ref().unwrap().log_probs,
        [-0.5, -2.0]
    );
    assert!(terminal.cached_prompt_tokens.is_some());
    assert_eq!(*seen.lock().unwrap(), vec![vec![7, 9]]);
}

#[tokio::test]
async fn a_scoring_failure_ends_the_rpc_with_a_status() {
    for (outcome, code) in [
        (
            Some(Err(LabelScoringError::CandidateOutOfVocab(9))),
            Code::InvalidArgument,
        ),
        (Some(Err(LabelScoringError::UnusableLogits)), Code::Internal),
        // The executor never scored the row.
        (None, Code::Internal),
    ] {
        let svc = scoring_service(Arc::new(ScoringEngine::new(outcome)), ModelInfo::default());
        let err = collect(&svc, scoring_request(vec![7])).await.unwrap_err();
        assert_eq!(err.code(), code);
    }
}

#[tokio::test]
async fn invalid_score_labels_requests_are_refused_before_any_submit() {
    let with = |edit: fn(&mut GenerateRequest)| {
        let mut req = scoring_request(vec![1, 9]);
        edit(&mut req);
        req
    };
    let cases = [
        scoring_request(Vec::new()),
        scoring_request(vec![0; MAX_SCORE_LABELS + 1]),
        // The vocabulary below is 10 wide.
        scoring_request(vec![1, 10]),
        scoring_request(vec![-1]),
        with(|req| {
            req.structured_output = Some(StructuredOutput {
                grammar: r#"{"xgrammar":{"schema_version":1,"tag":{}}}"#.to_string(),
            });
        }),
        with(|req| req.media = vec![engine_proto::MediaItem::default()]),
        with(|req| req.disaggregation = import_request(b"handle".to_vec()).disaggregation),
    ];
    for req in cases {
        let engine = ScoringEngine::new(Some(Ok(vec![0.0])));
        let seen = Arc::clone(&engine.seen);
        let svc =
            scoring_service(Arc::new(engine), ModelInfo::default()).with_limits(RequestLimits {
                vocab_size: 10,
                max_seq_len: 0,
            });
        let err = collect(&svc, req.clone()).await.unwrap_err();
        assert_eq!(err.code(), Code::InvalidArgument, "{req:?}: {err}");
        assert!(seen.lock().unwrap().is_empty());
    }
}

/// A replica that does not score refuses the request instead of
/// streaming a generated token in place of scores, and a request without
/// `score_labels` is untouched by the capability.
#[tokio::test]
async fn label_scoring_follows_the_capability_and_leaves_other_requests_alone() {
    async fn advertises_scoring(svc: &InferenceServiceImpl) -> bool {
        let info = svc
            .get_model_info(Request::new(GetModelInfoRequest {}))
            .await
            .unwrap();
        info.into_inner().supports_label_scoring
    }

    let svc = make_service(vec![5]);
    assert!(!advertises_scoring(&svc).await);
    let err = collect(&svc, scoring_request(vec![7])).await.unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition);

    let engine = ScoringEngine::new(Some(Ok(vec![0.0])));
    let seen = Arc::clone(&engine.seen);
    let svc = scoring_service(Arc::new(engine), ModelInfo::default());
    assert!(advertises_scoring(&svc).await);
    let plain = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 1,
        ..Default::default()
    };
    let responses = collect(&svc, plain).await.unwrap();
    assert!(responses.iter().all(|r| r.label_scores.is_none()));
    assert_eq!(responses[0].token, 1, "the token streams as before");
    assert!(seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn pipeline_exports_require_a_decoder_reservation() {
    for schema in [2, 3] {
        for reservation in [Vec::new(), vec![7; 24]] {
            let mut spy = DisaggSpyEngine::new(true, false);
            spy.capabilities.as_mut().unwrap().schema_version = schema;
            let seen = Arc::clone(&spy.seen);
            let svc = disagg_service(Arc::new(spy), ModelInfo::default());
            let mut req = export_request(0);
            req.structured_output = None;
            let Some(disaggregation_params::Role::KvExport(export)) =
                req.disaggregation.as_mut().unwrap().role.as_mut()
            else {
                unreachable!();
            };
            export.reservation.clone_from(&reservation);
            let result = collect(&svc, req).await;
            if reservation.is_empty() {
                assert_eq!(result.unwrap_err().code(), Code::FailedPrecondition);
                assert!(seen.lock().unwrap().is_empty());
            } else {
                assert!(!result.unwrap().last().unwrap().kv_handle.is_empty());
                assert_eq!(seen.lock().unwrap().len(), 1);
            }
        }
    }
}

#[tokio::test]
async fn pipeline_imports_require_a_decoder_reservation() {
    for schema in [2, 3] {
        let mut spy = DisaggSpyEngine::new(false, true);
        spy.capabilities.as_mut().unwrap().schema_version = schema;
        let seen = Arc::clone(&spy.seen);
        let svc = disagg_service(Arc::new(spy), ModelInfo::default());
        let error = collect(&svc, import_request(b"handle".to_vec()))
            .await
            .unwrap_err();
        assert_eq!(error.code(), Code::FailedPrecondition);
        assert!(
            error
                .message()
                .contains("PP import requires a decoder reservation")
        );
        assert!(seen.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn a_decoder_reservation_resolves_the_default_output_budget_before_clamping() {
    let mut spy = DisaggSpyEngine::new(false, true);
    spy.capabilities.as_mut().unwrap().schema_version = 2;
    let spy = Arc::new(spy);
    let svc = disagg_service(spy.clone(), ModelInfo::default()).with_limits(RequestLimits {
        vocab_size: 100,
        max_seq_len: 10,
    });
    for requested in [0, 3] {
        svc.reserve_kv_import(Request::new(engine_proto::ReserveKvImportRequest {
            token_ids: vec![1, 2, 3, 4],
            max_new_tokens: requested,
            lease_ms: 30_000,
            structured_output: None,
        }))
        .await
        .unwrap();
    }
    assert_eq!(*spy.reserved_budgets.lock().unwrap(), [6, 3]);
}

#[tokio::test]
async fn a_decoder_reservation_carries_its_grammar_and_refuses_one_known_bad() {
    let mut spy = DisaggSpyEngine::new(false, true);
    spy.capabilities.as_mut().unwrap().schema_version = 2;
    let spy = Arc::new(spy);
    let svc = disagg_service(spy.clone(), ModelInfo::default());
    let reserve = |grammar: &str| engine_proto::ReserveKvImportRequest {
        token_ids: vec![1, 2, 3, 4],
        max_new_tokens: 2,
        lease_ms: 30_000,
        structured_output: Some(engine_proto::StructuredOutput {
            grammar: grammar.into(),
        }),
    };
    svc.reserve_kv_import(Request::new(reserve("")))
        .await
        .unwrap();
    svc.reserve_kv_import(Request::new(reserve("good")))
        .await
        .unwrap();
    let refused = svc
        .reserve_kv_import(Request::new(reserve("bad")))
        .await
        .unwrap_err();
    // The router reads this exactly as an import's own grammar refusal.
    assert_eq!(refused.code(), tonic::Code::InvalidArgument);
    assert!(refused.message().starts_with("grammar does not compile"));
    assert_eq!(
        *spy.reserved_grammars.lock().unwrap(),
        [None, Some("good".into()), Some("bad".into())],
        "an empty grammar is no grammar"
    );
}

/// A decoder whose scheduler answers every reservation with `answer`, and
/// whose published seats read `occupancy`, refusing on them when `full`.
struct ReservingEngine {
    answer: std::sync::Mutex<Result<engine_core::disagg::ImportReservation, EngineError>>,
    occupancy: Option<DecodeOccupancy>,
    full: bool,
    asked: std::sync::atomic::AtomicUsize,
}

impl ReservingEngine {
    fn new(occupancy: Option<DecodeOccupancy>) -> Self {
        Self {
            answer: std::sync::Mutex::new(Ok(engine_core::disagg::ImportReservation {
                token: vec![7; 24],
                expires_unix_ms: u64::MAX,
            })),
            occupancy,
            full: false,
            asked: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl EngineHandle for ReservingEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        unreachable!("the reservation RPC submits nothing")
    }

    fn cancel(&self, _: RequestId) {}
    inert_engine!();
}

impl DisaggFake for ReservingEngine {
    fn roles(self: &Arc<Self>) -> Option<DisaggRoles> {
        Some(DisaggRoles {
            capabilities: engine_core::disagg::DisaggCapabilities {
                kv_import: true,
                schema_version: 3,
                ..engine_core::disagg::DisaggCapabilities::default()
            },
            export: None,
            import: Some(Arc::clone(self) as Arc<dyn KvImportHandle>),
        })
    }
}

impl KvImportHandle for ReservingEngine {
    fn reserve_kv_import(
        &self,
        _: Vec<i64>,
        _: usize,
        _: Duration,
        _: Option<String>,
    ) -> tokio::sync::oneshot::Receiver<Result<engine_core::disagg::ImportReservation, EngineError>>
    {
        self.asked.fetch_add(1, Ordering::Relaxed);
        let (reply, receiver) = tokio::sync::oneshot::channel();
        let _ = reply.send(self.answer.lock().unwrap().clone());
        receiver
    }

    fn decode_occupancy(&self) -> Option<DecodeOccupancy> {
        self.occupancy
    }

    fn refuse_kv_import_for_seats(&self) -> Option<DecodeOccupancy> {
        self.occupancy.filter(|_| self.full)
    }

    fn release_kv_import(&self, _: Vec<u8>) {}

    fn retire_kv_import(&self, _: Vec<u8>) -> tokio::sync::oneshot::Receiver<bool> {
        unreachable!("the reservation RPC retires nothing")
    }
}

fn reserve_ask() -> Request<engine_proto::ReserveKvImportRequest> {
    Request::new(engine_proto::ReserveKvImportRequest {
        token_ids: vec![1, 2, 3, 4],
        max_new_tokens: 4,
        lease_ms: 30_000,
        structured_output: None,
    })
}

fn metadata<'a>(metadata: &'a tonic::metadata::MetadataMap, key: &str) -> Option<&'a str> {
    metadata.get(key).map(|value| value.to_str().unwrap())
}

/// A grant and every capacity refusal carry the decoder's occupancy; a
/// refusal also names its reason, as the message does.
#[tokio::test]
async fn a_reservation_answer_carries_the_decoders_occupancy() {
    use engine_core::disagg::ImportRefusal;
    let engine = Arc::new(ReservingEngine::new(Some(DecodeOccupancy {
        busy: 3,
        seats: 4,
    })));
    let svc = disagg_service(engine.clone(), ModelInfo::default());
    let granted = svc.reserve_kv_import(reserve_ask()).await.unwrap();
    assert_eq!(
        metadata(granted.metadata(), "mach-decode-occupancy"),
        Some("busy=3 seats=4")
    );
    assert_eq!(metadata(granted.metadata(), "mach-refusal"), None);
    for refusal in [ImportRefusal::NoSeat, ImportRefusal::NoKvPages] {
        *engine.answer.lock().unwrap() = Err(EngineError::ImportCapacityExhausted(refusal));
        let refused = svc.reserve_kv_import(reserve_ask()).await.unwrap_err();
        let label = refusal.outcome().label();
        assert_eq!(refused.code(), Code::ResourceExhausted);
        assert!(refused.message().contains(label), "{}", refused.message());
        assert_eq!(metadata(refused.metadata(), "mach-refusal"), Some(label));
        assert_eq!(
            metadata(refused.metadata(), "mach-decode-occupancy"),
            Some("busy=3 seats=4")
        );
    }
    // A refusal that is not for room names no reason.
    *engine.answer.lock().unwrap() = Err(EngineError::DisaggregationNotSupported);
    let refused = svc.reserve_kv_import(reserve_ask()).await.unwrap_err();
    assert_eq!(refused.code(), Code::FailedPrecondition);
    assert_eq!(metadata(refused.metadata(), "mach-refusal"), None);
}

/// A decoder full by its published seats refuses before it reads the
/// prompt, even one its geometry check would reject, and never asks its
/// scheduler.
#[tokio::test]
async fn a_full_decoder_refuses_no_seat_before_validating_or_queueing() {
    let mut engine = ReservingEngine::new(Some(DecodeOccupancy { busy: 4, seats: 4 }));
    engine.full = true;
    let engine = Arc::new(engine);
    let svc = disagg_service(engine.clone(), ModelInfo::default()).with_limits(RequestLimits {
        vocab_size: 100,
        max_seq_len: 10,
    });
    for token_ids in [vec![1, 2, 3, 4], vec![1, 500]] {
        let refused = svc
            .reserve_kv_import(Request::new(engine_proto::ReserveKvImportRequest {
                token_ids,
                max_new_tokens: 4,
                lease_ms: 30_000,
                structured_output: None,
            }))
            .await
            .unwrap_err();
        assert_eq!(refused.code(), Code::ResourceExhausted);
        assert_eq!(
            refused.message(),
            EngineError::ImportCapacityExhausted(engine_core::disagg::ImportRefusal::NoSeat)
                .to_string()
        );
        assert_eq!(
            metadata(refused.metadata(), "mach-refusal"),
            Some("no_seat")
        );
        assert_eq!(
            metadata(refused.metadata(), "mach-decode-occupancy"),
            Some("busy=4 seats=4")
        );
        assert_eq!(metadata(refused.metadata(), "mach-retry-after-ms"), None);
    }
    assert_eq!(engine.asked.load(Ordering::Relaxed), 0);
}

/// With the fast refusal off, a full decoder's ask reaches its scheduler,
/// whose refusal carries the same metadata.
#[tokio::test]
async fn a_full_decoder_without_fast_refusal_asks_its_scheduler() {
    let occupancy = DecodeOccupancy { busy: 4, seats: 4 };
    let mut engine = ReservingEngine::new(Some(occupancy));
    engine.full = true;
    *engine.answer.lock().unwrap() = Err(EngineError::ImportCapacityExhausted(
        engine_core::disagg::ImportRefusal::NoSeat,
    ));
    let engine = Arc::new(engine);
    let svc = disagg_service(engine.clone(), ModelInfo::default()).with_reserve_fast_refusal(false);
    let refused = svc.reserve_kv_import(reserve_ask()).await.unwrap_err();
    assert_eq!(engine.asked.load(Ordering::Relaxed), 1);
    assert_eq!(refused.code(), Code::ResourceExhausted);
    assert_eq!(
        metadata(refused.metadata(), "mach-refusal"),
        Some("no_seat")
    );
    assert_eq!(
        metadata(refused.metadata(), "mach-decode-occupancy"),
        Some("busy=4 seats=4")
    );
}

/// An engine that publishes no seats sends no occupancy.
#[tokio::test]
async fn a_decoder_without_published_seats_sends_no_occupancy() {
    let svc = disagg_service(Arc::new(ReservingEngine::new(None)), ModelInfo::default());
    let granted = svc.reserve_kv_import(reserve_ask()).await.unwrap();
    assert_eq!(metadata(granted.metadata(), "mach-decode-occupancy"), None);
}

#[tokio::test]
async fn a_refused_import_proves_no_read_started_only_after_checked_retirement() {
    for unused in [false, true] {
        let mut spy = DisaggSpyEngine::new(false, true);
        spy.capabilities.as_mut().unwrap().schema_version = 2;
        spy.unused_grant = unused;
        let spy = Arc::new(spy);
        let svc = disagg_service(spy.clone(), ModelInfo::default());
        let mut req = import_request(b"handle".to_vec());
        req.top_p = Some(0.0);
        if let Some(disaggregation_params::Role::KvImport(import)) = req
            .disaggregation
            .as_mut()
            .and_then(|params| params.role.as_mut())
        {
            import.reservation = vec![7; 24];
        }
        let status = svc.generate(Request::new(req)).await.unwrap_err();
        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(status.message().contains("top_p"));
        assert_eq!(
            status.metadata().get("mach-import-not-started").is_some(),
            unused
        );
        assert_eq!(*spy.retired.lock().unwrap(), [vec![7; 24]]);
    }
}

/// An export streams no token: its terminal message carries the handle.
#[tokio::test]
async fn an_export_streams_no_token_and_ends_with_its_handle() {
    let svc = disagg_service(
        Arc::new(DisaggSpyEngine::new(true, false)),
        ModelInfo {
            supports_grammar: true,
            ..ModelInfo::default()
        },
    );
    let responses = collect(&svc, export_request(30_000))
        .await
        .expect("exports");
    assert_eq!(
        responses.len(),
        1,
        "no token message, only the terminal one"
    );
    let terminal = &responses[0];
    assert!(terminal.done);
    assert_eq!(terminal.kv_handle, b"handle");
    assert_eq!(terminal.cached_prompt_tokens, Some(0));
}

/// Every export's response headers carry the prefill engine's capacity,
/// read after it accepted the request; a request that exports nothing
/// carries none.
#[tokio::test]
async fn an_export_response_carries_the_engine_capacity() {
    let mut spy = DisaggSpyEngine::new(true, false);
    spy.capacity = Some(CapacitySnapshot {
        active: 3,
        cap: 32,
        queued: 0,
        queued_tokens: 0,
        queued_uncached: 0,
        drain_tps: 81_250,
    });
    let svc = disagg_service(Arc::new(spy), ModelInfo::default());
    let exported = svc
        .generate(Request::new(export_request(30_000)))
        .await
        .unwrap();
    assert_eq!(
        exported
            .metadata()
            .get("mach-capacity")
            .unwrap()
            .to_str()
            .unwrap(),
        "active=3 cap=32 queued=0 queued_tokens=0 queued_uncached=0 drain_tps=81250"
    );
    let plain = svc
        .generate(Request::new(GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 1,
            ..Default::default()
        }))
        .await
        .unwrap();
    assert!(plain.metadata().get("mach-capacity").is_none());
}

/// The decode leg samples every client-visible token, so the export runs
/// one greedy, unconstrained step whatever the request asked for.
#[tokio::test]
async fn an_export_runs_one_greedy_unconstrained_step() {
    let spy = Arc::new(DisaggSpyEngine::new(true, false));
    let seen = Arc::clone(&spy.seen);
    let svc = disagg_service(
        spy,
        ModelInfo {
            supports_grammar: true,
            ..ModelInfo::default()
        },
    );
    collect(&svc, export_request(0)).await.unwrap();
    assert_eq!(
        *seen.lock().unwrap(),
        vec![(1, false, Some(0.0), Some(0.0), "export")]
    );
}

/// An export drops the request's grammar, so a replica that cannot enforce
/// one still serves it; an import decodes under it and is refused there.
#[tokio::test]
async fn only_an_import_needs_a_grammar_capable_replica() {
    let svc = disagg_service(
        Arc::new(DisaggSpyEngine::new(true, true)),
        ModelInfo::default(),
    );
    collect(&svc, export_request(0)).await.expect("exports");
    let mut import = import_request(b"h".to_vec());
    import.structured_output = export_request(0).structured_output;
    assert_eq!(
        collect(&svc, import).await.unwrap_err().code(),
        Code::FailedPrecondition
    );
}

/// The token an export computes never reaches the client, so it is not
/// output.
#[tokio::test]
async fn an_export_records_no_output_tokens() {
    let spy = Arc::new(DisaggSpyEngine::new(true, false));
    let tracker = Arc::clone(&spy.tracker);
    let svc = disagg_service(spy, ModelInfo::default());
    collect(&svc, export_request(0)).await.expect("exports");
    let tracker = tracker.lock().unwrap().clone().expect("tracked");
    assert_eq!(tracker.osl_tokens(), 0);
}

#[tokio::test]
async fn an_export_without_a_handle_reads_as_serve_locally() {
    for (outcome, code) in [
        (Err(KvTransferError::NoCapacity), Code::ResourceExhausted),
        (Err(KvTransferError::NotResident), Code::Unavailable),
    ] {
        let mut spy = DisaggSpyEngine::new(true, false);
        spy.export_outcome = Some(outcome);
        let svc = disagg_service(Arc::new(spy), ModelInfo::default());
        let mut req = export_request(0);
        req.structured_output = None;
        assert_eq!(collect(&svc, req).await.unwrap_err().code(), code);
    }
    let mut spy = DisaggSpyEngine::new(true, false);
    spy.export_outcome = None;
    let svc = disagg_service(Arc::new(spy), ModelInfo::default());
    let mut req = export_request(0);
    req.structured_output = None;
    assert_eq!(collect(&svc, req).await.unwrap_err().code(), Code::Internal);
}

#[tokio::test]
async fn an_import_streams_tokens_and_reports_what_it_imported() {
    let mut spy = DisaggSpyEngine::new(false, true);
    spy.imported = Some(3);
    spy.tokens = vec![10, 11];
    let svc = disagg_service(Arc::new(spy), ModelInfo::default());
    let responses = collect(&svc, import_request(b"h".to_vec())).await.unwrap();
    let tokens: Vec<i64> = responses
        .iter()
        .filter(|r| !r.done)
        .map(|r| r.token)
        .collect();
    assert_eq!(tokens, vec![10, 11]);
    let terminal = responses.last().unwrap();
    assert_eq!(terminal.imported_prompt_tokens, Some(3));
    assert!(terminal.kv_handle.is_empty());
}

#[tokio::test]
async fn a_colocated_request_reports_no_imported_tokens() {
    let svc = make_service(vec![5]);
    let responses = collect(
        &svc,
        GenerateRequest {
            token_ids: vec![1, 2],
            max_new_tokens: 4,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(responses.last().unwrap().imported_prompt_tokens, None);
}

#[tokio::test]
async fn a_role_the_replica_does_not_serve_is_refused() {
    let svc = disagg_service(
        Arc::new(DisaggSpyEngine::new(false, true)),
        ModelInfo::default(),
    );
    let mut req = export_request(0);
    req.structured_output = None;
    assert_eq!(
        collect(&svc, req).await.unwrap_err().code(),
        Code::FailedPrecondition
    );

    let svc = make_service(vec![1]);
    assert_eq!(
        collect(&svc, import_request(b"h".to_vec()))
            .await
            .unwrap_err()
            .code(),
        Code::FailedPrecondition,
        "an engine with no role refuses both"
    );
}

#[tokio::test]
async fn an_empty_or_oversized_handle_is_invalid() {
    let svc = disagg_service(
        Arc::new(DisaggSpyEngine::new(false, true)),
        ModelInfo::default(),
    );
    for handle in [Vec::new(), vec![0; MAX_KV_HANDLE_BYTES + 1]] {
        assert_eq!(
            collect(&svc, import_request(handle))
                .await
                .unwrap_err()
                .code(),
            Code::InvalidArgument
        );
    }
}

#[tokio::test]
async fn release_kv_export_reaches_the_engine() {
    let spy = Arc::new(DisaggSpyEngine::new(true, false));
    let released = Arc::clone(&spy.released);
    let svc = disagg_service(spy, ModelInfo::default());
    let resp = svc
        .release_kv_export(Request::new(ReleaseKvExportRequest {
            reservation: Vec::new(),
            no_import_sent: false,
            kv_handle: b"h".to_vec(),
        }))
        .await
        .unwrap()
        .into_inner();
    assert!(resp.released);
    assert_eq!(*released.lock().unwrap(), vec![b"h".to_vec()]);

    let svc = make_service(vec![]);
    let err = svc
        .release_kv_export(Request::new(ReleaseKvExportRequest {
            reservation: Vec::new(),
            no_import_sent: false,
            kv_handle: b"h".to_vec(),
        }))
        .await
        .unwrap_err();
    assert_eq!(err.code(), Code::Unimplemented);
}

#[tokio::test]
async fn disaggregated_media_reaches_both_roles_with_prepared_images() {
    for exporting in [true, false] {
        let spy = Arc::new(DisaggSpyEngine::new(exporting, !exporting));
        let svc = serving_roles(multimodal_service(spy.clone()), &spy);
        let mut req = if exporting {
            export_request(0)
        } else {
            import_request(b"handle".to_vec())
        };
        req.structured_output = None;
        req.token_ids = prompt_with_run(256);
        req.media = vec![png_media_item(256)];
        let responses = collect(&svc, req).await.unwrap();
        let media = spy.media.lock().unwrap();
        let media = media.as_ref().unwrap();
        assert_eq!(media.images.len(), 1);
        assert_eq!(media.images[0].image_token_indices.len(), 256);
        assert_eq!(media.content_keys.as_slice(), [media.images[0].content_key]);
        assert_eq!(
            spy.seen.lock().unwrap()[0].4,
            if exporting { "export" } else { "import" }
        );
        assert_eq!(!responses.last().unwrap().kv_handle.is_empty(), exporting);
    }
}

#[tokio::test]
async fn media_capability_requires_preprocessing_and_a_role() {
    for (export, import) in [(true, false), (false, true), (true, true), (false, false)] {
        for preprocessor in [false, true] {
            let spy = Arc::new(DisaggSpyEngine::new(export, import));
            let svc = if preprocessor {
                serving_roles(multimodal_service(spy.clone()), &spy)
            } else {
                disagg_service(spy, ModelInfo::default())
            };
            let info = svc
                .get_model_info(Request::new(GetModelInfoRequest {}))
                .await
                .unwrap()
                .into_inner();
            assert_eq!(
                info.disaggregation.is_some_and(|caps| caps.media),
                preprocessor && (export || import)
            );
        }
    }
}

/// The engine decides media hand-off support; the service only narrows it.
#[tokio::test]
async fn media_capability_requires_the_engines_media_bit() {
    let mut spy = DisaggSpyEngine::new(true, true);
    spy.capabilities.as_mut().unwrap().media = false;
    let spy = Arc::new(spy);
    let info = serving_roles(multimodal_service(spy.clone()), &spy)
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .unwrap()
        .into_inner();
    assert!(info.disaggregation.is_some_and(|caps| !caps.media));
}

#[tokio::test]
async fn model_info_reports_the_disaggregation_role() {
    let svc = disagg_service(
        Arc::new(DisaggSpyEngine::new(true, false)),
        ModelInfo::default(),
    );
    let info = svc
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .unwrap()
        .into_inner();
    let caps = info.disaggregation.expect("reported");
    assert!(caps.kv_export && !caps.kv_import);
    assert_eq!(caps.transport, "loopback");
    assert_eq!(caps.tp_degree, 2);

    let info = make_service(vec![])
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .unwrap()
        .into_inner();
    assert!(info.disaggregation.is_none());
}

// -----------------------------------------------------------------------
// GenerateAudioVideo
// -----------------------------------------------------------------------

fn test_audio_video_bounds() -> engine_core::diffusion::AudioVideoRequestBounds {
    engine_core::diffusion::AudioVideoRequestBounds {
        width: 16,
        height: 16,
        default_steps: 4,
        min_steps: 1,
        max_steps: 8,
        min_duration_s: 1.0,
        max_duration_s: 15.0,
        max_prompt_tokens: 77,
    }
}

fn audio_video_request(num_steps: u32) -> GenerateAudioVideoRequest {
    GenerateAudioVideoRequest {
        token_ids: vec![1, 2, 3],
        width: 16,
        height: 16,
        duration_seconds: 4.0,
        num_steps,
        seed: None,
        conditions: Vec::new(),
    }
}

/// Seed the fake engine resolves when the request omits one.
const FAKE_CLIP_SEED: u64 = 4321;

/// `(duration_s, num_denoise_steps, seed, skip_video)` of each audio-video
/// submission.
type SubmittedAudioVideoArgs = (f64, u32, Option<u64>, bool);

/// Engine fake serving the audio-video path: each submission records its
/// arguments, streams one step index per denoise step, and stores a
/// finished clip for pickup.
struct FakeAudioVideoEngine {
    submitted: Arc<std::sync::Mutex<Vec<SubmittedAudioVideoArgs>>>,
    /// The prompt and the conditions of each submit, in submit order.
    tokens: Arc<std::sync::Mutex<Vec<Vec<i64>>>>,
    conditions: Arc<std::sync::Mutex<Vec<Vec<DiffusionCondition>>>>,
    /// What `keyframe_presentation` answers.
    keyframes: Result<ImagePresentation, ConditionError>,
    clip: Arc<std::sync::Mutex<Option<engine_core::GeneratedAudioVideo>>>,
    /// The bounds the replica advertises; `None` boots it as a non-AV
    /// replica (text, or a v1 image bundle).
    bounds: Option<engine_core::diffusion::AudioVideoRequestBounds>,
    /// Complete the denoise but "forget" to store the clip, to prove the
    /// service maps the missing-clip engine bug to INTERNAL.
    skip_store: bool,
}

impl FakeAudioVideoEngine {
    fn new() -> Self {
        Self {
            submitted: Arc::new(std::sync::Mutex::new(Vec::new())),
            tokens: Arc::new(std::sync::Mutex::new(Vec::new())),
            conditions: Arc::new(std::sync::Mutex::new(Vec::new())),
            keyframes: Err(ConditionError::KeyframesUnsupported),
            clip: Arc::new(std::sync::Mutex::new(None)),
            bounds: Some(test_audio_video_bounds()),
            skip_store: false,
        }
    }

    fn without_av(bounds: Option<engine_core::diffusion::AudioVideoRequestBounds>) -> Self {
        Self {
            bounds,
            ..Self::new()
        }
    }

    fn with_keyframes() -> Self {
        Self {
            keyframes: Ok(test_presentation()),
            ..Self::new()
        }
    }

    fn submitted(&self) -> Vec<SubmittedAudioVideoArgs> {
        self.submitted.lock().unwrap().clone()
    }

    fn submitted_conditions(&self) -> Vec<Vec<DiffusionCondition>> {
        self.conditions.lock().unwrap().clone()
    }

    fn submitted_tokens(&self) -> Vec<Vec<i64>> {
        self.tokens.lock().unwrap().clone()
    }
}

impl EngineHandle for FakeAudioVideoEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let SubmitKind::AudioVideo {
            duration_s,
            num_denoise_steps,
            seed,
            conditions,
            skip_video,
        } = request.kind
        else {
            return Err(request.kind.unsupported());
        };
        let tokens = request.tokens;
        self.submitted
            .lock()
            .unwrap()
            .push((duration_s, num_denoise_steps, seed, skip_video));
        self.tokens.lock().unwrap().push(tokens.to_vec());
        self.conditions.lock().unwrap().push(conditions);
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        for step in 0..num_denoise_steps {
            stream
                .push_token(i64::from(step))
                .expect("FakeAudioVideoEngine: buffer full");
        }
        if !self.skip_store {
            *self.clip.lock().unwrap() = Some(engine_core::GeneratedAudioVideo {
                container: Some(vec![0x00, 0x01, 0x02, 0x03]),
                container_mime_type: "video/mp4",
                width: 16,
                height: 16,
                fps: 24,
                frames: 96,
                duration_seconds: 4.0,
                audio_sample_rate: 44_100,
                audio_channels: 2,
                pcm_planar: vec![0.0; 8],
                seed: seed.unwrap_or(FAKE_CLIP_SEED),
                phase_seconds: Vec::new(),
                stage_seconds: Vec::new(),
            });
        }
        stream.mark_done();
        Ok(stream)
    }

    fn cancel(&self, _: RequestId) {}

    inert_engine!();
}

impl AudioVideoHandle for FakeAudioVideoEngine {
    fn audio_video_bounds(&self) -> Option<engine_core::diffusion::AudioVideoRequestBounds> {
        self.bounds
    }

    fn keyframe_presentation(&self) -> Result<ImagePresentation, ConditionError> {
        self.keyframes.clone()
    }

    fn take_generated_audio_video(
        &self,
        _id: RequestId,
    ) -> Option<engine_core::GeneratedAudioVideo> {
        self.clip.lock().unwrap().take()
    }
}

/// Collect every audio-video response, or the error status.
async fn collect_audio_video(
    svc: &InferenceServiceImpl,
    req: GenerateAudioVideoRequest,
) -> Result<Vec<GenerateAudioVideoResponse>, Status> {
    let resp = svc.generate_audio_video(Request::new(req)).await?;
    let mut stream = resp.into_inner();
    let mut responses = Vec::new();
    while let Some(item) = stream.next().await {
        responses.push(item?);
    }
    Ok(responses)
}

fn audio_video_service(engine: &Arc<FakeAudioVideoEngine>) -> InferenceServiceImpl {
    InferenceServiceImpl::new(engine.clone(), 128, ModelInfo::default())
        .with_audio_video(engine.clone())
}

#[tokio::test]
async fn generate_audio_video_rejected_without_audio_video_support() {
    let engine = Arc::new(FakeAudioVideoEngine::without_av(None));
    let svc = audio_video_service(&engine);
    let status = collect_audio_video(&svc, audio_video_request(4))
        .await
        .expect_err("a replica with no audio-video bundle must refuse");
    assert_eq!(status.code(), Code::FailedPrecondition);
    assert!(engine.submitted().is_empty(), "nothing reaches the engine");
}

/// A PNG header the keyframe media-type check reads; the fake engine
/// never decodes past it.
fn png_bytes(tag: u8) -> Vec<u8> {
    let mut bytes = vec![
        0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, b'I', b'H', b'D', b'R', 0, 0,
        0, 4, 0, 0, 0, 4, 8, 2, 0, 0, 0, 0, 0, 0, 0,
    ];
    bytes.push(tag);
    bytes
}

fn keyframe(frame_index: i32, data: Vec<u8>) -> engine_proto::Condition {
    engine_proto::Condition {
        kind: engine_proto::ConditionKind::Image as i32,
        media_type: "image/png".to_string(),
        role: engine_proto::ConditionRole::Keyframe as i32,
        frame_index: Some(frame_index),
        data,
        params: std::collections::HashMap::new(),
    }
}

/// Two images of two placeholders, labelled `[70]` and `[72]`: each
/// keyframe adds five prompt rows.
fn test_presentation() -> ImagePresentation {
    ImagePresentation {
        block_start_id: 90,
        pad_id: 92,
        block_end_id: 91,
        labels: vec![vec![70], vec![72]],
        pads_per_image: 2,
    }
}

/// A request with a plain prompt and `conditions`.
fn keyframe_request(conditions: Vec<engine_proto::Condition>) -> GenerateAudioVideoRequest {
    GenerateAudioVideoRequest {
        conditions,
        ..audio_video_request(4)
    }
}

#[tokio::test]
async fn generate_audio_video_carries_keyframes_to_the_engine_in_keyframe_order() {
    let engine = Arc::new(FakeAudioVideoEngine::with_keyframes());
    let svc = audio_video_service(&engine);
    let (first, last) = (png_bytes(1), png_bytes(2));
    collect_audio_video(
        &svc,
        keyframe_request(vec![keyframe(-1, last.clone()), keyframe(0, first.clone())]),
    )
    .await
    .expect("a first/last keyframe request is served");
    assert_eq!(
        engine.submitted_tokens(),
        [audio_video_request(4).token_ids],
        "the engine gets the plain prompt and builds the blocks itself"
    );
    let submitted = engine.submitted_conditions();
    assert_eq!(submitted.len(), 1);
    let got: Vec<(Option<i32>, ConditionRole, &[u8])> = submitted[0]
        .iter()
        .map(|c| (c.frame_index, c.role, &*c.data))
        .collect();
    assert_eq!(
        got,
        [
            (Some(0), ConditionRole::Keyframe, &first[..]),
            (Some(-1), ConditionRole::Keyframe, &last[..]),
        ],
        "byte-identical, first then last"
    );
    assert!(submitted[0].iter().all(|c| c.media_type == "image/png"));
}

/// Each keyframe rule refuses by name before the request reaches the
/// engine.
#[tokio::test]
async fn generate_audio_video_refuses_invalid_keyframes_by_name_before_submit() {
    let engine = Arc::new(FakeAudioVideoEngine::with_keyframes());
    let svc = audio_video_service(&engine);
    let with = |edit: fn(&mut engine_proto::Condition)| {
        let mut c = keyframe(0, png_bytes(0));
        edit(&mut c);
        vec![c]
    };
    let cases: Vec<(Vec<engine_proto::Condition>, &str)> = vec![
        (
            with(|c| c.kind = engine_proto::ConditionKind::Video as i32),
            "kind must be image, got video",
        ),
        (
            with(|c| c.kind = engine_proto::ConditionKind::Unspecified as i32),
            "kind must be image, got unspecified",
        ),
        (
            with(|c| c.role = engine_proto::ConditionRole::Reference as i32),
            "role must be keyframe, got reference",
        ),
        (
            with(|c| c.role = engine_proto::ConditionRole::Unspecified as i32),
            "role must be keyframe, got unspecified",
        ),
        (
            with(|c| c.role = 99),
            "role must be keyframe, got unknown (99)",
        ),
        (
            with(|c| c.kind = 42),
            "kind must be image, got unknown (42)",
        ),
        (with(|c| c.frame_index = None), "needs a frame_index"),
        (with(|c| c.frame_index = Some(5)), "frame_index 5 is not 0"),
        (
            vec![keyframe(0, png_bytes(0)), keyframe(0, png_bytes(1))],
            "frame_index 0 is pinned twice",
        ),
        (
            vec![
                keyframe(0, png_bytes(0)),
                keyframe(-1, png_bytes(1)),
                keyframe(-1, png_bytes(2)),
            ],
            "frame_index -1 is pinned twice",
        ),
        (with(|c| c.data.clear()), "data is empty"),
        (
            with(|c| {
                c.params.insert("strength".into(), "0.5".into());
            }),
            "are not accepted",
        ),
        (
            with(|c| c.media_type = "image/avif".into()),
            "media_type \"image/avif\" is not one the keyframe decoder reads",
        ),
        (
            with(|c| c.media_type = "image/jpeg".into()),
            "header reads as image/png",
        ),
        (
            with(|c| c.data = b"GIF89a-but-not".to_vec()),
            "header reads as",
        ),
        (
            with(|c| c.data.truncate(20)),
            "the image header does not read",
        ),
    ];
    for (conditions, rule) in cases {
        let status = collect_audio_video(&svc, keyframe_request(conditions))
            .await
            .expect_err(rule);
        assert_eq!(status.code(), Code::InvalidArgument, "{rule}");
        assert!(
            status.message().contains(rule),
            "the status names the rule {rule:?}: {}",
            status.message()
        );
    }
    assert!(engine.submitted().is_empty(), "nothing reaches the engine");
}

/// More keyframes than the bundle labels, and a plain prompt that
/// already holds an image block token, are refused by name before submit.
#[tokio::test]
async fn generate_audio_video_refuses_prompt_presentation_mismatches_before_submit() {
    let mut one_label = test_presentation();
    one_label.labels.truncate(1);
    let engine = Arc::new(FakeAudioVideoEngine {
        keyframes: Ok(one_label),
        ..FakeAudioVideoEngine::new()
    });
    let svc = audio_video_service(&engine);
    let two = keyframe_request(vec![keyframe(0, png_bytes(0)), keyframe(-1, png_bytes(1))]);
    let spliced = GenerateAudioVideoRequest {
        token_ids: vec![1, 90, 92, 92, 91, 2],
        ..keyframe_request(vec![keyframe(0, png_bytes(0))])
    };
    for (req, rule) in [
        (
            two,
            "the request has 2 keyframes, but the bundle presents at most 1 image",
        ),
        (spliced, "token_ids[1] is 90, an image block token"),
    ] {
        let status = collect_audio_video(&svc, req).await.expect_err(rule);
        assert_eq!(status.code(), Code::InvalidArgument, "{rule}");
        assert!(
            status.message().contains(rule),
            "the status names the rule {rule:?}: {}",
            status.message()
        );
    }
    assert!(engine.submitted().is_empty(), "nothing reaches the engine");
}

/// The image blocks never make up for an empty plain prompt.
#[tokio::test]
async fn generate_audio_video_refuses_an_empty_plain_prompt_with_keyframes_before_submit() {
    let engine = Arc::new(FakeAudioVideoEngine::with_keyframes());
    let svc = audio_video_service(&engine);
    let req = GenerateAudioVideoRequest {
        token_ids: Vec::new(),
        ..keyframe_request(vec![keyframe(0, png_bytes(0)), keyframe(-1, png_bytes(1))])
    };
    let status = collect_audio_video(&svc, req)
        .await
        .expect_err("an empty plain prompt is refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(
        status.message().contains("token_ids must not be empty"),
        "{}",
        status.message()
    );
    assert!(engine.submitted().is_empty(), "nothing reaches the engine");
}

/// `max_prompt_tokens` (77) applies to the built prompt: 70 plain tokens
/// pass alone and with one keyframe (75), and are refused with two (80),
/// before submit.
#[tokio::test]
async fn generate_audio_video_checks_the_prompt_cap_on_the_built_prompt() {
    let engine = Arc::new(FakeAudioVideoEngine::with_keyframes());
    let svc = audio_video_service(&engine);
    let plain = vec![1; 70];
    let with = |conditions| GenerateAudioVideoRequest {
        token_ids: plain.clone(),
        ..keyframe_request(conditions)
    };
    collect_audio_video(&svc, with(Vec::new()))
        .await
        .expect("a text-only prompt under the cap is served");
    collect_audio_video(&svc, with(vec![keyframe(0, png_bytes(0))]))
        .await
        .expect("one keyframe keeps the prompt under the cap");
    let status = collect_audio_video(
        &svc,
        with(vec![keyframe(0, png_bytes(0)), keyframe(-1, png_bytes(1))]),
    )
    .await
    .expect_err("two keyframes take the prompt over the cap");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(
        status.message().contains(
            "prompt of 80 tokens (including 10 image block rows for the keyframes) \
                     exceeds the bundle's max_prompt_tokens (77)"
        ),
        "{}",
        status.message()
    );
    assert_eq!(engine.submitted_tokens(), [plain.clone(), plain]);
}

#[tokio::test]
async fn generate_audio_video_refuses_keyframes_on_a_bundle_without_image_presentation() {
    let engine = Arc::new(FakeAudioVideoEngine {
        keyframes: Err(ConditionError::KeyframesNeedImagePresentation),
        ..FakeAudioVideoEngine::new()
    });
    let svc = audio_video_service(&engine);
    let status = collect_audio_video(&svc, keyframe_request(vec![keyframe(0, png_bytes(0))]))
        .await
        .expect_err("the bundle cannot present images");
    assert_eq!(status.code(), Code::FailedPrecondition);
    assert!(
        status.message().contains("no image_presentation"),
        "{}",
        status.message()
    );
    assert!(engine.submitted().is_empty(), "nothing reaches the engine");
    collect_audio_video(&svc, audio_video_request(4))
        .await
        .expect("a text-only request is unaffected");
    assert_eq!(
        engine.submitted_tokens(),
        [audio_video_request(4).token_ids]
    );
}

#[tokio::test]
async fn generate_audio_video_refuses_keyframes_on_a_replica_without_keyframe_support() {
    let engine = Arc::new(FakeAudioVideoEngine::new());
    let svc = audio_video_service(&engine);
    let status = collect_audio_video(&svc, keyframe_request(vec![keyframe(0, png_bytes(0))]))
        .await
        .expect_err("this replica serves no keyframes");
    assert_eq!(status.code(), Code::FailedPrecondition);
    assert!(
        status.message().contains("serves no keyframe conditions"),
        "{}",
        status.message()
    );
    assert!(engine.submitted().is_empty(), "nothing reaches the engine");
}

#[test]
fn an_engine_refusal_of_conditions_keeps_its_status_code() {
    for e in [
        ConditionError::KeyframesUnsupported,
        ConditionError::KeyframesNeedImagePresentation,
    ] {
        let status = engine_error_to_status(&EngineError::InvalidCondition(e));
        assert_eq!(status.code(), Code::FailedPrecondition);
    }
    let status =
        engine_error_to_status(&EngineError::InvalidCondition(ConditionError::EmptyData {
            index: 1,
        }));
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(status.message().contains("conditions[1]: data is empty"));
}

#[tokio::test]
async fn generate_audio_video_rejects_empty_prompt() {
    let engine = Arc::new(FakeAudioVideoEngine::new());
    let svc = audio_video_service(&engine);
    let req = GenerateAudioVideoRequest {
        token_ids: Vec::new(),
        ..audio_video_request(4)
    };
    let status = collect_audio_video(&svc, req)
        .await
        .expect_err("an empty prompt must be refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(engine.submitted().is_empty());
}

#[tokio::test]
async fn generate_audio_video_rejects_wrong_geometry_before_submit() {
    let engine = Arc::new(FakeAudioVideoEngine::new());
    let svc = audio_video_service(&engine);
    let req = GenerateAudioVideoRequest {
        width: 32,
        height: 32,
        ..audio_video_request(4)
    };
    let status = collect_audio_video(&svc, req)
        .await
        .expect_err("geometry is fixed by the bundle");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(status.message().contains("invalid audio-video request"));
    assert!(engine.submitted().is_empty());
}

#[tokio::test]
async fn generate_audio_video_rejects_out_of_bounds_duration_and_steps() {
    let engine = Arc::new(FakeAudioVideoEngine::new());
    let svc = audio_video_service(&engine);
    let too_long = GenerateAudioVideoRequest {
        duration_seconds: 99.0,
        ..audio_video_request(4)
    };
    let status = collect_audio_video(&svc, too_long)
        .await
        .expect_err("duration is bounded by the bundle");
    assert_eq!(status.code(), Code::InvalidArgument);
    let too_many_steps = GenerateAudioVideoRequest {
        num_steps: 9,
        ..audio_video_request(4)
    };
    let status = collect_audio_video(&svc, too_many_steps)
        .await
        .expect_err("steps are bounded by the bundle");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(engine.submitted().is_empty());
}

#[tokio::test]
async fn generate_audio_video_rejects_long_prompt_before_submit() {
    let engine = Arc::new(FakeAudioVideoEngine::new());
    let svc = audio_video_service(&engine);
    let req = GenerateAudioVideoRequest {
        token_ids: vec![1; 78],
        ..audio_video_request(4)
    };
    let status = collect_audio_video(&svc, req)
        .await
        .expect_err("the prompt exceeds the served cap");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(engine.submitted().is_empty());
}

#[tokio::test]
async fn generate_audio_video_streams_progress_then_clip() {
    let engine = Arc::new(FakeAudioVideoEngine::new());
    let svc = audio_video_service(&engine);
    let req = GenerateAudioVideoRequest {
        seed: Some(42),
        ..audio_video_request(4)
    };
    let responses = collect_audio_video(&svc, req)
        .await
        .expect("should succeed");
    // 4 progress messages + 1 terminal clip.
    assert_eq!(responses.len(), 5);
    for (i, resp) in responses[..4].iter().enumerate() {
        let Some(generate_audio_video_response::Msg::Progress(p)) = &resp.msg else {
            panic!("response {i} should be progress");
        };
        assert_eq!(p.steps_completed as usize, i + 1);
        assert_eq!(p.total_steps, 4);
    }
    let Some(generate_audio_video_response::Msg::Media(clip)) = &responses[4].msg else {
        panic!("terminal response should be the clip");
    };
    assert_eq!(clip.container, vec![0x00, 0x01, 0x02, 0x03]);
    assert_eq!(clip.container_mime_type, "video/mp4");
    assert_eq!((clip.width, clip.height), (16, 16));
    assert_eq!(clip.fps, 24);
    assert_eq!(clip.duration_seconds, 4.0);
    assert_eq!(clip.audio_sample_rate, 44_100);
    assert_eq!(clip.audio_channels, 2);
    assert_eq!(clip.seed, 42, "the request's seed is echoed back");
    // The gRPC surface always asks for the full clip, and the resolved
    // arguments reached the engine untouched.
    assert_eq!(engine.submitted(), vec![(4.0, 4, Some(42), false)]);
}

#[tokio::test]
async fn generate_audio_video_num_steps_zero_uses_bundle_default() {
    let engine = Arc::new(FakeAudioVideoEngine::new());
    let svc = audio_video_service(&engine);
    let responses = collect_audio_video(&svc, audio_video_request(0))
        .await
        .expect("should succeed");
    // default_steps = 4: 4 progress + 1 clip, each progress reporting the
    // RESOLVED total, never the wire's 0.
    assert_eq!(responses.len(), 5);
    let Some(generate_audio_video_response::Msg::Progress(first)) = &responses[0].msg else {
        panic!("first response should be progress");
    };
    assert_eq!(first.total_steps, 4);
    assert_eq!(engine.submitted(), vec![(4.0, 4, None, false)]);
}

#[tokio::test]
async fn generate_audio_video_done_without_stored_clip_is_internal() {
    let engine = Arc::new(FakeAudioVideoEngine {
        skip_store: true,
        ..FakeAudioVideoEngine::new()
    });
    let svc = audio_video_service(&engine);
    let mut stream = svc
        .generate_audio_video(Request::new(audio_video_request(1)))
        .await
        .expect("the RPC itself opens")
        .into_inner();
    let mut last = None;
    while let Some(item) = stream.next().await {
        last = Some(item);
    }
    let status = last
        .expect("a terminal message")
        .expect_err("an engine that lost the clip is INTERNAL");
    assert_eq!(status.code(), Code::Internal);
}

#[tokio::test]
async fn model_info_advertises_audio_video_generation() {
    let engine = Arc::new(FakeAudioVideoEngine::new());
    let info = audio_video_service(&engine)
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .unwrap()
        .into_inner();
    assert!(info.supports_audio_video_generation);
    assert!(
        !info.supports_image_generation,
        "an audio-video bundle serves no images"
    );

    let text = InferenceServiceImpl::new(
        Arc::new(FakeAudioVideoEngine::without_av(None)),
        128,
        ModelInfo::default(),
    );
    let info = text
        .get_model_info(Request::new(GetModelInfoRequest {}))
        .await
        .unwrap()
        .into_inner();
    assert!(!info.supports_audio_video_generation);
}
