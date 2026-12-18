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
//! Per-request timing tracker for capturing request lifecycle metrics.
//!
//! [`RequestTracker`] is pure per-request state: it records timestamps and
//! token counts through the request lifecycle and exposes derived timings
//! (TTFT, TPOT, duration). Emitting these to the process-global OpenTelemetry
//! instruments is the responsibility of [`crate::metrics`], which reads a
//! finished tracker or the gap returned for a streamed chunk — the tracker
//! itself has no dependency on the instruments.
use std::{
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

/// What the deployment's watermark decided for a request at admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatermarkAdmission {
    /// The request did not ask for the watermark.
    NotRequested,
    /// It asked, but decodes greedily, so it is not watermarked.
    Greedy,
    /// It is watermarked from its first generated token after `marker`, or
    /// from its first generated token when there is none.
    Applied { marker: Option<i64> },
}

/// Per-request tracker for timing metrics.
///
/// Captures information throughout the request lifecycle:
/// - `request_received`: when the request was received.
/// - `prefill_start_time`: when prefill began.
/// - `first_token_time`: when the first token was generated (TTFT anchor).
/// - `request_finish_time`: when the last token was generated.
/// - `isl_tokens` / `osl_tokens`: input and output sequence lengths.
#[derive(Debug)]
pub struct RequestTracker {
    /// When the request was received (monotonic clock for durations).
    request_received: Instant,

    /// When the request was received (wall clock as epoch milliseconds).
    request_received_epoch_ms: u64,

    /// When prefill started — set once.
    prefill_start_time: OnceLock<Instant>,

    /// When the first token was generated — set once (TTFT anchor).
    first_token_time: OnceLock<Instant>,

    /// When the request finished. `Mutex` so the final token boundary can
    /// overwrite earlier incremental writes.
    request_finish_time: Mutex<Option<Instant>>,

    /// Input sequence length in tokens — set once.
    isl_tokens: OnceLock<usize>,

    /// Prompt tokens served from the KV prefix cache, first recorded when the
    /// scheduler admits the request for prefill — the instant the figure is
    /// true, since the counter it is read from keeps growing as prefill
    /// proceeds. `Mutex` so a later correction can overwrite it, and `Option`
    /// so a request no admission ever measured stays distinct from one that
    /// measured zero.
    cached_prompt_tokens: Mutex<Option<usize>>,
    /// Prompt tokens whose KV arrived through a disaggregated import: neither
    /// computed here nor a cache hit. `None` for every other request.
    imported_prompt_tokens: Mutex<Option<usize>>,

    /// Why the scheduler ended generation: `Stop` for EOS or a completed
    /// grammar, `Length` for the token budget or the context length. Unset
    /// for a request that ended any other way, such as a cancel.
    finish_reason: OnceLock<crate::metrics::RequestFinishReason>,

    /// The deployment watermark's decision for this request at admission.
    /// Unset when the engine does not watermark.
    watermark: OnceLock<WatermarkAdmission>,

    /// Output sequence length in tokens — updated as tokens stream back.
    osl_tokens: AtomicU64,

    /// Delivered high-water mark and arrival time of the last output chunk.
    streamed_chunk: Mutex<Option<(usize, Instant)>>,

    /// W3C Trace Context trace-id of the caller
    trace_id: OnceLock<String>,

    /// Input modality classified from the request's media items — set once at
    /// the gRPC boundary; unset ⇒ text-only.
    modality: OnceLock<crate::metrics::RequestModality>,

    /// The service's `max.generate` span for this request.
    parent_span: OnceLock<tracing::Span>,

    /// The request's currently-open lifecycle phase span
    phase_span: Mutex<Option<tracing::Span>>,

    /// External, client-facing request id (`x-request-id` gRPC metadata),
    /// distinct from the engine-internal `RequestId`. Set at the gRPC service
    /// boundary; logged/spanned alongside the internal id so a single client
    /// id joins the whole pipeline.
    client_request_id: OnceLock<String>,

    /// OpenTelemetry span context of this request's `max.generate` span, set
    /// once the span is created at the gRPC boundary. The scheduler/executor
    /// read it via the request table to add span *links* from batch spans back
    /// to the requests a batch serves (`batch.sequences[i].id` → tracker →
    /// here), which is the exact request↔batch join key.
    span_context: OnceLock<opentelemetry::trace::SpanContext>,

    /// Per-request kernel-trace detail from the `x-mach-trace-level` gRPC
    /// metadata (set once at the boundary). A batch exports at the max level of
    /// its member requests; unset ⇒ [`KernelTraceLevel::Off`] (the request falls
    /// back to the engine's `--kernel-trace-level` default only if head-sampled).
    kernel_trace_level: OnceLock<crate::kernel_export::KernelTraceLevel>,

    /// Held while a header-traced request is in flight so the shared on-demand
    /// capture auto-arms (on the first such request) and disarms + exports (after
    /// the last) — released when this tracker drops. See
    /// [`crate::prometheus::KernelTraceArmGuard`].
    arm_guard: OnceLock<crate::prometheus::KernelTraceArmGuard>,
}

impl RequestTracker {
    /// Create a new tracker, capturing the current time as request received.
    #[must_use]
    pub fn new() -> Self {
        Self::new_at(Instant::now())
    }

    /// Create a tracker anchored to an externally captured request-received
    /// instant.
    #[must_use]
    pub fn new_at(request_received: Instant) -> Self {
        let now_system = SystemTime::now();
        let request_received_system = now_system
            .checked_sub(request_received.elapsed())
            .unwrap_or(now_system);
        let request_received_epoch_ms = request_received_system
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|d| u64::try_from(d.as_millis()).ok())
            .unwrap_or(0);

        Self {
            request_received,
            request_received_epoch_ms,
            prefill_start_time: OnceLock::new(),
            first_token_time: OnceLock::new(),
            request_finish_time: Mutex::new(None),
            isl_tokens: OnceLock::new(),
            cached_prompt_tokens: Mutex::new(None),
            imported_prompt_tokens: Mutex::new(None),
            finish_reason: OnceLock::new(),
            watermark: OnceLock::new(),
            osl_tokens: AtomicU64::new(0),
            streamed_chunk: Mutex::new(None),
            trace_id: OnceLock::new(),
            modality: OnceLock::new(),
            parent_span: OnceLock::new(),
            phase_span: Mutex::new(None),
            client_request_id: OnceLock::new(),
            span_context: OnceLock::new(),
            kernel_trace_level: OnceLock::new(),
            arm_guard: OnceLock::new(),
        }
    }

    /// Close the currently-open phase span (ending it now), if any.
    /// Idempotent: a second call is a no-op.
    fn close_phase_span(&self) {
        *self.phase_span.lock().expect("phase span poisoned") = None;
    }

    /// Record the per-request kernel-trace level from `x-mach-trace-level`
    /// (first-write-wins). No-op for `Off`. On the first on-level call this also
    /// acquires an arm guard, so the shared capture auto-arms for this request's
    /// lifetime (the sole arm trigger — there is no operator arm route).
    pub fn record_kernel_trace_level(&self, level: crate::kernel_export::KernelTraceLevel) {
        if level.is_on() && self.kernel_trace_level.set(level).is_ok() {
            let _ = self
                .arm_guard
                .set(crate::prometheus::KernelTraceArmGuard::acquire());
        }
    }

    /// The per-request kernel-trace level, or `Off` if the request set none.
    #[must_use]
    pub fn kernel_trace_level(&self) -> crate::kernel_export::KernelTraceLevel {
        self.kernel_trace_level
            .get()
            .copied()
            .unwrap_or(crate::kernel_export::KernelTraceLevel::Off)
    }

    /// Make `span` the currently-open phase span, dropping any previous one.
    fn set_phase_span(&self, span: tracing::Span) {
        *self.phase_span.lock().expect("phase span poisoned") = Some(span);
    }

    /// [`tracing::Id`] of the currently-open phase span, or `None` when no phase
    /// is open (untracked request, or between close and the terminal hook).
    #[cfg(test)]
    fn phase_span_id(&self) -> Option<tracing::Id> {
        self.phase_span
            .lock()
            .expect("phase span poisoned")
            .as_ref()
            .and_then(tracing::Span::id)
    }

    /// Begins the prefill phase: records the prefill-start time and transitions
    /// the live phase span `queue → prefill` (ends `max.phase.queue`, opens
    /// `max.phase.prefill`).
    pub fn begin_prefill_phase(&self) -> bool {
        let first = self.prefill_start_time.set(Instant::now()).is_ok();
        if first {
            self.close_phase_span();
            if let Some(parent) = self.parent_span_id() {
                self.set_phase_span(tracing::info_span!(
                    parent: parent,
                    "max.phase.prefill"
                ));
            }
        }
        first
    }

    /// Begins the decode phase: records the first-token time (first-write-wins)
    /// and transitions the live phase span `prefill → decode`.
    pub fn begin_decode_phase(&self) {
        if self.first_token_time.set(Instant::now()).is_ok() {
            self.close_phase_span();
            if let Some(parent) = self.parent_span_id() {
                self.set_phase_span(tracing::info_span!(
                    parent: parent,
                    "max.phase.decode"
                ));
            }
        }
    }

    /// Finishes the request: records the finish time (last-write-wins) and
    /// closes the active phase span.
    pub fn finish_request(&self) {
        *self
            .request_finish_time
            .lock()
            .expect("finish time poisoned") = Some(Instant::now());
        self.close_phase_span();
    }

    /// Record input sequence length in tokens (first-write-wins).
    pub fn record_isl(&self, isl_tokens: usize) {
        let _ = self.isl_tokens.set(isl_tokens);
    }

    /// Record the prompt tokens served from the prefix cache
    /// (last-write-wins). The last write wins because the figure is not settled
    /// at admission: it only becomes final once every external load the
    /// admission staked its prefix on has terminated. A load that fails has its
    /// share rolled back and recomputed, and the scheduler records the smaller
    /// surviving prefix over this one.
    pub fn record_cached_prompt_tokens(&self, cached_prompt_tokens: usize) {
        *self
            .cached_prompt_tokens
            .lock()
            .expect("cached prompt tokens poisoned") = Some(cached_prompt_tokens);
    }

    /// Record how many prompt tokens a disaggregated import delivered.
    pub fn record_imported_prompt_tokens(&self, imported_prompt_tokens: usize) {
        *self
            .imported_prompt_tokens
            .lock()
            .expect("imported prompt tokens poisoned") = Some(imported_prompt_tokens);
    }

    /// Record why generation ended (first-write-wins).
    pub fn record_finish_reason(&self, reason: crate::metrics::RequestFinishReason) {
        let _ = self.finish_reason.set(reason);
    }

    /// Record the watermark's decision at admission (first-write-wins).
    pub fn record_watermark(&self, admission: WatermarkAdmission) {
        let _ = self.watermark.set(admission);
    }

    /// Record the current output sequence length in tokens.
    pub fn record_osl(&self, osl: usize) {
        self.osl_tokens.store(osl as u64, Ordering::Relaxed);
    }

    /// Records one output commit and returns its gap from the previous one,
    /// in milliseconds. A multi-token commit is one chunk. Zero output and
    /// recomputed tokens below the delivered high-water mark add no sample.
    pub fn record_streamed_chunk(&self, delivered_tokens: usize) -> Option<f64> {
        self.record_streamed_chunk_at(delivered_tokens, Instant::now())
    }

    fn record_streamed_chunk_at(&self, delivered_tokens: usize, now: Instant) -> Option<f64> {
        let mut previous = self.streamed_chunk.lock().expect("chunk timing poisoned");
        if delivered_tokens == 0 || previous.is_some_and(|(count, _)| delivered_tokens <= count) {
            return None;
        }
        let gap = previous.map(|(_, time)| now.duration_since(time).as_secs_f64() * 1000.0);
        *previous = Some((delivered_tokens, now));
        gap
    }

    /// Record the caller's W3C trace-id (first-write-wins). Set at the gRPC
    /// service boundary from the inbound `traceparent` metadata.
    pub fn record_trace_id(&self, trace_id: String) {
        let _ = self.trace_id.set(trace_id);
    }

    /// Record the request's input modality (first-write-wins). Set at the
    /// gRPC service boundary from the request's media items.
    pub fn record_modality(&self, modality: crate::metrics::RequestModality) {
        let _ = self.modality.set(modality);
    }

    /// The recorded input modality; text-only when never recorded.
    #[must_use]
    pub fn modality(&self) -> crate::metrics::RequestModality {
        self.modality
            .get()
            .copied()
            .unwrap_or(crate::metrics::RequestModality::Text)
    }

    /// Begins the queue phase: anchors the request to its parent tracing span and
    /// opens the `max.phase.queue` span as a child of it.
    pub fn begin_queue_phase(&self, span: tracing::Span) {
        let parent = span.id();
        if self.parent_span.set(span).is_ok()
            && let Some(parent) = parent
        {
            self.set_phase_span(tracing::info_span!(
                parent: parent,
                "max.phase.queue"
            ));
        }
    }

    /// [`tracing::Id`] of the recorded parent span, or `None` when no parent was
    /// recorded or the span is disabled (no interested subscriber).
    #[must_use]
    pub fn parent_span_id(&self) -> Option<tracing::Id> {
        self.parent_span.get().and_then(tracing::Span::id)
    }

    /// Input sequence length in tokens, if recorded.
    #[must_use]
    pub fn isl_tokens(&self) -> Option<usize> {
        self.isl_tokens.get().copied()
    }

    /// Prompt tokens served from the prefix cache, if recorded. `None` until
    /// the request is admitted for prefill.
    #[must_use]
    pub fn cached_prompt_tokens(&self) -> Option<usize> {
        *self
            .cached_prompt_tokens
            .lock()
            .expect("cached prompt tokens poisoned")
    }

    /// Prompt tokens a disaggregated import delivered, `None` for a request
    /// that imported nothing.
    #[must_use]
    pub fn imported_prompt_tokens(&self) -> Option<usize> {
        *self
            .imported_prompt_tokens
            .lock()
            .expect("imported prompt tokens poisoned")
    }

    /// Why the scheduler ended generation, `None` until it does or when the
    /// request ended another way.
    #[must_use]
    pub fn finish_reason(&self) -> Option<crate::metrics::RequestFinishReason> {
        self.finish_reason.get().copied()
    }

    /// The watermark's decision at admission, `None` when the engine does not
    /// watermark.
    #[must_use]
    pub fn watermark(&self) -> Option<WatermarkAdmission> {
        self.watermark.get().copied()
    }

    /// Output sequence length in tokens.
    #[must_use]
    pub fn osl_tokens(&self) -> u64 {
        self.osl_tokens.load(Ordering::Relaxed)
    }

    /// The caller's W3C trace-id, if a trace context was propagated.
    #[must_use]
    pub fn trace_id(&self) -> Option<&str> {
        self.trace_id.get().map(String::as_str)
    }

    /// Record the external client-facing request id (`x-request-id`),
    /// first-write-wins. Set at the gRPC service boundary.
    pub fn record_client_request_id(&self, id: String) {
        let _ = self.client_request_id.set(id);
    }

    /// The external client-facing request id, if one was propagated.
    #[must_use]
    pub fn client_request_id(&self) -> Option<&str> {
        self.client_request_id.get().map(String::as_str)
    }

    /// Record the `max.generate` span context (first-write-wins) so batch
    /// spans can link back to this request.
    pub fn record_span_context(&self, span_context: opentelemetry::trace::SpanContext) {
        let _ = self.span_context.set(span_context);
    }

    /// The `max.generate` span context, if the span has been created.
    #[must_use]
    pub fn span_context(&self) -> Option<opentelemetry::trace::SpanContext> {
        self.span_context.get().cloned()
    }

    /// When the request was received, on the monotonic clock.
    #[must_use]
    pub fn request_received(&self) -> Instant {
        self.request_received
    }

    /// When the request was received, as epoch milliseconds.
    #[must_use]
    pub fn request_received_epoch_ms(&self) -> u64 {
        self.request_received_epoch_ms
    }

    /// Time from request received to prefill start, in ms: everything before
    /// the forward pass, not the scheduler queue alone. Metadata parse,
    /// validation and the whole media decode run inside this window, because
    /// media preprocessing happens before scheduler admission. Anchored at
    /// arrival so this and [`Self::prefill_time_ms`] partition
    /// [`Self::ttft_ms`].
    #[must_use]
    pub fn prefill_wait_time_ms(&self) -> Option<f64> {
        self.prefill_start_time
            .get()
            .map(|t| t.duration_since(self.request_received).as_secs_f64() * 1000.0)
    }

    /// Time from prefill start to first token (prefill execution time), in ms.
    #[must_use]
    pub fn prefill_time_ms(&self) -> Option<f64> {
        let prefill_start = self.prefill_start_time.get()?;
        let first_token = self.first_token_time.get()?;
        Some(first_token.duration_since(*prefill_start).as_secs_f64() * 1000.0)
    }

    /// Time to first token, in ms.
    #[must_use]
    pub fn ttft_ms(&self) -> Option<f64> {
        let first_token = self.first_token_time.get()?;
        Some(
            first_token
                .duration_since(self.request_received)
                .as_secs_f64()
                * 1000.0,
        )
    }

    /// Total request time (received → finish), in ms.
    #[must_use]
    pub fn total_time_ms(&self) -> Option<f64> {
        let finish = (*self
            .request_finish_time
            .lock()
            .expect("finish time poisoned"))?;
        Some(finish.duration_since(self.request_received).as_secs_f64() * 1000.0)
    }

    /// Time per output token (TPOT), in ms:
    /// `(finish - first_token) / (osl - 1)`, matching vLLM/SGLang/MAX.
    ///
    /// `osl` is the delivered token count (all speculative-commit tokens
    /// included), not a chunk count. Returns `None` for `osl < 2` or when
    /// timestamps are missing.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn tpot_ms(&self) -> Option<f64> {
        let first_token = *self.first_token_time.get()?;
        let finish = (*self
            .request_finish_time
            .lock()
            .expect("finish time poisoned"))?;
        let osl = self.osl_tokens.load(Ordering::Relaxed);
        if osl < 2 {
            return None;
        }
        let decode_duration = finish.duration_since(first_token).as_secs_f64() * 1000.0;
        Some(decode_duration / (osl - 1) as f64)
    }
}

impl Default for RequestTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::{thread, time::Duration};

    use super::*;
    use crate::metrics::{RequestFinishReason, RequestModality};

    #[test]
    fn inter_token_latency_counts_commits_and_ignores_recomputed_output() {
        let tracker = RequestTracker::new();
        let start = Instant::now();
        assert_eq!(tracker.record_streamed_chunk_at(0, start), None);
        assert_eq!(tracker.record_streamed_chunk_at(1, start), None);
        assert_eq!(
            tracker.record_streamed_chunk_at(4, start + Duration::from_millis(12)),
            Some(12.0)
        );
        assert_eq!(
            tracker.record_streamed_chunk_at(4, start + Duration::from_millis(20)),
            None
        );
        assert_eq!(
            tracker.record_streamed_chunk_at(2, start + Duration::from_millis(25)),
            None
        );
        assert_eq!(
            tracker.record_streamed_chunk_at(5, start + Duration::from_millis(42)),
            Some(30.0)
        );
    }

    #[test]
    fn record_isl_osl() {
        let tracker = RequestTracker::new();
        tracker.record_isl(512);
        assert_eq!(tracker.isl_tokens(), Some(512));

        tracker.record_osl(100);
        assert_eq!(tracker.osl_tokens(), 100);
    }

    #[test]
    fn record_trace_id_first_write_wins() {
        let tracker = RequestTracker::new();
        assert_eq!(tracker.trace_id(), None);

        tracker.record_trace_id("0af7651916cd43dd8448eb211c80319c".to_string());
        assert_eq!(tracker.trace_id(), Some("0af7651916cd43dd8448eb211c80319c"));

        // First-write-wins: a second record is ignored.
        tracker.record_trace_id("ffffffffffffffffffffffffffffffff".to_string());
        assert_eq!(tracker.trace_id(), Some("0af7651916cd43dd8448eb211c80319c"));
    }

    #[test]
    fn record_finish_reason_first_write_wins() {
        let tracker = RequestTracker::new();
        assert_eq!(tracker.finish_reason(), None);

        tracker.record_finish_reason(RequestFinishReason::Stop);
        tracker.record_finish_reason(RequestFinishReason::Length);
        assert_eq!(tracker.finish_reason(), Some(RequestFinishReason::Stop));
    }

    #[test]
    fn record_modality_defaults_to_text_and_first_write_wins() {
        let tracker = RequestTracker::new();
        assert_eq!(tracker.modality(), RequestModality::Text);

        tracker.record_modality(RequestModality::Video);
        assert_eq!(tracker.modality(), RequestModality::Video);

        tracker.record_modality(RequestModality::Image);
        assert_eq!(tracker.modality(), RequestModality::Video);
    }

    #[test]
    fn ttft_ms() {
        let tracker = RequestTracker::new();
        thread::sleep(Duration::from_millis(10));
        tracker.begin_decode_phase();

        let ttft = tracker.ttft_ms().unwrap();
        assert!(ttft >= 5.0, "TTFT should be at least 5ms, got {ttft}");
    }

    #[test]
    fn ttft_ms_none_before_first_token() {
        let tracker = RequestTracker::new();
        assert!(tracker.ttft_ms().is_none());
    }

    #[test]
    fn new_at_anchors_ttft_to_boundary_time() {
        // Simulate capturing the receive time at the gRPC boundary, then some
        // validation/admission work elapsing before the tracker is built.
        let request_received = Instant::now();
        thread::sleep(Duration::from_millis(10));
        let tracker = RequestTracker::new_at(request_received);
        tracker.begin_decode_phase();

        // TTFT must include the pre-construction interval, so it is at least
        // the simulated admission delay — not measured from construction time.
        let ttft = tracker.ttft_ms().unwrap();
        assert!(
            ttft >= 8.0,
            "TTFT should include pre-construction time (>=8ms), got {ttft}"
        );
    }

    #[test]
    fn new_at_backdates_request_received_epoch_ms() {
        let before_request = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time should be after unix epoch")
            .as_millis();
        let request_received = Instant::now();
        thread::sleep(Duration::from_millis(10));
        let tracker = RequestTracker::new_at(request_received);
        let after_construction = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time should be after unix epoch")
            .as_millis();

        let request_received_epoch_ms = u128::from(tracker.request_received_epoch_ms());
        assert!(
            request_received_epoch_ms >= before_request
                && request_received_epoch_ms <= after_construction.saturating_sub(5),
            "request epoch should approximate the boundary time, got {request_received_epoch_ms}, \
             before request {before_request}, after construction {after_construction}"
        );
    }

    #[test]
    fn prefill_wait_and_time() {
        let tracker = RequestTracker::new();
        thread::sleep(Duration::from_millis(5));
        assert!(tracker.begin_prefill_phase());
        thread::sleep(Duration::from_millis(5));
        tracker.begin_decode_phase();

        assert!(tracker.prefill_wait_time_ms().unwrap() >= 2.0);
        assert!(tracker.prefill_time_ms().unwrap() >= 2.0);
    }

    /// The anchor is the request's arrival, not scheduler admission, so work
    /// done before admission — metadata parse, validation, the whole media
    /// decode — is inside `prefill_wait`. Re-anchoring it at admission would
    /// break the partition this asserts.
    #[test]
    fn prefill_wait_is_anchored_at_arrival_so_it_partitions_ttft() {
        let tracker = RequestTracker::new();
        // Stands in for the pre-admission media decode.
        thread::sleep(Duration::from_millis(5));
        assert!(tracker.begin_prefill_phase());
        thread::sleep(Duration::from_millis(5));
        tracker.begin_decode_phase();

        let wait = tracker.prefill_wait_time_ms().unwrap();
        let prefill = tracker.prefill_time_ms().unwrap();
        let ttft = tracker.ttft_ms().unwrap();
        assert!(
            wait >= 5.0,
            "pre-admission work must be inside the wait, got {wait} ms"
        );
        assert!(
            (wait + prefill - ttft).abs() < 0.001,
            "{wait} + {prefill} must partition {ttft}"
        );
    }

    #[test]
    fn begin_prefill_phase_first_write_wins() {
        let tracker = RequestTracker::new();
        assert!(tracker.begin_prefill_phase());
        assert!(!tracker.begin_prefill_phase());
    }

    #[test]
    fn tpot_ms() {
        let tracker = RequestTracker::new();
        tracker.begin_decode_phase();
        thread::sleep(Duration::from_millis(20));
        tracker.record_osl(11); // 11 tokens => 10 inter-token gaps
        tracker.finish_request();

        let tpot = tracker.tpot_ms().unwrap();
        assert!(tpot > 0.0, "TPOT should be positive, got {tpot}");
    }

    #[test]
    fn tpot_ms_none_with_single_token() {
        let tracker = RequestTracker::new();
        tracker.begin_decode_phase();
        tracker.record_osl(1);
        tracker.finish_request();
        assert!(tracker.tpot_ms().is_none());
    }

    #[test]
    fn tpot_ms_none_with_zero_tokens() {
        // No output token => no TPOT, even once finish is recorded.
        let tracker = RequestTracker::new();
        tracker.record_osl(0);
        tracker.finish_request();
        assert!(tracker.tpot_ms().is_none());
    }

    #[test]
    fn tpot_ms_denominator_excludes_first_token() {
        // Anchor the tracker at decode start so total_time_ms is the decode span
        // plus only a tiny local bookkeeping interval. This keeps the ratio
        // assertion independent of pre-decode scheduler jitter on loaded CI.
        let decode_start = Instant::now();
        let tracker = RequestTracker::new_at(decode_start);
        tracker.begin_decode_phase();
        thread::sleep(Duration::from_millis(30));
        tracker.record_osl(4);
        tracker.finish_request();

        let decode_total = tracker.total_time_ms().unwrap();
        let tpot = tracker.tpot_ms().unwrap();
        assert!(
            tpot >= decode_total / 3.5 && tpot <= decode_total / 2.5,
            "TPOT should be ~decode/(osl-1)=decode/3, got {tpot} (decode_total {decode_total})"
        );
    }

    #[test]
    fn tpot_ms_counts_multi_token_commits_not_chunks() {
        // Denominator tracks delivered tokens, not the number of commits.
        let by_chunks = RequestTracker::new();
        by_chunks.begin_decode_phase();
        by_chunks.record_osl(2);
        thread::sleep(Duration::from_millis(20));
        by_chunks.record_osl(5);
        by_chunks.finish_request();

        assert_eq!(by_chunks.osl_tokens(), 5);
        let tpot = by_chunks.tpot_ms().unwrap();
        let total = by_chunks.total_time_ms().unwrap();
        assert!(
            tpot <= total / 3.0,
            "TPOT must divide by osl-1=4, not the commit count; got {tpot} (total {total})"
        );
    }

    #[test]
    fn total_time_ms() {
        let tracker = RequestTracker::new();
        thread::sleep(Duration::from_millis(10));
        tracker.finish_request();

        let total = tracker.total_time_ms().unwrap();
        assert!(
            total >= 5.0,
            "total time should be at least 5ms, got {total}"
        );
    }

    #[test]
    fn phase_spans_track_lifecycle_with_subscriber() {
        // A bare registry assigns span ids, so `Span::id()` is `Some` and the
        // tracker opens/closes real phase spans.
        tracing::subscriber::with_default(tracing_subscriber::registry(), || {
            let parent = tracing::info_span!("max.generate");
            assert!(parent.id().is_some(), "registry should assign a span id");

            let tracker = RequestTracker::new();
            assert!(tracker.phase_span_id().is_none(), "no phase before parent");

            // Parent recorded → queue phase opens.
            tracker.begin_queue_phase(parent);
            assert!(tracker.phase_span_id().is_some(), "queue phase open");

            // queue → prefill → decode, each keeps a phase span open.
            assert!(tracker.begin_prefill_phase());
            assert!(tracker.phase_span_id().is_some(), "prefill phase open");
            tracker.begin_decode_phase();
            assert!(tracker.phase_span_id().is_some(), "decode phase open");

            // finish closes the final phase; idempotent on repeat.
            tracker.finish_request();
            assert!(tracker.phase_span_id().is_none(), "phase closed at finish");
            tracker.finish_request();
            assert!(tracker.phase_span_id().is_none(), "close is idempotent");
        });
    }

    #[test]
    fn phase_transitions_are_safe_without_subscriber() {
        // No subscriber → spans have no id → no phase spans are opened, and the
        // boundary transitions must still not panic.
        let tracker = RequestTracker::new();
        tracker.begin_queue_phase(tracing::info_span!("max.generate"));
        assert!(tracker.phase_span_id().is_none());
        assert!(tracker.begin_prefill_phase());
        tracker.begin_decode_phase();
        tracker.finish_request();
        assert!(tracker.phase_span_id().is_none());
    }
}
