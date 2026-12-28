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
//! Request instrumentation for the generate RPC: span construction, terminal
//! span-attribute recording, and deferred metrics finalization.
//!
//! These helpers are server-specific glue over the reusable primitives in
//! `engine-telemetry` (`trace_context`, `metrics`, `timing`). They live here,
//! rather than in that crate, because they depend on `engine-server` /
//! `engine-core` domain types (`AsyncTokenStream`, `StreamError`).

use std::sync::Arc;

use engine_core::StreamError;
use engine_telemetry::{
    metrics::RequestFinishReason,
    timing::RequestTracker,
    trace_context::{attach_remote_parent, metadata_str},
};
use tracing::info;

/// Drain a stream to completion, then finalize and record its tracker.
///
/// `pop()` only returns `None` after the scheduler calls `finish_request()`,
/// so this guarantees the tracker is finalized before `record_metrics()`.
pub(crate) async fn drain_and_record_metrics(
    stream: Arc<engine_core::AsyncTokenStream>,
    tracker: Arc<RequestTracker>,
    req_id: u64,
    mut generated_count: usize,
    span: tracing::Span,
    finish_reason: RequestFinishReason,
    cancelled: bool,
) {
    while stream.pop().await.is_some() {
        generated_count += 1;
    }
    tracker.record_osl(generated_count);
    engine_telemetry::metrics::record_request_metrics(&tracker, finish_reason);
    record_generate_summary(
        &span,
        &tracker,
        generated_count,
        finish_reason,
        cancelled,
        None,
    );
    let (cached_tokens, computed_tokens) = prompt_token_split(&tracker);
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
}

/// Prefill split of a request's prompt: the tokens served from the prefix
/// cache and the ones the engine had to compute. The two sum to the prompt
/// length, so `computed_tokens` is the reuse a served request actually bought
/// — the number the engine's and the orchestrator's prefix-hit rates disagree
/// on.
pub(crate) fn prompt_token_split(tracker: &RequestTracker) -> (usize, usize) {
    let cached = tracker.cached_prompt_tokens().unwrap_or_default();
    let computed = tracker
        .isl_tokens()
        .unwrap_or_default()
        .saturating_sub(cached);
    (cached, computed)
}

/// Finalize a request's tracker in the background after an early
/// service-layer exit (client disconnect or the `max_new_tokens` cap).
///
/// Both exits `break` out before the producer (scheduler) reaches its own
/// termination — `finish_request()` hasn't necessarily run yet, so calling
/// `record_metrics()` immediately races it and can emit a request with no
/// duration/TPOT. Running the drain off the RPC-serving task — after the
/// client's stream has already closed — waits for real completion without
/// adding client-visible latency.
pub(crate) fn spawn_deferred_metrics(
    stream: Arc<engine_core::AsyncTokenStream>,
    tracker: Arc<RequestTracker>,
    req_id: u64,
    generated_count: usize,
    span: tracing::Span,
    finish_reason: RequestFinishReason,
    cancelled: bool,
) {
    tokio::spawn(drain_and_record_metrics(
        stream,
        tracker,
        req_id,
        generated_count,
        span,
        finish_reason,
        cancelled,
    ));
}

/// Stable, low-cardinality label for a terminal stream error, recorded as the
/// span's `error_kind`. `StreamError` is exhaustive on purpose: new variants
/// break this match at compile time.
pub(crate) fn stream_error_kind(err: &StreamError) -> &'static str {
    match err {
        StreamError::InvalidGrammar(_) => "invalid_grammar",
        StreamError::GrammarEnforcementFailed(_) => "grammar_enforcement_failed",
        StreamError::GrammarCompileTimeout(_) => "grammar_compile_timeout",
        StreamError::Cancelled => "cancelled",
        StreamError::SlowConsumer => "slow_consumer",
        StreamError::KvAdmissionExhausted => "kv_admission_exhausted",
        StreamError::KvPressureOverloaded(_) => "kv_pressure_overloaded",
        StreamError::KvFootprintUnservable(_) => "kv_footprint_unservable",
        StreamError::DecodeStalled(_) => "decode_stalled",
        StreamError::NumericalError(_) => "numerical_error",
        StreamError::ExecutionFailed(_) => "execution_failed",
        StreamError::InvalidRequest(_) => "invalid_request",
        StreamError::MediaContentKeyMismatch(_) => "media_content_key_mismatch",
        StreamError::VisionRowsExceedCapacity(_) => "vision_rows_exceed_capacity",
        StreamError::EmbeddingPullUnsupported(_) => "embedding_pull_unsupported",
        StreamError::MediaUnpulled(_) => "media_unpulled",
        StreamError::PrefillRefused(_) => "prefill_refused",
    }
}

/// Converts a count to the `i64` span attributes are recorded as.
/// tracing-opentelemetry has no `record_u64`, so a `u64`/`usize` field would
/// export as a string; `-1` marks a value too large for `i64`.
fn count_attr<T: TryInto<i64>>(v: T) -> i64 {
    v.try_into().unwrap_or(-1)
}

/// Build the top-level `max.generate` span and populate the attributes known
/// at request entry.
pub(crate) fn build_request_span(
    model: &str,
    metadata: &tonic::metadata::MetadataMap,
    req_id: u64,
    input_tokens: usize,
) -> tracing::Span {
    let span = tracing::info_span!(
        "max.generate",
        model = model,
        x_request_id = metadata_str(metadata, "x-request-id"),
        request_id = count_attr(req_id),
        max.request.id = metadata_str(metadata, "x-request-id"),
        max.request.engine_id = tracing::field::Empty,
        input_tokens = count_attr(input_tokens),
        media_items = tracing::field::Empty,
        image_items = tracing::field::Empty,
        video_items = tracing::field::Empty,
        vision_tokens = tracing::field::Empty,
        requested_max_new_tokens = tracing::field::Empty,
        effective_max_new_tokens = tracing::field::Empty,
        max_seq_len = tracing::field::Empty,
        clamped = tracing::field::Empty,
        trace_id = tracing::field::Empty,
        output_tokens = tracing::field::Empty,
        cached_tokens = tracing::field::Empty,
        computed_tokens = tracing::field::Empty,
        ttft_ms = tracing::field::Empty,
        tpot_ms = tracing::field::Empty,
        finish_reason = tracing::field::Empty,
        cancelled = tracing::field::Empty,
        error_kind = tracing::field::Empty,
    );
    attach_remote_parent(&span, metadata);
    span
}

/// Record accepted request geometry after remaining-context clamping.
pub(crate) fn record_generate_geometry(
    span: &tracing::Span,
    requested_max_new_tokens: usize,
    effective_max_new_tokens: usize,
    max_seq_len: usize,
) {
    span.record(
        "requested_max_new_tokens",
        count_attr(requested_max_new_tokens),
    );
    span.record(
        "effective_max_new_tokens",
        count_attr(effective_max_new_tokens),
    );
    span.record("max_seq_len", count_attr(max_seq_len));
    span.record(
        "clamped",
        effective_max_new_tokens < requested_max_new_tokens,
    );
}

/// Record the request's media composition: wire media-item counts split by
/// modality (a video counts once, not per sampled frame) and the total
/// placeholder tokens its media expands to. All zeros for a text-only request.
pub(crate) fn record_generate_media(
    span: &tracing::Span,
    image_items: usize,
    video_items: usize,
    vision_tokens: u64,
) {
    span.record("media_items", count_attr(image_items + video_items));
    span.record("image_items", count_attr(image_items));
    span.record("video_items", count_attr(video_items));
    span.record("vision_tokens", count_attr(vision_tokens));
}

/// Record the terminal outcome attributes on the request span. Call once, after
/// the tracker has been finalized, so the latencies reflect final values.
pub(crate) fn record_generate_summary(
    span: &tracing::Span,
    tracker: &RequestTracker,
    output_tokens: usize,
    finish_reason: RequestFinishReason,
    cancelled: bool,
    error_kind: Option<&'static str>,
) {
    let finish_label = match finish_reason {
        RequestFinishReason::Stop => "stop",
        RequestFinishReason::Length => "length",
        RequestFinishReason::Cancelled => "cancelled",
        RequestFinishReason::Error => "error",
    };
    engine_telemetry::metrics::record_request_finish(finish_reason, error_kind);
    span.record("output_tokens", count_attr(output_tokens));
    let (cached_tokens, computed_tokens) = prompt_token_split(tracker);
    span.record("cached_tokens", count_attr(cached_tokens));
    span.record("computed_tokens", count_attr(computed_tokens));
    span.record("ttft_ms", tracker.ttft_ms().unwrap_or_default());
    // Request-level TPOT, not a mean of per-chunk inter-token latencies.
    span.record("tpot_ms", tracker.tpot_ms().unwrap_or_default());
    span.record("finish_reason", finish_label);
    span.record("cancelled", cancelled);
    if let Some(kind) = error_kind {
        span.record("error_kind", kind);
    }
}

#[cfg(test)]
mod tests {
    use opentelemetry::{Value, trace::TracerProvider as _};
    use opentelemetry_sdk::trace::{InMemorySpanExporter, SdkTracerProvider};
    use tracing_subscriber::layer::SubscriberExt as _;

    use super::*;

    #[test]
    fn generate_span_exports_counts_as_integers() {
        let exporter = InMemorySpanExporter::default();
        let provider = SdkTracerProvider::builder()
            .with_simple_exporter(exporter.clone())
            .build();
        let subscriber = tracing_subscriber::registry()
            .with(tracing_opentelemetry::layer().with_tracer(provider.tracer("test")));

        tracing::subscriber::with_default(subscriber, || {
            let mut metadata = tonic::metadata::MetadataMap::new();
            metadata.insert("x-request-id", "client-id".parse().unwrap());
            let span = build_request_span("m", &metadata, 7, 46);
            record_generate_geometry(&span, 40, 40, 2048);
            record_generate_media(&span, 2, 1, 300);
            span.record("max.request.engine_id", 3_i64);
            record_generate_summary(
                &span,
                &RequestTracker::new(),
                40,
                RequestFinishReason::Stop,
                false,
                None,
            );
        });
        provider.force_flush().expect("flush");

        let spans = exporter.get_finished_spans().expect("finished spans");
        let generate = spans
            .iter()
            .find(|s| s.name == "max.generate")
            .expect("max.generate exported");
        let attr = |key: &str| {
            generate
                .attributes
                .iter()
                .find(|kv| kv.key.as_str() == key)
                .map(|kv| kv.value.clone())
        };
        assert_eq!(
            attr("max.request.id"),
            Some(Value::String("client-id".into()))
        );
        assert_eq!(
            attr("x_request_id"),
            Some(Value::String("client-id".into()))
        );
        for (key, want) in [
            ("request_id", 7),
            ("max.request.engine_id", 3),
            ("input_tokens", 46),
            ("requested_max_new_tokens", 40),
            ("effective_max_new_tokens", 40),
            ("max_seq_len", 2048),
            ("media_items", 3),
            ("image_items", 2),
            ("video_items", 1),
            ("vision_tokens", 300),
            ("output_tokens", 40),
        ] {
            assert_eq!(attr(key), Some(Value::I64(want)), "{key}");
        }
    }
}
