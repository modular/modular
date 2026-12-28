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
//! Distributed-trace context propagation for tonic gRPC services.
//!
//! Shared across engine crates that host a gRPC service and want inbound spans
//! nested under the caller's W3C distributed trace. The extraction machinery is
//! only compiled under the `otel` feature — the build that installs a
//! propagator and exports spans; otherwise [`attach_remote_parent`] is a no-op
//! and [`metadata_str`] remains available for plain header reads.

use tonic::metadata::MetadataMap;

/// Read a gRPC metadata value as a UTF-8 string, if present and valid.
#[must_use]
pub fn metadata_str<'a>(metadata: &'a MetadataMap, key: &str) -> Option<&'a str> {
    metadata.get(key).and_then(|v| v.to_str().ok())
}

/// Adapts a tonic [`MetadataMap`] to OpenTelemetry's [`Extractor`] so the global
/// text-map propagator can read the caller's W3C `traceparent` (and
/// `tracestate`) from inbound gRPC metadata.
///
/// [`Extractor`]: opentelemetry::propagation::Extractor
#[cfg(feature = "otel")]
struct MetadataExtractor<'a>(&'a MetadataMap);

#[cfg(feature = "otel")]
impl opentelemetry::propagation::Extractor for MetadataExtractor<'_> {
    fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).and_then(|v| v.to_str().ok())
    }

    fn keys(&self) -> Vec<&str> {
        self.0
            .iter()
            .filter_map(|kv| match kv {
                tonic::metadata::KeyAndValueRef::Ascii(k, _) => Some(k.as_str()),
                tonic::metadata::KeyAndValueRef::Binary(_, _) => None,
            })
            .collect()
    }
}

/// Attach the caller's remote trace context (extracted from gRPC metadata) as
/// the parent of `span` and record the effective `trace_id`, so a service's
/// spans nest under the client's distributed trace. No-op unless built with the
/// `otel` feature — the only build that installs a propagator and exports spans.
#[cfg(feature = "otel")]
pub fn attach_remote_parent(span: &tracing::Span, metadata: &MetadataMap) {
    use opentelemetry::trace::TraceContextExt as _;
    use tracing_opentelemetry::OpenTelemetrySpanExt as _;

    let parent_cx = opentelemetry::global::get_text_map_propagator(|propagator| {
        propagator.extract(&MetadataExtractor(metadata))
    });
    let _ = span.set_parent(parent_cx);
    // Effective trace-id: inherited from the caller when a `traceparent` was
    // present, otherwise this span's freshly-minted trace-id.
    let trace_id = span.context().span().span_context().trace_id();
    span.record("trace_id", tracing::field::display(trace_id));
}

#[cfg(not(feature = "otel"))]
#[allow(clippy::needless_pass_by_value)]
pub fn attach_remote_parent(_span: &tracing::Span, _metadata: &MetadataMap) {}
