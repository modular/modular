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
//! Speculative-decode step spans (OTLP), so the host-side phase breakdown the
//! `engine::spec_timing` log shows also lands in Datadog, next to the batch's
//! kernels. Two levels:
//!
//! - `max.spec.step` — one per executed spec step, covering its real host
//!   window and parented (remotely) to the batch's `max.batch.construct` span,
//!   the same join key the kineto kernel spans use.
//! - `max.spec.<phase>` — `build_input` / `execute` / `parse_output` /
//!   `teardown`, nested under the step, one per region the spec-timing log
//!   measures.
//!
//! Volume-gated on `ReadyBatch::sampled`
//! (the same kernel-trace opt-in the kernel spans ride), so normal serving pays
//! nothing. Only the batch→step parent link needs the OpenTelemetry bridge; span
//! creation is plain `tracing`, so the non-`otel` build still compiles and is a
//! cheap no-op (no exporter is installed there).

use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
};

use opentelemetry::trace::SpanContext;

/// Bound on retained `batch_id -> parent SpanContext` entries. Each is looked
/// up by the executor within the same step that stashed it, so a small cap is
/// ample; the oldest (smallest `batch_id`) entries evict first.
const MAX_PARENTS: usize = 4096;

static PARENTS: OnceLock<Mutex<BTreeMap<u64, SpanContext>>> = OnceLock::new();

fn parents() -> &'static Mutex<BTreeMap<u64, SpanContext>> {
    PARENTS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Stash a sampled batch's `max.batch.construct` span context, keyed by
/// `batch_id`, so a later spec step can parent its phase spans under the batch
/// trace. Called by the scheduler for sampled batches only. No-op for an
/// invalid context (the non-`otel` build, where nothing exports anyway).
pub fn record_batch_parent(batch_id: u64, ctx: SpanContext) {
    if !ctx.is_valid() {
        return;
    }
    let mut map = parents()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    while map.len() >= MAX_PARENTS {
        let Some((&oldest, _)) = map.iter().next() else {
            break;
        };
        map.remove(&oldest);
    }
    map.insert(batch_id, ctx);
}

/// Take (and remove) a batch's stashed parent context. Consumed on lookup: a
/// step is parented to its batch exactly once, so removing the entry frees it
/// eagerly and prevents a reused/wrapped `batch_id` from picking up a stale
/// parent. Batches that are never looked up (sampled but not a spec step) fall
/// back to the size-bounded eviction in [`record_batch_parent`].
#[cfg(feature = "otel")]
fn take_batch_parent(batch_id: u64) -> Option<SpanContext> {
    parents()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&batch_id)
}

/// A spec step's phase, one per region the `engine::spec_timing` log measures.
#[derive(Clone, Copy, Debug)]
pub enum SpecPhase {
    /// Build/update the fused-graph input map (uploads + wiring).
    BuildInput,
    /// The model forward (`execute_model_with` / graph replay).
    Execute,
    /// Parse the output tensors back to host (sync wait + D2H copies).
    ParseOutput,
    /// Free the per-step GPU tensors + maps.
    Teardown,
}

/// RAII guard for a `max.spec.step` span, entered on the engine loop thread so the
/// phase spans opened via [`SpecStepTrace::phase`] nest under it. Dropped at the
/// end of the step, closing the span (its duration is the step's host window).
pub struct SpecStepTrace {
    _step: tracing::span::EnteredSpan,
}

impl SpecStepTrace {
    /// Open and enter a phase span nested under the step. Created while the step
    /// is the current span, so it takes the step as its parent, then entered so
    /// it is active for the phase; hold the returned guard for the phase's
    /// duration and drop it at the end (which closes and, on the `otel` build,
    /// exports the span with the phase's real duration).
    pub fn phase(&self, phase: SpecPhase) -> tracing::span::EnteredSpan {
        let span = match phase {
            SpecPhase::BuildInput => tracing::info_span!("max.spec.build_input"),
            SpecPhase::Execute => tracing::info_span!("max.spec.execute"),
            SpecPhase::ParseOutput => tracing::info_span!("max.spec.parse_output"),
            SpecPhase::Teardown => tracing::info_span!("max.spec.teardown"),
        };
        span.entered()
    }
}

/// Open the `max.spec.step` parent span for a spec step on batch `batch_id`
/// (`kind` is `"decode"` or `"prefill"`), parented to the batch's
/// `max.batch.construct` span. The caller gates this on `ReadyBatch::sampled`,
/// so it only fires for kernel-traced batches. An unmapped batch (parent
/// evicted, or non-`otel`) yields a root step span rather than dropping it.
#[must_use]
pub fn open_step(batch_id: u64, kind: &'static str) -> SpecStepTrace {
    let span = tracing::info_span!(
        "max.spec.step",
        max.batch.id = i64::try_from(batch_id).unwrap_or(-1),
        max.batch.type = kind,
    );
    set_batch_parent(&span, batch_id);
    SpecStepTrace {
        _step: span.entered(),
    }
}

#[cfg(feature = "otel")]
fn set_batch_parent(span: &tracing::Span, batch_id: u64) {
    use opentelemetry::trace::TraceContextExt as _;
    use tracing_opentelemetry::OpenTelemetrySpanExt as _;

    if let Some(sc) = take_batch_parent(batch_id) {
        let _ = span.set_parent(opentelemetry::Context::new().with_remote_span_context(sc));
    }
}

#[cfg(not(feature = "otel"))]
#[allow(clippy::needless_pass_by_value)]
fn set_batch_parent(_span: &tracing::Span, _batch_id: u64) {}
