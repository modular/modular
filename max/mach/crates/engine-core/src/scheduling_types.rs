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
//! Shared value types for the scheduling layer.
//!
//! [`SchedulingState`] is the read-only snapshot the scheduling policy sees;
//! [`SchedulingDecision`] is what it returns. Passing values rather than the
//! scheduler itself is what keeps a policy from mutating engine state.
//!
//! **Scope split with T9:** the m1 plan puts `SchedulingTypes` and
//! `DefaultSchedulingPolicy` together under T9. The Rust port splits
//! them: T8 (`RequestManager`) needs `SchedulingState` and
//! `RequestView` for `snapshot()`, so those value types land here.
//! T9 lands `DefaultSchedulingPolicy` on top of these types. Same
//! pattern as T6 landing `KVCacheInputs` before T11's behavior.

use std::sync::Arc;

use page_hash::PageKey;
use smallvec::SmallVec;

use crate::request::RequestId;

/// Minimal read-only view of a single request for scheduling decisions.
///
/// Avoids exposing raw [`crate::request::Request`] internals (prompt
/// token data, stream handle, mutable state) to policy code. All
/// fields are pre-computed from the underlying request by the
/// scheduler-layer `Requests::snapshot` (in the `engine-sched`
/// crate, landed in T8).
#[derive(Clone, Debug, Default)]
#[allow(clippy::struct_excessive_bools)] // independent per-row facts
pub struct RequestView {
    pub id: RequestId,
    /// Total prompt length in tokens. Used for KV watermark page
    /// estimates.
    pub prompt_token_count: usize,
    /// Unprocessed prompt tokens remaining this step (=
    /// `active_tokens().len()` for a fresh or partially-chunked
    /// prefill request). The policy uses this for token-budget and
    /// chunking decisions.
    pub remaining_prefill_tokens: usize,
    /// Tokens already resident in the KV cache. Used for multi-step
    /// decode remaining-steps calculation.
    pub cached_token_count: usize,
    /// Tokens this row feeds in its next decode step. `0` while it is still in
    /// the prefill queue, where `remaining_prefill_tokens` is the count.
    pub decode_token_count: usize,
    /// Generation budget for this request.
    pub max_new_tokens: usize,
    /// Tokens generated so far, kept across a recompute preemption.
    pub generated_token_count: usize,
    /// [`crate::request::Request::incremental_output`]: admission prices the
    /// row at the flat output budget instead of its cap.
    pub incremental_output: bool,
    /// True if this is a recompute resume (re-prefilling `prompt + generated`
    /// after preemption). The policy chunks these under the prefill-token
    /// budget even when chunked prefill is otherwise off, so a large resume
    /// can't monopolize a prefill step and inflate other requests' TTFT.
    pub recompute: bool,
    /// True once any prompt token has been processed
    /// (`processed_prompt_tokens > 0`) — i.e. this is a mid-flight chunked
    /// prefill, not a fresh arrival.
    pub has_started_prefill: bool,
    /// True if the request has been cancelled (DISTINF-199). Used to exclude a
    /// cancelled in-flight decode row from overlap re-inclusion so it is not
    /// re-dispatched for an extra forward; it terminates at its own retirement.
    pub cancelled: bool,
    /// Chained KV page keys of the prompt's complete pages, computed once per
    /// request exactly as the prefix cache keys them (media included), so two
    /// views share a leading run of keys exactly when the cache would share
    /// those pages.
    ///
    /// `None` until computed. Requests that bypass the prefix cache or lack
    /// media hash spans have an empty key run.
    pub prefix_keys: Option<Arc<[PageKey]>>,
    /// Leading pages of [`Self::prefix_keys`] a claim made now would start
    /// from without computing them: committed in the replica's prefix cache,
    /// copied in from a peer, or loaded from the tier by an answered lookup.
    /// Set by the scheduler for fresh requests only; `0` everywhere else.
    pub resident_prefix_pages: usize,
}

/// One entry in [`SchedulingDecision::prefill_requests`].
///
/// The policy specifies exactly how many tokens to prefill this step,
/// giving it full control over chunking and token-budget enforcement.
#[derive(Clone, Copy, Debug, Default)]
pub struct PrefillEntry {
    pub id: RequestId,
    /// Tokens to feed to the model this step. For a full-prompt
    /// prefill this equals `remaining_prefill_tokens`; for a chunked
    /// step it is smaller.
    pub token_count: usize,
}

/// The logical batch decision returned by the scheduling policy.
///
/// Contains only request IDs and scheduling intent — no GPU data
/// structures. The scheduler translates this into a physical
/// [`crate::ready_batch::ReadyBatch`].
#[derive(Clone, Debug, Default)]
pub struct SchedulingDecision {
    /// Prefill requests ordered by priority. Each entry carries the
    /// exact token count the policy chose for this step (handles
    /// chunking).
    pub prefill_requests: SmallVec<[PrefillEntry; 32]>,
    /// Decode requests ordered by priority (FIFO insertion order by
    /// default). Always populated by the policy regardless of
    /// `allow_mixed_batch` so the scheduler can use this list as a
    /// decode-only fallback when all prefill KV claims fail.
    pub decode_requests: SmallVec<[RequestId; 32]>,
    /// When true the scheduler places prefill and decode sequences in
    /// the same [`crate::ready_batch::ReadyBatch`] (in-flight
    /// batching). When false the scheduler runs prefill-only, falling
    /// back to `decode_requests` if all KV claims fail.
    pub allow_mixed_batch: bool,
    /// Fresh prefill candidates the policy held back this step to let an
    /// earlier request with the same prompt prefix commit it first. The
    /// scheduler uses this to attribute the later cache hit to the deferral.
    pub prefix_deferred: SmallVec<[RequestId; 8]>,
}

/// Read-only snapshot of scheduling state passed to the policy each
/// step. Built by
/// `engine-sched`'s `Requests::snapshot` (T8) on the
/// engine loop.
#[derive(Clone, Debug, Default)]
pub struct SchedulingState {
    /// Requests awaiting prefill, in FIFO arrival order.
    pub prefill_queue: SmallVec<[RequestView; 32]>,
    /// Active decode requests in FIFO insertion order, for
    /// deterministic victim selection.
    pub active_decode_requests: SmallVec<[RequestView; 32]>,
    /// Total active decode requests *including* in-flight dispatched
    /// batches, for the DP prefill hold. NOT
    /// updated when the scheduler filters out in-flight requests from
    /// `prefill_queue` / `active_decode_requests`.
    pub total_active_decode_count: usize,
    /// Decoders still in flight that this tick may not select, so
    /// `active_decode_requests` omits them: under overlap, a grammar row, or a
    /// row whose previous batch ran synchronously, waits for its step to
    /// commit. They are decoding all the same, and admission protects their
    /// KV as it does for any active decoder. Set by the scheduler; `0` from
    /// `snapshot`.
    pub held_out_decode_count: usize,
    /// Prefills dispatched but not yet retired, which `prefill_queue` omits.
    /// Set by the scheduler only when the policy asked for prefix keys; their
    /// pages are not committed until they retire. Empty from `snapshot`.
    pub in_flight_prefills: SmallVec<[RequestView; 4]>,
    /// Tokens per KV page. Used for watermark page-count estimation.
    pub kv_page_size: usize,
    pub max_batch_size: usize,
    /// Model context length, copied into the snapshot so admission hooks can
    /// clip decode-growth reserves without threading the full `Config`.
    pub max_seq_len: usize,
    /// Decode seats held by imports reading their KV or landed and waiting to
    /// join decode. Each becomes a decode row without passing the policy, so
    /// prefill admission counts them as taken. `0` from `snapshot`.
    pub reserved_import_seats: usize,
    /// Prefill tokens this view may schedule when that is less than the
    /// policy's own budget: one data-parallel replica's share of the step.
    /// `None` from `snapshot`.
    pub prefill_token_cap: Option<usize>,
}
