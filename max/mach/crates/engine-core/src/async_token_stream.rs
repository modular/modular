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
//! Lock-free SPSC token-stream channel from scheduler to caller.
//!
//! Modeled on the C++ prototype's async token stream, with Rust-native
//! divergences: the lock-free ring keeps the same `Acquire`/`Release` index
//! synchronization, but the C++ `wait()` blocking call is replaced with an
//! `async fn pop()` backed by [`tokio::sync::Notify`] (so consumers integrate
//! with the tokio scheduler instead of a `std::thread` condvar), pushes return
//! typed `Full`/`Closed` errors, closed streams reject further pushes, and a
//! terminal [`StreamError`] can be surfaced to the consumer.
//!
//! Producer side stays usable from any thread (`push_token`,
//! `mark_done` are non-async and never block). Consumer side:
//!
//! - [`AsyncTokenStream::pop`] — the **primary async API** for gRPC
//!   streaming, CLI loops, and any consumer driven by tokio. Awaits
//!   the next token; resolves to `None` once the stream is closed and
//!   the ring has been fully drained.
//! - [`AsyncTokenStream::try_pop`] — non-blocking single-token pop,
//!   for callers integrating into a custom poll loop or tests that
//!   need sync access.
//! - [`AsyncTokenStream::drain_all`] — drain everything that's
//!   currently buffered (intended for use after `is_done()` is true).

use std::{
    fmt,
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering},
    },
};

use engine_telemetry::metrics::StreamTerminationReason;
use tokio::sync::Notify;

use crate::request::RequestId;

/// Ring slots of a stream built by [`AsyncTokenStream::new`], as every serving
/// path builds them.
pub(crate) const DEFAULT_CAPACITY: usize = 256;

/// Terminal error attached to a stream when the engine force-fails a
/// request instead of completing it normally. Consumers observe it via
/// [`AsyncTokenStream::error`] once the stream is done and drained.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamError {
    /// The request's grammar failed to compile. Client error — maps to
    /// gRPC `INVALID_ARGUMENT` at the service boundary.
    InvalidGrammar(String),
    /// Grammar enforcement failed mid-generation (mask computation
    /// error or a dead parser state). Engine terminated the sequence
    /// rather than continue unconstrained.
    GrammarEnforcementFailed(String),
    /// Grammar still compiling after the engine's park budget. Server-side
    /// exhaustion, not a bad grammar, so it maps to `RESOURCE_EXHAUSTED`.
    GrammarCompileTimeout(u64),
    /// The request was cancelled (client disconnect or the service closed
    /// the stream at its output cap). Maps to gRPC `CANCELLED` (DISTINF-199).
    Cancelled,
    /// The consumer drained the stream too slowly and its bounded ring filled,
    /// so the engine terminated the request rather than silently drop tokens.
    /// Maps to gRPC `RESOURCE_EXHAUSTED` (DISTINF-200).
    SlowConsumer,
    /// The request repeatedly failed to extend its KV allocation and self-
    /// preempted without any intervening forward progress (its footprint
    /// cannot fit the current KV working set). Maps to gRPC
    /// `RESOURCE_EXHAUSTED`.
    KvAdmissionExhausted,
    /// KV cache pressure is above the backpressure threshold and this request
    /// cannot fit in the remaining headroom. Distinct from
    /// [`Self::KvAdmissionExhausted`]: this is an early, cheap head-of-queue
    /// reject rather than a late extend-OOM failure. Maps to gRPC
    /// `RESOURCE_EXHAUSTED` so orchestrators may redispatch to another replica.
    KvPressureOverloaded(String),
    /// An active decoder produced no token within
    /// `Config::decode_stall_timeout_secs`. Engine-side fault, not a client
    /// error. Maps to gRPC `INTERNAL`.
    DecodeStalled(String),
    /// The request's KV footprint exceeds a pool's *total* capacity, so unlike
    /// [`Self::KvAdmissionExhausted`] no wait or eviction can admit it. Maps to
    /// gRPC `FAILED_PRECONDITION`.
    KvFootprintUnservable(String),
    /// The sampler produced nothing streamable for a row: no usable token, or
    /// an id outside the vocabulary. Maps to gRPC `INTERNAL`.
    NumericalError(String),
    /// Execution or media finalization failed for this request. No successful
    /// result is published; the scheduler releases it. Maps to gRPC `INTERNAL`.
    ExecutionFailed(String),
    /// The executor found the request invalid at prefill, before any stage
    /// ran on it: something admission cannot see without decoding, such as
    /// keyframe image bytes that do not decode. Client error — maps to gRPC
    /// `INVALID_ARGUMENT`.
    InvalidRequest(String),
    /// A media item's wire-supplied `content_key` maps to a cached vision
    /// embedding whose row count disagrees with this request's placeholder
    /// run — the client reused one key for different images. Client error —
    /// maps to gRPC `INVALID_ARGUMENT`.
    MediaContentKeyMismatch(String),
    /// One prefill chunk of the request carries more image-embedding rows
    /// than the executor's persistent inject buffer
    /// (`Config::max_image_embedding_rows`) can hold, so it can never be
    /// scheduled at this engine configuration. Maps to gRPC
    /// `INVALID_ARGUMENT`.
    VisionRowsExceedCapacity(String),
    /// The request carries an image whose
    /// [`EmbeddingSource::Pull`](crate::request::EmbeddingSource::Pull) the
    /// executor cannot resolve — the disaggregated pull path is declared but
    /// not implemented. Rejected at prefill admission (the executor-side
    /// alternative is a panic on the thread owning the runtime context).
    /// Unreachable from the wire (media ingest only produces `Patches`);
    /// guards in-process submitters. Maps to gRPC `UNIMPLEMENTED`.
    EmbeddingPullUnsupported(String),
    /// An encoder-only engine reached prefill with an image that still needs
    /// its vision tower, which it never runs. Ingest refuses such images
    /// first, so this is a backstop. Maps to `FAILED_PRECONDITION`.
    MediaUnpulled(String),
    /// A pipeline prefill engine refused the request for capacity after its
    /// stream existed (once its arrival-time lookup priced it) and before any
    /// compute. Maps to `RESOURCE_EXHAUSTED` with the same `mach-*` metadata
    /// as a refusal at submission, carried in the trailers.
    PrefillRefused(crate::engine_handle::PrefillRefusal),
}

impl StreamError {
    /// A property of the variant, not of the site that raised it, so two
    /// callers cannot label the same failure differently.
    #[must_use]
    pub fn termination_reason(&self) -> StreamTerminationReason {
        match self {
            Self::SlowConsumer => StreamTerminationReason::Backpressure,
            Self::NumericalError(_) => StreamTerminationReason::Numerical,
            Self::GrammarEnforcementFailed(_) => StreamTerminationReason::GrammarEnforcementFailed,
            Self::Cancelled
            | Self::InvalidGrammar(_)
            | Self::GrammarCompileTimeout(_)
            | Self::KvAdmissionExhausted
            | Self::KvPressureOverloaded(_)
            | Self::KvFootprintUnservable(_)
            | Self::DecodeStalled(_)
            | Self::MediaContentKeyMismatch(_)
            | Self::VisionRowsExceedCapacity(_)
            | Self::EmbeddingPullUnsupported(_)
            | Self::MediaUnpulled(_)
            | Self::PrefillRefused(_)
            | Self::ExecutionFailed(_)
            | Self::InvalidRequest(_) => StreamTerminationReason::Closed,
        }
    }
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGrammar(msg) => write!(f, "invalid grammar: {msg}"),
            Self::GrammarEnforcementFailed(msg) => write!(f, "grammar enforcement failed: {msg}"),
            Self::GrammarCompileTimeout(secs) => {
                write!(f, "grammar compilation timed out after {secs}s")
            }
            Self::Cancelled => write!(f, "request cancelled"),
            Self::SlowConsumer => write!(f, "stream consumer too slow; output buffer full"),
            Self::KvAdmissionExhausted => write!(
                f,
                "KV cache cannot admit this request under current load after repeated extend-OOM preemption"
            ),
            Self::KvPressureOverloaded(msg) => {
                write!(f, "KV cache pressure overloaded: {msg}")
            }
            Self::DecodeStalled(msg) => write!(f, "decode stalled: {msg}"),
            Self::KvFootprintUnservable(msg) => {
                write!(f, "request cannot fit this replica's KV cache: {msg}")
            }
            Self::NumericalError(msg) => write!(f, "numerical failure in sampling: {msg}"),
            Self::ExecutionFailed(msg) => write!(f, "forward pass could not be collected: {msg}"),
            Self::InvalidRequest(msg) => write!(f, "invalid request: {msg}"),
            Self::MediaContentKeyMismatch(msg) => {
                write!(f, "media content_key mismatch: {msg}")
            }
            Self::VisionRowsExceedCapacity(msg) => {
                write!(f, "vision rows exceed engine capacity: {msg}")
            }
            Self::EmbeddingPullUnsupported(msg) => {
                write!(f, "embedding pull source not implemented: {msg}")
            }
            Self::MediaUnpulled(msg) => write!(f, "image needs a local encode: {msg}"),
            Self::PrefillRefused(refusal) => refusal.fmt(f),
        }
    }
}

/// SPSC ring buffer delivering tokens from a producer (the scheduler
/// thread or task) to a consumer (the gRPC streaming task / CLI loop).
///
/// `Send + Sync` via internal atomics — wrap in `Arc` for sharing
/// across the scheduler tokio task and the gRPC streaming task.
pub struct AsyncTokenStream {
    id: RequestId,
    capacity: usize,
    buffer: Box<[AtomicI64]>,

    // Separate cache lines to avoid false sharing between producer and
    // consumer counters. Matches C++ `alignas(64)` on `writeIdx_` and
    // `readIdx_`.
    write_idx: CacheLine<AtomicUsize>,
    read_idx: CacheLine<AtomicUsize>,
    done: AtomicBool,

    /// Terminal error, set at most once by the producer via
    /// [`Self::fail`] before the stream is marked done.
    error: OnceLock<StreamError>,

    /// Consumer wake-up. Replaces the C++ `std::condition_variable`.
    notify: Notify,
}

/// Reason a producer could not push a token into an [`AsyncTokenStream`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushTokenError {
    /// The stream has already been closed with [`AsyncTokenStream::mark_done`].
    Closed,
    /// The ring buffer is full; retrying may succeed after the consumer drains.
    Full,
}

#[repr(align(64))]
struct CacheLine<T>(T);

impl AsyncTokenStream {
    /// Create a stream with the default capacity (256 tokens). This bound is
    /// the backpressure watermark: under normal delivery only a handful of
    /// tokens are ever buffered, so a full ring means the consumer failed to
    /// keep pace long enough to fill it, and the request is terminated with
    /// [`StreamError::SlowConsumer`] rather than silently dropping tokens
    /// (DISTINF-200).
    #[must_use]
    pub fn new(id: RequestId) -> Self {
        Self::with_capacity(id, DEFAULT_CAPACITY)
    }

    /// Create a stream with an explicit ring capacity.
    #[must_use]
    pub fn with_capacity(id: RequestId, capacity: usize) -> Self {
        assert!(capacity > 0, "AsyncTokenStream capacity must be > 0");
        let buffer = (0..capacity)
            .map(|_| AtomicI64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            id,
            capacity,
            buffer,
            write_idx: CacheLine(AtomicUsize::new(0)),
            read_idx: CacheLine(AtomicUsize::new(0)),
            done: AtomicBool::new(false),
            error: OnceLock::new(),
            notify: Notify::new(),
        }
    }

    /// The request ID associated with this stream.
    #[must_use]
    pub fn id(&self) -> RequestId {
        self.id
    }

    // -- Producer API (scheduler side, single producer) ---------------------
    //
    // SPSC contract: at most ONE thread/task may call `push_token` or
    // `mark_done` for the lifetime of the stream. The `&self` receiver
    // is what lets the scheduler hold the stream through `Arc`, but the
    // memory-ordering protocol below is SPSC, not MPMC. Calling these
    // from multiple producers concurrently is a logic bug — the index
    // arithmetic is not race-free under multi-producer access even
    // though every individual load/store is atomic.

    /// Push a token into the stream.
    ///
    /// Divergence from C++: `AsyncTokenStream.h`'s `pushToken` does not
    /// check `done_`, so a buggy producer can publish tokens after
    /// `markDone()` that no normal consumer will drain (the C++ usage
    /// pattern treats `isDone() == true && tryPopToken() == nullopt`
    /// as terminal). Rust rejects post-`mark_done` pushes outright —
    /// this is safe under the SPSC contract because the single
    /// producer cannot race with itself.
    ///
    /// Returns [`PushTokenError::Closed`] if the stream is already
    /// closed via [`Self::mark_done`], or [`PushTokenError::Full`] if
    /// the ring has no space. In normal operation the consumer drains
    /// fast enough that the full-ring case never happens; callers may
    /// retry only that case.
    pub fn push_token(&self, token: i64) -> Result<(), PushTokenError> {
        if self.done.load(Ordering::Acquire) {
            return Err(PushTokenError::Closed);
        }
        let w = self.write_idx.0.load(Ordering::Relaxed);
        let r = self.read_idx.0.load(Ordering::Acquire);
        if w.wrapping_sub(r) >= self.capacity {
            return Err(PushTokenError::Full);
        }
        // Relaxed slot store; the Release on write_idx below publishes it.
        self.buffer[w % self.capacity].store(token, Ordering::Relaxed);
        self.write_idx.0.store(w.wrapping_add(1), Ordering::Release);
        self.notify.notify_one();
        Ok(())
    }

    /// Tokens the ring can take right now, for a producer about to push a burst.
    ///
    /// A lower bound, which is the safe direction: the consumer only ever
    /// drains, so the real figure can grow after this returns but never shrink.
    /// Producer-side only, under the same SPSC contract as [`Self::push_token`].
    #[must_use]
    pub fn remaining_capacity(&self) -> usize {
        let w = self.write_idx.0.load(Ordering::Relaxed);
        let r = self.read_idx.0.load(Ordering::Acquire);
        self.capacity.saturating_sub(w.wrapping_sub(r))
    }

    /// Mark the stream as complete. No more tokens will be pushed.
    pub fn mark_done(&self) {
        self.done.store(true, Ordering::Release);
        self.notify.notify_one();
    }

    /// Terminate the stream with an error. Sets the terminal error
    /// (first call wins) and marks the stream done. Buffered tokens
    /// remain drainable; consumers must check [`Self::error`] after the
    /// stream drains to distinguish failure from normal completion.
    pub fn fail(&self, err: StreamError) {
        let _ = self.error.set(err);
        self.mark_done();
    }

    // -- Consumer API (caller side, single consumer) ------------------------
    //
    // SPSC contract: at most ONE thread/task may call `try_pop`,
    // `pop`, or `drain_all` for the lifetime of the stream. Same
    // reasoning as the producer side — the index arithmetic relies on
    // single-consumer ordering.

    /// Try to pop the next token. Returns `None` if the ring is empty.
    ///
    /// Divergence from C++: `AsyncTokenStream.h`'s `tryPopToken` tests
    /// emptiness with `r >= w`, which silently misclassifies once
    /// `write_idx` wraps past `usize::MAX` (theoretical at 64-bit; only
    /// practical at 32-bit). The ring's fullness check already uses
    /// `wrapping_sub`; the Rust port uses the same for emptiness so
    /// the two checks remain symmetric under wraparound.
    #[must_use]
    pub fn try_pop(&self) -> Option<i64> {
        let r = self.read_idx.0.load(Ordering::Relaxed);
        let w = self.write_idx.0.load(Ordering::Acquire);
        if w.wrapping_sub(r) == 0 {
            return None;
        }
        let token = self.buffer[r % self.capacity].load(Ordering::Relaxed);
        self.read_idx.0.store(r.wrapping_add(1), Ordering::Release);
        Some(token)
    }

    /// True if the producer has called [`Self::mark_done`].
    ///
    /// Note: there may still be unconsumed tokens in the ring after
    /// this returns `true`. Drain with [`Self::try_pop`].
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    /// Terminal error set via [`Self::fail`], or `None` when the stream
    /// completed (or is still running) without error.
    #[must_use]
    pub fn error(&self) -> Option<&StreamError> {
        self.error.get()
    }

    /// Await the next token. Resolves to `Some(token)` when a token is
    /// available, or `None` once the stream is marked done and the ring
    /// has been fully drained.
    ///
    /// Replaces the C++ `wait()` + `tryPopToken()` pair with a single
    /// async call backed by `tokio::sync::Notify`.
    pub async fn pop(&self) -> Option<i64> {
        loop {
            if let Some(token) = self.try_pop() {
                return Some(token);
            }
            if self.is_done() {
                return self.try_pop();
            }
            // Build the notified future *before* re-checking — this
            // avoids the lost-wakeup race where a `notify_one()`
            // between our last check and our `.await` would otherwise
            // not be observed.
            let notified = self.notify.notified();
            if let Some(token) = self.try_pop() {
                return Some(token);
            }
            if self.is_done() {
                return self.try_pop();
            }
            notified.await;
        }
    }

    /// Drain all remaining tokens into a `Vec`. Intended for use after
    /// [`Self::is_done`] returns `true`.
    #[must_use]
    pub fn drain_all(&self) -> Vec<i64> {
        let mut tokens = Vec::new();
        while let Some(t) = self.try_pop() {
            tokens.push(t);
        }
        tokens
    }
}

impl fmt::Debug for AsyncTokenStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncTokenStream")
            .field("id", &self.id)
            .field("capacity", &self.capacity)
            .field("write_idx", &self.write_idx.0.load(Ordering::Relaxed))
            .field("read_idx", &self.read_idx.0.load(Ordering::Relaxed))
            .field("done", &self.done.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}
