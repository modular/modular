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
//! The cross-thread half of request bookkeeping: what a submitter, a canceller
//! or a poller on another thread shares with the scheduler.
//!
//! - [`RequestManager::enqueue`] / [`RequestManager::try_enqueue`] push to the
//!   incoming queue, which the scheduler drains into its
//!   [`crate::requests::Requests`] each tick.
//! - [`RequestManager::enqueue_cancel`] pushes to the cancel queue.
//! - [`RequestManager::poll_result`] reads what a finished polling request
//!   left behind.
//! - The decoder import controls and the published decode seats serve the
//!   disaggregation RPCs.
//!
//! Every method is safe from any thread; each queue has its own mutex, and no
//! method holds two at once.

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Instant,
};

use engine_core::{
    EngineError, check_queue_depth,
    disagg::ImportRefusal,
    request::{Request, RequestId},
};
use engine_telemetry::metrics::{
    RequestOrigin, ReservationOutcome, record_disagg_reservation_fast_refusal,
    record_disagg_reservation_outcome,
};
use hashbrown::{HashMap, HashSet};

use crate::{clock::Clock, decode_seats::DecodeSeats, scheduler::kv_observability::LogThrottle};

/// Whether `req`'s KV arrives by a disaggregated import.
pub(crate) fn request_origin(req: &Request) -> RequestOrigin {
    if req.kv_import().is_some() {
        RequestOrigin::Import
    } else {
        RequestOrigin::Local
    }
}

/// Logs an import control the scheduler's full queue refused, at most once a
/// second per control. Call it with the control lock released: the queue
/// fills when the scheduler is behind, and its drain takes the same lock.
fn log_full_control_queue(throttle: &LogThrottle, id: RequestId, control: &'static str) {
    let Some(suppressed) = throttle.admit(control, std::time::Instant::now()) else {
        return;
    };
    tracing::info!(
        target: "engine::kv_reserve",
        request_id = id.0,
        outcome = ReservationOutcome::QueueFull.label(),
        control,
        suppressed,
        "decoder import control refused: the scheduler's control queue is full"
    );
}

#[derive(Debug)]
pub(crate) enum ImportControl {
    Reserve {
        id: RequestId,
        tokens: Vec<i64>,
        max_new_tokens: usize,
        lease: std::time::Duration,
        grammar: Option<crate::grammar_cache::ReservedGrammar>,
        reply: tokio::sync::oneshot::Sender<
            Result<engine_core::disagg::ImportReservation, engine_core::EngineError>,
        >,
    },
    Consume {
        request: Box<Request>,
        token: Vec<u8>,
        reply: tokio::sync::oneshot::Sender<Result<(), engine_core::EngineError>>,
    },
    Release(Vec<u8>),
    Retire {
        token: Vec<u8>,
        reply: tokio::sync::oneshot::Sender<bool>,
    },
}

impl ImportControl {
    /// A release or retirement, which frees a grant's seat when applied.
    pub(crate) fn frees_seat(&self) -> bool {
        matches!(self, Self::Release(_) | Self::Retire { .. })
    }
}

#[derive(Debug, Default)]
struct ImportControls {
    pending: VecDeque<ImportControl>,
    closed: bool,
}

/// How a preempted request is resumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreemptMode {
    /// Keep `generated_tokens` and re-prefill `prompt + generated` to rebuild
    /// KV without resampling — the cheaper, output-stable path (default).
    Recompute,
    /// Clear `generated_tokens` and re-prefill the prompt only. Test-only.
    Restart,
}

/// Saturating, so a double removal cannot wrap the count; debug builds
/// assert instead.
fn leave_waiting(waiting: &AtomicUsize, n: usize) {
    let prev = waiting.try_update(Ordering::Relaxed, Ordering::Relaxed, |w| {
        Some(w.saturating_sub(n))
    });
    debug_assert!(
        matches!(prev, Ok(w) if w >= n),
        "waiting count underflow: a request left the admission queue twice"
    );
}

/// Owns all request state. Pure bookkeeping, no scheduling
/// intelligence.
#[derive(Debug)]
pub struct RequestManager {
    import_controls: Mutex<ImportControls>,
    full_queue_log: LogThrottle,
    fast_refusal_log: LogThrottle,
    /// The scheduler's grammar cache, so a reservation's grammar is screened
    /// on the caller's thread rather than the scheduler's.
    grammar_cache: Mutex<Option<crate::GrammarCache>>,
    // -- Cross-thread queues, each with its own mutex --
    /// Requests submitted via [`Self::enqueue`], awaiting the scheduler's
    /// drain.
    incoming_queue: Mutex<VecDeque<Request>>,
    /// Requests waiting for admission: non-import requests in
    /// `incoming_queue` plus the scheduler's prefill queue. Maintained rather
    /// than counted so `submit`'s `--max-queue-size` check is one atomic load.
    waiting: AtomicUsize,
    /// Finished polling requests' tokens, left by the scheduler's release and
    /// drained by [`Self::poll_result`].
    completed_results: Mutex<HashMap<RequestId, Vec<i64>>>,
    /// Cancellation requests submitted via [`Self::enqueue_cancel`] (any
    /// thread), drained by the scheduler via [`Self::drain_cancellations`]
    /// each tick (DISTINF-199). A `HashSet` so repeated cancels of the same
    /// id are idempotent.
    cancel_queue: Mutex<HashSet<RequestId>>,

    /// Set on an import-role engine, where a whole request draining into the
    /// prefill queue counts under `max.disagg.served_whole_admitted`.
    counts_served_whole: bool,
    /// Stamps every drained request
    /// [`Request::incremental_output`](engine_core::request::Request::incremental_output),
    /// under `--disagg-import-output-reserve=incremental`.
    incremental_output: AtomicBool,
    /// A runtime downgrade of the import output reserve, waiting for the
    /// scheduler's next import drive. Outside `import_controls`, so a full
    /// control queue cannot refuse it.
    output_reserve_downgrade: AtomicBool,
    /// Set on an import-role engine: the decode seats the scheduler publishes
    /// for the reservation RPC.
    decode_seats: Option<DecodeSeats>,
    /// The decision clock: preemption recompute stamps and seat-refusal
    /// deadlines read it, so a scheduler built with a virtual clock keeps one
    /// timeline across its bookkeeping.
    clock: Arc<dyn Clock>,
}

impl Default for RequestManager {
    fn default() -> Self {
        Self {
            import_controls: Mutex::new(ImportControls::default()),
            full_queue_log: LogThrottle::default(),
            fast_refusal_log: LogThrottle::default(),
            grammar_cache: Mutex::new(None),
            incoming_queue: Mutex::new(VecDeque::new()),
            waiting: AtomicUsize::new(0),
            completed_results: Mutex::new(HashMap::new()),
            cancel_queue: Mutex::new(HashSet::new()),
            counts_served_whole: false,
            incremental_output: AtomicBool::new(false),
            output_reserve_downgrade: AtomicBool::new(false),
            decode_seats: None,
            clock: Arc::new(crate::clock::SystemClock),
        }
    }
}

impl RequestManager {
    pub(crate) fn set_grammar_cache(&self, cache: Option<crate::GrammarCache>) {
        *self.grammar_cache.lock().expect("grammar cache lock") = cache;
    }

    /// Queues a decoder reservation for the scheduler. `grammar` is the wire
    /// frame the import will carry.
    ///
    /// The frame is read here, on the caller's thread: it can run to
    /// megabytes, and a full decoder is asked again and again. The import
    /// would be refused for a grammar this engine's compiler already refused,
    /// after its prefill leg ran, so the reservation is refused with that
    /// error instead. A grant starts compiling any other grammar.
    pub fn reserve_kv_import(
        &self,
        id: RequestId,
        tokens: Vec<i64>,
        max_new_tokens: usize,
        lease: std::time::Duration,
        grammar: Option<String>,
    ) -> tokio::sync::oneshot::Receiver<
        Result<engine_core::disagg::ImportReservation, engine_core::EngineError>,
    > {
        let (reply, receiver) = tokio::sync::oneshot::channel();
        let cache = self
            .grammar_cache
            .lock()
            .expect("grammar cache lock")
            .clone();
        let grammar = match (grammar, cache) {
            (Some(grammar), Some(cache)) => match cache.screen_reservation(&grammar) {
                Ok(screened) => screened,
                Err(error) => {
                    let _ = reply.send(Err(engine_core::EngineError::InvalidGrammar(
                        error.to_string(),
                    )));
                    return receiver;
                }
            },
            _ => None,
        };
        let mut controls = self.import_controls.lock().expect("import control lock");
        if controls.closed {
            let _ = reply.send(Err(engine_core::EngineError::EngineLoopStopped));
        } else if controls.pending.len() >= 1024 {
            drop(controls);
            record_disagg_reservation_outcome(ReservationOutcome::QueueFull);
            log_full_control_queue(&self.full_queue_log, id, "reserve");
            let _ = reply.send(Err(engine_core::EngineError::ImportCapacityExhausted(
                ImportRefusal::QueueFull,
            )));
        } else {
            controls.pending.push_back(ImportControl::Reserve {
                id,
                tokens,
                max_new_tokens,
                lease,
                grammar,
                reply,
            });
        }
        receiver
    }

    pub fn consume_kv_import(
        &self,
        mut request: Request,
        token: Vec<u8>,
        reply: tokio::sync::oneshot::Sender<Result<(), engine_core::EngineError>>,
    ) {
        if let Some(tracker) = &request.tracker {
            request.received_at = tracker.request_received();
        }
        let mut controls = self.import_controls.lock().expect("import control lock");
        if controls.closed {
            let _ = reply.send(Err(engine_core::EngineError::EngineLoopStopped));
        } else if controls.pending.len() >= 1024 {
            drop(controls);
            // The reservation was counted `granted`; a second outcome for the
            // same request would break outcomes summing to asks.
            log_full_control_queue(&self.full_queue_log, request.id, "consume");
            let _ = reply.send(Err(engine_core::EngineError::ImportCapacityExhausted(
                ImportRefusal::QueueFull,
            )));
        } else {
            controls.pending.push_back(ImportControl::Consume {
                request: Box::new(request),
                token,
                reply,
            });
        }
    }

    pub fn release_kv_import(&self, token: Vec<u8>) {
        let mut controls = self.import_controls.lock().expect("import control lock");
        if !controls.closed && controls.pending.len() < 1024 {
            self.free_queued();
            controls.pending.push_back(ImportControl::Release(token));
        }
    }

    pub fn retire_kv_import(&self, token: Vec<u8>) -> tokio::sync::oneshot::Receiver<bool> {
        let (reply, receiver) = tokio::sync::oneshot::channel();
        let mut controls = self.import_controls.lock().expect("import control lock");
        if !controls.closed && controls.pending.len() < 1024 {
            self.free_queued();
            controls
                .pending
                .push_back(ImportControl::Retire { token, reply });
        } else {
            let _ = reply.send(false);
        }
        receiver
    }

    pub(crate) fn drain_import_controls(&self) -> Vec<ImportControl> {
        self.import_controls
            .lock()
            .expect("import control lock")
            .pending
            .drain(..)
            .collect()
    }

    pub(crate) fn close_import_controls(&self) {
        let pending = {
            let mut controls = self.import_controls.lock().expect("import control lock");
            // Closing and draining share the enqueue lock so no reply can be
            // stranded after its only consumer exits.
            controls.closed = true;
            std::mem::take(&mut controls.pending)
        };
        for command in pending {
            match command {
                ImportControl::Reserve { reply, .. } => {
                    let _ = reply.send(Err(engine_core::EngineError::EngineLoopStopped));
                }
                ImportControl::Consume { reply, .. } => {
                    let _ = reply.send(Err(engine_core::EngineError::EngineLoopStopped));
                }
                ImportControl::Retire { reply, .. } => {
                    let _ = reply.send(false);
                }
                ImportControl::Release(_) => {}
            }
        }
    }
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads decisions off `clock` instead of the host clock. The scheduler
    /// threads its own clock through so every decision read shares one
    /// timeline; a manager built without one keeps [`SystemClock`].
    #[must_use]
    pub(crate) fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Count the whole requests this manager drains as served whole, for an
    /// import-role engine.
    #[must_use]
    pub(crate) fn counting_served_whole(mut self, on: bool) -> Self {
        self.counts_served_whole = on;
        self
    }

    /// Publish an import-role engine's decode seats, `seats` of them, for
    /// [`Self::decode_occupancy`].
    #[must_use]
    pub(crate) fn publishing_decode_seats(mut self, seats: Option<usize>) -> Self {
        let epoch = self.clock.now();
        self.decode_seats = seats.map(|seats| DecodeSeats::new(seats, epoch));
        self
    }

    /// The decode seats the scheduler last published, summed over replicas.
    /// Any thread; `None` unless this engine imports.
    #[must_use]
    pub fn decode_occupancy(&self) -> Option<engine_core::disagg::DecodeOccupancy> {
        self.decode_seats.as_ref().map(DecodeSeats::occupancy)
    }

    /// Refuses a reservation asked now `no_seat` from the seats the scheduler
    /// last published, without queueing it, and counts the refusal. `None`
    /// when the ask must go to [`Self::reserve_kv_import`]: a seat is free, or
    /// the scheduler would apply a free before deciding it. Any thread. See
    /// `decode_seats` for why such a refusal is the scheduler's own.
    pub fn refuse_kv_import_for_seats(&self) -> Option<engine_core::disagg::DecodeOccupancy> {
        let now = self.clock.now();
        let occupancy = self.decode_seats.as_ref()?.settled_full(now)?;
        record_disagg_reservation_outcome(ReservationOutcome::NoSeat);
        record_disagg_reservation_fast_refusal();
        if let Some(suppressed) = self.fast_refusal_log.admit("no_seat", now) {
            tracing::info!(
                target: "engine::kv_reserve",
                outcome = ReservationOutcome::NoSeat.label(),
                busy = occupancy.busy,
                seats = occupancy.seats,
                suppressed,
                "decoder reservation refused from its published seats, without the scheduler"
            );
        }
        Some(occupancy)
    }

    /// Scheduler thread: publishes the busy decode seats and the earliest
    /// deadline among the grants they count.
    pub(crate) fn publish_decode_seats(&self, busy: usize, earliest_grant: Option<Instant>) {
        if let Some(seats) = &self.decode_seats {
            seats.publish(busy, earliest_grant);
        }
    }

    /// Scheduler thread, after publishing the drain that applied `n` queued
    /// releases and retirements.
    pub(crate) fn decode_frees_published(&self, n: usize) {
        if let Some(seats) = &self.decode_seats {
            seats.frees_published(n);
        }
    }

    /// Whether the scheduler publishes decode seats.
    pub(crate) fn publishes_decode_seats(&self) -> bool {
        self.decode_seats.is_some()
    }

    fn free_queued(&self) {
        if let Some(seats) = &self.decode_seats {
            seats.free_queued();
        }
    }

    /// Price every request this manager drains from now on at the flat
    /// output budget. A request a grant already stamped keeps its stamp.
    #[must_use]
    pub(crate) fn pricing_incremental_output(self, on: bool) -> Self {
        self.set_pricing_incremental_output(on);
        self
    }

    /// [`Self::pricing_incremental_output`] on a running manager.
    pub(crate) fn set_pricing_incremental_output(&self, on: bool) {
        self.incremental_output.store(on, Ordering::Relaxed);
    }

    /// Ask the scheduler to downgrade the import output reserve to `full`
    /// at its next import drive. Safe from any thread; never refused.
    pub fn request_output_reserve_downgrade(&self) {
        self.output_reserve_downgrade.store(true, Ordering::Release);
    }

    /// Whether a downgrade [`Self::request_output_reserve_downgrade`] asked
    /// for is still waiting for a scheduling pass. `pub` only for the
    /// driver's tests.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    #[must_use]
    pub fn output_reserve_downgrade_pending(&self) -> bool {
        self.output_reserve_downgrade.load(Ordering::Acquire)
    }

    /// Takes a downgrade [`Self::request_output_reserve_downgrade`] asked
    /// for.
    pub(crate) fn take_output_reserve_downgrade(&self) -> bool {
        self.output_reserve_downgrade.swap(false, Ordering::Acquire)
    }

    // -- Cross-thread API (any thread) --

    /// Enqueue a new request. Safe from any thread.
    pub fn enqueue(&self, request: Request) {
        self.try_enqueue(request, 0)
            .expect("an uncapped enqueue is never refused");
    }

    /// [`Self::enqueue`] under the `--max-queue-size` cap: refuses `request`
    /// when `max_queue_size` requests already wait (`0` = unbounded). KV
    /// imports are never refused. Submitters serialize on the incoming lock,
    /// so the check and the push are one step and concurrent submits cannot
    /// overshoot the cap. Safe from any thread.
    ///
    /// # Errors
    /// [`EngineError::QueueFull`] at the cap.
    pub fn try_enqueue(
        &self,
        mut request: Request,
        max_queue_size: usize,
    ) -> Result<(), EngineError> {
        let waits = request.kv_import().is_none();
        let mut incoming = self
            .incoming_queue
            .lock()
            .expect("incoming_queue mutex poisoned");
        if waits {
            check_queue_depth(self.waiting.load(Ordering::Relaxed), max_queue_size)?;
        }
        if let Some(tracker) = &request.tracker {
            request.received_at = tracker.request_received();
        }
        incoming.push_back(request);
        if waits {
            self.waiting.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Requests waiting for admission, the depth `--max-queue-size` caps:
    /// accepted (in the incoming queue, KV imports excluded) or in the
    /// prefill queue, but not yet activated into a batch. Requests that
    /// chunked prefill or preemption put back in the prefill queue count too.
    /// One relaxed load; safe from any thread.
    #[must_use]
    pub fn waiting_count(&self) -> usize {
        self.waiting.load(Ordering::Relaxed)
    }

    /// Request cancellation of `id`. Safe from any thread (called by the
    /// gRPC service on client disconnect / output cap). Idempotent — the
    /// scheduler drains and applies these via [`Self::drain_cancellations`].
    pub fn enqueue_cancel(&self, id: RequestId) {
        self.cancel_queue
            .lock()
            .expect("cancel_queue mutex poisoned")
            .insert(id);
    }

    /// Drain the pending cancellations. Scheduler-thread only.
    pub fn drain_cancellations(&self) -> Vec<RequestId> {
        self.cancel_queue
            .lock()
            .expect("cancel_queue mutex poisoned")
            .drain()
            .collect()
    }

    /// The cancellations [`Self::drain_cancellations`] has not taken yet.
    /// Scheduler-thread only.
    pub(crate) fn pending_cancellations(&self) -> HashSet<RequestId> {
        self.cancel_queue
            .lock()
            .expect("cancel_queue mutex poisoned")
            .clone()
    }

    /// Remove a request still sitting in the incoming queue (not yet drained
    /// to the prefill queue), returning it if present. Scheduler-thread only;
    /// used by cancellation to catch a request before it is admitted.
    pub fn remove_from_incoming(&self, id: RequestId) -> Option<Request> {
        let mut incoming = self
            .incoming_queue
            .lock()
            .expect("incoming_queue mutex poisoned");
        let pos = incoming.iter().position(|r| r.id == id)?;
        let req = incoming.remove(pos)?;
        if req.kv_import().is_none() {
            leave_waiting(&self.waiting, 1);
        }
        Some(req)
    }

    /// Check if a request is done and retrieve its generated tokens.
    /// Safe from any thread.
    ///
    /// Removes the entry on success — a second call for the same ID
    /// returns `None`.
    pub fn poll_result(&self, id: RequestId) -> Option<Vec<i64>> {
        self.completed_results
            .lock()
            .expect("completed_results mutex poisoned")
            .remove(&id)
    }

    // -- Scheduler-thread half, for [`crate::requests::Requests`] --

    /// Takes every request submitted since the last call.
    pub(crate) fn take_incoming(&self) -> Vec<Request> {
        self.incoming_queue
            .lock()
            .expect("incoming_queue mutex poisoned")
            .drain(..)
            .collect()
    }

    /// Whether any request not yet drained is priced at the flat output
    /// budget.
    pub(crate) fn any_incoming_incremental_output(&self) -> bool {
        self.incoming_queue
            .lock()
            .expect("incoming_queue mutex poisoned")
            .iter()
            .any(|req| req.incremental_output)
    }

    /// Whether drained requests are stamped incremental.
    pub(crate) fn prices_incremental_output(&self) -> bool {
        self.incremental_output.load(Ordering::Relaxed)
    }

    pub(crate) fn counts_served_whole(&self) -> bool {
        self.counts_served_whole
    }

    pub(crate) fn clock(&self) -> &Arc<dyn Clock> {
        &self.clock
    }

    /// `n` requests joined the prefill queue.
    pub(crate) fn enter_waiting(&self, n: usize) {
        self.waiting.fetch_add(n, Ordering::Relaxed);
    }

    /// `n` requests left the prefill queue.
    pub(crate) fn leave_waiting(&self, n: usize) {
        leave_waiting(&self.waiting, n);
    }

    /// Keeps a finished polling request's tokens for [`Self::poll_result`].
    pub(crate) fn retain_result(&self, id: RequestId, tokens: Vec<i64>) {
        self.completed_results
            .lock()
            .expect("completed_results mutex poisoned")
            .insert(id, tokens);
    }

    /// Tokens a released polling request left, 0 when it left none.
    pub(crate) fn retained_result_len(&self, id: RequestId) -> usize {
        self.completed_results
            .lock()
            .expect("completed_results mutex poisoned")
            .get(&id)
            .map_or(0, Vec::len)
    }
}
