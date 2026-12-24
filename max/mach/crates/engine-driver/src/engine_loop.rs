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
//! The engine loop: one thread that constructs batches, runs them, and commits
//! the results.
//!
//! [`EngineLoop::spawn`] starts it; [`plain_step`] is one synchronous iteration,
//! shared with `Engine::step` so a step means the same thing on either caller.
//!
//! The loop takes one of two shapes, Overlap or Plain, chosen from executor
//! capability rather than from a mode flag. `Engine::run` documents both and
//! why neither needs a second thread.
//!
//! Each iteration is one [`EngineLoop::turn`], read off the loop's [`Clock`].
//! The engine's thread parks between turns; an offline simulator steps the
//! same turns on a virtual clock ([`EngineLoop::stepped`]), so it runs this
//! loop rather than a copy of it.

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use engine_core::{
    ExecutionResult, RequestId, RuntimeBridge, overlap::LaunchedBatch, phase::Phase,
    ready_batch::ReadyBatch, scope,
};
use engine_sched::{Clock, Scheduler, SystemClock};
use engine_telemetry::metrics::BatchKind;
use smallvec::SmallVec;
use tokio::{
    runtime::Runtime,
    sync::{Notify, mpsc, oneshot},
};
use tracing::{error, info, warn};

/// How long the loop parks when work is queued that the policy could not
/// schedule. Not a spin guard: admission can be unblocked by something that
/// never wakes the loop, and a park listening only on `wake` would sit through
/// it.
const UNSCHEDULABLE_RETRY: Duration = Duration::from_millis(10);

/// How long an idle loop parks between polls of an in-flight offload. Bounds
/// how late a burst's tail registers without costing an idle engine a spin.
const OFFLOAD_POLL_RETRY: Duration = Duration::from_millis(10);

/// How long an idle loop parks while a KV import is reading. A landing has no
/// callback, and this poll interval is on the imported request's TTFT.
const IMPORT_POLL_RETRY: Duration = Duration::from_millis(1);

/// The park timeout, or `None` to block until woken. `None` whenever nothing
/// needs a retry, so an engine with nothing outstanding reaches a real park.
///
/// `kv_wait` is the time left of a lone stuck head's wait on the unified KV
/// manager: every event that can end that wait wakes the loop, so the
/// unschedulable-work retry is replaced by the wait's own deadline instead of
/// re-running a doomed `construct_batch` a hundred times a second.
fn park_deadline(
    watchdog: Option<Duration>,
    has_work: bool,
    saves_pending: bool,
    imports_in_flight: bool,
    kv_wait: Option<Duration>,
) -> Option<Duration> {
    watchdog
        .into_iter()
        .chain((has_work && kv_wait.is_none()).then_some(UNSCHEDULABLE_RETRY))
        .chain(kv_wait)
        .chain(saves_pending.then_some(OFFLOAD_POLL_RETRY))
        .chain(imports_in_flight.then_some(IMPORT_POLL_RETRY))
        .min()
}

/// The loop closure holds several batch structs by value (prev / next
/// `LaunchedBatch`, `RetireResult`) plus the local tokio runtime, so its frame
/// exceeds the 2 MiB default thread stack.
const LOOP_STACK_BYTES: usize = 16 * 1024 * 1024;

fn row_ids(batch: &ReadyBatch) -> SmallVec<[RequestId; 32]> {
    batch.sequences.iter().map(|s| s.id).collect()
}

/// Whether a row `batch` prefills is also a row of `prev`, the launched batch
/// whose forward may still be reading that request's pages, other than the
/// next chunk of a prompt `prev` carries the chunk before.
fn prefill_shares_id_with_prev(batch: &ReadyBatch, prev: Option<&ReadyBatch>) -> bool {
    prev.is_some_and(|prev| {
        batch.sequences.iter().filter(|s| s.is_prefilling).any(|s| {
            prev.sequences.iter().any(|ps| {
                ps.id == s.id
                    && !(ps.is_prefilling
                        && s.cached_token_count == ps.cached_token_count + ps.active_tokens.len())
            })
        })
    })
}

/// The executor plus the runtime handle its calls need, with the lock order in one
/// place: executor first, then runtime bridge, both released before returning so
/// a caller can `advance()` (which takes KV locks) without holding either.
///
/// Shared rather than owned because engine accessors and `shutdown` reach the
/// executor after the loop has started.
pub(crate) struct SharedExecutor {
    exec: Arc<Mutex<Option<Box<dyn engine_core::Executor>>>>,
    rt: Arc<Mutex<Box<dyn RuntimeBridge>>>,
}

impl SharedExecutor {
    pub(crate) fn new(
        exec: Arc<Mutex<Option<Box<dyn engine_core::Executor>>>>,
        rt: Arc<Mutex<Box<dyn RuntimeBridge>>>,
    ) -> Self {
        Self { exec, rt }
    }

    fn with<R>(
        &self,
        f: impl FnOnce(&mut dyn engine_core::Executor, &mut dyn RuntimeBridge) -> R,
    ) -> R {
        let mut exec_guard = self.exec.lock().expect("executor mutex poisoned");
        let exec = exec_guard
            .as_mut()
            .expect("executor missing on loop thread");
        let mut rt_guard = self.rt.lock().expect("rt mutex poisoned");
        f(&mut **exec, &mut **rt_guard)
    }

    fn execute(&self, batch: ReadyBatch) -> ExecutionResult {
        self.with(|exec, rt| exec.execute(rt, batch))
    }

    fn idle_step(&self) -> bool {
        self.with(|exec, rt| exec.idle_step(rt))
    }

    fn launch(
        &self,
        batch: ReadyBatch,
        prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, engine_core::OverlapError> {
        self.with(|exec, rt| exec.launch(rt, batch, prev))
    }

    fn retire(&self, launched: LaunchedBatch) -> engine_core::RetireResult {
        self.with(|exec, rt| exec.retire(rt, launched))
    }

    fn sample_after_masks(
        &self,
        launched: &mut LaunchedBatch,
    ) -> Result<(), engine_core::OverlapError> {
        self.with(|exec, rt| exec.sample_after_masks(rt, launched))
    }

    /// Wait for every device's queued work. The driver calls it before acting
    /// on a retire error, which can leave a forward still reading the rows
    /// the error path fails.
    fn synchronize_devices(&self) {
        self.with(|_, rt| rt.synchronize_devices());
    }
}

/// One synchronous construct → publish masks → execute → commit iteration.
/// `false` means the scheduler had nothing to run.
///
/// This is the whole engine step for an executor without operational
/// overlap. Its grammar masks take the overlap loop's route with nothing in
/// flight: published after the construct, before the step runs.
pub(crate) fn plain_step(exec: &SharedExecutor, sched: &mut Scheduler, clock: &impl Clock) -> bool {
    let Some(batch) = sched.construct_batch() else {
        return false;
    };
    engine_telemetry::metrics::record_batch_pending_reqs(
        sched.num_requests_queued() as u64,
        batch.batch_type().into(),
    );
    sched.publish_grammar_masks();

    let execution = BatchExecution::new(&batch, clock.now());
    let result = exec.execute(batch);
    execution.record(clock.now() - execution.started, &result);
    sched.advance(&result);
    true
}

/// Composition is frozen before dispatch; execution may mutate the batch.
struct BatchExecution {
    batch_id: u64,
    kind: BatchKind,
    prefill_tokens: u64,
    scheduled_decode_tokens: u64,
    /// What each replica runs, for the step log; `None` when it is off.
    loads: Option<crate::step_log::StepLoad>,
    started: Instant,
    /// How long the overlap loop's launch call took.
    launch: Duration,
}

impl BatchExecution {
    fn new(batch: &ReadyBatch, started: Instant) -> Self {
        Self {
            batch_id: batch.batch_id,
            kind: batch.batch_type().into(),
            prefill_tokens: batch.prefill_token_count() as u64,
            scheduled_decode_tokens: batch.decode_token_count() as u64,
            loads: crate::step_log::loads(batch, started),
            started,
            launch: Duration::ZERO,
        }
    }

    fn launched(mut self, launch: Duration) -> Self {
        self.launch = launch;
        self
    }

    fn record(&self, duration: Duration, result: &ExecutionResult) {
        self.record_step(duration, None, result);
    }

    /// Records a step of the overlap loop, whose retire returned at `end`
    /// from `site`.
    fn record_overlapped(
        &self,
        duration: Duration,
        end: Instant,
        site: &str,
        result: &ExecutionResult,
    ) {
        let overlapped = crate::step_log::Overlapped {
            launch: self.launch,
            end,
            retire: site,
        };
        self.record_step(duration, Some(&overlapped), result);
    }

    fn record_step(
        &self,
        duration: Duration,
        overlapped: Option<&crate::step_log::Overlapped<'_>>,
        result: &ExecutionResult,
    ) {
        let ms = duration.as_secs_f64() * 1000.0;
        engine_telemetry::metrics::record_batch_executed(
            self.kind,
            ms,
            self.prefill_tokens,
            self.scheduled_decode_tokens,
        );
        if let Some(loads) = &self.loads {
            crate::step_log::record(self.kind, loads, self.started, duration, overlapped, result);
        }
    }
}

#[derive(Default)]
struct OverlapExecutionTimings {
    pending: SmallVec<[BatchExecution; 2]>,
    previous_completion: Option<Instant>,
}

impl OverlapExecutionTimings {
    fn launched(&mut self, execution: BatchExecution) {
        self.pending.push(execution);
    }

    fn take(&mut self, batch_id: u64) -> Option<BatchExecution> {
        let Some(index) = self
            .pending
            .iter()
            .position(|batch| batch.batch_id == batch_id)
        else {
            warn!(
                batch_id,
                "missing batch execution timing; skipping telemetry"
            );
            return None;
        };
        Some(self.pending.remove(index))
    }

    fn completed(
        &mut self,
        batch_id: u64,
        completed_at: Instant,
    ) -> Option<(BatchExecution, Duration)> {
        let batch = self.take(batch_id)?;
        let start = self
            .previous_completion
            .map_or(batch.started, |previous| previous.max(batch.started));
        self.previous_completion = Some(completed_at);
        let duration = completed_at.saturating_duration_since(start);
        Some((batch, duration))
    }
}

/// Settings the loop reads once, so a running loop never re-derives a decision
/// mid-flight.
#[allow(clippy::struct_excessive_bools)] // independent loop modes
pub(crate) struct Settings {
    /// Whether the loop overlaps steps: the boot installed the executor's
    /// overlap chain.
    pub(crate) overlap_active: bool,
    /// Join cross-node EP forwards even when this node has no request work.
    pub(crate) ep_idle_step: bool,
}

/// Overlap counters and their own reporting cadence.
///
/// They answer whether the loop actually pipelines — `launch(N+1)` before
/// `retire(N)` — or serializes on the drain path, and where the wall time goes.
/// The struct owns `emit` so the periodic line and the exit line cannot list
/// different fields.
#[derive(Default)]
struct OverlapStats {
    pipelined_retires: u64,
    retire_us: u128,
    tail_drain_us: u128,
    /// Gated grammar masks: steps whose masks were published after their
    /// predecessor committed, steps that ran without them (their grammar rows
    /// discarded), and the time gate workers waited for publication.
    mask_publishes: u64,
    mask_abandons: u64,
    mask_gate_wait_us: u128,
    mask_gate_wait_max_us: u128,
}

/// Emission cadence for [`OverlapStats`], separate from the counters because it
/// is policy rather than measurement.
struct StatsCadence {
    every: Option<Duration>,
    last_emit: Instant,
}

impl StatsCadence {
    /// Periodic emission exists for long-lived servers, where the exit line is
    /// unreachable without a clean shutdown. Off unless
    /// `MACH_OVERLAP_STATS_SECS > 0`.
    fn from_env(now: Instant) -> Self {
        Self {
            every: std::env::var("MACH_OVERLAP_STATS_SECS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|&s| s > 0)
                .map(Duration::from_secs),
            last_emit: now,
        }
    }

    /// Iteration-driven, not a wall-clock heartbeat: a parked loop emits nothing,
    /// because its counters are not changing.
    fn due(&mut self, now: Instant) -> bool {
        let Some(every) = self.every else {
            return false;
        };
        if now - self.last_emit < every {
            return false;
        }
        self.last_emit = now;
        true
    }
}

impl OverlapStats {
    fn note_gated_retired(&mut self, gate: &engine_core::GrammarMaskGate) {
        if let Some(waited) = gate.worker_wait() {
            let us = waited.as_micros();
            self.mask_gate_wait_us += us;
            self.mask_gate_wait_max_us = self.mask_gate_wait_max_us.max(us);
        }
    }

    fn emit(&self, note: &str) {
        info!(
            pipelined_retires = self.pipelined_retires,
            retire_us = self.retire_us as u64,
            tail_drain_us = self.tail_drain_us as u64,
            mask_publishes = self.mask_publishes,
            mask_abandons = self.mask_abandons,
            mask_gate_wait_us = self.mask_gate_wait_us as u64,
            mask_gate_wait_max_us = self.mask_gate_wait_max_us as u64,
            "{note}"
        );
    }
}

/// What one [`EngineLoop::turn`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    /// It launched, ran or retired a step, or joined an idle EP forward.
    Ran,
    /// It found nothing to run: the loop waits for a wake, or for
    /// [`EngineLoop::idle_deadline`].
    Idle,
}

/// The loop's own state, moved onto its thread.
///
/// `exec` and `sched` are separate fields rather than one bundle so a method can
/// borrow the executor immutably while mutating the scheduler.
pub struct EngineLoop<C: Clock = SystemClock> {
    exec: SharedExecutor,
    sched: Scheduler,
    settings: Settings,
    clock: C,
    /// The overlap loop's step launched and not yet retired.
    in_flight: Option<LaunchedBatch>,

    /// Wakes the loop out of a park.
    wake: Arc<Notify>,
    running: Arc<AtomicBool>,
    /// Owned here, so a loop that exits or panics closes every queued reply.
    resets: mpsc::UnboundedReceiver<oneshot::Sender<usize>>,

    /// Drives the wake `Notify` and the park's timer. Current-thread, because
    /// the only async work here is waiting.
    local_rt: Runtime,

    stats: OverlapStats,
    batch_timings: OverlapExecutionTimings,
    cadence: StatsCadence,
}

impl EngineLoop {
    /// Start the loop on a named `std::thread` and return its handle. A
    /// `std::thread` rather than a tokio task because MAX forward passes block.
    pub(crate) fn spawn(
        exec: SharedExecutor,
        mut sched: Scheduler,
        settings: Settings,
        wake: Arc<Notify>,
        running: Arc<AtomicBool>,
        resets: mpsc::UnboundedReceiver<oneshot::Sender<usize>>,
    ) -> JoinHandle<()> {
        // Gate the loop's branch and the scheduler's overlap bookkeeping on the
        // same truth so they cannot disagree.
        sched.set_overlap_active(settings.overlap_active);
        sched.set_capture_reconcile(engine_rt::reconcile_capture);
        // A test that started the engine inside a telemetry scope keeps its
        // metrics there; outside a test this is `None`.
        let telemetry = engine_telemetry::test_scope::current_handle();
        thread::Builder::new()
            .name("engine:loop".into())
            .stack_size(LOOP_STACK_BYTES)
            .spawn(move || {
                let _telemetry =
                    telemetry.map(engine_telemetry::test_scope::TelemetryHandle::enter);
                Self::new(exec, sched, settings, SystemClock, wake, running, resets).run();
            })
            .expect("spawn engine loop thread")
    }
}

impl<C: Clock> EngineLoop<C> {
    fn new(
        exec: SharedExecutor,
        sched: Scheduler,
        settings: Settings,
        clock: C,
        wake: Arc<Notify>,
        running: Arc<AtomicBool>,
        resets: mpsc::UnboundedReceiver<oneshot::Sender<usize>>,
    ) -> Self {
        let local_rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("build engine-loop tokio runtime");
        Self {
            cadence: StatsCadence::from_env(clock.now()),
            exec,
            sched,
            settings,
            clock,
            in_flight: None,
            wake,
            running,
            resets,
            local_rt,
            stats: OverlapStats::default(),
            batch_timings: OverlapExecutionTimings::default(),
        }
    }

    /// The pipeline-artifact boot's loop over `exec` and `sched`, overlapped
    /// when `overlap` is set, for a caller that steps it with [`Self::turn`]
    /// on `clock`: no thread and no park, as an offline simulator runs it.
    pub fn stepped(
        exec: Box<dyn engine_core::Executor>,
        rt: Box<dyn RuntimeBridge>,
        mut sched: Scheduler,
        overlap: bool,
        clock: C,
    ) -> Self {
        sched.set_overlap_active(overlap);
        let settings = Settings {
            overlap_active: overlap,
            ep_idle_step: false,
        };
        let exec = SharedExecutor::new(Arc::new(Mutex::new(Some(exec))), Arc::new(Mutex::new(rt)));
        let (_, resets) = mpsc::unbounded_channel();
        let running = Arc::new(AtomicBool::new(true));
        Self::new(
            exec,
            sched,
            settings,
            clock,
            Arc::default(),
            running,
            resets,
        )
    }

    fn run(mut self) {
        scope!(Phase::EngineLoop);
        while self.running() {
            if self.turn() == Turn::Idle {
                self.park();
            }
        }
        if self.settings.overlap_active {
            self.stop_overlap();
        }
        // Stop and save an armed kernel capture while this thread still owns the
        // CUDA context. `disable` only lowers the intent: the stop and the
        // trace write happen inside the reconcile, which nothing reaches once
        // the loop has exited. The shared helper also runs the stopped-edge side
        // effects the per-iteration reconcile does.
        engine_rt::profiling::disable();
        engine_rt::reconcile_capture();
    }

    fn running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    /// Park until something the loop cares about can have changed, and charge
    /// the wait to `sched.idle` — this is the engine with nothing to run, which
    /// the digest must not leave as unattributed residual.
    ///
    /// Wakes on a submit, a cancel, a prefix-cache reset, or a finished
    /// off-thread grammar compile (`wake`); at the earliest watchdog deadline; when unschedulable work
    /// is queued, after [`UNSCHEDULABLE_RETRY`]; and while an offload is still
    /// in flight, after [`OFFLOAD_POLL_RETRY`].
    fn park(&self) {
        // A reset queued since the loop top has no wake left to take.
        if !self.resets.is_empty() {
            return;
        }
        // Opened rather than timed and recorded on the way out: with no deadline
        // this blocks until a request arrives, and a `/digest` scrape does not
        // wake it, so the park has to be visible while it is still running or an
        // idle server keeps reporting whatever it was doing before it parked.
        let _idle = engine_telemetry::phase::open(Phase::SchedIdle);
        match self.idle_deadline() {
            Some(deadline) => {
                // The timeout must be constructed inside the runtime context:
                // it touches the reactor at creation, not at first poll.
                let _ = self
                    .local_rt
                    .block_on(async { tokio::time::timeout(deadline, self.wake.notified()).await });
            }
            None => self.local_rt.block_on(self.wake.notified()),
        }
    }

    /// How long the loop waits after a [`Turn::Idle`] before it turns again
    /// unless woken; `None` blocks until woken. Not a pure getter: each call
    /// first polls the pending KV saves and loads, which can settle them, and
    /// records that poll and the queue gauges.
    pub fn idle_deadline(&self) -> Option<Duration> {
        // Ungated, so it also runs on the 100/s unschedulable retry, where
        // releasing a finished lease can unblock the request that is starving.
        //
        // Recorded rather than opened, like `exec.retire.drain`: `open` publishes
        // one in-flight slot, so a nested guard withdraws the park's own span.
        let poll_start = self.clock.now();
        let idle = self.sched.poll_idle();
        engine_telemetry::phase::record(Phase::SchedIdleDkvPoll, self.clock.now() - poll_start);
        let deadline = park_deadline(
            idle.watchdog_deadline,
            idle.has_work,
            idle.saves_pending,
            idle.imports_in_flight,
            idle.kv_wait_deadline,
        );
        // The loop records these before its step, so without this an idle engine
        // keeps reporting what the last step started with: a request it finished
        // or a grammar compile it already released.
        self.sched.record_queue_gauges();
        deadline
    }

    /// One iteration of the loop.
    pub fn turn(&mut self) -> Turn {
        self.sched.record_queue_gauges();
        if self.settings.overlap_active {
            self.overlap_turn()
        } else {
            self.plain_turn()
        }
    }

    fn plain_turn(&mut self) -> Turn {
        let resets = self.queued_resets();
        if !resets.is_empty() {
            self.answer_resets(resets);
        }
        if plain_step(&self.exec, &mut self.sched, &self.clock)
            || (self.settings.ep_idle_step && self.exec.idle_step())
        {
            Turn::Ran
        } else {
            Turn::Idle
        }
    }

    /// Dispatch-before-commit: launch batch N before retiring N-1, so host work
    /// (D2H copy, detokenization, stop checks) runs behind the forward pass.
    ///
    /// Each turn on the pipeline-artifact boot: answer resets, construct N,
    /// launch it, retire and commit N-1, publish N's grammar masks, and sample
    /// N if it waited for them. A launch error exits the process.
    fn overlap_turn(&mut self) -> Turn {
        if self.cadence.due(self.clock.now()) {
            self.stats.emit("overlap periodic stats");
        }

        let resets = self.queued_resets();
        if !resets.is_empty() {
            self.answer_resets(resets);
        }
        let mut prev = self.in_flight.take();

        let maybe_batch = self.sched.construct_batch();
        if let Some(b) = &maybe_batch {
            engine_telemetry::metrics::record_batch_pending_reqs(
                self.sched.num_requests_queued() as u64,
                b.batch_type().into(),
            );
        }

        let Some(batch) = maybe_batch else {
            // No schedulable work *right now*. If a batch is still in
            // flight, retire it first: committing its result via `advance()`
            // can make the request schedulable again (the common case at low
            // concurrency, where the only request is in flight as `prev`).
            // Then turn again WITHOUT waiting — the new work came from our
            // own advance, not an external submit, so parking here would
            // deadlock.
            if let Some(prev_batch) = prev.take() {
                let (outcome, dt) = self.drain(prev_batch, "tail drain");
                self.stats.tail_drain_us += dt;
                self.commit_retired(outcome);
                return Turn::Ran;
            }
            if self.settings.ep_idle_step && self.exec.idle_step() {
                return Turn::Ran;
            }
            return Turn::Idle;
        };

        // A prefilling row shares an id with `prev` only to run its
        // prompt's next chunk behind the chunk `prev` carries; a recycled
        // or preempted id never launches beside its old forward.
        debug_assert!(
            !prefill_shares_id_with_prev(&batch, prev.as_ref().map(|p| &p.batch)),
            "a prefilling row is still in flight in the previous batch: a \
             recycled id launched beside the forward that reads its old pages",
        );

        let t_launch = self.clock.now();
        // `prev` (the previous launch, not yet retired) carries the prior
        // step's sampler output for the overlap device feedback. Borrowed
        // here, retired below.
        let execution = BatchExecution::new(&batch, self.clock.now());
        let launched = self.exec.launch(batch, prev.as_ref());
        let launch_took = self.clock.now() - t_launch;

        match launched {
            Ok(mut launched_batch) => {
                self.batch_timings.launched(execution.launched(launch_took));

                // Main-path retire: this batch was launched BEFORE retiring
                // prev, so prev's GPU work overlaps this retire's wait.
                if let Some(prev_batch) = prev.take() {
                    // While prev still runs: eviction the next tier
                    // load's admission would otherwise do inline.
                    self.sched.reclaim_kv_ahead();
                    self.stats.pipelined_retires += 1;
                    let gate = prev_batch.batch.grammar_mask_gate.clone();
                    let (outcome, dt) = self.retire(prev_batch, "pipelined");
                    self.stats.retire_us += dt;
                    if let Some(gate) = gate {
                        self.stats.note_gated_retired(&gate);
                    }
                    self.commit_retired(outcome);
                }
                // The step just launched waits for the masks the commit
                // before it lets the scheduler compute: a spec graph at
                // acceptance, the plain chain before it samples.
                match self.sched.publish_grammar_masks() {
                    Some(true) => self.stats.mask_publishes += 1,
                    Some(false) => self.stats.mask_abandons += 1,
                    None => {}
                }
                if let Err(e) = self.exec.sample_after_masks(&mut launched_batch) {
                    error!("overlap sampling after masks failed: {e}");
                    engine_core::exit_now(1);
                }
                self.in_flight = Some(launched_batch);
            }
            Err(e) => {
                // Every CUDA and runtime failure already exits in the
                // bridge, so a launch error is an internal invariant
                // violation, and a retry of the same rows fails the same
                // check. Exit as the bridge does: nothing to undo, since a
                // built step that does not run is never resumed.
                error!("overlap launch error: {e}");
                engine_core::exit_now(1);
            }
        }
        Turn::Ran
    }

    /// Final drain on shutdown.
    fn stop_overlap(&mut self) {
        if let Some(prev_batch) = self.in_flight.take() {
            let _ = self.retire(prev_batch, "shutdown drain");
        }
        // The shutdown drain retires without a following `advance`, so flush any
        // release the last committed step deferred (no forward is in flight
        // here).
        self.sched.flush_overlap_deferred_releases();

        // Engagement proof: `pipelined_retires > 0` means steps really
        // launched before the step in flight retired.
        self.stats
            .emit("overlap loop exited (pipelined_retires>0 ⇒ real dispatch-before-commit)");
    }

    fn queued_resets(&mut self) -> Vec<oneshot::Sender<usize>> {
        std::iter::from_fn(|| self.resets.try_recv().ok()).collect()
    }

    /// Answer every waiting reset with one reset, once the step in flight has
    /// retired: a request that finished in the step before it keeps its pages
    /// leased until it retires.
    fn answer_resets(&mut self, waiting: Vec<oneshot::Sender<usize>>) {
        if let Some(prev_batch) = self.in_flight.take() {
            let (outcome, _) = self.drain(prev_batch, "prefix reset drain");
            self.commit_retired(outcome);
        }
        let dropped = self.sched.reset_prefix_cache();
        for reply in waiting {
            let _ = reply.send(dropped);
        }
    }

    /// The scheduler, for a stepping caller to read between turns.
    pub fn scheduler(&self) -> &Scheduler {
        &self.sched
    }

    /// Resets the prefix cache between turns, as `/reset_prefix_cache` does.
    pub fn reset_prefix_cache(&mut self) {
        self.answer_resets(Vec::new());
    }

    // ---- Retire / commit --------------------------------------------------

    /// Retire `prev_batch`, abandoning its rows if the result is lost. Every
    /// retire goes through here: rows left in `in_flight` are filtered out of
    /// every later batch, hold their KV, and never wake their clients.
    fn retire(&mut self, prev_batch: LaunchedBatch, site: &str) -> (Option<ExecutionResult>, u128) {
        let dispatched = row_ids(&prev_batch.batch);
        let batch_id = prev_batch.batch.batch_id;
        let started = self.clock.now();
        let outcome = self.exec.retire(prev_batch);
        let completed_at = self.clock.now();
        let elapsed_us = (completed_at - started).as_micros();
        match outcome {
            Ok(result) => {
                if let Some((execution, duration)) =
                    self.batch_timings.completed(batch_id, completed_at)
                {
                    execution.record_overlapped(duration, completed_at, site, &result);
                }
                (Some(result), elapsed_us)
            }
            Err(e) => {
                let _ = self.batch_timings.take(batch_id);
                error!("overlap retire error ({site}): {e}");
                // No `advance` follows, so the abandoned rows' leases free once
                // no unretired launch holds the rows. A retire can fail before
                // its forward finished (Gemma MTP's eager spec step), so wait
                // for it first. A step launched behind it may wait on its gate
                // for masks this lost result can no longer give.
                self.sched.abandon_grammar_masks();
                self.exec.synchronize_devices();
                self.sched.fail_retire(&dispatched, batch_id, &e);
                (None, elapsed_us)
            }
        }
    }

    /// A *serialized* retire: `prev` is retired before the next launch rather
    /// than behind it, so no forward pass hides its cost. The caller commits the
    /// result before the next construct.
    fn drain(&mut self, prev_batch: LaunchedBatch, site: &str) -> (Option<ExecutionResult>, u128) {
        let (outcome, elapsed_us) = self.retire(prev_batch, site);
        engine_telemetry::phase::record(
            Phase::ExecRetireDrain,
            Duration::from_micros(elapsed_us as u64),
        );
        self.stats.retire_us += elapsed_us;
        (outcome, elapsed_us)
    }

    /// Commit a retire's outcome, if it produced one. A lost result was already
    /// reported and its rows abandoned by `retire`.
    fn commit_retired(&mut self, outcome: Option<ExecutionResult>) {
        if let Some(result) = outcome {
            self.sched.advance(&result);
        }
    }
}

#[cfg(test)]
mod loop_tests {
    use std::time::{Duration, Instant};

    use engine_core::{ReadyBatch, RequestId, SequenceInfo};
    use smallvec::smallvec;

    use super::{
        BatchExecution, IMPORT_POLL_RETRY, OFFLOAD_POLL_RETRY, OverlapExecutionTimings,
        UNSCHEDULABLE_RETRY, park_deadline,
    };

    fn decode_batch(rows: usize) -> ReadyBatch {
        let mut b = ReadyBatch::default();
        for i in 0..rows {
            b.sequences.push(SequenceInfo {
                id: RequestId(i as u64),
                active_tokens: smallvec![1],
                cached_token_count: 4,
                page_ids: smallvec![0],
                is_prefilling: false,
                token_mask: None,
                images: smallvec![],
                ..Default::default()
            });
        }
        b
    }

    #[test]
    fn overlap_execution_times_completed_batches_once_and_excludes_queue_overlap() {
        let start = Instant::now();
        let mut timings = OverlapExecutionTimings::default();
        let mut first = decode_batch(2);
        first.batch_id = 1;
        let mut second = decode_batch(3);
        second.batch_id = 2;
        timings.launched(BatchExecution::new(&first, start));
        timings.launched(BatchExecution::new(
            &second,
            start + Duration::from_millis(5),
        ));
        first.sequences.clear();
        second.sequences.clear();
        let (first, duration) = timings
            .completed(1, start + Duration::from_millis(10))
            .expect("first launch is tracked");
        assert_eq!(first.scheduled_decode_tokens, 2);
        assert_eq!(duration, Duration::from_millis(10));
        let (second, duration) = timings
            .completed(2, start + Duration::from_millis(14))
            .expect("second launch is tracked");
        assert_eq!(second.scheduled_decode_tokens, 3);
        assert_eq!(duration, Duration::from_millis(4));
        assert!(timings.pending.is_empty());

        let mut after_idle = decode_batch(1);
        after_idle.batch_id = 3;
        timings.launched(BatchExecution::new(
            &after_idle,
            start + Duration::from_millis(20),
        ));
        let (_, duration) = timings
            .completed(3, start + Duration::from_millis(23))
            .expect("post-idle launch is tracked");
        assert_eq!(duration, Duration::from_millis(3));
    }

    #[test]
    fn failed_retirement_does_not_advance_the_completion_bound() {
        let start = Instant::now();
        let mut timings = OverlapExecutionTimings::default();
        let batch = decode_batch(1);
        timings.launched(BatchExecution::new(&batch, start));
        assert!(timings.take(batch.batch_id).is_some());
        assert!(timings.pending.is_empty());
        assert!(timings.previous_completion.is_none());
    }

    #[test]
    fn missing_timing_does_not_advance_the_completion_bound() {
        let start = Instant::now();
        let mut timings = OverlapExecutionTimings::default();
        let batch = decode_batch(1);
        timings.launched(BatchExecution::new(&batch, start));
        assert!(
            timings
                .completed(batch.batch_id + 1, start + Duration::from_millis(5))
                .is_none()
        );
        assert!(timings.previous_completion.is_none());
        let (_, duration) = timings
            .completed(batch.batch_id, start + Duration::from_millis(10))
            .expect("the tracked launch still completes");
        assert_eq!(duration, Duration::from_millis(10));
        assert!(
            timings
                .completed(batch.batch_id, start + Duration::from_millis(15))
                .is_none()
        );
        assert_eq!(
            timings.previous_completion,
            Some(start + Duration::from_millis(10))
        );
    }

    /// An idle engine with nothing outstanding must park unbounded — a
    /// deadline here would be a 100/s wakeup on every idle server.
    #[test]
    fn quiescent_park_has_no_deadline() {
        assert_eq!(park_deadline(None, false, false, false, None), None);
    }

    /// An in-flight offload keeps the loop waking to poll it, so the tail of a
    /// burst registers instead of waiting for unrelated traffic.
    #[test]
    fn pending_saves_bound_the_park() {
        assert_eq!(
            park_deadline(None, false, true, false, None),
            Some(OFFLOAD_POLL_RETRY),
            "an outstanding offload must not park indefinitely"
        );
    }

    /// The earliest of the reasons wins; a save poll never delays a watchdog.
    #[test]
    fn earliest_deadline_wins_over_pending_saves() {
        let watchdog = Duration::from_millis(1);
        assert_eq!(
            park_deadline(Some(watchdog), true, true, false, None),
            Some(watchdog)
        );
    }

    /// A reading import is on its request's TTFT, so the idle loop polls for
    /// its landing at the shortest interval.
    #[test]
    fn a_reading_import_polls_fastest() {
        assert_eq!(
            park_deadline(None, true, true, true, None),
            Some(IMPORT_POLL_RETRY)
        );
    }

    /// Queued work the policy cannot schedule retries on a short timer.
    #[test]
    fn unschedulable_work_retries_on_a_short_timer() {
        assert_eq!(
            park_deadline(None, true, false, false, None),
            Some(UNSCHEDULABLE_RETRY)
        );
    }

    /// A lone stuck head on the unified KV manager waits out its own deadline:
    /// the retry timer that would re-run a doomed `construct_batch` is gone.
    #[test]
    fn a_lone_stuck_head_parks_until_its_wait_ends() {
        let wait = Duration::from_secs(25);
        assert_eq!(
            park_deadline(None, true, false, false, Some(wait)),
            Some(wait),
            "no 10 ms retry while the head waits for its drain"
        );
        // Something that is polled still bounds the park.
        assert_eq!(
            park_deadline(None, true, true, false, Some(wait)),
            Some(OFFLOAD_POLL_RETRY)
        );
        // And a deadline already past wakes at once.
        assert_eq!(
            park_deadline(None, true, false, false, Some(Duration::ZERO)),
            Some(Duration::ZERO)
        );
    }

    /// `park()`'s deadline branch, run exactly as the engine loop does: on a
    /// bare thread with no ambient runtime.
    #[test]
    fn park_deadline_wait_runs_without_ambient_runtime() {
        std::thread::spawn(|| {
            let local_rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .expect("build engine-loop tokio runtime");
            let wake = tokio::sync::Notify::new();
            let deadline = Duration::from_millis(1);
            let _ =
                local_rt.block_on(async { tokio::time::timeout(deadline, wake.notified()).await });
        })
        .join()
        .expect("deadline wait must not panic off-runtime");
    }

    /// Red-verification twin: constructing the timeout OUTSIDE `block_on`
    /// panics off-runtime — the bug the async wrapper in `park()` prevents.
    #[test]
    fn eager_timeout_construction_panics_without_ambient_runtime() {
        let panicked = std::thread::spawn(|| {
            let local_rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .expect("build engine-loop tokio runtime");
            let wake = tokio::sync::Notify::new();
            let _ = local_rt.block_on(tokio::time::timeout(
                Duration::from_millis(1),
                wake.notified(),
            ));
        })
        .join()
        .is_err();
        assert!(panicked, "eager construction should panic off-runtime");
    }
}

#[cfg(test)]
mod recycle_tests {
    use engine_core::{ReadyBatch, RequestId, SequenceInfo};

    use super::prefill_shares_id_with_prev;

    fn batch(rows: &[(u64, bool)]) -> ReadyBatch {
        let mut b = ReadyBatch::default();
        for &(id, is_prefilling) in rows {
            b.sequences.push(SequenceInfo {
                id: RequestId(id),
                is_prefilling,
                ..SequenceInfo::default()
            });
        }
        b
    }

    /// Only a prefilling row breaks the invariant: a decode row re-dispatched
    /// beside `prev` is the overlap pipeline itself.
    #[test]
    fn only_a_prefill_row_in_prev_counts() {
        let prev = batch(&[(1, false), (2, false)]);
        assert!(prefill_shares_id_with_prev(
            &batch(&[(3, true), (2, true)]),
            Some(&prev)
        ));
        assert!(!prefill_shares_id_with_prev(
            &batch(&[(1, false), (3, true)]),
            Some(&prev)
        ));
        assert!(!prefill_shares_id_with_prev(&batch(&[(2, true)]), None));
    }

    /// A prompt's next chunk behind the chunk `prev` carries is the overlap
    /// pipeline too; a restart of that prompt beside it is not.
    #[test]
    fn a_prompts_next_chunk_behind_prev_does_not_count() {
        let chunk = |cached: usize| {
            let mut b = batch(&[(4, true)]);
            b.sequences[0].cached_token_count = cached;
            b.sequences[0].active_tokens.extend_from_slice(&[1, 2, 3]);
            b
        };
        let prev = chunk(3);
        assert!(!prefill_shares_id_with_prev(&chunk(6), Some(&prev)));
        assert!(prefill_shares_id_with_prev(&chunk(0), Some(&prev)));
    }
}
