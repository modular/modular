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
//! Ordered stage execution on a dedicated thread, independent of tonic progress.

use std::{
    pin::Pin,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};

use engine_proto::v1::{
    PipelineCompletion, PipelineCompletionKind, PipelineDrainRequest, PipelineDrainResponse,
    PipelineEvent, PipelineEventsRequest, PipelineFailure, PipelineIdentity,
    PipelineInitializeRequest, PipelineInitializeResponse, PipelinePlan, PipelinePlansResponse,
    PipelineSamples, PipelineWorkerTierRequest, PipelineWorkerTierResponse,
    pipeline_event::Payload, pipeline_worker_server::PipelineWorker,
};
use tokio::{
    runtime::Runtime,
    sync::{mpsc, watch},
};
use tokio_stream::{Stream, wrappers::ReceiverStream};
use tonic::{Request, Response, Status, Streaming};

use crate::{PROTOCOL_VERSION, coordinator::validate_rows};

/// Returning success attests that compute and every activation transfer have completed.
/// On error the executor must retain its buffers through native transport teardown.
pub trait StageExecution: Send + 'static {
    fn execute(&mut self, plan: &PipelinePlan) -> Result<Option<PipelineSamples>, String>;
    /// Starts `plan` on the device when the executor launches work
    /// asynchronously; [`Self::complete`] finishes it. The worker serves
    /// queued tier calls between the two, while the device computes. The
    /// default starts nothing.
    fn launch(&mut self, plan: &PipelinePlan) -> Result<(), String> {
        let _ = plan;
        Ok(())
    }
    /// Finishes `plan`, as [`Self::execute`] does, given `next`, the plan
    /// already queued behind it. An executor may prepare or start `next`
    /// before `plan` completes; the worker launches and completes `next`
    /// right after. `next` only ever follows `plan` in work and slot order.
    fn complete(
        &mut self,
        plan: &PipelinePlan,
        next: Option<&PipelinePlan>,
    ) -> Result<Option<PipelineSamples>, String> {
        let _ = next;
        self.execute(plan)
    }
    fn drain(&mut self) -> Result<(), String>;
    /// Serves one PP dKV tier call ([`crate::tier`]) that waited `queued`
    /// for this thread. Runs on the execution thread between plans, or
    /// between a plan's launch and completion: the pages a call touches
    /// belong to no step that has not completed here. With a
    /// [`Self::tier_service`], calls that move no device bytes
    /// ([`crate::tier::off_device`]) go to it instead.
    fn tier(&mut self, _call: &[u8], _queued: Duration) -> Result<Vec<u8>, String> {
        Err("this pipeline stage has no dKV tier".into())
    }
    /// Captures the arena registration once, before the worker accepts Initialize.
    fn export_descriptor(
        &self,
    ) -> Result<Option<engine_proto::v1::PipelineExportDescriptor>, String> {
        Ok(None)
    }
    /// Serves the stage's tier calls that move no device bytes on a thread
    /// of their own, so they need not wait for this thread to reach a gap
    /// between plans. Asked once, as the execution thread starts; the
    /// thread stops before [`Self::drain`]. None serves every call here.
    fn tier_service(&mut self) -> Option<Box<dyn TierService>> {
        None
    }
    /// Returns once the device has finished every step executed so far.
    fn synchronize(&mut self) {}
    /// Marks the steps executed so far; [`Self::wait_fence`] waits for them
    /// alone, not for steps queued after. 0 when the executor has no fences.
    fn record_fence(&mut self) -> u64 {
        0
    }
    /// Returns once the steps `fence` marked have finished on the device.
    fn wait_fence(&mut self, _fence: u64) {
        self.synchronize();
    }
}

/// Serves a stage's tier calls that move no device bytes, on the stage's tier
/// thread ([`StageExecution::tier_service`]).
pub trait TierService: Send + 'static {
    /// Serves one call that waited `queued` for the tier thread.
    fn serve(&mut self, call: &[u8], queued: Duration) -> Result<Vec<u8>, String>;
}

pub struct WorkerConfig {
    pub identity: PipelineIdentity,
    pub artifact_digest: Vec<u8>,
    pub stage_id: u32,
    pub num_stages: u32,
    pub device_uuids: Vec<String>,
    /// Agreed little pages per huge page of each KV leaf, in leaf order.
    pub leaf_ratios: Vec<u32>,
    /// Agreed huge pages `M`.
    pub huge_pages: u32,
    pub max_rows: usize,
    pub max_tokens: usize,
    pub window: usize,
}

enum Command {
    Plan(PipelinePlan),
    Drain(tokio::sync::oneshot::Sender<Result<(), String>>),
}

/// Calls the execution thread serves ahead of queued plans, or while one
/// computes: they act on pages no unfinished plan writes (a lookup moves no
/// bytes; a load's landing pages and a save's committed pages belong to no
/// unfinished step).
enum Control {
    Tier {
        call: Vec<u8>,
        queued_at: Instant,
        response: tokio::sync::oneshot::Sender<Result<Vec<u8>, String>>,
    },
}

/// What the tier thread receives.
enum TierMessage {
    Call(Control),
    /// The execution thread is about to drain the stage.
    Stop,
}

/// The tier thread's queue, once the execution thread started one.
type TierQueue = Arc<OnceLock<mpsc::Sender<TierMessage>>>;

struct Disconnect {
    stop: watch::Sender<bool>,
    failed: Arc<AtomicBool>,
}

impl Drop for Disconnect {
    fn drop(&mut self) {
        self.failed.store(true, Ordering::Release);
        self.stop.send_replace(true);
    }
}

struct EventStream {
    receiver: ReceiverStream<Result<PipelineEvent, Status>>,
    _disconnect: Disconnect,
}

impl Stream for EventStream {
    type Item = Result<PipelineEvent, Status>;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.receiver).poll_next(context)
    }
}

struct ExecutionEvents<'a> {
    sender: &'a mpsc::Sender<Result<PipelineEvent, Status>>,
    stop: watch::Receiver<bool>,
    runtime: Runtime,
}

impl ExecutionEvents<'_> {
    fn blocking_send(&mut self, event: Result<PipelineEvent, Status>) -> Result<(), ()> {
        if *self.stop.borrow() {
            return Err(());
        }
        self.runtime.block_on(async {
            tokio::select! {
                biased;
                _ = self.stop.changed() => Err(()),
                result = self.sender.send(event) => result.map_err(|_| ()),
            }
        })
    }
}

/// Serves only `PipelineWorker`; it has no public generation implementation.
pub struct WorkerService {
    export_descriptor: Option<engine_proto::v1::PipelineExportDescriptor>,
    config: Arc<WorkerConfig>,
    commands: mpsc::Sender<Command>,
    control: mpsc::Sender<Control>,
    tier_thread: TierQueue,
    stop: watch::Sender<bool>,
    events: Mutex<Option<mpsc::Receiver<Result<PipelineEvent, Status>>>>,
    initialized: AtomicBool,
    plans_connected: AtomicBool,
    failed: Arc<AtomicBool>,
}

type PreparedWorker = (
    WorkerService,
    CommandQueues,
    mpsc::Sender<Result<PipelineEvent, Status>>,
);

struct CommandQueues {
    exporting: bool,
    plans: mpsc::Receiver<Command>,
    control: mpsc::Receiver<Control>,
    tier_thread: TierQueue,
}

impl WorkerService {
    pub fn new(config: WorkerConfig, executor: impl StageExecution) -> Result<Self, String> {
        let (service, queue, events_tx) = Self::prepare(config, executor.export_descriptor()?)?;
        let thread_config = service.config.clone();
        let thread_failed = service.failed.clone();
        let stop = service.stop.subscribe();
        std::thread::Builder::new()
            .name(format!("pp-stage-{}", service.config.stage_id))
            .spawn(move || {
                run_worker(
                    &thread_config,
                    &thread_failed,
                    queue,
                    &events_tx,
                    stop,
                    executor,
                );
            })
            .map_err(|e| e.to_string())?;
        Ok(service)
    }

    /// Initializes and uses all runtime handles on the same execution thread.
    pub fn start_on_execution_thread<E: StageExecution>(
        factory: impl FnOnce() -> Result<(WorkerConfig, E), String> + Send + 'static,
    ) -> Result<tokio::sync::oneshot::Receiver<Result<Self, String>>, String> {
        let (sender, ready) = tokio::sync::oneshot::channel();
        std::thread::Builder::new()
            .name("pp-stage".into())
            .spawn(move || {
                let prepared = factory().and_then(|(config, executor)| {
                    Self::prepare(config, executor.export_descriptor()?)
                        .map(|(service, queue, events)| (service, queue, events, executor))
                });
                match prepared {
                    Ok((service, queue, events, executor)) => {
                        let config = service.config.clone();
                        let failed = service.failed.clone();
                        let stop = service.stop.subscribe();
                        let _ = sender.send(Ok(service));
                        run_worker(&config, &failed, queue, &events, stop, executor);
                    }
                    Err(error) => {
                        let _ = sender.send(Err(error));
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(ready)
    }

    /// Binds the optional export descriptor to the worker before Initialize can expose it.
    fn prepare(
        config: WorkerConfig,
        export_descriptor: Option<engine_proto::v1::PipelineExportDescriptor>,
    ) -> Result<PreparedWorker, String> {
        if config.stage_id >= config.num_stages
            || !(1..=crate::coordinator::MAX_WINDOW).contains(&config.window)
            || config.artifact_digest.len() != 32
            || config.max_rows == 0
            || config.max_tokens < config.max_rows
            || config.leaf_ratios.is_empty()
            || config.leaf_ratios.contains(&0)
            || config.huge_pages == 0
            || config.device_uuids.is_empty()
        {
            return Err("invalid pipeline worker configuration".into());
        }
        let (commands, plans) = mpsc::channel(config.window);
        let (control, control_rx) = mpsc::channel(CONTROL_QUEUE);
        let tier_thread = TierQueue::default();
        let queue = CommandQueues {
            exporting: export_descriptor.is_some(),
            plans,
            control: control_rx,
            tier_thread: tier_thread.clone(),
        };
        let (events_tx, events) = mpsc::channel(config.window * 5);
        let (stop, _) = watch::channel(false);
        let service = Self {
            export_descriptor,
            config: Arc::new(config),
            commands,
            control,
            tier_thread,
            stop,
            events: Mutex::new(Some(events)),
            initialized: AtomicBool::new(false),
            plans_connected: AtomicBool::new(false),
            failed: Arc::new(AtomicBool::new(false)),
        };
        Ok((service, queue, events_tx))
    }

    fn disconnect_guard(&self) -> Disconnect {
        Disconnect {
            stop: self.stop.clone(),
            failed: self.failed.clone(),
        }
    }

    fn check_identity(&self, identity: Option<&PipelineIdentity>) -> Result<(), Status> {
        if identity != Some(&self.config.identity) {
            return Err(Status::failed_precondition("pipeline epoch mismatch"));
        }
        if !self.initialized.load(Ordering::Acquire) || self.failed.load(Ordering::Acquire) {
            return Err(Status::unavailable("worker is not ready"));
        }
        Ok(())
    }
}

#[tonic::async_trait]
impl PipelineWorker for WorkerService {
    async fn initialize(
        &self,
        request: Request<PipelineInitializeRequest>,
    ) -> Result<Response<PipelineInitializeResponse>, Status> {
        let request = request.into_inner();
        let c = &self.config;
        if request.identity.as_ref() != Some(&c.identity)
            || request.protocol_version != PROTOCOL_VERSION
            || request.artifact_digest != c.artifact_digest
            || request.stage_id != c.stage_id
            || request.num_stages != c.num_stages
            || request.device_uuids != c.device_uuids
            || request.leaf_ratios != c.leaf_ratios
            || request.huge_pages != c.huge_pages
        {
            return Err(Status::failed_precondition(
                "worker artifact, topology, or capacity mismatch",
            ));
        }
        if self.failed.load(Ordering::Acquire) {
            return Err(Status::unavailable("worker failed"));
        }
        self.initialized.store(true, Ordering::Release);
        Ok(Response::new(PipelineInitializeResponse {
            export_descriptor: self.export_descriptor.clone(),
            protocol_version: PROTOCOL_VERSION,
            artifact_digest: c.artifact_digest.clone(),
            stage_id: c.stage_id,
            leaf_ratios: c.leaf_ratios.clone(),
            ready: true,
            error: String::new(),
            huge_pages: c.huge_pages,
        }))
    }

    async fn plans(
        &self,
        request: Request<Streaming<PipelinePlan>>,
    ) -> Result<Response<PipelinePlansResponse>, Status> {
        if self.plans_connected.swap(true, Ordering::AcqRel) {
            return Err(Status::already_exists("plan stream already connected"));
        }
        let _disconnect = self.disconnect_guard();
        let mut stream = request.into_inner();
        loop {
            let plan = match stream.message().await {
                Ok(Some(plan)) => plan,
                Ok(None) => break,
                Err(error) => {
                    self.failed.store(true, Ordering::Release);
                    return Err(error);
                }
            };
            let validated = self.check_identity(plan.identity.as_ref()).and_then(|()| {
                if plan.slot_id as usize >= self.config.window
                    || plan.slot_generation == 0
                    || plan.work_id == 0
                    || plan.rows.len() > self.config.max_rows
                    || plan.token_ids.len() > self.config.max_tokens
                    || plan.logical_tokens as usize != plan.token_ids.len()
                    || plan.padded_tokens != plan.logical_tokens
                {
                    return Err(Status::invalid_argument("plan exceeds worker geometry"));
                }
                validate_rows(&plan.rows, &plan.token_ids, &plan.row_offsets)
                    .map_err(Status::invalid_argument)
            });
            if let Err(error) = validated {
                self.failed.store(true, Ordering::Release);
                return Err(error);
            }
            self.commands
                .send(Command::Plan(plan))
                .await
                .map_err(|_| Status::unavailable("execution thread stopped"))?;
        }
        Ok(Response::new(PipelinePlansResponse {}))
    }

    type EventsStream = Pin<Box<dyn Stream<Item = Result<PipelineEvent, Status>> + Send>>;

    async fn events(
        &self,
        request: Request<PipelineEventsRequest>,
    ) -> Result<Response<Self::EventsStream>, Status> {
        self.check_identity(request.into_inner().identity.as_ref())?;
        let events = self
            .events
            .lock()
            .map_err(|_| Status::internal("event receiver lock poisoned"))?
            .take()
            .ok_or_else(|| Status::already_exists("event stream already connected"))?;
        Ok(Response::new(Box::pin(EventStream {
            receiver: ReceiverStream::new(events),
            _disconnect: self.disconnect_guard(),
        })))
    }

    async fn drain(
        &self,
        request: Request<PipelineDrainRequest>,
    ) -> Result<Response<PipelineDrainResponse>, Status> {
        if request.into_inner().identity.as_ref() != Some(&self.config.identity) {
            return Err(Status::failed_precondition("pipeline epoch mismatch"));
        }
        self.initialized.store(false, Ordering::Release);
        let (response, result) = tokio::sync::oneshot::channel();
        self.commands
            .send(Command::Drain(response))
            .await
            .map_err(|_| Status::unavailable("execution thread stopped"))?;
        result
            .await
            .map_err(|_| Status::unavailable("execution thread stopped"))?
            .map_err(Status::unavailable)?;
        Ok(Response::new(PipelineDrainResponse { quiescent: true }))
    }

    async fn tier(
        &self,
        request: Request<PipelineWorkerTierRequest>,
    ) -> Result<Response<PipelineWorkerTierResponse>, Status> {
        let request = request.into_inner();
        self.check_identity(request.identity.as_ref())?;
        let (response, result) = tokio::sync::oneshot::channel();
        let tier_thread = crate::tier::off_device(&request.payload)
            .then(|| self.tier_thread.get())
            .flatten();
        let control = Control::Tier {
            call: request.payload,
            queued_at: Instant::now(),
            response,
        };
        match tier_thread {
            Some(tier_thread) => tier_thread
                .send(TierMessage::Call(control))
                .await
                .map_err(|_| Status::unavailable("tier thread stopped"))?,
            None => self
                .control
                .send(control)
                .await
                .map_err(|_| Status::unavailable("execution thread stopped"))?,
        }
        let payload = result
            .await
            .map_err(|_| Status::unavailable("execution thread stopped"))?
            .map_err(Status::failed_precondition)?;
        Ok(Response::new(PipelineWorkerTierResponse { payload }))
    }
}

/// Tier calls waiting for the execution thread.
const CONTROL_QUEUE: usize = 64;

fn make_event(config: &WorkerConfig, plan: &PipelinePlan, payload: Payload) -> PipelineEvent {
    PipelineEvent {
        identity: Some(config.identity.clone()),
        work_id: plan.work_id,
        stage_id: config.stage_id,
        slot_id: plan.slot_id,
        slot_generation: plan.slot_generation,
        payload: Some(payload),
    }
}

fn send_completion(
    sender: &mut ExecutionEvents<'_>,
    config: &WorkerConfig,
    plan: &PipelinePlan,
    kind: PipelineCompletionKind,
) -> bool {
    sender
        .blocking_send(Ok(make_event(
            config,
            plan,
            Payload::Completion(PipelineCompletion { kind: kind as i32 }),
        )))
        .is_ok()
}

fn send_failure(
    sender: &mut ExecutionEvents<'_>,
    config: &WorkerConfig,
    plan: &PipelinePlan,
    reason: String,
) {
    let _ = sender.blocking_send(Ok(make_event(
        config,
        plan,
        Payload::Failure(PipelineFailure { reason }),
    )));
}

fn run_worker(
    thread_config: &WorkerConfig,
    thread_failed: &Arc<AtomicBool>,
    mut queue: CommandQueues,
    events_tx: &mpsc::Sender<Result<PipelineEvent, Status>>,
    stop: watch::Receiver<bool>,
    mut executor: impl StageExecution,
) {
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
    else {
        thread_failed.store(true, Ordering::Release);
        let _ = executor.drain();
        return;
    };
    let mut events = ExecutionEvents {
        sender: events_tx,
        stop,
        runtime,
    };
    let mut tier_thread = start_tier_thread(thread_config, thread_failed, &queue, &mut executor);
    let mut previous_work = 0;
    let mut generations = vec![0; thread_config.window];
    // A plan taken off the queue to tell the executor what follows the one
    // it executes.
    let mut peeked: Option<Command> = None;
    loop {
        if *events.stop.borrow() {
            break;
        }
        let received = match peeked.take() {
            // A peeked plan launches before the tier calls queued meanwhile,
            // which then run while it computes (`execute_plan`).
            Some(Command::Plan(plan)) => Some(Ok(Command::Plan(plan))),
            // Control calls still go ahead of a peeked drain, as the select
            // below puts them ahead of queued commands.
            Some(command) => match queue.control.try_recv() {
                Ok(control) => {
                    peeked = Some(command);
                    Some(Err(control))
                }
                Err(_) => Some(Ok(command)),
            },
            None => events.runtime.block_on(async {
                tokio::select! {
                    biased;
                    _ = events.stop.changed() => None,
                    Some(control) = queue.control.recv() => Some(Err(control)),
                    command = queue.plans.recv() => command.map(Ok),
                }
            }),
        };
        let command = match received {
            None => break,
            Some(Err(control)) => {
                serve_control(control, thread_failed, &mut executor);
                continue;
            }
            Some(Ok(command)) => command,
        };
        match command {
            Command::Drain(response) => {
                stop_tier_thread(tier_thread.take());
                let result = executor.drain();
                if result.is_err() {
                    thread_failed.store(true, Ordering::Release);
                }
                let _ = response.send(result);
                return;
            }
            Command::Plan(plan) => {
                if thread_failed.load(Ordering::Acquire) {
                    continue;
                }
                if !execute_plan(
                    thread_config,
                    thread_failed,
                    &mut events,
                    &mut executor,
                    &mut queue,
                    &mut peeked,
                    &plan,
                    &mut previous_work,
                    &mut generations,
                ) {
                    break;
                }
            }
        }
    }
    if queue.exporting {
        // The exporting stage must fail-stop before releasing its arena.
        // Never synthesize a Drain on behalf of a disconnected coordinator.
        thread_failed.store(true, Ordering::Release);
        return;
    }
    stop_tier_thread(tier_thread);
    if executor.drain().is_err() {
        thread_failed.store(true, Ordering::Release);
    }
}

/// Whether `next` passes the order checks once `plan` has executed, so an
/// executor may start it early.
fn follows(plan: &PipelinePlan, next: &PipelinePlan, generations: &[u64]) -> bool {
    let slot = next.slot_id as usize;
    let generation = if next.slot_id == plan.slot_id {
        plan.slot_generation
    } else {
        generations.get(slot).copied().unwrap_or(u64::MAX)
    };
    next.work_id > plan.work_id && next.slot_generation > generation
}

/// Starts the stage's tier thread when the executor has a tier service, and
/// routes off-device tier calls to it from then on.
fn start_tier_thread(
    config: &WorkerConfig,
    failed: &Arc<AtomicBool>,
    queue: &CommandQueues,
    executor: &mut impl StageExecution,
) -> Option<(mpsc::Sender<TierMessage>, std::thread::JoinHandle<()>)> {
    let mut service = executor.tier_service()?;
    let (sender, mut calls) = mpsc::channel(CONTROL_QUEUE);
    let failed = failed.clone();
    // A plain thread: a tier backend may block on a runtime of its own,
    // which it cannot do from inside a tokio worker.
    let thread = std::thread::Builder::new()
        .name(format!("pp-tier-{}", config.stage_id))
        .spawn(move || {
            while let Some(TierMessage::Call(Control::Tier {
                call,
                queued_at,
                response,
            })) = calls.blocking_recv()
            {
                let result = if failed.load(Ordering::Acquire) {
                    Err("pipeline stage failed".to_string())
                } else {
                    service.serve(&call, queued_at.elapsed())
                };
                let _ = response.send(result);
            }
        });
    // Without the thread, the execution thread serves every call.
    let thread = thread.ok()?;
    let _ = queue.tier_thread.set(sender.clone());
    Some((sender, thread))
}

/// Stops the tier thread and waits for it, so the executor drains with no
/// tier call in progress.
fn stop_tier_thread(tier_thread: Option<(mpsc::Sender<TierMessage>, std::thread::JoinHandle<()>)>) {
    if let Some((sender, thread)) = tier_thread {
        let _ = sender.blocking_send(TierMessage::Stop);
        let _ = thread.join();
    }
}

fn serve_control(control: Control, thread_failed: &AtomicBool, executor: &mut impl StageExecution) {
    let Control::Tier {
        call,
        queued_at,
        response,
    } = control;
    let result = if thread_failed.load(Ordering::Acquire) {
        Err("pipeline stage failed".to_string())
    } else {
        executor.tier(&call, queued_at.elapsed())
    };
    let _ = response.send(result);
}

/// Serves the tier calls already queued.
fn serve_queued_control(
    queue: &mut CommandQueues,
    thread_failed: &AtomicBool,
    executor: &mut impl StageExecution,
) {
    while let Ok(control) = queue.control.try_recv() {
        serve_control(control, thread_failed, executor);
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_plan(
    thread_config: &WorkerConfig,
    thread_failed: &AtomicBool,
    events_tx: &mut ExecutionEvents<'_>,
    executor: &mut impl StageExecution,
    queue: &mut CommandQueues,
    peeked: &mut Option<Command>,
    plan: &PipelinePlan,
    previous_work: &mut u64,
    generations: &mut [u64],
) -> bool {
    let slot = plan.slot_id as usize;
    if plan.work_id <= *previous_work || plan.slot_generation <= generations[slot] {
        send_failure(
            events_tx,
            thread_config,
            plan,
            "nonmonotonic work or slot generation".into(),
        );
        thread_failed.store(true, Ordering::Release);
        return true;
    }
    *previous_work = plan.work_id;
    generations[slot] = plan.slot_generation;
    if !send_completion(
        events_tx,
        thread_config,
        plan,
        PipelineCompletionKind::Acknowledged,
    ) {
        return false;
    }
    // Tier calls queued while the plan launches run while it computes.
    let result = executor.launch(plan).and_then(|()| {
        serve_queued_control(queue, thread_failed, executor);
        if peeked.is_none() {
            *peeked = queue.plans.try_recv().ok();
        }
        let next = match peeked.as_ref() {
            Some(Command::Plan(next)) if follows(plan, next, generations) => Some(next),
            _ => None,
        };
        executor.complete(plan, next)
    });
    match result {
        Err(reason) => {
            thread_failed.store(true, Ordering::Release);
            send_failure(events_tx, thread_config, plan, reason);
        }
        Ok(tokens) => {
            let expected = plan.rows.iter().filter(|r| r.sample).count();
            let tail = thread_config.stage_id + 1 == thread_config.num_stages;
            // Under speculation a row emits several tokens, so its count is
            // the row's; the coordinator checks each row's tokens.
            let rows = tokens.as_ref().map_or(0, |samples| {
                if samples.emitted.is_empty() {
                    samples.tokens.len()
                } else {
                    samples.emitted.len()
                }
            });
            if (tail && rows != expected) || (!tail && tokens.is_some()) {
                thread_failed.store(true, Ordering::Release);
                send_failure(
                    events_tx,
                    thread_config,
                    plan,
                    "executor returned incompatible sample rows".into(),
                );
                return true;
            }
            if thread_config.stage_id > 0
                && !send_completion(
                    events_tx,
                    thread_config,
                    plan,
                    PipelineCompletionKind::Receive,
                )
            {
                return false;
            }
            if !send_completion(
                events_tx,
                thread_config,
                plan,
                PipelineCompletionKind::Compute,
            ) {
                return false;
            }
            if !tail
                && !send_completion(events_tx, thread_config, plan, PipelineCompletionKind::Send)
            {
                return false;
            }
            if let Some(samples) = tokens
                && !samples.tokens.is_empty()
                && events_tx
                    .blocking_send(Ok(make_event(
                        thread_config,
                        plan,
                        Payload::Samples(samples),
                    )))
                    .is_err()
            {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(work: u64, slot: u32, generation: u64) -> PipelinePlan {
        PipelinePlan {
            work_id: work,
            slot_id: slot,
            slot_generation: generation,
            ..PipelinePlan::default()
        }
    }

    #[test]
    fn only_a_plan_that_would_pass_the_order_checks_follows() {
        let generations = [4, 2];
        let current = plan(10, 0, 5);
        assert!(follows(&current, &plan(11, 1, 3), &generations));
        // Its slot's generation after the current plan, not before it.
        assert!(follows(&current, &plan(11, 0, 6), &generations));
        assert!(!follows(&current, &plan(11, 0, 5), &generations));
        assert!(!follows(&current, &plan(11, 1, 2), &generations));
        assert!(!follows(&current, &plan(10, 1, 3), &generations));
        assert!(!follows(&current, &plan(11, 7, 3), &generations));
    }
}
