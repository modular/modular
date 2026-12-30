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
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::ThreadId,
    time::{Duration, Instant},
};

use engine_pp::{
    PROTOCOL_VERSION,
    client::{WorkerClients, WorkerConnection},
    coordinator::Coordinator,
    tier::{TierCall, TierDone, TierReply, WireHolds, decode, encode},
    worker::{StageExecution, TierService, WorkerConfig, WorkerService},
};
use engine_proto::v1::{
    PipelineEventsRequest, PipelineExportDescriptor, PipelineIdentity, PipelineInitializeRequest,
    PipelinePlan, PipelineRow, PipelineSamples, pipeline_worker_client::PipelineWorkerClient,
    pipeline_worker_server::PipelineWorkerServer,
};
use tokio::{
    net::TcpListener,
    sync::{mpsc, oneshot},
};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};

const TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug)]
enum Record {
    Execute(u64, ThreadId),
    Launch(u64),
    Ahead(u64, Option<u64>),
    Drain(ThreadId),
    /// The thread that served the call, and how long the call queued for it.
    Tier(ThreadId, Duration),
}
struct Recording {
    export: bool,
    records: mpsc::UnboundedSender<Record>,
}
impl StageExecution for Recording {
    fn export_descriptor(&self) -> Result<Option<PipelineExportDescriptor>, String> {
        Ok(self.export.then(PipelineExportDescriptor::default))
    }

    fn execute(&mut self, plan: &PipelinePlan) -> Result<Option<PipelineSamples>, String> {
        self.records
            .send(Record::Execute(plan.work_id, std::thread::current().id()))
            .unwrap();
        Ok(Some(PipelineSamples {
            tokens: plan
                .rows
                .iter()
                .filter(|row| row.sample)
                .map(|_| 42)
                .collect(),
            ..PipelineSamples::default()
        }))
    }
    fn drain(&mut self) -> Result<(), String> {
        self.records
            .send(Record::Drain(std::thread::current().id()))
            .unwrap();
        Ok(())
    }
    fn tier(&mut self, call: &[u8], queued: Duration) -> Result<Vec<u8>, String> {
        self.records
            .send(Record::Tier(std::thread::current().id(), queued))
            .unwrap();
        match decode::<TierCall>(call)? {
            TierCall::Poll => encode(&TierReply::Completions {
                done: vec![TierDone {
                    load: true,
                    id: 7,
                    ok: true,
                    landed: Vec::new(),
                    remote: Vec::new(),
                }],
                holds: WireHolds::default(),
            }),
            _ => Err("only polls here".into()),
        }
    }
}
fn identity() -> PipelineIdentity {
    PipelineIdentity {
        replica_id: "test".into(),
        epoch: 7,
    }
}
fn initialize() -> PipelineInitializeRequest {
    PipelineInitializeRequest {
        identity: Some(identity()),
        protocol_version: PROTOCOL_VERSION,
        artifact_digest: vec![1; 32],
        stage_id: 0,
        num_stages: 1,
        // A stage runs on every device its supervisor gave it.
        device_uuids: vec!["cpu-0".into(), "cpu-1".into()],
        leaf_ratios: vec![1, 10],
        huge_pages: 16,
    }
}
fn config() -> WorkerConfig {
    let request = initialize();
    WorkerConfig {
        identity: identity(),
        artifact_digest: request.artifact_digest,
        stage_id: 0,
        num_stages: 1,
        device_uuids: request.device_uuids,
        leaf_ratios: request.leaf_ratios,
        huge_pages: request.huge_pages,
        max_rows: 1,
        max_tokens: 1,
        window: 1,
    }
}
struct Server {
    endpoint: String,
    records: mpsc::UnboundedReceiver<Record>,
    owner: ThreadId,
    shutdown: Option<oneshot::Sender<()>>,
}
impl Drop for Server {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
    }
}
impl Server {
    async fn start() -> Self {
        Self::with_export(false).await
    }
    async fn with_export(export: bool) -> Self {
        let (records, receiver) = mpsc::unbounded_channel();
        let (owner_tx, owner_rx) = oneshot::channel();
        let ready = WorkerService::start_on_execution_thread(move || {
            owner_tx.send(std::thread::current().id()).unwrap();
            Ok((config(), Recording { export, records }))
        })
        .unwrap();
        let service = ready.await.unwrap().unwrap();
        let owner = owner_rx.await.unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let (shutdown, stopped) = oneshot::channel();
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(PipelineWorkerServer::new(service))
                .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                    let _ = stopped.await;
                })
                .await
                .unwrap();
        });
        Self {
            endpoint,
            records: receiver,
            owner,
            shutdown: Some(shutdown),
        }
    }
    async fn clients(&self) -> WorkerClients {
        WorkerClients::connect(
            vec![WorkerConnection {
                endpoint: self.endpoint.clone(),
                initialize: initialize(),
            }],
            1,
            TIMEOUT,
        )
        .await
        .unwrap()
    }
    async fn drained(&mut self) {
        let record = tokio::time::timeout(TIMEOUT, self.records.recv())
            .await
            .unwrap()
            .unwrap();
        match record {
            Record::Drain(owner) => assert_eq!(owner, self.owner),
            other @ (Record::Execute(..)
            | Record::Launch(_)
            | Record::Ahead(..)
            | Record::Tier(..)) => panic!("{other:?}"),
        }
        assert!(self.records.recv().await.is_none());
    }
}
fn plan(coordinator: &mut Coordinator, request: u64, sample: bool) -> PipelinePlan {
    coordinator
        .reserve(
            vec![PipelineRow {
                draft_tokens: 0,
                write_floor: 0,
                window_start: 0,
                seat: 1,
                sampling: None,
                request_id: request,
                step_id: 0,
                cached_length: 0,
                chunk_end: 1,
                sample,
                page_tables: vec![],
            }],
            vec![12],
            vec![0, 1],
            Instant::now(),
        )
        .unwrap()
}

#[tokio::test]
async fn samples_and_prefill_round_trip_and_drain_on_owner_thread() {
    let mut server = Server::start().await;
    let mut clients = server.clients().await;
    let mut coordinator = Coordinator::new(identity(), 1, 1).unwrap();
    for (request, sample) in [(1, true), (2, false)] {
        let plan = plan(&mut coordinator, request, sample);
        assert!(clients.publish(&mut coordinator, &plan).unwrap());
        while coordinator.in_flight() != 0 {
            let event = tokio::time::timeout(TIMEOUT, clients.events.recv())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            coordinator.event(&event, Instant::now()).unwrap();
        }
        let commits = coordinator.take_commits();
        assert_eq!(commits.len(), 1);
        assert_eq!(commits[0].tokens, Vec::from_iter(sample.then_some(42)));
        match server.records.recv().await.unwrap() {
            Record::Execute(work, owner) => {
                assert_eq!(work, plan.work_id);
                assert_eq!(owner, server.owner);
            }
            other @ (Record::Drain(_)
            | Record::Launch(_)
            | Record::Ahead(..)
            | Record::Tier(..)) => {
                panic!("{other:?}")
            }
        }
    }
    clients.drain(identity()).await.unwrap();
    server.drained().await;
}

#[tokio::test]
async fn dropping_idle_clients_drains_without_destroying_server() {
    let mut server = Server::start().await;
    let clients = server.clients().await;
    drop(clients);
    server.drained().await;
}

#[tokio::test]
async fn dropping_idle_event_stream_drains_without_plan_stream() {
    let mut server = Server::start().await;
    let mut client = PipelineWorkerClient::connect(server.endpoint.clone())
        .await
        .unwrap();
    client.initialize(initialize()).await.unwrap();
    let stream = client
        .events(PipelineEventsRequest {
            identity: Some(identity()),
        })
        .await
        .unwrap();
    drop(stream);
    server.drained().await;
}

#[tokio::test]
async fn initialization_rejects_identity_and_plan_rejects_geometry() {
    let mut server = Server::start().await;
    let mut client = PipelineWorkerClient::connect(server.endpoint.clone())
        .await
        .unwrap();
    let mut wrong = initialize();
    wrong.identity.as_mut().unwrap().epoch += 1;
    assert_eq!(
        client.initialize(wrong).await.unwrap_err().code(),
        tonic::Code::FailedPrecondition
    );
    // The coordinator and the stage name the stage's devices in one order:
    // the first holds the stage's boundary.
    let mut reordered = initialize();
    reordered.device_uuids.reverse();
    assert_eq!(
        client.initialize(reordered).await.unwrap_err().code(),
        tonic::Code::FailedPrecondition
    );
    client.initialize(initialize()).await.unwrap();
    let (sender, receiver) = mpsc::channel(1);
    sender
        .send(PipelinePlan {
            identity: Some(identity()),
            work_id: 1,
            slot_generation: 1,
            logical_tokens: 2,
            padded_tokens: 2,
            token_ids: vec![1, 2],
            ..PipelinePlan::default()
        })
        .await
        .unwrap();
    assert_eq!(
        client
            .plans(ReceiverStream::new(receiver))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::InvalidArgument
    );
    server.drained().await;
}

#[tokio::test]
async fn plan_eof_does_not_authorize_export_drain() {
    let mut server = Server::with_export(true).await;
    let mut client = PipelineWorkerClient::connect(server.endpoint.clone())
        .await
        .unwrap();
    client.initialize(initialize()).await.unwrap();
    let mut events = client
        .events(PipelineEventsRequest {
            identity: Some(identity()),
        })
        .await
        .unwrap()
        .into_inner();
    client
        .plans(tokio_stream::empty::<PipelinePlan>())
        .await
        .unwrap();
    // The worker owns the only event sender. EOF proves it finished teardown.
    assert!(
        tokio::time::timeout(TIMEOUT, events.message())
            .await
            .unwrap()
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        server.records.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    ));
}

#[tokio::test]
async fn plan_eof_drains_idle_executor() {
    let mut server = Server::start().await;
    let mut client = PipelineWorkerClient::connect(server.endpoint.clone())
        .await
        .unwrap();
    client.initialize(initialize()).await.unwrap();
    let (sender, receiver) = mpsc::channel::<PipelinePlan>(1);
    drop(sender);
    client.plans(ReceiverStream::new(receiver)).await.unwrap();
    server.drained().await;
}

#[tokio::test]
async fn declared_stage_count_is_checked_before_connecting() {
    let mut request = initialize();
    request.num_stages = 2;
    let result = WorkerClients::connect(
        vec![WorkerConnection {
            endpoint: "http://127.0.0.1:0".into(),
            initialize: request,
        }],
        1,
        TIMEOUT,
    )
    .await;
    let Err(error) = result else {
        panic!("incomplete topology accepted");
    };
    assert!(error.contains("stage count"), "{error}");
}

#[tokio::test]
async fn tier_calls_run_on_the_owner_thread_and_check_the_epoch() {
    let mut server = Server::start().await;
    let mut clients = server.clients().await;
    let tier = clients.tier_client(identity());
    let replies = tier.call_all(&TierCall::Poll, TIMEOUT).await;
    assert_eq!(
        replies,
        vec![Ok(TierReply::Completions {
            done: vec![TierDone {
                load: true,
                id: 7,
                ok: true,
                landed: Vec::new(),
                remote: Vec::new(),
            }],
            holds: WireHolds::default(),
        })]
    );
    match server.records.recv().await.unwrap() {
        Record::Tier(owner, _) => assert_eq!(owner, server.owner),
        other => panic!("{other:?}"),
    }
    // The stage's own refusal reaches the caller as an error.
    let refused = tier
        .call_all(
            &TierCall::Save {
                items: vec![],
                requests: vec![],
            },
            TIMEOUT,
        )
        .await;
    assert!(refused[0].as_ref().unwrap_err().contains("only polls"));
    assert!(matches!(
        server.records.recv().await,
        Some(Record::Tier(..))
    ));
    let stale = clients.tier_client(PipelineIdentity {
        replica_id: "test".into(),
        epoch: 8,
    });
    let stale = stale.call_all(&TierCall::Poll, TIMEOUT).await;
    assert!(stale[0].as_ref().unwrap_err().contains("epoch mismatch"));
    clients.drain(identity()).await.unwrap();
    server.drained().await;
}

/// Records the plan each execution is handed as the next one, and holds the
/// execution thread in a tier call until released.
struct Peeking {
    records: mpsc::UnboundedSender<Record>,
    release: std::sync::mpsc::Receiver<()>,
    /// Hold each launch until released, too.
    hold_launch: bool,
    /// Hold each completion until released, too.
    hold_complete: bool,
    /// Serves off-device tier calls on the stage's tier thread.
    service: Option<Answering>,
}

/// Answers every call on the tier thread at once, recording it.
struct Answering {
    records: mpsc::UnboundedSender<Record>,
}

impl TierService for Answering {
    fn serve(&mut self, _call: &[u8], queued: Duration) -> Result<Vec<u8>, String> {
        self.records
            .send(Record::Tier(std::thread::current().id(), queued))
            .unwrap();
        encode(&TierReply::Completions {
            done: vec![],
            holds: WireHolds::default(),
        })
    }
}

impl StageExecution for Peeking {
    fn execute(&mut self, plan: &PipelinePlan) -> Result<Option<PipelineSamples>, String> {
        self.complete(plan, None)
    }

    fn launch(&mut self, plan: &PipelinePlan) -> Result<(), String> {
        self.records.send(Record::Launch(plan.work_id)).unwrap();
        if self.hold_launch {
            self.release.recv().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn complete(
        &mut self,
        plan: &PipelinePlan,
        next: Option<&PipelinePlan>,
    ) -> Result<Option<PipelineSamples>, String> {
        self.records
            .send(Record::Ahead(plan.work_id, next.map(|next| next.work_id)))
            .unwrap();
        if self.hold_complete {
            self.release.recv().map_err(|e| e.to_string())?;
        }
        Ok(None)
    }

    fn drain(&mut self) -> Result<(), String> {
        self.records
            .send(Record::Drain(std::thread::current().id()))
            .unwrap();
        Ok(())
    }

    fn tier(&mut self, _call: &[u8], queued: Duration) -> Result<Vec<u8>, String> {
        self.records
            .send(Record::Tier(std::thread::current().id(), queued))
            .unwrap();
        self.release.recv().map_err(|e| e.to_string())?;
        encode(&TierReply::Completions {
            done: vec![],
            holds: WireHolds::default(),
        })
    }

    fn tier_service(&mut self) -> Option<Box<dyn TierService>> {
        self.service
            .take()
            .map(|service| Box::new(service) as Box<dyn TierService>)
    }
}

#[tokio::test]
async fn the_execution_thread_hands_each_plan_the_one_queued_behind_it() {
    let (records, mut recorded) = mpsc::unbounded_channel();
    let (release, released) = std::sync::mpsc::channel();
    let ready = WorkerService::start_on_execution_thread(move || {
        let mut config = config();
        config.window = 2;
        Ok((
            config,
            Peeking {
                records,
                release: released,
                hold_launch: false,
                hold_complete: false,
                service: None,
            },
        ))
    })
    .unwrap();
    let service = ready.await.unwrap().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (shutdown, stopped) = oneshot::channel::<()>();
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(PipelineWorkerServer::new(service))
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    let mut clients = WorkerClients::connect(
        vec![WorkerConnection {
            endpoint,
            initialize: initialize(),
        }],
        2,
        TIMEOUT,
    )
    .await
    .unwrap();
    // Hold the execution thread so both plans queue before it takes one.
    let tier = clients.tier_client(identity());
    let held = tokio::spawn(async move { tier.call_all(&TierCall::Poll, TIMEOUT).await });
    assert!(matches!(recorded.recv().await, Some(Record::Tier(..))));
    let mut coordinator = Coordinator::new(identity(), 1, 2).unwrap();
    let first = plan(&mut coordinator, 1, false);
    assert!(clients.publish(&mut coordinator, &first).unwrap());
    let second = plan(&mut coordinator, 2, false);
    assert!(clients.publish(&mut coordinator, &second).unwrap());
    // Publication returns before the plans cross the stream.
    tokio::time::sleep(Duration::from_millis(300)).await;
    release.send(()).unwrap();
    held.await.unwrap();
    let mut calls = vec![];
    while calls.len() < 4 {
        match tokio::time::timeout(TIMEOUT, recorded.recv())
            .await
            .unwrap()
        {
            Some(Record::Launch(work)) => calls.push((work, None, true)),
            Some(Record::Ahead(work, next)) => calls.push((work, next, false)),
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(
        calls,
        [
            (first.work_id, None, true),
            (first.work_id, Some(second.work_id), false),
            (second.work_id, None, true),
            (second.work_id, None, false),
        ]
    );
    clients.drain(identity()).await.unwrap();
    assert!(matches!(recorded.recv().await, Some(Record::Drain(_))));
    let _ = shutdown.send(());
}

#[tokio::test]
async fn tier_calls_queued_during_a_launch_run_before_its_completion() {
    let (records, mut recorded) = mpsc::unbounded_channel();
    let (release, released) = std::sync::mpsc::channel();
    let ready = WorkerService::start_on_execution_thread(move || {
        Ok((
            config(),
            Peeking {
                records,
                release: released,
                hold_launch: true,
                hold_complete: false,
                service: None,
            },
        ))
    })
    .unwrap();
    let service = ready.await.unwrap().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (shutdown, stopped) = oneshot::channel::<()>();
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(PipelineWorkerServer::new(service))
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    let mut clients = WorkerClients::connect(
        vec![WorkerConnection {
            endpoint,
            initialize: initialize(),
        }],
        1,
        TIMEOUT,
    )
    .await
    .unwrap();
    let mut coordinator = Coordinator::new(identity(), 1, 1).unwrap();
    let plan = plan(&mut coordinator, 1, false);
    assert!(clients.publish(&mut coordinator, &plan).unwrap());
    // The launch holds the thread; a tier call queues behind it.
    match tokio::time::timeout(TIMEOUT, recorded.recv())
        .await
        .unwrap()
    {
        Some(Record::Launch(work)) => assert_eq!(work, plan.work_id),
        other => panic!("{other:?}"),
    }
    let tier = clients.tier_client(identity());
    let call = tokio::spawn(async move { tier.call_all(&TierCall::Poll, TIMEOUT).await });
    // Publication returns before the call crosses its stream.
    tokio::time::sleep(Duration::from_millis(300)).await;
    // Release the launch, then the tier call it lets through.
    release.send(()).unwrap();
    release.send(()).unwrap();
    call.await.unwrap();
    match tokio::time::timeout(TIMEOUT, recorded.recv())
        .await
        .unwrap()
    {
        // The call reports the time it queued behind the held launch.
        Some(Record::Tier(_, queued)) => {
            assert!(queued >= Duration::from_millis(250), "{queued:?}");
        }
        other => panic!("the tier call runs before the plan completes: {other:?}"),
    }
    match tokio::time::timeout(TIMEOUT, recorded.recv())
        .await
        .unwrap()
    {
        Some(Record::Ahead(work, None)) => assert_eq!(work, plan.work_id),
        other => panic!("{other:?}"),
    }
    clients.drain(identity()).await.unwrap();
    assert!(matches!(recorded.recv().await, Some(Record::Drain(_))));
    let _ = shutdown.send(());
}

#[tokio::test]
async fn a_peeked_plan_launches_before_the_tier_calls_queued_ahead_of_it() {
    let (records, mut recorded) = mpsc::unbounded_channel();
    let (release, released) = std::sync::mpsc::channel();
    let ready = WorkerService::start_on_execution_thread(move || {
        let mut config = config();
        config.window = 2;
        Ok((
            config,
            Peeking {
                records,
                release: released,
                hold_launch: false,
                hold_complete: true,
                service: None,
            },
        ))
    })
    .unwrap();
    let service = ready.await.unwrap().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (shutdown, stopped) = oneshot::channel::<()>();
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(PipelineWorkerServer::new(service))
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    let mut clients = WorkerClients::connect(
        vec![WorkerConnection {
            endpoint,
            initialize: initialize(),
        }],
        2,
        TIMEOUT,
    )
    .await
    .unwrap();
    let tier = clients.tier_client(identity());
    let mut next_record = async || match tokio::time::timeout(TIMEOUT, recorded.recv())
        .await
        .unwrap()
    {
        Some(Record::Launch(work)) => format!("launch {work}"),
        Some(Record::Ahead(work, next)) => format!("complete {work} next {next:?}"),
        Some(Record::Tier(..)) => "tier".to_string(),
        other => panic!("{other:?}"),
    };
    // Hold the thread in a tier call while both plans queue.
    let held = {
        let tier = tier.clone();
        tokio::spawn(async move { tier.call_all(&TierCall::Poll, TIMEOUT).await })
    };
    assert_eq!(next_record().await, "tier");
    let mut coordinator = Coordinator::new(identity(), 1, 2).unwrap();
    let first = plan(&mut coordinator, 1, false);
    assert!(clients.publish(&mut coordinator, &first).unwrap());
    let second = plan(&mut coordinator, 2, false);
    assert!(clients.publish(&mut coordinator, &second).unwrap());
    tokio::time::sleep(Duration::from_millis(300)).await;
    release.send(()).unwrap();
    held.await.unwrap();
    assert_eq!(next_record().await, format!("launch {}", first.work_id));
    assert_eq!(
        next_record().await,
        format!("complete {} next Some({})", first.work_id, second.work_id)
    );
    // A tier call queues while the first plan completes; the peeked second
    // plan launches before it.
    let call = tokio::spawn(async move { tier.call_all(&TierCall::Poll, TIMEOUT).await });
    tokio::time::sleep(Duration::from_millis(300)).await;
    release.send(()).unwrap();
    assert_eq!(next_record().await, format!("launch {}", second.work_id));
    assert_eq!(next_record().await, "tier");
    release.send(()).unwrap();
    call.await.unwrap();
    assert_eq!(
        next_record().await,
        format!("complete {} next None", second.work_id)
    );
    release.send(()).unwrap();
    clients.drain(identity()).await.unwrap();
    assert!(matches!(recorded.recv().await, Some(Record::Drain(_))));
    let _ = shutdown.send(());
}

/// With a tier thread, a poll is answered while the execution thread is held
/// in a launch, and a load still waits for the execution thread.
#[tokio::test]
async fn a_tier_thread_answers_a_poll_while_a_launch_holds_the_execution_thread() {
    let (records, mut recorded) = mpsc::unbounded_channel();
    let (release, released) = std::sync::mpsc::channel();
    let answering = Answering {
        records: records.clone(),
    };
    let ready = WorkerService::start_on_execution_thread(move || {
        Ok((
            config(),
            Peeking {
                records,
                release: released,
                hold_launch: true,
                hold_complete: false,
                service: Some(answering),
            },
        ))
    })
    .unwrap();
    let service = ready.await.unwrap().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (shutdown, stopped) = oneshot::channel::<()>();
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(PipelineWorkerServer::new(service))
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    let mut clients = WorkerClients::connect(
        vec![WorkerConnection {
            endpoint,
            initialize: initialize(),
        }],
        1,
        TIMEOUT,
    )
    .await
    .unwrap();
    let mut coordinator = Coordinator::new(identity(), 1, 1).unwrap();
    let plan = plan(&mut coordinator, 1, false);
    assert!(clients.publish(&mut coordinator, &plan).unwrap());
    match tokio::time::timeout(TIMEOUT, recorded.recv())
        .await
        .unwrap()
    {
        Some(Record::Launch(work)) => assert_eq!(work, plan.work_id),
        other => panic!("{other:?}"),
    }
    let tier = clients.tier_client(identity());
    let polled = tokio::time::timeout(TIMEOUT, tier.call_all(&TierCall::Poll, TIMEOUT))
        .await
        .expect("the poll does not wait for the held launch");
    assert!(polled[0].is_ok(), "{polled:?}");
    assert!(matches!(recorded.recv().await, Some(Record::Tier(..))));
    let load = TierCall::Load {
        id: 1,
        request: 1,
        items: Vec::new(),
        hint: None,
    };
    let loading = tokio::spawn(async move { tier.call_all(&load, TIMEOUT).await });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        !loading.is_finished(),
        "a load waits for the execution thread"
    );
    // Release the launch, then the load it lets through.
    release.send(()).unwrap();
    release.send(()).unwrap();
    assert!(loading.await.unwrap()[0].is_ok());
    clients.drain(identity()).await.unwrap();
    let _ = shutdown.send(());
}

/// Holds each call on the tier thread until released, and marks itself
/// dropped.
struct Holding {
    serving: mpsc::UnboundedSender<()>,
    release: std::sync::mpsc::Receiver<()>,
    dropped: Arc<AtomicBool>,
}

impl TierService for Holding {
    fn serve(&mut self, _call: &[u8], _queued: Duration) -> Result<Vec<u8>, String> {
        self.serving.send(()).unwrap();
        self.release.recv().map_err(|e| e.to_string())?;
        encode(&TierReply::Completions {
            done: vec![],
            holds: WireHolds::default(),
        })
    }
}

impl Drop for Holding {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

/// Reports, as it drains, whether its tier service was already dropped.
struct Draining {
    service: Option<Holding>,
    dropped: Arc<AtomicBool>,
    drained: mpsc::UnboundedSender<bool>,
}

impl StageExecution for Draining {
    fn execute(&mut self, _plan: &PipelinePlan) -> Result<Option<PipelineSamples>, String> {
        Ok(None)
    }

    fn drain(&mut self) -> Result<(), String> {
        self.drained
            .send(self.dropped.load(Ordering::Acquire))
            .unwrap();
        Ok(())
    }

    fn tier_service(&mut self) -> Option<Box<dyn TierService>> {
        self.service
            .take()
            .map(|service| Box::new(service) as Box<dyn TierService>)
    }
}

enum Teardown {
    Drain,
    Disconnect,
}

/// Starts a drain or a disconnect while the tier thread is in a call, and
/// checks the stage drains only after the call finished and the tier service
/// was dropped.
async fn the_tier_service_stops_before_the_stage_drains(teardown: Teardown) {
    let (serving, mut served) = mpsc::unbounded_channel();
    let (release, released) = std::sync::mpsc::channel();
    let (drained, mut drains) = mpsc::unbounded_channel();
    let dropped = Arc::new(AtomicBool::new(false));
    let executor = Draining {
        service: Some(Holding {
            serving,
            release: released,
            dropped: dropped.clone(),
        }),
        dropped,
        drained,
    };
    let ready = WorkerService::start_on_execution_thread(move || Ok((config(), executor))).unwrap();
    let service = ready.await.unwrap().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (shutdown, stopped) = oneshot::channel::<()>();
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(PipelineWorkerServer::new(service))
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    let mut clients = WorkerClients::connect(
        vec![WorkerConnection {
            endpoint,
            initialize: initialize(),
        }],
        1,
        TIMEOUT,
    )
    .await
    .unwrap();
    let tier = clients.tier_client(identity());
    let polled = tokio::spawn(async move { tier.call_all(&TierCall::Poll, TIMEOUT).await });
    tokio::time::timeout(TIMEOUT, served.recv())
        .await
        .unwrap()
        .unwrap();
    let draining = match teardown {
        Teardown::Drain => Some(tokio::spawn(async move { clients.drain(identity()).await })),
        Teardown::Disconnect => {
            drop(clients);
            None
        }
    };
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        drains.try_recv().is_err(),
        "the stage drains while its tier thread is in a call"
    );
    release.send(()).unwrap();
    let service_dropped = tokio::time::timeout(TIMEOUT, drains.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(
        service_dropped,
        "the stage drains before its tier service is dropped"
    );
    if let Some(draining) = draining {
        draining.await.unwrap().unwrap();
        assert!(polled.await.unwrap()[0].is_ok());
    }
    let _ = shutdown.send(());
}

#[tokio::test]
async fn a_drain_waits_for_the_tier_thread_to_stop() {
    the_tier_service_stops_before_the_stage_drains(Teardown::Drain).await;
}

#[tokio::test]
async fn a_disconnect_waits_for_the_tier_thread_to_stop() {
    the_tier_service_stops_before_the_stage_drains(Teardown::Disconnect).await;
}
