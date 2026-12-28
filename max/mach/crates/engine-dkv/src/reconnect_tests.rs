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
    collections::{BTreeSet, HashMap},
    sync::{
        Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use dkv_connector::{
    BufferUnit, Connector, ConnectorConfig, FabricAgent, HintUnused, PeerDescriptor, RealDialer,
    ShardBuffers, connect_rpc_client,
};
use dkv_fabric::{Topology, testing};
use dkv_memxfer::TransferStatus;
use dkv_proto::{
    AcquireBlocksResponse, AcquiredBlock, BlockLocation, BlockMetadata, CacheHint, CacheHintGroup,
    CacheHintInstance, CacheHintSource, ExchangeMetadataResponse, HeartbeatResponse,
    NotReadyResponse, PresenceBlocksResponse, ReadBlocksResponse, RegisterBlocksResponse,
    ReleaseBlocksResponse, RpcRequest, RpcResponse, ShareState, TouchBlocksResponse,
    pack_seq_hashes, rpc_request::Request as Q, rpc_response::Response as A,
};
use engine_core::{
    Admitted, BatchRow, BatchView, CommitPhase, KvAdmit, KvRelease, RequestId, StepPhase,
};
use engine_kv::{
    TierCompletion, UnifiedKvCache,
    pool::{
        LittleId, LoadId, LoadPlan, ReqId, SaveId, SaveItem,
        testing::{TestSpec, family_prompt},
        tier::LoadItem,
    },
};
use page_hash::PageKey;
use prost::Message;
use tokio::sync::{Mutex as AsyncMutex, Notify, Semaphore};
use zeromq::{Endpoint, RepSocket, Socket, SocketRecv, SocketSend};

use super::*;
use crate::LeafTier;

/// One leaf of a request's lookup or load, asked as the tier asks every leaf
/// of one.
impl ConnectorStore {
    fn lookup(&self, replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<Vec<bool>> {
        self.lookup_hinted(replica, leaf, hashes, &[], None)
    }

    fn lookup_hinted(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        page_indices: &[u32],
        hint: Option<&[u8]>,
    ) -> Option<Vec<bool>> {
        let ask = LeafLookup {
            leaf,
            hashes,
            page_indices,
        };
        self.lookup_leaves(replica, &[ask], hint).pop().flatten()
    }

    fn post_load(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        dst: &[u32],
    ) -> std::result::Result<Box<dyn StoreHandle>, PostFailure> {
        self.post_load_hinted(replica, leaf, hashes, &[], dst, None)
    }

    fn post_load_hinted(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        page_indices: &[u32],
        dst: &[u32],
        hint: Option<&[u8]>,
    ) -> std::result::Result<Box<dyn StoreHandle>, PostFailure> {
        let load = LeafPost {
            leaf,
            hashes,
            page_indices,
            dst,
        };
        (self.post_load_leaves(replica, &[load], hint).pop()).expect("one result per load")
    }
}

/// Polls a load until its round has posted it, or refused it, for at most
/// `limit`.
fn wait_for_round(load: &mut dyn StoreHandle, limit: Duration) -> HandleState {
    within(limit, || {
        load.poll() != HandleState::Pending || load.posted().is_some()
    });
    load.poll()
}

async fn server(epoch: &str) -> (tokio::task::JoinHandle<()>, u16) {
    serve(epoch, true).await
}

/// A mock dKV that answers everything except settles when `answer_settles`
/// is off: a register or release then hangs, as one does against a dKV that
/// is restarting. It binds a loopback port the OS picks, returned beside it,
/// because a port chosen first can be taken by another test before the bind.
/// tcp, not ipc: an ipc endpoint takes the same-host slab path, which a mock
/// without an fd socket refuses.
async fn serve(epoch: &str, answer_settles: bool) -> (tokio::task::JoinHandle<()>, u16) {
    serve_as("store", epoch, answer_settles).await
}

/// [`serve`] under the instance and NIXL agent name `name`, so a test can
/// stand up a peer beside the co-located dKV.
async fn serve_as(
    name: &str,
    epoch: &str,
    answer_settles: bool,
) -> (tokio::task::JoinHandle<()>, u16) {
    serve_holding(name, epoch, answer_settles, Holdings::default()).await
}

/// The endpoint of a mock dKV on `port`.
fn loopback(port: u16) -> String {
    format!("tcp://127.0.0.1:{port}")
}

#[derive(Clone, Copy, Debug, Default)]
enum AcquireReply {
    #[default]
    Allocated,
    Existing,
    Capacity,
}

/// What a mock dKV advertises and holds beyond answering every block resident,
/// and the block ops it was sent.
#[derive(Clone, Default)]
struct Holdings {
    /// How an acquire is answered.
    acquire_reply: AcquireReply,
    /// Optional server behaviors advertised during the handshake.
    server_capabilities: u64,
    /// Advertise `presence_blocks` at the handshake and answer it.
    presence: bool,
    /// Blocks only G2 holds while its staging pool is exhausted: presence
    /// reports them, and a read omits them, as dKV omits a block it cannot
    /// stage.
    g2_only: Vec<u64>,
    /// Blocks presence reports missing.
    absent: Vec<u64>,
    /// How long each presence query waits for its answer.
    presence_delay: Duration,
    /// Shed every presence query, as dKV does when its light lane is full.
    presence_shed: bool,
    /// Shed this many presence queries before answering, as dKV does while
    /// its light lane's backlog is full.
    presence_sheds_left: Arc<AtomicUsize>,
    /// How long each read waits for its answer.
    read_delay: Duration,
    /// When set, each save's acquire waits for a permit before it answers, so
    /// a test can look at the connector while the acquire is in flight.
    acquire_hold: Option<Arc<Semaphore>>,
    /// Hold nothing until it is registered here: presence and reads answer
    /// only the registered blocks, as a dKV that started empty does.
    holds_only_registered: bool,
    /// While set, every handshake is refused for want of room: a retriable
    /// storage error, which dKV answers as `NotReady`.
    refuse_admission: Arc<AtomicBool>,
    /// The tenant and owner group of every handshake request, in arrival
    /// order, the client's own retries of a refused one included.
    handshakes: Arc<Mutex<Vec<(String, i32)>>>,
    /// Those of [`handshakes`](Self::handshakes) that arrived before the
    /// first heartbeat this dKV served. A poller's reconnect follows a probe
    /// it answered, so these are the bring-up's own.
    boot_handshakes: Arc<Mutex<Vec<(String, i32)>>>,
    /// Set once this dKV has served a heartbeat.
    probed: Arc<AtomicBool>,
    /// Every block registered here, in the order the registers arrived.
    registered: Arc<Mutex<Vec<u64>>>,
    ops: Arc<Mutex<Vec<&'static str>>>,
}

impl Holdings {
    fn saw(&self, op: &'static str) -> bool {
        self.ops.lock().unwrap().contains(&op)
    }

    fn times(&self, op: &'static str) -> usize {
        self.ops
            .lock()
            .unwrap()
            .iter()
            .filter(|o| **o == op)
            .count()
    }

    fn registered(&self) -> Vec<u64> {
        self.registered.lock().unwrap().clone()
    }

    fn handshakes(&self) -> Vec<(String, i32)> {
        self.handshakes.lock().unwrap().clone()
    }

    fn boot_handshakes(&self) -> Vec<(String, i32)> {
        self.boot_handshakes.lock().unwrap().clone()
    }

    /// Whether this dKV holds `hash`, as presence and reads answer it.
    fn holds(&self, hash: u64) -> bool {
        !self.holds_only_registered || self.registered.lock().unwrap().contains(&hash)
    }
}

/// [`serve_as`] holding `holdings`.
#[allow(clippy::too_many_lines)] // One mock dKV, every op it answers.
async fn serve_holding(
    name: &str,
    epoch: &str,
    answer_settles: bool,
    holdings: Holdings,
) -> (tokio::task::JoinHandle<()>, u16) {
    let mut socket = RepSocket::new();
    let Endpoint::Tcp(_, port) = socket.bind("tcp://127.0.0.1:0").await.unwrap() else {
        panic!("the mock dKV listens on tcp");
    };
    let name = name.to_owned();
    let epoch = epoch.to_owned();
    let mock = tokio::spawn(async move {
        loop {
            let Ok(message) = socket.recv().await else {
                tokio::time::sleep(Duration::from_millis(10)).await;
                continue;
            };
            let bytes = Vec::<u8>::try_from(message).unwrap();
            let request = RpcRequest::decode(bytes.as_slice())
                .unwrap()
                .request
                .unwrap();
            let op = match request {
                Q::ReadBlocks(_) => "read_blocks",
                Q::ReleaseBlocks(_) => "release_blocks",
                Q::RegisterBlocks(_) => "register_blocks",
                Q::PresenceBlocks(_) => "presence_blocks",
                Q::AcquireBlocks(_) => "acquire_blocks",
                Q::ExchangeMetadata(_) => "exchange_metadata",
                Q::Heartbeat(_) => "heartbeat",
                Q::TouchBlocks(_) => "touch_blocks",
            };
            holdings.ops.lock().unwrap().push(op);
            if !answer_settles && matches!(request, Q::RegisterBlocks(_) | Q::ReleaseBlocks(_)) {
                std::future::pending::<()>().await;
            }
            match &request {
                Q::ExchangeMetadata(req) => {
                    let asked = (req.tenant_id.clone(), req.owner_group_id);
                    if !holdings.probed.load(Ordering::Acquire) {
                        holdings.boot_handshakes.lock().unwrap().push(asked.clone());
                    }
                    holdings.handshakes.lock().unwrap().push(asked);
                }
                Q::Heartbeat(_) => holdings.probed.store(true, Ordering::Release),
                _ => {}
            }
            let response = match request {
                Q::ExchangeMetadata(_) if holdings.refuse_admission.load(Ordering::Relaxed) => {
                    A::NotReady(NotReadyResponse {
                        reason: "failed to exchange metadata: admission refused: no free slice"
                            .to_owned(),
                    })
                }
                Q::ExchangeMetadata(_) => A::ExchangeMetadata(ExchangeMetadataResponse {
                    agent_metadata: testing::metadata(&name),
                    agent_name: name.clone(),
                    page_bytes: 4096,
                    total_num_pages: 4,
                    base_addr: 0x10000,
                    hostname: "remote-mock".to_owned(),
                    backend: "UCX".to_owned(),
                    instance_name: name.clone(),
                    epoch: epoch.clone(),
                    capability_token: vec![0x5a; 16],
                    supports_presence: holdings.presence,
                    server_capabilities: holdings.server_capabilities,
                    ..Default::default()
                }),
                Q::Heartbeat(_) => A::Heartbeat(HeartbeatResponse {
                    epoch: epoch.clone(),
                    instance_name: name.clone(),
                    share_state: ShareState::Live as i32,
                }),
                Q::AcquireBlocks(_) if matches!(holdings.acquire_reply, AcquireReply::Capacity) => {
                    A::Error(dkv_proto::ErrorResponse {
                        message: "G1 full".to_owned(),
                        code: dkv_proto::error_response::Code::Capacity as i32,
                    })
                }
                Q::AcquireBlocks(request) => {
                    if let Some(hold) = &holdings.acquire_hold {
                        hold.acquire().await.unwrap().forget();
                    }
                    A::AcquireBlocks(AcquireBlocksResponse {
                        blocks: request
                            .blocks
                            .into_iter()
                            .map(|block| AcquiredBlock {
                                metadata: Some(BlockMetadata {
                                    key: block.key,
                                    length: 4096,
                                    addr: 0x10000,
                                    ..Default::default()
                                }),
                                newly_acquired: !matches!(
                                    holdings.acquire_reply,
                                    AcquireReply::Existing
                                ),
                            })
                            .collect(),
                    })
                }
                Q::ReadBlocks(request) => {
                    tokio::time::sleep(holdings.read_delay).await;
                    A::ReadBlocks(ReadBlocksResponse {
                        locations: request
                            .keys
                            .into_iter()
                            .filter(|key| {
                                !holdings.g2_only.contains(&key.seq_hash)
                                    && holdings.holds(key.seq_hash)
                            })
                            .map(|key| BlockLocation {
                                key: Some(key),
                                tier: 1,
                                length: 4096,
                                addr: 0x10000,
                                ..Default::default()
                            })
                            .collect(),
                    })
                }
                Q::ReleaseBlocks(_) => A::ReleaseBlocks(ReleaseBlocksResponse::default()),
                Q::TouchBlocks(_) => A::TouchBlocks(TouchBlocksResponse::default()),
                Q::RegisterBlocks(request) => {
                    holdings
                        .registered
                        .lock()
                        .unwrap()
                        .extend(request.keys.iter().map(|key| key.seq_hash));
                    A::RegisterBlocks(RegisterBlocksResponse::default())
                }
                Q::PresenceBlocks(request) if holdings.presence => {
                    tokio::time::sleep(holdings.presence_delay).await;
                    let shed = holdings.presence_shed
                        || holdings
                            .presence_sheds_left
                            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
                            .is_ok();
                    let mut resident = vec![0u8; request.keys.len().div_ceil(8)];
                    for (i, key) in request.keys.iter().enumerate() {
                        if !shed
                            && !holdings.absent.contains(&key.seq_hash)
                            && holdings.holds(key.seq_hash)
                        {
                            resident[i / 8] |= 1 << (i % 8);
                        }
                    }
                    A::PresenceBlocks(PresenceBlocksResponse { resident, shed })
                }
                other @ Q::PresenceBlocks(_) => panic!("unexpected RPC: {other:?}"),
            };
            if socket
                .send(
                    RpcResponse {
                        response: Some(response),
                    }
                    .encode_to_vec()
                    .into(),
                )
                .await
                .is_err()
            {
                break;
            }
        }
    });
    (mock, port)
}

/// A store with no connectors, for tests of the trait surface only.
fn bare_store() -> ConnectorStore {
    ConnectorStore {
        replicas: Vec::new(),
        group_of_leaf: Vec::new(),
        rung_saves: engine_kv::RungSaves::None,
        rt: Arc::new(Rt(Some(
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap(),
        ))),
        cancel: CancellationToken::new(),
        teardown: Teardown::Detach,
        past_deadline: Arc::default(),
        mirrors: Vec::new(),
        copier: None,
        mirror_counters: Arc::default(),
        deferred: DeferredReplicas::default(),
    }
}

#[test]
fn a_dkv_tier_holds_recurrent_state_only_with_a_rung_group() {
    let tier = LeafTier::new(bare_store(), vec![true]);
    assert!(
        !tier.rung_saves().holds(),
        "without a recurrent group the pool never plans a rung through dKV"
    );
    assert_eq!(tier.rung_saves(), engine_kv::RungSaves::None);
    let mut store = bare_store();
    store.rung_saves = engine_kv::RungSaves::PromptAndDeepestGenerated;
    let tier = LeafTier::new(store, vec![true]);
    assert!(tier.rung_saves().holds());
    assert_eq!(
        tier.rung_saves(),
        engine_kv::RungSaves::PromptAndDeepestGenerated,
        "dKV takes the prompt's rungs and a request's deepest generated rung"
    );
}

/// A save whose pages, hashes and placement keys do not pair one to one is
/// refused whole, never posted short.
#[test]
fn a_save_without_one_key_per_block_is_refused() {
    let store = bare_store();
    for (src, keys) in [(&[0, 1][..], &[5][..]), (&[0][..], &[5, 5][..])] {
        let Err(failure) = store.post_save(0, LeafId(0), &[1, 2], src, keys) else {
            panic!("a mismatched save posts nothing");
        };
        assert!(failure.in_flight.is_none());
        assert!(
            failure.reason.contains("placement key"),
            "{}",
            failure.reason
        );
    }
}

/// A save posts from a task of the store's runtime: `post_save` returns while
/// another holder keeps the connector, and the save lands once it lets go.
#[test]
fn a_save_post_returns_while_its_connector_is_busy() {
    let rt = Arc::new(Rt(Some(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap(),
    )));
    let (_server, port) = rt.get().block_on(server("busy"));
    let (fabric, agents) = testing::fabric(&[0], Topology::PerDevice, Some("UCX")).unwrap();
    let mut config = ConnectorConfig::new(
        loopback(port),
        vec![ShardBuffers {
            device_id: 0,
            units: vec![BufferUnit::from_address(0x1000, 16384)],
        }],
    );
    config.total_num_pages = 4;
    config.tenant_id = "busy-test".to_owned();
    let conn = rt.get().block_on(async {
        let rpc = RealRpc::new(connect_rpc_client(&loopback(port)).await.unwrap());
        let mut conn = Connector::new_with(config, rpc, DkvAgent::Shared(FabricAgent::new(fabric)));
        conn.handshake().await.unwrap();
        Arc::new(AsyncMutex::new(conn))
    });
    let store = Arc::new(ConnectorStore {
        replicas: vec![Mutex::new(GroupConnectors::with_connector(Arc::clone(
            &conn,
        )))],
        group_of_leaf: vec![Some(0)],
        rung_saves: engine_kv::RungSaves::None,
        rt: Arc::clone(&rt),
        cancel: CancellationToken::new(),
        teardown: Teardown::Detach,
        past_deadline: Arc::default(),
        mirrors: Vec::new(),
        copier: None,
        mirror_counters: Arc::default(),
        deferred: DeferredReplicas::default(),
    });
    let before = post_count(&agents);
    let busy = rt.get().block_on(Arc::clone(&conn).lock_owned());

    let caller = Arc::clone(&store);
    let (send, recv) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let save = caller.post_save(0, LeafId(0), &[1], &[0], &[0]);
        send.send(save).unwrap();
    });
    let mut save = recv
        .recv_timeout(Duration::from_secs(1))
        .expect("a save must not wait for its connector")
        .expect("a healthy connector takes the save");
    assert_eq!(save.poll(), HandleState::Pending);
    assert_eq!(
        post_count(&agents),
        before,
        "nothing posts while the lock is held"
    );

    drop(busy);
    wait_for_posts(&agents, before + 1);
    agents.settle(TransferStatus::Completed);
    let settled = within(Duration::from_secs(5), || {
        save.poll() != HandleState::Pending
    });
    assert!(settled, "the save settles");
    assert_eq!(save.poll(), HandleState::Landed);
}

#[test]
#[allow(clippy::too_many_lines)] // One restart scenario, start to recovery.
fn restart_teardown_does_not_block_mach_posts() {
    let rt = Arc::new(Rt(Some(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .unwrap(),
    )));
    let (first, port) = rt.get().block_on(server("first"));
    let endpoint = loopback(port);
    let (fabric, agents) = testing::fabric(&[0], Topology::PerDevice, Some("UCX")).unwrap();
    let mut config = ConnectorConfig::new(
        endpoint.clone(),
        vec![ShardBuffers {
            device_id: 0,
            units: vec![BufferUnit::from_address(0x1000, 16384)],
        }],
    );
    config.total_num_pages = 4;
    config.tenant_id = "restart-test".to_owned();
    config.heartbeat.interval = Duration::from_millis(20);
    config.heartbeat.request_timeout = Duration::from_millis(100);
    config.heartbeat.reconnect_timeout = Duration::from_millis(100);
    config.heartbeat.reconnect_cooldown = Duration::ZERO;
    let conn = rt.get().block_on(async {
        let rpc = RealRpc::new(connect_rpc_client(&endpoint).await.unwrap());
        let mut conn = Connector::new_with(config, rpc, DkvAgent::Shared(FabricAgent::new(fabric)));
        conn.handshake().await.unwrap();
        Arc::new(AsyncMutex::new(conn))
    });
    let store = Arc::new(ConnectorStore {
        replicas: vec![Mutex::new(GroupConnectors::with_connector(Arc::clone(
            &conn,
        )))],
        group_of_leaf: vec![Some(0)],
        rung_saves: engine_kv::RungSaves::None,
        rt: Arc::clone(&rt),
        cancel: CancellationToken::new(),
        teardown: Teardown::Detach,
        past_deadline: Arc::default(),
        mirrors: Vec::new(),
        copier: None,
        mirror_counters: Arc::default(),
        deferred: DeferredReplicas::default(),
    });
    let tier = Arc::new(LeafTier::new(
        ConnectorStore {
            replicas: vec![Mutex::new(GroupConnectors::with_connector(Arc::clone(
                &conn,
            )))],
            group_of_leaf: vec![Some(0)],
            rung_saves: engine_kv::RungSaves::None,
            rt: Arc::clone(&rt),
            cancel: CancellationToken::new(),
            teardown: Teardown::Detach,
            past_deadline: Arc::default(),
            mirrors: Vec::new(),
            copier: None,
            mirror_counters: Arc::default(),
            deferred: DeferredReplicas::default(),
        },
        vec![true],
    ));
    let item = SaveItem {
        id: SaveId(42),
        leaf: LeafId(0),
        key: PageKey::from(2),
        page_index: 0,
        src: LittleId(1),
        parent: None,
        writeback: false,
        placement_key: 0,
    };
    let before = post_count(&agents);
    let mut posted = store.post_save(0, LeafId(0), &[1], &[0], &[0]).unwrap();
    wait_for_posts(&agents, before + 1);
    assert_eq!(posted.poll(), HandleState::Pending);
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Semaphore::new(0));
    // The poller's restart path under one lock: the epoch change invalidates
    // (degrading the connector), then the reconnect tears down. The gate
    // stands in for a teardown that holds the lock for minutes.
    let reconnecting = Arc::clone(&conn);
    let (gate_entered, gate_release) = (Arc::clone(&entered), Arc::clone(&release));
    let reconnect = rt.get().spawn(async move {
        let mut conn = reconnecting.lock().await;
        conn.invalidate();
        gate_entered.notify_one();
        if let Ok(permit) = gate_release.acquire().await {
            permit.forget();
        }
        conn.reconnect().await
    });
    rt.get().block_on(async {
        tokio::time::timeout(Duration::from_secs(10), entered.notified())
            .await
            .unwrap();
    });
    assert!(
        conn.try_lock().is_err(),
        "the reconnect teardown owns the lock"
    );
    let (send, recv) = std::sync::mpsc::channel();
    let caller = Arc::clone(&store);
    let worker = std::thread::spawn(move || {
        tier.start_save(0, &item);
        tier.flush_saves(0);
        let completions = tier.poll();
        assert!(matches!(
            completions.as_slice(),
            [TierCompletion::Save {
                id: SaveId(42),
                ok: false,
                ..
            }]
        ));
        let save = caller.post_save(0, LeafId(0), &[2], &[1], &[0]);
        let load = caller.post_load(0, LeafId(0), &[2], &[1]);
        let lookup = caller.lookup(0, LeafId(0), &[2]);
        send.send((save, load, lookup)).unwrap();
    });
    let mut result = recv.recv_timeout(Duration::from_secs(5));
    // The load's round runs on the store's runtime and counts its declined
    // lookup there. Wait for it while the gate still holds the connector
    // degraded: after the gate opens, the reconnect can restore health first,
    // and the round would then post the load rather than decline it.
    let load_round = result
        .as_mut()
        .ok()
        .and_then(|(_, load, _)| load.as_mut().ok())
        .map(|load| wait_for_round(load.as_mut(), Duration::from_secs(5)));
    let posted_while_gated = posted.poll();
    // Always open the gate before asserting, so the blocking version cannot hang the suite.
    release.add_permits(1);
    worker.join().unwrap();
    let (save, load, lookup) = result.expect("Mach posts must return while teardown is gated");
    assert!(save.err().unwrap().in_flight.is_none());
    assert!(load.is_ok(), "a load defers its post to its round");
    assert!(lookup.is_none());
    assert_eq!(
        load_round,
        Some(HandleState::Failed),
        "the degraded connector declines the load's lookup"
    );
    let counters = store.replicas[0].lock().unwrap().round_counters();
    assert_eq!(counters.step_lookup_degraded.load(Ordering::Relaxed), 2);
    assert_eq!(counters.step_save_degraded.load(Ordering::Relaxed), 1);
    assert_eq!(
        posted_while_gated,
        HandleState::Pending,
        "posted DMA retains its handle"
    );
    agents.settle(TransferStatus::Completed);
    rt.get().block_on(async {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if conn.lock().await.is_healthy() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
    });
    assert_ne!(posted.poll(), HandleState::Pending);
    let before = post_count(&agents);
    let mut recovered = store.post_save(0, LeafId(0), &[3], &[2], &[0]).unwrap();
    wait_for_posts(&agents, before + 1);
    assert_eq!(recovered.poll(), HandleState::Pending);
    agents.settle(TransferStatus::Completed);
    rt.get().block_on(async {
        tokio::time::timeout(Duration::from_secs(5), async {
            while recovered.poll() == HandleState::Pending {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    });
    assert!(
        rt.get().block_on(reconnect).unwrap(),
        "the reconnect recovers"
    );
    first.abort();
}

/// A landed offload reads complete on the poll that sees it land even when
/// its register never answers, because the connector Mach brings up settles
/// on its worker. Settled inline, the poll would wait out the RPC timeout.
#[test]
fn a_landed_offload_does_not_wait_on_its_register() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let (mock, port) = rt.block_on(serve("first", false));
    let endpoint = loopback(port);
    let (fabric, agents) = testing::fabric(&[0], Topology::PerDevice, Some("UCX")).unwrap();
    let buffers = crate::DkvDeviceBuffers {
        page_size: 4096,
        arenas: Vec::new(),
        groups: vec![crate::DkvGroupBuffers {
            total_num_pages: 4,
            shards: vec![crate::DkvShardBuffers {
                device_id: 0,
                units: vec![crate::DkvBufferUnit {
                    ptr: 0x1000,
                    len: 16384,
                }],
            }],
        }],
    };
    let plane = crate::DkvControlPlane::new_with(
        endpoint,
        "settle-test".to_owned(),
        std::collections::HashMap::new(),
        vec![0],
    );
    crate::bridge::register_on_fabric(&fabric, &buffers).unwrap();
    let mut conn = rt
        .block_on(crate::bridge::connect(&buffers, &plane, 0, Some(&fabric)))
        .unwrap();
    let mut handle = rt
        .block_on(conn.offload(1, &[1], &[7], &[0]))
        .expect("one placement key per block");
    agents.settle(TransferStatus::Completed);
    let (send, recv) = std::sync::mpsc::channel();
    let runtime = rt.handle().clone();
    std::thread::spawn(move || {
        let complete = runtime.block_on(async { handle.is_complete() });
        let _ = send.send(complete);
    });
    let complete = recv
        .recv_timeout(Duration::from_secs(2))
        .expect("the poll must not wait on the silent register");
    assert!(complete.unwrap(), "the landed copy reads complete");
    mock.abort();
}

/// A loopback endpoint on a port free when asked, and the port, for naming an
/// instance nothing listens on. A mock binds its own port instead (see
/// [`serve`]).
fn free_endpoint() -> (String, u16) {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    (format!("tcp://127.0.0.1:{port}"), port)
}

/// A hint for `hashes` of group 1 that names the co-located dKV first and the
/// peer behind it, as the producer lists them on a tie or before its index
/// has caught up with a restart.
fn hint_behind_owner(owner_port: u16, peer_port: u16, hashes: &[u64]) -> Vec<u8> {
    hint_naming(
        &[("store", owner_port, "first"), ("peer", peer_port, "ep-1")],
        hashes,
    )
}

/// A hint for `hashes` of group 1 that names each `(instance, port, epoch)`
/// in order as a source of them all.
fn hint_naming(instances: &[(&str, u16, &str)], hashes: &[u64]) -> Vec<u8> {
    let count = u32::try_from(hashes.len()).unwrap();
    serde_json::to_vec(&CacheHint {
        version: 2,
        instances: instances
            .iter()
            .map(|&(name, port, epoch)| CacheHintInstance {
                instance_name: name.to_owned(),
                ip: "127.0.0.1".to_owned(),
                control_port: u32::from(port),
                epoch: epoch.to_owned(),
            })
            .collect(),
        groups: vec![CacheHintGroup {
            group_id: 1,
            seq_hashes: pack_seq_hashes(hashes),
            sources: (0..u32::try_from(instances.len()).unwrap())
                .map(|instance_index| CacheHintSource {
                    instance_index,
                    count,
                    first_index: 0,
                })
                .collect(),
        }],
    })
    .unwrap()
}

/// A co-located dKV mock and a peer mock, a connector that has attached the
/// peer and then degraded, as the poller leaves it once probes fail, and a
/// one-group store over that connector.
struct DegradedWithPeer {
    rt: Arc<Rt>,
    agents: testing::FakeAgents,
    conn: Arc<AsyncMutex<Connector<RealRpc, DkvAgent>>>,
    store: Arc<ConnectorStore>,
    hint: Vec<u8>,
    mocks: [tokio::task::JoinHandle<()>; 2],
}

impl DegradedWithPeer {
    fn new() -> Self {
        let rt = Arc::new(Rt(Some(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(4)
                .enable_all()
                .build()
                .unwrap(),
        )));
        let (owner, owner_port) = rt.get().block_on(server("first"));
        let presence = Holdings {
            presence: true,
            ..Holdings::default()
        };
        let (peer, peer_port) = rt
            .get()
            .block_on(serve_holding("peer", "ep-1", true, presence));
        let owner_endpoint = loopback(owner_port);
        let (fabric, agents) = testing::fabric(&[0], Topology::PerDevice, Some("UCX")).unwrap();
        let mut config = ConnectorConfig::new(
            owner_endpoint.clone(),
            vec![ShardBuffers {
                device_id: 0,
                units: vec![BufferUnit::from_address(0x1000, 16384)],
            }],
        );
        config.total_num_pages = 4;
        config.tenant_id = "peer-test".to_owned();
        let conn = rt.get().block_on(async {
            let rpc = RealRpc::new(connect_rpc_client(&owner_endpoint).await.unwrap());
            let mut conn =
                Connector::new_with(config, rpc, DkvAgent::Shared(FabricAgent::new(fabric)));
            conn.handshake().await.unwrap();
            conn.set_peer_dialer(RealDialer);
            let attached = conn
                .ensure_peer(&PeerDescriptor {
                    instance_name: "peer".to_owned(),
                    ip: "127.0.0.1".to_owned(),
                    control_port: u32::from(peer_port),
                    epoch: "ep-1".to_owned(),
                })
                .await
                .unwrap();
            assert!(attached.is_some(), "the peer attaches");
            conn.invalidate();
            Arc::new(AsyncMutex::new(conn))
        });
        let store = Arc::new(ConnectorStore {
            replicas: vec![Mutex::new(GroupConnectors::with_connector(Arc::clone(
                &conn,
            )))],
            group_of_leaf: vec![Some(0)],
            rung_saves: engine_kv::RungSaves::None,
            rt: Arc::clone(&rt),
            cancel: CancellationToken::new(),
            teardown: Teardown::Detach,
            past_deadline: Arc::default(),
            mirrors: Vec::new(),
            copier: None,
            mirror_counters: Arc::default(),
            deferred: DeferredReplicas::default(),
        });
        Self {
            rt,
            agents,
            conn,
            store,
            hint: hint_behind_owner(owner_port, peer_port, &[2]),
            mocks: [owner, peer],
        }
    }
}

impl Drop for DegradedWithPeer {
    fn drop(&mut self) {
        for mock in &self.mocks {
            mock.abort();
        }
    }
}

/// While the co-located dKV is down, a step lookup and a load whose hint names
/// an attached peer reach the connector and are served from that peer. An
/// unhinted lookup and a save are still declined before the lock.
#[test]
fn a_degraded_connector_serves_hinted_steps_from_a_peer() {
    let DegradedWithPeer {
        rt,
        agents,
        store,
        hint,
        ..
    } = &DegradedWithPeer::new();
    let hint = hint.clone();

    let caller = Arc::clone(store);
    let (mask, load, unhinted, save) = std::thread::spawn(move || {
        (
            caller.lookup_hinted(0, LeafId(0), &[2], &[0], Some(&hint)),
            caller.post_load_hinted(0, LeafId(0), &[2], &[0], &[1], Some(&hint)),
            caller.lookup(0, LeafId(0), &[2]),
            caller.post_save(0, LeafId(0), &[3], &[2], &[0]),
        )
    })
    .join()
    .unwrap();

    assert_eq!(mask, Some(vec![true]), "the peer answers the lookup");
    let Ok(mut load) = load else {
        panic!("the peer's lease posts");
    };
    assert!(unhinted.is_none());
    assert!(save.is_err());
    let counters = store.replicas[0].lock().unwrap().round_counters();
    assert_eq!(counters.step_lookup_degraded.load(Ordering::Relaxed), 1);
    assert_eq!(counters.step_load_degraded.load(Ordering::Relaxed), 0);
    assert_eq!(counters.step_save_degraded.load(Ordering::Relaxed), 1);

    // The load posts in its round, which can come after one settle.
    rt.get().block_on(async {
        tokio::time::timeout(Duration::from_secs(5), async {
            while load.poll() == HandleState::Pending {
                agents.settle(TransferStatus::Completed);
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    });
    assert_eq!(load.poll(), HandleState::Landed);
}

/// A teardown that stalls under the lock, as one does against a dKV that
/// answers probes but not block operations, costs a peer-served step a miss
/// rather than decode time: the step stops waiting once the connector has read
/// degraded for a few health polls, well inside the lookup's own budget.
#[test]
fn a_peer_served_step_stops_waiting_on_a_stalled_teardown() {
    let DegradedWithPeer {
        rt,
        conn,
        store,
        hint,
        ..
    } = &DegradedWithPeer::new();
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Semaphore::new(0));
    let stalled = rt.get().spawn({
        let conn = Arc::clone(conn);
        let (entered, release) = (Arc::clone(&entered), Arc::clone(&release));
        async move {
            let _teardown = conn.lock().await;
            entered.notify_one();
            drop(release.acquire().await);
        }
    });
    rt.get().block_on(async {
        tokio::time::timeout(Duration::from_secs(10), entered.notified())
            .await
            .unwrap();
    });

    let caller = Arc::clone(store);
    let hint = hint.clone();
    let mask =
        std::thread::spawn(move || caller.lookup_hinted(0, LeafId(0), &[2], &[0], Some(&hint)))
            .join()
            .unwrap();
    let counters = store.replicas[0].lock().unwrap().round_counters();
    let declined = counters.step_lookup_degraded.load(Ordering::Relaxed);
    release.add_permits(1);
    rt.get().block_on(stalled).unwrap();

    assert!(mask.is_none());
    assert_eq!(declined, 1, "the step stopped waiting for the lock");
}

/// A round budget no healthy mock lookup comes near, so a test overruns one
/// only on purpose.
const GENEROUS_BUDGET: Duration = Duration::from_secs(5);

/// A connector handshaken with a mock co-located dKV, and a one-group store
/// over it whose rounds wait at most a given budget.
struct Owner {
    conn: Arc<AsyncMutex<Connector<RealRpc, DkvAgent>>>,
    store: ConnectorStore,
    port: u16,
    agents: testing::FakeAgents,
    mock: tokio::task::JoinHandle<()>,
}

impl Owner {
    fn new(holdings: &Holdings, budget: Duration) -> Self {
        Self::configured(holdings, budget, |_| {})
    }

    /// [`Owner::new`] with `configure` applied to the connector's config.
    fn configured(
        holdings: &Holdings,
        budget: Duration,
        configure: impl FnOnce(&mut ConnectorConfig),
    ) -> Self {
        Self::build(holdings, budget, configure, |groups| groups)
    }

    /// An owner whose group set `configure` adjusts before it serves.
    fn with_groups(
        holdings: &Holdings,
        budget: Duration,
        configure: impl FnOnce(GroupConnectors) -> GroupConnectors,
    ) -> Self {
        Self::build(holdings, budget, |_| {}, configure)
    }

    fn build(
        holdings: &Holdings,
        budget: Duration,
        configure_connector: impl FnOnce(&mut ConnectorConfig),
        configure_groups: impl FnOnce(GroupConnectors) -> GroupConnectors,
    ) -> Self {
        let rt = Arc::new(Rt(Some(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .unwrap(),
        )));
        let (mock, port) =
            rt.get()
                .block_on(serve_holding("store", "first", true, holdings.clone()));
        let endpoint = loopback(port);
        let (fabric, agents) = testing::fabric(&[0], Topology::PerDevice, Some("UCX")).unwrap();
        let mut config = ConnectorConfig::new(
            endpoint.clone(),
            vec![ShardBuffers {
                device_id: 0,
                units: vec![BufferUnit::from_address(0x1000, 16384)],
            }],
        );
        config.total_num_pages = 4;
        config.tenant_id = "presence-test".to_owned();
        configure_connector(&mut config);
        let conn = rt.get().block_on(async {
            let rpc = RealRpc::new(connect_rpc_client(&endpoint).await.unwrap());
            let mut conn =
                Connector::new_with(config, rpc, DkvAgent::Shared(FabricAgent::new(fabric)));
            conn.handshake().await.unwrap();
            Arc::new(AsyncMutex::new(conn))
        });
        let groups = configure_groups(
            GroupConnectors::with_connector(Arc::clone(&conn)).with_load_timeout(budget),
        );
        Self {
            conn,
            store: ConnectorStore {
                replicas: vec![Mutex::new(groups)],
                group_of_leaf: vec![Some(0)],
                rung_saves: engine_kv::RungSaves::None,
                rt,
                cancel: CancellationToken::new(),
                teardown: Teardown::Detach,
                past_deadline: Arc::default(),
                mirrors: Vec::new(),
                copier: None,
                mirror_counters: Arc::default(),
                deferred: DeferredReplicas::default(),
            },
            port,
            agents,
            mock,
        }
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        self.mock.abort();
    }
}

/// A tier lookup asks dKV's lease-free presence query, so nothing is pinned or
/// staged for it and the load that follows takes the only lease.
#[test]
fn a_lookup_asks_presence_and_leases_nothing() {
    let holdings = Holdings {
        presence: true,
        ..Holdings::default()
    };
    let owner = Owner::new(&holdings, GENEROUS_BUDGET);

    let mask = owner.store.lookup(0, LeafId(0), &[2, 3]);

    assert_eq!(mask, Some(vec![true, true]));
    assert!(holdings.saw("presence_blocks"));
    assert!(!holdings.saw("read_blocks"), "the lookup leased its blocks");
    assert!(!holdings.saw("release_blocks"));
}

/// A dKV that predates presence answers a tier lookup as a miss without being
/// leased, counted per lookup and warned once per connector, and not as dKV
/// failing to answer.
#[test]
fn a_dkv_without_presence_answers_a_miss_and_warns_once() {
    let holdings = Holdings::default();
    let owner = Owner::new(&holdings, GENEROUS_BUDGET);

    let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
        assert_eq!(owner.store.lookup(0, LeafId(0), &[2]), None);
        assert_eq!(owner.store.lookup(0, LeafId(0), &[2]), None);
    });

    assert!(!holdings.saw("presence_blocks"));
    assert!(!holdings.saw("read_blocks"));
    assert!(!holdings.saw("release_blocks"));
    assert_eq!(logs.matches("predates presence").count(), 1, "{logs}");
    let groups = owner.store.replicas[0].lock().unwrap();
    let counters = groups.round_counters();
    assert_eq!(counters.presence_unsupported.load(Ordering::Relaxed), 2);
    let breaker = groups.breaker_counters();
    assert_eq!(breaker.load_timed_out.load(Ordering::Relaxed), 0);
    assert_eq!(breaker.presence_unanswered.load(Ordering::Relaxed), 0);
}

/// A degraded connector with no attached peer to serve the hint declines the
/// lookup before its lock, so dKV is never asked.
#[test]
fn a_degraded_lookup_with_no_peer_is_declined() {
    let holdings = Holdings {
        presence: true,
        ..Holdings::default()
    };
    let owner = Owner::new(&holdings, GENEROUS_BUDGET);
    owner
        .store
        .rt
        .get()
        .block_on(async { owner.conn.lock().await.invalidate() });
    let (_, unattached) = free_endpoint();
    let hint = hint_behind_owner(owner.port, unattached, &[2]);

    let mask = owner
        .store
        .lookup_hinted(0, LeafId(0), &[2], &[0], Some(&hint));

    assert!(mask.is_none());
    let counters = owner.store.replicas[0].lock().unwrap().round_counters();
    assert_eq!(counters.step_lookup_degraded.load(Ordering::Relaxed), 1);
    assert!(!holdings.saw("presence_blocks"));
}

/// A presence query still unanswered when the round's budget runs out is a
/// miss, counted as a timed out lookup as a slow lease is.
#[test]
fn a_presence_query_past_the_budget_is_a_timed_out_miss() {
    let holdings = Holdings {
        presence: true,
        presence_delay: Duration::from_millis(200),
        ..Holdings::default()
    };
    let owner = Owner::new(&holdings, Duration::from_millis(50));

    let mask = owner.store.lookup(0, LeafId(0), &[2]);

    assert!(mask.is_none());
    let breaker = owner.store.replicas[0].lock().unwrap().breaker_counters();
    assert_eq!(breaker.load_timed_out.load(Ordering::Relaxed), 1);
}

/// A lookup round past its replica's cap waits in the store and sends dKV
/// nothing until a permit frees. One given up while it waits leaves the
/// queue without asking dKV, and the round behind it goes out.
#[test]
fn a_lookup_round_past_the_replica_cap_waits_for_a_permit() {
    let holdings = Holdings {
        presence: true,
        ..Holdings::default()
    };
    let permits = Arc::new(Semaphore::new(1));
    let owner = Owner::with_groups(&holdings, GENEROUS_BUDGET, |groups| {
        groups.with_lookup_permits(Arc::clone(&permits))
    });
    let ask = |hashes: &[u64]| {
        owner.store.prefetch_leaves(
            0,
            &[LeafLookup {
                leaf: LeafId(0),
                hashes,
                page_indices: &[],
            }],
            None,
        )
    };

    let held = Arc::clone(&permits)
        .try_acquire_owned()
        .expect("the only permit");
    let given_up = ask(&[2]);
    let behind = ask(&[3]);
    std::thread::sleep(Duration::from_millis(200));
    assert!(
        !given_up.ready() && !behind.ready(),
        "a round passed the cap"
    );
    assert!(!holdings.saw("presence_blocks"));

    given_up.abort();
    assert!(
        within(Duration::from_secs(5), || given_up.ready()),
        "the given-up round is still queued"
    );
    drop(held);

    assert!(
        within(Duration::from_secs(5), || behind.ready()),
        "the round behind the cap never went out"
    );
    assert_eq!(behind.wait(), vec![Some(vec![true])]);
    assert_eq!(holdings.times("presence_blocks"), 1);
    assert_eq!(permits.available_permits(), 1);
}

/// A block only G2 holds reads as present even while dKV could not stage it
/// for a read, since presence asks the index and stages nothing.
#[test]
fn a_block_only_g2_holds_reads_as_present() {
    let holdings = Holdings {
        presence: true,
        g2_only: vec![3],
        ..Holdings::default()
    };
    let owner = Owner::new(&holdings, GENEROUS_BUDGET);

    let mask = owner.store.lookup(0, LeafId(0), &[2, 3]);

    assert_eq!(mask, Some(vec![true, true]));
}

/// A transfer with a doomed handle reports `Doomed` so the pool rolls its
/// request back, but only goes terminal once every handle is, so a sibling
/// that already failed cannot free pages the doomed one may still write.
#[test]
fn a_doomed_handle_keeps_its_transfer_short_of_terminal() {
    use super::transfer_state;

    assert_eq!(transfer_state(1, true, false), HandleState::Doomed);
    assert_eq!(
        transfer_state(1, true, true),
        HandleState::Doomed,
        "a failed sibling does not end a transfer whose doomed handle may still land"
    );
    assert_eq!(transfer_state(2, false, true), HandleState::Pending);
    assert_eq!(transfer_state(0, false, true), HandleState::Failed);
    assert_eq!(transfer_state(0, false, false), HandleState::Landed);
}

/// A load whose read the transport never answers neither blocks the engine
/// step's poll nor reports terminal, because a read nothing has proven over may
/// still write its destination pages. It lands only when the transport ends it.
#[test]
fn a_stuck_read_neither_blocks_the_poll_nor_ends_until_the_transport_does() {
    let holdings = Holdings {
        presence: true,
        ..Holdings::default()
    };
    let owner = Owner::new(&holdings, GENEROUS_BUDGET);
    let mut load = owner
        .store
        .post_load(0, LeafId(0), &[2], &[1])
        .unwrap_or_else(|_| panic!("the load posted"));

    for _ in 0..3 {
        let started = Instant::now();
        let state = load.poll();

        assert_eq!(
            state,
            HandleState::Pending,
            "an unanswered read stays pending"
        );
        assert!(
            started.elapsed() < Duration::from_millis(100),
            "the poll waited {:?} on a read the transport never answered",
            started.elapsed()
        );
    }

    // The read posts in its round, which can come after one settle.
    assert!(
        within(Duration::from_secs(5), || {
            owner.agents.settle(TransferStatus::Completed);
            load.poll() == HandleState::Landed
        }),
        "the read lands once the transport ends it"
    );
}

/// dKV refuses a G2 block mid-plan: presence reported it, but the load's read
/// omits it, so the post covers only the leading run before it. That run is
/// reported and still in flight, and the short load is counted.
#[test]
fn a_g2_block_dkv_cannot_stage_ends_the_posted_run() {
    let holdings = Holdings {
        presence: true,
        g2_only: vec![3],
        ..Holdings::default()
    };
    let owner = Owner::new(&holdings, GENEROUS_BUDGET);

    let mask = owner.store.lookup(0, LeafId(0), &[1, 2, 3, 4]);
    let mut load = owner
        .store
        .post_load(0, LeafId(0), &[1, 2, 3, 4], &[0, 1, 2, 3])
        .unwrap_or_else(|_| panic!("a load defers its post to its round"));
    let state = wait_for_round(load.as_mut(), Duration::from_secs(5));

    assert_eq!(mask, Some(vec![true; 4]));
    assert!(holdings.saw("read_blocks"));
    assert_eq!(
        load.posted(),
        Some(2),
        "blocks 1 and 2 lead the refused one"
    );
    assert_ne!(
        state,
        HandleState::Failed,
        "the posted run must be drained before its pages are reused"
    );
    let counters = owner.store.replicas[0].lock().unwrap().round_counters();
    assert_eq!(counters.step_load_short.load(Ordering::Relaxed), 1);
}

/// The presence RPC runs with the connector lock released, so a heartbeat,
/// reconnect or touch never queues behind a slow query.
#[test]
fn a_presence_query_runs_without_the_connector_lock() {
    let holdings = Holdings {
        presence: true,
        presence_delay: Duration::from_millis(200),
        ..Holdings::default()
    };
    let owner = Owner::new(&holdings, GENEROUS_BUDGET);

    std::thread::scope(|scope| {
        let lookup = scope.spawn(|| owner.store.lookup(0, LeafId(0), &[2]));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !holdings.saw("presence_blocks") {
            assert!(
                Instant::now() < deadline,
                "the presence query was never sent"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            owner.conn.try_lock().is_ok(),
            "the connector lock is held across the presence RPC"
        );
        assert_eq!(lookup.join().unwrap(), Some(vec![true]));
    });
}

/// Holdings whose acquire answers only once `hold` grants it a permit.
fn holding_the_acquire() -> (Holdings, Arc<Semaphore>) {
    let hold = Arc::new(Semaphore::new(0));
    let holdings = Holdings {
        acquire_hold: Some(Arc::clone(&hold)),
        ..Holdings::default()
    };
    (holdings, hold)
}

/// Lets a held acquire answer, then lands the save it was for.
fn land_the_held_save(
    owner: &Owner,
    hold: &Semaphore,
    save: &mut Box<dyn StoreHandle>,
    posts: usize,
) {
    hold.add_permits(1);
    wait_for_posts(&owner.agents, posts);
    owner.agents.settle(TransferStatus::Completed);
    let settled = within(Duration::from_secs(5), || {
        save.poll() != HandleState::Pending
    });
    assert!(settled, "the save settles");
    assert_eq!(save.poll(), HandleState::Landed);
}

/// A save's acquire RPC runs with the connector lock released, so a lookup
/// on the engine thread never queues behind a slow acquire. A free connector
/// begins the save on the caller, so it is not counted as queued.
#[test]
fn a_save_acquire_runs_without_the_connector_lock() {
    let (holdings, hold) = holding_the_acquire();
    let owner = Owner::new(&holdings, GENEROUS_BUDGET);
    let before = post_count(&owner.agents);

    let mut save = owner
        .store
        .post_save(0, LeafId(0), &[1], &[0], &[0])
        .unwrap();
    assert!(
        within(Duration::from_secs(5), || holdings.saw("acquire_blocks")),
        "the acquire was never sent"
    );
    assert!(
        owner.conn.try_lock().is_ok(),
        "the connector lock is held across the save's acquire"
    );
    let counters = owner.store.replicas[0].lock().unwrap().round_counters();
    assert_eq!(counters.step_save_queued.load(Ordering::Relaxed), 0);

    land_the_held_save(&owner, &hold, &mut save, before + 1);
}

/// A save that finds its connector busy is counted as queued, begins on the
/// store's runtime once the lock is free, and still runs its acquire with the
/// lock released.
#[test]
fn a_queued_save_acquire_runs_without_the_connector_lock() {
    let (holdings, hold) = holding_the_acquire();
    let owner = Owner::new(&holdings, GENEROUS_BUDGET);
    let before = post_count(&owner.agents);

    let busy = owner.conn.try_lock().expect("an idle connector");
    let mut save = owner
        .store
        .post_save(0, LeafId(0), &[1], &[0], &[0])
        .unwrap();
    let counters = owner.store.replicas[0].lock().unwrap().round_counters();
    assert_eq!(counters.step_save_queued.load(Ordering::Relaxed), 1);
    drop(busy);

    assert!(
        within(Duration::from_secs(5), || holdings.saw("acquire_blocks")),
        "the acquire was never sent"
    );
    assert!(
        owner.conn.try_lock().is_ok(),
        "the connector lock is held across a queued save's acquire"
    );

    land_the_held_save(&owner, &hold, &mut save, before + 1);
}

/// A connector that has not handshaken refuses a save as it begins, and the
/// settled handle it then builds needs the store's runtime context. A save
/// posted from a plain thread, as the engine thread is, still settles.
#[test]
fn a_save_refused_as_it_begins_settles_from_a_plain_thread() {
    let rt = Arc::new(Rt(Some(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap(),
    )));
    let (_server, port) = rt.get().block_on(server("unshaken"));
    let (fabric, _agents) = testing::fabric(&[0], Topology::PerDevice, Some("UCX")).unwrap();
    let mut config = ConnectorConfig::new(
        loopback(port),
        vec![ShardBuffers {
            device_id: 0,
            units: vec![BufferUnit::from_address(0x1000, 16384)],
        }],
    );
    config.total_num_pages = 4;
    config.tenant_id = "unshaken-test".to_owned();
    let conn = rt.get().block_on(async {
        let rpc = RealRpc::new(connect_rpc_client(&loopback(port)).await.unwrap());
        let conn = Connector::new_with(config, rpc, DkvAgent::Shared(FabricAgent::new(fabric)));
        Arc::new(AsyncMutex::new(conn))
    });
    let store = Arc::new(ConnectorStore {
        replicas: vec![Mutex::new(GroupConnectors::with_connector(conn))],
        group_of_leaf: vec![Some(0)],
        rung_saves: engine_kv::RungSaves::None,
        rt: Arc::clone(&rt),
        cancel: CancellationToken::new(),
        teardown: Teardown::Detach,
        past_deadline: Arc::default(),
        mirrors: Vec::new(),
        copier: None,
        mirror_counters: Arc::default(),
        deferred: DeferredReplicas::default(),
    });

    let caller = Arc::clone(&store);
    let mut save = std::thread::spawn(move || caller.post_save(0, LeafId(0), &[1], &[0], &[0]))
        .join()
        .expect("posting a save its connector refused panicked")
        .expect("a healthy connector takes the save");
    let settled = within(Duration::from_secs(5), || {
        save.poll() != HandleState::Pending
    });
    assert!(settled, "the refused save settles");
}

/// A connector that degrades after the set read it healthy declines the save
/// under the lock, as a queued save declines it once it locks: the save is
/// refused at once and counted, rather than landing with nothing sent.
#[test]
fn a_save_declines_a_connector_that_degraded_after_its_health_check() {
    let holdings = Holdings::default();
    let owner = Owner::new(&holdings, GENEROUS_BUDGET);
    let read_healthy = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let store = ConnectorStore {
        replicas: vec![Mutex::new(
            GroupConnectors::with_connector(Arc::clone(&owner.conn))
                .with_stale_health(read_healthy),
        )],
        group_of_leaf: vec![Some(0)],
        rung_saves: engine_kv::RungSaves::None,
        rt: Arc::clone(&owner.store.rt),
        cancel: CancellationToken::new(),
        teardown: Teardown::Detach,
        past_deadline: Arc::default(),
        mirrors: Vec::new(),
        copier: None,
        mirror_counters: Arc::default(),
        deferred: DeferredReplicas::default(),
    };
    owner
        .conn
        .try_lock()
        .expect("an idle connector")
        .health_handle()
        .store(false, Ordering::Release);

    assert!(
        store.post_save(0, LeafId(0), &[1], &[0], &[0]).is_err(),
        "a save on a degraded connector is declined"
    );
    let counters = store.replicas[0].lock().unwrap().round_counters();
    assert_eq!(counters.step_save_degraded.load(Ordering::Relaxed), 1);
    assert!(!holdings.saw("acquire_blocks"));
}

/// A probe counts a hint that cannot serve its request once, and the load that
/// follows, asking about the same request, does not count it again.
#[test]
fn a_probe_counts_an_unusable_hint_once_and_its_load_not_again() {
    let DegradedWithPeer {
        rt,
        conn,
        store,
        hint,
        ..
    } = &DegradedWithPeer::new();
    let hint = hint.clone();

    let caller = Arc::clone(store);
    std::thread::spawn(move || {
        // the hint's chain is the one block at page 0, so page 3 is past its end
        caller.lookup_hinted(0, LeafId(0), &[5], &[3], Some(&hint));
        drop(caller.post_load_hinted(0, LeafId(0), &[5], &[3], &[1], Some(&hint)));
    })
    .join()
    .unwrap();

    let calls = rt
        .get()
        .block_on(async { conn.lock().await.call_metrics() });
    assert_eq!(calls.hints_unused(HintUnused::PastEnd), 1);
    assert_eq!(calls.hints_unused.iter().sum::<u64>(), 1);
    assert_eq!(calls.hints_rejected.iter().sum::<u64>(), 0);
}

/// A tier lookup counts a hint that cannot serve its request once, through its
/// presence query.
#[test]
fn a_tier_lookup_counts_an_unusable_hint_once() {
    let holdings = Holdings {
        presence: true,
        ..Holdings::default()
    };
    let owner = Owner::new(&holdings, GENEROUS_BUDGET);
    let (_, unattached) = free_endpoint();
    let hint = hint_behind_owner(owner.port, unattached, &[2]);

    // the hint's chain is the one block at page 0, so page 3 is past its end
    let mask = owner
        .store
        .lookup_hinted(0, LeafId(0), &[5], &[3], Some(&hint));

    assert_eq!(mask, Some(vec![true]));
    assert!(holdings.saw("presence_blocks"));
    let calls = owner
        .store
        .rt
        .get()
        .block_on(async { owner.conn.lock().await.call_metrics() });
    assert_eq!(calls.hints_unused(HintUnused::PastEnd), 1);
    assert_eq!(calls.hints_unused.iter().sum::<u64>(), 1);
    assert_eq!(calls.hints_rejected.iter().sum::<u64>(), 0);
}

/// With overlapped peer lookups on, the load that follows a tier lookup starts
/// its peer read past the co-located run that lookup's presence query found.
/// A hint crediting the co-located dKV with nothing then sends the peer no
/// read for blocks the co-located dKV holds.
#[test]
fn a_load_after_a_tier_lookup_asks_the_peer_nothing_the_co_located_dkv_holds() {
    let owner = Owner::configured(
        &Holdings {
            presence: true,
            ..Holdings::default()
        },
        GENEROUS_BUDGET,
        |config| config.overlap_peer_lookups = true,
    );
    let peer_holdings = Holdings {
        presence: true,
        ..Holdings::default()
    };
    let rt = owner.store.rt.get();
    let (peer, peer_port) = rt.block_on(serve_holding("peer", "ep-1", true, peer_holdings.clone()));
    rt.block_on(async {
        let mut conn = owner.conn.lock().await;
        conn.set_peer_dialer(RealDialer);
        let attached = conn
            .ensure_peer(&PeerDescriptor {
                instance_name: "peer".to_owned(),
                ip: "127.0.0.1".to_owned(),
                control_port: u32::from(peer_port),
                epoch: "ep-1".to_owned(),
            })
            .await
            .unwrap();
        assert!(attached.is_some(), "the peer attaches");
    });
    let hint = hint_naming(&[("peer", peer_port, "ep-1")], &[2, 3]);

    let mask = owner
        .store
        .lookup_hinted(0, LeafId(0), &[2, 3], &[0, 1], Some(&hint));
    let load = owner
        .store
        .post_load_hinted(0, LeafId(0), &[2, 3], &[0, 1], &[1, 2], Some(&hint));

    assert_eq!(mask, Some(vec![true, true]));
    assert!(load.is_ok(), "the co-located dKV's lease posts");
    assert!(
        !peer_holdings.saw("read_blocks"),
        "the peer was asked for blocks the co-located dKV holds"
    );
    peer.abort();
}

/// Attaches the peer mock on `peer_port` to `owner`'s connector.
fn attach_peer(owner: &Owner, peer_port: u16) {
    owner.store.rt.get().block_on(async {
        let mut conn = owner.conn.lock().await;
        conn.set_peer_dialer(RealDialer);
        let attached = conn
            .ensure_peer(&PeerDescriptor {
                instance_name: "peer".to_owned(),
                ip: "127.0.0.1".to_owned(),
                control_port: u32::from(peer_port),
                epoch: "ep-1".to_owned(),
            })
            .await
            .unwrap();
        assert!(attached.is_some(), "the peer attaches");
    });
}

/// Polls `handle`, settling every posted copy, until it is no longer pending.
fn land(agents: &testing::FakeAgents, handle: &mut Box<dyn StoreHandle>) -> HandleState {
    let ended = within(Duration::from_secs(5), || {
        agents.settle(TransferStatus::Completed);
        handle.poll() != HandleState::Pending
    });
    assert!(ended, "the transfer ends");
    handle.poll()
}

/// A load the co-located dKV serves the head of and a hinted peer the rest
/// names the landing pages the peer filled, so the engine can write them back
/// to its own dKV. A load the co-located dKV serves whole names none.
#[test]
fn a_split_load_names_the_pages_the_peer_filled() {
    let owner = Owner::new(
        &Holdings {
            presence: true,
            g2_only: vec![3],
            absent: vec![3],
            ..Holdings::default()
        },
        GENEROUS_BUDGET,
    );
    let peer_holdings = Holdings {
        presence: true,
        ..Holdings::default()
    };
    let (peer, peer_port) =
        owner
            .store
            .rt
            .get()
            .block_on(serve_holding("peer", "ep-1", true, peer_holdings.clone()));
    attach_peer(&owner, peer_port);
    let hint = hint_naming(&[("peer", peer_port, "ep-1")], &[2, 3]);
    let post = |hashes: &[u64], dst: &[u32]| {
        let indices: Vec<u32> = (0..).take(hashes.len()).collect();
        owner
            .store
            .post_load_leaves(
                0,
                &[LeafPost {
                    leaf: LeafId(0),
                    hashes,
                    page_indices: &indices,
                    dst,
                }],
                Some(&hint),
            )
            .remove(0)
            .unwrap_or_else(|f| panic!("the load posts whole: {}", f.reason))
    };

    let mut split = post(&[2, 3], &[1, 2]);
    assert_eq!(land(&owner.agents, &mut split), HandleState::Landed);
    assert!(peer_holdings.saw("read_blocks"), "the peer served the tail");
    assert_eq!(split.remote(), vec![2]);

    let mut own = post(&[2], &[3]);
    assert_eq!(land(&owner.agents, &mut own), HandleState::Landed);
    assert!(own.remote().is_empty());
    peer.abort();
}

/// A one-leaf unified cache over a co-located dKV that starts empty and holds
/// only what the engine registers there, beside a peer that holds every block
/// and a prompt whose first `hinted` pages a hint says the peer holds.
struct PeerPull {
    kv: UnifiedKvCache,
    owner: Owner,
    owner_held: Holdings,
    peer_held: Holdings,
    peer: tokio::task::JoinHandle<()>,
    tokens: Vec<u32>,
    /// The chain hashes of the prompt's full pages.
    hashes: Vec<u64>,
    hint: Vec<u8>,
}

impl PeerPull {
    fn new(pages: usize, hinted: usize) -> Self {
        let ts = TestSpec::new().full("kv", 1);
        let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(30));
        let page = kv.with_engine(0, |e| e.plan().page_size) as usize;
        let tokens = family_prompt(31, usize::MAX / 2, 0, pages * page + 3);
        let hashes: Vec<u64> = kv
            .with_engine(0, |e| {
                e.chain_keys(&tokens, &[], u32::try_from(pages).unwrap())
            })
            .iter()
            .map(|key| key.as_u64())
            .collect();
        let owner_held = Holdings {
            presence: true,
            holds_only_registered: true,
            ..Holdings::default()
        };
        // Room for every page the pool hands out, at the mock's block size.
        let mut owner = Owner::configured(&owner_held, GENEROUS_BUDGET, |config| {
            config.total_num_pages = 1024;
            config.device_buffers[0].units = vec![BufferUnit::from_address(0x1000, 1024 * 4096)];
        });
        let peer_held = Holdings {
            presence: true,
            absent: hashes[hinted..].to_vec(),
            g2_only: hashes[hinted..].to_vec(),
            ..Holdings::default()
        };
        let (peer, peer_port) =
            owner
                .store
                .rt
                .get()
                .block_on(serve_holding("peer", "ep-1", true, peer_held.clone()));
        attach_peer(&owner, peer_port);
        let store = std::mem::replace(&mut owner.store, bare_store());
        // A frozen clock: no slow runner outlasts the hold, so only a
        // write-back landing ends it.
        let epoch = Instant::now();
        kv.attach_tier(Arc::new(
            LeafTier::new(
                store,
                crate::fabric_glue::cacheable_mask(&kv.fabric_layout()),
            )
            .with_clock(Box::new(move || epoch)),
        ));
        let hint = hint_naming(&[("peer", peer_port, "ep-1")], &hashes[..hinted]);
        Self {
            kv,
            owner,
            owner_held,
            peer_held,
            peer,
            tokens,
            hashes,
            hint,
        }
    }

    /// Admits request `id` over the whole prompt with the hint, and waits for
    /// its load to land.
    fn admit_and_land(&self, id: u64) -> Admitted {
        let admitted = self
            .kv
            .ask_and_admit(&KvAdmit {
                id: RequestId(id),
                tokens: &self.tokens,
                media: &[],
                through: u32::try_from(self.tokens.len()).unwrap(),
                replica: 0,
                hint: Some(&self.hint),
            })
            .expect("admit");
        assert!(admitted.load.is_some(), "the hinted prefix is loaded");
        let mut failed = Vec::new();
        let landed = within(Duration::from_secs(5), || {
            self.owner.agents.settle(TransferStatus::Completed);
            let events = self.kv.poll();
            failed.extend(events.failed);
            events.landed.contains(&RequestId(id))
        });
        assert!(
            landed,
            "the load lands: failed {failed:?}, owner saw {:?}, peer saw {:?}",
            self.owner_held.ops.lock().unwrap(),
            self.peer_held.ops.lock().unwrap(),
        );
        admitted
    }

    /// One retired prefill forward of request `id` over tokens `[from, to)`.
    fn compute(&self, id: u64, from: u32, to: u32, forward: u64) {
        self.kv.grow(RequestId(id), to, from).expect("grow");
        self.kv.build_step(&BatchView {
            forward,
            rows: &[BatchRow {
                id: RequestId(id),
                cache_len: from,
                query_len: to - from,
                phase: StepPhase::Prefill,
                speculative: false,
                discarded_tail: 0,
            }],
            pad_to: 1,
            decode_width: 1,
        });
        self.kv.commit(
            RequestId(id),
            &self.tokens,
            to,
            CommitPhase::Retired { forward },
        );
    }

    /// Flushes and lands saves until the co-located dKV has registered every
    /// hash of `want`.
    fn save_until_registered(&self, want: &[u64]) {
        self.kv.flush_saves();
        let registered = within(Duration::from_secs(5), || {
            self.owner.agents.settle(TransferStatus::Completed);
            self.kv.poll();
            let held = self.owner_held.registered();
            want.iter().all(|hash| held.contains(hash))
        });
        assert!(registered, "the co-located dKV registers {want:?}");
    }
}

impl Drop for PeerPull {
    fn drop(&mut self) {
        self.peer.abort();
    }
}

/// A page a hinted peer filled reaches the co-located dKV as its load lands,
/// so a later load of the same prefix on this node is served there and asks
/// the peer for nothing.
#[test]
fn a_peer_filled_page_is_written_back_and_served_locally_next_time() {
    let pull = PeerPull::new(4, 4);
    pull.admit_and_land(1);
    assert!(
        pull.peer_held.saw("read_blocks"),
        "the peer served the load"
    );
    pull.save_until_registered(&pull.hashes);
    pull.kv.with_engine(0, |e| {
        assert_eq!(e.stats().peer_writeback_blocks, 4);
    });

    drop(pull.kv.release(RequestId(1), KvRelease::Finish));
    pull.kv.flush_saves();
    pull.kv.poll();
    pull.kv.reset_prefix_cache();
    let peer_reads = pull.peer_held.times("read_blocks");
    let owner_reads = pull.owner_held.times("read_blocks");
    pull.admit_and_land(2);
    assert_eq!(
        pull.peer_held.times("read_blocks"),
        peer_reads,
        "the peer was asked for blocks this node's dKV now holds"
    );
    assert!(pull.owner_held.times("read_blocks") > owner_reads);
    pull.kv.with_engine(0, |e| {
        assert_eq!(
            e.stats().peer_writeback_blocks,
            4,
            "nothing more to write back"
        );
    });
}

/// With the write-back turned off, a page a hinted peer filled publishes as
/// one the co-located dKV served does, and nothing is saved back.
#[test]
fn with_the_write_back_off_a_peer_filled_page_stays_out_of_the_colocated_dkv() {
    let pull = PeerPull::new(4, 4);
    pull.kv.set_peer_writeback(false);
    pull.admit_and_land(1);
    assert!(
        pull.peer_held.saw("read_blocks"),
        "the peer served the load"
    );
    pull.kv.flush_saves();
    pull.kv.poll();
    pull.kv.with_engine(0, |e| {
        assert_eq!(e.stats().peer_writeback_blocks, 0);
        assert_eq!(e.stats().saves_posted, 0);
    });
    assert!(pull.owner_held.registered().is_empty());
}

/// A page computed past a prefix a hinted peer filled is registered in the
/// co-located dKV only after that prefix's write-back, even when its own copy
/// lands first, so the co-located dKV never holds the computed tail without
/// the prefix in front of it.
#[test]
fn the_pulled_prefix_registers_before_the_page_computed_past_it() {
    let pull = PeerPull::new(6, 4);
    let admitted = pull.admit_and_land(1);
    let agents = &pull.owner.agents;
    let writeback = post_count(agents);
    pull.kv.flush_saves();
    wait_for_posts(agents, writeback + 1);
    let end = u32::try_from(pull.tokens.len()).unwrap();
    pull.compute(1, admitted.cached_tokens, end, 1);
    pull.kv.flush_saves();
    let tail_post = writeback + 1;
    wait_for_posts(agents, tail_post + 1);

    // The tail's copy lands while the write-back's is still out. An unheld
    // tail registers within the window, and ahead of the write-back on the
    // one settle worker, which the order check below catches either way.
    agents.settle_post(tail_post, TransferStatus::Completed);
    let tail = &pull.hashes[4..];
    let early = within(Duration::from_millis(300), || {
        pull.kv.poll();
        let held = pull.owner_held.registered();
        tail.iter().any(|hash| held.contains(hash))
    });
    assert!(
        !early,
        "the computed tail registered ahead of the pulled prefix"
    );

    agents.settle_post(writeback, TransferStatus::Completed);
    pull.save_until_registered(&pull.hashes);
    let registered = pull.owner_held.registered();
    let at = |hash: &u64| registered.iter().position(|h| h == hash).unwrap();
    let prefix_done = pull.hashes[..4].iter().map(at).max().unwrap();
    let tail_first = tail.iter().map(at).min().unwrap();
    assert!(
        prefix_done < tail_first,
        "registered out of order: {registered:?}"
    );
    let stats = pull.kv.stats();
    assert_eq!(stats.peer_writeback_blocks, 4);
    assert_eq!(stats.peer_writeback_held_offloads, 1);
    assert_eq!(stats.peer_writeback_hold_expired, 0);
}

/// Rounds of `round` each, at most `rounds`, until the breaker opens.
fn rounds_to_open(owner: &Owner, rounds: usize, round: impl Fn(&Owner)) -> Option<usize> {
    let breaker = owner.store.replicas[0].lock().unwrap().breaker_counters();
    (1..=rounds).find(|_| {
        round(owner);
        breaker.open.load(Ordering::Relaxed) == 1
    })
}

/// A co-located dKV whose presence query times out opens the breaker after as
/// many rounds as one whose load's lease stalls past the budget, each counted
/// as an unanswered presence query or a timed out lookup, and the lookup after
/// that skips dKV for the cooldown.
#[test]
fn a_stalled_presence_query_opens_the_breaker_as_a_stalled_lease_does() {
    let stalled_presence = Holdings {
        presence: true,
        presence_delay: Duration::from_millis(600),
        ..Holdings::default()
    };
    let stalled_lease = Holdings {
        read_delay: Duration::from_secs(30),
        ..Holdings::default()
    };
    let mut opened_after = Vec::new();
    for holdings in [stalled_presence, stalled_lease] {
        // past presence's own 250 ms bound, so only presence answers in it
        let owner = Owner::new(&holdings, Duration::from_secs(1));
        // a lookup asks presence alone, so the stalled lease is a load's
        let rounds = rounds_to_open(&owner, 4, |owner| {
            if holdings.presence {
                drop(owner.store.lookup(0, LeafId(0), &[2]));
            } else if let Ok(mut load) = owner.store.post_load(0, LeafId(0), &[2], &[1]) {
                wait_for_round(load.as_mut(), Duration::from_secs(5));
            }
        });
        let breaker = owner.store.replicas[0].lock().unwrap().breaker_counters();
        let stalled = if holdings.presence {
            &breaker.presence_unanswered
        } else {
            &breaker.load_timed_out
        };
        assert_eq!(
            stalled.load(Ordering::Relaxed),
            rounds.unwrap_or(4) as u64,
            "presence: {}",
            holdings.presence
        );

        assert_eq!(owner.store.lookup(0, LeafId(0), &[2]), None);
        assert_eq!(breaker.skipped_requests.load(Ordering::Relaxed), 1);
        opened_after.push(rounds);
    }
    assert!(opened_after[0].is_some(), "{opened_after:?}");
    assert_eq!(opened_after[0], opened_after[1]);
}

/// A co-located dKV whose presence answer takes 350 ms, inside the round's 1 s
/// budget but past the connector's 250 ms presence bound, leaves each lookup
/// unanswered: a miss that degrades the round and opens the breaker, counted
/// as an unanswered presence query and not as the round's deadline expiring.
#[test]
fn a_presence_answer_past_its_bound_inside_the_budget_is_unanswered() {
    let holdings = Holdings {
        presence: true,
        presence_delay: Duration::from_millis(350),
        ..Holdings::default()
    };
    let owner = Owner::new(&holdings, Duration::from_secs(1));

    let rounds = rounds_to_open(&owner, 4, |owner| {
        assert_eq!(owner.store.lookup(0, LeafId(0), &[2]), None);
    });

    assert!(
        rounds.is_some(),
        "the unanswered rounds degrade the breaker"
    );
    let breaker = owner.store.replicas[0].lock().unwrap().breaker_counters();
    assert_eq!(
        breaker.presence_unanswered.load(Ordering::Relaxed),
        rounds.unwrap() as u64
    );
    assert_eq!(breaker.load_timed_out.load(Ordering::Relaxed), 0);
}

/// A co-located dKV that sheds presence, as it does whenever its light lane is
/// full, is under load rather than down: each lookup is a miss counted as a
/// shed query, asked once since lookups do not retry by default, and the
/// breaker stays closed past its failure threshold.
#[test]
fn a_shed_presence_query_is_a_miss_that_leaves_the_breaker_closed() {
    let holdings = Holdings {
        presence: true,
        presence_shed: true,
        ..Holdings::default()
    };
    let owner = Owner::new(&holdings, GENEROUS_BUDGET);
    let rounds = 2 * crate::breaker::DEFAULT_FAILURE_THRESHOLD;

    for _ in 0..rounds {
        assert_eq!(owner.store.lookup(0, LeafId(0), &[2]), None);
    }

    let groups = owner.store.replicas[0].lock().unwrap();
    let counters = groups.round_counters();
    assert_eq!(
        counters.presence_shed.load(Ordering::Relaxed),
        u64::from(rounds)
    );
    assert_eq!(counters.presence_shed_retried.load(Ordering::Relaxed), 0);
    let breaker = groups.breaker_counters();
    assert_eq!(breaker.open.load(Ordering::Relaxed), 0);
    assert_eq!(breaker.trips.load(Ordering::Relaxed), 0);
    assert_eq!(breaker.presence_unanswered.load(Ordering::Relaxed), 0);
    assert_eq!(breaker.load_timed_out.load(Ordering::Relaxed), 0);
}

/// A lookup that retries a shed presence query reads the retry's answer, so a
/// light lane that was full for one query does not cost the hit.
#[test]
fn a_retried_shed_presence_query_answers_from_its_retry() {
    let holdings = Holdings {
        presence: true,
        presence_sheds_left: Arc::new(AtomicUsize::new(1)),
        ..Holdings::default()
    };
    let owner = Owner::with_groups(
        &holdings,
        GENEROUS_BUDGET,
        GroupConnectors::retrying_shed_presence,
    );

    assert_eq!(owner.store.lookup(0, LeafId(0), &[2]), Some(vec![true]));

    let counters = owner.store.replicas[0].lock().unwrap().round_counters();
    assert_eq!(counters.presence_shed_retried.load(Ordering::Relaxed), 1);
    assert_eq!(counters.presence_shed.load(Ordering::Relaxed), 0);
}

/// A query shed again on its retry is a miss, asked twice and no more, and
/// leaves the breaker closed as any shed does.
#[test]
fn a_query_shed_on_its_retry_too_is_a_miss_asked_twice() {
    let holdings = Holdings {
        presence: true,
        presence_shed: true,
        ..Holdings::default()
    };
    let owner = Owner::with_groups(
        &holdings,
        GENEROUS_BUDGET,
        GroupConnectors::retrying_shed_presence,
    );
    let rounds = 2 * crate::breaker::DEFAULT_FAILURE_THRESHOLD;

    for _ in 0..rounds {
        assert_eq!(owner.store.lookup(0, LeafId(0), &[2]), None);
    }

    let groups = owner.store.replicas[0].lock().unwrap();
    let counters = groups.round_counters();
    assert_eq!(
        counters.presence_shed_retried.load(Ordering::Relaxed),
        u64::from(rounds)
    );
    assert_eq!(
        counters.presence_shed.load(Ordering::Relaxed),
        u64::from(rounds)
    );
    let breaker = groups.breaker_counters();
    assert_eq!(breaker.trips.load(Ordering::Relaxed), 0);
    assert_eq!(breaker.presence_unanswered.load(Ordering::Relaxed), 0);
}

/// A hinted peer whose presence query times out, and that presence then skips
/// within its memo window, leaves each round healthy: the co-located dKV's
/// answer stands, as it would under the lease. Presence asks a peer only for
/// what lies past the co-located run, so the co-located dKV lacks the last
/// block.
#[test]
fn a_stalled_peer_leaves_the_presence_round_healthy() {
    let owner = Owner::new(
        &Holdings {
            presence: true,
            absent: vec![3],
            ..Holdings::default()
        },
        GENEROUS_BUDGET,
    );
    let stalled = Holdings {
        presence: true,
        presence_delay: Duration::from_millis(600),
        ..Holdings::default()
    };
    let rt = owner.store.rt.get();
    let (peer, peer_port) = rt.block_on(serve_holding("peer", "ep-1", true, stalled.clone()));
    rt.block_on(async {
        let mut conn = owner.conn.lock().await;
        conn.set_peer_dialer(RealDialer);
        let attached = conn
            .ensure_peer(&PeerDescriptor {
                instance_name: "peer".to_owned(),
                ip: "127.0.0.1".to_owned(),
                control_port: u32::from(peer_port),
                epoch: "ep-1".to_owned(),
            })
            .await
            .unwrap();
        assert!(attached.is_some(), "the peer attaches");
    });
    let hint = hint_naming(&[("peer", peer_port, "ep-1")], &[2, 3]);

    for _ in 0..3 {
        let mask = owner
            .store
            .lookup_hinted(0, LeafId(0), &[2, 3], &[0, 1], Some(&hint));
        assert_eq!(mask, Some(vec![true, false]));
    }

    assert!(
        stalled.saw("presence_blocks"),
        "the hint routed to the peer"
    );
    let breaker = owner.store.replicas[0].lock().unwrap().breaker_counters();
    assert_eq!(breaker.load_timed_out.load(Ordering::Relaxed), 0);
    assert_eq!(breaker.open.load(Ordering::Relaxed), 0);
    peer.abort();
}

/// How long the stalled mock holds a block read. The store's lookups give up
/// after 50 ms, so a lookup outlives its round by the difference and still
/// holds its connector when a test drops the store.
const STALLED_READ: Duration = Duration::from_millis(500);

/// How long a test keeps the store's runtime workers busy across the drop. An
/// aborted task gives its connector clone back only once a worker polls it, so
/// for this long a drop that does not wait for the clones finds them still
/// held.
const BUSY_WORKER: Duration = Duration::from_millis(200);

/// A mock dKV that stalls, plus the shared fabric a store brought up against it
/// registers on. Both outlive the store, as they do in the engine.
struct StalledDkv {
    endpoint: String,
    fabric: Arc<Fabric>,
    agents: testing::FakeAgents,
    holdings: Holdings,
    mock: tokio::task::JoinHandle<()>,
    _mock_rt: tokio::runtime::Runtime,
}

impl StalledDkv {
    /// A dKV whose block reads answer only after [`STALLED_READ`].
    fn start() -> Self {
        Self::serving(true, STALLED_READ)
    }

    /// A dKV that never answers a register or release, so a landed save's
    /// settle holds the connection and a lookup waits behind it for up to two
    /// serving RPC bounds.
    fn with_hung_settles() -> Self {
        Self::serving(false, Duration::ZERO)
    }

    fn serving(answer_settles: bool, read_delay: Duration) -> Self {
        Self::holding(
            answer_settles,
            Holdings {
                read_delay,
                ..Holdings::default()
            },
        )
    }

    /// A dKV that refuses every handshake for want of room until the test
    /// clears `refuse_admission`, and answers presence once it admits one.
    fn refusing_admission() -> Self {
        Self::holding(
            true,
            Holdings {
                presence: true,
                refuse_admission: Arc::new(AtomicBool::new(true)),
                ..Holdings::default()
            },
        )
    }

    fn holding(answer_settles: bool, holdings: Holdings) -> Self {
        let mock_rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();

        let (mock, port) = mock_rt.block_on(serve_holding(
            "store",
            "first",
            answer_settles,
            holdings.clone(),
        ));
        let (fabric, agents) = testing::fabric(&[0], Topology::PerDevice, Some("UCX")).unwrap();

        Self {
            endpoint: loopback(port),
            fabric,
            agents,
            holdings,
            mock,
            _mock_rt: mock_rt,
        }
    }

    /// Brings a store up as [`ConnectorStore::bring_up`] does in the engine,
    /// so the heartbeat poller, attach pump, metrics exporter and orphan
    /// drainer all run and each holds a clone of its connector. `teardown`
    /// stands in for the one the selected device backend would give it.
    fn bring_up(&self, teardown: Teardown) -> ConnectorStore {
        let (buffers, plane) = self.replica();

        ConnectorStore::bring_up_with(&[(buffers, plane)], 1, Some(&self.fabric), teardown).unwrap()
    }

    /// Brings a store up through [`ConnectorStore::bring_up`] itself, so its
    /// teardown comes from the device backend this process selected.
    fn bring_up_as_the_engine_does(&self) -> ConnectorStore {
        let (buffers, plane) = self.replica();

        ConnectorStore::bring_up(&[(buffers, plane)], 1, Some(&self.fabric)).unwrap()
    }

    /// One replica with one group of four pages on device 0, dialing this dKV.
    fn replica(&self) -> (crate::DkvDeviceBuffers, crate::DkvControlPlane) {
        self.replica_of("teardown-test", 1)
    }

    /// One replica of `tenant` with `groups` groups of four pages each on
    /// device 0, dialing this dKV.
    fn replica_of(
        &self,
        tenant: &str,
        groups: u16,
    ) -> (crate::DkvDeviceBuffers, crate::DkvControlPlane) {
        let buffers = crate::DkvDeviceBuffers {
            page_size: 4096,
            arenas: Vec::new(),
            groups: (0..usize::from(groups))
                .map(|group| crate::DkvGroupBuffers {
                    total_num_pages: 4,
                    shards: vec![crate::DkvShardBuffers {
                        device_id: 0,
                        units: vec![crate::DkvBufferUnit {
                            ptr: 0x1000 + group * 0x1_0000,
                            len: 16384,
                        }],
                    }],
                })
                .collect(),
        };
        let mut plane = crate::DkvControlPlane::new_with(
            self.endpoint.clone(),
            tenant.to_owned(),
            HashMap::new(),
            vec![0],
        );
        plane.group_ids = (1..=i32::from(groups)).collect();
        plane.load_guard.timeout = Duration::from_millis(50);

        (buffers, plane)
    }
}

impl Drop for StalledDkv {
    fn drop(&mut self) {
        self.mock.abort();
    }
}

/// Every connector of `store`, observed without keeping any of them alive.
fn watch_connectors(store: &ConnectorStore) -> Vec<Weak<AsyncMutex<Connector<RealRpc, DkvAgent>>>> {
    store
        .replicas
        .iter()
        .flat_map(|plane| plane.lock().unwrap().labelled_connectors())
        .map(|(_, connector)| Arc::downgrade(&connector))
        .collect()
}

/// How many of `connectors` something still holds.
fn alive(connectors: &[Weak<AsyncMutex<Connector<RealRpc, DkvAgent>>>]) -> usize {
    connectors.iter().filter(|c| c.strong_count() > 0).count()
}

/// Posts a load whose lookup the round gives up on while the stalled dKV keeps
/// it running, as a load against a stalling dKV does at shutdown. It posts a
/// load rather than asking a tier lookup, because a load always leases through
/// a block read the stalled dKV can hold. It also checks that the round timed
/// out on that lookup, because a refused or skipped load fails the same way and
/// leaves no task behind.
fn leave_a_load_lookup_running(store: &ConnectorStore) {
    let counters = store.replicas[0].lock().unwrap().breaker_counters();
    let timed_out = counters.load_timed_out.load(Ordering::Relaxed);

    let mut load = store
        .post_load(0, LeafId(0), &[7], &[1])
        .unwrap_or_else(|_| panic!("a load defers its post to its round"));
    assert_eq!(
        wait_for_round(load.as_mut(), Duration::from_secs(30)),
        HandleState::Failed,
        "the round must give up on the stalled dKV"
    );

    assert_eq!(
        counters.load_timed_out.load(Ordering::Relaxed),
        timed_out + 1,
        "the round must time out on its lookup rather than refuse or skip the load"
    );
}

/// Keeps every worker of the store's runtime busy for `busy`, as tasks inside
/// a synchronous stretch do, and returns once each worker is in one.
fn occupy_the_workers(store: &ConnectorStore, busy: Duration) {
    let (entered, started) = std::sync::mpsc::channel();

    for _ in 0..STORE_WORKERS {
        let entered = entered.clone();
        store.rt.get().spawn(async move {
            let _ = entered.send(());
            std::thread::sleep(busy);
        });
    }

    for _ in 0..STORE_WORKERS {
        started
            .recv_timeout(Duration::from_secs(5))
            .expect("every worker must take a busy task");
    }
}

#[test]
fn aborting_the_tracked_tasks_dooms_a_save_queued_on_a_connector() {
    let dkv = StalledDkv::start();
    let store = dkv.bring_up(Teardown::Release);
    let connector = watch_connectors(&store)[0].upgrade().unwrap();
    let held = store.rt.get().block_on(connector.lock());
    let before = post_count(&dkv.agents);
    let mut save = store.post_save(0, LeafId(0), &[1], &[0], &[0]).unwrap();
    assert_eq!(save.poll(), HandleState::Pending);

    store.replicas[0].lock().unwrap().abort_tracked_tasks();

    assert!(within(Duration::from_secs(5), || {
        save.poll() == HandleState::Doomed
    }));
    for _ in 0..3 {
        assert_eq!(save.poll(), HandleState::Doomed);
    }
    assert_eq!(post_count(&dkv.agents), before, "the save never posted");
    drop(held);
    drop(connector);
}

#[test]
fn a_save_fails_if_its_connector_degrades_before_the_post() {
    let dkv = StalledDkv::start();
    let store = dkv.bring_up(Teardown::Release);
    let connector = watch_connectors(&store)[0].upgrade().unwrap();
    let held = store.rt.get().block_on(connector.lock());
    let before = post_count(&dkv.agents);
    let mut save = store.post_save(0, LeafId(0), &[1], &[0], &[0]).unwrap();
    assert_eq!(save.poll(), HandleState::Pending);

    held.health_handle().store(false, Ordering::Release);

    assert!(within(Duration::from_secs(5), || {
        save.poll() == HandleState::Failed
    }));
    for _ in 0..3 {
        assert_eq!(save.poll(), HandleState::Failed);
    }
    assert_eq!(post_count(&dkv.agents), before, "the save never posted");
    drop(held);
    drop(connector);
}

/// Dropping the store drops every connector before the drop returns, even when
/// the runtime has not retired the tasks that held them yet. A connector's
/// `Drop` drains its copy lanes, so one left to a runtime worker would race the
/// fabric and device context release `Engine::shutdown` runs right after the
/// store goes. A posted save that outlives the store keeps the runtime it polls
/// on, not a connector.
#[test]
fn dropping_the_store_drops_every_connector_before_it_returns() {
    let dkv = StalledDkv::start();
    let store = dkv.bring_up(Teardown::Release);
    let connectors = watch_connectors(&store);
    let save = store.post_save(0, LeafId(0), &[1], &[0], &[0]).unwrap();
    leave_a_load_lookup_running(&store);
    occupy_the_workers(&store, BUSY_WORKER);

    drop(store);

    assert!(!connectors.is_empty());
    assert_eq!(
        alive(&connectors),
        0,
        "a connector outlived the store's drop, so its last drop runs on a runtime worker"
    );
    drop(save);
}

/// `Engine::shutdown` drops the store inside a `block_on`. The drop must still
/// drop every connector before it returns, and must neither panic on the
/// runtime it was called from nor hang. The dKV runtime stays up past the drop,
/// as a posted save keeps it in the engine, so a connector left to one of its
/// tasks would still be alive when the drop returns.
#[test]
fn dropping_the_store_inside_a_runtime_still_drops_every_connector() {
    let dkv = StalledDkv::start();
    let store = dkv.bring_up(Teardown::Release);
    let connectors = watch_connectors(&store);
    let dkv_rt = Arc::clone(&store.rt);
    leave_a_load_lookup_running(&store);
    occupy_the_workers(&store, BUSY_WORKER);
    let engine_rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    let (send, recv) = std::sync::mpsc::channel();
    let dropper = std::thread::spawn(move || {
        let left = engine_rt.block_on(async move {
            drop(store);
            alive(&connectors)
        });
        let _ = send.send(left);
    });
    let left = recv
        .recv_timeout(Duration::from_secs(30))
        .expect("dropping the store inside a runtime must neither panic nor hang");
    dropper.join().unwrap();

    assert_eq!(
        left, 0,
        "a connector outlived the store's drop, so its last drop runs on a runtime worker"
    );
    drop(dkv_rt);
}

/// The detached teardown, which only tests select: the store's drop only
/// cancels its token, so it returns without waiting on any task, and a lookup
/// the round stopped waiting for keeps its connector because nothing aborts
/// it. That connector then drops on the runtime worker once the runtime shuts
/// down.
#[test]
fn a_detached_teardown_neither_waits_nor_releases_inline() {
    let dkv = StalledDkv::serving(true, Duration::from_secs(30));
    let store = dkv.bring_up(Teardown::Detach);
    let connectors = watch_connectors(&store);
    let dkv_rt = Arc::clone(&store.rt);
    leave_a_load_lookup_running(&store);

    let started = Instant::now();
    drop(store);
    let took = started.elapsed();

    // a released teardown would wait up to 10 s on the lookup it cannot
    // abort here, or abort it and drop the connector before returning
    assert!(
        took < Duration::from_secs(1),
        "the drop took {took:?}, so it waited on the runtime's tasks"
    );
    std::thread::sleep(BUSY_WORKER);
    assert!(!connectors.is_empty());
    assert_eq!(
        alive(&connectors),
        connectors.len(),
        "the late lookup must keep its connector past a detached teardown"
    );

    drop(dkv_rt);

    assert!(
        within(Duration::from_secs(5), || alive(&connectors) == 0),
        "the runtime's shutdown must drop the connector the lookup held"
    );
}

/// The check the children of [`rerun_the_teardown_check_on`] run.
const TEARDOWN_CHECK: &str =
    "leaf_store::reconnect_tests::a_store_the_engine_brings_up_tears_down_as_its_backend_says";

/// Names the backend a child of [`rerun_the_teardown_check_on`] was put on, so
/// the check can tell the child really landed there.
const TEARDOWN_CHILD_ENV: &str = "ENGINE_DKV_TEARDOWN_CHILD_BACKEND";

/// A store brought up through [`ConnectorStore::bring_up`], the line the engine
/// runs, drops every connector before the drop returns, even one a lookup the
/// round stopped waiting for still holds. Every backend needs this, because
/// connectors hold the engine's arenas as driver buffers. The backend is read
/// once per process, so the tests below rerun this check in a child on each
/// backend.
#[test]
fn a_store_the_engine_brings_up_tears_down_as_its_backend_says() {
    let selected = dkv_device::backend().ok();

    // a child that missed its backend would check the wrong teardown
    if let Ok(requested) = std::env::var(TEARDOWN_CHILD_ENV) {
        assert_eq!(
            selected.map(|backend| format!("{backend:?}").to_lowercase()),
            Some(requested),
            "the child must run on the backend it was put on"
        );
    }

    let dkv = StalledDkv::serving(true, Duration::from_secs(30));
    let store = dkv.bring_up_as_the_engine_does();
    let connectors = watch_connectors(&store);
    let dkv_rt = Arc::clone(&store.rt);
    leave_a_load_lookup_running(&store);

    drop(store);

    // the runtime stays up past the drop, so only a release drops the
    // connector the late lookup holds before the drop returns
    assert!(!connectors.is_empty());
    assert_eq!(
        alive(&connectors),
        0,
        "every backend must drop every connector inside the store's drop"
    );

    drop(dkv_rt);
}

/// Reruns [`TEARDOWN_CHECK`] in a child the device backend variable puts on
/// `backend`, and fails unless the child ran it and it passed.
fn rerun_the_teardown_check_on(backend: &str) {
    let child = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args(["--exact", TEARDOWN_CHECK])
        .env(dkv_device::BACKEND_ENV, backend)
        .env(TEARDOWN_CHILD_ENV, backend)
        .output()
        .expect("rerun the test binary");

    // a child that matched no test would pass without checking anything
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert!(
        child.status.success() && stdout.contains("1 passed"),
        "the teardown check on the {backend} backend failed\n{stdout}\n{}",
        String::from_utf8_lossy(&child.stderr)
    );
}

/// The engine's bring-up gives the driver backend the teardown that releases
/// every connector inline, so no connector drops on a runtime worker after the
/// engine shuts down.
#[test]
fn the_engine_bring_up_releases_inline_on_the_driver_backend() {
    rerun_the_teardown_check_on("driver");
}

/// The CUDA backend releases inline too: its connectors also hold the arenas.
#[test]
fn the_engine_bring_up_releases_inline_on_the_cuda_backend() {
    rerun_the_teardown_check_on("cuda");
}

/// A load's lookup queued behind a settle the dKV never answers holds its
/// connector for up to two serving RPC bounds, about 10 s. Teardown aborts it
/// rather than wait that out, so every connector still goes before the drop
/// returns.
#[test]
fn a_lookup_queued_behind_a_hung_settle_does_not_hold_teardown() {
    let dkv = StalledDkv::with_hung_settles();
    let store = dkv.bring_up(Teardown::Release);
    let connectors = watch_connectors(&store);
    let before = post_count(&dkv.agents);
    let mut save = store.post_save(0, LeafId(0), &[1], &[0], &[0]).unwrap();
    wait_for_posts(&dkv.agents, before + 1);
    dkv.agents.settle(TransferStatus::Completed);
    let settled = within(Duration::from_secs(5), || {
        save.poll() != HandleState::Pending
    });
    assert!(settled, "the save settles");
    assert_eq!(
        save.poll(),
        HandleState::Landed,
        "the save queues its register"
    );
    assert!(
        within(Duration::from_secs(5), || dkv
            .holdings
            .saw("register_blocks")),
        "the register must hold the connection before the lookup queues behind it"
    );
    leave_a_load_lookup_running(&store);

    let started = Instant::now();
    drop(store);
    let took = started.elapsed();

    assert_eq!(
        alive(&connectors),
        0,
        "the queued lookup kept its connector past the store's drop"
    );
    // an abort lands in milliseconds, while waiting the lookup out takes
    // seconds, up to its two serving RPC bounds
    assert!(
        took < Duration::from_secs(1),
        "the drop took {took:?}, so it waited the lookup out instead of aborting it"
    );
    drop(save);
}

/// A task that cannot be interrupted holds teardown no longer than the cap.
/// Its connector is left to drop when the task ends, and the release still
/// returns. The test passes a cap of its own, because [`RELEASE_WITHIN`] is
/// long enough to outlast a re-keyed attach.
#[test]
fn a_task_that_cannot_be_interrupted_holds_teardown_only_until_the_cap() {
    const CAP: Duration = Duration::from_secs(1);

    let dkv = StalledDkv::start();
    let mut store = dkv.bring_up(Teardown::Release);
    let connectors = watch_connectors(&store);
    let dkv_rt = Arc::clone(&store.rt);
    leave_a_load_lookup_running(&store);
    occupy_the_workers(&store, CAP * 3);

    let started = Instant::now();
    store.release_connectors(CAP);
    let took = started.elapsed();

    assert!(took >= CAP, "the release gave up after {took:?}");
    assert!(
        took < CAP * 2,
        "the release waited {took:?} on a task it cannot interrupt"
    );
    assert!(
        alive(&connectors) > 0,
        "the busy workers still hold the tasks that hold the connectors"
    );

    drop(store);
    drop(dkv_rt);
}

/// Requests `agents` have seen posted.
fn post_count(agents: &testing::FakeAgents) -> usize {
    agents
        .events()
        .iter()
        .filter(|e| matches!(e, testing::FakeEvent::Post { .. }))
        .count()
}

/// Waits until `agents` have seen `n` posted requests. A save posts from a
/// task of the store's runtime, after `post_save` has returned.
fn wait_for_posts(agents: &testing::FakeAgents, n: usize) {
    assert!(
        within(Duration::from_secs(5), || post_count(agents) >= n),
        "the save never posted"
    );
}

/// Whether `done` holds within `wait`, checked every millisecond.
fn within(wait: Duration, mut done: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + wait;

    while !done() {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }

    true
}

/// A metrics tick blocked on a connector lock does not see its cancel, because
/// the ticker awaits a tick outside its `select!`. Teardown aborts the
/// exporter, which gives back the tick's connector clones while the lock is
/// still held.
#[test]
fn aborting_the_tracked_tasks_drops_an_export_blocked_on_a_connector() {
    let dkv = StalledDkv::start();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let mut config = ConnectorConfig::new(
        dkv.endpoint.clone(),
        vec![ShardBuffers {
            device_id: 0,
            units: vec![BufferUnit::from_address(0x1000, 16384)],
        }],
    );
    config.total_num_pages = 4;
    config.tenant_id = "export-test".to_owned();
    let conn = rt.block_on(async {
        let rpc = RealRpc::new(connect_rpc_client(&dkv.endpoint).await.unwrap());
        let agent = DkvAgent::Shared(FabricAgent::new(Arc::clone(&dkv.fabric)));
        let mut conn = Connector::new_with(config, rpc, agent);
        conn.handshake().await.unwrap();
        Arc::new(AsyncMutex::new(conn))
    });
    let groups =
        GroupConnectors::with_connector(Arc::clone(&conn)).with_teardown(Teardown::Release);
    let cancel = CancellationToken::new();
    let held = rt.block_on(conn.lock());

    spawn_metrics_exporter(
        &rt,
        std::slice::from_ref(&groups),
        &Arc::new(AtomicU64::new(0)),
        &Arc::new(AtomicU64::new(0)),
        &cancel,
    );
    assert!(
        within(Duration::from_secs(5), || Arc::strong_count(&conn) == 4),
        "the first tick must start and wait on the held lock"
    );

    cancel.cancel();
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(
        Arc::strong_count(&conn),
        4,
        "the cancel cannot reach a tick waiting on the lock"
    );

    drop(groups);

    assert!(
        within(Duration::from_secs(5), || Arc::strong_count(&conn) == 1),
        "the aborted export must give its clones back while the lock is held"
    );
    drop(held);
}

/// A bring-up that fails partway stops the groups it already started through
/// the tracked set alone and never cancels their token, so that set must hold
/// each connector's heartbeat poller and peer-attach pump. Aborting it with the
/// token left uncancelled gives every connector back to the plane that owns it.
#[test]
fn the_tracked_set_alone_stops_every_poller_and_pump() {
    let dkv = StalledDkv::start();
    let store = dkv.bring_up(Teardown::Release);
    let connectors = watch_connectors(&store);

    store.replicas[0].lock().unwrap().abort_tracked_tasks();

    assert!(!connectors.is_empty());
    assert!(
        within(Duration::from_secs(5), || connectors
            .iter()
            .all(|connector| connector.strong_count() == 1)),
        "a poller or pump kept its connector after the tracked set was aborted"
    );
}

/// Every data-parallel replica of a store is exported by one exporter, which
/// reports them as one owner. So aborting the first replica's tracked set
/// stops the exporter, and the second replica's connectors give back the one
/// clone each that it held. An exporter per replica would leave the second
/// replica's connectors untouched.
#[test]
fn one_exporter_holds_every_replicas_connectors() {
    let dkv = StalledDkv::start();
    let store = ConnectorStore::bring_up_with(
        &[dkv.replica(), dkv.replica()],
        1,
        Some(&dkv.fabric),
        Teardown::Release,
    )
    .unwrap();
    let second: Vec<_> = store.replicas[1]
        .lock()
        .unwrap()
        .labelled_connectors()
        .into_iter()
        .map(|(_, connector)| Arc::downgrade(&connector))
        .collect();
    let counts = || second.iter().map(Weak::strong_count).collect::<Vec<_>>();

    // the exporter's first tick drops its per-tick clones once it has read
    // every connector, so wait for two equal readings before taking one
    let mut settled = counts();
    assert!(
        within(Duration::from_secs(5), || {
            std::thread::sleep(Duration::from_millis(100));
            let now = counts();
            let same = now == settled;
            settled = now;
            same
        }),
        "the second replica's connector counts never settled"
    );

    store.replicas[0].lock().unwrap().abort_tracked_tasks();

    let wanted: Vec<_> = settled.iter().map(|n| n - 1).collect();
    assert!(
        within(Duration::from_secs(5), || counts() == wanted),
        "aborting the first replica's set should stop the one exporter and give \
         back its clone of each second replica connector, counts {:?} from {:?}",
        counts(),
        settled
    );
}

/// The detached teardown still tracks each
/// connector's heartbeat poller and peer-attach pump, so aborting its set with
/// the token left uncancelled gives back their clones. It does not track the
/// metrics exporter or the orphan drainer, so each connector is then held by
/// its plane and by those two alone.
#[test]
fn the_detached_set_still_stops_every_poller_and_pump() {
    let dkv = StalledDkv::start();
    let store = dkv.bring_up(Teardown::Detach);
    let connectors = watch_connectors(&store);

    store.replicas[0].lock().unwrap().abort_tracked_tasks();

    assert!(!connectors.is_empty());
    assert!(
        within(Duration::from_secs(5), || connectors
            .iter()
            .all(|connector| connector.strong_count() == 3)),
        "a poller or pump kept its connector after the detached set was aborted, \
         strong counts {:?}",
        connectors
            .iter()
            .map(Weak::strong_count)
            .collect::<Vec<_>>()
    );
}

/// Brings `replicas` up through [`ConnectorStore::bring_up_deferring`], with
/// one pool leaf per group.
fn bring_up_deferring(
    dkv: &StalledDkv,
    replicas: &[(crate::DkvDeviceBuffers, crate::DkvControlPlane)],
) -> ConnectorStore {
    let leaves = replicas
        .first()
        .map_or(0, |(buffers, _)| buffers.groups.len());

    ConnectorStore::bring_up_deferring(replicas, leaves, Some(&dkv.fabric)).unwrap()
}

/// Whether every group connector of `replica` serves.
fn replica_attached(store: &ConnectorStore, replica: usize) -> bool {
    store.replicas[replica]
        .lock()
        .unwrap()
        .health_handles()
        .iter()
        .all(|health| health.load(Ordering::Acquire))
}

/// A replica dKV has no room for at boot serves at once without the tier: its
/// lookups miss and its posts are refused, with no block op sent. Once dKV
/// admits it, its heartbeat poller attaches it without a restart and its
/// lookups reach dKV.
///
/// The boot's refused handshake runs the control client's whole `NotReady`
/// budget, 10 s, as it does in production.
#[test]
fn a_replica_dkv_cannot_admit_at_boot_serves_at_once_and_attaches_without_a_restart() {
    let dkv = StalledDkv::refusing_admission();
    let store = bring_up_deferring(&dkv, &[dkv.replica()]);
    assert_eq!(store.deferred_replicas(), [0]);
    assert!(!replica_attached(&store, 0));

    let asked = Instant::now();
    assert!(store.lookup(0, LeafId(0), &[7]).is_none());
    assert!(store.post_save(0, LeafId(0), &[1], &[0], &[0]).is_err());
    let mut load = store
        .post_load(0, LeafId(0), &[7], &[1])
        .unwrap_or_else(|_| panic!("a load defers its post to its round"));
    assert_eq!(
        wait_for_round(load.as_mut(), Duration::from_secs(5)),
        HandleState::Failed
    );
    assert!(
        asked.elapsed() < Duration::from_millis(500),
        "an unadmitted replica must not wait on dKV, took {:?}",
        asked.elapsed()
    );
    for op in ["presence_blocks", "read_blocks", "acquire_blocks"] {
        assert!(!dkv.holdings.saw(op), "{op} reached dKV");
    }

    let (recorded, record) = recorder();
    store.watch_deferred_attach_recording(record.clone());
    store.watch_deferred_attach_recording(record);
    dkv.holdings
        .refuse_admission
        .store(false, Ordering::Relaxed);
    assert!(
        within(Duration::from_secs(30), || replica_attached(&store, 0)),
        "the poller must admit the replica"
    );
    assert_eq!(
        store.lookup(0, LeafId(0), &[7]),
        Some(vec![true]),
        "an admitted replica's lookup reaches dKV"
    );
    assert!(
        within(Duration::from_secs(5), || !recorded
            .lock()
            .unwrap()
            .is_empty()),
        "the watch must record the late attach"
    );
    std::thread::sleep(ATTACH_WATCH_EVERY * 2);
    assert_eq!(
        *recorded.lock().unwrap(),
        [DkvTierOutcome::AttachedLate {
            replica: 0,
            every_replica: true
        }],
        "one watch, one record"
    );
}

/// What a deferred-attach watch records, and the recorder that fills it.
fn recorder() -> (
    Arc<Mutex<Vec<DkvTierOutcome>>>,
    impl Fn(DkvTierOutcome) + Clone + Send + 'static,
) {
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&recorded);
    (recorded, move |outcome| sink.lock().unwrap().push(outcome))
}

/// A deferred replica with no groups is not watched, since every group of
/// none has attached, and the watch says so rather than report an attach.
#[test]
fn a_deferred_replica_with_no_groups_is_not_watched() {
    let mut store = bare_store();
    store.replicas = vec![Mutex::new(GroupConnectors::empty())];
    store.deferred.replicas = vec![0, 4];
    let (recorded, record) = recorder();

    let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
        store.watch_deferred_attach_recording(record);
    });

    assert!(logs.contains("with no groups"), "{logs}");
    assert!(logs.contains("does not hold"), "{logs}");
    assert!(logs.contains("None of the deferred"), "{logs}");
    std::thread::sleep(ATTACH_WATCH_EVERY * 2);
    assert!(recorded.lock().unwrap().is_empty());
}

/// Once dKV defers one connector, every later group and replica comes up
/// deferred without a handshake, so a full node costs the boot one refused
/// handshake rather than one per group and replica. While dKV refuses, only
/// each replica's first group asks again; once dKV admits it, every group
/// attaches through its own poller.
#[test]
fn connectors_after_the_first_deferral_defer_without_a_handshake_and_all_attach() {
    let dkv = StalledDkv::refusing_admission();
    let replicas = [
        dkv.replica_of("replica-0", 2),
        dkv.replica_of("replica-1", 2),
    ];
    let store = bring_up_deferring(&dkv, &replicas);
    assert_eq!(store.deferred_replicas(), [0, 1]);
    let asked: BTreeSet<_> = dkv.holdings.boot_handshakes().into_iter().collect();
    assert_eq!(
        asked,
        BTreeSet::from([("replica-0".to_owned(), 1)]),
        "only the first group of the first replica handshakes at boot"
    );

    // past the pollers' first probes only each replica's leader, its first
    // group, asks while dKV still refuses
    std::thread::sleep(Duration::from_secs(3));
    let asking: BTreeSet<_> = dkv
        .holdings
        .handshakes()
        .into_iter()
        .map(|(_, group)| group)
        .collect();
    assert_eq!(
        asking,
        BTreeSet::from([1]),
        "a follower asked before its leader was admitted"
    );

    store.watch_deferred_attach();
    dkv.holdings
        .refuse_admission
        .store(false, Ordering::Relaxed);
    assert!(
        within(Duration::from_secs(30), || (0..2)
            .all(|replica| replica_attached(&store, replica))),
        "every replica must be admitted"
    );
    let asked: BTreeSet<_> = dkv.holdings.handshakes().into_iter().collect();
    assert_eq!(
        asked.len(),
        4,
        "each group was admitted on its own: {asked:?}"
    );
}

/// A store dropped while dKV still refuses its deferred replica returns at
/// once, though a poller's reconnect is in flight, and leaves nothing running:
/// no heartbeat or handshake reaches dKV after it, and the attach watch lets
/// go of the health flags it read and records nothing, even once dKV would
/// admit the replica.
#[test]
fn a_store_dropped_while_dkv_defers_it_stops_every_task() {
    let dkv = StalledDkv::refusing_admission();
    let store = bring_up_deferring(&dkv, &[dkv.replica()]);
    let (recorded, record) = recorder();
    store.watch_deferred_attach_recording(record);
    let connectors = watch_connectors(&store);
    let health = Arc::downgrade(&store.replicas[0].lock().unwrap().health_handles()[0]);
    let at_boot = dkv.holdings.times("exchange_metadata");
    assert!(
        within(Duration::from_secs(10), || dkv
            .holdings
            .times("exchange_metadata")
            > at_boot),
        "the poller's reconnect must reach dKV"
    );

    let dropping = Instant::now();
    drop(store);
    assert!(
        dropping.elapsed() < Duration::from_secs(2),
        "the drop must not wait out the reconnect, took {:?}",
        dropping.elapsed()
    );
    assert_eq!(alive(&connectors), 0);
    assert!(
        within(Duration::from_secs(2), || health.strong_count() == 0),
        "the watch still holds a health flag after the drop"
    );

    // a frame sent just before the abort can still land, so the counts settle
    // before the baseline
    let counts = || {
        (
            dkv.holdings.times("heartbeat"),
            dkv.holdings.times("exchange_metadata"),
        )
    };
    let mut settled = counts();
    assert!(
        within(Duration::from_secs(5), || {
            std::thread::sleep(Duration::from_millis(200));
            let now = counts();
            let same = now == settled;
            settled = now;
            same
        }),
        "dKV's counts never settled"
    );
    dkv.holdings
        .refuse_admission
        .store(false, Ordering::Relaxed);
    std::thread::sleep(Duration::from_millis(2500));
    assert_eq!(counts(), settled, "a task reached dKV after the drop");
    assert!(recorded.lock().unwrap().is_empty());
}

/// A full share declines the save without taking a healthy connector's loads
/// out. A dedup hit also posts no DMA, but remains a successful save.
#[test]
fn capacity_refused_saves_fail_through_the_leaf_tier() {
    for reply in [
        AcquireReply::Capacity,
        AcquireReply::Allocated,
        AcquireReply::Existing,
    ] {
        let rt = Arc::new(Rt(Some(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .unwrap(),
        )));
        let holdings = Holdings {
            acquire_reply: reply,
            server_capabilities: dkv_proto::capabilities::SUPPORTS_TYPED_CAPACITY_ERROR,
            ..Holdings::default()
        };
        let (mock, port) = rt
            .get()
            .block_on(serve_holding("store", "first", true, holdings));
        let endpoint = loopback(port);
        let (fabric, agents) = testing::fabric(&[0], Topology::PerDevice, Some("UCX")).unwrap();
        let mut config = ConnectorConfig::new(
            endpoint.clone(),
            vec![ShardBuffers {
                device_id: 0,
                units: vec![BufferUnit {
                    ptr: 0x1000,
                    len: 16384,
                    memory: None,
                }],
            }],
        );
        config.total_num_pages = 4;
        config.tenant_id = "capacity-test".to_owned();
        let conn = rt.get().block_on(async {
            let rpc = RealRpc::new(connect_rpc_client(&endpoint).await.unwrap());
            let mut conn =
                Connector::new_with(config, rpc, DkvAgent::Shared(FabricAgent::new(fabric)));
            conn.handshake().await.unwrap();
            Arc::new(AsyncMutex::new(conn))
        });
        let tier = LeafTier::new(
            ConnectorStore {
                replicas: vec![Mutex::new(GroupConnectors::with_connector(Arc::clone(
                    &conn,
                )))],
                group_of_leaf: vec![Some(0)],
                rung_saves: engine_kv::RungSaves::None,
                rt: Arc::clone(&rt),
                cancel: CancellationToken::new(),
                teardown: Teardown::Detach,
                past_deadline: Arc::default(),
                mirrors: Vec::new(),
                copier: None,
                mirror_counters: Arc::default(),
                deferred: DeferredReplicas::default(),
            },
            vec![true],
        );
        for id in 1..=2 {
            let item = SaveItem {
                id: SaveId(id),
                leaf: LeafId(0),
                key: PageKey::from(id),
                page_index: 0,
                src: LittleId(0),
                parent: None,
                writeback: false,
                placement_key: 0,
            };
            tier.start_save(0, &item);
            tier.flush_saves(0);
            let mut completions = Vec::new();
            let settled = within(Duration::from_secs(5), || {
                agents.settle(TransferStatus::Completed);
                completions.extend(tier.poll());
                !completions.is_empty()
            });
            assert!(settled, "reply={reply:?}, save={id} never completed");
            let expected_ok = !matches!(reply, AcquireReply::Capacity);
            assert!(
                matches!(completions.as_slice(), [TierCompletion::Save { id: got, ok, .. }]
                    if *got == SaveId(id) && *ok == expected_ok),
                "reply={reply:?}, save={id}"
            );
            assert!(rt.get().block_on(async { conn.lock().await.is_healthy() }));
        }
        mock.abort();
    }
}

/// A save the connector refuses before its acquire fails like a capacity
/// refusal, rather than marking pages dKV never received as saved. Here a
/// two-GPU replica on the NIXL path, not opted into split offloads, cannot
/// post one request across its devices.
#[test]
fn a_device_span_refusal_fails_the_save_through_the_leaf_tier() {
    let rt = Arc::new(Rt(Some(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap(),
    )));
    let (mock, port) = rt.get().block_on(server("first"));
    let endpoint = loopback(port);
    let (fabric, _agents) = testing::fabric(&[0, 1], Topology::PerDevice, Some("UCX")).unwrap();
    let mut config = ConnectorConfig::new(
        endpoint.clone(),
        vec![
            ShardBuffers {
                device_id: 0,
                units: vec![BufferUnit {
                    ptr: 0x1000,
                    len: 16384,
                    memory: None,
                }],
            },
            ShardBuffers {
                device_id: 1,
                units: vec![BufferUnit {
                    ptr: 0x2_0000,
                    len: 16384,
                    memory: None,
                }],
            },
        ],
    );
    config.total_num_pages = 4;
    config.tenant_id = "span-test".to_owned();
    let conn = rt.get().block_on(async {
        let rpc = RealRpc::new(connect_rpc_client(&endpoint).await.unwrap());
        let mut conn = Connector::new_with(config, rpc, DkvAgent::Shared(FabricAgent::new(fabric)));
        conn.handshake().await.unwrap();
        Arc::new(AsyncMutex::new(conn))
    });
    let tier = LeafTier::new(
        ConnectorStore {
            replicas: vec![Mutex::new(GroupConnectors::with_connector(Arc::clone(
                &conn,
            )))],
            group_of_leaf: vec![Some(0)],
            rung_saves: engine_kv::RungSaves::None,
            rt: Arc::clone(&rt),
            cancel: CancellationToken::new(),
            teardown: Teardown::Detach,
            past_deadline: Arc::default(),
            mirrors: Vec::new(),
            copier: None,
            mirror_counters: Arc::default(),
            deferred: DeferredReplicas::default(),
        },
        vec![true],
    );
    let item = SaveItem {
        id: SaveId(1),
        leaf: LeafId(0),
        key: PageKey::from(1),
        page_index: 0,
        src: LittleId(0),
        parent: None,
        writeback: false,
        placement_key: 0,
    };

    tier.start_save(0, &item);
    tier.flush_saves(0);
    let mut completions = Vec::new();
    let settled = within(Duration::from_secs(5), || {
        completions.extend(tier.poll());
        !completions.is_empty()
    });

    assert!(settled, "the refused save never completed");
    assert!(
        matches!(completions.as_slice(), [TierCompletion::Save { id, ok: false, .. }]
            if *id == SaveId(1)),
        "{completions:?}"
    );
    let (healthy, metrics) = rt.get().block_on(async {
        let conn = conn.lock().await;
        (conn.is_healthy(), conn.metrics())
    });
    assert!(healthy, "a refused save leaves the connector serving");
    assert_eq!(metrics.offload_refused_device_span, 1);
    mock.abort();
}

/// One mock co-located dKV per leaf, each behind its own connector, and a
/// store with one group per leaf. A mock answers one query at a time, so only
/// leaves on separate mocks can show that a round asks them together.
struct Leaves {
    store: ConnectorStore,
    agents: Vec<testing::FakeAgents>,
    _mocks: Mocks,
}

/// Mock dKVs, stopped on drop.
struct Mocks(Vec<tokio::task::JoinHandle<()>>);

impl Drop for Mocks {
    fn drop(&mut self) {
        for mock in &self.0 {
            mock.abort();
        }
    }
}

impl Leaves {
    fn new(holdings: &[Holdings], budget: Duration) -> Self {
        let rt = Arc::new(Rt(Some(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
                .unwrap(),
        )));
        let mut conns = Vec::new();
        let mut agents = Vec::new();
        let mut mocks = Vec::new();
        for (owner_group_id, held) in (1..).zip(holdings) {
            let (mock, port) =
                rt.get()
                    .block_on(serve_holding("store", "first", true, held.clone()));
            let endpoint = loopback(port);
            let (fabric, fake) = testing::fabric(&[0], Topology::PerDevice, Some("UCX")).unwrap();
            let mut config = ConnectorConfig::new(
                endpoint.clone(),
                vec![ShardBuffers {
                    device_id: 0,
                    units: vec![BufferUnit::from_address(0x1000, 16384)],
                }],
            );
            config.total_num_pages = 4;
            config.tenant_id = "leaves-test".to_owned();
            config.owner_group_id = owner_group_id;
            conns.push(rt.get().block_on(async {
                let rpc = RealRpc::new(connect_rpc_client(&endpoint).await.unwrap());
                let mut conn =
                    Connector::new_with(config, rpc, DkvAgent::Shared(FabricAgent::new(fabric)));
                conn.handshake().await.unwrap();
                Arc::new(AsyncMutex::new(conn))
            }));
            agents.push(fake);
            mocks.push(mock);
        }
        let leaves = conns.len();
        let groups = GroupConnectors::with_connectors(conns).with_load_timeout(budget);
        Self {
            store: ConnectorStore {
                replicas: vec![Mutex::new(groups)],
                group_of_leaf: (0..leaves).map(Some).collect(),
                rung_saves: engine_kv::RungSaves::None,
                mirrors: Vec::new(),
                copier: None,
                mirror_counters: Arc::default(),
                deferred: DeferredReplicas::default(),
                rt,
                cancel: CancellationToken::new(),
                teardown: Teardown::Detach,
                past_deadline: Arc::default(),
            },
            agents,
            _mocks: Mocks(mocks),
        }
    }
}

/// How long each mock holds a query in the concurrency tests. Two leaves asked
/// one after the other take at least twice this. Under the connector's 250 ms
/// presence bound, so a presence query held this long still answers.
const LEAF_DELAY: Duration = Duration::from_millis(150);

/// A request's lookup asks every leaf at once, so it costs one leaf's presence
/// query rather than the sum of them, and each leaf keeps its own answer.
#[test]
fn a_lookup_asks_every_leaf_at_once() {
    let held = Holdings {
        presence: true,
        presence_delay: LEAF_DELAY,
        ..Holdings::default()
    };
    let leaves = Leaves::new(&[held.clone(), held.clone()], GENEROUS_BUDGET);

    let started = Instant::now();
    let masks = leaves.store.lookup_leaves(
        0,
        &[
            LeafLookup {
                leaf: LeafId(0),
                hashes: &[2, 3],
                page_indices: &[0, 1],
            },
            LeafLookup {
                leaf: LeafId(1),
                hashes: &[4],
                page_indices: &[0],
            },
        ],
        None,
    );
    let took = started.elapsed();

    assert_eq!(masks, vec![Some(vec![true, true]), Some(vec![true])]);
    assert!(
        took < LEAF_DELAY * 2,
        "the leaves were asked one after the other: {took:?}"
    );
    let breaker = leaves.store.replicas[0].lock().unwrap().breaker_counters();
    assert_eq!(breaker.load_timed_out.load(Ordering::Relaxed), 0);
}

/// A leaf whose presence query outlasts the round's budget misses, and its
/// sibling that answered in time keeps its mask. The round still counts the
/// silent leaf.
#[test]
fn a_silent_leaf_leaves_its_siblings_answer_standing() {
    let slow = Holdings {
        presence: true,
        presence_delay: Duration::from_millis(400),
        ..Holdings::default()
    };
    let quick = Holdings {
        presence: true,
        ..Holdings::default()
    };
    let leaves = Leaves::new(&[slow, quick], Duration::from_millis(100));

    let masks = leaves.store.lookup_leaves(
        0,
        &[
            LeafLookup {
                leaf: LeafId(0),
                hashes: &[2],
                page_indices: &[0],
            },
            LeafLookup {
                leaf: LeafId(1),
                hashes: &[2],
                page_indices: &[0],
            },
        ],
        None,
    );

    assert_eq!(masks, vec![None, Some(vec![true])]);
    let breaker = leaves.store.replicas[0].lock().unwrap().breaker_counters();
    assert_eq!(breaker.load_timed_out.load(Ordering::Relaxed), 1);
}

/// Two leaves' shares of one request's load.
const TWO_LEAF_LOAD: [LeafPost<'static>; 2] = [
    LeafPost {
        leaf: LeafId(0),
        hashes: &[2, 3],
        page_indices: &[0, 1],
        dst: &[0, 1],
    },
    LeafPost {
        leaf: LeafId(1),
        hashes: &[2],
        page_indices: &[0],
        dst: &[2],
    },
];

struct MirrorCopy {
    device: usize,
    copies: Vec<ArenaCopy>,
    state: Arc<Mutex<FenceState>>,
}

struct MirrorCopier(Arc<Mutex<Vec<MirrorCopy>>>);

struct MirrorFence(Arc<Mutex<FenceState>>);

impl DeviceFence for MirrorFence {
    fn poll(&mut self) -> FenceState {
        *self.0.lock().unwrap()
    }
}

impl PeerCopyEngine for MirrorCopier {
    fn submit(&mut self, device: usize, copies: &[ArenaCopy]) -> Box<dyn DeviceFence> {
        let state = Arc::new(Mutex::new(FenceState::Pending));
        self.0.lock().unwrap().push(MirrorCopy {
            device,
            copies: copies.to_vec(),
            state: Arc::clone(&state),
        });
        Box::new(MirrorFence(state))
    }

    fn submit_to_host(&mut self, _: usize, _: &[engine_core::HostCopy]) -> Box<dyn DeviceFence> {
        unreachable!("dKV mirrors copy device to device")
    }
}

fn mirrored_store(store: ConnectorStore, copies: &Arc<Mutex<Vec<MirrorCopy>>>) -> ConnectorStore {
    store
        .with_mirrors(
            vec![vec![DkvGroupMirrors {
                page_bytes: 4096,
                units: (1..=2)
                    .map(|device_index| crate::DkvMirrorUnit {
                        device_index,
                        src_device: 0,
                        offset: 0x1000,
                    })
                    .collect(),
            }]],
            Box::new(MirrorCopier(Arc::clone(copies))),
        )
        .unwrap()
}

#[test]
fn a_deferred_load_waits_for_h2d_and_every_mirror_fence() {
    let Leaves {
        store,
        agents,
        _mocks,
    } = Leaves::new(&[Holdings::default()], GENEROUS_BUDGET);
    let copies = Arc::new(Mutex::new(Vec::new()));
    let store = mirrored_store(store, &copies);
    let mut load = store
        .post_load_leaves(0, &TWO_LEAF_LOAD[..1], None)
        .remove(0)
        .unwrap_or_else(|failure| panic!("{}", failure.reason));
    assert!(within(Duration::from_secs(5), || agents[0]
        .events()
        .iter()
        .any(|event| matches!(event, testing::FakeEvent::Post { .. }))));
    assert_eq!(load.poll(), HandleState::Pending);
    assert!(copies.lock().unwrap().is_empty(), "H2D has not landed");

    agents[0].settle(TransferStatus::Completed);
    assert!(within(Duration::from_secs(5), || {
        assert_eq!(load.poll(), HandleState::Pending);
        copies.lock().unwrap().len() == 2
    }));
    {
        let copies = copies.lock().unwrap();
        for (i, copy) in copies.iter().enumerate() {
            assert_eq!(copy.device, i + 1);
            assert_eq!(
                copy.copies,
                vec![ArenaCopy {
                    dst_offset: 0x1000,
                    src_device: 0,
                    src_offset: 0x1000,
                    len: 8192
                },]
            );
        }
        *copies[0].state.lock().unwrap() = FenceState::Done;
    }
    assert_eq!(
        load.poll(),
        HandleState::Pending,
        "the other mirror still writes"
    );
    *copies.lock().unwrap()[1].state.lock().unwrap() = FenceState::Done;
    assert_eq!(load.poll(), HandleState::Landed);
    assert_eq!(copies.lock().unwrap().len(), 2, "copies submit only once");
}

#[test]
fn a_short_or_failed_deferred_load_never_copies_to_mirrors() {
    for (missing, transfer, expected, posted) in [
        (
            vec![3],
            TransferStatus::Completed,
            HandleState::Landed,
            Some(1),
        ),
        (
            vec![2, 3],
            TransferStatus::Completed,
            HandleState::Failed,
            Some(0),
        ),
        (vec![], TransferStatus::Failed, HandleState::Failed, None),
    ] {
        let Leaves {
            store,
            agents,
            _mocks,
        } = Leaves::new(
            &[Holdings {
                g2_only: missing,
                ..Holdings::default()
            }],
            GENEROUS_BUDGET,
        );
        let copies = Arc::new(Mutex::new(Vec::new()));
        let store = mirrored_store(store, &copies);
        let mut load = store
            .post_load_leaves(0, &TWO_LEAF_LOAD[..1], None)
            .remove(0)
            .unwrap_or_else(|failure| panic!("{}", failure.reason));
        assert!(within(Duration::from_secs(5), || {
            agents[0].settle(transfer);
            load.poll() == expected
        }));
        assert_eq!(load.posted(), posted);
        assert!(copies.lock().unwrap().is_empty());
        assert_eq!(store.mirror_counters.batches.load(Ordering::Relaxed), 0);
    }
}

/// Polls `handles`, settling whatever the mocks' transports have posted, until
/// none is pending, and returns their states and how long that took.
fn drive(
    agents: &[testing::FakeAgents],
    handles: &mut [Box<dyn StoreHandle>],
) -> (Vec<HandleState>, Duration) {
    let started = Instant::now();
    let mut states = Vec::new();
    let settled = within(Duration::from_secs(5), || {
        for fake in agents {
            fake.settle(TransferStatus::Completed);
        }
        states = handles.iter_mut().map(|h| h.poll()).collect();
        !states.contains(&HandleState::Pending)
    });
    assert!(settled, "the load never left pending: {states:?}");
    (states, started.elapsed())
}

/// A request's load returns before dKV has answered its leases: the leases and
/// posts run on the round's own task, so the engine thread never waits on them.
#[test]
fn a_load_returns_before_its_leases_answer() {
    let held = Holdings {
        presence: true,
        read_delay: Duration::from_millis(300),
        ..Holdings::default()
    };
    let leaves = Leaves::new(&[held.clone(), held], GENEROUS_BUDGET);

    let started = Instant::now();
    let posted = leaves.store.post_load_leaves(0, &TWO_LEAF_LOAD, None);
    let took = started.elapsed();
    let mut handles: Vec<Box<dyn StoreHandle>> = posted
        .into_iter()
        .map(|p| p.unwrap_or_else(|f| panic!("a leaf was refused: {}", f.reason)))
        .collect();

    assert!(
        took < Duration::from_millis(100),
        "the post waited {took:?} on its leases"
    );
    assert!(
        handles.iter_mut().all(|h| h.poll() == HandleState::Pending),
        "a load whose lease has not answered is pending"
    );
    let (states, _) = drive(&leaves.agents, &mut handles);
    assert_eq!(states, vec![HandleState::Landed; 2]);
    assert!(handles.iter().all(|h| h.posted().is_none()), "posted whole");
}

/// The round takes every leaf's lease at once, so a request's load lands
/// after one leaf's lease rather than the sum of them.
#[test]
fn a_load_leases_every_leaf_at_once() {
    let held = Holdings {
        presence: true,
        read_delay: LEAF_DELAY,
        ..Holdings::default()
    };
    let leaves = Leaves::new(&[held.clone(), held], GENEROUS_BUDGET);

    let mut handles: Vec<Box<dyn StoreHandle>> = leaves
        .store
        .post_load_leaves(0, &TWO_LEAF_LOAD, None)
        .into_iter()
        .map(|p| p.unwrap_or_else(|f| panic!("a leaf was refused: {}", f.reason)))
        .collect();
    let (states, took) = drive(&leaves.agents, &mut handles);

    assert_eq!(states, vec![HandleState::Landed; 2]);
    assert!(
        took < LEAF_DELAY * 2,
        "the leaves were leased one after the other: {took:?}"
    );
}

#[test]
fn a_silent_lease_leaves_its_siblings_load_pending_until_terminal() {
    for silent in [0_usize, 1] {
        let slow = Holdings {
            presence: true,
            read_delay: Duration::from_millis(800),
            ..Holdings::default()
        };
        let quick = Holdings {
            presence: true,
            ..Holdings::default()
        };
        let mut holdings = [quick.clone(), quick];
        holdings[silent] = slow.clone();
        let Leaves {
            store,
            agents,
            _mocks,
        } = Leaves::new(&holdings, Duration::from_millis(200));
        {
            let groups = store.replicas[0].lock().unwrap();
            spawn_orphan_drainer(store.rt.get(), &groups, &store.cancel);
        }
        let tier = LeafTier::new(store, vec![true, true]);
        let items = [(0_u16, 1_u64, 0_u32), (1, 2, 1), (1, 3, 2)]
            .into_iter()
            .map(|(leaf, hash, page)| LoadItem {
                leaf: LeafId(leaf),
                key: PageKey::from(hash),
                page_index: page,
                dst: LittleId(page),
            })
            .collect();
        tier.start_load(
            0,
            &LoadPlan {
                id: LoadId(8),
                req: ReqId(1),
                items,
            },
            None,
        );

        assert!(
            within(Duration::from_secs(5), || {
                agents[1 - silent]
                    .events()
                    .iter()
                    .any(|event| matches!(event, testing::FakeEvent::Post { .. }))
            }),
            "the healthy leaf's deferred load must post"
        );
        for (leaf, fake) in agents.iter().enumerate() {
            let posted = fake
                .events()
                .iter()
                .any(|event| matches!(event, testing::FakeEvent::Post { .. }));
            assert_eq!(posted, leaf != silent, "leaf {leaf}, silent {silent}");
        }
        assert_eq!(tier.in_flight(), (1, 0));
        assert!(
            tier.poll().is_empty(),
            "the healthy load still writes its pages"
        );
        assert!(
            within(Duration::from_secs(5), || slow.saw("release_blocks")),
            "the late unused lease must be released while its sibling is pending"
        );
        assert!(tier.poll().is_empty());
        assert_eq!(tier.in_flight(), (1, 0));

        agents[1 - silent].settle(TransferStatus::Completed);
        let mut done = Vec::new();
        assert!(within(Duration::from_secs(5), || {
            done.extend(tier.poll());
            !done.is_empty()
        }));
        let landed = if silent == 0 {
            vec![(LeafId(0), 0), (LeafId(1), 2)]
        } else {
            vec![(LeafId(0), 1), (LeafId(1), 0)]
        };
        assert_eq!(
            done,
            vec![TierCompletion::Load {
                replica: 0,
                id: LoadId(8),
                ok: false,
                landed,
                remote: Vec::new(),
            }]
        );
        assert_eq!(tier.in_flight(), (0, 0));
        assert!(tier.poll().is_empty());
    }
}

/// A lookup does not wait behind a load in flight: the round holds the
/// replica's lock only to start, so its leases and posts never hold up a
/// lookup on another leaf. (Each mock answers one query at a time, so the
/// lookup asks a leaf whose dKV is not busy with a lease.)
#[test]
fn a_lookup_does_not_wait_behind_a_load_in_flight() {
    let held = Holdings {
        presence: true,
        read_delay: Duration::from_millis(400),
        ..Holdings::default()
    };
    let leaves = Leaves::new(&[held.clone(), held.clone(), held], GENEROUS_BUDGET);

    let mut handles: Vec<Box<dyn StoreHandle>> = leaves
        .store
        .post_load_leaves(0, &TWO_LEAF_LOAD, None)
        .into_iter()
        .map(|p| p.unwrap_or_else(|f| panic!("a leaf was refused: {}", f.reason)))
        .collect();
    let started = Instant::now();
    let masks = leaves.store.lookup_leaves(
        0,
        &[LeafLookup {
            leaf: LeafId(2),
            hashes: &[5],
            page_indices: &[0],
        }],
        None,
    );
    let took = started.elapsed();

    assert_eq!(masks, vec![Some(vec![true])]);
    assert!(
        took < Duration::from_millis(200),
        "the lookup waited {took:?} behind the load's leases"
    );
    drive(&leaves.agents, &mut handles);
}

/// A load's lease runs without the connector lock, so a tier lookup, a save or
/// the heartbeat on the same leaf never queues behind its read.
#[test]
fn a_lease_runs_without_the_connector_lock() {
    let held = Holdings {
        presence: true,
        read_delay: Duration::from_millis(300),
        ..Holdings::default()
    };
    let leaves = Leaves::new(std::slice::from_ref(&held), GENEROUS_BUDGET);
    let connector = watch_connectors(&leaves.store)[0]
        .upgrade()
        .expect("the store holds its connector");

    let mut handles: Vec<Box<dyn StoreHandle>> = leaves
        .store
        .post_load_leaves(0, &TWO_LEAF_LOAD[..1], None)
        .into_iter()
        .map(|p| p.unwrap_or_else(|f| panic!("the leaf was refused: {}", f.reason)))
        .collect();
    assert!(
        within(Duration::from_secs(5), || held.saw("read_blocks")),
        "the lease was never sent"
    );
    assert!(
        connector.try_lock().is_ok(),
        "the connector lock is held across the lease's read"
    );
    drop(connector);
    let (states, _) = drive(&leaves.agents, &mut handles);
    assert_eq!(states, vec![HandleState::Landed]);
}

/// A lease that outlasts the round's budget leaves its leaf unposted: the
/// handle fails once the round gives up, and the round still counts the
/// timeout against the breaker from its own task.
#[test]
fn a_load_round_past_its_budget_posts_nothing_and_is_counted() {
    let held = Holdings {
        presence: true,
        read_delay: Duration::from_millis(400),
        ..Holdings::default()
    };
    let leaves = Leaves::new(&[held], Duration::from_millis(100));

    let mut handles: Vec<Box<dyn StoreHandle>> = leaves
        .store
        .post_load_leaves(0, &TWO_LEAF_LOAD[..1], None)
        .into_iter()
        .map(|p| p.unwrap_or_else(|f| panic!("the leaf was refused: {}", f.reason)))
        .collect();
    let (states, _) = drive(&leaves.agents, &mut handles);

    assert_eq!(states, vec![HandleState::Failed]);
    let breaker = leaves.store.replicas[0].lock().unwrap().breaker_counters();
    assert_eq!(breaker.load_timed_out.load(Ordering::Relaxed), 1);
}

/// A leaf that posts short does not hold its siblings back: each posts its
/// whole share, and once everything is terminal the load reports what each
/// leaf landed, for the pool to keep the joint depth. A leaf with no connector
/// is refused without a handle, and the others still post.
#[test]
fn a_short_leaf_leaves_its_siblings_posted_whole() {
    use engine_kv::pool::{LoadId, LoadPlan, ReqId, tier::LoadItem};

    let short = Holdings {
        presence: true,
        g2_only: vec![3],
        ..Holdings::default()
    };
    let whole = Holdings {
        presence: true,
        ..Holdings::default()
    };
    let Leaves {
        store,
        agents,
        _mocks,
    } = Leaves::new(&[short, whole], GENEROUS_BUDGET);
    let tier = LeafTier::new(store, vec![true, true]);
    let items = [
        (0, 1, 0),
        (0, 2, 1),
        (0, 3, 2),
        (1, 1, 0),
        (1, 2, 1),
        (1, 3, 2),
    ]
    .into_iter()
    .map(|(leaf, hash, page): (u16, u64, u32)| LoadItem {
        leaf: LeafId(leaf),
        key: PageKey::from(hash),
        page_index: page,
        dst: LittleId(page),
    })
    .collect();

    tier.start_load(
        0,
        &LoadPlan {
            id: LoadId(7),
            req: ReqId(1),
            items,
        },
        None,
    );
    // the leaves post on the round's own task, so settle what each has posted
    // until the load reaches terminal
    let mut done = Vec::new();
    assert!(
        within(Duration::from_secs(5), || {
            for fake in &agents {
                fake.settle(TransferStatus::Completed);
            }
            done.extend(tier.poll());
            !done.is_empty()
        }),
        "the load reached terminal"
    );
    assert_eq!(
        done,
        vec![TierCompletion::Load {
            replica: 0,
            id: LoadId(7),
            ok: false,
            landed: vec![(LeafId(0), 2), (LeafId(1), 3)],
            remote: Vec::new(),
        }],
        "leaf 1 posted past leaf 0's short run, and the pool keeps the joint depth"
    );
}
