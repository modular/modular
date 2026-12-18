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
//! Bring-up of a pipeline replica that spans several hosts.
//!
//! Node 0, the leader, runs stage 0 and the coordinator. Every other node, a
//! follower, runs a contiguous run of later stages, each on its own group of
//! the node's GPUs, after the stages of every lower rank. Each follower keeps
//! one TCP connection to the leader for the life of the replica, carrying
//! newline-delimited JSON:
//!
//! 1. The follower joins with its rank, the node count, the pipeline
//!    artifact's digest and its stage count.
//! 2. Once every follower has joined, the leader sends each its first stage
//!    and the stage bootstrap all stages share.
//! 3. Each follower forwards its stages' KV plan proposals; the leader sends
//!    back the agreed plan.
//! 4. Each follower forwards its stages' worker endpoints and each stage's
//!    device UUIDs.
//!    The coordinator then dials those workers over gRPC, as it dials local
//!    ones.
//! 5. The leader ends the replica with `Shutdown` once the coordinator has
//!    drained every worker.
//!
//! Both ends send a heartbeat while idle. A connection that closes, or stays
//! silent past [`Liveness::lost_after`], fails the replica on both ends: a
//! follower stops its stages and the leader stops serving. The bootstrap,
//! proposal and plan stay opaque JSON here; their types belong to the engine.

use std::{
    net::{IpAddr, SocketAddr},
    ops::Range,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::{
    io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{
        TcpListener, TcpStream,
        tcp::{OwnedReadHalf, OwnedWriteHalf},
    },
    sync::mpsc,
    task::{JoinHandle, JoinSet},
};

/// The rendezvous wire version. A follower that speaks another one is refused
/// at its join.
pub const RENDEZVOUS_PROTOCOL: u32 = 3;

/// A bootstrap carries one NCCL ID per stage boundary, so it stays small; the
/// bound only stops a peer that never sends a newline.
const MAX_MESSAGE_BYTES: u64 = 16 << 20;

/// How long a follower waits between attempts to reach a leader that is not
/// listening yet, and the bound on one attempt.
const CONNECT_RETRY: Duration = Duration::from_millis(500);
const CONNECT_ATTEMPT: Duration = Duration::from_secs(5);

/// The bound on flushing a last message (`Failed`, `Shutdown`) before the
/// connection closes.
const FLUSH_WITHIN: Duration = Duration::from_secs(2);

/// How often each end proves it is alive, and how long a silent peer counts as
/// alive. A blocked native call does not stop either: the supervisors that
/// hold the connections run no model code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Liveness {
    pub heartbeat: Duration,
    pub lost_after: Duration,
}

impl Default for Liveness {
    fn default() -> Self {
        Self {
            heartbeat: Duration::from_secs(2),
            lost_after: Duration::from_secs(30),
        }
    }
}

/// What a node declares when it joins, and what the leader checks it against.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeInfo {
    pub node_rank: u32,
    pub num_nodes: u32,
    /// The hex identity digest of the pipeline artifact the node loaded: every
    /// node serves the same artifact, wherever its copy lives.
    pub artifact_digest: String,
    /// Stages the node runs: one per group of local GPUs a stage runs on.
    pub stages: u32,
}

// Externally tagged: the workspace turns on `serde_json/arbitrary_precision`,
// and with it an internally tagged enum cannot read a typed float field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Message {
    /// The node rides as JSON the leader reads only once the protocol is its
    /// own, so a follower of another protocol learns why it is refused
    /// whatever shape its node has.
    Join {
        protocol: u32,
        node: Value,
    },
    Assign {
        first_stage: u32,
        bootstrap: Value,
    },
    Capacity {
        stage: u32,
        proposal: Value,
    },
    Agreed {
        plan: Value,
    },
    Ready {
        stage: u32,
        endpoint: String,
        device_uuids: Vec<String>,
    },
    Failed {
        reason: String,
    },
    Heartbeat,
    Shutdown,
}

/// Each node's stages in rank order, given each node's stage count: node `r`
/// runs the stages after every lower rank's.
///
/// # Errors
/// A node with no stage, or counts that do not add up to `num_stages`.
pub fn assign_stages(
    stages_per_node: &[u32],
    num_stages: usize,
) -> Result<Vec<Range<usize>>, String> {
    let mut ranges = Vec::with_capacity(stages_per_node.len());
    let mut start = 0;
    for (rank, &stages) in stages_per_node.iter().enumerate() {
        if stages == 0 {
            return Err(format!("node {rank} runs no stage"));
        }
        let end = start + stages as usize;
        ranges.push(start..end);
        start = end;
    }
    if start != num_stages {
        return Err(format!(
            "the nodes run {stages_per_node:?} stages, {start} in all, but the pipeline has \
             {num_stages}: give each node a stage's GPUs for every stage it runs"
        ));
    }
    Ok(ranges)
}

/// The node a join declares, read only under the leader's protocol.
///
/// # Errors
/// Another protocol, or a node that does not read.
fn joined_node(protocol: u32, node: Value) -> Result<NodeInfo, String> {
    if protocol != RENDEZVOUS_PROTOCOL {
        return Err(format!(
            "rendezvous protocol {protocol}; the leader speaks {RENDEZVOUS_PROTOCOL}"
        ));
    }
    serde_json::from_value(node).map_err(|e| format!("an unreadable node: {e}"))
}

/// Why the leader refuses `node`, if it does: another replica shape or
/// artifact, a rank out of range or already taken.
fn join_refusal(leader: &NodeInfo, node: &NodeInfo, taken: &[bool]) -> Option<String> {
    if node.num_nodes != leader.num_nodes {
        return Some(format!(
            "{} nodes declared; the leader serves {}",
            node.num_nodes, leader.num_nodes
        ));
    }
    if node.node_rank == 0 || node.node_rank >= leader.num_nodes {
        return Some(format!(
            "rank {} is not a follower rank of {} nodes",
            node.node_rank, leader.num_nodes
        ));
    }
    if node.artifact_digest != leader.artifact_digest {
        return Some(format!(
            "artifact {} differs from the leader's {}",
            node.artifact_digest, leader.artifact_digest
        ));
    }
    if node.stages == 0 {
        return Some("the node runs no stage".into());
    }
    if taken[node.node_rank as usize] {
        return Some(format!("rank {} joined twice", node.node_rank));
    }
    None
}

async fn write_message(writer: &mut OwnedWriteHalf, message: &Message) -> std::io::Result<()> {
    let mut line = serde_json::to_vec(message).map_err(std::io::Error::other)?;
    line.push(b'\n');
    writer.write_all(&line).await
}

/// Tells a joining follower at `peer` why it is refused, and returns the
/// leader's error.
async fn refuse(write: &mut OwnedWriteHalf, peer: SocketAddr, reason: String) -> String {
    let refusal = Message::Failed {
        reason: reason.clone(),
    };
    let _ = tokio::time::timeout(FLUSH_WITHIN, write_message(write, &refusal)).await;
    format!("pipeline node at {peer} refused: {reason}")
}

/// The next message, `None` at a clean close.
async fn read_message<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    within: Duration,
) -> Result<Option<Message>, String> {
    let mut line = String::new();
    let read = tokio::time::timeout(
        within,
        (&mut *reader).take(MAX_MESSAGE_BYTES).read_line(&mut line),
    )
    .await
    .map_err(|_| format!("silent for {within:?}"))?
    .map_err(|e| e.to_string())?;
    if read == 0 {
        return Ok(None);
    }
    if !line.ends_with('\n') {
        return Err("a message ended early or past the size bound".into());
    }
    serde_json::from_str(&line)
        .map(Some)
        .map_err(|e| format!("unreadable message: {e}"))
}

/// Sends queued messages, and a heartbeat whenever `heartbeat` passes with
/// nothing to send. A `Failed` or `Shutdown` is the last message: the write
/// half closes after it, as it does when every sender is dropped.
fn spawn_writer(
    mut writer: OwnedWriteHalf,
    mut outbox: mpsc::Receiver<Message>,
    heartbeat: Duration,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            let message = match tokio::time::timeout(heartbeat, outbox.recv()).await {
                Ok(Some(message)) => message,
                Ok(None) => break,
                Err(_) => Message::Heartbeat,
            };
            let last = matches!(message, Message::Failed { .. } | Message::Shutdown);
            if write_message(&mut writer, &message).await.is_err() || last {
                break;
            }
        }
        let _ = writer.shutdown().await;
    })
}

/// What the leader hears from its followers once they have their stages.
#[derive(Debug, Clone, PartialEq)]
pub enum FollowerEvent {
    Capacity {
        stage: usize,
        proposal: Value,
    },
    Ready {
        stage: usize,
        endpoint: String,
        device_uuids: Vec<String>,
    },
    /// The follower reported a failure, closed its connection, fell silent or
    /// broke the protocol. The replica cannot continue.
    Lost {
        node_rank: u32,
        reason: String,
    },
}

struct Follower {
    info: NodeInfo,
    reader: Option<BufReader<OwnedReadHalf>>,
    outbox: mpsc::Sender<Message>,
    tasks: Vec<JoinHandle<()>>,
}

impl Follower {
    /// Whether the connection of a follower that has no stages yet has ended.
    /// Such a follower sends nothing between its `Join` and the `Assign`, so
    /// the read takes no byte of a live one: only the end of the stream or a
    /// reset reads as gone.
    fn closed(&self) -> bool {
        let mut byte = [0; 1];
        self.reader
            .as_ref()
            .is_some_and(|reader| match reader.get_ref().try_read(&mut byte) {
                Ok(read) => read == 0,
                Err(error) => error.kind() != std::io::ErrorKind::WouldBlock,
            })
    }
}

/// The leader's side of every follower connection.
pub struct Followers {
    leader: NodeInfo,
    liveness: Liveness,
    /// Rank order: entry `i` is node `i + 1`.
    nodes: Vec<Follower>,
    events_tx: mpsc::Sender<FollowerEvent>,
    events: mpsc::Receiver<FollowerEvent>,
}

impl Followers {
    /// Accepts the followers of a `leader.num_nodes`-node replica on
    /// `listener` until every rank past 0 has joined. A connection that sends
    /// no join within `liveness.lost_after`, or does not speak the protocol,
    /// is dropped; a follower whose join disagrees with the leader is refused
    /// and fails the bring-up. A follower that restarts before every rank has
    /// joined takes its rank again.
    ///
    /// # Errors
    /// A refused join, or followers still missing at `deadline`.
    pub async fn accept(
        listener: TcpListener,
        leader: NodeInfo,
        deadline: Instant,
        liveness: Liveness,
    ) -> Result<Self, String> {
        let num_nodes = leader.num_nodes as usize;
        if num_nodes < 2 || leader.node_rank != 0 {
            return Err("a leader is rank 0 of two or more nodes".into());
        }
        let mut slots: Vec<Option<Follower>> = (1..num_nodes).map(|_| None).collect();
        let mut taken = vec![false; num_nodes];
        taken[0] = true;
        // Each connection's join is read on its own task, so one that never
        // sends a join holds up no follower behind it.
        let mut joining = JoinSet::new();
        let expired = tokio::time::sleep_until(tokio::time::Instant::from_std(deadline));
        tokio::pin!(expired);
        while taken.contains(&false) {
            let (peer, reader, mut write, protocol, node) = tokio::select! {
                () = &mut expired => {
                    let missing: Vec<usize> = (1..num_nodes).filter(|&r| !taken[r]).collect();
                    return Err(format!(
                        "pipeline nodes {missing:?} did not join before the startup deadline"
                    ));
                }
                accepted = listener.accept() => {
                    let (stream, peer) = accepted.map_err(|e| e.to_string())?;
                    let _ = stream.set_nodelay(true);
                    let within = liveness.lost_after;
                    joining.spawn(async move {
                        let (read, write) = stream.into_split();
                        let mut reader = BufReader::new(read);
                        let join = read_message(&mut reader, within).await;
                        (peer, reader, write, join)
                    });
                    continue;
                }
                Some(joined) = joining.join_next() => {
                    let Ok((peer, reader, write, Ok(Some(Message::Join { protocol, node })))) =
                        joined
                    else {
                        continue;
                    };
                    (peer, reader, write, protocol, node)
                }
            };
            let node = match joined_node(protocol, node) {
                Ok(node) => node,
                Err(reason) => return Err(refuse(&mut write, peer, reason).await),
            };
            // A follower restarted during bring-up joins again with its rank.
            // Its old connection has closed by then, which frees the rank.
            if let Some(index) = (node.node_rank as usize).checked_sub(1)
                && slots
                    .get(index)
                    .and_then(Option::as_ref)
                    .is_some_and(Follower::closed)
            {
                slots[index] = None;
                taken[index + 1] = false;
            }
            if let Some(reason) = join_refusal(&leader, &node, &taken) {
                return Err(refuse(&mut write, peer, reason).await);
            }
            let rank = node.node_rank as usize;
            taken[rank] = true;
            let (outbox, queued) = mpsc::channel(16);
            slots[rank - 1] = Some(Follower {
                info: node,
                reader: Some(reader),
                outbox,
                tasks: vec![spawn_writer(write, queued, liveness.heartbeat)],
            });
        }
        let (events_tx, events) = mpsc::channel(64);
        Ok(Self {
            leader,
            liveness,
            nodes: slots
                .into_iter()
                .map(|slot| slot.expect("joined"))
                .collect(),
            events_tx,
            events,
        })
    }

    /// Stages per node in rank order, the leader's first.
    #[must_use]
    pub fn stages_per_node(&self) -> Vec<u32> {
        std::iter::once(self.leader.stages)
            .chain(self.nodes.iter().map(|node| node.info.stages))
            .collect()
    }

    /// Sends each follower its first stage of `ranges` (indexed by rank, as
    /// [`assign_stages`] returns them) and the `bootstrap` its stages share,
    /// and starts reading what it sends back.
    ///
    /// # Errors
    /// `ranges` that do not cover every node, or a follower already gone.
    pub async fn assign(
        &mut self,
        ranges: &[Range<usize>],
        bootstrap: &Value,
    ) -> Result<(), String> {
        if ranges.len() != self.nodes.len() + 1 {
            return Err("one stage range per node".into());
        }
        for (node, range) in self.nodes.iter_mut().zip(&ranges[1..]) {
            let rank = node.info.node_rank;
            let first_stage = u32::try_from(range.start).map_err(|e| e.to_string())?;
            node.outbox
                .send(Message::Assign {
                    first_stage,
                    bootstrap: bootstrap.clone(),
                })
                .await
                .map_err(|_| format!("pipeline node {rank} is gone"))?;
            let reader = node.reader.take().ok_or("stages assigned twice")?;
            node.tasks.push(tokio::spawn(read_follower(
                reader,
                rank,
                range.clone(),
                self.liveness.lost_after,
                self.events_tx.clone(),
            )));
        }
        Ok(())
    }

    /// Sends every follower the agreed KV plan.
    ///
    /// # Errors
    /// A follower already gone.
    pub async fn agreed(&self, plan: &Value) -> Result<(), String> {
        for node in &self.nodes {
            node.outbox
                .send(Message::Agreed { plan: plan.clone() })
                .await
                .map_err(|_| format!("pipeline node {} is gone", node.info.node_rank))?;
        }
        Ok(())
    }

    /// Tells every follower why the replica cannot start, such as nodes whose
    /// GPUs do not add up to the pipeline's stages, and closes the connections.
    pub async fn refuse(self, reason: &str) {
        let deadline = Instant::now() + FLUSH_WITHIN;
        for node in &self.nodes {
            let refusal = Message::Failed {
                reason: reason.to_string(),
            };
            let remaining = deadline.saturating_duration_since(Instant::now());
            let _ = tokio::time::timeout(remaining, node.outbox.send(refusal)).await;
        }
        for mut node in self.nodes {
            for task in std::mem::take(&mut node.tasks) {
                let remaining = deadline.saturating_duration_since(Instant::now());
                let _ = tokio::time::timeout(remaining, task).await;
            }
        }
    }

    /// The next event, without waiting.
    pub fn try_event(&mut self) -> Option<FollowerEvent> {
        self.events.try_recv().ok()
    }

    /// The next event.
    pub async fn event(&mut self) -> Option<FollowerEvent> {
        self.events.recv().await
    }

    /// Ends the replica on every follower, then waits up to `within` for each
    /// to close its connection, which it does once its stages are stopped.
    pub async fn shutdown(self, within: Duration) {
        let Self { nodes, events, .. } = self;
        // A follower's close reads as a loss; nobody listens for it now.
        drop(events);
        let deadline = Instant::now() + within;
        for node in &nodes {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let _ = tokio::time::timeout(remaining, node.outbox.send(Message::Shutdown)).await;
        }
        for mut node in nodes {
            for task in std::mem::take(&mut node.tasks) {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if tokio::time::timeout(remaining, task).await.is_err() {
                    return;
                }
            }
        }
    }
}

impl Drop for Follower {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
    }
}

async fn read_follower(
    mut reader: BufReader<OwnedReadHalf>,
    node_rank: u32,
    stages: Range<usize>,
    lost_after: Duration,
    events: mpsc::Sender<FollowerEvent>,
) {
    let lost = |reason: String| FollowerEvent::Lost { node_rank, reason };
    loop {
        let event = match read_message(&mut reader, lost_after).await {
            Ok(Some(Message::Heartbeat)) => continue,
            Ok(Some(Message::Capacity { stage, proposal })) => match owned_stage(stage, &stages) {
                Ok(stage) => FollowerEvent::Capacity { stage, proposal },
                Err(reason) => lost(reason),
            },
            Ok(Some(Message::Ready {
                stage,
                endpoint,
                device_uuids,
            })) => match owned_stage(stage, &stages) {
                Ok(stage) => FollowerEvent::Ready {
                    stage,
                    endpoint,
                    device_uuids,
                },
                Err(reason) => lost(reason),
            },
            Ok(Some(Message::Failed { reason })) | Err(reason) => lost(reason),
            Ok(Some(other)) => lost(format!("unexpected message {other:?}")),
            Ok(None) => lost("closed its connection".into()),
        };
        let terminal = matches!(event, FollowerEvent::Lost { .. });
        if events.send(event).await.is_err() || terminal {
            return;
        }
    }
}

fn owned_stage(stage: u32, stages: &Range<usize>) -> Result<usize, String> {
    let stage = stage as usize;
    if stages.contains(&stage) {
        Ok(stage)
    } else {
        Err(format!(
            "reported stage {stage} outside its stages {stages:?}"
        ))
    }
}

/// What a follower hears from the leader once it has its stages.
#[derive(Debug, Clone, PartialEq)]
pub enum LeaderEvent {
    Agreed(Value),
    /// The coordinator drained every worker: stop the stages and exit.
    Shutdown,
    /// The leader failed, closed its connection, fell silent or broke the
    /// protocol. The replica cannot continue.
    Lost(String),
}

/// A follower's side of its connection to the leader.
pub struct Leader {
    /// The first of the stages the leader assigned this node.
    pub first_stage: usize,
    /// The bootstrap every stage shares, from the leader.
    pub bootstrap: Value,
    /// This node's address on its connection to the leader: an address the
    /// leader reaches it at.
    pub local_address: IpAddr,
    outbox: mpsc::Sender<Message>,
    events: mpsc::Receiver<LeaderEvent>,
    writer: Option<JoinHandle<()>>,
    reader: JoinHandle<()>,
}

impl Leader {
    /// Joins the replica whose leader listens at `address` (`HOST:PORT`) as
    /// `node`, retrying until the leader listens, and waits for the leader to
    /// assign this node its stages.
    ///
    /// # Errors
    /// No leader reached before `deadline`, a refused join, or a leader that
    /// closes or falls silent before assigning stages.
    pub async fn join(
        address: &str,
        node: &NodeInfo,
        deadline: Instant,
        liveness: Liveness,
    ) -> Result<Self, String> {
        let stream = loop {
            let attempt = CONNECT_ATTEMPT.min(deadline.saturating_duration_since(Instant::now()));
            let error = match tokio::time::timeout(attempt, TcpStream::connect(address)).await {
                Ok(Ok(stream)) => break stream,
                Ok(Err(error)) => error.to_string(),
                Err(_) => "connect timed out".into(),
            };
            if Instant::now() + CONNECT_RETRY >= deadline {
                return Err(format!(
                    "cannot reach the pipeline leader at {address} before the startup deadline: \
                     {error}"
                ));
            }
            tokio::time::sleep(CONNECT_RETRY).await;
        };
        let _ = stream.set_nodelay(true);
        let local_address = stream.local_addr().map_err(|e| e.to_string())?.ip();
        let (read, mut write) = stream.into_split();
        let mut reader = BufReader::new(read);
        write_message(
            &mut write,
            &Message::Join {
                protocol: RENDEZVOUS_PROTOCOL,
                node: serde_json::to_value(node).map_err(|e| e.to_string())?,
            },
        )
        .await
        .map_err(|e| format!("cannot join the pipeline leader at {address}: {e}"))?;
        // The leader assigns stages only once every follower joined, which may
        // take until the startup deadline; its heartbeats bound the silence.
        let (first_stage, bootstrap) = loop {
            let within = liveness
                .lost_after
                .min(deadline.saturating_duration_since(Instant::now()));
            match read_message(&mut reader, within).await {
                Ok(Some(Message::Heartbeat)) => {}
                Ok(Some(Message::Assign {
                    first_stage,
                    bootstrap,
                })) => break (first_stage as usize, bootstrap),
                Ok(Some(Message::Failed { reason })) => {
                    return Err(format!("the pipeline leader refused this node: {reason}"));
                }
                Ok(Some(other)) => {
                    return Err(format!("the pipeline leader sent {other:?} before stages"));
                }
                Ok(None) => {
                    return Err("the pipeline leader closed the connection before stages".into());
                }
                Err(reason) => {
                    return Err(format!("the pipeline leader assigned no stages: {reason}"));
                }
            }
        };
        let (outbox, queued) = mpsc::channel(16);
        let (events_tx, events) = mpsc::channel(16);
        Ok(Self {
            first_stage,
            bootstrap,
            local_address,
            outbox,
            events,
            writer: Some(spawn_writer(write, queued, liveness.heartbeat)),
            reader: tokio::spawn(read_leader(reader, liveness.lost_after, events_tx)),
        })
    }

    /// Forwards a stage's KV plan proposal.
    ///
    /// # Errors
    /// The connection is gone.
    pub async fn capacity(&self, stage: usize, proposal: Value) -> Result<(), String> {
        self.send(Message::Capacity {
            stage: u32::try_from(stage).map_err(|e| e.to_string())?,
            proposal,
        })
        .await
    }

    /// Forwards a stage's worker endpoint and device UUIDs.
    ///
    /// # Errors
    /// The connection is gone.
    pub async fn ready(
        &self,
        stage: usize,
        endpoint: String,
        device_uuids: Vec<String>,
    ) -> Result<(), String> {
        self.send(Message::Ready {
            stage: u32::try_from(stage).map_err(|e| e.to_string())?,
            endpoint,
            device_uuids,
        })
        .await
    }

    async fn send(&self, message: Message) -> Result<(), String> {
        self.outbox
            .send(message)
            .await
            .map_err(|_| "the connection to the pipeline leader is gone".into())
    }

    /// Tells the leader this node failed, and closes the connection once the
    /// report is sent or a short bound passes.
    pub async fn fail(mut self, reason: String) {
        // The outbox can be full of a node's reports, so wait for room.
        let _ =
            tokio::time::timeout(FLUSH_WITHIN, self.outbox.send(Message::Failed { reason })).await;
        if let Some(writer) = self.writer.take() {
            let _ = tokio::time::timeout(FLUSH_WITHIN, writer).await;
        }
    }

    /// The next event, without waiting.
    pub fn try_event(&mut self) -> Option<LeaderEvent> {
        self.events.try_recv().ok()
    }

    /// The next event; a lost connection is the last.
    pub async fn event(&mut self) -> LeaderEvent {
        self.events
            .recv()
            .await
            .unwrap_or_else(|| LeaderEvent::Lost("the connection reader stopped".into()))
    }
}

impl Drop for Leader {
    fn drop(&mut self) {
        self.reader.abort();
        if let Some(writer) = &self.writer {
            writer.abort();
        }
    }
}

async fn read_leader(
    mut reader: BufReader<OwnedReadHalf>,
    lost_after: Duration,
    events: mpsc::Sender<LeaderEvent>,
) {
    loop {
        let event = match read_message(&mut reader, lost_after).await {
            Ok(Some(Message::Heartbeat)) => continue,
            Ok(Some(Message::Agreed { plan })) => LeaderEvent::Agreed(plan),
            Ok(Some(Message::Shutdown)) => LeaderEvent::Shutdown,
            Ok(Some(Message::Failed { reason })) => LeaderEvent::Lost(reason),
            Ok(Some(other)) => LeaderEvent::Lost(format!("unexpected message {other:?}")),
            Ok(None) => LeaderEvent::Lost("the pipeline leader closed the connection".into()),
            Err(reason) => LeaderEvent::Lost(format!("the pipeline leader: {reason}")),
        };
        let last = !matches!(event, LeaderEvent::Agreed(_));
        if events.send(event).await.is_err() || last {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_follow_rank_order_and_must_cover_the_pipeline() {
        assert_eq!(
            assign_stages(&[8, 8], 16),
            Ok(vec![0..8, 8..16]),
            "PP16 over two eight-GPU hosts"
        );
        assert_eq!(assign_stages(&[2, 3, 3], 8), Ok(vec![0..2, 2..5, 5..8]));
        let short = assign_stages(&[8, 7], 16).unwrap_err();
        assert!(
            short.contains("15 in all") && short.contains("16"),
            "{short}"
        );
        let empty = assign_stages(&[8, 0, 8], 16).unwrap_err();
        assert!(empty.contains("node 1 runs no stage"), "{empty}");
    }

    #[test]
    fn a_join_must_match_the_leaders_protocol_shape_and_artifact() {
        let leader = NodeInfo {
            node_rank: 0,
            num_nodes: 3,
            artifact_digest: "ab".into(),
            stages: 8,
        };
        let node = NodeInfo {
            node_rank: 1,
            ..leader.clone()
        };
        let taken = [true, false, false];
        assert_eq!(join_refusal(&leader, &node, &taken), None);
        let refused =
            |node: NodeInfo, taken: &[bool]| join_refusal(&leader, &node, taken).expect("refused");
        let nodes = NodeInfo {
            num_nodes: 2,
            ..node.clone()
        };
        assert!(refused(nodes, &taken).contains("2 nodes declared"));
        for rank in [0, 3] {
            let rank = NodeInfo {
                node_rank: rank,
                ..node.clone()
            };
            assert!(refused(rank, &taken).contains("not a follower rank"));
        }
        let artifact = NodeInfo {
            artifact_digest: "cd".into(),
            ..node.clone()
        };
        assert!(refused(artifact, &taken).contains("artifact cd"));
        let idle = NodeInfo {
            stages: 0,
            ..node.clone()
        };
        assert!(refused(idle, &taken).contains("no stage"));
        assert!(refused(node.clone(), &[true, true, false]).contains("twice"));
        // The protocol is read first: a node of another shape under another
        // protocol is refused by its protocol.
        let other = serde_json::json!({"node_rank": 1, "manifest_sha256": "ab"});
        assert!(
            joined_node(RENDEZVOUS_PROTOCOL + 1, other.clone())
                .unwrap_err()
                .contains("rendezvous protocol")
        );
        assert!(
            joined_node(RENDEZVOUS_PROTOCOL, other)
                .unwrap_err()
                .contains("unreadable node")
        );
        let declared = serde_json::to_value(&node).unwrap();
        assert!(
            joined_node(2, declared.clone())
                .unwrap_err()
                .contains("rendezvous protocol")
        );
        assert_eq!(joined_node(RENDEZVOUS_PROTOCOL, declared), Ok(node));
    }

    #[test]
    fn messages_are_tagged_json_lines() {
        let message = Message::Ready {
            stage: 9,
            endpoint: "http://[2600::c]:41000".into(),
            device_uuids: vec!["GPU-1".into(), "GPU-2".into()],
        };
        let text = serde_json::to_string(&message).unwrap();
        assert_eq!(
            text,
            r#"{"ready":{"stage":9,"endpoint":"http://[2600::c]:41000","device_uuids":["GPU-1","GPU-2"]}}"#
        );
        assert_eq!(serde_json::from_str::<Message>(&text).unwrap(), message);
        assert_eq!(
            serde_json::to_string(&Message::Heartbeat).unwrap(),
            r#""heartbeat""#
        );
        // A KV plan proposal keeps its byte counts and ratios exact.
        let capacity = Message::Capacity {
            stage: 12,
            proposal: serde_json::json!({"huge_bytes": 123_456_789_012_u64, "ratio": 0.375}),
        };
        let text = serde_json::to_string(&capacity).unwrap();
        assert_eq!(serde_json::from_str::<Message>(&text).unwrap(), capacity);
    }
}
