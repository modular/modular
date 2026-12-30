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
//! Pipeline replicas that span several nodes (`--pp-nodes`): the leader's view
//! of its followers' stages, and a follower's whole life.
//!
//! The leader (rank 0) runs stage 0, the coordinator and the public server.
//! Each follower runs one stage process per group of local GPUs a stage runs
//! on, as the leader runs its later stages, and relays what those processes
//! write to its own run directory (KV plan proposals, worker endpoints) over
//! the [`engine_pp::rendezvous`] connection. The stage processes do not know
//! which node they are on. The coordinator dials every worker directly, and
//! each boundary's NCCL communicator crosses hosts where its stages do.

use std::{
    collections::BTreeMap,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    ops::Range,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use engine_core::pipeline_artifact::{CheckpointRole, PipelineArtifact};
use engine_driver::pipeline::{
    agreement::{AgreedPlan, StageProposal},
    startup::{AGREED_PLAN_FILE, ArtifactSource, Bootstrap, write_json},
};
use engine_pp::rendezvous::{
    FollowerEvent, Followers, Leader, LeaderEvent, Liveness, NodeInfo, assign_stages,
};
use tokio::{net::TcpListener, task::JoinHandle};

use super::{
    Args, ChildGuard, Pipeline, Ready, check_children, check_startup, create_run_directory,
    read_json, resolve_uuids, stage_groups,
};

/// How long the leader waits for its followers to stop their stages after it
/// drained them.
pub(super) const FOLLOWER_SHUTDOWN: Duration = Duration::from_secs(10);

/// Checks the multi-node flags.
pub(super) fn validate(args: &Args) -> Result<(), String> {
    if args.pp_nodes == 0 {
        return Err("--pp-nodes must be positive".into());
    }
    if args.pp_node_rank >= args.pp_nodes {
        return Err(format!(
            "--pp-node-rank {} is not a rank of {} nodes",
            args.pp_node_rank, args.pp_nodes
        ));
    }
    if args.pp_nodes == 1 {
        if args.pp_rendezvous.is_some() || args.pp_advertise_address.is_some() {
            return Err(
                "--pp-rendezvous and --pp-advertise-address need --pp-nodes above 1".into(),
            );
        }
        return Ok(());
    }
    rendezvous_port(
        args.pp_rendezvous
            .as_deref()
            .ok_or("--pp-nodes above 1 needs --pp-rendezvous HOST:PORT, the leader's address")?,
    )?;
    if let Some(address) = args.pp_advertise_address
        && address.is_unspecified()
    {
        return Err(format!(
            "--pp-advertise-address {address} names no host the leader can dial"
        ));
    }
    Ok(())
}

/// The dKV endpoint a follower's stages dial: the node's own `--dkv-endpoint`,
/// a dKV on this host, since an endpoint never crosses nodes. A lookup needs
/// every stage's answer, so a follower serves a dKV tier exactly when the
/// leader does.
fn node_dkv_endpoint(
    leader: Option<&String>,
    own: Option<&String>,
) -> Result<Option<String>, String> {
    match (leader, own) {
        (Some(_), Some(own)) => Ok(Some(own.clone())),
        (None, None) => Ok(None),
        (Some(_), None) => Err(
            "the leader's stages serve a dKV tier: set --dkv-endpoint to the dKV on this node"
                .into(),
        ),
        (None, Some(_)) => Err(
            "the leader's stages serve no dKV tier: drop --dkv-endpoint on this node, or set it \
             on the leader"
                .into(),
        ),
    }
}

/// The dKV address a follower's stages advertise for their shares: the
/// node's own `--dkv-advertise-endpoint`. A decoder on another node reaches
/// each stage's share at the address the stage names, so a follower
/// advertises exactly when the leader does.
fn node_dkv_advertise_endpoint(
    leader: Option<&String>,
    own: Option<&String>,
) -> Result<Option<String>, String> {
    match (leader, own) {
        (Some(_), Some(own)) => Ok(Some(own.clone())),
        (None, None) => Ok(None),
        (Some(_), None) => Err(
            "the leader's stages advertise their dKV shares: set --dkv-advertise-endpoint on \
             this node"
                .into(),
        ),
        (None, Some(_)) => Err(
            "the leader's stages advertise no dKV shares: drop --dkv-advertise-endpoint on this \
             node, or set it on the leader"
                .into(),
        ),
    }
}

/// The port of `--pp-rendezvous HOST:PORT`: the leader listens on it on every
/// interface, and a follower dials `HOST` there.
fn rendezvous_port(address: &str) -> Result<u16, String> {
    let port = address
        .rsplit_once(':')
        .filter(|(host, _)| !host.is_empty())
        .and_then(|(_, port)| port.parse::<u16>().ok())
        .filter(|&port| port != 0)
        .ok_or_else(|| {
            format!("--pp-rendezvous {address:?} is not HOST:PORT with a nonzero port")
        })?;
    Ok(port)
}

/// The pipeline digest a node joins with, in hex.
fn digest_hex(hash: &[u8]) -> String {
    use std::fmt::Write as _;
    hash.iter().fold(String::new(), |mut hex, byte| {
        let _ = write!(hex, "{byte:02x}");
        hex
    })
}

/// The node-local endpoints a follower's stages use.
struct NodeEndpoints {
    dkv_endpoint: Option<String>,
    dkv_advertise_endpoint: Option<String>,
    worker_address: IpAddr,
}

/// The bootstrap of a follower's `stage`: the leader's shared one, with what
/// is the node's own: the stage and its GPU, the node's copy of the pipeline
/// (`source`), its run directory, its dKV connect and advertise endpoints, and
/// a worker address the leader reaches. A path never crosses nodes, so the
/// node's artifact copy keeps its own paths
/// while taking the leader's `capture_decode`.
fn node_bootstrap(
    shared: &Bootstrap,
    stage: usize,
    device_uuids: &[String],
    source: &ArtifactSource,
    run_directory: &Path,
    endpoints: NodeEndpoints,
) -> Bootstrap {
    let mut worker = shared.clone();
    worker.stage_id = stage;
    worker.device_uuids = device_uuids.to_vec();
    worker.source = source.clone();
    // The leader's flags set every stage's serving options.
    worker.source.capture_decode = shared.source.capture_decode;
    worker.run_directory = run_directory.to_path_buf();
    worker.dkv_endpoint = endpoints.dkv_endpoint;
    worker.dkv_advertise_endpoint = endpoints.dkv_advertise_endpoint;
    worker.endpoint = SocketAddr::new(endpoints.worker_address, 0).to_string();
    worker
}

/// Refuses a node whose copy of a pipeline artifact (`node`) reads the draft
/// weights from another kind of checkpoint than the leader's (`leader`): its
/// own `--spec-model-path` when the leader passed one, the target checkpoint
/// when the leader did not. It applies when stages before the last load the
/// draft (`earlier_stages_load_draft`), as an export that writes the draft's
/// context does: paths do not cross nodes, so each node names its own copy,
/// and a stage without one would read the projection from the target
/// checkpoint. A speculating pipeline loads its draft on its last stage alone.
fn check_draft_weights(
    leader: &ArtifactSource,
    node: &ArtifactSource,
    earlier_stages_load_draft: bool,
) -> Result<(), String> {
    if !earlier_stages_load_draft {
        return Ok(());
    }
    match (leader.draft_weights.is_some(), node.draft_weights.is_some()) {
        (true, false) => Err(
            "the leader loads the draft weights from --spec-model-path; pass this node's \
             copy of the draft checkpoint with --spec-model-path too"
                .into(),
        ),
        (false, true) => Err(
            "this node's --spec-model-path names a draft checkpoint, but the leader reads \
             the draft from --weights-path; pass --spec-model-path on every node or on none"
                .into(),
        ),
        _ => Ok(()),
    }
}

/// The leader's view of the stages its followers run, from the moment it
/// listens until every follower stage reported its endpoint.
pub(super) struct RemoteStages {
    joining: Option<JoinHandle<Result<Followers, String>>>,
    followers: Option<Followers>,
    num_stages: usize,
    bootstrap: serde_json::Value,
    proposals: BTreeMap<usize, StageProposal>,
    ready: BTreeMap<usize, (String, Vec<String>)>,
}

impl RemoteStages {
    /// Listens on the `--pp-rendezvous` port and accepts the followers in
    /// the background, while the leader's own stages load.
    pub(super) async fn listen(
        args: &Args,
        artifact_digest: &[u8],
        local_stages: usize,
        num_stages: usize,
        bootstrap: &Bootstrap,
        deadline: Instant,
    ) -> Result<Self, String> {
        let port = rendezvous_port(args.pp_rendezvous.as_deref().unwrap_or_default())?;
        let listener = match TcpListener::bind((Ipv6Addr::UNSPECIFIED, port)).await {
            Ok(listener) => listener,
            Err(_) => TcpListener::bind((Ipv4Addr::UNSPECIFIED, port))
                .await
                .map_err(|e| format!("cannot listen for pipeline nodes on port {port}: {e}"))?,
        };
        tracing::info!(
            port,
            nodes = args.pp_nodes,
            local_stages,
            "waiting for the pipeline's follower nodes"
        );
        if args.pp_advertise_address.is_some() {
            tracing::info!("--pp-advertise-address applies to followers; the leader ignores it");
        }
        let leader = NodeInfo {
            node_rank: 0,
            num_nodes: args.pp_nodes,
            artifact_digest: digest_hex(artifact_digest),
            stages: u32::try_from(local_stages).map_err(|e| e.to_string())?,
        };
        Self::start(listener, leader, num_stages, bootstrap, deadline)
    }

    fn start(
        listener: TcpListener,
        leader: NodeInfo,
        num_stages: usize,
        bootstrap: &Bootstrap,
        deadline: Instant,
    ) -> Result<Self, String> {
        Ok(Self {
            joining: Some(tokio::spawn(Followers::accept(
                listener,
                leader,
                deadline,
                Liveness::default(),
            ))),
            followers: None,
            num_stages,
            bootstrap: serde_json::to_value(bootstrap).map_err(|e| e.to_string())?,
            proposals: BTreeMap::new(),
            ready: BTreeMap::new(),
        })
    }

    /// Advances the bring-up without waiting: assigns stages once every
    /// follower joined, and keeps what the followers reported.
    ///
    /// # Errors
    /// A refused or missing follower, nodes whose GPUs do not cover the
    /// pipeline, or a follower lost.
    pub(super) async fn poll(&mut self) -> Result<(), String> {
        if self.joining.as_ref().is_some_and(JoinHandle::is_finished) {
            let joining = self.joining.take().expect("checked above");
            let mut followers = joining.await.map_err(|e| e.to_string())??;
            let ranges = match assign_stages(&followers.stages_per_node(), self.num_stages) {
                Ok(ranges) => ranges,
                Err(error) => {
                    followers.refuse(&error).await;
                    return Err(error);
                }
            };
            followers.assign(&ranges, &self.bootstrap).await?;
            tracing::info!(
                stages = ?ranges,
                "every pipeline node joined; stages assigned in rank order"
            );
            self.followers = Some(followers);
        }
        let Some(followers) = self.followers.as_mut() else {
            return Ok(());
        };
        while let Some(event) = followers.try_event() {
            match event {
                FollowerEvent::Capacity { stage, proposal } => {
                    let proposal = serde_json::from_value(proposal)
                        .map_err(|e| format!("stage {stage}'s KV plan proposal: {e}"))?;
                    self.proposals.insert(stage, proposal);
                }
                FollowerEvent::Ready {
                    stage,
                    endpoint,
                    device_uuids,
                } => {
                    self.ready.insert(stage, (endpoint, device_uuids));
                }
                FollowerEvent::Lost { node_rank, reason } => {
                    return Err(format!("pipeline node {node_rank} failed: {reason}"));
                }
            }
        }
        Ok(())
    }

    /// A follower stage's KV plan proposal, once it arrived.
    pub(super) fn take_proposal(&mut self, stage: usize) -> Option<StageProposal> {
        self.proposals.remove(&stage)
    }

    /// A follower stage's worker endpoint and device UUIDs, once they arrived.
    pub(super) fn take_ready(&mut self, stage: usize) -> Option<(String, Vec<String>)> {
        self.ready.remove(&stage)
    }

    /// Sends every follower the agreed plan its stages allocate.
    pub(super) async fn agreed(&self, plan: &AgreedPlan) -> Result<(), String> {
        self.followers
            .as_ref()
            .ok_or("the follower nodes have not joined")?
            .agreed(&serde_json::to_value(plan).map_err(|e| e.to_string())?)
            .await
    }

    /// The follower connections, to watch while the replica serves.
    pub(super) fn into_followers(self) -> Option<Followers> {
        self.followers
    }
}

/// Resolves once a follower is lost, with the reason; never without
/// followers.
pub(super) async fn follower_lost(followers: Option<&mut Followers>) -> String {
    let Some(followers) = followers else {
        return std::future::pending().await;
    };
    loop {
        match followers.event().await {
            Some(FollowerEvent::Lost { node_rank, reason }) => {
                return format!("pipeline node {node_rank} failed: {reason}");
            }
            // Bring-up reports change nothing once the replica serves.
            Some(_) => {}
            None => return "the pipeline node connections stopped".into(),
        }
    }
}

/// Whether a stage of `artifact` before its last loads draft weights.
fn earlier_stages_load_draft(artifact: &PipelineArtifact) -> bool {
    let last = artifact.num_stages().saturating_sub(1);
    (artifact.stages().take(last)).any(|stage| {
        stage
            .weight_transform(stage.role(), CheckpointRole::Draft)
            .is_some()
    })
}

/// Runs a follower node: joins the leader, starts the stages it assigns,
/// relays their bring-up, and stops them when the leader ends the replica or
/// is lost.
pub(super) async fn run_follower(args: Args) -> Result<(), String> {
    let pipeline = Pipeline::resolve(&args)?;
    let num_stages = pipeline.shape.stages;
    let stage_devices = pipeline.artifact.engine_config.devices.len();
    let earlier_draft = earlier_stages_load_draft(&pipeline.artifact);
    let source = pipeline.source;
    let hash = pipeline.digest;
    let selected: Vec<String> = args.devices.split(',').map(str::to_string).collect();
    let devices = stage_groups(&resolve_uuids(&selected)?, stage_devices)?;
    let deadline = Instant::now() + Duration::from_secs(args.startup_timeout_secs);
    let rendezvous = args
        .pp_rendezvous
        .as_deref()
        .ok_or("--pp-rendezvous missing")?;
    let node = NodeInfo {
        node_rank: args.pp_node_rank,
        num_nodes: args.pp_nodes,
        artifact_digest: digest_hex(&hash),
        stages: u32::try_from(devices.len()).map_err(|e| e.to_string())?,
    };
    tracing::info!(
        rank = args.pp_node_rank,
        nodes = args.pp_nodes,
        leader = rendezvous,
        stages = devices.len(),
        "joining the pipeline leader; the leader's flags set every stage's serving options"
    );
    let mut leader = Leader::join(rendezvous, &node, deadline, Liveness::default()).await?;
    let shared: Bootstrap = serde_json::from_value(leader.bootstrap.clone())
        .map_err(|e| format!("the leader's stage bootstrap: {e}"))?;
    let stages = leader.first_stage..leader.first_stage + devices.len();
    if shared.artifact_digest != hash.as_slice() || stages.end > num_stages {
        let error = format!(
            "the leader assigned stages {stages:?} of another pipeline or past its {num_stages}"
        );
        leader.fail(error.clone()).await;
        return Err(error);
    }
    if let Err(error) = check_draft_weights(&shared.source, &source, earlier_draft) {
        leader.fail(error.clone()).await;
        return Err(error);
    }
    let dkv_endpoint =
        match node_dkv_endpoint(shared.dkv_endpoint.as_ref(), args.dkv_endpoint.as_ref()) {
            Ok(dkv_endpoint) => dkv_endpoint,
            Err(error) => {
                leader.fail(error.clone()).await;
                return Err(error);
            }
        };
    let dkv_advertise_endpoint = match node_dkv_advertise_endpoint(
        shared.dkv_advertise_endpoint.as_ref(),
        args.dkv_advertise_endpoint.as_ref(),
    ) {
        Ok(endpoint) => endpoint,
        Err(error) => {
            leader.fail(error.clone()).await;
            return Err(error);
        }
    };
    let advertise = args.pp_advertise_address.unwrap_or(leader.local_address);
    let run_directory = match node_run_directory(&shared, args.pp_node_rank) {
        Ok(run_directory) => run_directory,
        Err(error) => {
            leader.fail(error.clone()).await;
            return Err(error);
        }
    };
    let mut children = Vec::with_capacity(devices.len());
    for (stage, device_uuids) in stages.clone().zip(&devices) {
        let worker = node_bootstrap(
            &shared,
            stage,
            device_uuids,
            &source,
            &run_directory,
            NodeEndpoints {
                dkv_endpoint: dkv_endpoint.clone(),
                dkv_advertise_endpoint: dkv_advertise_endpoint.clone(),
                worker_address: advertise,
            },
        );
        let worker_path = run_directory.join(format!("worker-{stage}.json"));
        write_json(&worker_path, &worker)?;
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let mut worker_command = Command::new(exe);
        worker_command
            .arg("--pp-worker")
            .arg(&worker_path)
            .env("CUDA_VISIBLE_DEVICES", device_uuids.join(","));
        let child = ChildGuard::spawn(&mut worker_command).map_err(|e| e.to_string())?;
        children.push(child);
    }
    tracing::info!(
        stages = ?stages,
        %advertise,
        run_directory = %run_directory.display(),
        "pipeline node started its stages"
    );
    let started = bring_up(
        &mut leader,
        &mut children,
        &run_directory,
        &stages,
        &devices,
        deadline,
    )
    .await;
    match started {
        Ok(true) => {}
        Ok(false) => return Ok(()),
        Err(error) => {
            leader.fail(error.clone()).await;
            return Err(error);
        }
    }
    tracing::info!(stages = ?stages, "pipeline node ready; its stages serve the leader");
    let drain = args.shutdown_timeout.map_or(
        Duration::from_secs(3 * args.work_timeout_secs + 5),
        Duration::from_secs,
    );
    let (mut sigterm, mut sigint) = crate::shutdown_signals().map_err(|e| e.to_string())?;
    let stop_requested = async move {
        tokio::select! {
            _ = sigterm.recv() => {}
            _ = sigint.recv() => {}
        }
    };
    serve(leader, children, stages.start, drain, stop_requested).await
}

/// Creates this node's run directory. The leader's epoch does not change
/// while the leader lives, and a restarted container often gets the same
/// pid, so this process's own start time keeps a restart from meeting the
/// directory of the process before it.
fn node_run_directory(shared: &Bootstrap, node_rank: u32) -> Result<PathBuf, String> {
    let started = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let run_directory = std::env::temp_dir().join(format!(
        "mach-pp-{}-{}-node{node_rank}-{started}",
        std::process::id(),
        shared.epoch,
    ));
    create_run_directory(&run_directory)
        .map_err(|e| format!("{}: {e}", run_directory.display()))?;
    Ok(run_directory)
}

/// Relays the node's stages' proposals and endpoints to the leader, and the
/// agreed plan back, until every stage reported its endpoint (`true`) or the
/// leader ended the replica (`false`).
async fn bring_up(
    leader: &mut Leader,
    children: &mut [ChildGuard],
    run_directory: &Path,
    stages: &Range<usize>,
    devices: &[Vec<String>],
    deadline: Instant,
) -> Result<bool, String> {
    let mut proposed = vec![false; stages.len()];
    let mut announced = vec![false; stages.len()];
    loop {
        while let Some(event) = leader.try_event() {
            match event {
                LeaderEvent::Agreed(plan) => {
                    write_json(&run_directory.join(AGREED_PLAN_FILE), &plan)?;
                }
                LeaderEvent::Shutdown => return Ok(false),
                LeaderEvent::Lost(reason) => {
                    return Err(format!("pipeline leader lost: {reason}"));
                }
            }
        }
        for (index, stage) in stages.clone().enumerate() {
            let capacity = run_directory.join(format!("capacity-{stage}.json"));
            if !proposed[index] && capacity.exists() {
                leader.capacity(stage, read_json(&capacity)?).await?;
                proposed[index] = true;
            }
            let ready = run_directory.join(format!("ready-{stage}.json"));
            if !announced[index] && ready.exists() {
                let Ready { endpoint } = read_json(&ready)?;
                leader
                    .ready(stage, endpoint, devices[index].clone())
                    .await?;
                announced[index] = true;
            }
        }
        if !announced.contains(&false) {
            return Ok(true);
        }
        check_children(children, stages.start)?;
        for stage in stages.clone() {
            check_startup(run_directory, stage, deadline)?;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// Keeps the node's stages up until the leader ends the replica. A stage
/// that exits, or a leader lost, fails the node. Once `stop_requested`
/// resolves, as on SIGTERM, it waits for the leader's drain instead.
async fn serve(
    mut leader: Leader,
    mut children: Vec<ChildGuard>,
    first_stage: usize,
    drain: Duration,
    stop_requested: impl Future<Output = ()>,
) -> Result<(), String> {
    tokio::pin!(stop_requested);
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    loop {
        tokio::select! {
            event = leader.event() => match event {
                LeaderEvent::Shutdown => {
                    tracing::info!("the pipeline leader drained the replica; stopping this node");
                    return Ok(());
                }
                LeaderEvent::Lost(reason) => {
                    return Err(format!("pipeline leader lost: {reason}"));
                }
                LeaderEvent::Agreed(_) => {}
            },
            () = &mut stop_requested => return wait_for_leader(leader, drain).await,
            _ = tick.tick() => {
                if let Err(error) = check_children(&mut children, first_stage) {
                    leader.fail(error.clone()).await;
                    return Err(error);
                }
            }
        }
    }
}

/// A follower asked to stop keeps its stages up until the leader has drained
/// them, as the leader drains its own before it stops them: every node of
/// the replica receives the signal at once, and a follower that stopped first
/// would fail the leader's drain.
async fn wait_for_leader(mut leader: Leader, drain: Duration) -> Result<(), String> {
    tracing::info!(
        ?drain,
        "shutdown requested; this node's stages stay up until the pipeline leader drains them"
    );
    let ended = tokio::time::timeout(drain, async {
        loop {
            match leader.event().await {
                LeaderEvent::Agreed(_) => {}
                other => return other,
            }
        }
    })
    .await;
    match ended {
        Ok(LeaderEvent::Lost(reason)) => tracing::info!(%reason, "the pipeline leader is gone"),
        Ok(_) => tracing::info!("the pipeline leader drained the replica"),
        Err(_) => tracing::warn!("the pipeline leader did not end the replica in time"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use engine_driver::pipeline::startup::ArtifactSource;
    use engine_pp::rendezvous::Leader;
    use serde_json::json;

    use super::*;

    fn parse(flags: &[&str]) -> Args {
        Args::try_parse_from(
            [
                "engine-cli",
                "--model=/pp/pipeline.m",
                "--weights-path=/ckpt",
                "--served-model-name=m",
            ]
            .iter()
            .chain(flags),
        )
        .unwrap()
    }

    #[test]
    fn one_node_takes_no_rendezvous_and_several_need_one() {
        assert_eq!(validate(&parse(&[])), Ok(()));
        let error = validate(&parse(&["--pp-rendezvous=leader:29500"])).unwrap_err();
        assert!(error.contains("--pp-nodes above 1"), "{error}");
        let error = validate(&parse(&["--pp-nodes=2"])).unwrap_err();
        assert!(error.contains("--pp-rendezvous"), "{error}");
        let error = validate(&parse(&["--pp-nodes=2", "--pp-node-rank=2"])).unwrap_err();
        assert!(error.contains("not a rank of 2"), "{error}");
        let error = validate(&parse(&["--pp-nodes=0"])).unwrap_err();
        assert!(error.contains("positive"), "{error}");
        for rank in ["0", "1"] {
            let args = parse(&[
                "--pp-nodes=2",
                &format!("--pp-node-rank={rank}"),
                "--pp-rendezvous=[2600:1f18::c]:29500",
                "--pp-advertise-address=2600:1f18::d",
            ]);
            assert_eq!(validate(&args), Ok(()), "rank {rank}");
        }
        for wildcard in ["0.0.0.0", "::"] {
            let args = parse(&[
                "--pp-nodes=2",
                "--pp-node-rank=1",
                "--pp-rendezvous=leader:29500",
                &format!("--pp-advertise-address={wildcard}"),
            ]);
            let error = validate(&args).unwrap_err();
            assert!(error.contains("no host the leader can dial"), "{error}");
        }
    }

    #[test]
    fn a_restarted_follower_gets_a_new_run_directory() {
        let first = node_run_directory(&shared(), 1).unwrap();
        let second = node_run_directory(&shared(), 1).unwrap();
        assert_ne!(first, second);
        for run_directory in [first, second] {
            std::fs::remove_dir(run_directory).unwrap();
        }
    }

    #[test]
    fn several_nodes_export_and_take_a_dkv_tier() {
        let several = ["--pp-nodes=2", "--pp-rendezvous=leader:29500"];
        let export = parse(&[several[0], several[1], "--disagg-export"]);
        assert_eq!(validate(&export), Ok(()));
        let dkv = parse(&[several[0], several[1], "--dkv-endpoint=ipc:///d"]);
        assert_eq!(validate(&dkv), Ok(()));
    }

    #[test]
    fn a_follower_dials_its_own_nodes_dkv_exactly_when_the_leader_serves_one() {
        let leader = "ipc:///leader/dkv.sock".to_string();
        let own = "ipc:///node1/dkv.sock".to_string();
        assert_eq!(
            node_dkv_endpoint(Some(&leader), Some(&own)),
            Ok(Some(own.clone()))
        );
        assert_eq!(node_dkv_endpoint(None, None), Ok(None));
        let missing = node_dkv_endpoint(Some(&leader), None).unwrap_err();
        assert!(missing.contains("set --dkv-endpoint"), "{missing}");
        let extra = node_dkv_endpoint(None, Some(&own)).unwrap_err();
        assert!(extra.contains("drop --dkv-endpoint"), "{extra}");
    }

    #[test]
    fn the_rendezvous_names_a_host_and_a_nonzero_port() {
        assert_eq!(rendezvous_port("leader-0.pp:29500"), Ok(29500));
        assert_eq!(rendezvous_port("[2600:1f18::c]:29500"), Ok(29500));
        assert_eq!(rendezvous_port("10.0.0.1:1"), Ok(1));
        for bad in [
            "leader",
            ":29500",
            "leader:0",
            "leader:http",
            "leader:70000",
        ] {
            assert!(rendezvous_port(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_pipeline_digest_joins_as_lowercase_hex() {
        assert_eq!(digest_hex(&[0x00, 0xab, 0x7f]), "00ab7f");
    }

    fn shared() -> Bootstrap {
        serde_json::from_value(json!({
            "source": {
                "artifact": "/leader/pp16.m",
                "weights": "/leader/checkpoint",
                "draft_weights": null,
                "capture_decode": true,
            },
            "artifact_digest": [1, 2, 3],
            "replica_id": "mach-pp-7",
            "epoch": 7,
            "stage_id": 0,
            "device_uuids": ["GPU-leader-0", "GPU-leader-1"],
            "endpoint": "127.0.0.1:0",
            "nccl_edge_ids": [[1], [2], [3]],
            "window": 16,
            "disagg_export": true,
            "dkv_endpoint": "ipc:///leader/dkv.sock",
            "dkv_advertise_endpoint": "tcp://leader:5556",
            "run_directory": "/tmp/mach-pp-1-7",
            "startup_timeout_secs": 600,
            "work_timeout_secs": 60,
        }))
        .unwrap()
    }

    #[test]
    fn a_follower_stage_keeps_the_shared_bootstrap_and_takes_the_nodes_own() {
        let advertise: IpAddr = "2600:1f18:b39:ec10:e649::c".parse().unwrap();
        let local = ArtifactSource {
            artifact: PathBuf::from("/node1/pp16.m"),
            weights: PathBuf::from("/node1/checkpoint"),
            draft_weights: None,
            capture_decode: true,
        };
        let dkv_endpoint = Some("ipc:///node1/dkv.sock".to_string());
        let dkv_advertise_endpoint = Some("tcp://10.0.0.2:5556".to_string());
        let worker = node_bootstrap(
            &shared(),
            9,
            &["GPU-node1-2".to_string(), "GPU-node1-3".to_string()],
            &local,
            Path::new("/tmp/mach-pp-2-7-node1"),
            NodeEndpoints {
                dkv_endpoint: dkv_endpoint.clone(),
                dkv_advertise_endpoint: dkv_advertise_endpoint.clone(),
                worker_address: advertise,
            },
        );
        assert_eq!(worker.stage_id, 9);
        assert_eq!(worker.device_uuids, ["GPU-node1-2", "GPU-node1-3"]);
        assert_eq!(worker.source, local);
        assert_eq!(
            worker.run_directory,
            PathBuf::from("/tmp/mach-pp-2-7-node1")
        );
        assert_eq!(worker.endpoint, "[2600:1f18:b39:ec10:e649::c]:0");
        assert_eq!(worker.dkv_endpoint, dkv_endpoint);
        assert_eq!(worker.dkv_advertise_endpoint, dkv_advertise_endpoint);
        // The replica's identity, boundaries and serving options are shared.
        assert_eq!(worker.identity(), shared().identity());
        assert_eq!(worker.nccl_edge_ids, shared().nccl_edge_ids);
        assert_eq!(worker.window, 16);
        assert!(
            worker.disagg_export,
            "every stage exports when the leader does"
        );
        let moved = node_bootstrap(
            &shared(),
            9,
            &["GPU-node1-2".to_string(), "GPU-node1-3".to_string()],
            &local,
            Path::new("/tmp/x"),
            NodeEndpoints {
                dkv_endpoint: None,
                dkv_advertise_endpoint: None,
                worker_address: IpAddr::V4(Ipv4Addr::new(10, 0, 0, 2)),
            },
        );
        assert_eq!(moved.endpoint, "10.0.0.2:0");
        assert_eq!(moved.dkv_endpoint, None);
        assert_eq!(moved.dkv_advertise_endpoint, None);

        let leader = "tcp://leader:5556".to_string();
        let own = "tcp://10.0.0.2:5556".to_string();
        assert_eq!(
            node_dkv_advertise_endpoint(Some(&leader), Some(&own)),
            Ok(Some(own.clone()))
        );
        assert_eq!(node_dkv_advertise_endpoint(None, None), Ok(None));
        let missing = node_dkv_advertise_endpoint(Some(&leader), None).unwrap_err();
        assert!(missing.contains("--dkv-advertise-endpoint"), "{missing}");
        let extra = node_dkv_advertise_endpoint(None, Some(&own)).unwrap_err();
        assert!(extra.contains("--dkv-advertise-endpoint"), "{extra}");
        let follower = parse(&[
            "--pp-nodes=2",
            "--pp-node-rank=1",
            "--pp-rendezvous=leader:29500",
            "--dkv-endpoint=ipc:///node1/dkv.sock",
            "--disagg-export",
            "--dkv-advertise-endpoint=tcp://10.0.0.2:5556",
        ]);
        assert_eq!(
            follower.dkv_advertise_endpoint.as_deref(),
            Some("tcp://10.0.0.2:5556")
        );
    }

    #[test]
    fn a_follower_stage_of_an_artifact_keeps_the_nodes_paths_and_takes_the_leaders_capture() {
        let mut shared = shared();
        shared.source = ArtifactSource {
            artifact: PathBuf::from("/leader/pp16.m"),
            weights: PathBuf::from("/leader/checkpoint"),
            draft_weights: None,
            capture_decode: true,
        };
        let local = ArtifactSource {
            artifact: PathBuf::from("/node1/pp16.m"),
            weights: PathBuf::from("/node1/checkpoint"),
            draft_weights: None,
            capture_decode: false,
        };
        let worker = node_bootstrap(
            &shared,
            9,
            &["GPU-node1-2".to_string(), "GPU-node1-3".to_string()],
            &local,
            Path::new("/tmp/x"),
            NodeEndpoints {
                dkv_endpoint: None,
                dkv_advertise_endpoint: None,
                worker_address: IpAddr::V4(Ipv4Addr::new(10, 0, 0, 2)),
            },
        );
        assert_eq!(
            worker.source,
            ArtifactSource {
                artifact: PathBuf::from("/node1/pp16.m"),
                weights: PathBuf::from("/node1/checkpoint"),
                draft_weights: None,
                capture_decode: true,
            },
            "the node's paths, the leader's capture"
        );
        assert_eq!(worker.identity(), shared.identity());
    }

    /// Every stage before the last loads the draft's projection, so every
    /// node reads the draft from its own `--spec-model-path` when the leader
    /// names one, and from its target checkpoint when the leader names none.
    #[test]
    fn a_follower_reads_the_draft_where_the_leader_does() {
        let artifact = |draft: Option<&str>| ArtifactSource {
            artifact: PathBuf::from("/node/pp16.m"),
            weights: PathBuf::from("/node/checkpoint"),
            draft_weights: draft.map(PathBuf::from),
            capture_decode: true,
        };
        let leader = artifact(Some("/leader/checkpoint/dspark"));
        assert_eq!(
            check_draft_weights(&leader, &artifact(Some("/node1/checkpoint/dspark")), true),
            Ok(())
        );
        let error = check_draft_weights(&leader, &artifact(None), true).unwrap_err();
        assert!(error.contains("--spec-model-path"), "{error}");
        let error = check_draft_weights(&artifact(None), &leader, true).unwrap_err();
        assert!(error.contains("every node or on none"), "{error}");
        assert_eq!(
            check_draft_weights(&artifact(None), &artifact(None), true),
            Ok(())
        );
        // A speculating pipeline loads its draft on its last stage alone.
        assert_eq!(check_draft_weights(&artifact(None), &leader, false), Ok(()));
    }

    fn info(rank: u32, stages: u32) -> NodeInfo {
        NodeInfo {
            node_rank: rank,
            num_nodes: 2,
            artifact_digest: digest_hex(&[1, 2, 3]),
            stages,
        }
    }

    fn proposal(huge_pages: u32) -> StageProposal {
        StageProposal {
            leaves: vec![],
            huge_bytes: 1 << 20,
            huge_pages,
        }
    }

    async fn poll_until(remote: &mut RemoteStages, done: impl Fn(&RemoteStages) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !done(remote) {
            remote.poll().await.unwrap();
            assert!(Instant::now() < deadline, "the follower's reports arrived");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// A PP16 replica over two eight-GPU nodes: the leader's view of the
    /// follower's eight stages through bring-up.
    #[tokio::test]
    async fn the_leader_assigns_the_followers_stages_and_gathers_their_reports() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut remote =
            RemoteStages::start(listener, info(0, 8), 16, &shared(), deadline).unwrap();
        // The leader assigns stages from its bring-up loop, which polls.
        let joining = tokio::spawn(async move {
            Leader::join(&address, &info(1, 8), deadline, Liveness::default()).await
        });
        poll_until(&mut remote, |remote| remote.followers.is_some()).await;
        let mut follower = joining.await.unwrap().unwrap();
        assert_eq!(follower.first_stage, 8);
        let bootstrap: Bootstrap = serde_json::from_value(follower.bootstrap.clone()).unwrap();
        assert_eq!(bootstrap.identity(), shared().identity());

        for stage in 8..16 {
            let proposal = serde_json::to_value(proposal(u32::try_from(stage).unwrap())).unwrap();
            follower.capacity(stage, proposal).await.unwrap();
        }
        poll_until(&mut remote, |remote| remote.proposals.len() == 8).await;
        assert_eq!(remote.take_proposal(8), Some(proposal(8)));
        assert_eq!(remote.take_proposal(15), Some(proposal(15)));
        assert_eq!(remote.take_proposal(8), None, "a proposal is taken once");

        let plan = AgreedPlan {
            leaves: vec![],
            huge_pages: 3,
            stage_huge_bytes: vec![1 << 20; 16],
        };
        remote.agreed(&plan).await.unwrap();
        let LeaderEvent::Agreed(sent) = follower.event().await else {
            panic!("the follower receives the agreed plan");
        };
        assert_eq!(serde_json::from_value::<AgreedPlan>(sent).unwrap(), plan);

        follower
            .ready(12, "http://[2600::d]:41000".into(), vec!["GPU-12".into()])
            .await
            .unwrap();
        poll_until(&mut remote, |remote| !remote.ready.is_empty()).await;
        assert_eq!(
            remote.take_ready(12),
            Some(("http://[2600::d]:41000".into(), vec!["GPU-12".into()]))
        );

        let mut followers = remote.into_followers();
        drop(follower);
        let reason = follower_lost(followers.as_mut()).await;
        assert!(reason.starts_with("pipeline node 1 failed"), "{reason}");
    }

    #[tokio::test]
    async fn nodes_with_too_few_stages_receive_the_refusal_reason() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut remote =
            RemoteStages::start(listener, info(0, 8), 16, &shared(), deadline).unwrap();
        let follower = tokio::spawn(async move {
            Leader::join(&address, &info(1, 7), deadline, Liveness::default()).await
        });
        let error = loop {
            match remote.poll().await {
                Ok(()) => tokio::time::sleep(Duration::from_millis(5)).await,
                Err(error) => break error,
            }
        };
        assert!(error.contains("run [8, 7] stages, 15 in all"), "{error}");
        let Err(refusal) = follower.await.unwrap() else {
            panic!("the follower learns why");
        };
        assert!(refusal.contains("15 in all"), "{refusal}");
    }

    #[tokio::test]
    async fn without_followers_nothing_is_lost() {
        let lost = tokio::time::timeout(Duration::from_millis(50), follower_lost(None)).await;
        assert!(lost.is_err());
    }

    /// A leader running stages 0-13 and a follower joined with stages 14-15.
    async fn joined_follower() -> (RemoteStages, Leader) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut remote =
            RemoteStages::start(listener, info(0, 14), 16, &shared(), deadline).unwrap();
        let joining = tokio::spawn(async move {
            Leader::join(&address, &info(1, 2), deadline, Liveness::default()).await
        });
        poll_until(&mut remote, |remote| remote.followers.is_some()).await;
        (remote, joining.await.unwrap().unwrap())
    }

    async fn wait_for_file(path: &Path) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !path.exists() {
            assert!(Instant::now() < deadline, "{} was written", path.display());
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    #[tokio::test]
    async fn a_follower_relays_its_stages_files_and_writes_the_agreed_plan() {
        let (mut remote, mut leader) = joined_follower().await;
        let stages = leader.first_stage..leader.first_stage + 2;
        assert_eq!(stages, 14..16);
        let run = std::env::temp_dir().join(format!("mach-pp-relay-test-{}", std::process::id()));
        create_run_directory(&run).unwrap();
        let relay = tokio::spawn({
            let run = run.clone();
            async move {
                // Each stage runs on two of the node's GPUs.
                let devices = [["GPU-a", "GPU-b"], ["GPU-c", "GPU-d"]]
                    .map(|stage| stage.map(str::to_string).to_vec());
                let deadline = Instant::now() + Duration::from_secs(10);
                let started =
                    bring_up(&mut leader, &mut [], &run, &stages, &devices, deadline).await;
                // The connection outlives bring-up, as it does in `run_follower`.
                (started, leader)
            }
        });

        for stage in 14..16 {
            let huge_pages = u32::try_from(stage).unwrap();
            write_json(
                &run.join(format!("capacity-{stage}.json")),
                &proposal(huge_pages),
            )
            .unwrap();
        }
        poll_until(&mut remote, |remote| remote.proposals.len() == 2).await;
        assert_eq!(remote.take_proposal(14), Some(proposal(14)));
        assert_eq!(remote.take_proposal(15), Some(proposal(15)));

        let plan = AgreedPlan {
            leaves: vec![],
            huge_pages: 3,
            stage_huge_bytes: vec![1 << 20; 16],
        };
        remote.agreed(&plan).await.unwrap();
        // The follower's stages wait on this file before they allocate.
        let agreed = run.join(AGREED_PLAN_FILE);
        wait_for_file(&agreed).await;
        assert_eq!(read_json::<AgreedPlan>(&agreed).unwrap(), plan);

        for stage in 14..16 {
            let endpoint = format!("http://10.0.0.2:{stage}");
            write_json(
                &run.join(format!("ready-{stage}.json")),
                &Ready { endpoint },
            )
            .unwrap();
        }
        poll_until(&mut remote, |remote| remote.ready.len() == 2).await;
        assert_eq!(
            remote.take_ready(14),
            Some((
                "http://10.0.0.2:14".into(),
                vec!["GPU-a".into(), "GPU-b".into()]
            ))
        );
        assert_eq!(
            remote.take_ready(15),
            Some((
                "http://10.0.0.2:15".into(),
                vec!["GPU-c".into(), "GPU-d".into()]
            ))
        );
        let (started, _leader) = relay.await.unwrap();
        assert_eq!(started, Ok(true), "every stage is ready");
        std::fs::remove_dir_all(run).unwrap();
    }

    #[tokio::test]
    async fn a_serving_follower_stops_when_the_leader_ends_the_replica_or_is_lost() {
        let never = std::future::pending::<()>;
        let (remote, leader) = joined_follower().await;
        let served = tokio::spawn(serve(leader, vec![], 14, Duration::from_secs(5), never()));
        let followers = remote.into_followers().unwrap();
        followers.shutdown(Duration::from_secs(5)).await;
        assert_eq!(served.await.unwrap(), Ok(()));

        let (remote, leader) = joined_follower().await;
        let served = tokio::spawn(serve(leader, vec![], 14, Duration::from_secs(5), never()));
        drop(remote);
        let error = served.await.unwrap().unwrap_err();
        assert!(error.contains("pipeline leader lost"), "{error}");
    }

    /// A rollout stops every node at once: a follower asked to stop keeps
    /// serving until the leader has drained its stages.
    #[tokio::test]
    async fn a_follower_asked_to_stop_serves_until_the_leaders_drain() {
        let (remote, leader) = joined_follower().await;
        let (stop, stop_requested) = tokio::sync::oneshot::channel::<()>();
        let served = tokio::spawn(serve(
            leader,
            vec![],
            14,
            Duration::from_secs(5),
            async move {
                let _ = stop_requested.await;
            },
        ));
        stop.send(()).unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!served.is_finished(), "the leader has not drained yet");
        remote
            .into_followers()
            .unwrap()
            .shutdown(Duration::from_secs(5))
            .await;
        assert_eq!(served.await.unwrap(), Ok(()));
    }

    /// A follower asked to stop keeps its stages up until the leader has
    /// drained them, and no longer than its drain budget.
    #[tokio::test]
    async fn a_follower_asked_to_stop_waits_for_the_leaders_drain() {
        let (remote, leader) = joined_follower().await;
        let waiting = tokio::spawn(wait_for_leader(leader, Duration::from_secs(5)));
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!waiting.is_finished(), "the leader has not drained yet");
        remote
            .into_followers()
            .unwrap()
            .shutdown(Duration::from_secs(5))
            .await;
        assert_eq!(waiting.await.unwrap(), Ok(()));

        let (_remote, leader) = joined_follower().await;
        let started = Instant::now();
        assert_eq!(
            wait_for_leader(leader, Duration::from_millis(200)).await,
            Ok(())
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "the budget ends the wait"
        );
    }
}
