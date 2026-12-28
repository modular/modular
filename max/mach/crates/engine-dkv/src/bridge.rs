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
//! Convert mach's KV device-buffer descriptors into a dKV
//! [`ConnectorConfig`](dkv_connector::ConnectorConfig) and construct +
//! handshake ONE per-group connector. A hybrid model builds one connector per
//! KV cache group (each registers its own group's device tensor); a
//! single-full-attention model builds exactly one. Gated behind the `dkv`
//! feature (links native `libnixl` and the `dkv-*` graph).

use std::sync::{Arc, atomic::AtomicBool};

use dkv_connector::{
    AdmissionBudget, BufferUnit, ByteRun, Connector, ConnectorConfig, ConnectorError,
    DEFAULT_ADMISSION_TIMEOUT, FabricAgent, FabricHandle, GroupSpec, RealAgent, RealDialer,
    RealRpc, Region, Result, ShardBuffers, SplitHandle, TransferAgent, UnitSlice,
    connect_rpc_client, reserve_free_port,
};
use dkv_fabric::Fabric;
use dkv_memxfer::{Agent, AgentConfig, MemoryType, TransferOp, TransferStatus};
use uuid::Uuid;

use crate::{DkvControlPlane, DkvDeviceBuffers, DkvShareGroup, DkvSlicedRead};

/// Boot check of an arena layout, before any registration or handshake: it
/// needs the engine's shared fabric (without it each group would register its
/// overlapping units in an agent of its own, [`DkvAgent::Own`]). A per-tensor
/// layout (no arena) passes.
///
/// An arena spanning several CUDA VMM mappings is not refused here: the
/// connector detects the split unit itself, serves a co-located dKV over
/// its same-host path without NIXL, and refuses only NIXL transfers into the
/// VRAM, naming `UCX_CUDA_COPY_REG_WHOLE_ALLOC=off` and
/// `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM=0`.
///
/// # Errors
///
/// [`ConnectorError::Config`] naming the cause and the remedy.
pub fn check_arena_bring_up(buffers: &DkvDeviceBuffers, fabric_present: bool) -> Result<()> {
    if buffers.has_arena() && !fabric_present {
        return Err(ConnectorError::Config(
            engine_kv::ArenaRegistrationError::NoFabric.to_string(),
        ));
    }
    Ok(())
}

/// Registers the device memory with `fabric`, before any group's connector
/// handshakes: first the whole arena of every device (once per device), then
/// every unit.
///
/// A handshake publishes the fabric's metadata, and a range registered after
/// that warns as unreachable by peers that took the blob. `dkv-fabric` no-ops a
/// range covered by an existing registration but rejects a range registered
/// before its container, and the leaf units of an arena layout overlap one
/// another (each spans `[N - d_l, N + M*H)`), so the arena goes first and the
/// units are then no-ops. A per-tensor layout has no arena and each unit is a
/// whole `kv_blocks` tensor, the range P/D registers too.
///
/// # Errors
///
/// A device ordinal past `u32`, or the fabric's registration error.
pub(crate) fn register_on_fabric(fabric: &Fabric, buffers: &DkvDeviceBuffers) -> Result<()> {
    let ordinal = |id: u64| {
        u32::try_from(id)
            .map_err(|_| ConnectorError::Config(format!("device {id} is not a CUDA ordinal")))
    };
    for arena in &buffers.arenas {
        fabric.ensure_vram_registered(ordinal(arena.device_id)?, arena.ptr, arena.len)?;
    }
    for shard in buffers.groups.iter().flat_map(|group| &group.shards) {
        let device = ordinal(shard.device_id)?;
        for unit in &shard.units {
            fabric.ensure_vram_registered(device, unit.ptr, unit.len)?;
        }
    }
    Ok(())
}

/// Convert mach's KV device buffers into a dKV [`ConnectorConfig`] for the
/// connector serving `group_index`. The connector registers THAT group's
/// device buffers and per-page stride (so it addresses its own device tensor),
/// while still advertising every group's slab geometry so the server sizes one
/// consistent slab across the per-group connectors that share this replica's
/// store identity. Finally [`ConnectorConfig::validate`]s the slab-geometry
/// invariants.
///
/// # Errors
///
/// Returns [`ConnectorError::Config`] if `buffers` fails
/// [`DkvDeviceBuffers::validate`] (zero-page or non-byte-contiguous group, or
/// `group_ids` parity), if `group_index` is out of range, or if the derived
/// geometry fails [`ConnectorConfig::validate`].
pub fn to_connector_config(
    buffers: &DkvDeviceBuffers,
    control_plane: &DkvControlPlane,
    group_index: usize,
) -> Result<ConnectorConfig> {
    // Reject a malformed descriptor with an error rather than panicking:
    // validates every group's page count / byte-contiguity and the group_ids
    // parity, so the per-group divide and index below are safe by construction.
    // A geometry failure is an operator misconfiguration, not a transient miss,
    // so log it at error level here; the returned `Config` error is still the
    // caller's to propagate (and decide bring-up recovery from).
    if let Err(e) = buffers.validate(control_plane) {
        tracing::error!(error = %e, "dKV device-buffer geometry invalid");
        return Err(ConnectorError::Config(format!(
            "dKV device-buffer geometry invalid: {e}"
        )));
    }

    let group = buffers.groups.get(group_index).ok_or_else(|| {
        ConnectorError::Config(format!(
            "dKV group index {group_index} out of range for {} groups",
            buffers.groups.len()
        ))
    })?;

    // One `ShardBuffers` per tensor-parallel shard; a single-device group has
    // exactly one. The connector derives `tp_degree` from this vec and requires
    // every shard to present the same per-page stride.
    // Every unit lies inside its device's arena, so the connector copies it
    // through views of the arena's buffer. `validate` put an arena under every
    // shard of an arena layout, and `replica_buffers` gives each one the
    // engine's buffer. A unit left without one, from an arena built from an
    // address or a layout without arenas as tests use, copies only on the
    // CUDA backend: the driver backend refuses it when the connector opens
    // its device, before the handshake registers anything.
    let device_buffers = group
        .shards
        .iter()
        .map(|shard| {
            let memory = buffers
                .arenas
                .iter()
                .find(|arena| arena.device_id == shard.device_id)
                .and_then(|arena| arena.memory.clone());
            ShardBuffers {
                device_id: shard.device_id,
                units: shard
                    .units
                    .iter()
                    .map(|u| BufferUnit {
                        ptr: u.ptr,
                        len: u.len,
                        memory: memory.clone(),
                    })
                    .collect(),
            }
        })
        .collect();

    let groups = advertised_groups(buffers, control_plane);

    let mut cfg = ConnectorConfig::new(control_plane.block_store_endpoint.clone(), device_buffers);
    cfg.page_size = buffers.page_size;
    // Per-page stride of THIS group's device tensor the connector reads and
    // writes (a hybrid model's classes differ in page count).
    cfg.total_num_pages = group.total_num_pages;
    if control_plane.tp_degree != 0 {
        cfg.tp_degree = control_plane.tp_degree;
    }
    // Per leaf under an arena layout (MLA latent, indexer K), the model-wide
    // flag otherwise.
    cfg.is_mla = control_plane
        .group_replicated
        .get(group_index)
        .copied()
        .unwrap_or(control_plane.is_mla);
    // see `DkvControlPlane::under_overlap`
    cfg.order_loads_after_compute = !control_plane.under_overlap;
    cfg.sequence_major_striping = control_plane.sequence_major_striping;
    cfg.page_manager_page_bytes = control_plane.page_manager_page_bytes;
    // Name the group this connector owns so its siblings on the same GPU hold
    // distinct owner slots in dKV's agent table. Without it every per-group
    // connector presents one identity and each handshake reads as the previous
    // sibling restarting, which displaces its live registration. Indexing
    // through `get` leaves the connector's single-group default in place for a
    // model that declares no groups, and keeps this off a panic path without
    // depending on the validator several statements above.
    if let Some(&group_id) = control_plane.group_ids.get(group_index) {
        cfg.owner_group_id = group_id;
    }
    cfg.tenant_id.clone_from(&control_plane.tenant_id);
    // Tenant identity/sizing: without the GPU fields the server clamps
    // tenant_gpu_count to 1 and undersizes a TP>1 tenant's store region.
    cfg.kv_config_hash = control_plane.kv_config_hash;
    cfg.tenant_gpu_count = control_plane.tenant_gpu_count;
    cfg.tenant_gpu_device_ids
        .clone_from(&control_plane.tenant_gpu_device_ids);
    cfg.groups = groups;
    cfg.compute_streams
        .clone_from(&control_plane.compute_streams);
    // Left at the connector's default when unset, which is the only bound
    // available otherwise: dKV's advertised reader-lease deadline can shorten
    // this but never lengthen it.
    if let Some(plan_ttl) = control_plane.plan_ttl {
        cfg.plan_ttl = plan_ttl;
    }
    cfg.overlap_peer_lookups = control_plane.overlap_peer_lookups;
    if let Some(slices) = &control_plane.sliced_read {
        read_slices(&mut cfg, slices, group_index)?;
    }
    cfg.validate()?;
    Ok(cfg)
}

/// Slab-sizing group list: every group's (`GroupId` discriminant, block
/// bytes). Left empty for the single full-attention default. Block bytes are
/// per-shard, and every shard shares the same stride, so read shard 0. Each
/// group's per-page stride uses its own `total_num_pages` (a hybrid model's
/// classes differ in page count).
fn advertised_groups(
    buffers: &DkvDeviceBuffers,
    control_plane: &DkvControlPlane,
) -> Vec<GroupSpec> {
    if control_plane.group_ids.is_empty() {
        return Vec::new();
    }
    buffers
        .groups
        .iter()
        .enumerate()
        .map(|(gi, g)| {
            let shard_bytes = g
                .shards
                .first()
                .map_or(0, |s| s.units.iter().map(|u| u.len).sum::<usize>());
            let block_bytes = (shard_bytes / g.total_num_pages) as u64;
            // Index `group_ids` by position: `groups` is dense and in group
            // order, so the iteration index IS the group index. This is the
            // one place the control plane's parallel `group_ids` /
            // `group_recencies` lists are joined; past it the triple
            // travels as a `GroupSpec`.
            GroupSpec {
                id: control_plane.group_ids[gi],
                block_bytes,
                recency: control_plane.group_recencies.get(gi).copied().unwrap_or(0),
            }
        })
        .collect()
}

/// The groups the share of connectors over `buffers` advertises, which a
/// reader of that share presents at its read-only attach.
#[must_use]
pub fn share_groups(
    buffers: &DkvDeviceBuffers,
    control_plane: &DkvControlPlane,
) -> Vec<DkvShareGroup> {
    advertised_groups(buffers, control_plane)
        .into_iter()
        .map(|group| DkvShareGroup {
            id: group.id,
            block_bytes: group.block_bytes,
            recency: group.recency,
        })
        .collect()
}

/// Makes `cfg` a sliced reader of the writer's group `group_index`. It
/// advertises every group of the writer's share, which the read-only attach
/// checks against the share, and lands only the group's runs of each block in
/// its own pages.
fn read_slices(cfg: &mut ConnectorConfig, read: &DkvSlicedRead, group_index: usize) -> Result<()> {
    if read.runs.len() != cfg.groups.len() || read.writer_groups.len() < cfg.groups.len() {
        return Err(ConnectorError::Config(format!(
            "{} sliced groups for {} groups of this reader and {} of the writer's share",
            read.runs.len(),
            cfg.groups.len(),
            read.writer_groups.len()
        )));
    }
    if (cfg.groups.iter().zip(&read.writer_groups)).any(|(own, writer)| own.id != writer.id) {
        return Err(ConnectorError::Config(
            "a sliced reader's groups must be the writer's leading groups".to_owned(),
        ));
    }
    let writer_stride = usize::try_from(read.writer_groups[group_index].block_bytes)
        .map_err(|e| ConnectorError::Config(format!("a writer block exceeds usize: {e}")))?;
    cfg.groups = (read.writer_groups.iter())
        .map(|group| GroupSpec {
            id: group.id,
            block_bytes: group.block_bytes,
            recency: group.recency,
        })
        .collect();
    cfg.reader_only = true;
    cfg.slices = Some(vec![UnitSlice {
        writer_stride,
        runs: read.runs[group_index]
            .iter()
            .map(|run| ByteRun {
                source: run.source,
                destination: run.destination,
                len: run.len,
            })
            .collect(),
    }]);
    cfg.partial_slices = read.partial;
    Ok(())
}

/// Checks that `reads`, the sliced reads of a gathering engine's readers,
/// together land every byte of each group's page exactly once. `page_bytes[g]`
/// is the data bytes of group `g`'s page, its padding excluded, which no
/// writer fills. A read names the leading groups it reads.
///
/// # Errors
/// A writer block that exceeds `usize`, an empty run, a run outside the
/// writer's block or the engine's page, or a group whose runs leave a byte
/// unwritten or write one twice.
pub fn check_gather_tiles(page_bytes: &[usize], reads: &[&DkvSlicedRead]) -> Result<()> {
    let slices: Vec<Vec<UnitSlice>> = (reads.iter())
        .map(|read| {
            (read.runs.iter().zip(&read.writer_groups))
                .map(|(runs, writer)| {
                    let writer_stride = usize::try_from(writer.block_bytes).map_err(|e| {
                        ConnectorError::Config(format!("a writer block exceeds usize: {e}"))
                    })?;
                    Ok(UnitSlice {
                        writer_stride,
                        runs: (runs.iter())
                            .map(|run| ByteRun {
                                source: run.source,
                                destination: run.destination,
                                len: run.len,
                            })
                            .collect(),
                    })
                })
                .collect::<Result<_>>()
        })
        .collect::<Result<_>>()?;
    let readers: Vec<&[UnitSlice]> = slices.iter().map(Vec::as_slice).collect();
    dkv_connector::check_slices_tile(page_bytes, &readers)
}

/// The NIXL agent a group's connector posts through.
///
/// An engine with a P/D role shares one fabric between dKV and its own KV
/// transfers ([`FabricAgent`]). A dKV-only engine gives each group an agent of
/// its own ([`RealAgent`]), so a P/D fault cannot reach an engine that serves
/// no P/D traffic.
pub enum DkvAgent {
    Own(RealAgent),
    Shared(FabricAgent),
}

/// A transfer created by a [`DkvAgent`], of the matching kind.
pub enum DkvTransfer {
    Own(SplitHandle),
    Shared(FabricHandle),
}

impl TransferAgent for DkvAgent {
    type Handle = DkvTransfer;

    fn active_plugin(&self) -> Option<&str> {
        match self {
            Self::Own(agent) => agent.active_plugin(),
            Self::Shared(agent) => agent.active_plugin(),
        }
    }

    fn register_memory(
        &self,
        addr: usize,
        len: usize,
        mem_type: MemoryType,
        device_id: u64,
    ) -> Result<()> {
        match self {
            Self::Own(agent) => agent.register_memory(addr, len, mem_type, device_id),
            Self::Shared(agent) => agent.register_memory(addr, len, mem_type, device_id),
        }
    }

    fn local_metadata(&self) -> Result<Vec<u8>> {
        match self {
            Self::Own(agent) => agent.local_metadata(),
            Self::Shared(agent) => agent.local_metadata(),
        }
    }

    fn load_remote_metadata(&self, metadata: &[u8]) -> Result<String> {
        match self {
            Self::Own(agent) => agent.load_remote_metadata(metadata),
            Self::Shared(agent) => agent.load_remote_metadata(metadata),
        }
    }

    fn invalidate_remote_metadata(&self, remote_agent: &str) -> Result<()> {
        match self {
            Self::Own(agent) => agent.invalidate_remote_metadata(remote_agent),
            Self::Shared(agent) => agent.invalidate_remote_metadata(remote_agent),
        }
    }

    fn retire_restarted_remote(&self, remote_agent: &str) -> Result<()> {
        match self {
            Self::Own(agent) => agent.retire_restarted_remote(remote_agent),
            Self::Shared(agent) => agent.retire_restarted_remote(remote_agent),
        }
    }

    fn create_transfer(
        &self,
        local: &[Region],
        remote: &[Region],
        peer: &str,
        op: TransferOp,
    ) -> Result<DkvTransfer> {
        match self {
            Self::Own(agent) => agent
                .create_transfer(local, remote, peer, op)
                .map(DkvTransfer::Own),
            Self::Shared(agent) => agent
                .create_transfer(local, remote, peer, op)
                .map(DkvTransfer::Shared),
        }
    }

    fn post(&self, handle: &mut DkvTransfer) -> Result<()> {
        match (self, handle) {
            (Self::Own(agent), DkvTransfer::Own(handle)) => agent.post(handle),
            (Self::Shared(agent), DkvTransfer::Shared(handle)) => agent.post(handle),
            _ => Err(foreign_transfer()),
        }
    }

    fn status(&self, handle: &DkvTransfer) -> Result<TransferStatus> {
        match (self, handle) {
            (Self::Own(agent), DkvTransfer::Own(handle)) => agent.status(handle),
            (Self::Shared(agent), DkvTransfer::Shared(handle)) => agent.status(handle),
            _ => Err(foreign_transfer()),
        }
    }

    fn splits_by_device(&self) -> bool {
        match self {
            Self::Own(agent) => agent.splits_by_device(),
            Self::Shared(agent) => agent.splits_by_device(),
        }
    }

    fn registers_per_device(&self) -> bool {
        match self {
            Self::Own(agent) => agent.registers_per_device(),
            Self::Shared(agent) => agent.registers_per_device(),
        }
    }
}

fn foreign_transfer() -> ConnectorError {
    ConnectorError::TransferFailed("the transfer was created by another kind of agent".to_owned())
}

/// A group's own NIXL agent: a unique name and an ephemeral listener port, so
/// the per-group connectors of one replica (and data-parallel replicas) do not
/// collide.
fn own_agent(config: &mut ConnectorConfig) -> Result<RealAgent> {
    // A zero listen_port maps to NIXL's fixed 8888, which collides across
    // in-process connectors; reserve an ephemeral port unless one is pinned.
    if config.listen_port == 0 {
        config.listen_port = reserve_free_port().map_err(|e| {
            ConnectorError::Config(format!("failed to reserve NIXL listener port: {e}"))
        })?;
    }
    // Must precede `Agent::new`: backend selection is what dlopens the plugin.
    // An unset `MODULAR_NIXL_TRANSFER_BACKEND` fails here, naming the variable,
    // because a failed bring-up is non-fatal and this string is all an
    // operator gets to explain why the tier vanished.
    let backend =
        dkv_fabric::prepare_transport(None).map_err(|e| ConnectorError::Config(e.to_string()))?;
    let agent = Agent::new(AgentConfig::new(
        format!("dkv-connector-{}", Uuid::new_v4()),
        config.listen_port,
        config.num_workers,
        backend,
    ))?;
    Ok(RealAgent(agent))
}

/// How a connector's bring-up treats dKV's admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Handshake {
    /// Retries a refusal within [`DEFAULT_ADMISSION_TIMEOUT`], then fails.
    Wait,
    /// Handshakes within the admission budget as `Wait` does, except that a
    /// `NotReady` refusal comes up degraded at once; its heartbeat poller's
    /// reconnect admits it later.
    Defer,
    /// Comes up degraded without a handshake, for the poller to admit, once
    /// dKV has already deferred another connector of the engine.
    AlreadyDeferred,
}

/// Construct and `ExchangeMetadata`-handshake the dKV connector serving
/// `group_index`, returning it ready for `load`/`offload`. With `fabric` it
/// posts through the engine's shared NIXL fabric, so every group's connector
/// and P/D disaggregation use one agent per GPU and register each KV tensor
/// once; without, it builds an agent of its own. The caller owns the connector
/// and its runtime; heartbeat/reconnection are not wired here.
///
/// # Panics
///
/// Under the same conditions as [`to_connector_config`].
///
/// # Errors
///
/// If config validation, agent creation, RPC connect, or the handshake fails.
pub async fn connect(
    buffers: &DkvDeviceBuffers,
    control_plane: &DkvControlPlane,
    group_index: usize,
    fabric: Option<&Arc<Fabric>>,
) -> Result<Connector<RealRpc, DkvAgent>> {
    connect_with(
        buffers,
        control_plane,
        group_index,
        fabric,
        Handshake::Wait,
        None,
    )
    .await
}

/// [`connect`] under `handshake`. A connector that returns degraded is one
/// whose admission was deferred. Under [`Handshake::AlreadyDeferred`],
/// `leader` is the health flag of the replica's connector that drives the
/// admission, `None` for that connector itself.
pub(crate) async fn connect_with(
    buffers: &DkvDeviceBuffers,
    control_plane: &DkvControlPlane,
    group_index: usize,
    fabric: Option<&Arc<Fabric>>,
    handshake: Handshake,
    leader: Option<Arc<AtomicBool>>,
) -> Result<Connector<RealRpc, DkvAgent>> {
    let mut config = to_connector_config(buffers, control_plane, group_index)?;
    config.defer_admission = handshake != Handshake::Wait;
    let agent = match fabric {
        Some(fabric) => {
            // The fabric posts one NIXL request per device, which the P/D test
            // bed validated for a multi-GPU replica's offloads.
            config.split_nixl_offloads = true;
            DkvAgent::Shared(FabricAgent::new(Arc::clone(fabric)))
        }
        None => DkvAgent::Own(own_agent(&mut config)?),
    };

    let rpc = RealRpc::new(connect_rpc_client(config.block_store_endpoint.clone()).await?);

    let mut connector = Connector::new_with(config, rpc, agent);
    // Remote peers a cache hint names dial through this, each on its own
    // control client (CLIN-1625). Without it `attach_prologue` refuses every
    // attach, so a hint could name a peer that never becomes reachable and the
    // round would always fall back to the co-located dKV.
    connector.set_peer_dialer(RealDialer);
    // Pin releases and registers settle on the connector's worker: inline, a
    // dKV restart holds the engine step on them.
    connector.settle_in_background();

    if handshake == Handshake::AlreadyDeferred {
        connector.defer_handshake(leader).await?;
        return Ok(connector);
    }

    // Retry a refusal for want of room rather than failing startup on it. dKV
    // refuses admission when the node has no free slice or no free bytes yet,
    // and both clear once a departed tenant's pages drain, so a single attempt
    // here would crashloop this replica against a condition that resolves
    // itself. `retriable` already distinguishes that from a config or protocol
    // fault, which still fails immediately. An attempt after a transport
    // failure goes out on a rebuilt control client, because the socket never
    // redials and a dKV that restarted mid-admission is only reached afresh.
    // Under `Handshake::Defer` the handshake comes up degraded on a refusal
    // for room instead, so only a dKV that is down or restarting retries here.
    let mut budget = AdmissionBudget::new(DEFAULT_ADMISSION_TIMEOUT);
    loop {
        let err = match connector.handshake_reconnecting().await {
            Ok(()) => return Ok(connector),
            Err(e) => e,
        };
        let Some(delay) = budget.after_failure(err.retriable()) else {
            return Err(err);
        };
        tracing::warn!(
            %err,
            attempt = budget.failures(),
            ?delay,
            "dKV admission refused; retrying within the admission budget"
        );
        tokio::time::sleep(delay).await;
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use std::{collections::HashMap, sync::Arc, time::Duration};

    use dkv_connector::{
        ByteRun, DEFAULT_OWNER_GROUP, FabricAgent, GroupSpec, TransferAgent, UnitSlice,
    };
    use dkv_fabric::{
        NIXL_BACKEND_ENV, Topology,
        testing::{self as fabric_testing, FakeEvent},
    };
    use dkv_memxfer::MemoryType;

    use super::{check_gather_tiles, register_on_fabric, to_connector_config};
    use crate::{
        DkvBufferUnit, DkvByteRun, DkvControlPlane, DkvDeviceBuffers, DkvGroupBuffers,
        DkvShardBuffers, DkvShareGroup, DkvSlicedRead,
    };

    fn unit(ptr: usize, len: usize) -> DkvBufferUnit {
        DkvBufferUnit { ptr, len }
    }

    fn shard(device_id: u64, units: Vec<DkvBufferUnit>) -> DkvShardBuffers {
        DkvShardBuffers { device_id, units }
    }

    /// Loads wait behind the compute stream except under the overlap loop,
    /// where that stream already carries the next forward pass.
    #[test]
    fn loads_are_ordered_after_compute_except_under_overlap() {
        let buffers = one_group(vec![shard(0, vec![unit(0x1000, 4096)])]);
        let mut cp = plane();
        assert!(
            to_connector_config(&buffers, &cp, 0)
                .unwrap()
                .order_loads_after_compute
        );
        cp.under_overlap = true;
        assert!(
            !to_connector_config(&buffers, &cp, 0)
                .unwrap()
                .order_loads_after_compute
        );
    }

    /// Offloads keep rotating across the regions unless the engine opted in
    /// to sequence-major striping.
    #[test]
    fn the_striping_flag_reaches_connector_config() {
        let buffers = one_group(vec![shard(0, vec![unit(0x1000, 4096)])]);
        let mut cp = plane();
        assert!(
            !to_connector_config(&buffers, &cp, 0)
                .unwrap()
                .sequence_major_striping
        );
        cp.sequence_major_striping = true;
        assert!(
            to_connector_config(&buffers, &cp, 0)
                .unwrap()
                .sequence_major_striping
        );
    }

    /// The control plane's computed page reaches the connector unchanged.
    #[test]
    fn the_declared_page_reaches_connector_config() {
        let buffers = one_group(vec![shard(0, vec![unit(0x1000, 4096)])]);
        let mut cp = plane();
        assert_eq!(
            to_connector_config(&buffers, &cp, 0)
                .unwrap()
                .page_manager_page_bytes,
            None
        );
        cp.page_manager_page_bytes = Some(4_608);
        assert_eq!(
            to_connector_config(&buffers, &cp, 0)
                .unwrap()
                .page_manager_page_bytes,
            Some(4_608)
        );
    }

    /// Every group's tensors register on the fabric before a handshake, so a
    /// connector's own registration of its group's tensor is then a no-op and
    /// no group registers after the fabric's metadata went out.
    #[test]
    fn every_groups_buffers_register_on_the_fabric_up_front() {
        let (fabric, fakes) =
            fabric_testing::fabric(&[0, 1], Topology::PerDevice, Some("LIBFABRIC")).unwrap();
        let group = |base: usize| DkvGroupBuffers {
            total_num_pages: 4,
            shards: vec![
                shard(0, vec![unit(base, 4096)]),
                shard(1, vec![unit(base + 0x10_0000, 4096)]),
            ],
        };
        let buffers = DkvDeviceBuffers {
            page_size: 16,
            arenas: Vec::new(),
            groups: vec![group(0x1000), group(0x2000)],
        };
        let registrations = || {
            fakes
                .events()
                .into_iter()
                .filter(|e| matches!(e, FakeEvent::Register { .. }))
                .count()
        };

        register_on_fabric(&fabric, &buffers).unwrap();
        assert_eq!(registrations(), 4, "two groups on two devices");

        let agent = FabricAgent::new(Arc::clone(&fabric));
        agent
            .register_memory(0x2000 + 0x10_0000, 4096, MemoryType::Vram, 1)
            .unwrap();
        assert_eq!(
            registrations(),
            4,
            "group 1's connector registers nothing new"
        );
    }

    /// One group over `shards`, 4 pages, arbitrary page size.
    fn one_group(shards: Vec<DkvShardBuffers>) -> DkvDeviceBuffers {
        DkvDeviceBuffers {
            page_size: 16,
            arenas: Vec::new(),
            groups: vec![DkvGroupBuffers {
                total_num_pages: 4,
                shards,
            }],
        }
    }

    fn plane() -> DkvControlPlane {
        DkvControlPlane::new_with(
            "ipc:///tmp/dkv.sock".to_owned(),
            "tenant-test".to_owned(),
            HashMap::new(),
            vec![0],
        )
    }

    #[test]
    fn single_shard_maps_one_shard_buffer() {
        let bufs = one_group(vec![shard(0, vec![unit(0x1000, 4096)])]);

        let cfg = to_connector_config(&bufs, &plane(), 0).expect("valid geometry");

        assert_eq!(cfg.device_buffers.len(), 1);
        assert_eq!(cfg.device_buffers[0].device_id, 0);
        assert_eq!(cfg.device_buffers[0].units[0].ptr, 0x1000);
        assert_eq!(cfg.device_buffers[0].units[0].len, 4096);
        assert_eq!(cfg.page_size, 16);
        assert_eq!(cfg.total_num_pages, 4);
        // tp_degree left at 0 in the control plane, so the connector derives it
        // from the registered shard count.
        assert_eq!(cfg.tp_degree, 1);
        assert_eq!(cfg.block_store_endpoint, "ipc:///tmp/dkv.sock");
    }

    #[test]
    fn tensor_parallel_maps_one_shard_per_device() {
        let bufs = one_group(vec![
            shard(0, vec![unit(0x1000, 4096)]),
            shard(1, vec![unit(0x9000, 4096)]),
        ]);
        let mut cp = plane();
        cp.tp_degree = 2;

        let cfg = to_connector_config(&bufs, &cp, 0).expect("valid TP geometry");

        assert_eq!(cfg.tp_degree, 2);
        let ids: Vec<u64> = cfg.device_buffers.iter().map(|s| s.device_id).collect();
        assert_eq!(ids, vec![0, 1]);
    }

    #[test]
    fn tenant_identity_and_gpu_sizing_are_threaded_through() {
        let bufs = one_group(vec![
            shard(0, vec![unit(0x1000, 4096)]),
            shard(1, vec![unit(0x9000, 4096)]),
        ]);
        let mut cp = DkvControlPlane::new_with(
            "ipc:///tmp/dkv.sock".to_owned(),
            "tenant-test".to_owned(),
            HashMap::new(),
            vec![0, 1],
        );
        cp.tp_degree = 2;
        cp.kv_config_hash = 0xfeed_face_dead_beef;

        let cfg = to_connector_config(&bufs, &cp, 0).expect("valid TP geometry");

        assert_eq!(cfg.tenant_id, "tenant-test");
        assert_eq!(cfg.kv_config_hash, 0xfeed_face_dead_beef);
        assert_eq!(cfg.tenant_gpu_count, 2);
        assert_eq!(cfg.tenant_gpu_device_ids, vec![0, 1]);
    }

    /// A stage's two leaves of 1024-byte pages, each a slice of a decoder's
    /// leaf, whose blocks are 4096 and 2048 bytes.
    #[test]
    fn a_sliced_read_reads_the_writers_blocks_into_each_groups_own_pages() {
        let group = |base: usize| DkvGroupBuffers {
            total_num_pages: 4,
            shards: vec![shard(0, vec![unit(base, 4096)])],
        };
        let bufs = DkvDeviceBuffers {
            page_size: 16,
            arenas: Vec::new(),
            groups: vec![group(0x1000), group(0x9000)],
        };
        let run = |source, destination| DkvByteRun {
            source,
            destination,
            len: 512,
        };
        let mut cp = plane();
        cp.group_ids = vec![1, 2];
        cp.kv_config_hash = 0x00de_c0de;
        let writer = |id, block_bytes| DkvShareGroup {
            id,
            block_bytes,
            recency: 1,
        };
        cp.sliced_read = Some(DkvSlicedRead {
            // The writer also holds a third group, a drafter's, which no stage
            // reads but its attach must still present.
            writer_groups: vec![writer(1, 4096), writer(2, 2048), writer(3, 512)],
            runs: vec![
                vec![run(512, 0), run(2560, 512)],
                vec![run(0, 0), run(1024, 512)],
            ],
            partial: false,
        });

        let cfg = to_connector_config(&bufs, &cp, 1).expect("a valid sliced reader");

        assert!(cfg.reader_only);
        assert_eq!(cfg.kv_config_hash, 0x00de_c0de);
        let blocks: Vec<(i32, u64)> = cfg.groups.iter().map(|g| (g.id, g.block_bytes)).collect();
        assert_eq!(
            blocks,
            [(1, 4096), (2, 2048), (3, 512)],
            "every group of the writer's share, at its blocks, not the 1024-byte pages"
        );
        assert_eq!(cfg.device_buffers[0].units[0].ptr, 0x9000);
        assert_eq!(
            cfg.slices,
            Some(vec![UnitSlice {
                writer_stride: 2048,
                runs: vec![
                    ByteRun {
                        source: 0,
                        destination: 0,
                        len: 512
                    },
                    ByteRun {
                        source: 1024,
                        destination: 512,
                        len: 512
                    },
                ],
            }])
        );

        assert!(!cfg.partial_slices, "a whole reader checks its own tiling");
        cp.sliced_read.as_mut().expect("slices").partial = true;
        let cfg = to_connector_config(&bufs, &cp, 1).expect("a valid partial reader");
        assert!(
            cfg.partial_slices,
            "a partial read reaches the connector, which then leaves the tiling to the gatherer"
        );
        cp.sliced_read.as_mut().expect("slices").partial = false;

        let read = cp.sliced_read.as_mut().expect("slices");
        read.writer_groups.swap(0, 1);
        assert!(
            to_connector_config(&bufs, &cp, 0).is_err(),
            "the reader's groups are the writer's leading ones"
        );
        let read = cp.sliced_read.as_mut().expect("slices");
        read.writer_groups.swap(0, 1);
        read.runs.pop();
        assert!(
            to_connector_config(&bufs, &cp, 0).is_err(),
            "each of the reader's groups needs its runs"
        );
    }

    /// Two stages' reads of one 1024-byte page, each 512 bytes of a 2048-byte
    /// writer block, tile it only when they cover each byte once.
    #[test]
    fn gathered_reads_must_tile_each_page_exactly_once() {
        let read = |source, destination, len| DkvSlicedRead {
            writer_groups: vec![DkvShareGroup {
                id: 1,
                block_bytes: 2048,
                recency: 1,
            }],
            runs: vec![vec![DkvByteRun {
                source,
                destination,
                len,
            }]],
            partial: true,
        };
        let (low, high) = (read(1024, 0, 512), read(0, 512, 512));
        assert!(check_gather_tiles(&[1024], &[&low, &high]).is_ok());
        let gap = read(0, 512, 256);
        assert!(
            check_gather_tiles(&[1024], &[&low, &gap]).is_err(),
            "a byte no stage writes"
        );
        let overlap = read(0, 256, 512);
        assert!(
            check_gather_tiles(&[1024], &[&low, &overlap]).is_err(),
            "a byte two stages write"
        );
        let outside = read(1792, 512, 512);
        assert!(
            check_gather_tiles(&[1024], &[&low, &outside]).is_err(),
            "a run past the writer's block"
        );
    }

    #[test]
    fn mismatched_shard_strides_are_rejected() {
        // Shard 1's unit is twice as long, so the per-page strides diverge and
        // the connector's validate() must reject the mapping.
        let bufs = one_group(vec![
            shard(0, vec![unit(0x1000, 4096)]),
            shard(1, vec![unit(0x9000, 8192)]),
        ]);

        assert!(to_connector_config(&bufs, &plane(), 0).is_err());
    }

    #[test]
    fn compute_streams_are_threaded_through() {
        let bufs = one_group(vec![shard(0, vec![unit(0x1000, 4096)])]);
        let mut streams = HashMap::new();
        streams.insert(0_u64, 0xdead_beef_u64);
        let cp = DkvControlPlane::new_with(
            "ipc:///tmp/dkv.sock".to_owned(),
            "tenant-test".to_owned(),
            streams,
            vec![0],
        );

        let cfg = to_connector_config(&bufs, &cp, 0).expect("valid geometry");

        assert_eq!(cfg.compute_stream(0), 0xdead_beef);
    }

    #[test]
    fn group_ids_populate_the_slab_list() {
        // Two groups; a hybrid keyspace emits one GroupSpec per group, where
        // block_bytes = shard bytes / total_num_pages. This plane states no
        // recencies, so each spec carries the inferred 0.
        let bufs = DkvDeviceBuffers {
            page_size: 16,
            arenas: Vec::new(),
            groups: vec![
                DkvGroupBuffers {
                    total_num_pages: 4,
                    shards: vec![shard(0, vec![unit(0x1000, 4096)])],
                },
                DkvGroupBuffers {
                    total_num_pages: 4,
                    shards: vec![shard(0, vec![unit(0x5000, 8192)])],
                },
            ],
        };
        let mut cp = plane();
        cp.group_ids = vec![1, 3];

        let cfg = to_connector_config(&bufs, &cp, 0).expect("valid geometry");

        assert_eq!(
            cfg.groups,
            vec![GroupSpec::inferred(1, 1024), GroupSpec::inferred(3, 2048)]
        );
    }

    /// `group_index` selects which group's device buffers and per-page stride
    /// the connector registers: a hybrid model whose group 0 is the
    /// sliding-window class builds the full-attention connector by passing that
    /// group's index, and gets that group's tensor and page count.
    #[test]
    fn group_index_selects_that_groups_buffers() {
        // Group 0 = sliding window (wire GroupId 2), group 1 = full attention (1).
        let bufs = DkvDeviceBuffers {
            page_size: 16,
            arenas: Vec::new(),
            groups: vec![
                DkvGroupBuffers {
                    total_num_pages: 2,
                    shards: vec![shard(0, vec![unit(0x5000, 8192)])],
                },
                DkvGroupBuffers {
                    total_num_pages: 4,
                    shards: vec![shard(0, vec![unit(0x1000, 4096)])],
                },
            ],
        };
        let mut cp = plane();
        cp.group_ids = vec![
            dkv_proto::GroupId::SlidingWindow as i32,
            dkv_proto::GroupId::FullAttention as i32,
        ];

        // Build the connector for group 1 (full attention).
        let cfg = to_connector_config(&bufs, &cp, 1).expect("valid geometry");

        // Registered the full-attention group (group 1): its ptr and page count.
        assert_eq!(cfg.device_buffers[0].units[0].ptr, 0x1000);
        assert_eq!(cfg.total_num_pages, 4);
        // Slab list still advertises both groups in group order (sliding window
        // 8192/2 = 4096, full attention 4096/4 = 1024).
        assert_eq!(
            cfg.groups,
            vec![GroupSpec::inferred(2, 4096), GroupSpec::inferred(1, 1024)]
        );
    }

    /// An operator-set plan TTL reaches the connector, and leaving it unset
    /// keeps the connector's own default.
    ///
    /// This is the only lever on that bound. dKV advertises a reader-lease
    /// deadline that can shorten the connector's `plan_ttl` but never lengthen
    /// it, so without this threading the built-in default is the ceiling and no
    /// operator change on either side can raise it. A hold longer than the bound
    /// expires every plan as a stale miss, with no error to say so.
    #[test]
    fn plan_ttl_threads_through_and_defaults_when_unset() {
        let bufs = DkvDeviceBuffers {
            page_size: 16,
            arenas: Vec::new(),
            groups: vec![DkvGroupBuffers {
                total_num_pages: 2,
                shards: vec![shard(0, vec![unit(0x5000, 8192)])],
            }],
        };

        let unset = to_connector_config(&bufs, &plane(), 0).expect("valid geometry");
        assert_eq!(
            unset.plan_ttl,
            dkv_connector::DEFAULT_PLAN_TTL,
            "an unset plan_ttl leaves the connector's default in place"
        );

        let mut cp = plane();
        cp.plan_ttl = Some(Duration::from_secs(45));
        let set = to_connector_config(&bufs, &cp, 0).expect("valid geometry");
        assert_eq!(
            set.plan_ttl,
            Duration::from_secs(45),
            "an operator-set plan_ttl is what the connector enforces"
        );
        assert_ne!(
            set.plan_ttl,
            dkv_connector::DEFAULT_PLAN_TTL,
            "and it is genuinely different from the default it replaced"
        );
    }

    /// The overlapped peer lookup reaches the connector only when asked for,
    /// so a launch without the flag keeps the serial lookup.
    #[test]
    fn overlap_peer_lookups_threads_through_and_defaults_off() {
        let bufs = one_group(vec![shard(0, vec![unit(0x1000, 4096)])]);
        let mut cp = plane();
        assert!(
            !to_connector_config(&bufs, &cp, 0)
                .unwrap()
                .overlap_peer_lookups
        );
        cp.overlap_peer_lookups = true;
        assert!(
            to_connector_config(&bufs, &cp, 0)
                .unwrap()
                .overlap_peer_lookups
        );
    }

    /// Each per-group connector names the group it owns, which is what keeps
    /// siblings on one GPU in distinct dKV owner slots. Without it every
    /// sibling's handshake reads as the previous one restarting, and dKV
    /// invalidates the live registration it displaces.
    #[test]
    fn owner_group_id_follows_the_group_index() {
        let bufs = DkvDeviceBuffers {
            page_size: 16,
            arenas: Vec::new(),
            groups: vec![
                DkvGroupBuffers {
                    total_num_pages: 2,
                    shards: vec![shard(0, vec![unit(0x5000, 8192)])],
                },
                DkvGroupBuffers {
                    total_num_pages: 4,
                    shards: vec![shard(0, vec![unit(0x1000, 4096)])],
                },
            ],
        };
        let mut cp = plane();
        cp.group_ids = vec![
            dkv_proto::GroupId::SlidingWindow as i32,
            dkv_proto::GroupId::FullAttention as i32,
        ];

        let sliding = to_connector_config(&bufs, &cp, 0).expect("valid geometry");
        let full = to_connector_config(&bufs, &cp, 1).expect("valid geometry");

        assert_eq!(
            sliding.owner_group_id,
            dkv_proto::GroupId::SlidingWindow as i32
        );
        assert_eq!(
            full.owner_group_id,
            dkv_proto::GroupId::FullAttention as i32
        );
        assert_ne!(
            sliding.owner_group_id, full.owner_group_id,
            "siblings on one GPU must differ in the field dKV keys their slot on"
        );
    }

    /// A model that declares no groups leaves the connector's single-group
    /// default in place.
    #[test]
    fn no_declared_groups_keeps_the_default_owner_group() {
        let bufs = DkvDeviceBuffers {
            page_size: 16,
            arenas: Vec::new(),
            groups: vec![DkvGroupBuffers {
                total_num_pages: 4,
                shards: vec![shard(0, vec![unit(0x1000, 4096)])],
            }],
        };
        let cp = plane();
        assert!(cp.group_ids.is_empty(), "the fixture declares no groups");

        let cfg = to_connector_config(&bufs, &cp, 0).expect("valid geometry");

        assert_eq!(cfg.owner_group_id, DEFAULT_OWNER_GROUP as i32);
    }

    /// The image is what deploys, so the variable *it* sets is the one that
    /// gates the tier. Renaming this const without the Dockerfile leaves the
    /// image exporting a name nothing reads, and a failed bring-up is
    /// non-fatal, so the only symptom is a tier that is quietly off.
    ///
    /// The reach stops at the mach image. The MAX shim spells the same
    /// variable in `_nixl_backend.py`, which no Rust test in this build lane
    /// can read -- but that spelling gates the MAX image, not this one.
    #[test]
    fn the_mach_image_pins_the_transport_variable_the_bring_up_reads() {
        const DOCKERFILE: &str = include_str!("../../../docker/Dockerfile");

        assert!(
            DOCKERFILE.contains(&format!("ENV {NIXL_BACKEND_ENV}=")),
            "max/mach/docker/Dockerfile must pin {NIXL_BACKEND_ENV}, which is the \
             variable the bring-up reads",
        );
    }

    // ---- arena layouts: leaf views over one arena ----

    use super::check_arena_bring_up;
    use crate::{DkvArena, DkvLeafKind, DkvLeafUnit};

    /// A huge page `H = 16384` and `M = 1`, so the null huge page plus the
    /// usable one make every unit `[0, 32768)`: leaf 0 is d = 1024 (ratio
    /// 16), leaf 1 is d = 4096 (ratio 4, a scratch leaf sits between the
    /// cacheable ones), leaf 3 is d = 2048 (ratio 8).
    fn leaves() -> Vec<DkvLeafUnit> {
        let mk = |leaf, kind, d: u64, ratio: u64, replicated| DkvLeafUnit {
            leaf,
            kind,
            replicated_across_tp: replicated,
            page_bytes: d,
            blocks: 2 * ratio,
            offset: 0,
            len: 2 * ratio * d,
        };
        vec![
            mk(0, DkvLeafKind::Window, 1024, 16, false),
            mk(1, DkvLeafKind::Full, 4096, 4, true),
            mk(3, DkvLeafKind::Recurrent, 2048, 8, false),
        ]
    }

    const ARENA_LEN: usize = 40960;

    fn arenas(bases: &[usize]) -> Vec<DkvArena> {
        bases
            .iter()
            .enumerate()
            .map(|(d, &ptr)| DkvArena {
                device_id: d as u64,
                ptr,
                len: ARENA_LEN,
                single_allocation: false,
                memory: None,
            })
            .collect()
    }

    #[test]
    fn leaf_buffers_are_leaf_views_and_each_leaf_gets_its_own_connector_config() {
        let base = 0x10_0000_0000;
        let bufs = DkvDeviceBuffers::from_leaf_views(16, &leaves(), &arenas(&[base])).unwrap();
        let cp = plane().for_leaves(&leaves());
        assert_eq!(bufs.groups.len(), 3);
        for (i, l) in leaves().iter().enumerate() {
            let cfg = to_connector_config(&bufs, &cp, i).expect("valid leaf geometry");
            let unit = &cfg.device_buffers[0].units[0];
            assert_eq!(
                unit.ptr,
                base + l.offset as usize,
                "ptr = arena base + offset"
            );
            assert_eq!(unit.len as u64, l.len, "len = leaf bytes");
            assert_eq!(cfg.total_num_pages as u64, l.blocks);
            // The connector addresses `ptr + block_id * (len / pages)`: little
            // page `block_id` of the leaf, no padding.
            assert_eq!(unit.len as u64 / cfg.total_num_pages as u64, l.page_bytes);
            assert_eq!(cfg.owner_group_id, i32::from(l.leaf) + 1);
            assert_eq!(cfg.is_mla, l.replicated_across_tp);
            // Every handshake advertises every leaf's block size.
            let advertised: Vec<(i32, u64)> =
                cfg.groups.iter().map(|g| (g.id, g.block_bytes)).collect();
            assert_eq!(advertised, vec![(1, 1024), (2, 4096), (4, 2048)]);
        }
        let recencies: Vec<i32> = to_connector_config(&bufs, &cp, 0)
            .unwrap()
            .groups
            .iter()
            .map(|g| g.recency)
            .collect();
        assert_eq!(
            recencies,
            vec![
                crate::RECENCY_SLIDING_WINDOW,
                crate::RECENCY_FULL_SEQUENCE,
                crate::RECENCY_RECURRENT
            ]
        );
        assert_eq!(bufs.arenas.len(), 1, "the arena rides with the buffers");
    }

    #[test]
    fn a_leaf_unit_outside_its_arena_is_refused() {
        // Every unit is `[0, 32768)` of a 40960-byte arena: grow leaf 0 by
        // one huge page so it ends past the arena.
        let mut bad = leaves();
        bad[0].len += 16384;
        bad[0].blocks += 16;
        assert!(bad[0].offset + bad[0].len > ARENA_LEN as u64);
        assert!(DkvDeviceBuffers::from_leaf_views(16, &bad, &arenas(&[0x1000_0000])).is_err());
        // A hand-built buffer set whose unit leaves the arena fails validate.
        let mut bufs =
            DkvDeviceBuffers::from_leaf_views(16, &leaves(), &arenas(&[0x1000_0000])).unwrap();
        bufs.groups[0].shards[0].units[0].ptr += 1 << 20;
        assert!(bufs.validate(&DkvControlPlane::default()).is_err());
    }

    /// The arena registers once per device, first; every leaf's own
    /// registration through a connector's agent is then a no-op, and nothing
    /// registers after the handshake would publish the fabric's metadata.
    #[test]
    fn the_arena_registers_once_per_device_before_any_leaf_unit() {
        let (fabric, fakes) =
            fabric_testing::fabric(&[0, 1], Topology::PerDevice, Some("LIBFABRIC")).unwrap();
        let bases = [0x10_0000_0000_usize, 0x20_0000_0000];
        let bufs = DkvDeviceBuffers::from_leaf_views(16, &leaves(), &arenas(&bases)).unwrap();
        register_on_fabric(&fabric, &bufs).unwrap();

        let regs = || -> Vec<(usize, usize, u64)> {
            fakes
                .events()
                .into_iter()
                .filter_map(|e| match e {
                    FakeEvent::Register {
                        addr,
                        len,
                        device_id,
                        ..
                    } => Some((addr, len, device_id)),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            regs(),
            vec![(bases[0], ARENA_LEN, 0), (bases[1], ARENA_LEN, 1)],
            "exactly the whole arena of each device, in device order"
        );
        let agent = FabricAgent::new(Arc::clone(&fabric));
        for (d, &base) in bases.iter().enumerate() {
            for l in leaves() {
                agent
                    .register_memory(
                        base + l.offset as usize,
                        l.len as usize,
                        MemoryType::Vram,
                        d as u64,
                    )
                    .unwrap();
            }
        }
        assert_eq!(regs().len(), 2, "leaf connectors register nothing new");
    }

    /// The reason the order is mandatory: a sub-range registered before its
    /// container is rejected, and so is any range that overlaps it without
    /// being covered by it.
    #[test]
    fn a_leaf_unit_registered_before_the_arena_is_rejected() {
        let (fabric, _fakes) =
            fabric_testing::fabric(&[0], Topology::PerDevice, Some("LIBFABRIC")).unwrap();
        let base = 0x10_0000_0000_usize;
        let ls = leaves();
        let (at, len) = (base + ls[0].offset as usize, ls[0].len as usize);
        fabric.ensure_vram_registered(0, at, len).unwrap();
        // Every leaf views the arena from offset 0, so another leaf's unit is
        // the same range and shares the registration.
        assert_eq!((ls[1].offset, ls[1].len), (ls[0].offset, ls[0].len));
        fabric
            .ensure_vram_registered(0, base + ls[1].offset as usize, ls[1].len as usize)
            .unwrap();
        // A range overlapping the unit without being covered by it is refused,
        assert!(fabric.ensure_vram_registered(0, at + len / 2, len).is_err());
        // and so is the arena that should have come first.
        assert!(fabric.ensure_vram_registered(0, base, ARENA_LEN).is_err());
    }

    #[test]
    fn an_arena_layout_refuses_the_no_fabric_path_at_boot() {
        let bufs =
            DkvDeviceBuffers::from_leaf_views(16, &leaves(), &arenas(&[0x1000_0000])).unwrap();
        let err = check_arena_bring_up(&bufs, false).unwrap_err();
        assert!(err.to_string().contains("shared NIXL fabric"), "{err}");
        // The per-tensor layout keeps its own-agent path.
        let legacy = one_group(vec![shard(0, vec![unit(0x1000, 4096)])]);
        assert!(check_arena_bring_up(&legacy, false).is_ok());
    }

    /// The shared fabric learns of a dKV restart only through the retire, so
    /// the wrapper forwards it instead of falling back to releasing a hold,
    /// which leaves a libfabric remote loaded.
    #[test]
    fn a_shared_agent_forwards_a_restart_retire_to_the_fabric() {
        let (fabric, fakes) =
            fabric_testing::fabric(&[0], Topology::PerDevice, Some("LIBFABRIC")).unwrap();
        let agent = super::DkvAgent::Shared(FabricAgent::new(fabric));
        let name = agent
            .load_remote_metadata(&fabric_testing::metadata("dkv-prime-0b1c2d3e"))
            .unwrap();

        agent.retire_restarted_remote(&name).unwrap();

        assert!(
            fakes
                .events()
                .iter()
                .any(|e| matches!(e, FakeEvent::Invalidate { remote, .. } if *remote == name)),
            "the fabric dropped the restarted remote: {:?}",
            fakes.events()
        );
    }

    /// A VMM sub-range arena boots with no environment remedy: the connector,
    /// not this check, decides whether NIXL may move bytes into it.
    #[test]
    fn a_vmm_sub_range_arena_boots_without_an_env_remedy() {
        let mut ars = arenas(&[0x1000_0000]);
        let bufs = DkvDeviceBuffers::from_leaf_views(16, &leaves(), &ars).unwrap();
        assert!(check_arena_bring_up(&bufs, true).is_ok());
        ars[0].single_allocation = true;
        let single = DkvDeviceBuffers::from_leaf_views(16, &leaves(), &ars).unwrap();
        assert!(check_arena_bring_up(&single, true).is_ok());
    }
}
