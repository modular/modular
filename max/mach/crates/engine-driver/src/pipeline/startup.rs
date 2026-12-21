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
//! A pipeline stage's bootstrap, and the startup steps its loader takes: the
//! pool agreement, the memory ledger, the NCCL channels, the KV tier and the
//! KV export.

use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use engine_core::memory_ledger::{ClaimSource, Ledger, Measurement};
use engine_pp::worker::WorkerConfig;
use engine_proto::v1::PipelineIdentity;
use engine_rt::{PipelineActivationTransport, PipelineNcclChannel, RuntimeBridge};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    agreement::{AgreedPlan, StageProposal, check_agreed},
    stage_tier::{DecoderRead, StageIdentity, StageTier},
};

/// The placement switch a stage's dKV tier takes from the coordinator's
/// `--dkv-sequence-major-striping`, so every stage's connectors advertise what
/// the complete engine's would.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DkvSwitches {
    pub sequence_major_striping: bool,
}

impl DkvSwitches {
    #[cfg(feature = "dkv")]
    pub(super) fn apply(self, control_plane: &mut engine_dkv::DkvControlPlane) {
        control_plane.sequence_major_striping = self.sequence_major_striping;
    }
}

/// The pipeline artifact a stage loads from, and the checkpoint its weight
/// entries name. A stage refuses an artifact whose export digest is not the
/// one the replica's identity digest was taken from ([`artifact_digest`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactSource {
    pub artifact: PathBuf,
    pub weights: PathBuf,
    /// The checkpoint the stages' draft weights load from, when the target's
    /// does not ship the draft: a speculating last stage's.
    pub draft_weights: Option<PathBuf>,
    /// Whether each stage captures its decode, as the operator asked.
    pub capture_decode: bool,
}

/// The identity digest of a pipeline that boots from the pipeline artifact
/// whose export digest is `digest`, which each stage's worker matches against
/// the coordinator's handshake.
#[must_use]
pub fn artifact_digest(digest: &str) -> [u8; 32] {
    Sha256::digest(digest.as_bytes()).into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent flags every stage agrees on"
)]
pub struct Bootstrap {
    /// The stage exports its leaves' pages for a complete decoder
    /// (`--disagg-export`, PP-only path over the unified pool).
    #[serde(default)]
    pub disagg_export: bool,
    /// The pipeline artifact every stage loads from.
    pub source: ArtifactSource,
    /// The digest every stage checks the replica's identity by: the
    /// pipeline artifact's ([`artifact_digest`]).
    pub artifact_digest: Vec<u8>,
    pub replica_id: String,
    pub epoch: u64,
    pub stage_id: usize,
    /// The GPUs the stage's process sees, in the order the stage numbers
    /// its devices.
    pub device_uuids: Vec<String>,
    pub endpoint: String,
    /// One NCCL unique ID per stage boundary: edge `s` joins stages `s` and
    /// `s + 1`.
    pub nccl_edge_ids: Vec<Vec<u8>>,
    /// Fraction of the device's memory the stage's weights, activations and KV
    /// pool may use (`--device-memory-utilization`): the one knob that sizes
    /// the pool, as for a complete engine.
    #[serde(default = "default_device_memory_utilization")]
    pub device_memory_utilization: f64,
    pub window: usize,
    /// The dKV endpoint this stage's tier connects to (PP-only path, design
    /// 3.15): the coordinator's pool plans, the stage moves its layers' bytes.
    #[serde(default)]
    pub dkv_endpoint: Option<String>,
    /// The address the stage names for its share in its hand-offs
    /// (`--dkv-advertise-endpoint`), where a decoder on another node reaches
    /// the dKV that `dkv_endpoint` names locally. `None` names
    /// `dkv_endpoint`; see [`Self::dkv_endpoints`].
    #[serde(default)]
    pub dkv_advertise_endpoint: Option<String>,
    /// Complete decoders' shares the stage reads its layers of past what its
    /// own holds (`--dkv-decoder-share`, once per decoder), beside
    /// `dkv_endpoint`.
    #[serde(default)]
    pub dkv_decoder_shares: Vec<super::stage_tier::DecoderShare>,
    /// Whether the stage's tier lookups ask again a presence query dKV shed
    /// (`--dkv-retry-shed-presence`).
    #[serde(default)]
    pub dkv_retry_shed_presence: bool,
    /// The stage's dKV load bounds: the round budget and the load breaker's
    /// policy (`--dkv-load-timeout-ms` and the `--dkv-load-breaker-*` flags).
    #[serde(default)]
    pub dkv_load_bounds: engine_core::DkvLoadBounds,
    /// How each stage's dKV connectors behave, from the coordinator's flags.
    #[serde(default)]
    pub dkv_switches: DkvSwitches,
    /// The in-process host/disk KV tier every stage brings up over its own
    /// arena (`--host-offload-max-gb`), driven by the coordinator through the
    /// same calls as a dKV tier. Each stage pins its own share of host memory
    /// and keeps its own disk directory, for its layers of every page.
    #[serde(default)]
    pub host_tier: Option<engine_core::HostTierConfig>,
    pub run_directory: PathBuf,
    pub startup_timeout_secs: u64,
    pub work_timeout_secs: u64,
}

/// Stages keep 0.9, as `pipeline_main`'s `--device-memory-utilization`
/// default does.
const fn default_device_memory_utilization() -> f64 {
    0.9
}

impl Bootstrap {
    #[must_use]
    pub fn identity(&self) -> PipelineIdentity {
        PipelineIdentity {
            replica_id: self.replica_id.clone(),
            epoch: self.epoch,
        }
    }

    /// The dKV endpoint the stage connects at, and the address it names for
    /// its share in its hand-offs: `--dkv-advertise-endpoint`, else the
    /// endpoint it connects at. `None` without a dKV tier.
    #[must_use]
    pub fn dkv_endpoints(&self) -> Option<(&str, &str)> {
        let endpoint = self.dkv_endpoint.as_deref()?;
        let share = self.dkv_advertise_endpoint.as_deref().unwrap_or(endpoint);
        Some((endpoint, share))
    }

    #[cfg(feature = "dkv")]
    fn stage_dkv_endpoints(&self, devices: usize) -> Option<(&str, &str)> {
        let endpoints = self.dkv_endpoints()?;
        // TODO(FDE-1592): A load fills only device 0. Register every arena
        // with the fabric and use the stage's TP degree in the control plane,
        // share hash and host tier replica shape.
        if devices > 1 {
            tracing::warn!(
                stage = self.stage_id,
                devices,
                "pipeline stage dKV tier skipped: a stage of several devices does not load \
                 from dKV yet; the stage misses every lookup"
            );
            engine_telemetry::metrics::record_dkv_tier_bring_up(
                engine_telemetry::metrics::DkvTierOutcome::Refused(
                    engine_telemetry::metrics::DkvTierRefusal::StageDevices,
                ),
            );
            return None;
        }
        Some(endpoints)
    }

    /// The bounds every dKV control plane of this stage's tier takes.
    #[cfg(feature = "dkv")]
    #[must_use]
    pub(crate) fn dkv_load_guard(&self) -> engine_dkv::DkvLoadGuard {
        engine_dkv::DkvLoadGuard {
            retry_shed_presence: self.dkv_retry_shed_presence,
            ..crate::dkv_load_guard(self.dkv_load_bounds)
        }
    }
}

/// Writes only after the complete JSON has reached disk, so peers never read partial files.
pub fn write_json(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::write(
        &temporary,
        serde_json::to_vec(value).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    fs::rename(temporary, path).map_err(|e| e.to_string())
}

/// Proposes the KV plan the stage planned on its own bytes (`own`), waits for
/// the plan every stage agreed on, and checks it against the proposal. Returns
/// the proposal, the agreed plan, and the huge page the stage plans at under
/// it.
///
/// # Errors
/// A plan the stage cannot propose, no agreement before the startup
/// deadline, or an agreement this stage's leaves cannot honor.
pub fn agree_stage_plan(
    bootstrap: &Bootstrap,
    own: &engine_kv::pool::Plan,
) -> Result<(StageProposal, AgreedPlan, u64), String> {
    let proposal = StageProposal::from_plan(own)?;
    write_json(
        &bootstrap
            .run_directory
            .join(format!("capacity-{}.json", bootstrap.stage_id)),
        &proposal,
    )?;
    let deadline = Instant::now() + Duration::from_secs(bootstrap.startup_timeout_secs);
    let agreed_path = bootstrap.run_directory.join(AGREED_PLAN_FILE);
    while !agreed_path.exists() {
        if Instant::now() >= deadline {
            return Err("KV plan agreement deadline exceeded".into());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let agreed: AgreedPlan =
        serde_json::from_slice(&fs::read(agreed_path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let huge_bytes = check_agreed(&proposal, &agreed, bootstrap.stage_id)?;
    Ok((proposal, agreed, huge_bytes))
}

/// One stage's activation channel to a neighbor stage.
pub type StageChannel = Box<dyn PipelineActivationTransport>;

/// The stage's NCCL channels to the stage before it and the stage after it,
/// `None` at either end of the pipeline.
///
/// # Errors
/// A bootstrap without one NCCL unique ID per boundary, or a channel that
/// does not come up within `--work-timeout-secs`.
pub fn stage_channels(
    rt: &RuntimeBridge,
    bootstrap: &Bootstrap,
    num_stages: usize,
) -> Result<(Option<StageChannel>, Option<StageChannel>), String> {
    let timeout = Duration::from_secs(bootstrap.work_timeout_secs);
    let edges = nccl_edge_ids(bootstrap, num_stages)?;
    // Each edge has its own communicator; the source and destination use
    // ranks 0 and 1. Every stage joins its inbound edge before its outbound
    // one, so the blocking initializations complete in order from the head.
    let channel = |edge: usize, source: bool| {
        rt.create_pipeline_nccl_channel(
            &edges[edge],
            i32::from(!source),
            2,
            0,
            i32::from(source),
            timeout,
        )
        .map(|c| Box::new(c) as StageChannel)
    };
    let inbound = if bootstrap.stage_id == 0 {
        None
    } else {
        Some(channel(bootstrap.stage_id - 1, false)?)
    };
    let outbound = if bootstrap.stage_id + 1 == num_stages {
        None
    } else {
        Some(channel(bootstrap.stage_id, true)?)
    };
    Ok((inbound, outbound))
}

/// What the stage's worker service checks the coordinator against: the
/// replica's identity and the agreed pool, and the stage's capacities.
///
/// # Errors
/// A stage ID or stage count past `u32`.
pub fn worker_config(
    bootstrap: &Bootstrap,
    agreed: &AgreedPlan,
    num_stages: usize,
    max_rows: usize,
    max_tokens: usize,
) -> Result<WorkerConfig, String> {
    Ok(WorkerConfig {
        identity: bootstrap.identity(),
        artifact_digest: bootstrap.artifact_digest.clone(),
        stage_id: u32::try_from(bootstrap.stage_id).map_err(|e| e.to_string())?,
        num_stages: u32::try_from(num_stages).map_err(|e| e.to_string())?,
        device_uuids: bootstrap.device_uuids.clone(),
        leaf_ratios: agreed.leaves.iter().map(|l| l.ratio).collect(),
        huge_pages: agreed.huge_pages,
        max_rows,
        max_tokens,
        window: bootstrap.window,
    })
}

/// The stage's KV export (`--disagg-export`) under the pipeline's `contract`,
/// which advertises `layout`, the stage's class layout with each leaf's
/// window, over its `page_size`-token pages.
///
/// # Errors
/// A binary built without the `dkv` feature, or an export that cannot come
/// up.
#[allow(clippy::too_many_arguments)] // each is one fact of the stage's export
pub fn stage_export(
    rt: &RuntimeBridge,
    cache: &engine_kv::UnifiedKvCache,
    contract: &engine_disagg::pipeline::PipelineContract,
    layout: (engine_kv::KVLayout, Vec<Option<usize>>),
    page_size: usize,
    bootstrap: &Bootstrap,
    share: Option<engine_disagg::DkvShare>,
) -> Result<super::export::StageExport, String> {
    #[cfg(feature = "dkv")]
    {
        let stage = u32::try_from(bootstrap.stage_id).map_err(|e| e.to_string())?;
        super::export::bring_up_stage_export(rt, cache, contract, layout, page_size, stage, share)
            .map_err(|e| format!("stage {} export: {e}", bootstrap.stage_id))
    }
    #[cfg(not(feature = "dkv"))]
    {
        let _ = (rt, cache, contract, layout, page_size, bootstrap, share);
        Err("--disagg-export needs a binary built with the `dkv` feature".into())
    }
}

/// Why a stage of `devices` devices does not serve the tiers the operator
/// asked for, or `None` when it does. A tier load fills a stage's first
/// device alone, so a stage of several devices serves neither the host tier
/// nor a decoder's share, both of which the operator named.
#[must_use]
pub fn unserved_tier(devices: usize, host_tier: bool, decoder_shares: bool) -> Option<String> {
    if devices <= 1 {
        return None;
    }
    let flag = if host_tier {
        "--host-offload-max-gb"
    } else if decoder_shares {
        "--dkv-decoder-share"
    } else {
        return None;
    };
    Some(format!(
        "{flag} is set, and a tier load fills only the first of a stage's {devices} devices"
    ))
}

/// The stage's tier over its `layers`, or `None` (logged) when it cannot come
/// up or the stage runs on several devices: the stage then misses every
/// lookup and fails every transfer, so the coordinator recomputes rather than
/// serve from a tier some stage lacks. A
/// dKV share keys on the pipeline's `identity` and reads `decoders`' shares
/// past its own. The host tier (`--host-offload-max-gb`) is not best effort:
/// a tier the operator asked for that cannot come up fails the stage's boot,
/// as on a complete engine.
///
/// # Errors
/// A host tier that cannot come up.
pub fn stage_tier(
    rt: &mut RuntimeBridge,
    cache: &engine_kv::UnifiedKvCache,
    identity: &StageIdentity<'_>,
    decoders: Vec<DecoderRead<'_>>,
    bootstrap: &Bootstrap,
    layers: (usize, usize),
) -> Result<Option<StageTier>, String> {
    if let Some(config) = &bootstrap.host_tier {
        let tier = super::stage_tier::bring_up_host(rt, cache, config, bootstrap.stage_id)
            .map_err(|error| {
                format!(
                    "--host-offload-max-gb is set but stage {}'s host tier cannot be brought up: \
                     {error}",
                    bootstrap.stage_id
                )
            })?;
        tracing::info!(
            stage = bootstrap.stage_id,
            ?layers,
            "pipeline stage host/disk tier attached: one connector over the stage's leaves"
        );
        return Ok(Some(tier));
    }
    #[cfg(feature = "dkv")]
    {
        let Some((endpoint, advertise_endpoint)) =
            bootstrap.stage_dkv_endpoints(cache.derived().n_devices)
        else {
            return Ok(None);
        };
        match super::stage_tier::bring_up(
            rt,
            cache,
            identity,
            endpoint,
            advertise_endpoint,
            (bootstrap.stage_id, layers),
            bootstrap.dkv_switches,
            decoders,
            bootstrap.dkv_load_guard(),
        ) {
            Ok(tier) => {
                let share = tier.share.as_ref();
                tracing::info!(
                    stage = bootstrap.stage_id,
                    ?layers,
                    share_endpoint = share.map(|s| s.endpoint.as_str()),
                    share_tenant = share.map(|s| s.tenant_id.as_str()),
                    share_kv_config_hash = share.map(|s| s.kv_config_hash),
                    "pipeline stage dKV tier attached: one connector per cacheable leaf"
                );
                engine_telemetry::metrics::record_dkv_tier_bring_up(
                    engine_telemetry::metrics::DkvTierOutcome::Attached,
                );
                Ok(Some(tier))
            }
            Err(error) => {
                tracing::warn!(
                    stage = bootstrap.stage_id,
                    %error,
                    "pipeline stage dKV bring-up failed; the stage misses every lookup"
                );
                engine_telemetry::metrics::record_dkv_tier_bring_up(
                    engine_telemetry::metrics::DkvTierOutcome::Failed(
                        engine_telemetry::metrics::DkvTierFailure::PipelineStage,
                    ),
                );
                Ok(None)
            }
        }
    }
    #[cfg(not(feature = "dkv"))]
    {
        let _ = (rt, cache, identity, decoders, bootstrap, layers);
        Ok(None)
    }
}

/// The file the supervisor writes once it has agreed the stages' plans.
pub const AGREED_PLAN_FILE: &str = "agreed-plan.json";

/// The ledger a measured stage of `n_devices` devices sizes its pool from:
/// each device's measured peak (the executor's persistent inputs and the
/// forward's transients), the boundary activation buffers, and the margin.
/// Without a measurement, the offer the stand-in is planned for: the
/// activation buffers alone. The buffers are on the stage's first device,
/// where every boundary tensor crosses a cut.
#[must_use]
pub fn stage_ledger(
    measurement: Option<&Measurement>,
    activation_bytes: u64,
    n_devices: usize,
) -> Ledger {
    let mut ledger = measurement.map_or_else(
        || Ledger::new(n_devices),
        |measurement| Ledger::from_measurement(measurement, n_devices),
    );
    ledger.claim(
        "pipeline boundary activation buffers",
        Some(0),
        activation_bytes,
        ClaimSource::Engine,
    );
    ledger
}

/// Each boundary's NCCL unique ID, indexed by its source stage.
fn nccl_edge_ids(bootstrap: &Bootstrap, num_stages: usize) -> Result<Vec<[u8; 128]>, String> {
    let ids = &bootstrap.nccl_edge_ids;
    if ids.len() != num_stages.saturating_sub(1) {
        return Err("bootstrap needs one NCCL unique ID per stage boundary".into());
    }
    ids.iter()
        .map(|id| {
            id.as_slice()
                .try_into()
                .map_err(|_| "NCCL unique ID must be 128 bytes".to_string())
        })
        .collect()
}

pub fn new_nccl_id() -> Result<Vec<u8>, String> {
    PipelineNcclChannel::unique_id().map(|id| id.to_vec())
}

#[cfg(test)]
mod tests {
    use engine_core::kv_sizing::DeviceMemory;

    use super::{Bootstrap, nccl_edge_ids, stage_ledger, unserved_tier};

    const GIB: u64 = 1 << 30;

    fn probe(peak: u64) -> Vec<engine_core::memory_ledger::DeviceProbe> {
        vec![engine_core::memory_ledger::DeviceProbe {
            after_arena_peak_bytes: peak,
            ..Default::default()
        }]
    }

    /// A measured stage's pool is the device's offer less its measured peak,
    /// its boundary activation buffers and the margin: a forward that peaks
    /// 1 GiB higher shrinks the pool by exactly 1 GiB.
    #[test]
    fn a_measured_stage_pool_shrinks_by_exactly_its_measured_transient() {
        use engine_core::memory_ledger::Measurement;
        let device = DeviceMemory {
            free_bytes: 60 << 30,
            total_bytes: 80 << 30,
        };
        let pool = |peak: u64| {
            let m = Measurement::new(&[probe(GIB / 2), probe(peak)], None);
            stage_ledger(Some(&m), GIB, 1)
                .budget(&[device], 0.75)
                .unwrap()
                .pool_bytes
        };
        let margin = engine_core::memory_ledger::margin_bytes();
        // 0.75 * 80 GiB offered, 20 GiB resident at the arena.
        let offered = 40 * GIB;
        assert_eq!(pool(3 * GIB), offered - 3 * GIB - GIB - margin);
        assert_eq!(pool(3 * GIB) - pool(4 * GIB), GIB);
        // The offer the stand-in plans for claims only the activation buffers.
        let reference = stage_ledger(None, GIB, 1).budget(&[device], 0.75).unwrap();
        assert_eq!(reference.pool_bytes, offered - GIB);
    }

    /// A stage of several devices holds its boundary activation buffers on
    /// its first device alone, and its pool is what its tightest device
    /// leaves.
    #[test]
    fn a_stage_of_several_devices_claims_its_boundary_on_the_first() {
        let device = DeviceMemory {
            free_bytes: 60 << 30,
            total_bytes: 80 << 30,
        };
        let offered = 40 * GIB;
        let pool = |devices: &[DeviceMemory]| {
            stage_ledger(None, GIB, devices.len())
                .budget(devices, 0.75)
                .unwrap()
                .pool_bytes
        };
        assert_eq!(pool(&[device; 4]), offered - GIB);
        // A later device with less free than the first bounds the pool,
        // and carries no boundary buffers.
        let tight = DeviceMemory {
            free_bytes: 50 << 30,
            total_bytes: 80 << 30,
        };
        assert_eq!(pool(&[device, device, tight, device]), offered - 10 * GIB);
    }

    /// A stage of several devices refuses the tiers an operator names,
    /// whose loads would fill its first device alone; a stage of one device
    /// serves both.
    #[test]
    fn a_stage_of_several_devices_refuses_the_named_tiers() {
        assert_eq!(unserved_tier(1, true, true), None);
        assert_eq!(unserved_tier(4, false, false), None);
        let host = unserved_tier(4, true, false).expect("the host tier");
        assert!(host.contains("--host-offload-max-gb"), "{host}");
        assert!(host.contains("4 devices"), "{host}");
        let shares = unserved_tier(4, false, true).expect("the decoder shares");
        assert!(shares.contains("--dkv-decoder-share"), "{shares}");
    }

    fn bootstrap(nccl_edge_ids: &[Vec<u8>]) -> Bootstrap {
        serde_json::from_value(serde_json::json!({
            "source": {
                "artifact": "model.m", "weights": "/ckpt", "draft_weights": null,
                "capture_decode": false,
            },
            "artifact_digest": [], "replica_id": "r",
            "epoch": 1, "stage_id": 0, "device_uuids": ["GPU-0"], "endpoint": "127.0.0.1:0",
            "nccl_edge_ids": nccl_edge_ids, "window": 1,
            "run_directory": "/tmp", "startup_timeout_secs": 1,
            "work_timeout_secs": 1,
        }))
        .unwrap()
    }

    #[test]
    fn every_boundary_has_its_own_nccl_id() {
        let edges: Vec<_> = (1..8).map(|edge| vec![edge; 128]).collect();
        let ids = nccl_edge_ids(&bootstrap(&edges), 8).unwrap();
        assert_eq!(ids.len(), 7);
        assert_eq!(ids[6], [7; 128]);
        assert!(nccl_edge_ids(&bootstrap(&[]), 8).is_err());
        assert!(nccl_edge_ids(&bootstrap(&[vec![1; 4]]), 2).is_err());
    }

    /// A bootstrap that names no switches leaves striping off; named, it
    /// reaches the stage's control plane.
    #[test]
    fn the_dkv_switches_reach_a_stage_and_default_off() {
        assert_eq!(bootstrap(&[]).dkv_switches, super::DkvSwitches::default());
        let mut json = serde_json::to_value(bootstrap(&[])).unwrap();
        json["dkv_switches"] = serde_json::json!({
            "sequence_major_striping": true,
        });
        let switches = serde_json::from_value::<Bootstrap>(json)
            .unwrap()
            .dkv_switches;
        #[cfg(feature = "dkv")]
        {
            let mut control_plane = engine_dkv::DkvControlPlane::default();
            switches.apply(&mut control_plane);
            assert!(control_plane.sequence_major_striping);
        }
        #[cfg(not(feature = "dkv"))]
        assert!(switches.sequence_major_striping);
    }

    /// A bootstrap that names no load bounds keeps engine-dkv's defaults;
    /// named, they reach the guard the stage's tier takes, beside the shed
    /// retry.
    #[test]
    fn the_dkv_load_bounds_reach_a_stage_and_default_to_engine_dkvs() {
        assert_eq!(
            bootstrap(&[]).dkv_load_bounds,
            engine_core::DkvLoadBounds::default()
        );
        let mut json = serde_json::to_value(bootstrap(&[])).unwrap();
        json["dkv_load_bounds"] = serde_json::json!({
            "timeout_ms": 1000,
            "breaker_cooldown_ms": 1500,
            "breaker_failure_threshold": 5,
        });
        json["dkv_retry_shed_presence"] = serde_json::json!(true);
        let bootstrap = serde_json::from_value::<Bootstrap>(json).unwrap();
        assert_eq!(
            bootstrap.dkv_load_bounds,
            engine_core::DkvLoadBounds {
                timeout_ms: Some(1_000),
                breaker_cooldown_ms: Some(1_500),
                breaker_failure_threshold: Some(5),
                max_pending_lookups: None,
            }
        );
        #[cfg(feature = "dkv")]
        assert_eq!(
            bootstrap.dkv_load_guard(),
            engine_dkv::DkvLoadGuard {
                timeout: std::time::Duration::from_millis(1_000),
                failure_threshold: 5,
                cooldown: std::time::Duration::from_millis(1_500),
                retry_shed_presence: true,
                max_pending_lookups: 0,
            }
        );
    }

    #[cfg(feature = "dkv")]
    #[test]
    fn only_a_single_device_stage_can_load_from_dkv() {
        let mut stage = bootstrap(&[]);
        stage.dkv_endpoint = Some("ipc:///run/dkv.sock".into());
        assert!(stage.stage_dkv_endpoints(1).is_some());
        assert_eq!(stage.stage_dkv_endpoints(4), None);
    }

    /// A stage names the dKV endpoint it connects at for its share unless
    /// `--dkv-advertise-endpoint` names another, and names none without a
    /// dKV tier.
    #[test]
    fn a_stage_shares_at_its_advertise_endpoint_else_its_dkv_endpoint() {
        let mut stage = bootstrap(&[]);
        stage.dkv_endpoint = None;
        stage.dkv_advertise_endpoint = Some("tcp://[fd00::7]:5556".into());
        assert_eq!(stage.dkv_endpoints(), None);
        stage.dkv_endpoint = Some("ipc:///run/dkv.sock".into());
        assert_eq!(
            stage.dkv_endpoints(),
            Some(("ipc:///run/dkv.sock", "tcp://[fd00::7]:5556"))
        );
        stage.dkv_advertise_endpoint = None;
        assert_eq!(
            stage.dkv_endpoints(),
            Some(("ipc:///run/dkv.sock", "ipc:///run/dkv.sock"))
        );
    }

    /// A bootstrap without the switches reads as all off, and a switch turned
    /// on reaches the stage.
    #[test]
    fn a_bootstrap_without_dkv_switches_reads_them_as_off() {
        let mut off = serde_json::to_value(bootstrap(&[])).unwrap();
        off.as_object_mut().unwrap().remove("dkv_switches");
        assert_eq!(
            serde_json::from_value::<Bootstrap>(off)
                .unwrap()
                .dkv_switches,
            super::DkvSwitches::default()
        );

        let mut on = bootstrap(&[]);
        on.dkv_switches.sequence_major_striping = true;
        let json = serde_json::to_value(&on).unwrap();
        assert_eq!(json["dkv_switches"]["sequence_major_striping"], true);
        assert_eq!(
            serde_json::from_value::<Bootstrap>(json)
                .unwrap()
                .dkv_switches,
            on.dkv_switches
        );
    }

    /// The pipeline takes a decoder share only at the hand-off digest its own
    /// export advertises, which binds the checkpoint and the KV layout.
    #[test]
    fn a_decoder_share_pairs_only_at_the_pipelines_handoff_digest() {
        use crate::pipeline::stage_tier::{DecoderShare, check_decoder, handoff_hex};

        let digest = [7; 32];
        let mut share = DecoderShare {
            endpoint: "tcp://decoder:5556".to_owned(),
            tenant: None,
            kv_config_hash: 7,
            groups: Vec::new(),
            handoff_digest: handoff_hex(&digest).to_ascii_uppercase(),
        };
        check_decoder(&digest, &share).expect("the pipeline's own digest");

        share.handoff_digest = handoff_hex(&[0; 32]);
        assert!(
            check_decoder(&digest, &share).is_err(),
            "another checkpoint or layout"
        );
    }
}
