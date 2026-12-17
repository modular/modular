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
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::{AsyncTokenStream, EngineHandle, RequestTracker, SamplerOverrides, StreamError};
use engine_driver::pipeline::{
    PipelineEngine, PipelineServingConfig, PipelineShape,
    agreement::{PoolShape, ProposalLeaf, ProposalRows, StageProposal, agree_stages},
    stage_tier::{StageTier, TieredStage},
};
use engine_kv::{
    TierBackend, TierCompletion,
    pool::{LeafId, LoadPlan, SaveItem, TierPresence, TierQuery},
};
use engine_pp::{
    client::{WorkerClients, WorkerConnection},
    manifest::{Artifact, BoundaryTensor, PipelineManifest, Speculation, Stage, digest_hex},
    worker::{StageExecution, WorkerConfig, WorkerService},
};
use engine_proto::v1::{
    PipelineIdentity, PipelineInitializeRequest, PipelinePlan, PipelineSamples,
    pipeline_worker_server::PipelineWorkerServer,
};
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};
use tokio_stream::wrappers::TcpListenerStream;

const TIMEOUT: Duration = Duration::from_secs(3);
type Plans = Arc<Mutex<Vec<PipelinePlan>>>;
struct FakeStage {
    stage: usize,
    stages: usize,
    plans: Plans,
    head_count: Arc<AtomicUsize>,
    drains: Arc<AtomicUsize>,
    wait_for_second_head: bool,
    fail: bool,
    tail_hold: Arc<AtomicUsize>,
    tail_hold_step: Arc<AtomicUsize>,
    peer_drain: Option<Arc<(Mutex<usize>, Condvar)>>,
    drain_fail: Arc<AtomicUsize>,
    /// Drafts a speculating tail proposes per row.
    drafts: usize,
    /// The most drafts it accepts per row; `None` accepts every one.
    accept: Option<usize>,
}
impl StageExecution for FakeStage {
    fn execute(&mut self, plan: &PipelinePlan) -> Result<Option<PipelineSamples>, String> {
        self.plans.lock().unwrap().push(plan.clone());
        if self.stage == 0 {
            self.head_count.fetch_add(1, Ordering::Release);
            return Ok(None);
        }
        if self.stage + 1 != self.stages {
            return Ok(None);
        }
        if self.tail_hold.load(Ordering::Acquire) == 1
            && plan
                .rows
                .iter()
                .any(|row| row.step_id == self.tail_hold_step.load(Ordering::Acquire) as u64)
        {
            self.tail_hold.store(2, Ordering::Release);
            let deadline = Instant::now() + TIMEOUT;
            while self.tail_hold.load(Ordering::Acquire) != 3 {
                if Instant::now() >= deadline {
                    return Err("tail hold timed out".into());
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        if self.fail {
            return Err("injected tail failure".into());
        }
        // Tail work cannot finish until a different request passes the head.
        // With a window of one this wait would time out.
        if self.wait_for_second_head {
            let deadline = Instant::now() + TIMEOUT;
            while self.head_count.load(Ordering::Acquire) < 2 {
                if Instant::now() >= deadline {
                    return Err("second request did not enter the pipeline".into());
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            self.wait_for_second_head = false;
        }
        if self.drafts > 0 {
            // Accepts every draft, then emits and drafts on from the row's
            // last token as the plain tail does.
            let mut samples = PipelineSamples::default();
            for (index, row) in plan.rows.iter().enumerate().filter(|(_, row)| row.sample) {
                let bounds = plan.row_offsets[index] as usize..plan.row_offsets[index + 1] as usize;
                let row_tokens = &plan.token_ids[bounds];
                let verified = row.draft_tokens as usize;
                if let Some(accept) = self.accept.filter(|&accept| accept < verified) {
                    // Rejects the rest: emits the accepted drafts, then a
                    // token that differs from the first rejected draft.
                    let first = row_tokens.len() - verified;
                    let bonus = row_tokens[first + accept - 1] + 2;
                    samples
                        .tokens
                        .extend_from_slice(&row_tokens[first..first + accept]);
                    samples.tokens.push(bonus);
                    samples.emitted.push(u32::try_from(accept + 1).unwrap());
                    samples
                        .next_drafts
                        .extend((0..self.drafts).map(|d| bonus + 1 + i64::try_from(d).unwrap()));
                    continue;
                }
                let last = *row_tokens.last().unwrap();
                samples
                    .tokens
                    .extend_from_slice(&row_tokens[row_tokens.len() - row.draft_tokens as usize..]);
                samples.tokens.push(last + 1);
                samples.emitted.push(row.draft_tokens + 1);
                samples
                    .next_drafts
                    .extend((0..self.drafts).map(|d| last + 2 + i64::try_from(d).unwrap()));
            }
            return Ok(Some(samples));
        }
        let tokens = plan
            .rows
            .iter()
            .enumerate()
            .filter(|(_, row)| row.sample)
            .map(|(index, _)| plan.token_ids[plan.row_offsets[index + 1] as usize - 1] + 1)
            .collect();
        Ok(Some(PipelineSamples {
            tokens,
            ..PipelineSamples::default()
        }))
    }
    fn drain(&mut self) -> Result<(), String> {
        if let Some(peers) = &self.peer_drain {
            let (arrived, changed) = &**peers;
            let mut arrived = arrived.lock().unwrap();
            *arrived += 1;
            changed.notify_all();
            let (arrived, _) = changed
                .wait_timeout_while(arrived, Duration::from_secs(1), |count| *count < 2)
                .unwrap();
            if *arrived != 2 {
                return Err("peer did not enter communicator drain".into());
            }
        }
        self.drains.fetch_add(1, Ordering::Release);
        if self.stage + 1 == self.stages && self.drain_fail.load(Ordering::Acquire) != 0 {
            return Err("injected native drain failure".into());
        }
        Ok(())
    }
}
struct ControlledStage {
    inner: TieredStage<FakeStage>,
    export_hold: Arc<AtomicUsize>,
    fail_export: Arc<std::sync::atomic::AtomicBool>,
    export_calls_done: Arc<AtomicUsize>,
}
impl StageExecution for ControlledStage {
    fn execute(&mut self, plan: &PipelinePlan) -> Result<Option<PipelineSamples>, String> {
        self.inner.execute(plan)
    }
    fn drain(&mut self) -> Result<(), String> {
        self.inner.drain()
    }
    fn tier(&mut self, call: &[u8], queued: Duration) -> Result<Vec<u8>, String> {
        let exporting = matches!(
            engine_pp::tier::decode::<engine_pp::tier::TierCall>(call)?,
            engine_pp::tier::TierCall::Export { .. }
        );
        if exporting {
            if self.export_hold.load(Ordering::Acquire) == 1 {
                self.export_hold.store(2, Ordering::Release);
                let deadline = Instant::now() + TIMEOUT;
                while self.export_hold.load(Ordering::Acquire) != 3 {
                    if Instant::now() >= deadline {
                        return Err("export hold timed out".into());
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            if self.fail_export.load(Ordering::Acquire) {
                return Err("injected export failure".into());
            }
        }
        let result = self.inner.tier(call, queued);
        if exporting {
            self.export_calls_done.fetch_add(1, Ordering::Release);
        }
        result
    }
    fn tier_service(&mut self) -> Option<Box<dyn engine_pp::worker::TierService>> {
        self.inner.tier_service()
    }
}
fn manifest() -> PipelineManifest {
    manifest_with_stages(2)
}
fn manifest_with_stages(num_stages: u32) -> PipelineManifest {
    let num_stages = num_stages as usize;
    let boundary = BoundaryTensor {
        name: "hidden_states".into(),
        dtype: "bfloat16".into(),
        shape: vec![2, 64],
        layout: "contiguous".into(),
        sharding: "replicated".into(),
    };
    let stages = (0..num_stages)
        .map(|id| {
            let artifact = |suffix| Artifact {
                path: format!("stage-{id}.{suffix}"),
                sha256: digest_hex(b"fixture"),
            };
            Stage {
                stage_id: id,
                layer_start: id * 2,
                layer_end: id * 2 + 2,
                tp_width: 1,
                embedding: id == 0,
                head: id + 1 == num_stages,
                sampler: id + 1 == num_stages,
                mef: artifact("mef"),
                inputs: artifact("inputs.json"),
                weights: artifact("safetensors"),
                weight_contract: artifact("weight-registry.json"),
                boundary_inputs: if id == 0 {
                    vec![]
                } else {
                    vec![boundary.clone()]
                },
                boundary_outputs: if id + 1 == num_stages {
                    vec![]
                } else {
                    vec![boundary.clone()]
                },
                sampler_mef: None,
                speculation: None,
            }
        })
        .collect();
    PipelineManifest {
        schema_version: 2,
        architecture: "gemma4".into(),
        checkpoint_revision: "fixture".into(),
        checkpoint_weights_sha256: std::collections::BTreeMap::default(),
        config_sha256: digest_hex(b"config"),
        checkpoint_config: Artifact {
            path: "config.json".into(),
            sha256: digest_hex(b"config"),
        },
        max_build: "fixture".into(),
        num_layers: num_stages * 2,
        hidden_size: 64,
        max_rows: 1,
        max_tokens: 2,
        max_context: 128,
        page_size: 16,
        attention_types: ["sliding_attention", "full_attention"]
            .into_iter()
            .cycle()
            .take(num_stages * 2)
            .map(str::to_owned)
            .collect(),
        kv_dtype: "bfloat16".into(),
        weight_dtype: "bfloat16".into(),
        stages,
        dspark_draft: None,
        selection_width: None,
        boundary_hidden_size: None,
        vision: None,
    }
}
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent harness switches"
)]
struct BatchGeometry {
    stages: u32,
    max_rows: usize,
    microbatch_rows: usize,
    /// The seated cap (the pool's `max_batch_size`).
    seats: usize,
    /// The agreed huge pages `M`; each huge page holds one little page of each
    /// leaf (ratio 1), so `M` bounds every leaf's pages together.
    huge_pages: u32,
    admission_queue: usize,
    /// `--pp-active-seats`; zero uses the compiled seat count.
    active_seats: usize,
    /// `--pp-max-load-delay-ms`.
    max_load_delay: Option<Duration>,
    /// `--pp-request-overhead-tokens`.
    request_overhead_tokens: u64,
    /// `--pp-nominal-drain-tps`.
    nominal_drain_tps: Option<u64>,
    prefill_only: bool,
    prefix_caching: bool,
    /// Two full leaves (M3.1), rather than a window leaf and a full leaf
    /// (Gemma 4).
    full_attention: bool,
    /// The manifest is GLM-5.3 (`glm_moe_dsa`): the MLA latent on every
    /// layer, the indexer on the full ones, and a fused `NextN` head that
    /// self-drafts.
    glm: bool,
    /// Each stage hosts a [`FakeTier`] (the PP-only dKV path).
    dkv: bool,
    /// Each stage exports over a loopback connector (`--disagg-export`).
    export: bool,
    /// The window leaf is outside the prefix cache, as a `DSpark` draft's is.
    uncached_window: bool,
    /// The tail samples with a sampler MEF.
    sampled: bool,
    /// The model names reasoning span tokens.
    reasoning: bool,
    /// The tail speculates with this many drafts a row.
    draft_width: usize,
    /// It accepts drafts by rejection sampling rather than greedily.
    stochastic_acceptance: bool,
    /// It accepts at most this many drafts a row; `None` accepts every one.
    accepted_drafts: Option<usize>,
    /// The tokens one stage graph takes, and so every boundary's rows.
    max_tokens: usize,
    /// `--token-budget`; zero takes `max_tokens`.
    token_budget: usize,
    /// Where the coordinator registers requests' images, as for a first
    /// stage that encodes them; `None` refuses media.
    media: Option<Arc<engine_rt::PipelineMedia>>,
}
impl Default for BatchGeometry {
    fn default() -> Self {
        Self {
            stages: 2,
            max_rows: 1,
            microbatch_rows: 1,
            seats: 4,
            huge_pages: 64,
            admission_queue: 0,
            active_seats: 0,
            max_load_delay: None,
            request_overhead_tokens: engine_driver::pipeline::DEFAULT_REQUEST_OVERHEAD_TOKENS,
            nominal_drain_tps: None,
            prefill_only: false,
            prefix_caching: false,
            full_attention: false,
            glm: false,
            dkv: false,
            export: false,
            uncached_window: false,
            sampled: false,
            reasoning: false,
            draft_width: 0,
            stochastic_acceptance: false,
            accepted_drafts: None,
            max_tokens: 2,
            token_budget: 0,
            media: None,
        }
    }
}

/// One stage's export side over a host arena on a loopback fabric: the
/// connector (to watch its holds) and the arena it registers.
struct FakeExport {
    connector: Arc<engine_disagg::DisaggConnector>,
    _arena: Vec<u8>,
}

/// Two leaves of 64-byte pages, `pages` logical pages each.
fn fake_export(
    fabric: &Arc<engine_disagg::LoopbackFabric>,
    contract: &engine_disagg::pipeline::PipelineContract,
    stage: u32,
    pages: usize,
) -> FakeExport {
    use engine_core::disagg::{DisaggConfig, DisaggRole};
    const PAGE_BYTES: usize = 64;
    let tensor = (pages + 1) * PAGE_BYTES;
    let arena = vec![0u8; 2 * tensor];
    let base = arena.as_ptr() as usize;
    let group = |g: usize| engine_kv::KVGroupLayout {
        group_index: g,
        arity: 2,
        num_layers: 2,
        page_size: 16,
        slots_per_page: 16,
        kv_heads_per_device: 1,
        head_dim: 1,
        dtype: engine_core::Dtype::Bfloat16,
        pages,
        null_page_id: 0,
        bytes_per_page_per_device: PAGE_BYTES,
        scales: None,
    };
    // SAFETY: the harness keeps the arena alive for as long as the connector.
    let transport = Arc::new(unsafe { engine_disagg::LoopbackTransport::new(fabric.clone(), 1) });
    let connector = engine_disagg::DisaggConnector::new(
        engine_disagg::ConnectorSetup {
            role: DisaggRole::Export,
            config: DisaggConfig {
                role: Some(DisaggRole::Export),
                ..DisaggConfig::default()
            },
            model_id: contract.model.clone(),
            kv_layout: engine_kv::KVLayout {
                groups: vec![group(0), group(1)],
                n_devices: 1,
            },
            windows: vec![Some(16), None],
            transfer: engine_disagg::TransferLayout {
                groups: (0..2)
                    .map(|g| engine_disagg::GroupTransferLayout {
                        page_bytes: PAGE_BYTES,
                        data_bytes: PAGE_BYTES,
                        tensor_bytes: tensor,
                        bases: vec![base + g * tensor],
                    })
                    .collect(),
                arenas: Vec::new(),
            },
        },
        transport,
    )
    .with_pipeline_stage(contract.digest.clone(), stage);
    FakeExport {
        connector: Arc::new(connector),
        _arena: arena,
    }
}

/// One stage's dKV store: it holds what it saved, and every transfer
/// completes at the next poll (a load fails when `fail_loads` is set, and
/// comes back short with `short_loads`' landed runs when that is).
#[derive(Default)]
struct FakeTier {
    held: Mutex<std::collections::BTreeSet<(u16, u128)>>,
    loads: Mutex<Vec<LoadPlan>>,
    saves: Mutex<Vec<SaveItem>>,
    done: Mutex<Vec<TierCompletion>>,
    fail_loads: std::sync::atomic::AtomicBool,
    short_loads: Mutex<Option<Vec<(LeafId, u32)>>>,
    /// How long a lookup blocks the stage, in milliseconds.
    lookup_delay_ms: AtomicUsize,
    /// The stage's executed plans, to check a save never precedes the step
    /// that wrote its page.
    plans: Mutex<Option<Plans>>,
    early_saves: AtomicUsize,
}
impl TierBackend for FakeTier {
    fn lookup(&self, _: u32, query: &TierQuery) -> TierPresence {
        let delay = self.lookup_delay_ms.load(Ordering::Acquire);
        if delay > 0 {
            std::thread::sleep(Duration::from_millis(delay as u64));
        }
        let held = self.held.lock().unwrap();
        let mut out = TierPresence::default();
        for ask in &query.asks {
            for &page in &ask.pages {
                if held.contains(&(ask.leaf.0, query.keys[page as usize].0)) {
                    out.set(ask.leaf, page);
                }
            }
        }
        out
    }
    fn start_load(&self, replica: u32, plan: &LoadPlan) {
        self.loads.lock().unwrap().push(plan.clone());
        let short = self.short_loads.lock().unwrap().clone();
        self.done.lock().unwrap().push(TierCompletion::Load {
            replica,
            id: plan.id,
            ok: !self.fail_loads.load(Ordering::Acquire) && short.is_none(),
            landed: short.unwrap_or_default(),
            remote: Vec::new(),
        });
    }
    fn start_save(&self, replica: u32, item: &SaveItem) {
        let written = self.plans.lock().unwrap().as_ref().is_some_and(|plans| {
            plans
                .lock()
                .unwrap()
                .iter()
                .flat_map(|p| &p.rows)
                .any(|row| row.chunk_end as usize >= (item.page_index as usize + 1) * 16)
        });
        if !written {
            self.early_saves.fetch_add(1, Ordering::AcqRel);
        }
        self.saves.lock().unwrap().push(*item);
        self.held.lock().unwrap().insert((item.leaf.0, item.key.0));
        self.done.lock().unwrap().push(TierCompletion::Save {
            replica,
            id: item.id,
            ok: true,
        });
    }
    fn poll(&self) -> Vec<TierCompletion> {
        std::mem::take(&mut *self.done.lock().unwrap())
    }
}

/// The stages' proposals with matching ratios and progressively larger pools.
fn agreed_plan(geometry: &BatchGeometry) -> engine_kv::pool::Plan {
    let leaves = if geometry.glm {
        // GLM's three KV groups: the MLA latent over every layer, then the
        // indexer's keys and scales over the full layers only. A self-drafting
        // last stage adds the NextN layer's own three.
        let names: &[&str] = if geometry.draft_width > 0 {
            &[
                "g0.mla",
                "g1.idx_keys",
                "g2.idx_scales",
                "g3.mla",
                "g4.idx_keys",
                "g5.idx_scales",
            ]
        } else {
            &["g0.mla", "g1.idx_keys", "g2.idx_scales"]
        };
        names
            .iter()
            .map(|name| ProposalLeaf {
                name: (*name).into(),
                window_tokens: None,
                ratio: 1,
                cacheable: true,
                private_pages: false,
                rows: ProposalRows::Paged,
            })
            .collect()
    } else if geometry.full_attention {
        vec![
            ProposalLeaf {
                name: "g0.full".into(),
                window_tokens: None,
                ratio: 1,
                cacheable: true,
                private_pages: false,
                rows: ProposalRows::Paged,
            },
            ProposalLeaf {
                name: "g1.full".into(),
                window_tokens: None,
                ratio: 1,
                cacheable: true,
                private_pages: false,
                rows: ProposalRows::Paged,
            },
        ]
    } else {
        vec![
            ProposalLeaf {
                name: "g0.window".into(),
                window_tokens: Some(16),
                ratio: 1,
                cacheable: !geometry.uncached_window,
                private_pages: false,
                rows: ProposalRows::Paged,
            },
            ProposalLeaf {
                name: "g1.full".into(),
                window_tokens: None,
                ratio: 1,
                cacheable: true,
                private_pages: false,
                rows: ProposalRows::Paged,
            },
        ]
    };
    // `huge_pages` usable beside each leaf's pinned one.
    let pinned = u32::try_from(leaves.len()).expect("leaf count fits u32");
    let proposals: Vec<_> = (0..geometry.stages)
        .map(|stage| StageProposal {
            leaves: leaves.clone(),
            huge_bytes: 1 << 20,
            huge_pages: geometry.huge_pages + pinned + stage * 8,
        })
        .collect();
    agree_stages(
        &proposals,
        &PoolShape {
            page_size: 16,
            max_seq_len: 128,
            max_batch_size: u32::try_from(geometry.seats).unwrap(),
            prefix_caching: geometry.prefix_caching,
        },
    )
    .unwrap()
    .1
}

#[allow(dead_code)] // Shared fixture fields serve different integration binaries.
struct Harness {
    engine: Arc<PipelineEngine>,
    /// Each stage's export side, when the geometry asked for one.
    exports: Vec<FakeExport>,
    /// Each stage's dKV store, when the geometry asked for one.
    tiers: Vec<Arc<FakeTier>>,
    tail_hold: Arc<AtomicUsize>,
    tail_hold_step: Arc<AtomicUsize>,
    export_hold: Arc<AtomicUsize>,
    fail_export: Arc<std::sync::atomic::AtomicBool>,
    export_calls_done: Arc<AtomicUsize>,
    endpoints: Vec<String>,
    drain_fail: Arc<AtomicUsize>,
    plans: Vec<Plans>,
    drains: Arc<AtomicUsize>,
    shutdown: Vec<oneshot::Sender<()>>,
    servers: Vec<JoinHandle<Result<(), tonic::transport::Error>>>,
}
#[allow(dead_code)] // Shared by integration binaries exercising different lifecycles.
impl Harness {
    async fn start(window: usize, overlap: bool, failure: bool) -> Self {
        Self::start_with_peer_drain(window, overlap, failure, false).await
    }
    async fn start_with_peer_drain(
        window: usize,
        overlap: bool,
        failure: bool,
        peer_drain: bool,
    ) -> Self {
        Self::start_with_generation(window, overlap, failure, peer_drain, 64, vec![9]).await
    }
    async fn start_with_generation(
        window: usize,
        overlap: bool,
        failure: bool,
        peer_drain: bool,
        vocab_size: usize,
        eos: Vec<i64>,
    ) -> Self {
        Self::start_with_geometry(
            window,
            overlap,
            failure,
            peer_drain,
            vocab_size,
            eos,
            BatchGeometry {
                max_rows: 1,
                microbatch_rows: 1,
                ..BatchGeometry::default()
            },
        )
        .await
    }
    async fn start_with_geometry(
        window: usize,
        overlap: bool,
        failure: bool,
        peer_drain: bool,
        vocab_size: usize,
        eos: Vec<i64>,
        geometry: BatchGeometry,
    ) -> Self {
        Self::try_start_with_geometry(
            window, overlap, failure, peer_drain, vocab_size, eos, geometry,
        )
        .await
        .unwrap_or_else(|e| panic!("pipeline start: {e}"))
    }
    /// [`Self::start_with_geometry`], returning the coordinator's refusal
    /// instead of panicking on it.
    #[allow(clippy::too_many_lines)]
    async fn try_start_with_geometry(
        window: usize,
        overlap: bool,
        failure: bool,
        peer_drain: bool,
        vocab_size: usize,
        eos: Vec<i64>,
        geometry: BatchGeometry,
    ) -> Result<Self, String> {
        let peer_drain = peer_drain.then(|| Arc::new((Mutex::new(0), Condvar::new())));
        let identity = PipelineIdentity {
            replica_id: "test".into(),
            epoch: 7,
        };
        let plans: Vec<Plans> = (0..geometry.stages)
            .map(|_| Arc::new(Mutex::new(vec![])))
            .collect();
        let head_count = Arc::new(AtomicUsize::new(0));
        let tail_hold = Arc::new(AtomicUsize::new(0));
        let tail_hold_step = Arc::new(AtomicUsize::new(0));
        let export_hold = Arc::new(AtomicUsize::new(0));
        let fail_export = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let export_calls_done = Arc::new(AtomicUsize::new(0));
        let drain_fail = Arc::new(AtomicUsize::new(0));
        let mut endpoints = vec![];
        let drains = Arc::new(AtomicUsize::new(0));
        let mut workers = vec![];
        let mut shutdown = vec![];
        let mut servers = vec![];
        let agreed = agreed_plan(&geometry);
        let leaf_ratios: Vec<u32> = agreed.leaves.iter().map(|l| l.ratio).collect();
        let tiers: Vec<Arc<FakeTier>> = if geometry.dkv {
            (0..geometry.stages)
                .map(|_| Arc::new(FakeTier::default()))
                .collect()
        } else {
            vec![]
        };
        let fabric = engine_disagg::LoopbackFabric::new();
        let contract = engine_disagg::pipeline::PipelineContract::from_manifest(
            &manifest_with_stages(geometry.stages),
        )
        .unwrap();
        let exports: Vec<FakeExport> = if geometry.export {
            (0..geometry.stages)
                .map(|stage| fake_export(&fabric, &contract, stage, agreed.huge_pages as usize))
                .collect()
        } else {
            vec![]
        };
        for (tier, log) in tiers.iter().zip(&plans) {
            *tier.plans.lock().unwrap() = Some(log.clone());
        }
        for (stage, log) in plans.iter().enumerate() {
            let uuids = vec![format!("fake-gpu-{stage}")];
            let service = WorkerService::new(
                WorkerConfig {
                    identity: identity.clone(),
                    manifest_sha256: vec![7; 32],
                    nccl_unique_id: vec![0; 128],
                    stage_id: u32::try_from(stage).unwrap(),
                    num_stages: geometry.stages,
                    device_uuids: uuids.clone(),
                    leaf_ratios: leaf_ratios.clone(),
                    huge_pages: agreed.huge_pages,
                    max_rows: geometry.max_rows,
                    max_tokens: geometry.max_tokens,
                    window,
                },
                {
                    let stage_runner = TieredStage::new(
                        FakeStage {
                            stage,
                            stages: geometry.stages as usize,
                            peer_drain: peer_drain.clone(),
                            drain_fail: drain_fail.clone(),
                            tail_hold: tail_hold.clone(),
                            tail_hold_step: tail_hold_step.clone(),
                            plans: log.clone(),
                            head_count: head_count.clone(),
                            drains: drains.clone(),
                            wait_for_second_head: overlap && stage + 1 == geometry.stages as usize,
                            fail: failure && stage + 1 == geometry.stages as usize,
                            drafts: geometry.draft_width,
                            accept: geometry.accepted_drafts,
                        },
                        tiers.get(stage).map(|tier| StageTier {
                            backend: tier.clone(),
                            in_flight: Box::new(|| (0, 0)),
                            orders_saves: false,
                            held_leaves: 2,
                        }),
                    );
                    let inner = match exports.get(stage) {
                        Some(export) => stage_runner.with_export(
                            engine_driver::pipeline::export::StageExport::new(
                                export.connector.clone(),
                                16,
                                2,
                            ),
                        ),
                        None => stage_runner,
                    };
                    ControlledStage {
                        inner,
                        export_hold: export_hold.clone(),
                        fail_export: fail_export.clone(),
                        export_calls_done: export_calls_done.clone(),
                    }
                },
            )
            .unwrap();
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let (sender, receiver) = oneshot::channel();
            shutdown.push(sender);
            servers.push(tokio::spawn(
                tonic::transport::Server::builder()
                    .add_service(PipelineWorkerServer::new(service))
                    .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                        let _ = receiver.await;
                    }),
            ));
            endpoints.push(format!("http://{address}"));
            workers.push(WorkerConnection {
                endpoint: format!("http://{address}"),
                initialize: PipelineInitializeRequest {
                    identity: Some(identity.clone()),
                    protocol_version: engine_pp::manifest::PROTOCOL_VERSION,
                    manifest_sha256: vec![7; 32],
                    stage_id: u32::try_from(stage).unwrap(),
                    num_stages: geometry.stages,
                    device_uuids: uuids,
                    nccl_unique_id: vec![0; 128],
                    leaf_ratios: leaf_ratios.clone(),
                    huge_pages: agreed.huge_pages,
                },
            });
        }
        let clients = WorkerClients::connect(workers, window, TIMEOUT)
            .await
            .unwrap();
        let engine = PipelineEngine::start(
            PipelineServingConfig {
                identity,
                shape: PipelineShape::of_manifest(&{
                    let mut manifest = manifest_with_stages(geometry.stages);
                    if geometry.glm {
                        manifest.architecture = "glm_moe_dsa".into();
                        manifest.attention_types = ["full", "shared"]
                            .into_iter()
                            .cycle()
                            .take(manifest.attention_types.len())
                            .map(str::to_owned)
                            .collect();
                        if geometry.stages > 1 {
                            manifest = engine_pp::testing::with_glm_selection(manifest, 8);
                        }
                    }
                    if geometry.full_attention {
                        manifest.architecture = "minimax_m3".into();
                        manifest.attention_types.fill("sparse_attention".into());
                    }
                    manifest.max_rows = geometry.max_rows;
                    manifest.max_tokens = geometry.max_tokens;
                    for stage in &mut manifest.stages {
                        for tensor in stage
                            .boundary_inputs
                            .iter_mut()
                            .chain(&mut stage.boundary_outputs)
                        {
                            tensor.shape[0] = geometry.max_tokens;
                        }
                    }
                    if geometry.draft_width > 0 {
                        manifest.stages.last_mut().unwrap().speculation = Some(Speculation {
                            self_draft: geometry.glm,
                            method: "mtp".into(),
                            draft_tokens: geometry.draft_width,
                            acceptance: if geometry.stochastic_acceptance {
                                "stochastic"
                            } else {
                                "greedy"
                            }
                            .into(),
                            draft_weights: Artifact {
                                path: format!("stage-{}.draft-weights.json", geometry.stages - 1),
                                sha256: digest_hex(b"draft"),
                            },
                            checkpoint_weights_sha256: std::collections::BTreeMap::new(),
                            config_sha256: digest_hex(b"draft config"),
                        });
                    }
                    manifest
                })
                .unwrap(),
                plan: agreed,
                window,
                admission_queue: geometry.admission_queue,
                active_seats: geometry.active_seats,
                max_load_delay: geometry.max_load_delay,
                request_overhead_tokens: geometry.request_overhead_tokens,
                nominal_drain_tps: geometry.nominal_drain_tps,
                token_budget: geometry.token_budget,
                microbatch_rows: geometry.microbatch_rows,
                vocab_size,
                eos,
                progress_timeout: TIMEOUT,
                export_call_timeout: TIMEOUT,
                tier_call_timeout: TIMEOUT,
                prefill_only: geometry.prefill_only,
                dkv: geometry.dkv,
                host_tier: false,
                sampled: geometry.sampled,
                reasoning: geometry.reasoning,
                export: geometry.export.then(|| {
                    engine_driver::pipeline::export::PipelineExportConfig {
                        capabilities: engine_core::disagg::DisaggCapabilities {
                            kv_export: true,
                            schema_version: engine_disagg::pipeline::PIPELINE_SCHEMA_VERSION,
                            compat_digest: vec![5; 32],
                            ..engine_core::disagg::DisaggCapabilities::default()
                        },
                        contract: contract.clone(),
                    }
                }),
                media: geometry.media.clone(),
            },
            clients,
        )?;
        Ok(Self {
            engine,
            exports,
            tiers,
            tail_hold,
            tail_hold_step,
            export_hold,
            fail_export,
            export_calls_done,
            endpoints,
            drain_fail,
            plans,
            drains,
            shutdown,
            servers,
        })
    }
    async fn shutdown(self) {
        self.engine.stop();
        self.engine.wait_for_shutdown(TIMEOUT).await.unwrap();
        tokio::time::timeout(TIMEOUT, async {
            while self.drains.load(Ordering::Acquire) != self.plans.len() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("every worker must drain");
        self.close_servers().await;
    }
    async fn close_servers(self) {
        for sender in self.shutdown {
            let _ = sender.send(());
        }
        for server in self.servers {
            tokio::time::timeout(TIMEOUT, server)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        }
    }
}
async fn tokens(stream: &AsyncTokenStream) -> Vec<i64> {
    tokio::time::timeout(TIMEOUT, async {
        let mut tokens = vec![];
        while let Some(token) = stream.pop().await {
            tokens.push(token);
        }
        tokens
    })
    .await
    .expect("request must complete")
}
/// Every row `stage` ran for `request`, in order.
fn rows_of(harness: &Harness, stage: usize, request: u64) -> Vec<engine_proto::v1::PipelineRow> {
    let rows: Vec<_> = harness.plans[stage]
        .lock()
        .unwrap()
        .iter()
        .flat_map(|plan| plan.rows.clone())
        .filter(|row| row.request_id == request)
        .collect();
    assert!(!rows.is_empty(), "request ran");
    rows
}
