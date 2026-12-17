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
//! Process supervision for pipeline-parallel serving, on one node or, with
//! `--pp-nodes`, across several (see [`nodes`]).

mod nodes;

use std::{
    fs,
    net::IpAddr,
    os::unix::{fs::DirBuilderExt, process::CommandExt},
    path::{Path, PathBuf},
    process::{Child, Command, ExitCode},
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use clap::{CommandFactory, FromArgMatches, Parser};
use engine_core::{
    EngineHandle, RequestImage, Submission,
    pipeline_artifact::{PipelineArtifact, VisionMetadata},
};
use engine_driver::pipeline::{
    PipelineEngine, PipelineServingConfig, PipelineShape,
    agreement::{PoolShape, StageProposal, agree_stages},
    export::{ExportFabric, Published, StageFabric},
    stage_tier::{DecoderShare, TieredStage},
    startup::{
        AGREED_PLAN_FILE, ArtifactSource, Bootstrap, DkvSwitches, StageArtifactVision, StageSource,
        StageVisionSource, artifact_digest, checkpoint_summary, first_stage_checkpoint, load_stage,
        new_nccl_id, stage_vision, stage_vision_checkpoint, stage_vision_source, write_json,
    },
};
use engine_pp::{
    client::{WorkerClients, WorkerConnection},
    coordinator::MAX_WINDOW,
    manifest::{PROTOCOL_VERSION, PipelineManifest},
    worker::{WorkerConfig, WorkerService},
};
use engine_proto::v1::{PipelineInitializeRequest, pipeline_worker_server::PipelineWorkerServer};
use engine_rt::{
    PipelineMedia, PipelineStageRunner,
    vision_preprocess_graph::{GraphImagePreprocessor, GraphVideoPreprocessor},
};
use engine_server::{
    admin::EngineAdminImpl,
    health::HealthHandle,
    media::{MediaPreprocessor, PullMode},
    server::InferenceServer,
    service::{InferenceServiceImpl, ModelInfo},
};
use serde::{Deserialize, Serialize};
use tokio_stream::{StreamExt, wrappers::TcpListenerStream};

use crate::config_origin::ConfigOrigins;

#[derive(Parser)]
#[command(
    name = "engine-cli pipeline",
    about = "Pipeline-parallel serving (Gemma4, MiniMax-M3.1) on one node or several"
)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent command-line switches"
)]
pub(crate) struct Args {
    /// YAML file of this subcommand's flags, keyed by long name without `--`.
    /// The command line wins over a flag's environment variable, which wins
    /// over the file.
    #[arg(long, value_name = "YAML")]
    config_file: Option<PathBuf>,
    /// Print every setting with its value and where it came from to stderr
    /// at startup, then serve as usual.
    #[arg(long)]
    print_config: bool,
    #[arg(long, required_unless_present_any = ["worker", "model"])]
    manifest: Option<PathBuf>,
    /// The pipeline artifact `max export --pipeline-parallel-partition`
    /// writes, which holds every stage. Each stage boots from its part of
    /// the artifact.
    #[arg(
        long,
        value_name = "ARTIFACT",
        conflicts_with = "manifest",
        requires_all = ["weights_path", "served_model_name"]
    )]
    model: Option<PathBuf>,
    /// The checkpoint directory the artifact's weight entries name.
    #[arg(long, alias = "weights", requires = "model")]
    weights_path: Option<PathBuf>,
    /// The checkpoint the artifact's draft weight entries name, when the
    /// target's checkpoint does not ship the draft: a speculating last
    /// stage's, or the draft whose context the stages write.
    #[arg(long, requires = "model")]
    spec_model_path: Option<PathBuf>,
    /// Decodes eagerly on every stage. Each stage captures its decode graphs
    /// by default, as an engine serving one artifact does; a follower node
    /// takes the leader's setting.
    #[arg(long, requires = "model")]
    no_device_graph_capture: bool,
    /// One distinct GPU per stage, in stage order. With `--pp-nodes`, one per
    /// stage this node runs.
    #[arg(long, default_value = "0,1")]
    devices: String,
    /// Nodes the replica spans. Each runs this command with its own GPUs in
    /// `--devices` and the same bundle; node 0, the leader, runs stage 0, the
    /// coordinator and the public server, and every later node runs the
    /// stages after the lower ranks'.
    #[arg(long, default_value_t = 1)]
    pp_nodes: u32,
    /// This node's rank: 0 for the leader.
    #[arg(long, default_value_t = 0)]
    pp_node_rank: u32,
    /// The leader's `HOST:PORT`. The leader listens on the port on every
    /// interface; a follower dials the address until the leader answers.
    #[arg(long)]
    pp_rendezvous: Option<String>,
    /// The address a follower's stage workers listen on and the coordinator
    /// dials. Unset, the follower's address on its connection to the leader.
    #[arg(long)]
    pp_advertise_address: Option<IpAddr>,
    #[arg(long, default_value = "0.0.0.0:8090")]
    address: String,
    /// HTTP bind address for the coordinator's Prometheus `/metrics`
    /// endpoint. Empty string disables the endpoint.
    #[arg(long, default_value = "0.0.0.0:9090")]
    metrics_address: String,
    /// Work tickets in flight across the pipeline, 1 to `MAX_WINDOW`.
    #[arg(long, default_value_t = 1, value_parser = parse_window)]
    window: u32,
    /// The bound on requests waiting for a seat or KV pages (it caps a queue,
    /// it is not a memory knob); a request that finds the queue full fails with
    /// `RESOURCE_EXHAUSTED`, and 0 refuses any request that does not fit on
    /// arrival. The seated cap is the compiled row capacity.
    #[arg(long, default_value_t = 0)]
    admission_queue: usize,
    /// The most requests loading, computing or minting their export at once;
    /// a published export a decoder has yet to read does not count. Requests
    /// past it wait in the admission queue holding no KV pages. 0 uses the
    /// compiled seat count; above it fails startup.
    #[arg(long, default_value_t = 0)]
    pp_active_seats: usize,
    /// The longest predicted load delay a request is admitted with, in
    /// milliseconds: the work ahead of it over the measured drain rate, plus
    /// its share of the ticket window. One predicted past it is refused with
    /// `RESOURCE_EXHAUSTED` before any compute. 0 refuses nothing on
    /// prediction.
    #[arg(long, default_value_t = 0)]
    pp_max_load_delay_ms: u64,
    /// A request's fixed cost in prompt-token equivalents, added to its
    /// uncached tokens when the load delay is predicted. Fit per model: pod
    /// time per request over pod time per token. The default is
    /// MiniMax-M3.1's on eight stages; at most 2^20.
    #[arg(
        long,
        default_value_t = engine_driver::pipeline::DEFAULT_REQUEST_OVERHEAD_TOKENS
    )]
    pp_request_overhead_tokens: u64,
    /// The work per second (uncached prompt tokens plus each request's
    /// overhead) load-delay predictions price at before the coordinator has
    /// seen its ticket window full, and the least they price at after: a
    /// saturated rate measured for this model and split. 0 refuses nothing on
    /// prediction until the window first fills.
    #[arg(long, default_value_t = 0)]
    pp_nominal_drain_tps: u64,
    /// Row cap per microbatch; zero uses the compiled capacity.
    #[arg(long, default_value_t = 0)]
    microbatch_rows: usize,
    /// Tokens per work ticket; zero uses the compiled capacity.
    #[arg(long, default_value_t = 0)]
    token_budget: usize,
    /// Fraction of each GPU's memory the stage's weights, activations and KV
    /// pool may use: the one knob that sizes the pool.
    #[arg(long, default_value_t = 0.9)]
    device_memory_utilization: f64,
    /// Most of a KV page a leaf may spend on pad bytes so the KV leaves tile a
    /// smaller huge page (MAX's Jenga padding). `0` plans the exact LCM, as
    /// before; `0.1` enables padding. Every pipeline stage must use the same
    /// value.
    #[arg(
        long,
        env = "MODULAR_KV_JENGA_MAX_PADDING_FRACTION",
        default_value_t = 0.0
    )]
    kv_jenga_max_padding_fraction: f64,
    #[arg(long, default_value_t = 600)]
    startup_timeout_secs: u64,
    #[arg(long, default_value_t = 60)]
    work_timeout_secs: u64,
    /// How long the stages may take to mint or release one export. A stage
    /// past it was held in a plan that long, and fails the replica.
    #[arg(long, default_value_t = 60)]
    pp_export_timeout_secs: u64,
    /// How long a dKV load, save or poll call waits for a stage's answer. A
    /// stage past it faults the tier, which pauses saves.
    #[arg(long, default_value_t = 10)]
    pp_tier_call_timeout_secs: u64,
    /// How many times a replica that fails while serving reloads its stages
    /// under the same endpoint before the process exits. Each restart fails
    /// the requests in flight. Zero exits on the first failure. One node only.
    #[arg(long, default_value_t = 0)]
    pp_max_restarts: u32,
    /// Caps the shutdown waits to fit a supervisor's termination budget; unset
    /// leaves them at a multiple of `--work-timeout-secs`.
    #[arg(long)]
    shutdown_timeout_secs: Option<u64>,
    /// The model name the pipeline serves under, which the vocab fingerprint
    /// is read for. A manifest pipeline defaults to
    /// `nvidia/Gemma-4-31B-IT-NVFP4`.
    #[arg(long)]
    served_model_name: Option<String>,
    /// The model build this pipeline serves. Every `Generate` answer carries
    /// it, and the orchestrator sends it to API clients in the
    /// `X-Model-Version` response header. Unset sends nothing.
    #[arg(long, value_parser = crate::parse_model_version)]
    model_version: Option<tonic::metadata::MetadataValue<tonic::metadata::Ascii>>,
    /// Exports completed prefixes for independent complete decode replicas.
    #[arg(long)]
    disagg_export: bool,
    /// dKV endpoint each stage's tier stores its layers of completed pages
    /// in and loads matching prefixes from (the PP-only tier path). Needs
    /// `--enable-prefix-caching` and `MODULAR_DKV_TENANT_ID`.
    #[arg(long)]
    dkv_endpoint: Option<String>,
    /// As the complete engine's flag: each stage's dKV connectors keep the
    /// blocks of one placement key, the first publisher's request id, in one
    /// G1 region.
    #[arg(
        long,
        env = "MACH_DKV_SEQUENCE_MAJOR_STRIPING",
        default_value = "false",
        value_parser = crate::parse_switch
    )]
    dkv_sequence_major_striping: bool,
    /// A complete decoder's dKV share that each stage reads its layers of
    /// past what its own share holds, so a later turn reuses the KV the
    /// decoder generated. The JSON the decoder logs as `decoder_share` once
    /// its pipeline import comes up, with `endpoint` set to an address the
    /// stages reach. A share whose hand-off digest is not this pipeline's
    /// fails startup.
    #[arg(long, requires = "dkv_endpoint", value_parser = parse_decoder_share)]
    dkv_decoder_share: Option<DecoderShare>,
    /// Asks a stage's dKV once more when it sheds a tier lookup's presence
    /// query, as it does while its light lane's backlog is full, rather than
    /// reading every page of the lookup as a miss.
    #[arg(long, requires = "dkv_endpoint")]
    dkv_retry_shed_presence: bool,
    /// As the complete engine's flag, for every stage's tier: the budget for
    /// a round's load lease before it is served as a miss. 0 or unset keeps
    /// engine-dkv's built-in 500 ms.
    #[arg(long, requires = "dkv_endpoint")]
    dkv_load_timeout_ms: Option<u64>,
    /// As the complete engine's flag, for every stage's load breakers (one
    /// per dKV share a stage reads, the decoder share included): how long an
    /// open breaker skips dKV before one round probes it again. Unset keeps
    /// 10 s.
    #[arg(long, requires = "dkv_endpoint")]
    dkv_load_breaker_cooldown_ms: Option<u64>,
    /// As the complete engine's flag, for every stage's load breakers: the
    /// degraded rounds that open one. Unset keeps 3; 0 is refused.
    #[arg(long, requires = "dkv_endpoint", value_parser = clap::value_parser!(u32).range(1..))]
    dkv_load_breaker_failure_threshold: Option<u32>,
    /// GiB of pinned host memory for the in-process host/disk KV tier.
    /// GiB of pinned host memory each stage gives the in-process host/disk KV
    /// tier over its own arena, which offloads and reloads its layers of
    /// every cache page, a hybrid's recurrent state included, without an
    /// external dKV store. Unset leaves the tier off. Needs
    /// `--enable-prefix-caching` and never `--dkv-endpoint`: one tier serves a
    /// cache. The budget is per stage, so a node pins stages times this.
    #[arg(long)]
    host_offload_max_gb: Option<f64>,
    /// Directory of each stage's disk last level, under a `stage-N`
    /// subdirectory, deleted at shutdown. Unset auto-creates one per stage
    /// under the system temp dir.
    #[arg(long)]
    disk_offload_dir: Option<String>,
    /// GiB cap of each stage's disk last level. Unset is twice the stage's
    /// device page pool; 0 turns the disk level off.
    #[arg(long)]
    disk_offload_max_gb: Option<f64>,
    /// Open the disk level with `O_DIRECT`; needs a disk level.
    #[arg(long)]
    disk_offload_direct_io: bool,
    /// `mlock` the host tier's registered staging.
    #[arg(long)]
    host_staging_mlock: bool,
    /// Concurrent host-to-device onload copies per stage. Unset is 1.
    #[arg(long)]
    num_h2d_onload_lanes: Option<u32>,
    /// Disk I/O worker threads per stage's disk level. Unset is 32.
    #[arg(long)]
    num_disk_workers: Option<u32>,
    /// How the host tier allocates its pinned staging: `registered`
    /// (default) or `driver`.
    #[arg(long)]
    host_staging_alloc: Option<String>,
    /// One-token prefill: every request ends at its first token, holds no KV
    /// for it, and with `--dkv-endpoint` stores its prompt for later turns.
    #[arg(long, conflicts_with = "disagg_export")]
    prefill_only: bool,
    /// Keeps completed prompts' KV pages in the pool, evicting the least
    /// recently used, so a prompt extending one reads its prefix in place
    /// (window leaves included).
    #[arg(long)]
    enable_prefix_caching: bool,
    /// Checkpoint directory for stages that read the original checkpoint,
    /// overriding the path the export recorded. A `DSpark` draft the export
    /// found inside the checkpoint (`<checkpoint>/dspark`) moves with it.
    #[arg(long)]
    stage_weights: Option<PathBuf>,
    /// Takes the argmax on the host instead of the bundle's sampler MEF, as
    /// for logit dumps (`MACH_ARGMAX_LOGITS_FILE`); only greedy requests are
    /// served.
    #[arg(long)]
    no_sampler: bool,
    /// Vision MEF the first stage encodes requests' images with: for
    /// MiniMax-M3.1 a single-device `gen_mef --vision-only` export, for
    /// GLM-5.3-Flash a `max export` artifact (`.m`) of the checkpoint, whose
    /// vision graph, preprocessing and media layout the replica serves. The
    /// replica then accepts images and advertises multimodal input. Without
    /// it, a bundle whose manifest names a vision artifact serves that one.
    #[arg(long)]
    vision_mef_path: Option<PathBuf>,
    /// Deadline for one pull of an image's embeddings from the disaggregated
    /// encoder the router named on it, from when the pull takes its slot, the
    /// encoder's wait for its own encode included. A pull that misses it encodes on
    /// stage 0 instead. `0`, the default, ignores named encoders and always
    /// encodes on stage 0. Ignored when stage 0 encodes no images: neither
    /// `--vision-mef-path`, the bundle nor the pipeline artifact names a
    /// vision graph.
    #[arg(long, default_value_t = 0)]
    encoder_pull_timeout_ms: u64,
    /// Embedding pulls in flight at once across all requests. A pull past
    /// this encodes on stage 0 instead of waiting, unless its image came
    /// without its bytes: that waits for a slot up to one
    /// `--encoder-pull-timeout-ms` per wave of the request's waiting images
    /// over this many slots. `0` disables pulls.
    #[arg(long, default_value_t = 16)]
    encoder_pull_concurrency: usize,
    /// Connections one embedding pull is striped across.
    #[arg(long, default_value_t = 8)]
    encoder_pull_stripes: usize,
    /// Registered host memory that embedding pulls READ into over NIXL,
    /// through a read-only transport on the fabric stage 0's export built,
    /// when an image carries a media handle; `0` keeps every pull on TCP and
    /// reads no handle. The landing registers with that transport once the
    /// replica serves. A read's rows are copied out as it completes, so it
    /// holds the landing only while in flight: size it as on an engine
    /// (`engine-cli --help`). Unset, it takes the engine's default on a `dkv`
    /// build with `--disagg-export` and is `0` otherwise; a value given
    /// without them is ignored with a warning, and pulls stay on TCP.
    #[arg(long)]
    encoder_pull_rdma_landing_bytes: Option<usize>,
    /// GPU memory pulls READ rows into. A pipeline lands pulled rows in host
    /// memory only, so anything but `0` fails startup.
    #[arg(long, default_value_t = 0)]
    encoder_pull_gpu_landing_bytes: usize,
    /// `preferred` encodes an image on stage 0 when its pull fails;
    /// `required` never runs stage 0's tower and refuses an image it cannot
    /// pull, so images wait at the encoder pool instead of on the pipeline's
    /// serial path. Needs `--vision-mef-path` or a pipeline artifact
    /// (`--model`), and a positive `--encoder-pull-timeout-ms` and
    /// `--encoder-pull-concurrency`.
    #[arg(long, value_enum, default_value_t = PipelinePullMode::Preferred)]
    encoder_pull_mode: PipelinePullMode,
    /// Read an image's rows on stage 0 through the media handle the router
    /// puts beside its encoder endpoint, with a one-sided NIXL read, instead
    /// of pulling them; anything wrong with the handle pulls by endpoint.
    /// Advertised as `encoder_import` once pulls READ through stage 0's
    /// export fabric, so it needs `--disagg-export`, a `dkv` build and a
    /// nonzero `--encoder-pull-rdma-landing-bytes` (the default with
    /// both). On by default;
    /// `--encoder-handles=false` turns it off.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        default_value_t = true
    )]
    encoder_handles: bool,
    /// Device-0 bytes stage 0's KV pool leaves free for the vision tower's
    /// activations. Unset reserves nothing: the tower runs inside the
    /// ledger's margin and the utilization headroom. Ignored when stage 0
    /// encodes no images: neither `--vision-mef-path` nor the bundle names a
    /// vision artifact. A pipeline artifact's first stage measures its
    /// encoder instead.
    #[arg(long)]
    vision_encoder_reserve_bytes: Option<usize>,
    /// Accepted only to be refused: the fallback eager peak applies to
    /// artifact serving only, so this errors at validation.
    #[arg(long)]
    fallback_eager_peak_bytes: Option<u64>,
    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// Accepted only to be refused, like `--fallback-eager-peak-bytes`.
    #[arg(long)]
    device_resident_bytes: Option<u64>,
    #[arg(long, hide = true)]
    worker: Option<PathBuf>,
}

#[derive(Deserialize, Serialize)]
struct Ready {
    endpoint: String,
}

/// A spawned stage process, killed and reaped on drop. The child's piped
/// stdin ([`spawn_tail`]) is the supervisor-death pipe: dropping the guard
/// drops the `Child`, which closes the stdin write end, so a surviving old
/// worker's monitor sees EOF.
struct ChildGuard(Child);
impl ChildGuard {
    /// Spawns through [`spawn_tail`].
    fn spawn(command: &mut Command) -> std::io::Result<Self> {
        spawn_tail(command).map(Self)
    }
}
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Stage 0's encoder activation reserve: the flag, and nothing on an
/// encoder-only pipeline, whose registry refuses every image that would
/// launch the tower.
fn vision_reserve_bytes(args: &Args) -> Option<usize> {
    args.vision_encoder_reserve_bytes
        .or((args.encoder_pull_mode == PipelinePullMode::Required).then_some(0))
}

impl Args {
    /// `--served-model-name`, or a manifest pipeline's default.
    fn served_name(&self) -> &str {
        (self.served_model_name.as_deref()).unwrap_or("nvidia/Gemma-4-31B-IT-NVFP4")
    }
}

/// Checks the supervisor's flags before any process starts.
fn validate_args(args: &Args) -> Result<(), String> {
    nodes::validate(args)?;
    if args.model.is_some() {
        if args.stage_weights.is_some() {
            return Err(
                "--stage-weights does not apply to a pipeline artifact (--model): every stage \
                 loads from --weights-path"
                    .into(),
            );
        }
        if args.vision_mef_path.is_some() {
            return Err(
                "--vision-mef-path does not apply to a pipeline artifact (--model), which encodes \
                 images with its own vision graph"
                    .into(),
            );
        }
        if args.vision_encoder_reserve_bytes.is_some() {
            return Err(
                "--vision-encoder-reserve-bytes does not apply to a pipeline artifact (--model), \
                 whose first stage measures its vision encoder"
                    .into(),
            );
        }
    }
    if args.device_memory_utilization.is_nan() || args.device_memory_utilization <= 0.0 {
        return Err("--device-memory-utilization must be positive".into());
    }
    if !(0.0..1.0).contains(&args.kv_jenga_max_padding_fraction) {
        return Err("--kv-jenga-max-padding-fraction must be in [0, 1)".into());
    }
    if args.startup_timeout_secs == 0
        || args.work_timeout_secs == 0
        || args.pp_export_timeout_secs == 0
        || args.pp_tier_call_timeout_secs == 0
        || args.shutdown_timeout_secs == Some(0)
    {
        return Err("deadlines must be positive".into());
    }
    if args.pp_max_restarts > 0 && args.pp_nodes > 1 {
        return Err("--pp-max-restarts serves one node: a follower rejoins by restarting".into());
    }
    if args.encoder_pull_mode == PipelinePullMode::Required
        && ((args.vision_mef_path.is_none() && args.model.is_none())
            || args.encoder_pull_timeout_ms == 0
            || args.encoder_pull_concurrency == 0)
    {
        return Err(
            "--encoder-pull-mode required needs --vision-mef-path or a pipeline artifact \
             (--model), and a positive --encoder-pull-timeout-ms and \
             --encoder-pull-concurrency: stage 0 never encodes, so it must pull every image"
                .into(),
        );
    }
    if args.fallback_eager_peak_bytes.is_some() {
        return Err(super::artifact_only("--fallback-eager-peak-bytes"));
    }
    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    if args.device_resident_bytes.is_some() {
        return Err(super::artifact_only("--device-resident-bytes"));
    }
    // A GPU landing is charged as vision reserve on stage 0, and the stages'
    // agreed pool is the smallest stage's, so it would cost KV on every
    // stage to save one host-to-device copy per image.
    if args.encoder_pull_gpu_landing_bytes > 0 {
        return Err(
            "--encoder-pull-gpu-landing-bytes must be 0: a pipeline lands pulled rows in host \
             memory"
                .into(),
        );
    }
    engine_driver::pipeline::tier_and_export_refusal(
        args.disagg_export,
        args.dkv_endpoint.as_deref(),
        args.enable_prefix_caching,
        host_tier_from_args(args)?.is_some(),
    )
}

/// The in-process host/disk tier `args` ask every stage for, as the complete
/// engine's flags build it: `--host-offload-max-gb` turns it on, and its
/// disk level's and staging's flags belong to it.
///
/// # Errors
/// A tuning flag without the host budget, a bad staging allocator name, or
/// a combination the tier refuses.
fn host_tier_from_args(args: &Args) -> Result<Option<engine_core::HostTierConfig>, String> {
    let Some(host_gb) = args.host_offload_max_gb else {
        let tuned = [
            ("--disk-offload-dir", args.disk_offload_dir.is_some()),
            ("--disk-offload-max-gb", args.disk_offload_max_gb.is_some()),
            ("--disk-offload-direct-io", args.disk_offload_direct_io),
            ("--host-staging-mlock", args.host_staging_mlock),
            ("--host-staging-alloc", args.host_staging_alloc.is_some()),
            (
                "--num-h2d-onload-lanes",
                args.num_h2d_onload_lanes.is_some(),
            ),
            ("--num-disk-workers", args.num_disk_workers.is_some()),
        ];
        return match tuned.iter().find(|(_, set)| *set) {
            Some((flag, _)) => Err(format!(
                "{flag} belongs to the host tier: set --host-offload-max-gb to serve one"
            )),
            None => Ok(None),
        };
    };
    if !(host_gb.is_finite() && host_gb > 0.0) {
        return Err("--host-offload-max-gb must be a positive number of GiB".to_owned());
    }
    let staging_alloc = match args.host_staging_alloc.as_deref() {
        None | Some("registered") => engine_core::HostStagingAlloc::Registered,
        Some("driver") => engine_core::HostStagingAlloc::Driver,
        Some(other) => {
            return Err(format!(
                "--host-staging-alloc takes `registered` or `driver`, not `{other}`"
            ));
        }
    };
    let to_bytes = |gb: f64| (gb * 1024.0 * 1024.0 * 1024.0).round() as usize;
    let tier = engine_core::HostTierConfig {
        host_bytes: to_bytes(host_gb),
        disk_dir: args.disk_offload_dir.clone(),
        disk_max_bytes: args.disk_offload_max_gb.map(to_bytes),
        disk_direct_io: args.disk_offload_direct_io,
        staging_mlock: args.host_staging_mlock,
        staging_alloc,
        onload_lanes: args.num_h2d_onload_lanes.map(|n| n as usize),
        disk_workers: args.num_disk_workers.map(|n| n as usize),
    };
    if tier.staging_mlock && tier.staging_alloc == engine_core::HostStagingAlloc::Driver {
        return Err(
            "--host-staging-mlock applies to --host-staging-alloc=registered; \
             driver-allocated staging is already owned by the driver"
                .to_owned(),
        );
    }
    if tier.disk_max_bytes == Some(0) {
        if tier.disk_workers.is_some() {
            return Err("--num-disk-workers sets the disk level's I/O threads, and \
                 --disk-offload-max-gb 0 turns the disk level off"
                .to_owned());
        }
        if tier.disk_direct_io {
            return Err("--disk-offload-direct-io opens the disk level, and \
                 --disk-offload-max-gb 0 turns the disk level off"
                .to_owned());
        }
    }
    Ok(Some(tier))
}

/// Runs the supervisor (or, with `--worker`, a stage) for `args`, which are
/// the `pipeline` subcommand's flags. `ignored` names regular flags dropped by
/// [`super::pipeline_args::translate`].
pub(super) fn main(args: Vec<String>, ignored: &[&str]) -> ExitCode {
    let cmdline = std::iter::once("engine-cli pipeline".to_string()).chain(args);
    let expanded = match super::config_file::expand_config(&Args::command(), cmdline) {
        Ok(expanded) => expanded,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::from(2);
        }
    };
    let origins = ConfigOrigins::new(Args::command(), &expanded);
    let parsed = Args::command()
        .try_get_matches_from(&expanded.argv)
        .and_then(|matches| Args::from_arg_matches(&matches).map(|args| (args, matches)));
    let (mut args, matches) = match parsed {
        Ok(parsed) => parsed,
        Err(error) => return origins.report_clap_error(&error, None),
    };
    let annotate = |error: &str| origins.annotate(Some(&matches), error);
    if args.print_config && args.worker.is_none() {
        eprint!("{}", origins.table(&matches));
    }
    let (device, stage) = if let Some(path) = &args.worker {
        match read_json::<Bootstrap>(path) {
            Ok(boot) => (boot.device_uuid, Some(boot.stage_id)),
            Err(error) => {
                eprintln!("{error}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let selected = args
            .devices
            .split(',')
            .map(str::to_string)
            .collect::<Vec<_>>();
        match resolve_uuids(&selected) {
            Ok(devices) => {
                args.devices = devices.join(",");
                (devices[0].clone(), None)
            }
            Err(error) => {
                eprintln!("{}", annotate(&error));
                return ExitCode::FAILURE;
            }
        }
    };
    if device.is_empty() {
        eprintln!("pipeline requires a visible GPU");
        return ExitCode::FAILURE;
    }
    // A stage worker dies with its supervisor: the supervisor holds the
    // worker's piped stdin, and [`exit_on_supervisor_death`] kills the
    // worker when it reaches EOF. This runs before telemetry, tokio, MAX,
    // or CUDA create threads.
    if stage.is_some() {
        exit_on_supervisor_death();
    }
    // This entry point runs before telemetry, tokio, MAX, or CUDA creates threads.
    unsafe {
        std::env::set_var("CUDA_VISIBLE_DEVICES", device);
    }
    engine_rt::ensure_mojo_jit_lib_paths();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    init_telemetry(&runtime, stage);
    if !ignored.is_empty() {
        tracing::info!(
            flags = %ignored.join(" "),
            "pipeline mode ignores regular engine flags with no pipeline meaning"
        );
    }
    match runtime.block_on(run(args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let failed = annotate(&format!("pipeline failed: {error}"));
            match stage {
                Some(stage) => eprintln!("{}={stage} {failed}", engine_telemetry::PP_STAGE_KEY),
                None => eprintln!("{failed}"),
            }
            // A timed-out native call can outlive tokio tasks; the process is its final fence.
            std::process::exit(1);
        }
    }
}

/// The OTLP exporter built by `engine_telemetry::init` under the `otel` feature
/// needs a tokio context. This entry point builds its runtime before `run`, so
/// the context has to be entered explicitly. A stage process's lines carry
/// its stage.
fn init_telemetry(runtime: &tokio::runtime::Runtime, stage: Option<usize>) {
    let _context = runtime.enter();
    match stage {
        Some(stage) => engine_telemetry::init_pipeline_stage(stage),
        None => engine_telemetry::init(),
    }
}

async fn run(args: Args) -> Result<(), String> {
    if let Some(path) = &args.worker {
        let bootstrap: Bootstrap = read_json(path)?;
        let deadline = Instant::now() + Duration::from_secs(bootstrap.startup_timeout_secs);
        let task = start_worker(bootstrap.clone(), None, None);
        while !bootstrap
            .run_directory
            .join(format!("ready-{}.json", bootstrap.stage_id))
            .exists()
        {
            check_startup(&bootstrap.run_directory, bootstrap.stage_id, deadline)?;
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        return task.await.map_err(|e| e.to_string())?;
    }
    validate_args(&args)?;
    if args.pp_node_rank > 0 {
        return nodes::run_follower(args).await;
    }
    // Bound before the stages start so a bad address fails fast. Stage 0 runs
    // in this process; stages past it are separate processes with no exporter.
    let registry = engine_telemetry::prometheus::install_meter_provider()
        .map_err(|e| format!("failed to install meter provider: {e}"))?;
    engine_telemetry::metrics::set_model(args.served_name().to_owned());
    if !args.metrics_address.is_empty() {
        let listener = tokio::net::TcpListener::bind(&args.metrics_address)
            .await
            .map_err(|e| {
                format!(
                    "failed to bind --metrics-address {:?}: {e}",
                    args.metrics_address
                )
            })?;
        tracing::info!(address = %args.metrics_address, "Prometheus /metrics listening");
        tokio::spawn(async move {
            if let Err(e) = engine_telemetry::prometheus::serve(listener, registry).await {
                tracing::error!("metrics server exited: {e}");
            }
        });
    }
    // The fresh process's reading, which a reload waits to see again.
    let room = if args.pp_max_restarts > 0 {
        device_free_bytes().await
    } else {
        None
    };
    let mut restarts = 0;
    loop {
        match serve_replica(&args).await {
            Ok(()) => return Ok(()),
            Err(exit) if restart_allowed(&exit, restarts, args.pp_max_restarts) => {
                restarts += 1;
                tracing::error!(
                    reason = %exit.reason(),
                    restart = restarts,
                    max_restarts = args.pp_max_restarts,
                    "pipeline replica failed; reloading its stages"
                );
                wait_for_device_room(room).await;
            }
            Err(exit) => return Err(exit.into_reason()),
        }
    }
}

/// Free bytes on this process's first device as the runtime's allocator
/// reports them: the figure a stage's boot sizes against.
async fn device_free_bytes() -> Option<usize> {
    tokio::task::spawn_blocking(|| {
        engine_rt::runtime_bridge::RuntimeBridge::open(&[0])
            .ok()
            .map(|runtime| runtime.free_gpu_memory_bytes_on(0))
    })
    .await
    .ok()
    .flatten()
}

/// The longest a reload waits for the failed in-process stage to give its
/// device memory back to the allocator.
const RELOAD_ROOM_TIMEOUT: Duration = Duration::from_secs(180);

/// Waits until the first device's free bytes are back near `baseline`, the
/// fresh process's reading, or the timeout passes. The failed in-process
/// stage releases its buffers to the allocator some seconds after it stops,
/// and a boot before that finds no room on the device.
async fn wait_for_device_room(baseline: Option<usize>) {
    let started = Instant::now();
    loop {
        tokio::time::sleep(RESTART_DELAY).await;
        let free = device_free_bytes().await;
        let enough = match (baseline, free) {
            (Some(baseline), Some(free)) => free >= baseline / 10 * 9,
            _ => true,
        };
        if enough || started.elapsed() >= RELOAD_ROOM_TIMEOUT {
            tracing::info!(
                ?baseline,
                ?free,
                waited_s = started.elapsed().as_secs(),
                "pipeline reload: device room"
            );
            return;
        }
    }
}

/// How a replica's serve ended, short of a clean shutdown.
#[derive(Debug)]
enum ReplicaExit {
    /// A stage or the coordinator failed while serving. The stages are down
    /// and the requests in flight have been failed; a reload can serve again.
    Failed(String),
    /// Anything else: a boot that did not reach serving, a bound address in
    /// use, a drain past its deadline. A reload would fail the same way.
    Error(String),
}

impl ReplicaExit {
    fn reason(&self) -> &str {
        match self {
            Self::Failed(reason) | Self::Error(reason) => reason,
        }
    }

    fn into_reason(self) -> String {
        match self {
            Self::Failed(reason) | Self::Error(reason) => reason,
        }
    }
}

impl From<String> for ReplicaExit {
    fn from(error: String) -> Self {
        Self::Error(error)
    }
}

impl From<&str> for ReplicaExit {
    fn from(error: &str) -> Self {
        Self::Error(error.to_owned())
    }
}

/// Whether `exit`, the `restarts`th so far, reloads the stages instead of
/// ending the process: only a failure while serving, and only up to
/// `--pp-max-restarts` times.
fn restart_allowed(exit: &ReplicaExit, restarts: u32, max_restarts: u32) -> bool {
    matches!(exit, ReplicaExit::Failed(_)) && restarts < max_restarts
}

/// The vision MEF stage 0 encodes images with: `--vision-mef-path`, else the
/// vision artifact the bundle at `manifest_path` names, once its digest
/// matches the manifest's.
fn stage_vision_path(
    flag: Option<&Path>,
    manifest: &PipelineManifest,
    manifest_path: &Path,
) -> Result<Option<PathBuf>, String> {
    let path = if let Some(path) = flag {
        path.to_path_buf()
    } else {
        let root = manifest_path.parent().ok_or("manifest has no directory")?;
        let Some(path) = manifest.vision_artifact(root)? else {
            return Ok(None);
        };
        tracing::info!(path = %path.display(), "stage 0 encodes images with the bundle's vision artifact");
        path
    };
    path.canonicalize()
        .map(Some)
        .map_err(|e| format!("vision MEF {}: {e}", path.display()))
}

/// How often a reload checks the device for room, and the least it waits.
const RESTART_DELAY: Duration = Duration::from_secs(2);

/// The stages a replica serves, as the supervisor reads them: from a manifest
/// (`--manifest`), or from one pipeline artifact that holds every stage
/// (`--model`).
struct Pipeline {
    source: StageSource,
    /// The identity digest every stage checks.
    digest: Vec<u8>,
    shape: PipelineShape,
    /// The manifest and its path; `None` for a pipeline artifact.
    manifest: Option<(PathBuf, PipelineManifest)>,
    /// The pipeline artifact's logit width and turn-ending token ids; `None`
    /// for a manifest, whose checkpoint configuration holds them.
    tokens: Option<(usize, Vec<i64>)>,
    /// How a pipeline artifact serves images, when it records a vision
    /// graph, which its first stage runs.
    vision: Option<StageVision>,
    /// The pipeline artifact; `None` for a manifest.
    artifact: Option<PipelineArtifact>,
}

/// How a pipeline artifact serves images through the vision graph its
/// first stage runs.
struct StageVision {
    /// How a request's media are readied.
    preprocessor: Arc<MediaPreprocessor>,
    /// The largest image the preprocessor lays out, which stage 0 measures
    /// its vision encoder with; `None` leaves it unmeasured.
    warmup_image: Option<RequestImage>,
    /// The artifact's `vision_config.json`, which routers lay media out by.
    config: RouterVisionConfig,
}

impl Pipeline {
    fn resolve(args: &Args) -> Result<Self, String> {
        if let Some(model) = &args.model {
            let canonical = |path: &PathBuf, flag: &str| {
                path.canonicalize()
                    .map_err(|e| format!("{flag} {}: {e}", path.display()))
            };
            let artifact = canonical(model, "--model")?;
            let weights = canonical(
                (args.weights_path.as_ref()).expect("clap requires --weights-path with --model"),
                "--weights-path",
            )?;
            let draft_weights = (args.spec_model_path.as_ref())
                .map(|path| canonical(path, "--spec-model-path"))
                .transpose()?;
            let read = engine_driver::artifact::stage::read_pipeline(&artifact)?;
            if draft_weights.is_some() && !read.loads_draft {
                return Err("--spec-model-path names a draft, but no stage loads one".into());
            }
            if args.no_sampler && read.shape.speculation.is_some() {
                return Err(
                    "--no-sampler does not apply: the pipeline's fused speculative graph samples \
                     every row"
                        .into(),
                );
            }
            let vision = crate::artifact::vision_media(&read.artifact)
                .map_err(|e| format!("the pipeline artifact cannot serve its images: {e}"))?
                .map(|media| {
                    let warmup_image = crate::artifact::warmup_image(&media.preprocessor);
                    let hidden = media.plan.embedding_width();
                    let preprocessor =
                        artifact_pulls(args, media.preprocessor, &read.artifact, hidden, &weights)?;
                    Ok::<_, String>(StageVision {
                        warmup_image,
                        preprocessor: Arc::new(preprocessor),
                        config: router_vision_config(media.metadata),
                    })
                })
                .transpose()?;
            if vision.is_none() && args.encoder_pull_mode == PipelinePullMode::Required {
                return Err(
                    "--encoder-pull-mode required needs a pipeline artifact that serves images"
                        .into(),
                );
            }
            return Ok(Self {
                digest: artifact_digest(&read.digest).to_vec(),
                source: StageSource::Artifact(ArtifactSource {
                    artifact,
                    weights,
                    draft_weights,
                    capture_decode: !args.no_device_graph_capture,
                }),
                shape: read.shape,
                manifest: None,
                tokens: Some((read.vocab_size, read.eos_token_ids)),
                vision,
                artifact: Some(read.artifact),
            });
        }
        let path = args
            .manifest
            .as_ref()
            .ok_or("manifest missing")?
            .canonicalize()
            .map_err(|e| e.to_string())?;
        // Across nodes the leader holds only its own stages; every worker
        // verifies its artifacts as it loads.
        let (manifest, hash) = if args.pp_nodes > 1 {
            PipelineManifest::read(&path)?
        } else {
            PipelineManifest::load(&path)?
        };
        Ok(Self {
            source: StageSource::Manifest(path.clone()),
            digest: hash.to_vec(),
            shape: PipelineShape::of_manifest(&manifest)?,
            manifest: Some((path, manifest)),
            tokens: None,
            vision: None,
            artifact: None,
        })
    }

    /// The pipeline's KV hand-off contract and the hand-off digest its export
    /// advertises, which a decoder's import and a decoder share must match.
    fn handoff(
        &self,
    ) -> Result<(engine_driver::pipeline::export::PipelineContract, Vec<u8>), String> {
        use engine_driver::pipeline::export;
        if let Some(artifact) = &self.artifact {
            let handoff = engine_driver::artifact::stage::pipeline_handoff(artifact)?;
            return Ok((handoff.contract, handoff.digest));
        }
        let (_, manifest) = self.manifest()?;
        // The advertised hand-off layout is the complete TP1 model's, in the
        // stages' KV dtype.
        let model = export::complete_model(manifest)?;
        let (layout, windows) = export::class_layout(&model, 1, &[]);
        export::handoff_digest(manifest, layout, &windows)
    }

    /// The manifest and its path, for what only a manifest's stages serve.
    fn manifest(&self) -> Result<(&Path, &PipelineManifest), String> {
        self.manifest
            .as_ref()
            .map(|(path, manifest)| (path.as_path(), manifest))
            .ok_or_else(|| "a pipeline artifact does not serve this yet".into())
    }

    /// The logit width and the token ids that end a turn.
    fn checkpoint_facts(&self) -> Result<(usize, Vec<i64>), String> {
        if let Some((vocab_size, eos)) = &self.tokens {
            return Ok((*vocab_size, eos.clone()));
        }
        let (path, manifest) = self.manifest()?;
        let config = fs::read(
            path.parent()
                .ok_or("manifest parent missing")?
                .join(&manifest.checkpoint_config.path),
        )
        .map_err(|e| e.to_string())?;
        let checkpoint = checkpoint_summary(manifest, &config)?;
        Ok((checkpoint.vocab_size, checkpoint.eos))
    }

    /// Whether the last stage samples with a sampler graph: a manifest's
    /// tail that ships one, or a pipeline artifact's last stage, which
    /// carries its sampler as a role.
    fn samples(&self) -> bool {
        self.manifest
            .as_ref()
            .is_none_or(|(_, manifest)| manifest.samples())
    }

    /// The checkpoint the first stage reads its tokenizer from.
    fn checkpoint_dir(&self, args: &Args) -> Result<PathBuf, String> {
        match &self.source {
            StageSource::Artifact(source) => Ok(source.weights.clone()),
            StageSource::Manifest(path) => {
                let (_, manifest) = self.manifest()?;
                first_stage_checkpoint(path, manifest, args.stage_weights.as_deref())
            }
        }
    }
}

/// Boots this node's stages and serves until a shutdown request or a failure.
/// The stage processes, the in-process stage and the public listener are all
/// released on return, so the caller may run it again.
async fn serve_replica(args: &Args) -> Result<(), ReplicaExit> {
    let pipeline = Pipeline::resolve(args)?;
    let shape = &pipeline.shape;
    let microbatch_rows = if args.microbatch_rows == 0 {
        shape.max_rows
    } else {
        args.microbatch_rows
    };
    if microbatch_rows > shape.max_rows {
        return Err("microbatch row cap exceeds compiled capacity".into());
    }
    // One stage serves an unsplit export through the same path: the
    // numerical reference for a split of the same checkpoint.
    let num_stages = shape.stages;
    let selected: Vec<_> = args.devices.split(',').map(str::to_string).collect();
    // The leader runs the first stages, one per GPU; its followers the rest.
    let local_stages = selected.len();
    let follower_count = args.pp_nodes as usize - 1;
    if (follower_count == 0 && local_stages != num_stages)
        || local_stages + follower_count > num_stages
    {
        return Err(format!(
            "--devices names {local_stages} GPUs for {num_stages} pipeline stages over {} nodes",
            args.pp_nodes
        )
        .into());
    }
    let devices = resolve_uuids(&selected)?;
    let epoch = u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos(),
    )
    .map_err(|e| e.to_string())?;
    let run_directory =
        std::env::temp_dir().join(format!("mach-pp-{}-{epoch}", std::process::id()));
    create_run_directory(&run_directory).map_err(|e| e.to_string())?;
    let nccl_edge_ids = (1..num_stages)
        .map(|_| new_nccl_id())
        .collect::<Result<Vec<_>, _>>()?;
    // Workers check this ID as the replica's identity, so a single stage,
    // which has no boundary, still gets one.
    let nccl_id = match nccl_edge_ids.first() {
        Some(id) => id.clone(),
        None => new_nccl_id()?,
    };
    // One resolved path, so the identity read below and stage 0's load find
    // the same sidecar when the flag names a symlink.
    let vision_mef_path = match &pipeline.manifest {
        Some((manifest_path, manifest)) => {
            stage_vision_path(args.vision_mef_path.as_deref(), manifest, manifest_path)?
        }
        None => None,
    };
    // A GLM-5.3-Flash pipeline serves an artifact's vision graph, read here
    // for the dKV term and the coordinator's preprocessing; stage 0 reads it
    // again as it loads, its files' digests cached.
    let artifact_vision = match &vision_mef_path {
        Some(path) => {
            let manifest = pipeline.manifest()?.1;
            match stage_vision_source(manifest, path)? {
                StageVisionSource::Artifact(path) => {
                    let (path, hidden) = (path.to_path_buf(), manifest.hidden_size);
                    Some(
                        tokio::task::spawn_blocking(move || {
                            StageArtifactVision::load(&path, hidden)
                        })
                        .await
                        .map_err(|e| e.to_string())?
                        .map_err(|e| format!("vision artifact: {e}"))?,
                    )
                }
                StageVisionSource::Mef(_) => None,
            }
        }
        None => None,
    };
    // Every stage's dKV share keys on a vision pipeline's encoder, which only
    // the first stage loads, so its identity is read once here for all of
    // them, from the MEF stage 0 binds. A refused one leaves every stage
    // without its tier.
    let (dkv_endpoint, vision_checkpoint) = match (&args.dkv_endpoint, &vision_mef_path) {
        (Some(endpoint), Some(vision_mef)) => {
            let (manifest_path, manifest) = pipeline.manifest()?;
            let weights =
                first_stage_checkpoint(manifest_path, manifest, args.stage_weights.as_deref())?;
            let vision_mef = artifact_vision
                .as_ref()
                .map_or(vision_mef.as_path(), |vision| Path::new(&vision.mef));
            match stage_vision_checkpoint(vision_mef, &weights)? {
                Some(term) => (Some(endpoint.clone()), Some(term)),
                None => (None, None),
            }
        }
        (endpoint, _) => (endpoint.clone(), None),
    };
    let dkv_decoder_share = dkv_endpoint.as_ref().and(args.dkv_decoder_share.clone());
    // The operator named this share, so one the pipeline would not hand KV to
    // fails startup rather than serving without reuse.
    if let Some(share) = &dkv_decoder_share {
        let (_, digest) = pipeline.handoff()?;
        engine_driver::pipeline::stage_tier::check_decoder(&digest, share)
            .map_err(|error| format!("--dkv-decoder-share refused: {error}"))?;
    }
    let bootstrap = Bootstrap {
        disagg_export: args.disagg_export,
        source: pipeline.source.clone(),
        manifest_sha256: pipeline.digest.clone(),
        replica_id: format!("mach-pp-{epoch}"),
        epoch,
        stage_id: 0,
        device_uuid: devices[0].clone(),
        endpoint: "127.0.0.1:0".into(),
        nccl_id,
        nccl_edge_ids,
        weights_path: args.stage_weights.clone(),
        device_memory_utilization: args.device_memory_utilization,
        kv_jenga_max_padding_fraction: args.kv_jenga_max_padding_fraction,
        window: args.window as usize,
        prefix_caching: args.enable_prefix_caching,
        dkv_decoder_share,
        dkv_endpoint,
        dkv_retry_shed_presence: args.dkv_retry_shed_presence,
        dkv_load_bounds: args.dkv_load_bounds(),
        vision_checkpoint,
        dkv_switches: DkvSwitches {
            sequence_major_striping: args.dkv_sequence_major_striping,
        },
        no_sampler: args.no_sampler,
        host_tier: host_tier_from_args(args)?,
        vision_mef_path,
        vision_encoder_reserve_bytes: vision_reserve_bytes(args),
        run_directory: run_directory.clone(),
        startup_timeout_secs: args.startup_timeout_secs,
        work_timeout_secs: args.work_timeout_secs,
    };
    let deadline = Instant::now() + Duration::from_secs(args.startup_timeout_secs);
    // The followers join while this node's stages load.
    let mut remote = match args.pp_nodes {
        1 => None,
        _ => Some(
            nodes::RemoteStages::listen(
                args,
                &pipeline.digest,
                local_stages,
                num_stages,
                &bootstrap,
                deadline,
            )
            .await?,
        ),
    };
    // The coordinator registers each request's images here, and stage 0, in
    // this process, reads them as it plans its rows.
    let media = pipeline_media(
        args,
        bootstrap.vision_mef_path.is_some() || pipeline.vision.is_some(),
    );
    let (media_preprocessor, vision_config) = match (&bootstrap.vision_mef_path, artifact_vision) {
        (Some(_), Some(vision)) => {
            // Loading the preprocessing graphs blocks, as the vision load does.
            let pull_timeout_ms = args.encoder_pull_timeout_ms;
            let (preprocessor, vision_config) = tokio::task::spawn_blocking(move || {
                artifact_media_preprocessor(pull_timeout_ms, &vision)
            })
            .await
            .map_err(|e| e.to_string())??;
            (Some(preprocessor), Some(vision_config))
        }
        (Some(vision_mef), None) => {
            let (manifest_path, manifest) = pipeline.manifest()?;
            (
                Some(
                    pipeline_media_preprocessor(
                        args,
                        vision_mef,
                        &first_stage_checkpoint(
                            manifest_path,
                            manifest,
                            args.stage_weights.as_deref(),
                        )?,
                        manifest.hidden_size,
                    )
                    .await?,
                ),
                None,
            )
        }
        // A pipeline artifact encodes images with its own vision graph.
        (None, _) => (pipeline.vision.as_ref())
            .map(|vision| (vision.preprocessor.clone(), vision.config.clone()))
            .unzip(),
    };
    let mut children = Vec::with_capacity(local_stages - 1);
    for (stage, device_uuid) in devices.iter().enumerate().skip(1) {
        let mut worker = bootstrap.clone();
        worker.stage_id = stage;
        worker.device_uuid.clone_from(device_uuid);
        worker.vision_mef_path = None;
        let worker_path = run_directory.join(format!("worker-{stage}.json"));
        write_json(&worker_path, &worker)?;
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let mut worker_command = Command::new(exe);
        worker_command
            .args(["pipeline", "--worker"])
            .arg(&worker_path)
            .env("CUDA_VISIBLE_DEVICES", &worker.device_uuid);
        children.push(ChildGuard::spawn(&mut worker_command).map_err(|e| e.to_string())?);
    }
    // Stage 0's export fabric, which encoder pulls READ over once the replica
    // serves.
    let export_fabric = Arc::new(ExportFabric::default());
    let warmup_image = (pipeline.vision.as_ref()).and_then(|vision| vision.warmup_image.clone());
    let local = start_worker(
        bootstrap.clone(),
        media.clone().map(|media| (media, warmup_image)),
        Some(Arc::clone(&export_fabric)),
    );
    let mut proposals: Vec<Option<StageProposal>> = vec![None; num_stages];
    loop {
        if let Some(remote) = remote.as_mut() {
            remote.poll().await?;
        }
        for (stage, proposal) in proposals.iter_mut().enumerate() {
            if proposal.is_some() {
                continue;
            }
            let path = run_directory.join(format!("capacity-{stage}.json"));
            if stage < local_stages {
                if path.exists() {
                    *proposal = Some(read_json(&path)?);
                }
            } else if let Some(remote) = remote.as_mut() {
                *proposal = remote.take_proposal(stage);
            }
        }
        if proposals.iter().all(Option::is_some) {
            break;
        }
        check_children(&mut children, 1)?;
        for stage in 0..local_stages {
            check_startup(&run_directory, stage, deadline)?;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let proposals: Vec<StageProposal> = proposals.into_iter().flatten().collect();
    // One ratio per leaf and M = min (design 3.15); a stage whose ratios no
    // huge page multiple reconciles, or that lacks a shared leaf, stops the
    // boot here.
    let (agreed, agreed_plan) = agree_stages(
        &proposals,
        &PoolShape {
            page_size: u32::try_from(shape.page_size).map_err(|e| e.to_string())?,
            max_seq_len: u32::try_from(shape.max_context).map_err(|e| e.to_string())?,
            max_batch_size: u32::try_from(shape.max_rows).map_err(|e| e.to_string())?,
            prefix_caching: args.enable_prefix_caching,
        },
    )?;
    write_json(&run_directory.join(AGREED_PLAN_FILE), &agreed)?;
    if let Some(remote) = &remote {
        remote.agreed(&agreed).await?;
    }
    let leaf_ratios: Vec<u32> = agreed.leaves.iter().map(|l| l.ratio).collect();
    // Each stage's worker endpoint and GPU: the local stages' from their
    // ready files, the followers' from their nodes.
    let mut endpoints: Vec<Option<(String, String)>> = vec![None; num_stages];
    loop {
        if let Some(remote) = remote.as_mut() {
            remote.poll().await?;
        }
        for (stage, endpoint) in endpoints.iter_mut().enumerate() {
            if endpoint.is_some() {
                continue;
            }
            if stage < local_stages {
                let path = run_directory.join(format!("ready-{stage}.json"));
                if path.exists() {
                    let ready: Ready = read_json(&path)?;
                    *endpoint = Some((ready.endpoint, devices[stage].clone()));
                }
            } else if let Some(remote) = remote.as_mut() {
                *endpoint = remote.take_ready(stage);
            }
        }
        if endpoints.iter().all(Option::is_some) {
            break;
        }
        check_children(&mut children, 1)?;
        for stage in 0..local_stages {
            check_startup(&run_directory, stage, deadline)?;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let mut followers = remote.and_then(nodes::RemoteStages::into_followers);
    let mut workers = vec![];
    for (stage, (endpoint, device_uuid)) in endpoints.into_iter().flatten().enumerate() {
        workers.push(WorkerConnection {
            endpoint,
            initialize: PipelineInitializeRequest {
                identity: Some(bootstrap.identity()),
                protocol_version: PROTOCOL_VERSION,
                manifest_sha256: pipeline.digest.clone(),
                stage_id: u32::try_from(stage).map_err(|e| e.to_string())?,
                num_stages: u32::try_from(num_stages).map_err(|e| e.to_string())?,
                device_uuids: vec![device_uuid],
                nccl_unique_id: bootstrap.nccl_id.clone(),
                leaf_ratios: leaf_ratios.clone(),
                huge_pages: agreed.huge_pages,
            },
        });
    }
    let timeout = Duration::from_secs(args.work_timeout_secs);
    let clients = WorkerClients::connect(workers, bootstrap.window, timeout).await?;
    let (vocab_size, eos) = pipeline.checkpoint_facts()?;
    let engine = PipelineEngine::start(
        PipelineServingConfig {
            identity: bootstrap.identity(),
            shape: pipeline.shape.clone(),
            plan: agreed_plan,
            window: bootstrap.window,
            admission_queue: args.admission_queue,
            active_seats: args.pp_active_seats,
            max_load_delay: (args.pp_max_load_delay_ms > 0)
                .then(|| Duration::from_millis(args.pp_max_load_delay_ms)),
            request_overhead_tokens: args.pp_request_overhead_tokens,
            nominal_drain_tps: (args.pp_nominal_drain_tps > 0).then_some(args.pp_nominal_drain_tps),
            microbatch_rows,
            token_budget: args.token_budget,
            vocab_size,
            eos: eos.clone(),
            progress_timeout: timeout,
            export_call_timeout: Duration::from_secs(args.pp_export_timeout_secs),
            tier_call_timeout: Duration::from_secs(args.pp_tier_call_timeout_secs),
            prefill_only: args.prefill_only,
            dkv: bootstrap.dkv_endpoint.is_some(),
            host_tier: bootstrap.host_tier.is_some(),
            sampled: pipeline.samples() && !args.no_sampler,
            reasoning: (pipeline.artifact.as_ref())
                .and_then(|artifact| artifact.tokenizer.as_ref())
                .is_some_and(|tokenizer| tokenizer.reasoning_token_ids.is_some()),
            export: if args.disagg_export {
                let (contract, digest) = pipeline.handoff()?;
                let mut export = engine_driver::pipeline::export::export_config(
                    contract,
                    digest,
                    pipeline.shape.page_size,
                    std::env::var("MODULAR_NIXL_TRANSFER_BACKEND")
                        .map_err(|_| "MODULAR_NIXL_TRANSFER_BACKEND is required")?,
                )?;
                // Every image request's pages are salted by its images and
                // its export binds them, so it hands off like a text one.
                export.capabilities.media = media.is_some();
                Some(export)
            } else {
                None
            },
            media,
        },
        clients,
    )?;
    let probe = engine
        .submit(Submission::text(&[2], 1, true))
        .map_err(|e| e.to_string())?;
    tokio::time::timeout(timeout, probe.pop())
        .await
        .map_err(|e| e.to_string())?
        .ok_or("end-to-end startup probe produced no token")?;
    if let Some(error) = probe.error() {
        return Err(format!("startup probe failed: {error}").into());
    }
    // The orchestrator refuses vocabulary-dependent requests to an endpoint
    // whose fingerprint disagrees with its tokenizer, an empty one included.
    // The checkpoint's tokenizer answers for a served name no installed
    // family table does.
    let checkpoint = pipeline.checkpoint_dir(args)?;
    let vocab_fingerprint = engine_sched::scheduler::vocab_fingerprint_in(
        args.served_name(),
        Some(&checkpoint),
        &eos.iter()
            .filter_map(|&id| u32::try_from(id).ok())
            .collect::<Vec<_>>(),
    )
    .unwrap_or_else(|| {
        tracing::warn!(
            model = %args.served_name(),
            "no vocab fingerprint for the served model; routers that check one will refuse it"
        );
        Vec::new()
    });
    let health = HealthHandle::new().await;
    health
        .set_ready(engine.clone(), Duration::from_millis(100))
        .await;
    let mut service = InferenceServiceImpl::new(
        engine.clone(),
        256,
        ModelInfo {
            model_id: args.served_name().to_owned(),
            served_model_name: args.served_name().to_owned(),
            vocab_fingerprint,
            supports_grammar: false,
            supports_multimodal: media_preprocessor.is_some(),
            supports_image_generation: false,
            diffusion: None,
            // Routers lay M3.1's media out from their family table, and a
            // GLM-5.3-Flash vision artifact's or a pipeline artifact's by its
            // `vision_config.json`.
            vision_config,
        },
    );
    let pulls = media_preprocessor.clone();
    if let Some(media_preprocessor) = media_preprocessor {
        service = service.with_media_preprocessor(media_preprocessor);
    }
    tracing::info!(
        model_version = args.model_version.as_ref().and_then(|v| v.to_str().ok()),
        weights_path = ?args.weights_path,
        "model version sent to clients"
    );
    if let Some(version) = args.model_version.clone() {
        service = service.with_model_version(version);
    }
    let addr = args
        .address
        .parse()
        .map_err(|e: std::net::AddrParseError| e.to_string())?;
    tracing::info!(%addr,nodes=args.pp_nodes,stages=num_stages,huge_pages=agreed.huge_pages,?leaf_ratios,window=bootstrap.window,prefill_only=args.prefill_only,prefix_caching=args.enable_prefix_caching,"pipeline replica ready after end-to-end probe");
    let alive = engine.clone();
    let failed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let shutdown_failed = failed.clone();
    let child_processes = &mut children;
    let follower_nodes = followers.as_mut();
    let (mut sigterm, mut sigint) = super::shutdown_signals().map_err(|e| e.to_string())?;
    let (drain_tx, drain_rx) = tokio::sync::oneshot::channel();
    let shutdown_budget = args.shutdown_timeout_secs.map(Duration::from_secs);
    let shutdown_requested = Arc::new(std::sync::OnceLock::<Instant>::new());
    let record_shutdown = shutdown_requested.clone();
    // A pipeline replica never imports, so its admin answers like a
    // colocated or export-only engine.
    let admin = EngineAdminImpl::new(
        engine.clone(),
        &engine_core::disagg::DisaggConfig {
            role: args
                .disagg_export
                .then_some(engine_core::disagg::DisaggRole::Export),
            ..engine_core::disagg::DisaggConfig::default()
        },
    );
    // Lent after the probe and given back once the RPCs have drained, while
    // stage 0 still owns the fabric: the stage deregisters its memory as it
    // drops, with its device still up, which needs every pull to have let
    // go of it. A shutdown stops the engine before the RPCs drain, so the
    // stages are held from draining, and dropping, until the pulls let go.
    // Boxed, as the server's future is large.
    let rpc_result = Box::pin(with_lent_fabric(
        pulls,
        &export_fabric,
        || engine.hold_drain(),
        bounded_rpc_drain(
            InferenceServer::new(service, admin, health).serve_with_shutdown(addr, async move {
                let worker_failed = wait_for_shutdown_request(
                    &mut sigterm,
                    &mut sigint,
                    child_processes,
                    follower_nodes,
                    || alive.is_serving(),
                )
                .await;
                let _ = record_shutdown.set(Instant::now());
                shutdown_failed.store(worker_failed, std::sync::atomic::Ordering::Release);
                alive.stop();
                let _ = drain_tx.send(());
            }),
            drain_rx,
            shutdown_budget.map_or(timeout, |budget| budget.min(timeout)),
        ),
    ))
    .await
    .ok_or_else(|| "pipeline RPC drain deadline exceeded".to_string())
    .and_then(|result| result.map_err(|e| e.to_string()));
    engine.stop();
    let shutdown = engine
        .wait_for_shutdown(engine_shutdown_wait(
            timeout,
            shutdown_budget,
            shutdown_requested.get().map(Instant::elapsed),
        ))
        .await;
    local.abort();
    // Every worker drained, the followers' included: they may stop now.
    if let Some(followers) = followers.take() {
        followers.shutdown(nodes::FOLLOWER_SHUTDOWN).await;
    }
    if failed.load(std::sync::atomic::Ordering::Acquire) {
        // A dead stage answers neither its drain nor the RPC drain, so those
        // errors are the failure's own. The stage processes are reaped on
        // return and the in-process stage stops with its service.
        let reason = shutdown
            .err()
            .or_else(|| rpc_result.err())
            .unwrap_or_else(|| "pipeline worker or coordinator failed".into());
        return Err(ReplicaExit::Failed(reason));
    }
    shutdown?;
    rpc_result?;
    Ok(())
}

/// How long to wait for the coordinator after a shutdown request. A termination
/// budget only ever shortens the wait, and never below a second, so a budget
/// already spent on the RPC drain still reports the engine's own error.
fn engine_shutdown_wait(
    work_timeout: Duration,
    budget: Option<Duration>,
    since_request: Option<Duration>,
) -> Duration {
    let default = work_timeout * 2 + Duration::from_secs(1);
    budget.map_or(default, |budget| {
        budget
            .saturating_sub(since_request.unwrap_or_default())
            .max(Duration::from_secs(1))
            .min(default)
    })
}

/// Spawns a supervised stage process. The process gets its own process
/// group. The process also gets a parent-death guarantee: the child dies
/// when this supervisor dies.
///
/// The guarantee rides on the child's piped stdin. This supervisor holds
/// the write end for the child's lifetime ([`ChildGuard`]); the kernel
/// closes it on any supervisor death, `SIGKILL` included, and the worker's
/// [`exit_on_supervisor_death`] monitor kills the worker when its stdin
/// reaches EOF. A supervisor that dies before the exec still leaves EOF
/// waiting in the pipe, so the race needs no `pre_exec` check. The same
/// mechanism serves every platform, so Linux CI exercises it.
fn spawn_tail(command: &mut Command) -> std::io::Result<Child> {
    command
        .process_group(0)
        .stdin(std::process::Stdio::piped())
        .spawn()
}

/// Kills this worker when its supervisor dies. A detached thread drains
/// stdin until it reaches EOF — when the supervisor's last write end
/// closes, which any of its deaths does. `io::copy` retries `EINTR`, so a
/// signal does not end the read early. The worker's own exits — the
/// supervisor's `ChildGuard` kill, or a failure — end the process without
/// joining the thread.
fn exit_on_supervisor_death() {
    std::thread::spawn(|| {
        let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
        // SAFETY: the kill ends this process.
        unsafe { libc::kill(libc::getpid(), libc::SIGKILL) };
    });
}

fn create_run_directory(path: &Path) -> std::io::Result<()> {
    fs::DirBuilder::new().mode(0o700).create(path)
}

async fn bounded_rpc_drain<T>(
    server: impl std::future::Future<Output = T>,
    stop: tokio::sync::oneshot::Receiver<()>,
    timeout: Duration,
) -> Option<T> {
    let deadline = async {
        if stop.await.is_err() {
            std::future::pending::<()>().await;
        }
        tokio::time::sleep(timeout).await;
    };
    tokio::select! {
        result = server => Some(result),
        () = deadline => None,
    }
}

async fn wait_for_shutdown_request(
    sigterm: &mut tokio::signal::unix::Signal,
    sigint: &mut tokio::signal::unix::Signal,
    children: &mut [ChildGuard],
    mut followers: Option<&mut engine_pp::rendezvous::Followers>,
    is_serving: impl Fn() -> bool,
) -> bool {
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    loop {
        tokio::select! {
            _ = sigterm.recv() => return false,
            _ = sigint.recv() => return false,
            reason = nodes::follower_lost(followers.as_deref_mut()) => {
                tracing::error!(%reason, "a pipeline node failed; stopping the replica");
                return true;
            }
            _ = tick.tick() => {
                if !is_serving() || children.iter_mut().any(|child| {
                    child.0.try_wait().map_or(true, |status| status.is_some())
                }) {
                    return true;
                }
            }
        }
    }
}

/// Fails when any stage process, the first of them running `first_stage`,
/// has exited.
fn check_children(children: &mut [ChildGuard], first_stage: usize) -> Result<(), String> {
    for (index, child) in children.iter_mut().enumerate() {
        if let Some(status) = child.0.try_wait().map_err(|e| e.to_string())? {
            return Err(format!(
                "stage {} worker exited: {status}",
                index + first_stage
            ));
        }
    }
    Ok(())
}

impl Args {
    /// Every stage's dKV load bounds from the flags, with a 0 timeout read as
    /// unset as the complete engine reads it.
    fn dkv_load_bounds(&self) -> engine_core::DkvLoadBounds {
        engine_core::DkvLoadBounds {
            timeout_ms: self.dkv_load_timeout_ms.filter(|&ms| ms > 0),
            breaker_cooldown_ms: self.dkv_load_breaker_cooldown_ms,
            breaker_failure_threshold: self.dkv_load_breaker_failure_threshold,
        }
    }
}

fn parse_decoder_share(value: &str) -> Result<DecoderShare, String> {
    serde_json::from_str(value).map_err(|e| e.to_string())
}

fn parse_window(value: &str) -> Result<u32, String> {
    let window: u32 = value
        .parse()
        .map_err(|e: std::num::ParseIntError| e.to_string())?;
    if window == 0 || window as usize > MAX_WINDOW {
        return Err(format!("window must be between 1 and {MAX_WINDOW}"));
    }
    Ok(window)
}

#[cfg(test)]
pub(super) async fn assert_signal_shutdown_cleans_up_tail(
    sigterm: &mut tokio::signal::unix::Signal,
    sigint: &mut tokio::signal::unix::Signal,
) {
    let mut sleep = Command::new("sleep");
    sleep.arg("60");
    let mut child = ChildGuard::spawn(&mut sleep).unwrap();
    let pid = libc::pid_t::try_from(child.0.id()).unwrap();
    assert!(
        !tokio::time::timeout(
            Duration::from_secs(5),
            wait_for_shutdown_request(
                sigterm,
                sigint,
                std::slice::from_mut(&mut child),
                None,
                || true
            ),
        )
        .await
        .expect("pipeline must observe shutdown signal")
    );
    drop(child);
    assert_eq!(
        nix::sys::wait::waitpid(
            nix::unistd::Pid::from_raw(pid),
            Some(nix::sys::wait::WaitPidFlag::WNOHANG)
        ),
        Err(nix::errno::Errno::ECHILD)
    );
}

/// The media preprocessing for a pipeline whose first stage encodes images:
/// M3.1's placeholder tokens and layout, with the checkpoint's own
/// preprocessor config. With `--encoder-pull-timeout-ms`, images the router
/// sent to a disaggregated encoder pull their rows from it, and stage 0
/// encodes only those whose pull fails.
/// Whether `--encoder-pull-mode` lets stage 0 encode an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum PipelinePullMode {
    Preferred,
    Required,
}

/// The registry the coordinator hands each request's images to stage 0
/// through, when the pipeline serves images; an encoder-only one refuses an
/// image stage 0 would have to encode.
fn pipeline_media(args: &Args, serves_images: bool) -> Option<Arc<PipelineMedia>> {
    serves_images.then(|| {
        Arc::new(match args.encoder_pull_mode {
            PipelinePullMode::Preferred => PipelineMedia::default(),
            PipelinePullMode::Required => PipelineMedia::encoder_only(),
        })
    })
}

async fn pipeline_media_preprocessor(
    args: &Args,
    vision_mef: &Path,
    checkpoint: &Path,
    hidden: usize,
) -> Result<Arc<MediaPreprocessor>, String> {
    let model = stage_vision()?;
    let vision = model
        .vision
        .ok_or("the MiniMax-M3.1 vision entry declares no vision")?;
    let profile = multimodal::profile(vision.profile)
        .ok_or_else(|| format!("unknown multimodal profile {:?}", vision.profile))?;
    let media = MediaPreprocessor::for_family(
        engine_core::vision_compat::checkpoint_dir(checkpoint),
        profile,
        vision.tokens,
        model.vision_family,
    )
    .map_err(|e| format!("failed to build the media preprocessor: {e}"))?;
    let required = args.encoder_pull_mode == PipelinePullMode::Required;
    engine_telemetry::metrics::record_media_encoder_pulls_required(required);
    if args.encoder_pull_timeout_ms == 0 {
        tracing::info!("stage 0 encodes every image; --encoder-pull-timeout-ms is 0");
        return Ok(Arc::new(media));
    }
    // Off the async worker: hashing the vision MEF takes seconds, as it does
    // in mach-encoder.
    let compat = {
        let (vision_mef, checkpoint) = (vision_mef.to_path_buf(), checkpoint.to_path_buf());
        tokio::task::spawn_blocking(move || encoder_compat(&vision_mef, hidden, &checkpoint))
            .await
            .map_err(|e| e.to_string())??
    };
    with_pulls(args, media, hidden, compat).map(Arc::new)
}

/// `media` pulling the images the router sends to a disaggregated encoder
/// whose vision graph has the `compat` digest, `hidden` columns per row, as
/// the `--encoder-pull-*` flags say.
fn with_pulls(
    args: &Args,
    media: MediaPreprocessor,
    hidden: usize,
    compat: [u8; 32],
) -> Result<MediaPreprocessor, String> {
    engine_telemetry::metrics::record_media_encoder_compat(&compat);
    let hidden = u32::try_from(hidden).map_err(|e| format!("hidden size {hidden}: {e}"))?;
    let rdma_landing_bytes = rdma_landing_bytes(args);
    tracing::info!(
        timeout_ms = args.encoder_pull_timeout_ms,
        concurrency = args.encoder_pull_concurrency,
        stripes = args.encoder_pull_stripes,
        rdma_landing_bytes,
        handles = args.encoder_handles,
        "stage 0 pulls images from the encoders the router names"
    );
    let mode = match args.encoder_pull_mode {
        PipelinePullMode::Required => PullMode::Required,
        PipelinePullMode::Preferred => PullMode::Preferred,
    };
    Ok(media
        .with_encoder_pulls(
            hidden,
            Duration::from_millis(args.encoder_pull_timeout_ms),
            compat,
            args.encoder_pull_concurrency,
            args.encoder_pull_stripes,
            rdma_landing_bytes,
        )
        .with_pull_mode(mode)
        .with_encoder_handles(args.encoder_handles))
}

/// A pipeline artifact's `media`, pulling images from encoders booted from
/// the same vision graph with `--vision-preprocess graph` (from this artifact
/// or another export of it whose vision files match) when
/// `--encoder-pull-timeout-ms` is set. `hidden` is the width of the vision
/// graph's rows, and `weights` the checkpoint the stages load.
fn artifact_pulls(
    args: &Args,
    media: MediaPreprocessor,
    artifact: &PipelineArtifact,
    hidden: Option<usize>,
    weights: &Path,
) -> Result<MediaPreprocessor, String> {
    engine_telemetry::metrics::record_media_encoder_pulls_required(
        args.encoder_pull_mode == PipelinePullMode::Required,
    );
    if args.encoder_pull_timeout_ms == 0 {
        tracing::info!("stage 0 encodes every image; --encoder-pull-timeout-ms is 0");
        return Ok(media);
    }
    let hidden = hidden.ok_or("the artifact's vision graph declares no static row width")?;
    let compat = engine_rt::vision_identity::artifact_compat_digest(artifact, hidden, weights)
        .map_err(|e| format!("cannot compute the vision compat digest: {e}"))?;
    with_pulls(args, media, hidden, compat)
}

/// The preprocessor for a GLM-5.3-Flash pipeline's images, built as a complete
/// engine serving the artifact builds it: the artifact's `vision_preprocess`
/// graphs ready each item and its `vision_config.json` lays items out in the
/// prompt. Also returns that file and its sha256 for `GetModelInfo`. Stage 0
/// encodes every image, so a pull timeout is refused.
fn artifact_media_preprocessor(
    encoder_pull_timeout_ms: u64,
    vision: &StageArtifactVision,
) -> Result<(Arc<MediaPreprocessor>, RouterVisionConfig), String> {
    // TODO(DISTINF-850): pull an artifact pipeline's images from encoders
    // booted from the same artifact.
    if encoder_pull_timeout_ms > 0 {
        return Err(
            "--encoder-pull-timeout-ms must be 0 when the pipeline serves an artifact's \
             vision graph: its first stage encodes every image"
                .into(),
        );
    }
    let refuse = |e: String| format!("cannot serve the artifact's images: {e}");
    let artifact = &vision.artifact;
    let metadata = (artifact.vision.as_ref())
        .ok_or_else(|| refuse("it has no vision_config.json; re-export it".to_string()))?;
    let image = GraphImagePreprocessor::for_artifact(artifact, &vision.plan)
        .map_err(refuse)?
        .ok_or_else(|| refuse("it has no vision_preprocess graph; re-export it".to_string()))?;
    let video = GraphVideoPreprocessor::for_artifact(artifact, &vision.plan, Some(&image))
        .map_err(refuse)?;
    let serves_video = video.is_some();
    let media = MediaPreprocessor::new(
        metadata.config.profile,
        metadata.tokens().map_err(refuse)?,
        Arc::new(image),
        video.map(|video| Arc::new(video) as _),
    );
    engine_telemetry::metrics::record_media_encoder_pulls_required(false);
    tracing::info!(
        artifact = %artifact.dir.display(),
        vision_config_sha256 = %metadata.sha256,
        video = serves_video,
        "stage 0 encodes every image with the artifact's vision graph"
    );
    Ok((Arc::new(media), router_vision_config(metadata)))
}

/// An artifact's `vision_config.json` as exported and its hex sha256, which
/// routers lay the replica's media out by, as they do a complete engine's.
type RouterVisionConfig = (Vec<u8>, String);

/// The [`RouterVisionConfig`] of the artifact's `metadata`.
fn router_vision_config(metadata: &VisionMetadata) -> RouterVisionConfig {
    (metadata.bytes.clone(), metadata.sha256.clone())
}

/// The host landing pulls READ into over NIXL: none without the fabric stage
/// 0's export builds, since a pipeline builds no NIXL agents for pulls alone
/// (a second agent family in one process is what DISTINF-843 hit). Unset, the
/// engine's default where that fabric exists, quietly none where it does not.
fn rdma_landing_bytes(args: &Args) -> usize {
    let Some(bytes) = args.encoder_pull_rdma_landing_bytes else {
        return if cfg!(feature = "dkv") && args.disagg_export {
            crate::ENCODER_PULL_RDMA_LANDING_BYTES
        } else {
            0
        };
    };
    if bytes == 0 {
        return 0;
    }
    if !cfg!(feature = "dkv") {
        tracing::warn!("--encoder-pull-rdma-landing-bytes needs a dkv build; pulls stay on TCP");
        return 0;
    }
    if !args.disagg_export {
        tracing::warn!(
            "--encoder-pull-rdma-landing-bytes without --disagg-export: stage 0 has no NIXL \
             fabric to READ over, so pulls stay on TCP"
        );
        return 0;
    }
    bytes
}

/// The vision compat digest stage 0 must share with an encoder before it uses
/// the encoder's rows: computed by the code `mach-encoder` runs, from the
/// vision MEF stage 0 loads and the first stage's checkpoint. A pipeline
/// preprocesses in Rust and lays images out by M3.1's registry profile, as
/// an encoder started from the same bare MEF does.
fn encoder_compat(vision_mef: &Path, hidden: usize, checkpoint: &Path) -> Result<[u8; 32], String> {
    let model = stage_vision()?;
    if hidden != model.hidden_size {
        return Err(format!(
            "the manifest's hidden size {hidden} is not the M3.1 vision tower's {}",
            model.hidden_size
        ));
    }
    let path = vision_mef
        .to_str()
        .ok_or("the vision MEF path is not UTF-8")?;
    let graph = engine_rt::vision_identity::vision_graph(
        path,
        engine_rt::vision_identity::Preprocess::Rust,
    )
    .map_err(|e| format!("cannot load the vision graph: {e}"))?;
    // Only a GLM-5.3-Flash pipeline serves an artifact's vision graph, and
    // it pulls nothing.
    if graph.layout_key.is_some() {
        return Err(
            "--vision-mef-path names a pipeline artifact; a MiniMax-M3.1 pipeline's first stage \
             loads a bare vision MEF"
                .into(),
        );
    }
    engine_rt::vision_identity::compat_digest(
        &graph,
        hidden,
        model.vision.as_ref().map(|vision| vision.profile),
        checkpoint,
    )
    .map_err(|e| format!("cannot compute the vision compat digest: {e}"))
}

/// Loads and serves `bootstrap`'s stage. `media` and `export_fabric` reach
/// only stage 0, in the supervisor's process: the images it encodes with the
/// largest image the preprocessor lays out, and where it publishes its
/// export's fabric.
fn start_worker(
    bootstrap: Bootstrap,
    media: Option<(Arc<PipelineMedia>, Option<RequestImage>)>,
    export_fabric: Option<Arc<ExportFabric>>,
) -> tokio::task::JoinHandle<Result<(), String>> {
    tokio::spawn(async move {
        let worker_bootstrap = bootstrap.clone();
        let ready = WorkerService::start_on_execution_thread(move || {
            load_any_stage(&worker_bootstrap, media, export_fabric.as_deref())
        })?;
        let service = match ready.await.map_err(|e| e.to_string())? {
            Ok(service) => service,
            Err(error) => {
                write_json(
                    &bootstrap
                        .run_directory
                        .join(format!("error-{}.json", bootstrap.stage_id)),
                    &error,
                )?;
                return Err(error);
            }
        };
        let listener = tokio::net::TcpListener::bind(&bootstrap.endpoint)
            .await
            .map_err(|e| e.to_string())?;
        let endpoint = format!(
            "http://{}",
            listener.local_addr().map_err(|e| e.to_string())?
        );
        write_json(
            &bootstrap
                .run_directory
                .join(format!("ready-{}.json", bootstrap.stage_id)),
            &Ready { endpoint },
        )?;
        tonic::transport::Server::builder()
            .add_service(
                PipelineWorkerServer::new(service)
                    .max_decoding_message_size(MAX_WORKER_MESSAGE_BYTES),
            )
            .serve_with_incoming(worker_incoming(listener))
            .await
            .map_err(|e| e.to_string())
    })
}

/// Loads `bootstrap`'s stage from what its replica boots from: the manifest
/// and the model registry, or its part of the pipeline artifact.
fn load_any_stage(
    bootstrap: &Bootstrap,
    media: Option<(Arc<PipelineMedia>, Option<RequestImage>)>,
    export_fabric: Option<&ExportFabric>,
) -> Result<(WorkerConfig, TieredStage<PipelineStageRunner>), String> {
    match &bootstrap.source {
        StageSource::Manifest(_) => {
            load_stage(bootstrap, media.map(|(media, _)| media), export_fabric)
        }
        StageSource::Artifact(source) => {
            engine_driver::artifact::stage::load_stage(bootstrap, source, media)
        }
    }
}

/// Encoder pulls that can READ through a transport on a NIXL fabric they are
/// lent.
trait FabricBorrower {
    type Fabric;
    fn wants_fabric(&self) -> bool;
    fn attach_fabric(&self, fabric: Self::Fabric) -> Result<(), String>;
    /// Lets go of the fabric, waiting briefly for READs still running.
    fn detach_fabric(&self) -> impl std::future::Future<Output = ()> + Send;
}

impl FabricBorrower for MediaPreprocessor {
    type Fabric = StageFabric;

    fn wants_fabric(&self) -> bool {
        #[cfg(feature = "dkv")]
        return self.wants_media_transport();
        #[cfg(not(feature = "dkv"))]
        false
    }

    /// Builds a read-only transport on `fabric` and hands it to the pulls,
    /// so stage 0's READs share its export's agents without draining the
    /// export's notifications.
    fn attach_fabric(&self, fabric: StageFabric) -> Result<(), String> {
        #[cfg(feature = "dkv")]
        return engine_driver::pipeline::export::media_importer(fabric)
            .and_then(|transport| self.attach_media_transport(transport));
        #[cfg(not(feature = "dkv"))]
        {
            let _ = fabric;
            Err("encoder pulls READ over NIXL only in a dkv build".into())
        }
    }

    /// Drops the pulls' transport, and with it their hold on the fabric,
    /// unless a READ is still running after a short wait.
    async fn detach_fabric(&self) {
        #[cfg(feature = "dkv")]
        self.detach_media_transport().await;
    }
}

/// Runs `serve` with stage 0's export fabric, if it published one, lent to
/// `pulls`, and takes it back once `serve` returns. The fabric leaves `slot`
/// either way, so the stage stays its only owner past this. While the fabric
/// is lent, the hold `hold` returns keeps stage 0 from dropping; `None` from
/// it means the stages already drain, and the fabric is not lent.
async fn with_lent_fabric<B, H, R>(
    pulls: Option<Arc<B>>,
    slot: &Published<B::Fabric>,
    hold: impl FnOnce() -> Option<H>,
    serve: impl std::future::Future<Output = R>,
) -> R
where
    B: FabricBorrower + Send + Sync + 'static,
{
    let fabric = slot.take();
    let lent = match (pulls.filter(|pulls| pulls.wants_fabric()), fabric) {
        (None, _) => None,
        (Some(_), None) => {
            tracing::info!("stage 0 has no export fabric; encoder pulls stay on TCP");
            None
        }
        (Some(pulls), Some(fabric)) => match hold() {
            None => {
                tracing::warn!("the stages are draining; encoder pulls stay on TCP");
                None
            }
            Some(drain_hold) => match pulls.attach_fabric(fabric) {
                Ok(()) => {
                    tracing::info!(
                        "encoder pulls READ through a transport on stage 0's export fabric"
                    );
                    Some((pulls, drain_hold))
                }
                Err(error) => {
                    tracing::warn!(%error, "encoder pulls stay on TCP");
                    None
                }
            },
        },
    };
    let result = serve.await;
    if let Some((pulls, drain_hold)) = lent {
        pulls.detach_fabric().await;
        drop(drain_hold);
    }
    result
}

/// A tier call carries the request's page tables, which grow with the
/// context, so tonic's 4 MiB default refuses a long prompt's export.
const MAX_WORKER_MESSAGE_BYTES: usize = 256 * 1024 * 1024;

fn worker_incoming(
    listener: tokio::net::TcpListener,
) -> impl tokio_stream::Stream<Item = std::io::Result<tokio::net::TcpStream>> {
    // Tonic does not apply its TCP options to a caller-supplied incoming stream.
    TcpListenerStream::new(listener).map(|stream| {
        stream.and_then(|stream| {
            stream.set_nodelay(true)?;
            Ok(stream)
        })
    })
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    serde_json::from_slice(&fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?)
        .map_err(|e| e.to_string())
}

fn check_startup(root: &Path, stage: usize, deadline: Instant) -> Result<(), String> {
    let error = root.join(format!("error-{stage}.json"));
    if error.exists() {
        return Err(read_json::<String>(&error)?);
    }
    if Instant::now() >= deadline {
        return Err("pipeline startup deadline exceeded".into());
    }
    Ok(())
}

fn resolve_uuids(selected: &[String]) -> Result<Vec<String>, String> {
    if selected.is_empty() {
        return Err("--devices requires at least one GPU".into());
    }
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=uuid", "--format=csv,noheader"])
        .output()
        .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err("cannot identify selected NVIDIA devices".into());
    }
    let text = String::from_utf8(output.stdout).map_err(|e| e.to_string())?;
    let all: Vec<_> = text.lines().map(str::trim).collect();
    resolve_uuid_selection(selected, &all)
}

fn resolve_uuid_selection(selected: &[String], all: &[&str]) -> Result<Vec<String>, String> {
    if selected.is_empty() {
        return Err("--devices requires at least one GPU".into());
    }
    let resolved: Vec<_> = selected
        .iter()
        .map(|device| {
            if let Ok(index) = device.parse::<usize>() {
                all.get(index)
                    .map(|s| (*s).to_string())
                    .ok_or_else(|| format!("GPU ordinal {index} not present"))
            } else {
                all.iter()
                    .find(|uuid| **uuid == device)
                    .map(|s| (*s).to_string())
                    .ok_or_else(|| format!("GPU UUID {device} not present"))
            }
        })
        .collect::<Result<_, _>>()?;
    if resolved
        .iter()
        .enumerate()
        .any(|(index, uuid)| resolved[..index].contains(uuid))
    {
        return Err("pipeline stages must use distinct physical GPUs".into());
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::{ReplicaExit, restart_allowed};

    #[test]
    fn only_a_serving_failure_restarts_and_only_up_to_the_cap() {
        let failed = ReplicaExit::Failed("stage 5 work 7: stalled".into());
        let error = ReplicaExit::Error("bind failed".into());
        assert!(!restart_allowed(&failed, 0, 0));
        assert!(restart_allowed(&failed, 0, 2));
        assert!(restart_allowed(&failed, 1, 2));
        assert!(!restart_allowed(&failed, 2, 2));
        assert!(!restart_allowed(&error, 0, 2));
        assert_eq!(failed.reason(), "stage 5 work 7: stalled");
        assert_eq!(error.into_reason(), "bind failed");
    }

    #[tokio::test]
    async fn worker_connections_disable_nagle_before_serving_control_messages() {
        use tokio_stream::StreamExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let mut incoming = super::worker_incoming(listener);
        let (client, accepted) =
            tokio::join!(tokio::net::TcpStream::connect(address), incoming.next());
        let _client = client.unwrap();
        assert!(accepted.unwrap().unwrap().nodelay().unwrap());
    }

    use std::os::unix::fs::PermissionsExt;

    use super::*;

    /// Without the `otel` feature this only checks that init does not panic;
    /// the feature builds the tonic exporter, which needs a runtime context.
    #[test]
    fn telemetry_initializes_from_a_thread_with_no_runtime_context() {
        assert!(tokio::runtime::Handle::try_current().is_err());
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        init_telemetry(&runtime, None);
        assert!(tokio::runtime::Handle::try_current().is_err());
    }

    fn parse(args: &[&str]) -> Args {
        Args::try_parse_from(
            ["engine-cli pipeline", "--manifest=/pp/pipeline.json"]
                .into_iter()
                .chain(args.iter().copied()),
        )
        .unwrap()
    }

    const SET_BOUNDS: engine_core::DkvLoadBounds = engine_core::DkvLoadBounds {
        timeout_ms: Some(1_000),
        breaker_cooldown_ms: Some(1_500),
        breaker_failure_threshold: Some(5),
    };

    /// The load bounds reach every stage's bootstrap as the flags spell them,
    /// a 0 timeout keeps the default as on the complete engine, and each flag
    /// is refused without a dKV tier to bound. A 0 threshold is refused as on
    /// the complete engine.
    #[test]
    fn the_dkv_load_bounds_reach_the_bootstrap_and_need_a_dkv_tier() {
        assert_eq!(
            parse(&["--dkv-endpoint=ipc:///d"]).dkv_load_bounds(),
            engine_core::DkvLoadBounds::default()
        );
        assert_eq!(
            parse(&[
                "--dkv-endpoint=ipc:///d",
                "--dkv-load-timeout-ms=1000",
                "--dkv-load-breaker-cooldown-ms=1500",
                "--dkv-load-breaker-failure-threshold=5",
            ])
            .dkv_load_bounds(),
            SET_BOUNDS
        );
        assert_eq!(
            parse(&["--dkv-endpoint=ipc:///d", "--dkv-load-timeout-ms=0"])
                .dkv_load_bounds()
                .timeout_ms,
            None
        );
        for flag in [
            "--dkv-load-timeout-ms=1000",
            "--dkv-load-breaker-cooldown-ms=1000",
            "--dkv-load-breaker-failure-threshold=5",
        ] {
            assert!(
                Args::try_parse_from(["engine-cli pipeline", "--manifest=/pp/pipeline.json", flag])
                    .is_err(),
                "{flag} without --dkv-endpoint"
            );
        }
        assert!(
            Args::try_parse_from([
                "engine-cli pipeline",
                "--manifest=/pp/pipeline.json",
                "--dkv-endpoint=ipc:///d",
                "--dkv-load-breaker-failure-threshold=0",
            ])
            .is_err()
        );
    }

    /// Retrying a shed presence query is off unless asked for, and is asked
    /// for only beside a dKV tier.
    #[test]
    fn retrying_a_shed_presence_query_is_opt_in_and_needs_a_dkv_tier() {
        assert!(!parse(&["--dkv-endpoint=ipc:///d"]).dkv_retry_shed_presence);
        assert!(
            parse(&["--dkv-endpoint=ipc:///d", "--dkv-retry-shed-presence"])
                .dkv_retry_shed_presence
        );
        assert!(
            Args::try_parse_from([
                "engine-cli pipeline",
                "--manifest=/pp/pipeline.json",
                "--dkv-retry-shed-presence",
            ])
            .is_err()
        );
    }

    #[test]
    fn a_dkv_tier_needs_prefix_caching_and_both_need_a_dkv_build() {
        assert_eq!(validate_args(&parse(&[])), Ok(()));
        assert_eq!(validate_args(&parse(&["--prefill-only"])), Ok(()));
        // Allowed in a `dkv` build of engine-driver, which features unify.
        if let Err(error) = validate_args(&parse(&["--disagg-export"])) {
            assert!(error.contains("`dkv` feature"), "{error}");
        }
        let error = validate_args(&parse(&["--dkv-endpoint=ipc:///d"])).unwrap_err();
        assert!(error.contains("--dkv-endpoint"), "{error}");
        let tier = validate_args(&parse(&[
            "--enable-prefix-caching",
            "--dkv-endpoint=ipc:///d",
        ]));
        // Allowed in a `dkv` build of engine-driver, which features unify.
        if let Err(error) = tier {
            assert!(error.contains("`dkv` feature"), "{error}");
        }
        let error =
            validate_args(&parse(&["--disagg-export", "--dkv-endpoint=ipc:///d"])).unwrap_err();
        assert!(
            error.contains("--enable-prefix-caching") || error.contains("`dkv` feature"),
            "{error}"
        );
    }

    /// The stages' dKV striping is opt-in, by flag or by the environment
    /// variable the complete engine reads.
    #[test]
    fn the_dkv_striping_switch_is_off_unless_asked() {
        let args = parse(&[]);
        assert!(!args.dkv_sequence_major_striping);
        let args = parse(&["--dkv-sequence-major-striping"]);
        assert!(args.dkv_sequence_major_striping);
        let command = <Args as clap::CommandFactory>::command();
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == "dkv_sequence_major_striping")
            .expect("the flag is declared");
        assert_eq!(
            arg.get_env().and_then(|e| e.to_str()),
            Some("MACH_DKV_SEQUENCE_MAJOR_STRIPING")
        );
    }

    /// The stages' copy of the root module's
    /// `dkv_boolean_env_values_parse_like_a_values_file_writes_them`, for
    /// `Args` instead of `Cli`.
    #[test]
    fn dkv_boolean_env_values_parse_like_a_values_file_writes_them() {
        let var = "MACH_DKV_SEQUENCE_MAJOR_STRIPING";
        for (value, expect) in [
            ("1", true),
            ("yes", true),
            ("on", true),
            ("0", false),
            ("no", false),
            ("false", false),
            ("", false),
            ("TRUE", true),
        ] {
            let child =
                std::process::Command::new(std::env::current_exe().expect("the test binary"))
                    .args([
                        "--exact",
                        "pipeline_main::tests::dkv_boolean_env_value_probe",
                        "--ignored",
                        "--test-threads",
                        "1",
                    ])
                    .env("MACH_DKV_BOOLISH_PROBE", format!("{var}={expect}"))
                    .env(var, value)
                    .output()
                    .expect("re-exec the test binary");
            // A wrong name would run no test at all and still exit 0, so
            // the count is checked rather than the status alone.
            assert!(
                String::from_utf8_lossy(&child.stdout).contains("1 passed"),
                "{var}={value} did not reach the probe: {}",
                String::from_utf8_lossy(&child.stderr)
            );
            assert!(
                child.status.success(),
                "{var}={value} should parse as {expect}"
            );
        }
    }

    /// The child half of
    /// [`dkv_boolean_env_values_parse_like_a_values_file_writes_them`],
    /// re-executed with one `MACH_DKV_*` variable set: parses a bare launch and
    /// fails unless that variable reached the stage's flag.
    #[test]
    #[ignore = "re-executed by the parent with the variable under test set"]
    fn dkv_boolean_env_value_probe() {
        let Some(probe) = std::env::var("MACH_DKV_BOOLISH_PROBE").ok() else {
            return;
        };
        let (var, expected) = probe.split_once('=').expect("variable=expectation");
        let expected = expected == "true";
        let args = Args::try_parse_from(["engine-cli pipeline", "--manifest=/pp/pipeline.json"])
            .expect("a bare launch parses");
        assert_eq!(var, "MACH_DKV_SEQUENCE_MAJOR_STRIPING");
        assert_eq!(
            args.dkv_sequence_major_striping, expected,
            "{var} should read {expected}"
        );
    }

    #[test]
    fn a_vision_pipeline_serves_with_a_dkv_tier() {
        let vision = validate_args(&parse(&[
            "--vision-mef-path=/v.mef",
            "--enable-prefix-caching",
            "--dkv-endpoint=ipc:///d",
        ]));
        // Allowed in a `dkv` build of engine-driver, which features unify.
        if let Err(error) = vision {
            assert!(error.contains("`dkv` feature"), "{error}");
        }
    }

    #[test]
    fn encoder_handles_default_on_and_take_an_inline_value() {
        assert!(parse(&[]).encoder_handles);
        assert!(parse(&["--encoder-handles"]).encoder_handles);
        assert!(parse(&["--encoder-handles=true"]).encoder_handles);
        assert!(!parse(&["--encoder-handles=false"]).encoder_handles);
    }

    #[test]
    fn encoder_pulls_default_off_and_refuse_a_gpu_landing() {
        let args = parse(&["--vision-mef-path=/v.mef"]);
        assert_eq!(args.encoder_pull_timeout_ms, 0);
        assert_eq!(args.encoder_pull_concurrency, 16);
        assert_eq!(args.encoder_pull_stripes, 8);
        assert_eq!(validate_args(&args), Ok(()));
        assert_eq!(
            validate_args(&parse(&["--encoder-pull-timeout-ms=5000"])),
            Ok(())
        );
        assert_eq!(
            validate_args(&parse(&["--encoder-pull-rdma-landing-bytes=1073741824"])),
            Ok(())
        );
        let error = validate_args(&parse(&["--encoder-pull-gpu-landing-bytes=1"])).unwrap_err();
        assert!(
            error.contains("--encoder-pull-gpu-landing-bytes"),
            "{error}"
        );
    }

    /// Required mode needs pulls on, and its registry refuses images that
    /// need stage 0's tower: there is no required pipeline without that
    /// backstop.
    #[test]
    fn an_encoder_only_pipeline_needs_pulls_and_refuses_local_encodes() {
        let required = |extra: &[&str]| {
            let mut flags = vec!["--encoder-pull-mode=required"];
            flags.extend_from_slice(extra);
            validate_args(&parse(&flags))
        };
        assert!(required(&["--encoder-pull-timeout-ms=5000"]).is_err());
        assert!(required(&["--vision-mef-path=/v.mef"]).is_err());
        assert!(
            required(&[
                "--vision-mef-path=/v.mef",
                "--encoder-pull-timeout-ms=5000",
                "--encoder-pull-concurrency=0",
            ])
            .is_err()
        );
        assert_eq!(
            required(&["--vision-mef-path=/v.mef", "--encoder-pull-timeout-ms=5000"]),
            Ok(())
        );
        let args = parse(&["--encoder-pull-mode=required"]);
        assert!(pipeline_media(&args, false).is_none());
        assert!(pipeline_media(&args, true).unwrap().is_encoder_only());
        assert!(!pipeline_media(&parse(&[]), true).unwrap().is_encoder_only());
    }

    fn parse_artifact(args: &[&str]) -> Args {
        Args::try_parse_from(
            [
                "engine-cli pipeline",
                "--model=/pp.m",
                "--weights-path=/w",
                "--served-model-name=m",
            ]
            .into_iter()
            .chain(args.iter().copied()),
        )
        .unwrap()
    }

    /// A pipeline artifact pulls its images as a manifest pipeline does, and
    /// may pull only: its first stage's vision graph is the one an encoder
    /// booted from the artifact runs.
    #[test]
    fn an_artifact_pipeline_validates_pulls_as_a_manifest_does() {
        let pulls = ["--encoder-pull-timeout-ms=5000"];
        assert_eq!(validate_args(&parse_artifact(&pulls)), Ok(()));
        let required = [
            "--encoder-pull-timeout-ms=5000",
            "--encoder-pull-mode=required",
        ];
        assert_eq!(validate_args(&parse_artifact(&required)), Ok(()));
        assert!(validate_args(&parse_artifact(&["--encoder-pull-mode=required"])).is_err());
    }

    /// A pipeline artifact's first stage pulls only with
    /// `--encoder-pull-timeout-ms`, keyed by its own vision graph, and
    /// refuses to pull rows whose width its graph does not declare.
    #[tokio::test]
    async fn an_artifact_pipeline_pulls_by_its_vision_graph() {
        use engine_core::pipeline_artifact::test_support;

        engine_telemetry::prometheus::install_meter_provider().unwrap();
        let checkpoint =
            std::env::temp_dir().join(format!("pp-artifact-pulls-{}", std::process::id()));
        let _ = fs::remove_dir_all(&checkpoint);
        fs::create_dir_all(&checkpoint).unwrap();
        fs::write(
            checkpoint.join("config.json"),
            br#"{"model_type": "minimax_m3"}"#,
        )
        .unwrap();
        let dir = test_support::write_artifact(
            &test_support::temp_artifact("pp-artifact-pulls"),
            &[("decoder", b"decoder mef"), ("vision", b"vision mef")],
            &serde_json::json!({}),
        );
        let exported = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../max/tests/tests/pipelines/testdata/minimax_m3_vision_metadata.json");
        let all: serde_json::Value = serde_json::from_slice(&fs::read(exported).unwrap()).unwrap();
        test_support::write_vision_config(&dir, &all["minimax_m3"]);
        let artifact = PipelineArtifact::load(&dir).unwrap();
        let model = stage_vision().unwrap();
        let vision = model.vision.as_ref().unwrap();
        let media = || {
            MediaPreprocessor::for_family(
                &checkpoint,
                multimodal::profile(vision.profile).unwrap(),
                vision.tokens,
                model.vision_family,
            )
            .unwrap()
        };
        let hidden = Some(model.hidden_size);
        for (flags, reported) in [
            (&[][..], engine_proto::EncoderPulls::None),
            (
                &["--encoder-pull-timeout-ms=5000"][..],
                engine_proto::EncoderPulls::Preferred,
            ),
            (
                &[
                    "--encoder-pull-timeout-ms=5000",
                    "--encoder-pull-mode=required",
                ][..],
                engine_proto::EncoderPulls::Required,
            ),
        ] {
            let media = artifact_pulls(
                &parse_artifact(flags),
                media(),
                &artifact,
                hidden,
                &checkpoint,
            )
            .unwrap();
            assert_eq!(media.encoder_pulls(), reported, "{flags:?}");
        }
        let pulls = parse_artifact(&["--encoder-pull-timeout-ms=5000"]);
        let error = artifact_pulls(&pulls, media(), &artifact, None, &checkpoint)
            .err()
            .unwrap();
        assert!(error.contains("row width"), "{error}");
        fs::remove_dir_all(dir).unwrap();
        fs::remove_dir_all(checkpoint).unwrap();
    }

    #[test]
    fn an_encoder_only_pipeline_reserves_no_tower_memory_unless_told_to() {
        assert_eq!(vision_reserve_bytes(&parse(&[])), None);
        assert_eq!(
            vision_reserve_bytes(&parse(&["--encoder-pull-mode=required"])),
            Some(0)
        );
        assert_eq!(
            vision_reserve_bytes(&parse(&[
                "--encoder-pull-mode=required",
                "--vision-encoder-reserve-bytes=1024",
            ])),
            Some(1024)
        );
    }

    /// Stage 0 and `mach-encoder` started from the same bare vision MEF and
    /// checkpoint report the same digest, so its pulls are used.
    #[test]
    fn the_pipeline_s_compat_digest_is_the_encoder_s() {
        let dir = std::env::temp_dir().join(format!("pp-encoder-compat-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), br#"{"model_type": "minimax_m3"}"#).unwrap();
        fs::write(dir.join("preprocessor_config.json"), b"{}").unwrap();
        let mef = dir.join("vision.mef");
        fs::write(&mef, b"tower").unwrap();
        let model = stage_vision().unwrap();
        let pipeline = encoder_compat(&mef, model.hidden_size, &dir).unwrap();
        // What mach-encoder computes for `--model` M3.1, `--weights-path` and
        // `--vision-mef-path` naming the same files, at either preprocessing.
        for mode in [
            engine_rt::vision_identity::Preprocess::Graph,
            engine_rt::vision_identity::Preprocess::Rust,
        ] {
            let (_, encoder) = engine_rt::vision_identity::vision_identity(
                mef.to_str().unwrap(),
                mode,
                model.hidden_size,
                model.vision.as_ref().map(|vision| vision.profile),
                &dir.join("config.json"),
            )
            .unwrap();
            assert_eq!(pipeline, encoder);
        }
        let error = encoder_compat(&mef, model.hidden_size + 1, &dir).unwrap_err();
        assert!(error.contains("hidden size"), "{error}");
        fs::remove_dir_all(dir).unwrap();
    }

    /// Without `--vision-mef-path`, stage 0 serves the vision artifact the
    /// bundle names, and refuses one whose `metadata.json` was changed.
    #[test]
    fn a_bundle_vision_artifact_serves_unless_the_flag_overrides_it() {
        use engine_core::pipeline_artifact::test_support;
        use engine_pp::manifest::{Artifact, digest_hex};

        let root = test_support::temp_artifact("pp-bundle-vision");
        let vision = test_support::write_artifact(
            &root.join("vision.m"),
            &[("vision", b"vision mef")],
            &serde_json::json!({}),
        );
        let manifest_path = root.join("pipeline.json");
        let mut manifest = engine_pp::testing::glm_manifest(128, false);
        assert_eq!(stage_vision_path(None, &manifest, &manifest_path), Ok(None));
        let metadata = fs::read(vision.join("metadata.json")).unwrap();
        manifest.vision = Some(Artifact {
            path: "vision.m".into(),
            sha256: digest_hex(&metadata),
        });
        let served = stage_vision_path(None, &manifest, &manifest_path).unwrap();
        assert_eq!(served, Some(vision.canonicalize().unwrap()));
        let flag = root.join("pipeline.json");
        fs::write(&flag, b"{}").unwrap();
        let overridden = stage_vision_path(Some(&flag), &manifest, &manifest_path).unwrap();
        assert_eq!(overridden, Some(flag.canonicalize().unwrap()));
        fs::write(vision.join("metadata.json"), b"{}").unwrap();
        let error = stage_vision_path(None, &manifest, &manifest_path).unwrap_err();
        assert!(error.contains("digest mismatch"), "{error}");
        fs::remove_dir_all(root).unwrap();
    }

    /// A pipeline serving an artifact's vision graph encodes every image on
    /// stage 0, so a pull timeout is refused; it serves the artifact's images
    /// only with their layout and preprocessing graph, and hands routers its
    /// `vision_config.json` as exported.
    #[test]
    fn an_artifact_pipeline_pulls_nothing_and_reports_its_vision_config() {
        use engine_core::{
            pipeline_artifact::{PipelineArtifact, test_support},
            vision_plan::{VisionPlan, test_plans},
        };

        let dir = test_support::write_artifact(
            &test_support::temp_artifact("pp-artifact-images"),
            &[("decoder", b"decoder mef"), ("vision", b"vision mef")],
            &serde_json::json!({}),
        );
        let vision = |artifact| StageArtifactVision {
            artifact,
            mef: String::new(),
            plan: Arc::new(
                VisionPlan::new(&test_plans::m3_tree(), &test_plans::outputs(8)).unwrap(),
            ),
            naming: serde_json::from_value(serde_json::json!({"rules": []})).unwrap(),
        };
        let refusal = |flags: &[&str], artifact| {
            artifact_media_preprocessor(parse(flags).encoder_pull_timeout_ms, &vision(artifact))
                .err()
                .unwrap()
        };
        let text = PipelineArtifact::load(&dir).unwrap();
        let error = refusal(&["--encoder-pull-timeout-ms=5000"], text.clone());
        assert!(error.contains("--encoder-pull-timeout-ms"), "{error}");
        let error = refusal(&[], text);
        assert!(error.contains("vision_config.json"), "{error}");

        let exported = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../max/tests/tests/pipelines/testdata/minimax_m3_vision_metadata.json");
        let all: serde_json::Value = serde_json::from_slice(&fs::read(exported).unwrap()).unwrap();
        test_support::write_vision_config(&dir, &all["minimax_m3"]);
        let artifact = PipelineArtifact::load(&dir).unwrap();
        let error = refusal(&[], artifact.clone());
        assert!(error.contains("vision_preprocess"), "{error}");
        let (bytes, sha256) = router_vision_config(artifact.vision.as_ref().unwrap());
        assert_eq!(bytes, fs::read(dir.join("vision_config.json")).unwrap());
        assert_eq!(sha256, artifact.metadata.files["vision_config.json"]);
        fs::remove_dir_all(dir).unwrap();
    }

    /// A pipeline replica reports, in `GetModelInfo`, that it pulls only with
    /// `--encoder-pull-timeout-ms`, so a router skips the encoder's ensure for
    /// one that encodes every image itself.
    #[tokio::test]
    async fn a_pipeline_reports_encoder_pulls_only_when_it_pulls() {
        engine_telemetry::prometheus::install_meter_provider().unwrap();
        let dir = std::env::temp_dir().join(format!("pp-encoder-pulls-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), br#"{"model_type": "minimax_m3"}"#).unwrap();
        let mef = dir.join("vision.mef");
        fs::write(&mef, b"tower").unwrap();
        let hidden = stage_vision().unwrap().hidden_size;
        for (flags, reported) in [
            (&[][..], engine_proto::EncoderPulls::None),
            (
                &["--encoder-pull-timeout-ms=5000"][..],
                engine_proto::EncoderPulls::Preferred,
            ),
            (
                &[
                    "--encoder-pull-timeout-ms=5000",
                    "--encoder-pull-mode=required",
                ][..],
                engine_proto::EncoderPulls::Required,
            ),
        ] {
            let media = pipeline_media_preprocessor(&parse(flags), &mef, &dir, hidden)
                .await
                .unwrap();
            assert_eq!(media.encoder_pulls(), reported, "{flags:?}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// Records what encoder pulls did with a fabric, which a test's `Arc`
    /// stands in for.
    struct Borrower {
        wants: bool,
        refuses: bool,
        held: std::sync::Mutex<Option<Arc<u8>>>,
        events: Arc<std::sync::Mutex<Vec<&'static str>>>,
    }

    impl Borrower {
        fn new(wants: bool, refuses: bool) -> Self {
            Self {
                wants,
                refuses,
                held: std::sync::Mutex::new(None),
                events: Arc::default(),
            }
        }

        fn events(&self) -> Vec<&'static str> {
            self.events.lock().unwrap().clone()
        }
    }

    impl FabricBorrower for Borrower {
        type Fabric = Arc<u8>;

        fn wants_fabric(&self) -> bool {
            self.wants
        }

        fn attach_fabric(&self, fabric: Arc<u8>) -> Result<(), String> {
            self.events.lock().unwrap().push("attach");
            if self.refuses {
                return Err("refused".into());
            }
            *self.held.lock().unwrap() = Some(fabric);
            Ok(())
        }

        async fn detach_fabric(&self) {
            self.events.lock().unwrap().push("detach");
            self.held.lock().unwrap().take();
        }
    }

    /// Records its own drop, standing in for the hold that keeps stage 0 from
    /// draining.
    struct Hold(Arc<std::sync::Mutex<Vec<&'static str>>>);

    impl Drop for Hold {
        fn drop(&mut self) {
            self.0.lock().unwrap().push("release");
        }
    }

    /// Pulls hold stage 0's fabric only while the replica serves: lent before
    /// the RPCs start, given back after they drain, and the stage, held from
    /// draining until then, is its only owner again before it drops.
    #[tokio::test]
    async fn pulls_hold_the_export_fabric_only_while_the_replica_serves() {
        let stage = Arc::new(0u8);
        let slot = Published::default();
        slot.publish(Arc::clone(&stage));
        let pulls = Arc::new(Borrower::new(true, false));
        let events = Arc::clone(&pulls.events);
        let held_while_serving = with_lent_fabric(
            Some(Arc::clone(&pulls)),
            &slot,
            || Some(Hold(Arc::clone(&events))),
            async {
                events.lock().unwrap().push("serve");
                Arc::strong_count(&stage)
            },
        )
        .await;
        assert_eq!(held_while_serving, 2, "the pulls hold it while serving");
        assert_eq!(pulls.events(), ["attach", "serve", "detach", "release"]);
        assert_eq!(Arc::strong_count(&stage), 1, "the stage drops it last");
        assert!(slot.take().is_none());
    }

    /// The fabric leaves the slot whether or not pulls take it, and pulls
    /// that do not READ, have no fabric to READ over, or meet stages already
    /// draining never hold it, nor hold the stages.
    #[tokio::test]
    async fn the_export_fabric_is_lent_only_to_pulls_that_read_over_it() {
        for (wants, published, draining, refuses, attached) in [
            (false, true, false, false, false),
            (true, false, false, false, false),
            (true, true, true, false, false),
            (true, true, false, true, false),
            (true, true, false, false, true),
        ] {
            let case = format!("{wants} {published} {draining} {refuses}");
            let stage = Arc::new(0u8);
            let slot = Published::default();
            if published {
                slot.publish(Arc::clone(&stage));
            }
            let pulls = Arc::new(Borrower::new(wants, refuses));
            let events = Arc::clone(&pulls.events);
            let held = with_lent_fabric(
                Some(Arc::clone(&pulls)),
                &slot,
                || (!draining).then(|| Hold(Arc::clone(&events))),
                async {
                    events.lock().unwrap().push("serve");
                    Arc::strong_count(&stage) == 2
                },
            )
            .await;
            assert_eq!(held, attached, "{case}");
            let expected: &[&str] = match (wants && published && !draining, attached) {
                (false, _) => &["serve"],
                (true, false) => &["attach", "release", "serve"],
                (true, true) => &["attach", "serve", "detach", "release"],
            };
            assert_eq!(pulls.events(), expected, "{case}");
            assert!(slot.take().is_none());
            assert_eq!(Arc::strong_count(&stage), 1);
        }
        let stage = Arc::new(0u8);
        let slot = Published::default();
        slot.publish(Arc::clone(&stage));
        with_lent_fabric(None::<Arc<Borrower>>, &slot, || Some(()), async {}).await;
        assert_eq!(Arc::strong_count(&stage), 1, "taken without pulls too");
    }

    #[test]
    fn rdma_pulls_need_the_export_fabric_and_a_dkv_build() {
        let landing = "--encoder-pull-rdma-landing-bytes=2147483648";
        assert_eq!(rdma_landing_bytes(&parse(&[landing])), 0);
        let exporting = parse(&[landing, "--disagg-export"]);
        assert_eq!(
            rdma_landing_bytes(&exporting),
            if cfg!(feature = "dkv") { 2 << 30 } else { 0 }
        );
        let off = parse(&["--encoder-pull-rdma-landing-bytes=0", "--disagg-export"]);
        assert_eq!(rdma_landing_bytes(&off), 0);
    }

    /// Unset, the landing is the engine's default wherever stage 0 can READ,
    /// and quietly none where it cannot.
    #[test]
    fn an_unset_landing_takes_the_engines_default_where_reads_can_run() {
        assert_eq!(parse(&[]).encoder_pull_rdma_landing_bytes, None);
        assert_eq!(
            rdma_landing_bytes(&parse(&["--disagg-export"])),
            if cfg!(feature = "dkv") {
                crate::ENCODER_PULL_RDMA_LANDING_BYTES
            } else {
                0
            }
        );
        assert_eq!(rdma_landing_bytes(&parse(&[])), 0);
    }

    #[test]
    fn a_host_tier_is_served_under_pipeline_parallelism() {
        let tier = host_tier_from_args(&parse(&[
            "--host-offload-max-gb=2",
            "--disk-offload-dir=/mnt/tier",
            "--disk-offload-max-gb=16",
            "--host-staging-mlock",
            "--num-h2d-onload-lanes=2",
            "--num-disk-workers=8",
        ]))
        .expect("a whole tier")
        .expect("a tier");
        assert_eq!(tier.host_bytes, 2 * 1024 * 1024 * 1024);
        assert_eq!(tier.disk_dir.as_deref(), Some("/mnt/tier"));
        assert_eq!(tier.disk_max_bytes, Some(16 * 1024 * 1024 * 1024));
        assert!(tier.staging_mlock);
        assert_eq!(tier.onload_lanes, Some(2));
        assert_eq!(tier.disk_workers, Some(8));
        assert_eq!(host_tier_from_args(&parse(&[])), Ok(None));
        // The tier needs prefix caching, which the pipeline keys the tier on.
        let error = validate_args(&parse(&["--host-offload-max-gb=2"])).unwrap_err();
        assert!(error.contains("--enable-prefix-caching"), "{error}");
        validate_args(&parse(&[
            "--host-offload-max-gb=2",
            "--enable-prefix-caching",
        ]))
        .expect("the host tier is served");
        // One tier serves a cache.
        let error = validate_args(&parse(&[
            "--host-offload-max-gb=2",
            "--enable-prefix-caching",
            "--dkv-endpoint=ipc:///tmp/dkv.sock",
        ]))
        .unwrap_err();
        assert!(error.contains("one tier serves a cache"), "{error}");
        // A tuning flag without the budget names the budget.
        for knob in [
            "--disk-offload-dir=/mnt/tier",
            "--disk-offload-max-gb=16",
            "--disk-offload-direct-io",
            "--host-staging-mlock",
            "--num-h2d-onload-lanes=2",
            "--num-disk-workers=8",
            "--host-staging-alloc=driver",
        ] {
            let error = validate_args(&parse(&[knob])).unwrap_err();
            assert!(error.contains("--host-offload-max-gb"), "{knob}: {error}");
        }
        let error = host_tier_from_args(&parse(&[
            "--host-offload-max-gb=1",
            "--host-staging-alloc=lazy",
        ]))
        .unwrap_err();
        assert!(error.contains("--host-staging-alloc"), "{error}");
    }

    /// Spelled on the `pipeline` subcommand or passed by the operator,
    /// `flag` fails validation, naming artifact serving.
    fn assert_refused_as_artifact_only(flag: &str) {
        let refused = format!("{flag} applies to artifact serving only");
        let error = validate_args(&parse(&[&format!("{flag}=1")])).unwrap_err();
        assert!(error.contains(&refused), "{error}");
        let regular: Vec<String> = ["--pipeline-manifest=/pp/pipeline.json", flag, "1"]
            .map(String::from)
            .into();
        let launch = crate::pipeline_args::translate(&regular).unwrap().unwrap();
        let args = Args::try_parse_from(
            std::iter::once("engine-cli pipeline".to_string()).chain(launch.args),
        )
        .unwrap();
        let error = validate_args(&args).unwrap_err();
        assert!(error.contains(&refused), "{error}");
    }

    #[test]
    fn the_fallback_eager_peak_flag_is_refused_as_artifact_only() {
        assert_refused_as_artifact_only("--fallback-eager-peak-bytes");
    }

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    #[test]
    fn the_device_resident_flag_is_refused_as_artifact_only() {
        assert_refused_as_artifact_only("--device-resident-bytes");
    }

    #[test]
    fn translated_operator_arguments_parse_as_pipeline_arguments() {
        let regular: Vec<String> = [
            "--model-id=m",
            "--address=0.0.0.0:50051",
            "--shutdown-timeout=160",
            "--pipeline-manifest=/pp/pipeline.json",
            "--devices=2,3",
            "--window=2",
            "--disagg-export",
            "--no-sampler",
        ]
        .map(String::from)
        .into();
        let launch = crate::pipeline_args::translate(&regular).unwrap().unwrap();
        let args = Args::try_parse_from(
            std::iter::once("engine-cli pipeline".to_string()).chain(launch.args),
        )
        .unwrap();
        assert_eq!(args.manifest, Some(PathBuf::from("/pp/pipeline.json")));
        assert_eq!(args.devices, "2,3");
        assert_eq!(args.address, "0.0.0.0:50051");
        assert_eq!(args.window, 2);
        assert_eq!(args.shutdown_timeout_secs, Some(160));
        assert!(args.disagg_export);
    }

    /// The operator starts a deployed prefill through `--pipeline-manifest`, so
    /// the stages' dKV load flags reach them only through translation.
    #[test]
    fn the_operator_reaches_every_dkv_load_flag() {
        let regular: Vec<String> = [
            "--model-id=m",
            "--address=0.0.0.0:50051",
            "--pipeline-manifest=/pp/pipeline.json",
            "--disagg-export",
            "--enable-prefix-caching",
            "--dkv-endpoint=ipc:///var/run/dkv/api.sock",
            "--dkv-retry-shed-presence",
            "--dkv-load-timeout-ms=1000",
            "--dkv-load-breaker-cooldown-ms",
            "1500",
            "--dkv-load-breaker-failure-threshold=5",
            "--no-sampler",
        ]
        .map(String::from)
        .into();
        let launch = crate::pipeline_args::translate(&regular).unwrap().unwrap();
        let args = Args::try_parse_from(
            std::iter::once("engine-cli pipeline".to_string()).chain(launch.args),
        )
        .unwrap();
        assert!(args.dkv_retry_shed_presence);
        assert_eq!(args.dkv_load_bounds(), SET_BOUNDS);
    }

    #[test]
    fn an_exporting_replica_may_keep_prefix_caching_but_not_prefill_only() {
        let parse = |flags: &[&str]| {
            Args::try_parse_from(
                ["engine-cli pipeline", "--manifest=/pp/pipeline.json"]
                    .iter()
                    .chain(flags),
            )
        };
        let args = parse(&["--disagg-export", "--enable-prefix-caching"]).unwrap();
        assert!(args.disagg_export && args.enable_prefix_caching);
        assert!(parse(&["--disagg-export", "--prefill-only"]).is_err());
    }

    #[test]
    fn termination_budget_only_shortens_the_engine_wait() {
        let work = Duration::from_mins(1);
        let wait = |budget: Option<u64>, since: Option<u64>| {
            engine_shutdown_wait(
                work,
                budget.map(Duration::from_secs),
                since.map(Duration::from_secs),
            )
        };
        assert_eq!(wait(None, Some(5)), Duration::from_secs(121));
        assert_eq!(wait(Some(160), Some(5)), Duration::from_secs(121));
        assert_eq!(wait(Some(100), Some(30)), Duration::from_secs(70));
        assert_eq!(wait(Some(100), None), Duration::from_secs(100));
        assert_eq!(wait(Some(10), Some(60)), Duration::from_secs(1));
    }

    #[test]
    fn bootstrap_directory_is_private_at_creation() {
        let path = std::env::temp_dir().join(format!("mach-pp-permissions-{}", std::process::id()));
        create_run_directory(&path).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o077, 0);
        fs::remove_dir(path).unwrap();
    }

    #[test]
    fn ordinal_selection_becomes_physical_uuids() {
        let devices =
            resolve_uuid_selection(&["0".into(), "1".into()], &["GPU-b", "GPU-a"]).unwrap();
        assert_eq!(devices, ["GPU-b", "GPU-a"]);
        assert!(
            resolve_uuid_selection(&["0".into(), "GPU-b".into()], &["GPU-b", "GPU-a"]).is_err()
        );
    }

    #[tokio::test]
    async fn rpc_deadline_starts_when_shutdown_is_requested() {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let timeout = Duration::from_millis(20);
        let result = bounded_rpc_drain(std::future::pending::<()>(), rx, timeout);
        tokio::pin!(result);
        assert!(
            tokio::time::timeout(timeout * 2, &mut result)
                .await
                .is_err()
        );
        tx.send(()).unwrap();
        let start = Instant::now();
        assert!(
            tokio::time::timeout(timeout * 10, &mut result)
                .await
                .unwrap()
                .is_none()
        );
        assert!(start.elapsed() >= timeout);
    }

    /// Whether an orphaned tail has exited. An orphan's new parent may never
    /// reap it: a container whose PID 1 does not reap (CI's job container)
    /// leaves it a zombie, and `kill(pid, 0)` still finds a zombie. So on
    /// Linux a zombie state in `/proc` also counts as gone. macOS reparents
    /// to launchd, which reaps, so the pid stops existing there.
    fn tail_is_gone(pid: libc::pid_t) -> bool {
        if cfg!(target_os = "linux") {
            fs::read_to_string(format!("/proc/{pid}/stat"))
                .map_or(true, |stat| stat.split_whitespace().nth(2) == Some("Z"))
        } else {
            // SAFETY: `kill` with signal 0 only checks the pid exists.
            unsafe { libc::kill(pid, 0) != 0 }
        }
    }

    #[test]
    fn tail_dies_after_abrupt_exit_and_startup_signal_and_survives_group_interrupt() {
        for mode in ["exit", "term", "group-int"] {
            let path =
                std::env::temp_dir().join(format!("mach-pp-child-{}-{mode}", std::process::id()));
            let mut supervisor = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "pipeline_main::tests::supervised_tail_probe",
                    "--ignored",
                ])
                .env("MACH_PP_PROBE_MODE", mode)
                .env("MACH_PP_PROBE_PID", &path)
                .process_group(0)
                .spawn()
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while !path.exists() {
                assert!(
                    Instant::now() < deadline,
                    "supervisor did not publish child PID"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            let pid: libc::pid_t = fs::read_to_string(&path).unwrap().parse().unwrap();
            if mode != "exit" {
                let target = libc::pid_t::try_from(supervisor.id()).unwrap();
                let signal = if mode == "group-int" {
                    nix::sys::signal::Signal::SIGINT
                } else {
                    nix::sys::signal::Signal::SIGTERM
                };
                nix::sys::signal::kill(
                    nix::unistd::Pid::from_raw(if mode == "group-int" { -target } else { target }),
                    signal,
                )
                .unwrap();
            }
            let status = supervisor.wait().unwrap();
            assert_eq!(status.success(), mode == "group-int");
            while !tail_is_gone(pid) {
                assert!(
                    Instant::now() < deadline,
                    "tail survived supervisor termination"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            fs::remove_file(path).unwrap();
        }
    }

    /// Two tails under one supervisor, the second stopped with `SIGSTOP`:
    /// the first must still die when the supervisor is killed. A leaked
    /// write end in the second tail would hold the first tail's pipe open
    /// past the supervisor's death, which is the orphan the close-on-exec
    /// flags close.
    #[test]
    fn a_stopped_sibling_does_not_keep_the_first_tail_alive() {
        let path = std::env::temp_dir().join(format!("mach-pp-two-{}", std::process::id()));
        let mut supervisor = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "pipeline_main::tests::supervised_two_tail_probe",
                "--ignored",
            ])
            .env("MACH_PP_PROBE_PID", &path)
            .process_group(0)
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !path.exists() {
            assert!(
                Instant::now() < deadline,
                "supervisor did not publish the first tail's PID"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let first: libc::pid_t = fs::read_to_string(&path).unwrap().parse().unwrap();
        // SAFETY: `kill` with signal 0 only checks the pid exists.
        assert_eq!(unsafe { libc::kill(first, 0) }, 0);
        // The supervisor SIGKILLs itself. The stopped sibling cannot run
        // its monitor, so only the supervisor's own descriptors closing can
        // end the first tail's read.
        let supervisor_pid = libc::pid_t::try_from(supervisor.id()).unwrap();
        // SAFETY: signals to processes this test owns.
        unsafe {
            libc::kill(supervisor_pid, libc::SIGKILL);
        }
        let _ = supervisor.wait();
        while !tail_is_gone(first) {
            assert!(
                Instant::now() < deadline,
                "the first tail survived the supervisor's death beside a stopped sibling"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        fs::remove_file(path).unwrap();
    }

    /// The two-tail probe's supervisor: spawns two tails, stops the second,
    /// publishes the first's PID, then waits to be killed.
    #[tokio::test]
    #[ignore = "isolated subprocess helper"]
    async fn supervised_two_tail_probe() {
        let mut first = Command::new(std::env::current_exe().unwrap());
        first
            .args([
                "--exact",
                "pipeline_main::tests::supervised_tail_sleep",
                "--ignored",
            ])
            .env("MACH_PP_TAIL_SECS", "60");
        let first = ChildGuard::spawn(&mut first).unwrap();
        let mut second = Command::new(std::env::current_exe().unwrap());
        second
            .args([
                "--exact",
                "pipeline_main::tests::supervised_tail_sleep",
                "--ignored",
            ])
            .env("MACH_PP_TAIL_SECS", "60");
        let second = ChildGuard::spawn(&mut second).unwrap();
        // Stop the second tail before the supervisor dies, so its monitor
        // thread never runs.
        let second_pid = libc::pid_t::try_from(second.0.id()).unwrap();
        // SAFETY: a signal to a child this probe owns.
        unsafe {
            libc::kill(second_pid, libc::SIGSTOP);
        }
        let pid_path = std::env::var("MACH_PP_PROBE_PID").unwrap();
        let tmp_path = format!("{pid_path}.tmp");
        fs::write(&tmp_path, first.0.id().to_string()).unwrap();
        fs::rename(&tmp_path, &pid_path).unwrap();
        std::future::pending::<()>().await;
    }

    #[tokio::test]
    #[ignore = "isolated subprocess helper"]
    async fn supervised_tail_probe() {
        let mode = std::env::var("MACH_PP_PROBE_MODE").unwrap();
        let signals = (mode == "group-int").then(|| super::super::shutdown_signals().unwrap());
        // The tail stands in for a stage worker. The death pipe is
        // worker-side code, so the tail must be this binary. The binary
        // runs the same monitor a real worker runs.
        let mut tail = Command::new(std::env::current_exe().unwrap());
        tail.args([
            "--exact",
            "pipeline_main::tests::supervised_tail_sleep",
            "--ignored",
        ])
        .env("MACH_PP_TAIL_SECS", "60");
        let mut child = ChildGuard::spawn(&mut tail).unwrap();
        // Publish the tail PID atomically: the parent polls for the file's
        // existence, so an in-place `fs::write` can hand it an empty file
        // mid-write (observed as `ParseIntError { kind: Empty }` on loaded
        // runners). Write to a sibling temp path, then rename into place.
        let pid_path = std::env::var("MACH_PP_PROBE_PID").unwrap();
        let tmp_path = format!("{pid_path}.tmp");
        fs::write(&tmp_path, child.0.id().to_string()).unwrap();
        fs::rename(&tmp_path, &pid_path).unwrap();
        if mode == "exit" {
            std::process::exit(42);
        }
        if let Some((mut term, mut int)) = signals {
            assert!(
                !wait_for_shutdown_request(
                    &mut term,
                    &mut int,
                    std::slice::from_mut(&mut child),
                    None,
                    || true
                )
                .await
            );
            assert!(
                child.0.try_wait().unwrap().is_none(),
                "group signal terminated tail before drain"
            );
        } else {
            std::future::pending::<()>().await;
        }
    }

    /// The probe's tail: sleeps like a stage worker serving, after starting
    /// the same supervisor monitor a real worker's `main` starts. A plain
    /// `sleep` would not — the death pipe is worker-side code.
    #[test]
    #[ignore = "isolated subprocess helper"]
    fn supervised_tail_sleep() {
        exit_on_supervisor_death();
        let secs: u64 = std::env::var("MACH_PP_TAIL_SECS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(60);
        std::thread::sleep(Duration::from_secs(secs));
    }
}
