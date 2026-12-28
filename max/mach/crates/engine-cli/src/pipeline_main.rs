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
    traits::RuntimeBridge as _,
};
use engine_driver::pipeline::{
    PipelineEngine, PipelineServingConfig, PipelineShape,
    agreement::{PoolShape, StageProposal, agree_stages},
    stage_tier::DecoderShare,
    startup::{
        AGREED_PLAN_FILE, ArtifactSource, Bootstrap, DkvSwitches, artifact_digest, new_nccl_id,
        write_json,
    },
};
use engine_pp::{
    PROTOCOL_VERSION,
    client::{WorkerClients, WorkerConnection},
    coordinator::MAX_WINDOW,
    worker::WorkerService,
};
use engine_proto::v1::{PipelineInitializeRequest, pipeline_worker_server::PipelineWorkerServer};
use engine_rt::PipelineMedia;
use engine_server::{
    admin::EngineAdminImpl,
    health::HealthHandle,
    media::MediaPreprocessor,
    server::InferenceServer,
    service::{InferenceServiceImpl, ModelInfo},
};
use serde::{Deserialize, Serialize};
use tokio_stream::{StreamExt, wrappers::TcpListenerStream};

use crate::{EncoderPullMode, config_origin::ConfigOrigins};

#[derive(Parser)]
#[command(
    name = "engine-cli",
    about = "Pipeline-parallel serving of a staged pipeline artifact on one node or several"
)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent command-line switches"
)]
pub(crate) struct Args {
    /// YAML file of the pipeline server's flags, keyed by long name without `--`.
    /// The command line wins over a flag's environment variable, which wins
    /// over the file.
    #[arg(long, value_name = "YAML")]
    config_file: Option<PathBuf>,
    /// Print every setting with its value and where it came from to stderr
    /// at startup, then serve as usual.
    #[arg(long)]
    print_config: bool,
    /// The pipeline artifact `max export --pipeline-parallel-partition`
    /// writes, which holds every stage. Each stage boots from its part of
    /// the artifact.
    #[arg(
        long,
        visible_alias = "model-mef-path",
        value_name = "ARTIFACT",
        required_unless_present = "worker",
        requires = "weights_path"
    )]
    model: Option<PathBuf>,
    /// The checkpoint directory the artifact's weight entries name.
    #[arg(long, alias = "weights", requires = "model")]
    weights_path: Option<PathBuf>,
    /// The checkpoint the artifact's draft weight entries name, when the
    /// target's checkpoint does not ship the draft: a speculating last
    /// stage's, or the draft whose context the stages write. Empty means
    /// none, as on the regular engine.
    #[arg(long, requires = "model")]
    spec_model_path: Option<String>,
    /// Decodes eagerly on every stage. Each stage captures its decode graphs
    /// by default, as an engine serving one artifact does; a follower node
    /// takes the leader's setting.
    #[arg(long, requires = "model")]
    no_device_graph_capture: bool,
    /// The GPUs of each stage, in stage order: as many per stage as the
    /// artifact's export lists devices, each stage's first holding its
    /// boundary. With `--pp-nodes`, those of the stages this node runs.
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
    /// Work tickets in flight across the pipeline, 1 to `MAX_WINDOW`. 0 uses
    /// one per stage, at most the active-request cap and 32, so every stage can
    /// hold a ticket; at 1 the stages take turns and all but one wait.
    #[arg(long, default_value_t = 0, value_parser = parse_window)]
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
    /// Lets a prompt's next chunk take a ticket while its earlier chunks are
    /// in flight, so a long prompt's chunks run on several stages at once.
    #[arg(long)]
    pp_overlap_prompt_chunks: bool,
    /// Fraction of each GPU's memory the stage's weights, activations and KV
    /// pool may use: the one knob that sizes the pool.
    #[arg(long, default_value_t = 0.9)]
    device_memory_utilization: f64,
    #[arg(long, default_value_t = 600)]
    startup_timeout_secs: u64,
    #[arg(long, default_value_t = 60)]
    work_timeout_secs: u64,
    /// Timeout for polling reader notices.
    #[arg(long, default_value_t = 60)]
    pp_export_timeout_secs: u64,
    /// How long a dKV load, save or poll call waits for a stage's answer. A
    /// stage past it faults the tier, which pauses saves.
    #[arg(long, default_value_t = 10)]
    pp_tier_call_timeout_secs: u64,
    /// How many times a replica that fails while serving reloads its stages
    /// under the same endpoint before the process exits. Each restart fails
    /// the requests in flight. Zero exits on the first failure.
    /// Requires a single node without KV export.
    #[arg(long, default_value_t = 0)]
    pp_max_restarts: u32,
    /// Caps the shutdown waits, in seconds, to fit a supervisor's termination
    /// budget; unset leaves them at a multiple of `--work-timeout-secs`.
    #[arg(long)]
    shutdown_timeout: Option<u64>,
    /// The model name the pipeline serves under, which the vocab fingerprint
    /// is read for. Unset serves under `--model-id`.
    #[arg(long)]
    served_model_name: Option<String>,
    /// The served name when `--served-model-name` is unset, as on the regular
    /// engine.
    #[arg(long)]
    model_id: Option<String>,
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
    /// The `tcp://` address other nodes dial to reach this pipeline's dKV,
    /// which each stage names for its share in the KV it hands off, so a
    /// decoder can read the stage's pages back from it. Set it when the
    /// stages connect over `--dkv-endpoint` at an address a decoder on
    /// another node cannot dial (a local socket, say). Unset names
    /// `--dkv-endpoint`. Only a stage that hands off KV names its share, so
    /// it needs `--disagg-export`.
    #[arg(
        long,
        requires = "dkv_endpoint",
        requires = "disagg_export",
        value_parser = parse_advertise_endpoint
    )]
    dkv_advertise_endpoint: Option<String>,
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
    /// As the complete engine's flag, for every stage's dKV share: write the
    /// pages a hinted dKV peer filled back to it as their load lands. On by
    /// default; `--dkv-offload-peer-loads=false` keeps them out.
    #[arg(
        long,
        requires = "dkv_endpoint",
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_value_t = true,
        default_missing_value = "true"
    )]
    dkv_offload_peer_loads: bool,
    /// A complete decoder's dKV share that each stage reads its layers of
    /// past what its own share holds, so a later turn reuses the KV the
    /// decoder generated. The JSON the decoder logs as `decoder_share` once
    /// its pipeline import comes up, with `endpoint` set to an address the
    /// stages reach. Repeat it once per decoder: a stage asks every share and
    /// reads a request from the one holding the most of it. A share whose
    /// hand-off digest is not this pipeline's fails startup.
    #[arg(long, requires = "dkv_endpoint", value_parser = parse_decoder_share)]
    dkv_decoder_share: Vec<DecoderShare>,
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
    /// Encrypt the disk level's blocks with a per-process in-memory key.
    #[arg(long)]
    disk_offload_encryption: bool,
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
    /// Sampling temperature (0.0 = greedy) of a request that sets none.
    /// Defaults to the pipeline artifact's `sampling_defaults`.
    #[arg(long)]
    temperature: Option<f32>,
    /// Top-k of a request that sets none; -1 is no limit. Defaults to the
    /// pipeline artifact's `sampling_defaults.top_k` or no limit.
    #[arg(long, allow_negative_numbers = true)]
    top_k: Option<i64>,
    /// Top-p (nucleus) of a request that sets none. Defaults to the pipeline
    /// artifact's `sampling_defaults.top_p`.
    #[arg(long)]
    top_p: Option<f32>,
    /// Makes the seeds given to unseeded requests reproducible. Unset, each
    /// unseeded request gets a random seed. Explicit per-request seeds take
    /// precedence.
    #[arg(long)]
    seed: Option<u64>,
    /// Deadline for one pull of an image's embeddings from the disaggregated
    /// encoder the router named on it, from when the pull takes its slot, the
    /// encoder's wait for its own encode included. A pull that misses it encodes on
    /// stage 0 instead. `0`, the default, ignores named encoders and always
    /// encodes on stage 0. Ignored when stage 0 encodes no images: the
    /// pipeline artifact names no vision graph.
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
    /// `preferred` encodes an image on stage 0 when its pull fails;
    /// `required` never runs stage 0's tower and refuses an image it cannot
    /// pull, so images wait at the encoder pool instead of on the pipeline's
    /// serial path. Needs a positive `--encoder-pull-timeout-ms` and
    /// `--encoder-pull-concurrency`.
    #[arg(long, value_enum, default_value_t = EncoderPullMode::Preferred)]
    encoder_pull_mode: EncoderPullMode,
    /// Accepted only to be refused: a stage sizes its pool from its measured
    /// forward, never from a fallback peak, so this errors at validation.
    #[arg(long)]
    fallback_eager_peak_bytes: Option<u64>,
    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// Accepted only to be refused, like `--fallback-eager-peak-bytes`.
    #[arg(long)]
    device_resident_bytes: Option<u64>,
    /// Regular engine switches with no pipeline meaning, accepted so that a
    /// launcher with only the regular flag set (the Mammoth operator, which
    /// renders no launch without a sampler flag) can start a pipeline: the
    /// artifact decides how its stages capture, chunk and sample. Startup
    /// logs the ones given; each may repeat.
    #[arg(long, hide = true, overrides_with = "enable_chunked_prefill")]
    enable_chunked_prefill: bool,
    #[arg(long, hide = true, overrides_with = "no_enable_prefix_caching")]
    no_enable_prefix_caching: bool,
    #[arg(long, hide = true, overrides_with = "no_sampler")]
    no_sampler: bool,
    #[arg(long, hide = true, overrides_with = "device_graph_capture")]
    device_graph_capture: bool,
    /// A stage process's bootstrap file, which the supervisor passes when it
    /// starts the stage.
    #[arg(long = "pp-worker", hide = true)]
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

impl Args {
    /// `--served-model-name`, else `--model-id`; validation requires one.
    fn served_name(&self) -> &str {
        (self.served_model_name.as_deref())
            .or(self.model_id.as_deref())
            .unwrap_or_default()
    }

    /// `--spec-model-path`, unless empty.
    fn spec_model_path(&self) -> Option<&Path> {
        (self.spec_model_path.as_deref())
            .filter(|path| !path.is_empty())
            .map(Path::new)
    }

    /// The accepted regular switches with no pipeline meaning that were given.
    fn ignored(&self) -> Vec<&'static str> {
        [
            ("--enable-chunked-prefill", self.enable_chunked_prefill),
            ("--no-enable-prefix-caching", self.no_enable_prefix_caching),
            ("--no-sampler", self.no_sampler),
            ("--device-graph-capture", self.device_graph_capture),
        ]
        .into_iter()
        .filter_map(|(flag, given)| given.then_some(flag))
        .collect()
    }
}

/// Whether `args` (without the program name) run the pipeline server rather
/// than the regular engine: `--model` names a staged pipeline artifact
/// (`max export --pipeline-parallel-partition`), or the supervisor started
/// this process as a stage. The regular boot serves only a whole decoder.
pub(super) fn selected(args: &[String]) -> bool {
    selected_with(args, PipelineArtifact::declares_stages)
}

/// [`selected`], reading whether a `--model` path is a staged pipeline
/// artifact through `declares_stages`.
fn selected_with(args: &[String], declares_stages: impl Fn(&Path) -> bool) -> bool {
    args.first().is_some_and(|arg| arg == "--pp-worker")
        || model_path(args).is_some_and(|path| declares_stages(Path::new(path)))
}

/// The last value of `--model` or `--model-mef-path`, as clap reads a flag
/// given twice.
fn model_path(args: &[String]) -> Option<&str> {
    let mut found = None;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let (name, inline) = match arg.split_once('=') {
            Some((name, value)) => (name, Some(value)),
            None => (arg.as_str(), None),
        };
        if name == "--model" || name == "--model-mef-path" {
            found = inline.or_else(|| rest.next().map(String::as_str));
        }
    }
    found
}

/// The refusal of `flag`, which a complete engine honors and a pipeline does
/// not: each stage sizes its pool from its measured forward.
fn engine_only(flag: &str) -> String {
    format!(
        "{flag} applies to a complete engine only: each pipeline stage sizes its pool from its \
         measured forward; drop it"
    )
}

/// Checks the supervisor's flags before any process starts.
fn validate_args(args: &Args) -> Result<(), String> {
    nodes::validate(args)?;
    if args.served_name().is_empty() {
        return Err("--served-model-name (or --model-id) names the served model".into());
    }
    if args.device_memory_utilization.is_nan() || args.device_memory_utilization <= 0.0 {
        return Err("--device-memory-utilization must be positive".into());
    }
    if args.startup_timeout_secs == 0
        || args.work_timeout_secs == 0
        || args.pp_export_timeout_secs == 0
        || args.pp_tier_call_timeout_secs == 0
        || args.shutdown_timeout == Some(0)
    {
        return Err("deadlines must be positive".into());
    }
    if args.pp_max_restarts > 0 && args.pp_nodes > 1 {
        return Err("--pp-max-restarts serves one node: a follower rejoins by restarting".into());
    }
    if args.pp_max_restarts > 0 && args.disagg_export {
        return Err("--pp-max-restarts conflicts with --disagg-export because a failed stage retains KV memory until process exit".into());
    }
    if args.encoder_pull_mode == EncoderPullMode::Required
        && (args.encoder_pull_timeout_ms == 0 || args.encoder_pull_concurrency == 0)
    {
        return Err(
            "--encoder-pull-mode required needs a positive --encoder-pull-timeout-ms and \
             --encoder-pull-concurrency: stage 0 never encodes, so it must pull every image"
                .into(),
        );
    }
    if args.fallback_eager_peak_bytes.is_some() {
        return Err(engine_only("--fallback-eager-peak-bytes"));
    }
    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    if args.device_resident_bytes.is_some() {
        return Err(engine_only("--device-resident-bytes"));
    }
    let shares = &args.dkv_decoder_share;
    if let Some(twice) = (shares.iter().enumerate()).find_map(|(at, share)| {
        shares[..at]
            .iter()
            .any(|named| {
                (named.endpoint == share.endpoint)
                    && (named.tenant == share.tenant)
                    && (named.kv_config_hash == share.kv_config_hash)
            })
            .then_some(share)
    }) {
        return Err(format!(
            "--dkv-decoder-share names the share at {} twice",
            twice.endpoint
        ));
    }
    engine_driver::pipeline::tier_and_export_refusal(
        args.disagg_export,
        args.dkv_endpoint.as_deref(),
        args.enable_prefix_caching || args.pp_node_rank > 0,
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
            ("--disk-offload-encryption", args.disk_offload_encryption),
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
        disk_encryption: args.disk_offload_encryption,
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

/// Runs the supervisor (or, with `--pp-worker`, a stage) for `args`, the
/// command line without the program name, which [`selected`] picked.
pub(super) fn main(args: Vec<String>) -> ExitCode {
    let cmdline = std::iter::once("engine-cli".to_string()).chain(args);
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
    let (devices, stage) = if let Some(path) = &args.worker {
        match read_json::<Bootstrap>(path) {
            Ok(boot) => (boot.device_uuids, Some(boot.stage_id)),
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
        // The supervisor runs the node's first stage in this process, so it
        // sees that stage's GPUs.
        let first = resolve_uuids(&selected).and_then(|devices| {
            let model = (args.model.as_ref()).ok_or("--model missing")?;
            let groups = stage_groups(&devices, stage_devices(model)?)?;
            Ok((devices, groups.into_iter().next().unwrap_or_default()))
        });
        match first {
            Ok((devices, first)) => {
                args.devices = devices.join(",");
                (first, None)
            }
            Err(error) => {
                eprintln!("{}", annotate(&error));
                return ExitCode::FAILURE;
            }
        }
    };
    if devices.iter().all(String::is_empty) {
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
        std::env::set_var("CUDA_VISIBLE_DEVICES", devices.join(","));
    }
    engine_rt::ensure_mojo_jit_lib_paths();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    init_telemetry(&runtime, stage);
    let ignored = args.ignored();
    if !ignored.is_empty() {
        tracing::info!(
            flags = %ignored.join(" "),
            "pipeline mode ignores regular engine flags with no pipeline meaning"
        );
    }
    match runtime.block_on(run(args, devices.len())) {
        Ok(()) => {
            engine_telemetry::flush_logs(std::time::Duration::from_secs(2));
            ExitCode::SUCCESS
        }
        Err(error) => {
            let failed = annotate(&format!("pipeline failed: {error}"));
            match stage {
                Some(stage) => eprintln!("{}={stage} {failed}", engine_telemetry::PP_STAGE_KEY),
                None => eprintln!("{failed}"),
            }
            // A timed-out native call can outlive tokio tasks; the process is its final fence.
            engine_telemetry::flush_logs(std::time::Duration::from_secs(2));
            engine_core::exit_now(1);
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

async fn run(args: Args, stage_devices: usize) -> Result<(), String> {
    if let Some(path) = &args.worker {
        let bootstrap: Bootstrap = read_json(path)?;
        let deadline = Instant::now() + Duration::from_secs(bootstrap.startup_timeout_secs);
        let task = start_worker(bootstrap.clone(), None);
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
        device_free_bytes(stage_devices).await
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
                wait_for_device_room(room, stage_devices).await;
            }
            Err(exit) => return Err(exit.into_reason()),
        }
    }
}

/// The least free bytes over this process's devices, the in-process stage's,
/// as the runtime's allocator reports them: the figure a stage's boot sizes
/// against.
async fn device_free_bytes(devices: usize) -> Option<usize> {
    tokio::task::spawn_blocking(move || {
        let ordinals: Vec<usize> = (0..devices).collect();
        let runtime = engine_rt::runtime_bridge::RuntimeBridge::open(&ordinals).ok()?;
        (ordinals.iter())
            .map(|&device| runtime.free_gpu_memory_bytes_on(device))
            .min()
    })
    .await
    .ok()
    .flatten()
}

/// The longest a reload waits for the failed in-process stage to give its
/// device memory back to the allocator.
const RELOAD_ROOM_TIMEOUT: Duration = Duration::from_secs(180);

/// Waits until the tightest device's free bytes are back near `baseline`, the
/// fresh process's reading, or the timeout passes. The failed in-process
/// stage releases its buffers to the allocator some seconds after it stops,
/// and a boot before that finds no room on the device.
async fn wait_for_device_room(baseline: Option<usize>, stage_devices: usize) {
    let started = Instant::now();
    loop {
        tokio::time::sleep(RESTART_DELAY).await;
        let free = device_free_bytes(stage_devices).await;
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

/// How often a reload checks the device for room, and the least it waits.
const RESTART_DELAY: Duration = Duration::from_secs(2);

/// The stages a replica serves, as the supervisor reads them from one
/// pipeline artifact that holds every stage (`--model`).
struct Pipeline {
    source: ArtifactSource,
    /// The identity digest every stage checks.
    digest: Vec<u8>,
    shape: PipelineShape,
    /// The pipeline artifact's logit width and turn-ending token ids.
    tokens: (usize, Vec<i64>),
    /// How a pipeline artifact serves images, when it records a vision
    /// graph, which its first stage runs.
    vision: Option<StageVision>,
    artifact: PipelineArtifact,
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
        let model = (args.model.as_ref()).expect("clap requires --model outside a worker");
        let canonical = |path: &PathBuf, flag: &str| {
            path.canonicalize()
                .map_err(|e| format!("{flag} {}: {e}", path.display()))
        };
        let artifact = canonical(model, "--model")?;
        let weights = canonical(
            (args.weights_path.as_ref()).expect("clap requires --weights-path with --model"),
            "--weights-path",
        )?;
        let draft_weights = args
            .spec_model_path()
            .map(|path| canonical(&path.to_path_buf(), "--spec-model-path"))
            .transpose()?;
        let read = engine_driver::artifact::stage::read_pipeline(&artifact)?;
        if draft_weights.is_some() && !read.loads_draft {
            return Err("--spec-model-path names a draft, but no stage loads one".into());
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
        if vision.is_none() && args.encoder_pull_mode == EncoderPullMode::Required {
            return Err(
                "--encoder-pull-mode required needs a pipeline artifact that serves images".into(),
            );
        }
        Ok(Self {
            digest: artifact_digest(&read.digest).to_vec(),
            source: ArtifactSource {
                artifact,
                weights,
                draft_weights,
                capture_decode: !args.no_device_graph_capture,
            },
            shape: read.shape,
            tokens: (read.vocab_size, read.eos_token_ids),
            vision,
            artifact: read.artifact,
        })
    }

    /// The pipeline's KV hand-off contract and the hand-off digest its export
    /// advertises, which a decoder's import and a decoder share must match.
    fn handoff(
        &self,
    ) -> Result<(engine_driver::pipeline::export::PipelineContract, Vec<u8>), String> {
        let handoff = engine_driver::artifact::stage::pipeline_handoff(&self.artifact)?;
        Ok((handoff.contract, handoff.digest))
    }
}

/// Boots this node's stages and serves until a shutdown request or a failure.
/// The stage processes, the in-process stage and the public listener are all
/// released on return, so the caller may run it again.
async fn serve_replica(args: &Args) -> Result<(), ReplicaExit> {
    let pipeline = Pipeline::resolve(args)?;
    let sampler = engine_driver::artifact::stage::pipeline_sampler(
        &pipeline.artifact,
        args.temperature,
        args.top_k,
        args.top_p,
        args.seed.unwrap_or_else(engine_core::config::entropy_seed),
    )
    .map_err(|e| format!("the pipeline artifact's sampling: {e}"))?;
    let shape = &pipeline.shape;
    let active_cap = if args.pp_active_seats == 0 {
        shape.max_rows
    } else {
        args.pp_active_seats
    };
    let microbatch_rows = if args.microbatch_rows == 0 {
        shape.max_rows
    } else {
        args.microbatch_rows
    };
    if microbatch_rows > shape.max_rows {
        return Err("microbatch row cap exceeds compiled capacity".into());
    }
    let num_stages = shape.stages;
    let selected: Vec<_> = args.devices.split(',').map(str::to_string).collect();
    let stage_devices = pipeline.artifact.engine_config.devices.len();
    // The leader runs the first stages, each on its own group of the GPUs;
    // its followers the rest.
    let devices = stage_groups(&resolve_uuids(&selected)?, stage_devices)?;
    let local_stages = devices.len();
    let follower_count = args.pp_nodes as usize - 1;
    if (follower_count == 0 && local_stages != num_stages)
        || local_stages + follower_count > num_stages
    {
        return Err(format!(
            "--devices names {} GPUs, {local_stages} stages of {stage_devices}, for \
             {num_stages} pipeline stages over {} nodes",
            selected.len(),
            args.pp_nodes
        )
        .into());
    }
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
    let dkv_endpoint = args.dkv_endpoint.clone();
    let dkv_decoder_shares = if dkv_endpoint.is_some() {
        args.dkv_decoder_share.clone()
    } else {
        Vec::new()
    };
    let dkv_advertise_endpoint = dkv_endpoint
        .as_ref()
        .and(args.dkv_advertise_endpoint.clone());
    // The operator named these shares, so one the pipeline would not hand KV
    // to fails startup rather than serving without reuse.
    if let Some(why) = engine_driver::pipeline::startup::unserved_tier(
        stage_devices,
        host_tier_from_args(args)?.is_some(),
        !dkv_decoder_shares.is_empty(),
    ) {
        return Err(why.into());
    }
    if !dkv_decoder_shares.is_empty() {
        let (_, digest) = pipeline.handoff()?;
        for share in &dkv_decoder_shares {
            engine_driver::pipeline::stage_tier::check_decoder(&digest, share)
                .map_err(|error| format!("--dkv-decoder-share refused: {error}"))?;
        }
    }
    let bootstrap = Bootstrap {
        disagg_export: args.disagg_export,
        source: pipeline.source.clone(),
        artifact_digest: pipeline.digest.clone(),
        replica_id: format!("mach-pp-{epoch}"),
        epoch,
        stage_id: 0,
        device_uuids: devices[0].clone(),
        endpoint: "127.0.0.1:0".into(),
        nccl_edge_ids,
        device_memory_utilization: args.device_memory_utilization,
        window: ticket_window(args.window, num_stages, active_cap),
        dkv_decoder_shares,
        dkv_endpoint,
        dkv_advertise_endpoint,
        dkv_retry_shed_presence: args.dkv_retry_shed_presence,
        dkv_load_bounds: args.dkv_load_bounds(),
        dkv_switches: DkvSwitches {
            sequence_major_striping: args.dkv_sequence_major_striping,
        },
        host_tier: host_tier_from_args(args)?,
        run_directory: run_directory.clone(),
        startup_timeout_secs: args.startup_timeout_secs,
        work_timeout_secs: args.work_timeout_secs,
    };
    // Logged before the stages boot: one whose boundary buffers do not fit
    // refuses to start before the ready line names the window.
    tracing::info!(
        window = bootstrap.window,
        active_cap,
        stages = num_stages,
        "pipeline ticket window"
    );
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
    let media = pipeline_media(args, pipeline.vision.is_some());
    // The first stage encodes images with the artifact's own vision graph.
    let (media_preprocessor, vision_config) = (pipeline.vision.as_ref())
        .map(|vision| (vision.preprocessor.clone(), vision.config.clone()))
        .unzip();
    let mut children = Vec::with_capacity(local_stages - 1);
    for (stage, device_uuids) in devices.iter().enumerate().skip(1) {
        let mut worker = bootstrap.clone();
        worker.stage_id = stage;
        worker.device_uuids.clone_from(device_uuids);
        let worker_path = run_directory.join(format!("worker-{stage}.json"));
        write_json(&worker_path, &worker)?;
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let mut worker_command = Command::new(exe);
        worker_command
            .arg("--pp-worker")
            .arg(&worker_path)
            .env("CUDA_VISIBLE_DEVICES", worker.device_uuids.join(","));
        children.push(ChildGuard::spawn(&mut worker_command).map_err(|e| e.to_string())?);
    }
    let warmup_image = (pipeline.vision.as_ref()).and_then(|vision| vision.warmup_image.clone());
    let local = start_worker(
        bootstrap.clone(),
        media.clone().map(|media| (media, warmup_image)),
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
    // One ratio per leaf and M = min; a stage whose ratios no huge page
    // multiple reconciles, or that lacks a shared leaf, stops the boot here.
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
    // Each stage's worker endpoint and GPUs: the local stages' from their
    // ready files, the followers' from their nodes.
    let mut endpoints: Vec<Option<(String, Vec<String>)>> = vec![None; num_stages];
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
    for (stage, (endpoint, device_uuids)) in endpoints.into_iter().flatten().enumerate() {
        workers.push(WorkerConnection {
            endpoint,
            initialize: PipelineInitializeRequest {
                identity: Some(bootstrap.identity()),
                protocol_version: PROTOCOL_VERSION,
                artifact_digest: pipeline.digest.clone(),
                stage_id: u32::try_from(stage).map_err(|e| e.to_string())?,
                num_stages: u32::try_from(num_stages).map_err(|e| e.to_string())?,
                device_uuids,
                leaf_ratios: leaf_ratios.clone(),
                huge_pages: agreed.huge_pages,
            },
        });
    }
    let timeout = Duration::from_secs(args.work_timeout_secs);
    let clients = WorkerClients::connect(workers, bootstrap.window, timeout).await?;
    let (vocab_size, eos) = pipeline.tokens.clone();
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
            overlap_prompt_chunks: args.pp_overlap_prompt_chunks,
            vocab_size,
            eos: eos.clone(),
            progress_timeout: timeout,
            export_call_timeout: Duration::from_secs(args.pp_export_timeout_secs),
            tier_call_timeout: Duration::from_secs(args.pp_tier_call_timeout_secs),
            prefill_only: args.prefill_only,
            dkv: bootstrap.dkv_endpoint.is_some(),
            peer_writeback: args.dkv_offload_peer_loads,
            host_tier: bootstrap.host_tier.is_some(),
            reasoning: (pipeline.artifact.tokenizer.as_ref())
                .is_some_and(|tokenizer| tokenizer.reasoning_token_ids.is_some()),
            sampler,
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
    let checkpoint = pipeline.source.weights.clone();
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
            // Routers lay a pipeline artifact's media out by its
            // `vision_config.json`.
            vision_config,
            supports_label_scoring: false,
            watermark_profile: None,
        },
    );
    if let Some(disagg_roles) = engine.disagg_roles() {
        service = service.with_disagg(disagg_roles);
    }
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
    let shutdown_budget = args.shutdown_timeout.map(Duration::from_secs);
    let shutdown_requested = Arc::new(std::sync::OnceLock::<Instant>::new());
    let record_shutdown = shutdown_requested.clone();
    // A pipeline replica never imports, so its admin answers like a
    // colocated or export-only engine.
    let admin = EngineAdminImpl::new(
        None,
        &engine_core::disagg::DisaggConfig {
            role: args
                .disagg_export
                .then_some(engine_core::disagg::DisaggRole::Export),
            ..engine_core::disagg::DisaggConfig::default()
        },
    );
    // Boxed, as the server's future is large.
    let rpc_result = Box::pin(bounded_rpc_drain(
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
            if worker_failed && args.disagg_export {
                tracing::error!("pipeline export replica failed");
                engine_core::exit_now(1);
            }
            shutdown_failed.store(worker_failed, std::sync::atomic::Ordering::Release);
            alive.stop();
            let _ = drain_tx.send(());
        }),
        drain_rx,
        shutdown_budget.map_or(timeout, |budget| budget.min(timeout)),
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
            max_pending_lookups: None,
        }
    }
}

fn parse_decoder_share(value: &str) -> Result<DecoderShare, String> {
    serde_json::from_str(value).map_err(|e| e.to_string())
}

/// An address another node can dial: `tcp://` and a host.
fn parse_advertise_endpoint(value: &str) -> Result<String, String> {
    match value.strip_prefix("tcp://") {
        Some(host) if !host.is_empty() => Ok(value.to_owned()),
        _ => Err(format!(
            "`{value}` is not a `tcp://` address: a decoder on another node dials it"
        )),
    }
}

/// The tickets in flight: `--window`, or one per stage up to the active cap.
fn ticket_window(window: u32, num_stages: usize, active_cap: usize) -> usize {
    if window == 0 {
        num_stages.min(active_cap).clamp(1, MAX_WINDOW)
    } else {
        window as usize
    }
}

fn parse_window(value: &str) -> Result<u32, String> {
    let window: u32 = value
        .parse()
        .map_err(|e: std::num::ParseIntError| e.to_string())?;
    if window as usize > MAX_WINDOW {
        return Err(format!("window must be between 0 and {MAX_WINDOW}"));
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

/// The registry the coordinator hands each request's images to stage 0
/// through, when the pipeline serves images; an encoder-only one refuses an
/// image stage 0 would have to encode.
fn pipeline_media(args: &Args, serves_images: bool) -> Option<Arc<PipelineMedia>> {
    serves_images.then(|| {
        Arc::new(match args.encoder_pull_mode {
            EncoderPullMode::Preferred => PipelineMedia::default(),
            EncoderPullMode::Required => PipelineMedia::encoder_only(),
        })
    })
}

/// A pipeline artifact's `media`, pulling images from encoders booted from
/// the same vision graph (from this artifact or another export of it whose
/// vision files match) when
/// `--encoder-pull-timeout-ms` is set, as a complete engine serving the
/// artifact pulls them. `hidden` is the width of the vision graph's rows, and
/// `weights` the checkpoint the stages load.
fn artifact_pulls(
    args: &Args,
    media: MediaPreprocessor,
    artifact: &PipelineArtifact,
    hidden: Option<usize>,
    weights: &Path,
) -> Result<MediaPreprocessor, String> {
    crate::artifact::with_artifact_pulls(
        media,
        artifact,
        hidden,
        weights,
        // A pipeline has no NIXL fabric for pulls to READ over, so pulls stay
        // on TCP and no media handles are read.
        &crate::artifact::EncoderPulls {
            timeout: Duration::from_millis(args.encoder_pull_timeout_ms),
            concurrency: args.encoder_pull_concurrency,
            stripes: args.encoder_pull_stripes,
            rdma_landing_bytes: 0,
            mode: args.encoder_pull_mode.into(),
            handles: false,
        },
    )
}

/// An artifact's `vision_config.json` as exported and its hex sha256, which
/// routers lay the replica's media out by, as they do a complete engine's.
type RouterVisionConfig = (Vec<u8>, String);

fn router_vision_config(metadata: &VisionMetadata) -> RouterVisionConfig {
    (metadata.bytes.clone(), metadata.sha256.clone())
}

/// Loads and serves `bootstrap`'s stage. `media` reaches only stage 0, in
/// the supervisor's process: the images it encodes with the largest image
/// the preprocessor lays out.
fn start_worker(
    bootstrap: Bootstrap,
    media: Option<(Arc<PipelineMedia>, Option<RequestImage>)>,
) -> tokio::task::JoinHandle<Result<(), String>> {
    tokio::spawn(async move {
        let worker_bootstrap = bootstrap.clone();
        let ready = WorkerService::start_on_execution_thread(move || {
            engine_driver::artifact::stage::load_stage(&worker_bootstrap, media)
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

/// The devices each stage of the pipeline artifact at `model` runs on, as
/// its export lists them.
fn stage_devices(model: &Path) -> Result<usize, String> {
    engine_driver::artifact::stage::read_pipeline(model)
        .map(|pipeline| pipeline.artifact.engine_config.devices.len())
}

/// A node's `devices` as its stages take them: each stage the next
/// `per_stage` of them, in the order given, the first of which holds the
/// stage's boundary.
///
/// # Errors
/// Devices that do not divide into whole stages.
fn stage_groups(devices: &[String], per_stage: usize) -> Result<Vec<Vec<String>>, String> {
    if per_stage == 0 || !devices.len().is_multiple_of(per_stage) {
        return Err(format!(
            "--devices names {} GPUs, and each pipeline stage runs on {per_stage}",
            devices.len()
        ));
    }
    Ok(devices.chunks(per_stage).map(<[String]>::to_vec).collect())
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
            [
                "engine-cli",
                "--model=/pp.m",
                "--weights-path=/w",
                "--served-model-name=m",
            ]
            .into_iter()
            .chain(args.iter().copied()),
        )
        .unwrap()
    }

    const SET_BOUNDS: engine_core::DkvLoadBounds = engine_core::DkvLoadBounds {
        timeout_ms: Some(1_000),
        breaker_cooldown_ms: Some(1_500),
        breaker_failure_threshold: Some(5),
        max_pending_lookups: None,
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
                Args::try_parse_from([
                    "engine-cli",
                    "--model=/pp.m",
                    "--weights-path=/w",
                    "--served-model-name=m",
                    flag
                ])
                .is_err(),
                "{flag} without --dkv-endpoint"
            );
        }
        assert!(
            Args::try_parse_from([
                "engine-cli",
                "--model=/pp.m",
                "--weights-path=/w",
                "--served-model-name=m",
                "--dkv-endpoint=ipc:///d",
                "--dkv-load-breaker-failure-threshold=0",
            ])
            .is_err()
        );
    }

    /// `--dkv-decoder-share` repeats once per decoder, keeping the operator's
    /// order, needs a dKV tier of the stage's own, and refuses one share
    /// named twice.
    #[test]
    fn every_named_decoder_share_is_kept_in_order() {
        let share = |endpoint: &str| {
            format!(
                r#"--dkv-decoder-share={{"endpoint":"{endpoint}","kv_config_hash":7,"groups":[],"handoff_digest":"ab"}}"#
            )
        };
        let (first, second) = (share("tcp://10.0.0.1:5555"), share("tcp://10.0.0.2:5555"));
        let tier = ["--dkv-endpoint=ipc:///d", "--enable-prefix-caching"];
        let named = parse(&[tier[0], tier[1], &first, &second]);
        // Without `dkv`, the tier itself is refused.
        #[cfg(feature = "dkv")]
        assert_eq!(validate_args(&named), Ok(()));
        let endpoints: Vec<String> = (named.dkv_decoder_share.into_iter())
            .map(|share| share.endpoint)
            .collect();
        assert_eq!(endpoints, ["tcp://10.0.0.1:5555", "tcp://10.0.0.2:5555"]);
        assert!(
            parse(&["--dkv-endpoint=ipc:///d"])
                .dkv_decoder_share
                .is_empty()
        );
        assert!(
            Args::try_parse_from([
                "engine-cli",
                "--model=/pp.m",
                "--weights-path=/w",
                "--served-model-name=m",
                &first
            ])
            .is_err()
        );
        let twice = validate_args(&parse(&[tier[0], tier[1], &first, &second, &first]));
        assert!(
            twice.is_err_and(|refusal| refusal.contains("twice")),
            "the same share twice"
        );
    }

    /// `--dkv-advertise-endpoint` takes a `tcp://` address, and only beside
    /// a dKV tier and an export, the one place a stage names its share.
    #[test]
    fn the_dkv_advertise_endpoint_is_a_tcp_address_beside_a_tier_and_an_export() {
        assert_eq!(
            parse(&["--dkv-endpoint=ipc:///d", "--disagg-export"]).dkv_advertise_endpoint,
            None
        );
        assert_eq!(
            parse(&[
                "--dkv-endpoint=ipc:///d",
                "--disagg-export",
                "--dkv-advertise-endpoint=tcp://[::1]:5556"
            ])
            .dkv_advertise_endpoint
            .as_deref(),
            Some("tcp://[::1]:5556")
        );
        for refused in [
            // No dKV tier.
            &[
                "--disagg-export",
                "--dkv-advertise-endpoint=tcp://[::1]:5556",
            ][..],
            // No export.
            &[
                "--dkv-endpoint=ipc:///d",
                "--dkv-advertise-endpoint=tcp://[::1]:5556",
            ],
            // Empty, or not dialable from another node.
            &[
                "--dkv-endpoint=ipc:///d",
                "--disagg-export",
                "--dkv-advertise-endpoint=",
            ],
            &[
                "--dkv-endpoint=ipc:///d",
                "--disagg-export",
                "--dkv-advertise-endpoint=ipc:///d",
            ],
            &[
                "--dkv-endpoint=ipc:///d",
                "--disagg-export",
                "--dkv-advertise-endpoint=tcp://",
            ],
        ] {
            let argv = [
                "engine-cli",
                "--model=/pp.m",
                "--weights-path=/w",
                "--served-model-name=m",
            ]
            .into_iter()
            .chain(refused.iter().copied());
            assert!(Args::try_parse_from(argv).is_err(), "{refused:?}");
        }
    }

    #[test]
    fn retrying_a_shed_presence_query_is_opt_in_and_needs_a_dkv_tier() {
        assert!(!parse(&["--dkv-endpoint=ipc:///d"]).dkv_retry_shed_presence);
        assert!(
            parse(&["--dkv-endpoint=ipc:///d", "--dkv-retry-shed-presence"])
                .dkv_retry_shed_presence
        );
        assert!(
            Args::try_parse_from([
                "engine-cli",
                "--model=/pp.m",
                "--weights-path=/w",
                "--served-model-name=m",
                "--dkv-retry-shed-presence",
            ])
            .is_err()
        );
    }

    #[test]
    fn a_follower_serves_a_dkv_tier_without_its_own_prefix_caching_flag() {
        let follower = validate_args(&parse(&[
            "--pp-nodes=2",
            "--pp-node-rank=1",
            "--pp-rendezvous=leader:29500",
            "--dkv-endpoint=ipc:///node1/dkv.sock",
        ]));
        // Allowed in a `dkv` build of engine-driver, which features unify.
        if let Err(error) = follower {
            assert!(error.contains("`dkv` feature"), "{error}");
        }
    }

    #[test]
    fn only_non_exporting_replicas_can_restart_in_place() {
        assert_eq!(validate_args(&parse(&["--pp-max-restarts=1"])), Ok(()));
        let error = validate_args(&parse(&["--pp-max-restarts=1", "--disagg-export"])).unwrap_err();
        assert!(error.contains("--pp-max-restarts"), "{error}");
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

    /// `--dkv-offload-peer-loads` is on unless set false, as on the complete
    /// engine, and is refused without a dKV tier to write back to.
    #[test]
    fn the_peer_writeback_switch_is_on_unless_set_false_and_needs_a_dkv_tier() {
        let tier = "--dkv-endpoint=ipc:///d";
        assert!(parse(&[]).dkv_offload_peer_loads);
        assert!(parse(&[tier, "--dkv-offload-peer-loads"]).dkv_offload_peer_loads);
        assert!(!parse(&[tier, "--dkv-offload-peer-loads=false"]).dkv_offload_peer_loads);
        assert!(
            Args::try_parse_from([
                "engine-cli",
                "--model=/pp.m",
                "--weights-path=/w",
                "--served-model-name=m",
                "--dkv-offload-peer-loads=false",
            ])
            .is_err()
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
        let args = Args::try_parse_from([
            "engine-cli",
            "--model=/pp.m",
            "--weights-path=/w",
            "--served-model-name=m",
        ])
        .expect("a bare launch parses");
        assert_eq!(var, "MACH_DKV_SEQUENCE_MAJOR_STRIPING");
        assert_eq!(
            args.dkv_sequence_major_striping, expected,
            "{var} should read {expected}"
        );
    }

    #[test]
    fn encoder_pulls_default_off() {
        let args = parse(&[]);
        assert_eq!(args.encoder_pull_timeout_ms, 0);
        assert_eq!(args.encoder_pull_concurrency, 16);
        assert_eq!(args.encoder_pull_stripes, 8);
        assert_eq!(validate_args(&args), Ok(()));
        assert_eq!(
            validate_args(&parse(&["--encoder-pull-timeout-ms=5000"])),
            Ok(())
        );
    }

    /// Required mode needs a positive pull timeout and concurrency, and it
    /// refuses images that need stage 0's tower: there is no required
    /// pipeline without that backstop.
    #[test]
    fn an_encoder_only_pipeline_needs_pulls_and_refuses_local_encodes() {
        let required = |extra: &[&str]| {
            let mut flags = vec!["--encoder-pull-mode=required"];
            flags.extend_from_slice(extra);
            validate_args(&parse(&flags))
        };
        assert!(required(&[]).is_err(), "required mode needs a pull timeout");
        assert!(
            required(&[
                "--encoder-pull-timeout-ms=5000",
                "--encoder-pull-concurrency=0"
            ])
            .is_err()
        );
        assert_eq!(required(&["--encoder-pull-timeout-ms=5000"]), Ok(()));
        let args = parse(&["--encoder-pull-mode=required"]);
        assert!(pipeline_media(&args, false).is_none());
        assert!(pipeline_media(&args, true).unwrap().is_encoder_only());
        assert!(!pipeline_media(&parse(&[]), true).unwrap().is_encoder_only());
    }

    /// A pipeline artifact may pull only: its first stage's vision graph is
    /// the one an encoder booted from the artifact runs.
    #[test]
    fn an_artifact_pipeline_validates_pulls() {
        let pulls = ["--encoder-pull-timeout-ms=5000"];
        assert_eq!(validate_args(&parse(&pulls)), Ok(()));
        let required = [
            "--encoder-pull-timeout-ms=5000",
            "--encoder-pull-mode=required",
        ];
        assert_eq!(validate_args(&parse(&required)), Ok(()));
        assert!(validate_args(&parse(&["--encoder-pull-mode=required"])).is_err());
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
        let media = || {
            MediaPreprocessor::new(
                multimodal::profile("minimax-m3").unwrap(),
                engine_core::test_models::MINIMAX_M3_MULTIMODAL_TOKENS,
                std::sync::Arc::new(
                    engine_core::media_ingest::test_support::FixedPreprocessor::new(16, (4, 4)),
                ),
                None,
            )
        };
        let hidden = Some(3072);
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
            let media =
                artifact_pulls(&parse(flags), media(), &artifact, hidden, &checkpoint).unwrap();
            assert_eq!(media.encoder_pulls(), reported, "{flags:?}");
        }
        let pulls = parse(&["--encoder-pull-timeout-ms=5000"]);
        let error = artifact_pulls(&pulls, media(), &artifact, None, &checkpoint)
            .err()
            .unwrap();
        assert!(error.contains("row width"), "{error}");
        fs::remove_dir_all(dir).unwrap();
        fs::remove_dir_all(checkpoint).unwrap();
    }

    /// Routers lay a pipeline artifact's media out by its `vision_config.json`
    /// as exported, keyed by the file's digest.
    #[test]
    fn a_pipeline_artifact_hands_routers_its_vision_config() {
        use engine_core::pipeline_artifact::{PipelineArtifact, test_support};

        let dir = test_support::write_artifact(
            &test_support::temp_artifact("pp-artifact-images"),
            &[("decoder", b"decoder mef"), ("vision", b"vision mef")],
            &serde_json::json!({}),
        );
        let exported = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../max/tests/tests/pipelines/testdata/minimax_m3_vision_metadata.json");
        let all: serde_json::Value = serde_json::from_slice(&fs::read(exported).unwrap()).unwrap();
        test_support::write_vision_config(&dir, &all["minimax_m3"]);
        let artifact = PipelineArtifact::load(&dir).unwrap();
        let (bytes, sha256) = router_vision_config(artifact.vision.as_ref().unwrap());
        assert_eq!(bytes, fs::read(dir.join("vision_config.json")).unwrap());
        assert_eq!(sha256, artifact.metadata.files["vision_config.json"]);
        fs::remove_dir_all(dir).unwrap();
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

    /// `flag` fails validation, naming the complete engine.
    fn assert_refused_on_a_pipeline(flag: &str) {
        let refused = format!("{flag} applies to a complete engine only");
        let error = validate_args(&parse(&[&format!("{flag}=1")])).unwrap_err();
        assert!(error.contains(&refused), "{error}");
    }

    #[test]
    fn the_fallback_eager_peak_flag_is_refused_on_a_pipeline() {
        assert_refused_on_a_pipeline("--fallback-eager-peak-bytes");
    }

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    #[test]
    fn the_device_resident_flag_is_refused_on_a_pipeline() {
        assert_refused_on_a_pipeline("--device-resident-bytes");
    }

    fn argv(args: &[&str]) -> Vec<String> {
        args.iter().map(|arg| (*arg).to_owned()).collect()
    }

    /// The Mammoth operator's launch: regular spellings, `--model-id` as the
    /// served name, an empty draft path, and the switches with no pipeline
    /// meaning, which are accepted and reported once.
    #[test]
    fn operator_arguments_parse_as_pipeline_arguments() {
        let operator = argv(&[
            "--model-id=m",
            "--address=0.0.0.0:50051",
            "--shutdown-timeout=160",
            "--model-mef-path=/pp.m",
            "--weights",
            "/w",
            "--spec-model-path=",
            "--devices=2,3",
            "--window=2",
            "--disagg-export",
            "--enable-chunked-prefill",
            "--no-sampler",
            "--device-graph-capture",
            "--no-sampler",
        ]);
        assert!(selected_with(&operator, |path| path == Path::new("/pp.m")));
        let args =
            Args::try_parse_from(std::iter::once("engine-cli".to_owned()).chain(operator)).unwrap();
        assert_eq!(args.model, Some(PathBuf::from("/pp.m")));
        assert_eq!(args.weights_path, Some(PathBuf::from("/w")));
        assert_eq!(args.spec_model_path(), None);
        assert_eq!(args.served_name(), "m");
        assert_eq!(args.devices, "2,3");
        assert_eq!(args.address, "0.0.0.0:50051");
        assert_eq!(args.window, 2);
        assert_eq!(args.shutdown_timeout, Some(160));
        assert!(args.disagg_export);
        assert_eq!(
            args.ignored(),
            [
                "--enable-chunked-prefill",
                "--no-sampler",
                "--device-graph-capture"
            ]
        );
        assert!(parse(&[]).ignored().is_empty());
    }

    #[test]
    fn a_served_name_wins_over_the_model_id_and_one_is_required() {
        assert_eq!(parse(&["--model-id=other"]).served_name(), "m");
        let unnamed =
            Args::try_parse_from(["engine-cli", "--model=/pp.m", "--weights-path=/w"]).unwrap();
        let error = validate_args(&unnamed).unwrap_err();
        assert!(error.contains("--served-model-name"), "{error}");
    }

    /// Only a staged pipeline artifact in `--model` (either spelling, the last
    /// one given) or a stage's bootstrap leaves the regular engine.
    #[test]
    fn only_a_staged_artifact_or_a_stage_selects_the_pipeline() {
        let staged = |path: &Path| path == Path::new("/pp.m");
        assert!(!selected_with(
            &argv(&["--model=/whole.m", "--weights=/w"]),
            staged
        ));
        assert!(!selected_with(&argv(&["--devices=0"]), staged));
        assert!(!selected_with(
            &argv(&["--model=/pp.m", "--model=/whole.m"]),
            staged
        ));
        assert!(selected_with(&argv(&["--model", "/pp.m"]), staged));
        assert!(selected_with(&argv(&["--model-mef-path=/pp.m"]), staged));
        assert!(selected_with(
            &argv(&["--pp-worker", "/run/worker-1.json"]),
            staged
        ));
    }

    /// Regular flags the pipeline does not serve fail to parse, so a typo or
    /// a sizing flag the artifact already carries is not swallowed.
    #[test]
    fn regular_flags_without_a_pipeline_meaning_are_errors() {
        for flag in ["--max-length=4096", "--max-batch-size=8", "--tp=2"] {
            assert!(
                Args::try_parse_from([
                    "engine-cli",
                    "--model=/pp.m",
                    "--weights-path=/w",
                    "--served-model-name=m",
                    flag,
                ])
                .is_err(),
                "{flag}"
            );
        }
    }

    #[test]
    fn an_unset_window_is_capped_by_the_active_request_cap() {
        assert_eq!(ticket_window(0, 16, 8), 8);
        assert_eq!(ticket_window(0, 2, 1), 1);
        assert_eq!(ticket_window(0, 16, 64), 16);
        assert_eq!(ticket_window(0, 1, 1), 1);
        assert_eq!(ticket_window(0, 64, 64), MAX_WINDOW);
        assert_eq!(ticket_window(1, 16, 8), 1);
        assert_eq!(ticket_window(4, 16, 8), 4);
    }

    /// An unset `--window` parses as 0, the default that asks for one ticket
    /// per stage; past `MAX_WINDOW` is refused.
    #[test]
    fn an_unset_window_parses_as_the_default_and_33_is_refused() {
        assert_eq!(parse(&[]).window, 0);
        assert_eq!(parse(&["--window=0"]).window, 0);
        assert_eq!(parse(&["--window=32"]).window, 32);
        assert!(
            Args::try_parse_from([
                "engine-cli",
                "--model=/pp.m",
                "--weights-path=/w",
                "--served-model-name=m",
                "--window=33"
            ])
            .is_err()
        );
    }

    /// The operator starts a deployed prefill through a staged `--model`, and
    /// every stage's dKV load flag reaches the pipeline from its launch.
    #[test]
    fn the_operator_reaches_every_dkv_load_flag() {
        let args = Args::try_parse_from([
            "engine-cli",
            "--model-id=m",
            "--address=0.0.0.0:50051",
            "--model=/pp.m",
            "--weights-path=/w",
            "--disagg-export",
            "--enable-prefix-caching",
            "--dkv-endpoint=ipc:///var/run/dkv/api.sock",
            "--dkv-retry-shed-presence",
            "--dkv-load-timeout-ms=1000",
            "--dkv-load-breaker-cooldown-ms",
            "1500",
            "--dkv-load-breaker-failure-threshold=5",
        ])
        .unwrap();
        assert!(args.dkv_retry_shed_presence);
        assert_eq!(args.dkv_load_bounds(), SET_BOUNDS);
    }

    #[test]
    fn an_exporting_replica_may_keep_prefix_caching_but_not_prefill_only() {
        let parse = |flags: &[&str]| {
            Args::try_parse_from(
                [
                    "engine-cli",
                    "--model=/pp.m",
                    "--weights-path=/w",
                    "--served-model-name=m",
                ]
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

    /// A node's GPUs go to its stages in order, a stage's worth at a time,
    /// and GPUs that leave a stage short are refused.
    #[test]
    fn a_nodes_gpus_group_into_its_stages() {
        let devices: Vec<String> = (0..8).map(|gpu| format!("GPU-{gpu}")).collect();
        let one = stage_groups(&devices[..2], 1).unwrap();
        assert_eq!(one, [["GPU-0"], ["GPU-1"]]);
        let four = stage_groups(&devices, 4).unwrap();
        assert_eq!(
            four,
            [
                ["GPU-0", "GPU-1", "GPU-2", "GPU-3"],
                ["GPU-4", "GPU-5", "GPU-6", "GPU-7"]
            ]
        );
        let refusal = stage_groups(&devices[..6], 4).unwrap_err();
        assert!(
            refusal.contains("6 GPUs, and each pipeline stage runs on 4"),
            "{refusal}"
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
