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
//! `mach-encoder`: runs one model's vision tower and serves its embeddings to
//! engines over the embedding-pull data plane.

use std::{net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

use clap::Parser;
use engine_encoder::{
    Counters, Job, Service, Waiting, drain,
    model::{EncoderModel, Tower},
    preprocess::Pipelines,
    router, serve_tower,
    store::Store,
};
use tokio::{
    net::TcpListener,
    sync::{Semaphore, mpsc},
};

/// The tower runs on device 0 of whatever devices the process sees: the
/// vision MEF names `gpu:0`, so pick the GPU with `CUDA_VISIBLE_DEVICES`.
#[derive(Clone, Parser)]
struct Args {
    /// The model whose tower this process runs: its registry id for a bare
    /// vision MEF; for a pipeline artifact, which states everything itself,
    /// only the name ensures must carry when `--served-model-name` is unset.
    #[arg(long)]
    model: String,
    /// The model name ensures must carry; defaults to `--model`.
    #[arg(long)]
    served_model_name: Option<String>,
    /// The checkpoint directory, or a file inside it.
    #[arg(long)]
    weights_path: PathBuf,
    /// The vision encoder MEF of the registry model `--model` names, or a
    /// pipeline artifact (`max export`'s `.m` directory) whose vision graph
    /// this process runs, bound from its plan and weight entry, with its
    /// images preprocessed by its `vision_preprocess` graphs.
    #[arg(long)]
    vision_mef_path: String,
    #[arg(long, default_value = "0.0.0.0:8090")]
    http_addr: String,
    /// `host:port` routers send releases to; required when `--http-addr`
    /// binds a wildcard address.
    #[arg(long)]
    advertise_http_addr: Option<String>,
    #[arg(long, default_value = "0.0.0.0:8091")]
    data_addr: String,
    /// `host:port` engines pull from; required when `--data-addr` binds a
    /// wildcard address.
    #[arg(long)]
    advertise_data_addr: Option<String>,
    #[arg(long, default_value_t = 1_073_741_824)]
    store_bytes: usize,
    /// How long an unpinned embedding stays pullable.
    #[arg(long, default_value_t = 60_000)]
    ttl_ms: u64,
    /// Upper bound on a pin, so a router that never releases cannot fill the
    /// store.
    #[arg(long, default_value_t = 600_000)]
    pin_ttl_ms: u64,
    /// Longest a pull waits for an encode in flight; keep it near the
    /// engines' `--encoder-pull-timeout-ms`.
    #[arg(long, default_value_t = 5_000)]
    encode_wait_ms: u64,
    /// Ensures preprocessed at once; one past this is a 503. Keep it near the
    /// engines' batch size, or the router's breaker sheds offload under load.
    #[arg(long, default_value_t = 16, value_parser = at_least_one)]
    max_inflight_ensures: usize,
    /// Clips decoded or awaiting their last tower job at once.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    max_inflight_video_decodes: u32,
    /// Enable segmented video after GPU validation (requires HEVC support).
    #[arg(long)]
    segmented_video: bool,
    /// `ensure_ready` requests held between arrival and reply, waiting for
    /// store room, the tower, or both; one past this is a 503 before its body
    /// is read.
    #[arg(long, default_value_t = 256, value_parser = at_least_one)]
    max_waiting_ensures: usize,
    /// Declared body bytes of the waiting `ensure_ready` requests, from their
    /// `Content-Length`; a request past this is a 503 before its body is read.
    #[arg(long, default_value_t = 4 << 30)]
    max_waiting_bytes: u64,
    /// The longest an `ensure_ready` request waits, whatever `wait_ms` it
    /// asks for.
    #[arg(long, default_value_t = 60_000)]
    max_ensure_wait_ms: u64,
    /// Images queued for the tower; one past this is rejected per item.
    #[arg(long, default_value_t = 64, value_parser = at_least_one)]
    encode_queue_depth: usize,
    /// Open data-plane connections; one past this is closed on accept. An
    /// engine holds at most its pull concurrency times its pull stripes (128
    /// at the defaults), idle connections included, so the default serves 8
    /// engines.
    #[arg(long, default_value_t = 1024, value_parser = at_least_one)]
    max_data_connections: usize,
    /// Registered host memory finished rows are copied into so engines can
    /// READ them over NIXL; `0` serves TCP only. It must cover the store plus
    /// rows evicted while a READ still holds them. Needs a build with the
    /// `rdma` feature and `MODULAR_NIXL_TRANSFER_BACKEND`.
    #[arg(long, default_value_t = 2 << 30)]
    #[cfg_attr(not(feature = "rdma"), allow(dead_code))]
    rdma_arena_bytes: usize,
    /// Ignored: it leased rows to version 3 pulls, which are retired. Kept so
    /// existing launch commands still parse.
    // TODO(zyang): remove once no launch command passes it.
    #[arg(long, hide = true)]
    rdma_lease_ms: Option<u64>,
    /// The longest an engine's read may hold rows through a media handle,
    /// whatever lease the router asks for.
    #[arg(long, default_value_t = 120_000)]
    #[cfg_attr(not(feature = "rdma"), allow(dead_code))]
    handle_lease_max_ms: u64,
    /// GPU memory on device 0 finished rows are copied into, device to device,
    /// so engines READ them without either side touching host memory; `0`
    /// serves host rows only.
    #[arg(long, default_value_t = 0)]
    #[cfg_attr(not(feature = "rdma"), allow(dead_code))]
    rdma_gpu_arena_bytes: usize,
    /// On SIGTERM or SIGINT once the listeners serve, how long to keep
    /// serving pulls and releases for rows already pinned, while refusing new
    /// ensures, before exiting. The process exits sooner once no ensure is
    /// still being admitted, nothing is pinned and no lease is held, and at
    /// once on a second signal. A signal before the listeners serve exits at
    /// once. The default fits a 30 s termination grace period after a 5 s
    /// preStop sleep, leaving 5 s before the kubelet's SIGKILL.
    #[arg(long, default_value_t = 20_000)]
    drain_timeout_ms: u64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    engine_rt::ensure_mojo_jit_lib_paths();
    tracing_subscriber::fmt()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();
    if args.rdma_lease_ms.is_some() {
        tracing::warn!("--rdma-lease-ms is ignored: version 3 pulls are retired");
    }
    let runtime = tokio::runtime::Runtime::new()?;
    let result = runtime.block_on(run(args));
    // An ensure still preprocessing on a blocking worker must not hold the
    // exit past the drain.
    runtime.shutdown_timeout(Duration::from_secs(1));
    result
}

/// SIGTERM and SIGINT, caught from creation on so neither kills the process.
struct ShutdownSignals {
    terminate: tokio::signal::unix::Signal,
    interrupt: tokio::signal::unix::Signal,
}

impl ShutdownSignals {
    fn new() -> std::io::Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        Ok(Self {
            terminate: signal(SignalKind::terminate())?,
            interrupt: signal(SignalKind::interrupt())?,
        })
    }

    async fn next(&mut self) {
        tokio::select! {
            _ = self.terminate.recv() => {},
            _ = self.interrupt.recv() => {},
        }
    }
}

/// `work`'s output, or `None` once a shutdown signal arrives first.
async fn or_shutdown<T>(signals: &mut ShutdownSignals, work: impl Future<Output = T>) -> Option<T> {
    tokio::select! {
        output = work => Some(output),
        () = signals.next() => None,
    }
}

/// Waits for a shutdown signal, then drains `service` until no row is pinned
/// or leased, `timeout` passes, or a second signal arrives.
async fn drain_on_signal(service: Arc<Service>, timeout: Duration, mut signals: ShutdownSignals) {
    signals.next().await;
    tokio::select! {
        _ = drain(&service, timeout) => {},
        () = signals.next() => {
            tracing::warn!(
                pinned = service.store.pinned(),
                "second shutdown signal; exiting without finishing the drain"
            );
        }
    }
}

fn at_least_one(value: &str) -> Result<usize, String> {
    match value.parse::<usize>() {
        Ok(0) => Err("must be at least 1".to_owned()),
        parsed => parsed.map_err(|e| e.to_string()),
    }
}

/// Whether `endpoint` is a `host:port` another machine can dial, by the rule
/// the router applies to the addresses this process advertises.
fn dialable(endpoint: &str) -> bool {
    let Some((host, port)) = endpoint.rsplit_once(':') else {
        return false;
    };
    let host = host.trim_start_matches('[').trim_end_matches(']');
    !host.is_empty()
        && port.parse::<u16>().is_ok_and(|port| port != 0)
        && host
            .parse::<std::net::IpAddr>()
            .map_or(true, |ip| !ip.is_unspecified())
}

/// The address peers should dial: the advertised one, or the bound one when it
/// is not a wildcard (an engine on another host would dial itself).
fn advertised(bound: SocketAddr, advertise: Option<String>, flag: &str) -> Result<String, String> {
    let addr = match advertise {
        Some(addr) => addr,
        None if bound.ip().is_unspecified() => {
            return Err(format!(
                "{bound} is a wildcard address; pass --{flag} with an address peers can reach"
            ));
        }
        None => bound.to_string(),
    };
    if dialable(&addr) {
        Ok(addr)
    } else {
        Err(format!("--{flag} {addr} is not a host:port peers can dial"))
    }
}

#[cfg(feature = "rdma")]
type RdmaHandle = Arc<embedding_pull::rdma::RdmaServer>;
/// A build without the `rdma` feature never has an arena to serve.
#[cfg(not(feature = "rdma"))]
type RdmaHandle = std::convert::Infallible;

/// The registered arena engines READ rows from, when this build and host have
/// one. Without it the encoder serves TCP only, which every engine can pull.
#[cfg(feature = "rdma")]
fn rdma(args: &Args) -> Option<RdmaHandle> {
    use embedding_pull::rdma::{Arena, DeviceMemory, RdmaServer, fabric};
    if args.rdma_arena_bytes == 0 {
        return None;
    }
    match fabric("mach-encoder").and_then(|f| {
        // Registered before the host arena and the metadata: peers load the
        // metadata once, and it must describe every region they READ.
        let device = match args.rdma_gpu_arena_bytes {
            0 => None,
            bytes => {
                let memory = DeviceMemory::alloc(0, bytes)?;
                let arena = Arena::over_vram(Arc::clone(&f), memory.base(), memory.len(), 0)?;
                Some((arena, memory))
            }
        };
        let arena = Arena::new(f, args.rdma_arena_bytes)?;
        RdmaServer::with_device(arena, device)
    }) {
        Ok(server) => {
            tracing::info!(
                arena_bytes = server.arena().capacity(),
                gpu_arena_bytes = server.device().map_or(0, |(a, _)| a.capacity()),
                "serving rows for media handle reads"
            );
            Some(server)
        }
        Err(error) => {
            tracing::warn!(%error, "RDMA unavailable; serving TCP pulls only");
            None
        }
    }
}

#[cfg(not(feature = "rdma"))]
fn rdma(_args: &Args) -> Option<RdmaHandle> {
    None
}

/// Mints media handles to the rows `rdma` serves, through a transport over its
/// fabric, built on the first ensure that asks for handles. Building it then
/// registers nothing new: both arenas registered before the metadata was
/// taken, so its handles carry metadata that describes every region they
/// name.
#[cfg(feature = "rdma")]
fn exporter(
    args: &Args,
    rdma: Option<&RdmaHandle>,
) -> Option<Arc<engine_encoder::handles::LazyExporter>> {
    use engine_disagg::{KvTransport, LocalRegion, MemKind, NixlTransport};
    use engine_encoder::handles::{Exporter, LazyExporter};
    let server = Arc::clone(rdma?);
    let fabric = Arc::clone(server.arena().fabric()?);
    let backend = fabric.active_plugin()?.to_owned();
    let (lease_max, wait_max) = (
        Duration::from_millis(args.handle_lease_max_ms),
        Duration::from_millis(args.encode_wait_ms),
    );
    let build = move || {
        let region = |arena: &embedding_pull::rdma::Arena, mem| {
            Ok::<_, String>(LocalRegion {
                addr: usize::try_from(arena.base_addr()).map_err(|e| e.to_string())?,
                len: arena.capacity(),
                mem,
                device: 0,
            })
        };
        let mut regions = vec![region(server.arena(), MemKind::Dram)?];
        if let Some((arena, _)) = server.device() {
            regions.push(region(arena, MemKind::Vram)?);
        }
        let transport = NixlTransport::over_regions(fabric, &regions)?;
        let mut agent = transport
            .local_agents()
            .into_iter()
            .next()
            .ok_or("the transport has no agent")?;
        agent.metadata = server.metadata().to_vec();
        Exporter::with_agent(Arc::new(transport), agent, lease_max, wait_max)
    };
    Some(Arc::new(LazyExporter::new(backend, Box::new(build))))
}

#[cfg(not(feature = "rdma"))]
fn exporter(
    _args: &Args,
    _rdma: Option<&RdmaHandle>,
) -> Option<Arc<engine_encoder::handles::LazyExporter>> {
    None
}

/// The store `args` size, before any arena is attached.
fn store(args: &Args) -> Store {
    Store::new(
        args.store_bytes,
        Duration::from_millis(args.ttl_ms),
        Duration::from_millis(args.pin_ttl_ms),
    )
}

fn with_arena(store: Store, rdma: Option<&RdmaHandle>) -> Store {
    match rdma {
        #[cfg(feature = "rdma")]
        Some(server) => {
            let store = store.with_arena(Arc::clone(server.arena()));
            match server.device() {
                Some((arena, memory)) => {
                    store.with_device_arena(Arc::clone(arena), Arc::clone(memory))
                }
                None => store,
            }
        }
        #[cfg(not(feature = "rdma"))]
        Some(never) => match *never {},
        None => store,
    }
}

async fn serve_data(
    data: TcpListener,
    store: Arc<Store>,
    limits: embedding_pull::ServeLimits,
    compat: [u8; 32],
    // Held for as long as the data plane runs: handles name its arenas.
    _rdma: Option<RdmaHandle>,
) -> std::io::Result<()> {
    embedding_pull::serve(data, store, limits, compat).await
}

fn serve_limits(args: &Args) -> embedding_pull::ServeLimits {
    embedding_pull::ServeLimits {
        max_connections: args.max_data_connections,
        ..embedding_pull::ServeLimits::with_encode_wait(Duration::from_millis(args.encode_wait_ms))
    }
}

/// Loads the tower on its own thread and serves it there with
/// [`serve_tower`], which marks `service` ready once a warm-up encode is
/// timed. Exits the process on any failure, a failed warm-up and a panic
/// included: a live process with no working tower answers 503 forever and is
/// never restarted.
fn spawn_tower(
    service: Arc<Service>,
    jobs: mpsc::Receiver<Job>,
    tower: Tower,
    weights_path: String,
    vision_mef_path: String,
) -> std::io::Result<()> {
    std::thread::Builder::new()
        .name("vision-encoder".into())
        .spawn(move || {
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut bridge = engine_rt::RuntimeBridge::new();
                if let Err(error) = bridge.initialize_vision_context(0) {
                    tracing::error!(%error, "vision runtime initialization failed");
                    std::process::exit(1);
                }
                let config = engine_core::Config {
                    weights_path,
                    vision_mef_path,
                    ..engine_core::Config::default()
                };
                let mut loaded = match &tower {
                    Tower::Artifact { plan, naming } => {
                        engine_rt::load_artifact_vision_encoder(&mut bridge, &config, plan, naming)
                    }
                    Tower::Registry(model) => {
                        engine_rt::load_vision_encoder(&mut bridge, &config, model, None)
                    }
                };
                if let Err(error) = serve_tower(&service, &mut bridge, loaded.encoder_mut(), jobs) {
                    tracing::error!(%error, "vision tower failed its warm-up encode");
                }
            }));
            if run.is_err() {
                tracing::error!("vision encoder thread panicked; exiting");
            }
            std::process::exit(1);
        })?;
    Ok(())
}

type StartupError = Box<dyn std::error::Error + Send + Sync>;

/// What startup hands the serving phase.
struct Started {
    service: Arc<Service>,
    http: TcpListener,
    data: TcpListener,
    serve_limits: embedding_pull::ServeLimits,
    rdma: Option<RdmaHandle>,
    drain_timeout: Duration,
}

/// Says why video stays off when `--segmented-video` and the bound video
/// pipeline disagree.
fn warn_on_segmented_video(pipelines: &Pipelines, segmented_video: bool) {
    let has_segmented_pipeline = pipelines.video.as_ref().is_some_and(|video| {
        matches!(
            video.pipeline(),
            engine_core::VideoPipeline::PerSegmentedClip(_)
        )
    });
    if segmented_video && (!cfg!(feature = "hevc") || !has_segmented_pipeline) {
        tracing::warn!(
            "segmented video stays off: --segmented-video requires an hevc build and a bound MiniMax-M3 segmented pipeline"
        );
    } else if !segmented_video && has_segmented_pipeline {
        tracing::warn!(
            "video is not offered: --segmented-video is off because segmented video is not yet GPU-validated"
        );
    }
}

/// Everything before serving: the RDMA arena, listeners, the model, its
/// compat digest and preprocessor, and the tower thread, which loads in the
/// background. Blocking steps run on blocking workers so a shutdown signal
/// can cut startup short.
async fn start(args: Args) -> Result<Started, StartupError> {
    let serve_limits = serve_limits(&args);
    let (rdma, exporter) = {
        let args = args.clone();
        tokio::task::spawn_blocking(move || {
            let rdma = rdma(&args);
            let exporter = exporter(&args, rdma.as_ref());
            (rdma, exporter)
        })
        .await?
    };
    let http = TcpListener::bind(&args.http_addr).await?;
    let data = TcpListener::bind(&args.data_addr).await?;
    let control_endpoint = advertised(
        http.local_addr()?,
        args.advertise_http_addr.clone(),
        "advertise-http-addr",
    )?;
    let data_endpoint = advertised(
        data.local_addr()?,
        args.advertise_data_addr.clone(),
        "advertise-data-addr",
    )?;
    // The media pipelines publish their pool sizes as they are built, which
    // needs the meter provider in place first. Its exporter needs this
    // runtime; installing is idempotent.
    engine_telemetry::prometheus::install_meter_provider()?;
    let EncoderModel {
        mef: vision_mef_path,
        tower,
        hidden,
        profile,
        pipelines,
        compat,
    } = {
        let (path, model) = (args.vision_mef_path.clone(), args.model.clone());
        let weights = args.weights_path.clone();
        tokio::task::spawn_blocking(move || engine_encoder::model::load(&path, &model, &weights))
            .await??
    };
    tracing::info!(
        vision_mef_path,
        artifact = matches!(tower, Tower::Artifact { .. }),
        hidden,
        "serving the vision tower"
    );
    warn_on_segmented_video(&pipelines, args.segmented_video);
    let checkpoint = engine_core::vision_compat::checkpoint_dir(&args.weights_path).to_path_buf();
    let store = Arc::new(with_arena(store(&args), rdma.as_ref()));
    let (queue, jobs) = mpsc::channel(args.encode_queue_depth);
    let service = Arc::new(Service {
        video: engine_encoder::video::VideoState::new(
            pipelines.video,
            args.max_inflight_video_decodes as usize,
        )
        .with_segmented_video(args.segmented_video),
        store,
        queue,
        preprocessor: pipelines.image,
        hidden,
        model: args.served_model_name.unwrap_or_else(|| args.model.clone()),
        data_endpoint,
        control_endpoint,
        ready: false.into(),
        counters: Counters::default(),
        inflight: Arc::new(Semaphore::new(args.max_inflight_ensures)),
        max_inflight: args.max_inflight_ensures,
        compat,
        draining: false.into(),
        exporter,
        profile: Some(profile),
        waiting: Waiting::new(
            args.max_waiting_ensures,
            args.max_waiting_bytes,
            Duration::from_millis(args.max_ensure_wait_ms),
        ),
        ready_counters: engine_encoder::ReadyCounters::default(),
        fetcher: Some(engine_encoder::url_fetcher_for(profile)),
    });
    spawn_tower(
        Arc::clone(&service),
        jobs,
        tower,
        checkpoint.to_string_lossy().into_owned(),
        vision_mef_path,
    )?;
    Ok(Started {
        service,
        http,
        data,
        serve_limits,
        rdma,
        drain_timeout: Duration::from_millis(args.drain_timeout_ms),
    })
}

async fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    // Registered before the tower thread initializes MAX, whose own handlers
    // then chain to these.
    let mut signals = ShutdownSignals::new()?;
    // Nothing is pinned before startup finishes, so a signal during it exits
    // without a drain. A blocking step still running is abandoned by `main`'s
    // runtime shutdown.
    let Some(started) = or_shutdown(&mut signals, start(args)).await else {
        tracing::info!("shutdown signal during startup; exiting");
        return Ok(());
    };
    let started = started.map_err(|error| error as Box<dyn std::error::Error>)?;
    let Started {
        service,
        http,
        data,
        serve_limits,
        rdma,
        drain_timeout,
    } = started;
    let store = Arc::clone(&service.store);
    let cleanup_store = Arc::clone(&store);
    let cleanup = async move {
        let mut interval = tokio::time::interval(Duration::from_secs(1));
        loop {
            interval.tick().await;
            cleanup_store.reap();
        }
    };
    let compat = service.compat;
    // The reaper and both planes stay up while the drain runs; the drain
    // finishing is what ends the process.
    tokio::select! {
        () = cleanup => {},
        () = drain_on_signal(Arc::clone(&service), drain_timeout, signals) => {},
        result = axum::serve(http, router(service)) => result?,
        result = serve_data(data, store, serve_limits, compat, rdma) => result?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;

    #[test]
    fn a_wildcard_bind_needs_an_advertised_address() {
        let wildcard: SocketAddr = "0.0.0.0:8091".parse().unwrap();
        assert!(advertised(wildcard, None, "advertise-data-addr").is_err());
        assert_eq!(
            advertised(
                wildcard,
                Some("encoder-0:8091".into()),
                "advertise-data-addr"
            )
            .unwrap(),
            "encoder-0:8091"
        );
        let local: SocketAddr = "10.0.0.5:8091".parse().unwrap();
        assert_eq!(
            advertised(local, None, "advertise-data-addr").unwrap(),
            "10.0.0.5:8091"
        );
        for bad in ["0.0.0.0:1", "nonsense", "encoder-0:0", "[::]:8091"] {
            assert!(
                advertised(wildcard, Some(bad.into()), "advertise-data-addr").is_err(),
                "{bad}"
            );
        }
    }

    /// A service with one entry pinned that nothing will release.
    fn pinned_service() -> Arc<Service> {
        let (queue, _jobs) = mpsc::channel(1);
        let store = Arc::new(Store::new(
            1 << 20,
            Duration::from_mins(1),
            Duration::from_mins(10),
        ));
        assert!(store.admit("held", 1, 4, |_| Ok(())).unwrap());
        Arc::new(Service {
            video: engine_encoder::video::VideoState::default(),
            store,
            queue,
            preprocessor: Arc::new(vision_preprocess::Preprocessor::new(
                multimodal::profile("gemma4").unwrap(),
                serde_json::from_str("{}").unwrap(),
            )),
            hidden: 4,
            model: "m".into(),
            data_endpoint: "127.0.0.1:8091".into(),
            control_endpoint: "127.0.0.1:8090".into(),
            ready: true.into(),
            draining: false.into(),
            counters: Counters::default(),
            inflight: Arc::new(Semaphore::new(1)),
            max_inflight: 1,
            compat: [0; 32],
            exporter: None,
            profile: multimodal::profile("gemma4"),
            waiting: Waiting::default(),
            ready_counters: engine_encoder::ReadyCounters::default(),
            fetcher: None,
        })
    }

    fn signal_self(signal: &str) {
        let status = std::process::Command::new("kill")
            .args([signal, &std::process::id().to_string()])
            .status()
            .unwrap();
        assert!(status.success());
    }

    /// One test for every signal case: tokio delivers a process signal to
    /// every listener, so parallel signal tests would see each other's.
    #[tokio::test]
    async fn shutdown_signals_end_startup_and_cut_drains_short() {
        a_signal_ends_a_blocked_startup().await;
        a_second_signal_cuts_the_drain_short().await;
    }

    async fn a_signal_ends_a_blocked_startup() {
        let mut signals = ShutdownSignals::new().unwrap();
        // Stands in for a MEF hash or NIXL setup that never finishes.
        let startup = std::future::pending::<()>();
        let killer = tokio::spawn(async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            signal_self("-TERM");
        });
        let ended =
            tokio::time::timeout(Duration::from_secs(5), or_shutdown(&mut signals, startup))
                .await
                .expect("the signal did not end startup");
        assert!(ended.is_none());
        killer.await.unwrap();
    }

    async fn a_second_signal_cuts_the_drain_short() {
        let service = pinned_service();
        let drain = tokio::spawn(drain_on_signal(
            Arc::clone(&service),
            Duration::from_mins(10),
            ShutdownSignals::new().unwrap(),
        ));
        signal_self("-TERM");
        tokio::time::timeout(Duration::from_secs(5), async {
            while !service.draining.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the first signal did not start the drain");
        assert!(!drain.is_finished());
        signal_self("-INT");
        tokio::time::timeout(Duration::from_secs(5), drain)
            .await
            .expect("the second signal did not end the drain")
            .unwrap();
        assert_eq!(service.store.pinned(), 1);
    }

    #[test]
    fn the_drain_deadline_defaults_inside_the_pod_grace_period() {
        let args = Args::try_parse_from([
            "mach-encoder",
            "--model",
            "m",
            "--weights-path",
            "w",
            "--vision-mef-path",
            "v",
        ])
        .unwrap();
        assert_eq!(args.drain_timeout_ms, 20_000);
    }

    #[test]
    fn zero_limits_are_refused_at_boot() {
        assert!(at_least_one("0").is_err());
        assert_eq!(at_least_one("16"), Ok(16));
    }
}
