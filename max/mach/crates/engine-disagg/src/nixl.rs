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
//! [`KvTransport`] over the process's shared NIXL fabric (`dkv-fabric`), which
//! dKV uses too, so each KV tensor registers once and both share one NIC
//! footprint.
//!
//! A read posts one NIXL request per part, each from the agent of the part's
//! local device to the exporter's agent of its remote device, with that
//! part's notification riding on it. A target accepts reads and delivers
//! notifications from an initiator whose metadata it never loaded, so nothing
//! flows from the importer to the exporter but the reads themselves.
//!
//! One worker thread per local device owns every import-side NIXL call on
//! that device's agent: cutting and posting its reads, polling their status,
//! and sending notifications. Agents run with strict thread sync, so any call
//! on the engine loop would wait behind a long post; the loop only queues work
//! and reads atomics. The part state machine is in [`crate::post`].
//!
//! Attachments stay warm: an exporter no read holds moves to a bounded idle
//! list rather than being dropped, so the next import from it does not reload
//! its metadata into every local agent.
//!
//! The same transport reads an encoder's embedding rows, VRAM or host memory,
//! into landings registered with [`KvTransport::register_local`]; an engine
//! with no P/D role builds one with [`NixlTransport::importer`].

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Condvar, Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use dkv_fabric::{
    DRAM_DEVICE_ID, Desc as FabricDesc, MemoryType, MultiHandle, RemoteRef, TransferOp,
    TransferPart, TransferStatus,
};
pub use dkv_fabric::{Fabric, FabricConfig, Topology};

use crate::{
    handle::DeviceAgent,
    layout::TransferLayout,
    post::{Bell, PartPhase, PartSlot, aggregate},
    transport::{
        Desc, KvTransport, LocalRegion, MemKind, PeerId, PeerSpec, ReadMemory, ReadOptions,
        ReadPart, TrafficClass, TransferId, TransferState,
    },
};

/// Idle attachments kept warm. A PP8 exporter is eight instances' worth of
/// agents, and encoders share the list when this transport also reads their
/// rows, so it holds several prefill nodes plus an encoder pool's churn.
const IDLE_PEER_CAP: usize = 128;

/// `address_range(device, addr)`: the base and length of the CUDA allocation
/// holding `addr` on that ordinal.
pub type AddressRange = Arc<dyn Fn(u32, usize) -> Result<(usize, usize), String> + Send + Sync>;

fn memory_type(kind: MemKind) -> MemoryType {
    match kind {
        MemKind::Vram => MemoryType::Vram,
        MemKind::Dram => MemoryType::Dram,
    }
}

/// How long a worker with requests in flight sleeps between status polls.
const POLL_INTERVAL: Duration = Duration::from_micros(200);

/// What a worker needs of an attached peer, shared so a queued read keeps it
/// alive past a detach.
struct PeerShared {
    /// One hold per peer device, in TP order.
    remotes: Vec<RemoteRef>,
    /// Each peer device's CUDA ordinal on its own host.
    device_ids: Vec<u64>,
    /// Per peer device, the sorted addresses where its registered regions begin.
    region_starts: Vec<Vec<usize>>,
}

struct Peer {
    instance: Vec<u8>,
    shared: Arc<PeerShared>,
    /// Zero while the peer waits in the idle list.
    refs: usize,
}

#[derive(Default)]
struct PeerTable {
    peers: HashMap<PeerId, Peer>,
    /// Peers no read holds, oldest first.
    idle: VecDeque<PeerId>,
}

impl PeerTable {
    /// Takes one more hold on the attachment `peer` already has, reviving it
    /// from the idle list.
    fn revive(&mut self, peer: &PeerSpec<'_>) -> Option<PeerId> {
        let (&id, entry) = self.peers.iter_mut().find(|(_, p)| {
            p.instance == peer.instance
                && p.shared.device_ids.len() == peer.devices.len()
                && p.shared
                    .device_ids
                    .iter()
                    .zip(peer.devices)
                    .all(|(&id, agent)| id == agent.device_id)
        })?;
        if entry.refs == 0 {
            self.idle.retain(|&idle| idle != id);
        }
        entry.refs += 1;
        Some(id)
    }
}

/// One device's read, as a worker posts it.
struct PostJob {
    slot: Arc<PartSlot>,
    peer: Arc<PeerShared>,
    part: ReadPart,
    /// Empty for none.
    notification: Vec<u8>,
    post_by: Instant,
    queued: Instant,
    options: ReadOptions,
}

struct Notice {
    peer: Arc<PeerShared>,
    message: Vec<u8>,
}

#[derive(Default)]
struct WorkQueue {
    posts: VecDeque<PostJob>,
    notices: VecDeque<Notice>,
    shutdown: bool,
    /// Reads queued or being posted, including the worker's local batch.
    depth: usize,
}

/// A local device's post worker: its queue, and the thread draining it.
struct Worker {
    queue: Mutex<WorkQueue>,
    wake: Condvar,
    index: usize,
}

impl Worker {
    fn push_post(&self, job: PostJob) {
        let mut queue = self.queue.lock().expect("nixl worker queue poisoned");
        queue.posts.push_back(job);
        queue.depth += 1;
        // Publish under the queue lock so a concurrent dequeue cannot record
        // an older depth after this enqueue.
        engine_telemetry::metrics::record_disagg_post_queue_depth(self.index, queue.depth as u64);
        drop(queue);
        self.wake.notify_one();
    }

    fn push_notice(&self, notice: Notice) {
        self.queue
            .lock()
            .expect("nixl worker queue poisoned")
            .notices
            .push_back(notice);
        self.wake.notify_one();
    }
}

/// The posting thread of one local device.
struct DeviceWorker {
    shared: Arc<Worker>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for DeviceWorker {
    fn drop(&mut self) {
        self.shared
            .queue
            .lock()
            .expect("nixl worker queue poisoned")
            .shutdown = true;
        self.shared.wake.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Releasing a hold takes the fabric's remote registry, which a load holds for
/// as long as a stalled first contact lasts. So evicted peers are dropped on a
/// thread of their own, never under the peer table's lock or on the engine
/// loop. Dropping it drains what is queued, so every hold is gone before the
/// transport is.
struct Releaser {
    queue: Option<mpsc::Sender<Peer>>,
    thread: Option<JoinHandle<()>>,
}

impl Releaser {
    fn spawn() -> Result<Self, String> {
        let (queue, evicted) = mpsc::channel::<Peer>();
        let thread = std::thread::Builder::new()
            .name("nixl-release".to_owned())
            .spawn(move || evicted.iter().for_each(drop))
            .map_err(|err| format!("spawning the peer release thread: {err}"))?;
        Ok(Self {
            queue: Some(queue),
            thread: Some(thread),
        })
    }

    fn release(&self, peer: Peer) {
        // A send fails only once the thread is gone; the peer then drops here.
        if let Some(queue) = &self.queue {
            let _ = queue.send(peer);
        }
    }
}

impl Drop for Releaser {
    fn drop(&mut self) {
        drop(self.queue.take());
        // Drain holds before destroying the fabric; a stalled registry load
        // can delay this join even though eviction itself returns promptly.
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// What a worker thread owns.
struct WorkerContext {
    device: u32,
    fabric: Arc<Fabric>,
    /// This device's registered VRAM region starts, sorted. Landings
    /// registered after the worker started append theirs.
    local_regions: Arc<RwLock<Vec<usize>>>,
    worker: Arc<Worker>,
}

impl WorkerContext {
    fn run(&self) {
        let mut inflight: Vec<(Arc<PartSlot>, MultiHandle)> = Vec::new();
        let mut posts: VecDeque<PostJob> = VecDeque::new();
        loop {
            let notice = {
                let mut queue = self
                    .worker
                    .queue
                    .lock()
                    .expect("nixl worker queue poisoned");
                loop {
                    if queue.shutdown {
                        for job in posts.drain(..).chain(queue.posts.drain(..)) {
                            job.slot.cancel();
                        }
                        queue.depth = 0;
                        engine_telemetry::metrics::record_disagg_post_queue_depth(
                            self.worker.index,
                            0,
                        );
                        return;
                    }
                    posts.append(&mut queue.posts);
                    if !posts.is_empty() || !queue.notices.is_empty() {
                        break;
                    }
                    if inflight.is_empty() {
                        queue = self
                            .worker
                            .wake
                            .wait(queue)
                            .expect("nixl worker queue poisoned");
                    } else {
                        // Status polling is this thread's job, so it wakes by
                        // the clock while anything is in flight.
                        queue = self
                            .worker
                            .wake
                            .wait_timeout(queue, POLL_INTERVAL)
                            .expect("nixl worker queue poisoned")
                            .0;
                        break;
                    }
                }
                queue.notices.pop_front()
            };
            if let Some(job) = posts.pop_front() {
                self.post(job, &mut inflight);
                let mut queue = self
                    .worker
                    .queue
                    .lock()
                    .expect("nixl worker queue poisoned");
                queue.depth -= 1;
                engine_telemetry::metrics::record_disagg_post_queue_depth(
                    self.worker.index,
                    queue.depth as u64,
                );
            }
            Self::poll_reads(&mut inflight);
            // A notice can block on a dead peer. Poll completed reads before
            // another notice or post can block this worker.
            if let Some(notice) = notice {
                if let Err(err) =
                    self.fabric
                        .notify(self.device, &notice.peer.remotes[0], &notice.message)
                {
                    tracing::debug!("could not send a KV notice: {err}");
                }
                Self::poll_reads(&mut inflight);
            }
        }
    }

    fn poll_reads(inflight: &mut Vec<(Arc<PartSlot>, MultiHandle)>) {
        inflight.retain(|(slot, handle)| match handle.status() {
            Ok(TransferStatus::Pending) => true,
            Ok(TransferStatus::Completed) => {
                slot.done();
                false
            }
            Ok(TransferStatus::Failed) | Err(_) => {
                slot.fail("a device's NIXL read failed");
                false
            }
        });
    }

    fn post(&self, job: PostJob, inflight: &mut Vec<(Arc<PartSlot>, MultiHandle)>) {
        let began = Instant::now();
        if !job.slot.begin_post() {
            return;
        }
        if began > job.post_by {
            job.slot.expire();
            return;
        }
        let part = &job.part;
        let ReadMemory { local, remote } = job.options.memory;
        // Region starts are VRAM allocation boundaries; host memory is cut at
        // none of them.
        let local_regions = self
            .local_regions
            .read()
            .expect("nixl local regions poisoned");
        let local_cuts: &[usize] = match local {
            MemKind::Vram => &local_regions,
            MemKind::Dram => &[],
        };
        let remote_cuts: &[usize] = match remote {
            MemKind::Vram => &job.peer.region_starts[part.remote_device],
            MemKind::Dram => &[],
        };
        let mut descs = Vec::with_capacity(part.descs.len());
        for desc in &part.descs {
            cut_at_regions(desc, local_cuts, remote_cuts, &mut descs);
        }
        drop(local_regions);
        let remote_device_id = match remote {
            MemKind::Vram => job.peer.device_ids[part.remote_device],
            MemKind::Dram => DRAM_DEVICE_ID,
        };
        // One split per part, so each device's request carries its own
        // notification and the exporter can count distinct devices.
        let posted = self.fabric.post_split(
            TransferOp::Read,
            &[TransferPart {
                local_device: self.device,
                local_mem: memory_type(local),
                remote: &job.peer.remotes[part.remote_device],
                remote_mem: memory_type(remote),
                remote_device_id,
                descs: &descs,
            }],
            (!job.notification.is_empty()).then_some(job.notification.as_slice()),
        );
        let post_ms = began.elapsed().as_secs_f64() * 1e3;
        let wait_ms = began.duration_since(job.queued).as_secs_f64() * 1e3;
        let class = job.options.class.label();
        engine_telemetry::metrics::record_disagg_post(class, wait_ms, post_ms, descs.len());
        if post_ms >= SLOW_POST_MS {
            tracing::info!(
                device = self.device,
                class,
                queue_wait_ms = wait_ms,
                post_ms,
                descriptors = descs.len(),
                "slow post on a device worker"
            );
        }
        match posted {
            Ok(handle) => {
                job.slot.posted();
                inflight.push((job.slot, handle));
            }
            Err(err) => job
                .slot
                .fail(format!("posting the device {} read: {err}", self.device)),
        }
    }
}

/// A post at least this slow is logged.
const SLOW_POST_MS: f64 = 100.0;

/// Reads exported VRAM, or a peer's host memory, through `dkv-fabric`.
pub struct NixlTransport {
    agents: Vec<DeviceAgent>,
    peers: Mutex<PeerTable>,
    idle_cap: usize,
    /// One part slot per device of each queued or posted read.
    reads: Mutex<HashMap<TransferId, Vec<Arc<PartSlot>>>>,
    workers: Vec<DeviceWorker>,
    /// Drops evicted peers' holds off the caller's thread.
    releaser: Releaser,
    /// Each worker's VRAM region starts, which [`Self::register_local`]
    /// appends to.
    local_regions: Vec<Arc<RwLock<Vec<usize>>>>,
    /// Where a landing's CUDA allocations begin.
    address_range: AddressRange,
    next_id: AtomicU64,
    /// Declared last, so it drops last: the peers' holds, the workers and the
    /// releaser's queued evictions all go while the fabric, and with it the
    /// device contexts its registrations need, is still alive.
    fabric: Arc<Fabric>,
}

impl NixlTransport {
    /// Registers the KV memory in `layout` with `fabric`, one CUDA allocation
    /// per NIXL region, then takes each device agent's metadata, so a handle
    /// describes memory its reader can address.
    ///
    /// # Errors
    /// A description of the registration or metadata failure.
    pub fn new(fabric: Arc<Fabric>, layout: &TransferLayout) -> Result<Self, String> {
        Self::with_address_lookup(fabric, layout, Arc::new(cuda_address_range))
    }

    /// [`with_address_range`](Self::with_address_range) with a lookup the
    /// transport keeps, so [`KvTransport::register_local`] registers landings
    /// by the same allocations.
    ///
    /// # Errors
    /// As [`with_address_range`](Self::with_address_range).
    pub fn with_address_lookup(
        fabric: Arc<Fabric>,
        layout: &TransferLayout,
        address_range: AddressRange,
    ) -> Result<Self, String> {
        Self::over_kv(fabric, layout, &*Arc::clone(&address_range), address_range)
    }

    /// A transport that only reads: no KV memory registers, and its agents'
    /// metadata names nothing a peer could read. Landings register later,
    /// through [`KvTransport::register_local`]. For an engine with no P/D
    /// role that reads an encoder's rows.
    ///
    /// # Errors
    /// A fabric with no transport backend, or a failed metadata read.
    pub fn importer(fabric: Arc<Fabric>) -> Result<Self, String> {
        Self::importer_with_address_range(fabric, Arc::new(cuda_address_range))
    }

    /// [`importer`](Self::importer) with the CUDA allocation lookup a VRAM
    /// landing registers by supplied by the caller (tests).
    ///
    /// # Errors
    /// As [`importer`](Self::importer).
    pub fn importer_with_address_range(
        fabric: Arc<Fabric>,
        address_range: AddressRange,
    ) -> Result<Self, String> {
        if fabric.active_plugin().is_none() {
            return Err("the NIXL fabric has no transport backend".to_owned());
        }
        let starts = vec![Vec::new(); fabric.devices().len()];
        Self::build(fabric, starts, address_range)
    }

    /// A transport that exports `regions`, memory outside any KV layout such
    /// as an encoder's arenas of embedding rows, and reads nothing of its own.
    /// Each region registers for peers before the agents' metadata is taken,
    /// so a handle minted from it describes memory its reader can address;
    /// VRAM registers one region per CUDA allocation, as KV memory does.
    ///
    /// # Errors
    /// A fabric with no transport backend, a region on a device the fabric
    /// does not serve, or a failed registration or metadata read.
    pub fn over_regions(fabric: Arc<Fabric>, regions: &[LocalRegion]) -> Result<Self, String> {
        Self::over_regions_with_address_range(fabric, regions, Arc::new(cuda_address_range))
    }

    /// [`over_regions`](Self::over_regions) with the CUDA allocation lookup
    /// supplied by the caller (tests).
    ///
    /// # Errors
    /// As [`over_regions`](Self::over_regions).
    pub fn over_regions_with_address_range(
        fabric: Arc<Fabric>,
        regions: &[LocalRegion],
        address_range: AddressRange,
    ) -> Result<Self, String> {
        if fabric.active_plugin().is_none() {
            return Err("the NIXL fabric has no transport backend".to_owned());
        }
        let mut region_starts = vec![Vec::new(); fabric.devices().len()];
        for &LocalRegion {
            addr,
            len,
            mem,
            device,
        } in regions
        {
            match mem {
                MemKind::Dram => fabric
                    .ensure_dram_registered(addr, len)
                    .map_err(|err| format!("registering host memory for peers: {err}"))?,
                MemKind::Vram => {
                    let (Some(&ordinal), Some(cuts)) =
                        (fabric.devices().get(device), region_starts.get_mut(device))
                    else {
                        return Err(format!("no local device {device}"));
                    };
                    let starts = allocation_starts(addr, len, &|a| address_range(ordinal, a))
                        .map_err(|err| format!("memory on device {ordinal}: {err}"))?;
                    let mut lo = addr;
                    for hi in starts.iter().copied().chain([addr + len]) {
                        fabric
                            .ensure_vram_registered(ordinal, lo, hi - lo)
                            .map_err(|err| {
                                format!("registering memory on device {ordinal}: {err}")
                            })?;
                        lo = hi;
                    }
                    cuts.extend(starts);
                    cuts.sort_unstable();
                    cuts.dedup();
                }
            }
        }
        Self::build(fabric, region_starts, address_range)
    }

    /// [`new`](Self::new) with the CUDA allocation lookup supplied by the
    /// caller (tests): `address_range(device, addr)` is the base and length of
    /// the allocation holding `addr` on that CUDA ordinal.
    ///
    /// MLRT's VMM arena backs one buffer with a separate `cuMemCreate` per
    /// granule, and UCX exports one CUDA allocation per region: its `cuda_ipc`
    /// transport maps only the allocation holding a region's start, so a read
    /// past the first granule of a region spanning several lands wrong bytes
    /// or fails. Each allocation therefore registers as its own region, the
    /// handle lists where they begin ([`DeviceAgent::region_starts`]), and a
    /// read cuts every descriptor at both sides' boundaries.
    ///
    /// For an arena layout the arena is what registers, before the agents'
    /// metadata is taken: the leaf units overlap one another, and a range
    /// registered after the metadata went out is unreachable by peers that took
    /// it. The units are not registered on their own.
    ///
    /// The lookup is borrowed for construction only, so a VRAM landing on this
    /// transport is refused; use
    /// [`with_address_lookup`](Self::with_address_lookup) for one.
    ///
    /// # Errors
    /// As [`new`](Self::new), plus KV memory that cannot be registered or that
    /// dKV already registered as one region across allocations.
    pub fn with_address_range(
        fabric: Arc<Fabric>,
        layout: &TransferLayout,
        address_range: &dyn Fn(u32, usize) -> Result<(usize, usize), String>,
    ) -> Result<Self, String> {
        Self::over_kv(
            fabric,
            layout,
            address_range,
            Arc::new(|_, _| {
                Err(
                    "this transport has no address lookup for landings; build it \
                     with_address_lookup"
                        .to_owned(),
                )
            }),
        )
    }

    /// Registers `layout`'s KV memory by `address_range`, and keeps
    /// `landings` for the landings registered later.
    fn over_kv(
        fabric: Arc<Fabric>,
        layout: &TransferLayout,
        address_range: &dyn Fn(u32, usize) -> Result<(usize, usize), String>,
        landings: AddressRange,
    ) -> Result<Self, String> {
        let devices = fabric.devices().to_vec();
        if devices.len() != layout.devices() {
            return Err(format!(
                "the fabric serves {} devices, the KV layout {}",
                devices.len(),
                layout.devices()
            ));
        }
        if fabric.active_plugin().is_none() {
            return Err("the NIXL fabric has no transport backend".to_owned());
        }
        layout.validate_arenas()?;
        let mut region_starts = vec![Vec::new(); devices.len()];
        for (d, &device) in devices.iter().enumerate() {
            let mut ranges: Vec<(usize, usize)> = if layout.has_arena() {
                vec![(layout.arenas[d].ptr, layout.arenas[d].len)]
            } else {
                layout
                    .groups
                    .iter()
                    .map(|group| (group.bases[d], group.tensor_bytes))
                    .collect()
            };
            ranges.sort_unstable();
            ranges.dedup();
            for (addr, len) in ranges {
                let starts = allocation_starts(addr, len, &|a| address_range(device, a))
                    .map_err(|err| format!("KV memory on device {device}: {err}"))?;
                if !starts.is_empty() && fabric.is_vram_registered(device, addr, len) {
                    return Err(format!(
                        "the KV memory at {addr:#x} on device {device} spans {} CUDA \
                         allocations (MLRT's VMM arena) but is already registered as one \
                         region on this fabric (dKV registers it so); a GPU-to-GPU read needs \
                         one region per allocation. Build the transport on a fabric of its own, \
                         or set MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM=0",
                        starts.len() + 1
                    ));
                }
                let mut lo = addr;
                for hi in starts.iter().copied().chain([addr + len]) {
                    fabric
                        .ensure_vram_registered(device, lo, hi - lo)
                        .map_err(|err| format!("registering KV on device {device}: {err}"))?;
                    lo = hi;
                }
                region_starts[d].extend(starts);
            }
            region_starts[d].sort_unstable();
        }
        Self::build(fabric, region_starts, landings)
    }

    /// The agents and post workers over `fabric`, whose devices' registered
    /// VRAM regions begin at `region_starts`.
    fn build(
        fabric: Arc<Fabric>,
        region_starts: Vec<Vec<usize>>,
        address_range: AddressRange,
    ) -> Result<Self, String> {
        let devices = fabric.devices().to_vec();
        let agents = devices
            .iter()
            .zip(&region_starts)
            .map(|(&device, starts)| {
                Ok(DeviceAgent {
                    name: fabric.agent_name(device).to_owned(),
                    metadata: fabric
                        .local_metadata(device)
                        .map_err(|err| format!("metadata of device {device}: {err}"))?,
                    device_id: u64::from(device),
                    region_starts: starts.iter().map(|&a| a as u64).collect(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let local_regions: Vec<Arc<RwLock<Vec<usize>>>> = region_starts
            .into_iter()
            .map(|starts| Arc::new(RwLock::new(starts)))
            .collect();
        let workers = devices
            .iter()
            .zip(&local_regions)
            .enumerate()
            .map(|(index, (&device, starts))| {
                let shared = Arc::new(Worker {
                    queue: Mutex::new(WorkQueue::default()),
                    wake: Condvar::new(),
                    index,
                });
                let context = WorkerContext {
                    device,
                    fabric: Arc::clone(&fabric),
                    local_regions: Arc::clone(starts),
                    worker: Arc::clone(&shared),
                };
                // The worker records the queue-depth gauge; keep it in the
                // telemetry scope of a test that built the transport.
                let telemetry = engine_telemetry::test_scope::current_handle();
                let thread = std::thread::Builder::new()
                    .name(format!("kv-post-{device}"))
                    .spawn(move || {
                        let _telemetry =
                            telemetry.map(engine_telemetry::test_scope::TelemetryHandle::enter);
                        context.run();
                    })
                    .map_err(|err| format!("spawning the device {device} post worker: {err}"))?;
                Ok(DeviceWorker {
                    shared,
                    thread: Some(thread),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            fabric,
            agents,
            peers: Mutex::new(PeerTable::default()),
            idle_cap: IDLE_PEER_CAP,
            reads: Mutex::new(HashMap::new()),
            workers,
            releaser: Releaser::spawn()?,
            local_regions,
            address_range,
            next_id: AtomicU64::new(1),
        })
    }

    /// Keep at most `cap` idle exporter attachments warm.
    #[must_use]
    pub fn with_idle_peer_cap(mut self, cap: usize) -> Self {
        self.idle_cap = cap;
        self
    }

    fn next(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }
}

impl KvTransport for NixlTransport {
    fn backend(&self) -> String {
        self.fabric.active_plugin().unwrap_or("none").to_owned()
    }

    fn local_agents(&self) -> Vec<DeviceAgent> {
        self.agents.clone()
    }

    fn attach(&self, peer: &PeerSpec<'_>) -> Result<PeerId, String> {
        self.attach_as(peer, TrafficClass::Kv)
    }

    fn attach_as(&self, peer: &PeerSpec<'_>, class: TrafficClass) -> Result<PeerId, String> {
        let began = Instant::now();
        let record = |warm| {
            engine_telemetry::metrics::record_disagg_peer_attach(
                class.label(),
                began.elapsed().as_secs_f64() * 1e3,
                warm,
            );
        };
        if let Some(id) = self.peers.lock().expect("nixl peers poisoned").revive(peer) {
            record(true);
            return Ok(id);
        }
        // Loaded without the table's lock: a first contact can stall for about
        // a minute on EFA, and the engine loop attaches, detaches and notifies
        // other peers through that lock meanwhile.
        //
        // A restarted peer reuses its agent names with new bytes; the fabric
        // reloads it under the live name, so a fresh instance needs nothing
        // more here. Its predecessor's idle entry, which no read can name
        // again, ages out of the idle list.
        let remotes = peer
            .devices
            .iter()
            .map(|agent| {
                self.fabric
                    .load_remote(&agent.metadata)
                    .map_err(|err| format!("loading peer agent {}: {err}", agent.name))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut table = self.peers.lock().expect("nixl peers poisoned");
        // Another attach of the same instance may have loaded it meanwhile.
        // Keep its entry; this load's holds go when `remotes` drops, and the
        // fabric counts holds by name, so the winner's stay.
        if let Some(id) = table.revive(peer) {
            drop(table);
            drop(remotes);
            record(true);
            return Ok(id);
        }
        let id = PeerId(self.next());
        table.peers.insert(
            id,
            Peer {
                instance: peer.instance.to_vec(),
                shared: Arc::new(PeerShared {
                    remotes,
                    device_ids: peer.devices.iter().map(|agent| agent.device_id).collect(),
                    region_starts: peer
                        .devices
                        .iter()
                        .map(|agent| {
                            let mut starts: Vec<usize> = agent
                                .region_starts
                                .iter()
                                .filter_map(|&a| usize::try_from(a).ok())
                                .collect();
                            starts.sort_unstable();
                            starts
                        })
                        .collect(),
                }),
                refs: 1,
            },
        );
        drop(table);
        record(false);
        Ok(id)
    }

    fn attach_warm(&self, peer: &PeerSpec<'_>, class: TrafficClass) -> Option<PeerId> {
        let began = Instant::now();
        let id = self
            .peers
            .lock()
            .expect("nixl peers poisoned")
            .revive(peer)?;
        engine_telemetry::metrics::record_disagg_peer_attach(
            class.label(),
            began.elapsed().as_secs_f64() * 1e3,
            true,
        );
        Some(id)
    }

    fn detach(&self, peer: PeerId) {
        let mut guard = self.peers.lock().expect("nixl peers poisoned");
        let table = &mut *guard;
        let Some(entry) = table.peers.get_mut(&peer) else {
            return;
        };
        entry.refs -= 1;
        if entry.refs > 0 {
            return;
        }
        // Keep the holds, and so the loaded remote, for the next read from
        // this exporter. Evicting the oldest idle peer drops its holds, which
        // invalidates the remote once nothing else holds it.
        table.idle.push_back(peer);
        let mut evicted = Vec::new();
        while table.idle.len() > self.idle_cap {
            if let Some(oldest) = table.idle.pop_front() {
                evicted.extend(table.peers.remove(&oldest));
            }
        }
        drop(guard);
        for peer in evicted {
            self.releaser.release(peer);
        }
    }

    fn post_read(
        &self,
        peer: PeerId,
        parts: Vec<ReadPart>,
        notifications: Vec<Vec<u8>>,
        post_by: Instant,
    ) -> Result<TransferId, String> {
        self.post_read_as(peer, parts, notifications, post_by, ReadOptions::default())
    }

    fn post_read_as(
        &self,
        peer: PeerId,
        parts: Vec<ReadPart>,
        notifications: Vec<Vec<u8>>,
        post_by: Instant,
        options: ReadOptions,
    ) -> Result<TransferId, String> {
        if parts.len() != notifications.len() {
            return Err("a read needs one notification per part".to_owned());
        }
        let shared = {
            let table = self.peers.lock().expect("nixl peers poisoned");
            match table.peers.get(&peer) {
                Some(entry) if entry.refs > 0 => Arc::clone(&entry.shared),
                _ => return Err("read from a detached peer".to_owned()),
            }
        };
        if parts.iter().any(|part| {
            part.local_device >= self.workers.len() || part.remote_device >= shared.remotes.len()
        }) {
            return Err("a read names a device neither engine has".to_owned());
        }
        let queued = Instant::now();
        let bell = Arc::new(Bell::default());
        let slots: Vec<Arc<PartSlot>> = parts
            .iter()
            .map(|_| PartSlot::rung_by(Arc::clone(&bell)))
            .collect();
        // Registered before queueing, so a state query never misses a read a
        // worker is already posting.
        let id = TransferId(self.next());
        self.reads
            .lock()
            .expect("nixl reads poisoned")
            .insert(id, slots.clone());
        for ((part, notification), slot) in parts.into_iter().zip(notifications).zip(slots) {
            let worker = &self.workers[part.local_device].shared;
            worker.push_post(PostJob {
                slot,
                peer: Arc::clone(&shared),
                part,
                notification,
                post_by,
                queued,
                options,
            });
        }
        Ok(id)
    }

    fn register_local(&self, region: LocalRegion) -> Result<(), String> {
        let LocalRegion {
            addr,
            len,
            mem,
            device,
        } = region;
        match mem {
            MemKind::Dram => self
                .fabric
                .ensure_local_dram_registered(addr, len)
                .map_err(|err| format!("registering a host landing: {err}")),
            MemKind::Vram => {
                let (Some(&ordinal), Some(cuts)) = (
                    self.fabric.devices().get(device),
                    self.local_regions.get(device),
                ) else {
                    return Err(format!("no local device {device}"));
                };
                // One region per CUDA allocation, as the KV registers, so a
                // landing that spans VMM granules reads right on UCX too.
                let starts = allocation_starts(addr, len, &|a| (self.address_range)(ordinal, a))
                    .map_err(|err| format!("a landing on device {ordinal}: {err}"))?;
                let mut lo = addr;
                for hi in starts.iter().copied().chain([addr + len]) {
                    self.fabric
                        .ensure_local_vram_registered(ordinal, lo, hi - lo)
                        .map_err(|err| {
                            format!("registering a landing on device {ordinal}: {err}")
                        })?;
                    lo = hi;
                }
                let mut cuts = cuts.write().expect("nixl local regions poisoned");
                cuts.extend(starts);
                cuts.sort_unstable();
                cuts.dedup();
                Ok(())
            }
        }
    }

    fn wait(&self, transfer: TransferId, until: Instant) -> TransferState {
        let slots = self
            .reads
            .lock()
            .expect("nixl reads poisoned")
            .get(&transfer)
            .cloned();
        match slots {
            Some(slots) if !slots.is_empty() => slots[0].bell().wait(&slots, until),
            Some(_) => TransferState::Done,
            None => TransferState::Failed("unknown transfer".into()),
        }
    }

    fn cancel(&self, transfer: TransferId) {
        if let Some(slots) = self
            .reads
            .lock()
            .expect("nixl reads poisoned")
            .get(&transfer)
        {
            for slot in slots {
                slot.cancel();
            }
        }
    }

    fn cancel_unposted(&self, transfer: TransferId) -> bool {
        let slots = self
            .reads
            .lock()
            .expect("nixl reads poisoned")
            .get(&transfer)
            .cloned()
            .unwrap_or_default();
        for slot in &slots {
            slot.cancel();
        }
        !slots.is_empty()
            && slots
                .iter()
                .all(|slot| matches!(slot.phase(), PartPhase::Cancelled | PartPhase::Expired))
    }

    fn state(&self, transfer: TransferId) -> TransferState {
        self.reads
            .lock()
            .expect("nixl reads poisoned")
            .get(&transfer)
            .map_or_else(
                || TransferState::Failed("unknown transfer".into()),
                |slots| aggregate(slots),
            )
    }

    fn forget(&self, transfer: TransferId) {
        self.reads
            .lock()
            .expect("nixl reads poisoned")
            .remove(&transfer);
    }

    fn notify(&self, peer: PeerId, message: &[u8]) -> Result<(), String> {
        let shared = {
            let table = self.peers.lock().expect("nixl peers poisoned");
            match table.peers.get(&peer) {
                Some(entry) if entry.refs > 0 => Arc::clone(&entry.shared),
                _ => return Err("notify a detached peer".to_owned()),
            }
        };
        // Device 0's worker owns that agent's calls, so the loop never takes
        // its lock.
        self.workers[0].shared.push_notice(Notice {
            peer: shared,
            message: message.to_vec(),
        });
        Ok(())
    }

    fn take_notifications(&self) -> Vec<Vec<u8>> {
        match self.fabric.take_notifications() {
            Ok(notifications) => notifications.into_iter().map(|n| n.message).collect(),
            Err(err) => {
                tracing::warn!("draining NIXL notifications: {err}");
                Vec::new()
            }
        }
    }
}

/// The base and length of the CUDA allocation holding `addr` on `device`
/// (`cuMemGetAddressRange`, under the device's primary context, the one MAX
/// allocated the KV in). Under VMM that is the one mapping holding `addr`.
#[allow(
    unsafe_code,
    reason = "cuMemGetAddressRange writes the base and size of the allocation holding a device pointer"
)]
fn cuda_address_range(device: u32, addr: usize) -> Result<(usize, usize), String> {
    use cudarc::driver::{CudaContext, sys};

    // SAFETY: only tries to open the driver library.
    if !unsafe { sys::is_culib_present() } {
        return Err("the CUDA driver is unavailable".to_owned());
    }
    let ctx = CudaContext::new(device as usize)
        .map_err(|e| format!("retain the primary context of device {device}: {e:?}"))?;
    ctx.bind_to_thread()
        .map_err(|e| format!("bind the primary context of device {device}: {e:?}"))?;
    let mut base: sys::CUdeviceptr = 0;
    let mut len: usize = 0;
    // SAFETY: writes one CUdeviceptr and one usize into our locals and only
    // reads `addr`.
    let rc = unsafe {
        sys::cuMemGetAddressRange_v2(&raw mut base, &raw mut len, addr as sys::CUdeviceptr)
    };
    if rc != sys::CUresult::CUDA_SUCCESS {
        return Err(format!("cuMemGetAddressRange({addr:#x}) failed: {rc:?}"));
    }
    let base = usize::try_from(base).map_err(|e| format!("allocation base {base:#x}: {e}"))?;
    Ok((base, len))
}

/// The addresses strictly inside `[addr, addr + len)` where a new CUDA
/// allocation begins, ascending; empty when the range is one allocation.
/// `address_range(a)` is the base and length of the allocation holding `a`.
///
/// # Errors
/// A lookup failure, or an answer that does not contain the address asked.
pub fn allocation_starts(
    addr: usize,
    len: usize,
    address_range: &dyn Fn(usize) -> Result<(usize, usize), String>,
) -> Result<Vec<usize>, String> {
    let end = addr + len;
    let mut starts = Vec::new();
    let mut at = addr;
    while at < end {
        let (base, size) = address_range(at)?;
        let alloc_end = base + size;
        if !(base <= at && at < alloc_end) {
            return Err(format!(
                "the allocation [{base:#x}, {alloc_end:#x}) reported for {at:#x} does not hold it"
            ));
        }
        if alloc_end < end {
            starts.push(alloc_end);
        }
        at = alloc_end;
    }
    Ok(starts)
}

/// Appends `desc` to `out` cut wherever a registered region begins on either
/// side, so every piece lies inside one region locally and one remotely.
fn cut_at_regions(desc: &Desc, local: &[usize], remote: &[usize], out: &mut Vec<FabricDesc>) {
    fn inside(starts: &[usize], base: usize, len: usize) -> impl Iterator<Item = usize> + '_ {
        let lo = starts.partition_point(|&a| a <= base);
        let hi = starts.partition_point(|&a| a < base + len);
        starts[lo..hi].iter().map(move |&a| a - base)
    }
    let mut cuts: Vec<usize> = inside(local, desc.local, desc.len)
        .chain(inside(remote, desc.remote, desc.len))
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut lo = 0;
    for hi in cuts.into_iter().chain([desc.len]) {
        out.push(FabricDesc {
            local_addr: desc.local + lo,
            remote_addr: desc.remote + lo,
            len: hi - lo,
        });
        lo = hi;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Allocations of `granule` bytes back to back from address 0.
    fn granules(granule: usize) -> impl Fn(usize) -> Result<(usize, usize), String> {
        move |a| Ok((a / granule * granule, granule))
    }

    #[test]
    fn a_range_inside_one_allocation_has_no_starts() {
        assert!(
            allocation_starts(0x100, 0x200, &granules(0x1000))
                .unwrap()
                .is_empty()
        );
        assert!(
            allocation_starts(0x1000, 0x1000, &granules(0x1000))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_range_across_allocations_starts_at_each_boundary() {
        assert_eq!(
            allocation_starts(0x800, 0x2000, &granules(0x1000)).unwrap(),
            vec![0x1000, 0x2000]
        );
    }

    #[test]
    fn a_lookup_that_misses_the_address_is_an_error() {
        let wrong = |_| Ok((0x5000, 0x100));
        assert!(allocation_starts(0x100, 0x10, &wrong).is_err());
    }

    fn cut(desc: Desc, local: &[usize], remote: &[usize]) -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        cut_at_regions(&desc, local, remote, &mut out);
        out.iter()
            .map(|d| (d.local_addr, d.remote_addr, d.len))
            .collect()
    }

    #[test]
    fn descriptors_are_cut_at_both_sides_region_starts() {
        let desc = Desc {
            local: 0x1f00,
            remote: 0x5000,
            len: 0x300,
        };
        assert_eq!(cut(desc, &[], &[]), vec![(0x1f00, 0x5000, 0x300)]);
        // local boundary at 0x2000 (+0x100), remote at 0x5200 (+0x200)
        assert_eq!(
            cut(desc, &[0x1000, 0x2000, 0x3000], &[0x5200]),
            vec![
                (0x1f00, 0x5000, 0x100),
                (0x2000, 0x5100, 0x100),
                (0x2100, 0x5200, 0x100),
            ]
        );
        // a boundary at either end of the descriptor cuts nothing
        assert_eq!(
            cut(desc, &[0x1f00, 0x2200], &[0x5000, 0x5300]),
            vec![(0x1f00, 0x5000, 0x300)]
        );
        // both sides at the same offset cut once
        assert_eq!(
            cut(desc, &[0x2000], &[0x5100]),
            vec![(0x1f00, 0x5000, 0x100), (0x2000, 0x5100, 0x200)]
        );
    }
}
