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
//! Reads a disaggregated encoder's embedding rows into this engine's landing
//! memory through its [`KvTransport`], the one prefill/decode imports use.
//!
//! Each read lands in a span of the host arena, or of the executor's GPU
//! landing for rows that never left the encoder's GPU. The caller copies host
//! rows out and frees their span at once; a request holds a GPU span as its
//! rows. A read that ends `Done` hands the span over, or
//! frees it when the rows came too late to trust. One that ends `Failed`
//! keeps its span reserved for the life of the process: whether a failed
//! status proves the NIC stopped writing is still open. One still pending at
//! its deadline is cancelled and quarantined: its span stays reserved until
//! the transport reports it terminal, then is freed if it completed and kept
//! if it failed, and if it is still pending after the quarantine window the
//! span is leaked for good, while the transfer is still settled whenever it
//! ends.
//!
//! First contact with an encoder can hold the posting agent for about a
//! minute on EFA, far past a request's deadline. So an encoder this importer
//! has not met is warmed off the request path: a background read of a few KiB
//! of its rows, while its requests' rows go over TCP. A warm encoder stays
//! attached on the transport's idle list between reads.
//!
//! [`Importer::detach`] lets go of the transport before the engine drops its
//! fabric. Anything still running then, or any read still pending, keeps the
//! transport leaked instead, so its registrations outlive the device rather
//! than deregistering after it is gone.

use std::{
    collections::HashMap,
    mem::ManuallyDrop,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use engine_telemetry::metrics::{
    EncoderLanding, record_media_encoder_landing, record_media_encoder_landing_leaked,
    record_media_encoder_landing_refused,
};
use tracing::{info, warn};

use crate::{
    handle::DeviceAgent,
    landing::{Arena, Span},
    transport::{
        Desc, KvTransport, LocalRegion, MemKind, PeerId, PeerSpec, ReadMemory, ReadOptions,
        ReadPart, TrafficClass, TransferId, TransferState,
    },
};

/// Bytes a warm-up reads.
pub const WARM_BYTES: usize = 4096;
/// Consecutive failed reads from one encoder that send its rows to TCP.
const FAILURES_TO_OFF: u32 = 3;
/// How long an encoder whose reads keep failing is first pulled over TCP.
const OFF_AFTER_FAILURES: Duration = Duration::from_secs(10);
/// How long an encoder whose warm-up failed waits before the next one.
const FIRST_WARM_BACKOFF: Duration = Duration::from_mins(1);
/// The longest an encoder that keeps failing waits between tries.
const MAX_BACKOFF: Duration = Duration::from_mins(15);
/// Quarantined landing memory past this share of an arena is logged: from
/// there, reads start falling back to TCP for want of landing memory.
const QUARANTINE_WARN_FRACTION: usize = 4;
/// Encoders remembered at most; a turned-off one is forgotten first.
const PEER_CAP: usize = 256;
/// How often a background tick settles quarantined reads.
const SWEEP_EVERY: Duration = Duration::from_millis(100);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The least lease left for a warm-up to carry its notice: a read bounded
/// tighter than this could time out and turn a healthy encoder off.
const WARM_LEASE_SLACK: Duration = Duration::from_secs(1);

/// How a warm-up started by [`Importer::ready_with`] reads.
#[derive(Clone, Debug)]
pub struct WarmUp {
    /// Bytes read, at most [`WARM_BYTES`].
    pub len: usize,
    /// Rides the read to the encoder, while `lease_until` allows.
    pub notification: Option<Vec<u8>>,
    /// The end of the lease the notice is about. The read posts and finishes
    /// by then, or carries no notice.
    pub lease_until: Option<Instant>,
}

impl Default for WarmUp {
    fn default() -> Self {
        Self {
            len: WARM_BYTES,
            notification: None,
            lease_until: None,
        }
    }
}

/// What an importer waits for, as DI's connector does.
#[derive(Clone, Copy, Debug)]
pub struct ImportConfig {
    /// How long a read still pending at its deadline keeps its landing
    /// reserved before the memory is given up as leaked.
    pub quarantine: Duration,
    /// How long a warm-up's read may take, first contact included.
    pub warm_deadline: Duration,
    /// How long an encoder whose warm-up failed first waits for the next one.
    pub warm_backoff: Duration,
    /// How long a run of failed reads first turns an encoder off.
    pub off_after_failures: Duration,
}

impl Default for ImportConfig {
    fn default() -> Self {
        Self {
            quarantine: Duration::from_mins(1),
            warm_deadline: Duration::from_secs(85),
            warm_backoff: FIRST_WARM_BACKOFF,
            off_after_failures: OFF_AFTER_FAILURES,
        }
    }
}

/// One encoder process, as a reader reaches it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoder {
    /// Changes with every encoder process.
    pub instance: Vec<u8>,
    /// Its one agent.
    pub agent: DeviceAgent,
}

/// Where an encoder's rows are, in its registered memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemoteRows {
    pub addr: u64,
    pub mem: MemKind,
}

/// One read of an encoder's rows.
#[derive(Debug)]
pub struct ReadRequest<'a> {
    pub encoder: &'a Encoder,
    pub rows: RemoteRows,
    pub len: usize,
    /// Rides the read to the encoder once the data moved; `None` sends none.
    pub notification: Option<Vec<u8>>,
    /// The read must post and finish by then, or it is abandoned.
    pub until: Instant,
    /// A read that finishes after this may have read reused rows: the
    /// encoder's lease, less a margin.
    pub landing_by: Instant,
}

/// Rows that landed, held in the span they landed in.
#[derive(Debug)]
pub enum Landed {
    Host(Span),
    /// The rows never left GPU memory.
    Device(Span),
}

impl Landed {
    fn span(&self) -> &Span {
        match self {
            Landed::Host(span) | Landed::Device(span) => span,
        }
    }
}

/// Why a read produced no rows; the caller pulls them another way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fallback {
    /// The importer let go of its transport.
    Detached,
    /// The encoder is warming, turned off, or not yet met.
    NotReady,
    /// No landing memory was free.
    ArenaFull,
    /// The transport refused the attach or the post.
    Refused,
    /// The read ended failed. Its landing stays reserved.
    Failed,
    /// The read was still pending at its deadline and is quarantined.
    TimedOut,
    /// The read finished past `landing_by`.
    Late,
    /// GPU writes could not be made visible to the GPU.
    Flush,
}

/// Makes completed GPU-landing writes visible to the GPU.
pub type FlushFn = Arc<dyn Fn() -> Result<(), String> + Send + Sync>;

struct DeviceLanding {
    arena: Arc<Arena>,
    flush: FlushFn,
    /// The landing's device as the transport indexes it.
    device: usize,
    /// Registered with the transport; until then GPU rows land in host
    /// memory.
    ready: AtomicBool,
}

/// An encoder this importer met, and when a reader last asked about it.
#[derive(Clone, Copy, Debug)]
struct PeerEntry {
    state: PeerState,
    used: Instant,
}

/// Where an encoder stands with this importer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Standing {
    /// Not met, or forgotten.
    Unknown,
    Warming,
    Ready,
    /// Turned off; `expired` once its time off has run out, when the next
    /// [`Importer::ready`] warms it again.
    Off {
        expired: bool,
    },
}

#[derive(Clone, Copy, Debug)]
enum PeerState {
    /// A background warm-up is running.
    Warming,
    Ready {
        failures: u32,
        /// How long the next run of failed reads turns the encoder off.
        off_for: Duration,
    },
    /// Pulled another way until `until`; the next failed warm-up waits
    /// `backoff`.
    Off {
        until: Instant,
        backoff: Duration,
        off_for: Duration,
    },
}

/// A read that may still write its landing.
struct Quarantined {
    transfer: TransferId,
    peer: PeerId,
    /// Dropped only once the read is terminal. Leaked if it never is.
    landing: ManuallyDrop<Landed>,
    since: Instant,
}

#[derive(Default)]
struct Held {
    /// Pending reads within the quarantine window.
    quarantined: Vec<Quarantined>,
    /// Pending reads past it, whose landings are leaked.
    stuck: Vec<Quarantined>,
}

#[derive(Debug, Default)]
struct Counters {
    completed: AtomicU64,
    failed: AtomicU64,
    timed_out: AtomicU64,
    late: AtomicU64,
    reclaimed: AtomicU64,
    arena_full: AtomicU64,
    leaked: AtomicU64,
    kept_failed: AtomicU64,
    kept_host_bytes: AtomicU64,
    kept_device_bytes: AtomicU64,
    leaked_host_bytes: AtomicU64,
    leaked_device_bytes: AtomicU64,
}

/// What an importer's reads did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImportStats {
    /// Reads whose rows went to a request.
    pub completed: u64,
    /// Reads that ended failed when they were waited on.
    pub failed: u64,
    /// Reads still pending at their deadline.
    pub timed_out: u64,
    /// Reads that finished too late to trust.
    pub late: u64,
    /// Quarantined landings returned once their read ended.
    pub reclaimed: u64,
    /// Reads sent another way because no landing memory was free.
    pub arena_full: u64,
    /// Landings given up for good: still pending past the quarantine.
    pub leaked: u64,
    /// Reads in quarantine or stuck, still pending.
    pub quarantined: u64,
    /// Host landing bytes they hold, in whole chunks.
    pub quarantined_host_bytes: u64,
    /// GPU landing bytes they hold, in whole chunks.
    pub quarantined_device_bytes: u64,
    /// How long the oldest of them has waited.
    pub oldest_quarantined: Duration,
    /// Failed reads, including quarantined ones that later failed, whose
    /// landings stay reserved for the life of the process.
    pub kept_failed: u64,
    /// Host landing bytes those hold, in whole chunks.
    pub kept_failed_host_bytes: u64,
    /// GPU landing bytes those hold, in whole chunks.
    pub kept_failed_device_bytes: u64,
    /// Host landing bytes of leaked reads that have since ended, in whole
    /// chunks. Their spans are never reused and no longer count as
    /// quarantined.
    pub leaked_host_bytes: u64,
    /// GPU landing bytes of those, in whole chunks.
    pub leaked_device_bytes: u64,
}

/// Reads encoders' rows through one transport. See the module docs.
pub struct Importer {
    /// `None` once detached.
    transport: Mutex<Option<Arc<dyn KvTransport>>>,
    detached: AtomicBool,
    /// Reads, warm-ups, sweeps and registrations running now: each may hold
    /// the transport.
    active: AtomicUsize,
    host: Arc<Arena>,
    device: OnceLock<DeviceLanding>,
    peers: Mutex<HashMap<Vec<u8>, PeerEntry>>,
    held: Mutex<Held>,
    config: ImportConfig,
    counters: Counters,
    quarantine_warned: AtomicBool,
}

/// Counts one piece of work in [`Importer::active`] while it lives.
struct Active<'a>(&'a AtomicUsize);

impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl std::fmt::Debug for Importer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Importer")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl Importer {
    /// An importer reading through `transport` into `host`, which it registers
    /// with the transport now, so no request waits on that. A background tick
    /// settles quarantined reads until it is detached.
    ///
    /// # Errors
    ///
    /// Returns why the host landing could not be registered.
    pub fn new(
        transport: Arc<dyn KvTransport>,
        host: Arc<Arena>,
        config: ImportConfig,
    ) -> Result<Arc<Self>, String> {
        transport.register_local(LocalRegion {
            addr: usize::try_from(host.base_addr()).map_err(|e| e.to_string())?,
            len: host.capacity(),
            mem: MemKind::Dram,
            device: 0,
        })?;
        let importer = Arc::new(Self {
            transport: Mutex::new(Some(transport)),
            detached: AtomicBool::new(false),
            active: AtomicUsize::new(0),
            host,
            device: OnceLock::new(),
            peers: Mutex::new(HashMap::new()),
            held: Mutex::new(Held::default()),
            config,
            counters: Counters::default(),
            quarantine_warned: AtomicBool::new(false),
        });
        let weak = Arc::downgrade(&importer);
        std::thread::Builder::new()
            .name("epd-import-sweep".to_owned())
            .spawn(move || sweep_until_gone(&weak))
            .map_err(|e| format!("spawning the import sweep: {e}"))?;
        Ok(importer)
    }

    /// Lands reads of GPU rows in `arena`, GPU memory owned elsewhere for the
    /// life of the process, and runs `flush` before handing rows landed there
    /// to a request. Set once; later calls fail. The arena registers with the
    /// transport on a thread of its own, and GPU rows land in host memory
    /// until it has.
    ///
    /// # Errors
    ///
    /// Returns why the arena cannot be used: host memory, a device the
    /// transport does not serve, or a landing already set.
    pub fn set_device_landing(
        self: &Arc<Self>,
        arena: Arc<Arena>,
        flush: FlushFn,
    ) -> Result<(), String> {
        let ordinal = arena
            .vram_device()
            .ok_or("a device landing must be GPU memory")?;
        // Counted before the transport is taken, so a detach never sees no
        // work while this still holds it.
        let active = self.enter().ok_or("the importer is detached")?;
        let transport = self.transport().ok_or("the importer is detached")?;
        let device = transport
            .local_agents()
            .iter()
            .position(|agent| agent.device_id == u64::from(ordinal))
            .ok_or_else(|| format!("the transport serves no device {ordinal}"))?;
        let region = LocalRegion {
            addr: usize::try_from(arena.base_addr()).map_err(|e| e.to_string())?,
            len: arena.capacity(),
            mem: MemKind::Vram,
            device,
        };
        self.device
            .set(DeviceLanding {
                arena,
                flush,
                device,
                ready: AtomicBool::new(false),
            })
            .map_err(|_| "the device landing is already set".to_owned())?;
        drop(transport);
        drop(active);
        let me = Arc::clone(self);
        std::thread::Builder::new()
            .name("epd-landing-register".to_owned())
            .spawn(move || {
                let Some(_active) = me.enter() else {
                    return;
                };
                let Some(transport) = me.transport() else {
                    return;
                };
                match transport.register_local(region) {
                    Ok(()) => {
                        if let Some(landing) = me.device.get() {
                            landing.ready.store(true, Ordering::Release);
                        }
                        info!(
                            bytes = region.len,
                            device = ordinal,
                            "encoder reads land GPU rows straight in GPU memory"
                        );
                    }
                    Err(why) => {
                        warn!(%why, "could not register the GPU landing; GPU rows land in host memory");
                    }
                }
            })
            .map_err(|e| format!("spawning the landing registration: {e}"))?;
        Ok(())
    }

    /// Whether GPU rows now land in GPU memory.
    #[must_use]
    pub fn device_landing_ready(&self) -> bool {
        self.device
            .get()
            .is_some_and(|landing| landing.ready.load(Ordering::Acquire))
    }

    /// Whether reads from `encoder` would post now. An encoder not yet met,
    /// or whose time off has run out, starts warming in the background,
    /// reading [`WARM_BYTES`] at `warm`, and is not ready until that read
    /// lands.
    pub fn ready(self: &Arc<Self>, encoder: &Encoder, warm: RemoteRows) -> bool {
        self.ready_with(encoder, warm, WarmUp::default())
    }

    /// [`Self::ready`], warming as `warm_up` says: a media handle's warm-up
    /// reads no more than its rows, and carries the lease's `read` notice
    /// only while the lease lasts.
    pub fn ready_with(
        self: &Arc<Self>,
        encoder: &Encoder,
        warm: RemoteRows,
        warm_up: WarmUp,
    ) -> bool {
        if self.detached.load(Ordering::SeqCst) {
            return false;
        }
        let now = Instant::now();
        let mut peers = lock(&self.peers);
        let (backoff, off_for) = match peers.get_mut(&encoder.instance) {
            Some(entry) => {
                entry.used = now;
                match entry.state {
                    PeerState::Ready { .. } => return true,
                    PeerState::Warming => return false,
                    PeerState::Off { until, .. } if now < until => return false,
                    PeerState::Off {
                        backoff, off_for, ..
                    } => (backoff, off_for),
                }
            }
            None => (self.config.warm_backoff, self.config.off_after_failures),
        };
        if !peers.contains_key(&encoder.instance) && peers.len() >= PEER_CAP {
            // The least recently asked about goes, unless a warm-up runs for
            // it: that thread writes its outcome back.
            let oldest = peers
                .iter()
                .filter(|(_, entry)| !matches!(entry.state, PeerState::Warming))
                .min_by_key(|(_, entry)| entry.used)
                .map(|(instance, _)| instance.clone());
            let Some(oldest) = oldest else {
                return false;
            };
            peers.remove(&oldest);
        }
        peers.insert(
            encoder.instance.clone(),
            PeerEntry {
                state: PeerState::Warming,
                used: now,
            },
        );
        drop(peers);
        let me = Arc::clone(self);
        let instance = encoder.instance.clone();
        let encoder = encoder.clone();
        let spawned = std::thread::Builder::new()
            .name("epd-warm".to_owned())
            .spawn(move || {
                let next = match me.warm(&encoder, warm, warm_up) {
                    Ok(()) => {
                        info!(encoder = %encoder.agent.name, "encoder reads ready");
                        PeerState::Ready {
                            failures: 0,
                            off_for,
                        }
                    }
                    Err(why) => {
                        warn!(
                            encoder = %encoder.agent.name,
                            %why,
                            retry_in_s = backoff.as_secs(),
                            "encoder warm-up failed; its rows go over TCP"
                        );
                        PeerState::Off {
                            until: Instant::now() + backoff,
                            backoff: (backoff * 2).min(MAX_BACKOFF),
                            off_for,
                        }
                    }
                };
                lock(&me.peers).insert(
                    encoder.instance,
                    PeerEntry {
                        state: next,
                        used: Instant::now(),
                    },
                );
            });
        if spawned.is_err() {
            lock(&self.peers).remove(&instance);
        }
        false
    }

    /// The attached transport's backend, which a media handle must name;
    /// `None` once detached.
    #[must_use]
    pub fn backend(&self) -> Option<String> {
        let _active = self.enter()?;
        self.transport().map(|transport| transport.backend())
    }

    /// Sends `message` to `encoder` if it is ready, such as a `drop` for a
    /// lease this engine will not read. An encoder not yet met is never
    /// contacted just for this: a first contact can stall for a minute.
    /// Returns whether it was sent.
    pub fn notify(&self, encoder: &Encoder, message: &[u8]) -> bool {
        let Some(_active) = self.enter() else {
            return false;
        };
        let Some(transport) = self.transport() else {
            return false;
        };
        if !self.is_ready(&encoder.instance) {
            return false;
        }
        let Some(peer) = transport.attach_warm(
            &PeerSpec {
                instance: &encoder.instance,
                devices: std::slice::from_ref(&encoder.agent),
            },
            TrafficClass::Media,
        ) else {
            return false;
        };
        let sent = transport.notify(peer, message);
        transport.detach(peer);
        sent.inspect_err(
            |why| warn!(encoder = %encoder.agent.name, %why, "could not notify an encoder"),
        )
        .is_ok()
    }

    /// Whether `instance` is warm and its reads are in use.
    #[must_use]
    pub fn is_ready(&self, instance: &[u8]) -> bool {
        self.standing(instance) == Standing::Ready
    }

    /// Where `instance` stands, without starting anything.
    #[must_use]
    pub fn standing(&self, instance: &[u8]) -> Standing {
        match lock(&self.peers).get(instance).map(|entry| entry.state) {
            None => Standing::Unknown,
            Some(PeerState::Warming) => Standing::Warming,
            Some(PeerState::Ready { .. }) => Standing::Ready,
            Some(PeerState::Off { until, .. }) => Standing::Off {
                expired: Instant::now() >= until,
            },
        }
    }

    /// Reads one encoder's rows, blocking until they land or the read is
    /// given up. Call [`Self::ready`] first: an encoder that is not ready is
    /// [`Fallback::NotReady`].
    ///
    /// # Errors
    ///
    /// Why no rows landed; the caller pulls them another way.
    pub fn read(&self, request: ReadRequest<'_>) -> Result<Landed, Fallback> {
        let _active = self.enter().ok_or(Fallback::Detached)?;
        let transport = self.transport().ok_or(Fallback::Detached)?;
        self.sweep_with(transport.as_ref());
        if !self.is_ready(&request.encoder.instance) {
            return Err(Fallback::NotReady);
        }
        let on_device = (request.rows.mem == MemKind::Vram)
            .then(|| {
                self.device
                    .get()
                    .filter(|landing| landing.ready.load(Ordering::Acquire))
            })
            .flatten();
        let landing = on_device
            .and_then(|landing| landing.arena.alloc(request.len).map(Landed::Device))
            .or_else(|| self.host.alloc(request.len).map(Landed::Host));
        let Some(landing) = landing else {
            self.counters.arena_full.fetch_add(1, Ordering::Relaxed);
            let memory = if on_device.is_some() { "gpu" } else { "host" };
            record_media_encoder_landing_refused(memory, request.len);
            return Err(Fallback::ArenaFull);
        };
        let spec = PeerSpec {
            instance: &request.encoder.instance,
            devices: std::slice::from_ref(&request.encoder.agent),
        };
        // A first contact can stall for a minute, so the request path only
        // reuses a warm attachment. One the transport aged out is warmed
        // again off this path by the next `ready`.
        let Some(peer) = transport.attach_warm(&spec, TrafficClass::Media) else {
            drop(landing);
            self.forget_ready(&request.encoder.instance);
            return Err(Fallback::NotReady);
        };
        let outcome = self.post_and_wait(
            transport.as_ref(),
            peer,
            request.encoder,
            request.rows,
            landing,
            request.notification,
            request.until,
        );
        let landed = match outcome {
            Ok(landed) if Instant::now() > request.landing_by => {
                self.counters.late.fetch_add(1, Ordering::Relaxed);
                drop(landed);
                Err(Fallback::Late)
            }
            Ok(Landed::Device(span)) => match on_device.map(|landing| (landing.flush)()) {
                Some(Err(why)) => {
                    // The read completed, so its memory is free to reuse;
                    // the rows just are not trusted.
                    warn!(%why, "could not flush GPUDirect writes; pulling another way");
                    Err(Fallback::Flush)
                }
                _ => Ok(Landed::Device(span)),
            },
            other => other,
        };
        self.record(&request.encoder.instance, landed.is_ok());
        if landed.is_ok() {
            self.counters.completed.fetch_add(1, Ordering::Relaxed);
        }
        landed
    }

    /// Posts one read of `landing.len()` bytes at `rows` into `landing` and
    /// settles it by DI's rules.
    #[allow(
        clippy::too_many_arguments,
        reason = "the caller attaches, warm or cold"
    )]
    fn post_and_wait(
        &self,
        transport: &dyn KvTransport,
        peer: PeerId,
        encoder: &Encoder,
        rows: RemoteRows,
        landing: Landed,
        notification: Option<Vec<u8>>,
        until: Instant,
    ) -> Result<Landed, Fallback> {
        let span = landing.span();
        let (local, local_device) = match &landing {
            Landed::Device(_) => (
                MemKind::Vram,
                self.device.get().map_or(0, |landing| landing.device),
            ),
            Landed::Host(_) => (MemKind::Dram, self.host_device()),
        };
        let (Ok(local_addr), Ok(remote_addr)) =
            (usize::try_from(span.addr()), usize::try_from(rows.addr))
        else {
            transport.detach(peer);
            return Err(Fallback::Refused);
        };
        let posted = transport.post_read_as(
            peer,
            vec![ReadPart {
                local_device,
                remote_device: 0,
                descs: vec![Desc {
                    local: local_addr,
                    remote: remote_addr,
                    len: span.len(),
                }],
            }],
            vec![notification.unwrap_or_default()],
            until,
            ReadOptions {
                memory: ReadMemory {
                    local,
                    remote: rows.mem,
                },
                class: TrafficClass::Media,
            },
        );
        let transfer = match posted {
            Ok(transfer) => transfer,
            Err(why) => {
                // Nothing was queued, so nothing can write the landing.
                warn!(encoder = %encoder.agent.name, %why, "could not post an encoder read");
                transport.detach(peer);
                return Err(Fallback::Refused);
            }
        };
        match transport.wait(transfer, until) {
            TransferState::Done => {
                transport.forget(transfer);
                transport.detach(peer);
                Ok(landing)
            }
            TransferState::Pending | TransferState::Failed(_)
                if transport.cancel_unposted(transfer) =>
            {
                // Never posted, so nothing writes the landing.
                transport.forget(transfer);
                transport.detach(peer);
                drop(landing);
                self.counters.timed_out.fetch_add(1, Ordering::Relaxed);
                warn!(
                    encoder = %encoder.agent.name,
                    "encoder read still queued at its deadline; pulling another way"
                );
                Err(Fallback::TimedOut)
            }
            TransferState::Failed(why) => {
                transport.forget(transfer);
                transport.detach(peer);
                self.keep_failed(landing);
                self.counters.failed.fetch_add(1, Ordering::Relaxed);
                warn!(encoder = %encoder.agent.name, %why, "encoder read failed; pulling another way");
                Err(Fallback::Failed)
            }
            TransferState::Pending => {
                lock(&self.held).quarantined.push(Quarantined {
                    transfer,
                    peer,
                    landing: ManuallyDrop::new(landing),
                    since: Instant::now(),
                });
                self.counters.timed_out.fetch_add(1, Ordering::Relaxed);
                warn!(
                    encoder = %encoder.agent.name,
                    "encoder read still pending at its deadline; pulling another way"
                );
                Err(Fallback::TimedOut)
            }
        }
    }

    /// Reads [`WARM_BYTES`] at `warm` into a host span, paying first contact
    /// here rather than on a request.
    fn warm(&self, encoder: &Encoder, warm: RemoteRows, warm_up: WarmUp) -> Result<(), String> {
        let _active = self.enter().ok_or("the importer is detached")?;
        let transport = self.transport().ok_or("the importer is detached")?;
        let span = self
            .host
            .alloc(warm_up.len.clamp(1, WARM_BYTES))
            .ok_or("no landing memory for the warm-up read")?;
        // TODO(DISTINF-849): libfabric keeps a released remote loaded, so every
        // encoder instance this engine met stays loaded on each agent of the
        // fabric until the process exits, even once the transport's idle list
        // dropped it. The count grows with encoder restarts; evicting an
        // instance that will not return needs a dkv-fabric API.
        //
        // First contact, which can stall for a minute, is paid here, before
        // deciding whether the lease still covers the read.
        let peer = transport
            .attach_as(
                &PeerSpec {
                    instance: &encoder.instance,
                    devices: std::slice::from_ref(&encoder.agent),
                },
                TrafficClass::Media,
            )
            .map_err(|why| format!("warm-up attach: {why}"))?;
        let now = Instant::now();
        let mut until = now + self.config.warm_deadline;
        let notification = match warm_up.lease_until {
            // The lease still covers a read: carry its notice, bounded by it.
            Some(end) if end >= now + WARM_LEASE_SLACK => {
                until = until.min(end);
                warm_up.notification
            }
            // Past it, the read only warms; the lease is left to expire.
            Some(_) => None,
            None => warm_up.notification,
        };
        self.post_and_wait(
            transport.as_ref(),
            peer,
            encoder,
            warm,
            Landed::Host(span),
            notification,
            until,
        )
        .map(drop)
        .map_err(|fallback| format!("warm-up read: {fallback:?}"))
    }

    /// Drops a ready encoder whose attachment the transport aged out, so the
    /// next [`Self::ready`] warms it again.
    fn forget_ready(&self, instance: &[u8]) {
        let mut peers = lock(&self.peers);
        if matches!(
            peers.get(instance).map(|entry| &entry.state),
            Some(PeerState::Ready { .. })
        ) {
            peers.remove(instance);
        }
    }

    /// Counts a read's outcome. A run of failures turns the encoder off,
    /// longer each time.
    fn record(&self, instance: &[u8], ok: bool) {
        let mut peers = lock(&self.peers);
        let Some(entry) = peers.get_mut(instance) else {
            return;
        };
        entry.used = Instant::now();
        let PeerState::Ready { failures, off_for } = &mut entry.state else {
            return;
        };
        if ok {
            *failures = 0;
            *off_for = self.config.off_after_failures;
            return;
        }
        *failures += 1;
        if *failures < FAILURES_TO_OFF {
            return;
        }
        let off = *off_for;
        entry.state = PeerState::Off {
            until: Instant::now() + off,
            backoff: self.config.warm_backoff,
            off_for: (off * 2).min(MAX_BACKOFF),
        };
    }

    /// The local device host reads post on: the GPU landing's, so the NIC
    /// that serves GPU rows serves host rows too, else the first.
    fn host_device(&self) -> usize {
        self.device.get().map_or(0, |landing| landing.device)
    }

    fn transport(&self) -> Option<Arc<dyn KvTransport>> {
        lock(&self.transport).clone()
    }

    /// Counts work in, unless the importer is detached. Checked after the
    /// count goes up, so a detach that saw no work never misses this.
    fn enter(&self) -> Option<Active<'_>> {
        self.active.fetch_add(1, Ordering::SeqCst);
        let active = Active(&self.active);
        (!self.detached.load(Ordering::SeqCst)).then_some(active)
    }

    /// Settles quarantined reads that ended.
    pub fn sweep(&self) {
        let Some(_active) = self.enter() else {
            return;
        };
        if let Some(transport) = self.transport() {
            self.sweep_with(transport.as_ref());
        }
    }

    fn sweep_with(&self, transport: &dyn KvTransport) {
        let now = Instant::now();
        let mut held = lock(&self.held);
        let held = &mut *held;
        let mut kept = Vec::with_capacity(held.quarantined.len());
        for read in held.quarantined.drain(..) {
            match transport.state(read.transfer) {
                TransferState::Pending
                    if now.duration_since(read.since) < self.config.quarantine =>
                {
                    kept.push(read);
                }
                TransferState::Pending => {
                    self.counters.leaked.fetch_add(1, Ordering::Relaxed);
                    warn!(
                        bytes = read.landing.span().reserved(),
                        "an encoder read is still pending past its quarantine; leaking its landing"
                    );
                    held.stuck.push(read);
                }
                state => {
                    let unposted = transport.cancel_unposted(read.transfer);
                    transport.forget(read.transfer);
                    transport.detach(read.peer);
                    let landing = ManuallyDrop::into_inner(read.landing);
                    if state == TransferState::Done || unposted {
                        drop(landing);
                        self.counters.reclaimed.fetch_add(1, Ordering::Relaxed);
                    } else {
                        self.keep_failed(landing);
                    }
                }
            }
        }
        held.quarantined = kept;
        // A stuck read's landing stays leaked; once it ends, its transfer and
        // attachment can go.
        held.stuck.retain(|read| {
            if transport.state(read.transfer) == TransferState::Pending {
                return true;
            }
            transport.forget(read.transfer);
            transport.detach(read.peer);
            let (counter, memory, span) = match &*read.landing {
                Landed::Host(span) => (&self.counters.leaked_host_bytes, "host", span),
                Landed::Device(span) => (&self.counters.leaked_device_bytes, "gpu", span),
            };
            let bytes = span.reserved() as u64;
            counter.fetch_add(bytes, Ordering::Relaxed);
            record_media_encoder_landing_leaked(memory, bytes);
            false
        });
        self.warn_on_quarantine(held);
    }

    /// Keeps a failed read's landing reserved for the life of the process.
    fn keep_failed(&self, landing: Landed) {
        // TODO(DISTINF-757): a failed read's landing is never reused, because
        // nothing yet proves a failed status means the NIC stopped writing
        // (design question 1 to the dKV owners). Every failed READ shrinks the
        // landing for good, and once it is gone every pull goes over TCP until
        // the engine restarts. Free it here once dkv-fabric guarantees that.
        let (counter, bytes) = match &landing {
            Landed::Host(span) => (&self.counters.kept_host_bytes, span.reserved()),
            Landed::Device(span) => (&self.counters.kept_device_bytes, span.reserved()),
        };
        counter.fetch_add(bytes as u64, Ordering::Relaxed);
        self.counters.kept_failed.fetch_add(1, Ordering::Relaxed);
        std::mem::forget(landing);
    }

    fn warn_on_quarantine(&self, held: &Held) {
        let (host, device) = held_bytes(held);
        let kept = |c: &AtomicU64| usize::try_from(c.load(Ordering::Relaxed)).unwrap_or(usize::MAX);
        let host = host.saturating_add(kept(&self.counters.kept_host_bytes));
        let device = device.saturating_add(kept(&self.counters.kept_device_bytes));
        let over = host > self.host.capacity() / QUARANTINE_WARN_FRACTION
            || self.device.get().is_some_and(|landing| {
                device > landing.arena.capacity() / QUARANTINE_WARN_FRACTION
            });
        if over && !self.quarantine_warned.swap(true, Ordering::Relaxed) {
            warn!(
                host_bytes = host,
                device_bytes = device,
                landing_bytes = self.host.capacity(),
                "unfinished encoder reads hold a large share of the landing; reads fall back to TCP when it runs out"
            );
        } else if !over {
            self.quarantine_warned.store(false, Ordering::Relaxed);
        }
    }

    /// What this importer's reads did so far.
    #[must_use]
    pub fn stats(&self) -> ImportStats {
        let get = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let held = lock(&self.held);
        let (host, device) = held_bytes(&held);
        let now = Instant::now();
        ImportStats {
            completed: get(&self.counters.completed),
            failed: get(&self.counters.failed),
            timed_out: get(&self.counters.timed_out),
            late: get(&self.counters.late),
            reclaimed: get(&self.counters.reclaimed),
            arena_full: get(&self.counters.arena_full),
            leaked: get(&self.counters.leaked),
            quarantined: (held.quarantined.len() + held.stuck.len()) as u64,
            quarantined_host_bytes: host as u64,
            quarantined_device_bytes: device as u64,
            oldest_quarantined: held
                .quarantined
                .iter()
                .chain(&held.stuck)
                .map(|read| now.duration_since(read.since))
                .max()
                .unwrap_or_default(),
            kept_failed: get(&self.counters.kept_failed),
            kept_failed_host_bytes: get(&self.counters.kept_host_bytes),
            kept_failed_device_bytes: get(&self.counters.kept_device_bytes),
            leaked_host_bytes: get(&self.counters.leaked_host_bytes),
            leaked_device_bytes: get(&self.counters.leaked_device_bytes),
        }
    }

    /// Publishes each landing's capacity, use and losses as gauges.
    fn publish_landings(&self) {
        let stats = self.stats();
        let landing = |arena: &Arena, quarantined: u64, kept_failed: u64| EncoderLanding {
            capacity: arena.capacity() as u64,
            in_use: arena.in_use() as u64,
            quarantined,
            kept_failed,
            largest_free: arena.largest_free() as u64,
        };
        record_media_encoder_landing(
            "host",
            &landing(
                &self.host,
                stats.quarantined_host_bytes,
                stats.kept_failed_host_bytes,
            ),
        );
        if let Some(device) = self.device.get() {
            record_media_encoder_landing(
                "gpu",
                &landing(
                    &device.arena,
                    stats.quarantined_device_bytes,
                    stats.kept_failed_device_bytes,
                ),
            );
        }
    }

    /// Host landing bytes held: by reads not yet copied out, warm-ups, and
    /// quarantined, kept or leaked spans.
    #[must_use]
    pub fn host_in_use(&self) -> usize {
        self.host.in_use()
    }

    /// Lets go of the transport, waiting up to `wait` for reads, warm-ups and
    /// sweeps still running and for every pending read to end; reads are
    /// refused from here. Call it before the engine drops its fabric.
    ///
    /// Returns whether everything let go. Otherwise the transport is leaked,
    /// so its registrations stay until the process exits rather than
    /// deregistering after the device is gone.
    pub fn detach(&self, wait: Duration) -> bool {
        self.detached.store(true, Ordering::SeqCst);
        let until = Instant::now() + wait;
        while self.active.load(Ordering::SeqCst) > 0 {
            if Instant::now() >= until {
                warn!(
                    running = self.active.load(Ordering::SeqCst),
                    "encoder reads still running at detach; leaving the engine's NIXL registrations to process exit"
                );
                std::mem::forget(lock(&self.transport).take());
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let Some(transport) = lock(&self.transport).take() else {
            return true;
        };
        loop {
            self.sweep_with(transport.as_ref());
            let settled = {
                let held = lock(&self.held);
                held.quarantined.is_empty() && held.stuck.is_empty()
            };
            if settled {
                return true;
            }
            if Instant::now() >= until {
                warn!(
                    "encoder reads still pending at detach; leaving the engine's NIXL registrations to process exit"
                );
                std::mem::forget(transport);
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

fn held_bytes(held: &Held) -> (usize, usize) {
    let (mut host, mut device) = (0, 0);
    for read in held.quarantined.iter().chain(&held.stuck) {
        match &*read.landing {
            Landed::Host(span) => host += span.reserved(),
            Landed::Device(span) => device += span.reserved(),
        }
    }
    (host, device)
}

fn sweep_until_gone(importer: &Weak<Importer>) {
    loop {
        std::thread::sleep(SWEEP_EVERY);
        let Some(importer) = importer.upgrade() else {
            return;
        };
        if importer.detached.load(Ordering::SeqCst) {
            return;
        }
        importer.sweep();
        importer.publish_landings();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        landing::CHUNK,
        transport::{LoopbackFabric, LoopbackTransport},
    };

    struct Setup {
        importer: Arc<Importer>,
        transport: Arc<LoopbackTransport>,
        encoder: Encoder,
        /// The encoder's rows, which reads copy from.
        rows: Vec<u8>,
    }

    /// An importer over an async loopback, with a `chunks`-chunk host
    /// landing, reading from an encoder whose rows are `rows` bytes of 7s.
    fn setup(chunks: usize, rows: usize, config: ImportConfig) -> Setup {
        let fabric = LoopbackFabric::new();
        // SAFETY: every read copies from `Setup::rows` into a span of the
        // landing arena; both outlive the transport in each test.
        let (exporter, transport) = unsafe {
            (
                LoopbackTransport::new(Arc::clone(&fabric), 1),
                Arc::new(LoopbackTransport::new_async(fabric, 1)),
            )
        };
        let agent = exporter.local_agents().remove(0);
        let host = Arena::unregistered(chunks * CHUNK).unwrap();
        let importer =
            Importer::new(Arc::clone(&transport) as Arc<dyn KvTransport>, host, config).unwrap();
        Setup {
            importer,
            transport,
            encoder: Encoder {
                instance: b"encoder-1".to_vec(),
                agent,
            },
            rows: vec![7; rows],
        }
    }

    impl Setup {
        fn remote(&self) -> RemoteRows {
            RemoteRows {
                addr: self.rows.as_ptr() as u64,
                mem: MemKind::Dram,
            }
        }

        fn warm(&self) {
            assert!(!self.importer.ready(&self.encoder, self.remote()));
            eventually(|| self.importer.is_ready(&self.encoder.instance));
        }

        fn read(&self, until: Duration) -> Result<Landed, Fallback> {
            let now = Instant::now();
            self.importer.read(ReadRequest {
                encoder: &self.encoder,
                rows: self.remote(),
                len: self.rows.len(),
                notification: None,
                until: now + until,
                landing_by: now + Duration::from_secs(30),
            })
        }
    }

    fn eventually(mut check: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !check() {
            assert!(Instant::now() < deadline, "timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    const SECOND: Duration = Duration::from_secs(1);

    #[test]
    fn an_expired_quarantined_read_releases_its_host_landing() {
        let s = setup(1, 4096, ImportConfig::default());
        let peer = s
            .transport
            .attach(&PeerSpec {
                instance: &s.encoder.instance,
                devices: std::slice::from_ref(&s.encoder.agent),
            })
            .unwrap();
        let landing = Landed::Host(s.importer.host.alloc(4096).unwrap());
        let transfer = s
            .transport
            .post_read_as(
                peer,
                vec![ReadPart {
                    local_device: 0,
                    remote_device: 0,
                    descs: vec![Desc {
                        local: usize::try_from(landing.span().addr()).unwrap(),
                        remote: s.rows.as_ptr() as usize,
                        len: 4096,
                    }],
                }],
                vec![Vec::new()],
                Instant::now().checked_sub(SECOND).unwrap(),
                ReadOptions {
                    memory: ReadMemory {
                        local: MemKind::Dram,
                        remote: MemKind::Dram,
                    },
                    class: TrafficClass::Media,
                },
            )
            .unwrap();
        eventually(|| s.transport.state(transfer) != TransferState::Pending);
        lock(&s.importer.held).quarantined.push(Quarantined {
            transfer,
            peer,
            landing: ManuallyDrop::new(landing),
            since: Instant::now(),
        });
        assert_eq!(s.importer.host_in_use(), CHUNK);
        s.importer.sweep();
        assert_eq!(s.importer.host_in_use(), 0);
        assert_eq!(s.importer.stats().kept_failed, 0);
    }

    #[test]
    fn an_encoder_warms_off_the_request_path_then_its_rows_land_in_host_memory() {
        let s = setup(4, 3 * 1024, ImportConfig::default());
        assert_eq!(s.read(SECOND).unwrap_err(), Fallback::NotReady);
        s.warm();
        let landed = s.read(SECOND).unwrap();
        let Landed::Host(span) = &landed else {
            panic!("host rows land in host memory")
        };
        assert_eq!(span.as_slice(), &s.rows[..]);
        assert_eq!(
            s.importer.host_in_use(),
            CHUNK,
            "the request holds its span"
        );
        drop(landed);
        assert_eq!(s.importer.host_in_use(), 0);
        assert_eq!(s.importer.stats().completed, 1);
        assert_eq!(s.transport.attached_peers(), 0, "idle between reads");
    }

    #[test]
    fn failed_keeps_its_span() {
        let s = setup(2, 4096, ImportConfig::default());
        s.warm();
        s.transport.fail_next_read();
        assert_eq!(s.read(SECOND).unwrap_err(), Fallback::Failed);
        assert_eq!(s.importer.host_in_use(), CHUNK, "kept for good");
        let stats = s.importer.stats();
        assert_eq!(
            (stats.failed, stats.quarantined, stats.kept_failed),
            (1, 0, 1)
        );
        assert_eq!(stats.kept_failed_host_bytes, CHUNK as u64);
        assert_eq!(s.transport.tracked_reads(), 0, "its transfer settled");
        let landed = s.read(SECOND).unwrap();
        assert_eq!(s.importer.host_in_use(), 2 * CHUNK);
        drop(landed);
        assert_eq!(s.importer.host_in_use(), CHUNK);
    }

    #[test]
    fn a_quarantined_read_that_then_fails_keeps_its_span() {
        let s = setup(2, 4096, ImportConfig::default());
        s.warm();
        s.transport.hold_posting(true);
        assert_eq!(
            s.read(Duration::from_millis(100)).unwrap_err(),
            Fallback::TimedOut
        );
        s.transport.fail_next_read();
        s.transport.hold_posting(false);
        eventually(|| {
            s.importer.sweep();
            s.importer.stats().quarantined == 0
        });
        let stats = s.importer.stats();
        assert_eq!((stats.reclaimed, stats.kept_failed), (0, 1));
        assert_eq!(s.importer.host_in_use(), CHUNK);
    }

    #[test]
    fn three_failed_reads_turn_the_encoder_off() {
        let s = setup(4, 4096, ImportConfig::default());
        s.warm();
        for _ in 0..3 {
            s.transport.fail_next_read();
            assert_eq!(s.read(SECOND).unwrap_err(), Fallback::Failed);
        }
        assert!(!s.importer.is_ready(&s.encoder.instance));
        assert_eq!(s.read(SECOND).unwrap_err(), Fallback::NotReady);
        assert!(!s.importer.ready(&s.encoder, s.remote()), "off for a while");
    }

    #[test]
    fn a_read_pending_at_its_deadline_is_quarantined_until_it_ends() {
        let s = setup(2, 4096, ImportConfig::default());
        s.warm();
        s.transport.pause_posting(true);
        assert_eq!(
            s.read(Duration::from_millis(100)).unwrap_err(),
            Fallback::TimedOut
        );
        // Cancelled in its queue, never posted: its span is free at once.
        assert_eq!(s.importer.host_in_use(), 0);
        assert_eq!(s.importer.stats().quarantined, 0);

        // One the worker already posts stays reserved until it ends.
        s.transport.pause_posting(false);
        s.transport.hold_posting(true);
        assert_eq!(
            s.read(Duration::from_millis(100)).unwrap_err(),
            Fallback::TimedOut
        );
        s.importer.sweep();
        let stats = s.importer.stats();
        assert_eq!(
            (stats.quarantined, stats.quarantined_host_bytes),
            (1, CHUNK as u64)
        );
        assert_eq!(s.importer.host_in_use(), CHUNK);
        s.transport.hold_posting(false);
        eventually(|| {
            s.importer.sweep();
            s.importer.stats().quarantined == 0
        });
        assert_eq!(s.importer.host_in_use(), 0);
        assert_eq!(s.importer.stats().reclaimed, 1);
    }

    #[test]
    fn a_read_pending_past_the_quarantine_leaks_its_span() {
        let s = setup(
            2,
            4096,
            ImportConfig {
                quarantine: Duration::from_millis(1),
                ..ImportConfig::default()
            },
        );
        s.warm();
        s.transport.hold_posting(true);
        assert_eq!(
            s.read(Duration::from_millis(100)).unwrap_err(),
            Fallback::TimedOut
        );
        std::thread::sleep(Duration::from_millis(5));
        s.importer.sweep();
        let stats = s.importer.stats();
        assert_eq!((stats.leaked, stats.leaked_host_bytes), (1, 0));
        assert_eq!(stats.quarantined_host_bytes, CHUNK as u64);
        // Even once the read ends, the leaked span stays out, and is counted
        // as leaked rather than vanishing from the stats.
        s.transport.hold_posting(false);
        eventually(|| {
            s.importer.sweep();
            s.importer.stats().quarantined == 0
        });
        assert_eq!(s.importer.host_in_use(), CHUNK);
        let stats = s.importer.stats();
        assert_eq!(
            (stats.quarantined_host_bytes, stats.leaked_host_bytes),
            (0, CHUNK as u64)
        );
        assert_eq!(s.transport.tracked_reads(), 0, "its transfer settled");
    }

    #[test]
    fn a_full_landing_sends_the_read_another_way() {
        let s = setup(1, CHUNK + 1, ImportConfig::default());
        s.warm();
        assert_eq!(s.read(SECOND).unwrap_err(), Fallback::ArenaFull);
        assert_eq!(s.importer.stats().arena_full, 1);
    }

    #[test]
    fn a_read_that_lands_past_its_lease_is_dropped() {
        let s = setup(1, 4096, ImportConfig::default());
        s.warm();
        let now = Instant::now();
        let late = s.importer.read(ReadRequest {
            encoder: &s.encoder,
            rows: s.remote(),
            len: s.rows.len(),
            notification: None,
            until: now + SECOND,
            landing_by: now.checked_sub(SECOND).unwrap(),
        });
        assert_eq!(late.unwrap_err(), Fallback::Late);
        assert_eq!(s.importer.host_in_use(), 0);
    }

    #[test]
    fn a_detach_lets_go_of_the_transport_and_refuses_reads() {
        let s = setup(1, 4096, ImportConfig::default());
        s.warm();
        let strong = Arc::strong_count(&s.transport);
        assert!(s.importer.detach(SECOND));
        assert_eq!(Arc::strong_count(&s.transport), strong - 1);
        assert_eq!(s.read(SECOND).unwrap_err(), Fallback::Detached);
        assert!(!s.importer.ready(&s.encoder, s.remote()));
    }

    #[test]
    fn a_detach_with_a_read_pending_leaks_the_transport() {
        let s = setup(1, 4096, ImportConfig::default());
        s.warm();
        s.transport.hold_posting(true);
        assert_eq!(
            s.read(Duration::from_millis(100)).unwrap_err(),
            Fallback::TimedOut
        );
        let strong = Arc::strong_count(&s.transport);
        assert!(!s.importer.detach(Duration::from_millis(20)));
        assert_eq!(
            Arc::strong_count(&s.transport),
            strong,
            "the transport is leaked, not dropped"
        );
        assert!(lock(&s.importer.transport).is_none(), "taken, then leaked");
        // Let the held read copy before the rows it reads go.
        s.transport.hold_posting(false);
        eventually(|| s.transport.reads_posting() == 0);
    }

    #[test]
    fn gpu_rows_land_in_the_device_landing_once_it_registered() {
        let s = setup(1, 4096, ImportConfig::default());
        // Host memory standing in for a GPU region: the loopback copies it.
        let vram = vec![0u8; 2 * CHUNK];
        let arena = Arena::over_vram_unregistered(vram.as_ptr() as u64, vram.len(), 0).unwrap();
        let flushed = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&flushed);
        s.importer
            .set_device_landing(
                arena,
                Arc::new(move || {
                    counter.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                }),
            )
            .unwrap();
        eventually(|| s.importer.device_landing_ready());
        s.warm();
        let gpu_rows = RemoteRows {
            addr: s.rows.as_ptr() as u64,
            mem: MemKind::Vram,
        };
        let now = Instant::now();
        let landed = s
            .importer
            .read(ReadRequest {
                encoder: &s.encoder,
                rows: gpu_rows,
                len: s.rows.len(),
                notification: None,
                until: now + SECOND,
                landing_by: now + SECOND,
            })
            .unwrap();
        assert!(matches!(landed, Landed::Device(_)));
        assert_eq!(&vram[..s.rows.len()], &s.rows[..]);
        assert_eq!(flushed.load(Ordering::Relaxed), 1);
        // Host rows still land in host memory.
        assert!(matches!(s.read(SECOND).unwrap(), Landed::Host(_)));
    }

    #[test]
    fn a_full_warming_peer_table_refuses_another_encoder() {
        let s = setup(1, 4096, ImportConfig::default());
        {
            let mut peers = lock(&s.importer.peers);
            for i in 0..PEER_CAP {
                peers.insert(
                    i.to_le_bytes().to_vec(),
                    PeerEntry {
                        state: PeerState::Warming,
                        used: Instant::now(),
                    },
                );
            }
        }
        assert!(!s.importer.ready(&s.encoder, s.remote()));
        let peers = lock(&s.importer.peers);
        assert_eq!(peers.len(), PEER_CAP);
        assert!(!peers.contains_key(&s.encoder.instance));
        assert_eq!(s.importer.host_in_use(), 0);
    }

    #[test]
    fn the_least_recently_asked_encoder_goes_at_the_cap_unless_it_warms() {
        let s = setup(1, 4096, ImportConfig::default());
        let old = Instant::now().checked_sub(Duration::from_mins(1)).unwrap();
        {
            let mut peers = lock(&s.importer.peers);
            for i in 0..PEER_CAP {
                let state = if i == 0 {
                    PeerState::Warming
                } else {
                    PeerState::Ready {
                        failures: 0,
                        off_for: OFF_AFTER_FAILURES,
                    }
                };
                // Instance 0, warming, is the oldest; instance 1 is next.
                let used = old + Duration::from_millis(i as u64);
                peers.insert(
                    vec![u8::try_from(i % 256).unwrap(), 0xee],
                    PeerEntry { state, used },
                );
            }
        }
        assert!(!s.importer.ready(&s.encoder, s.remote()));
        let peers = lock(&s.importer.peers);
        assert_eq!(peers.len(), PEER_CAP);
        assert!(peers.contains_key(&vec![0, 0xee]), "a warming entry stays");
        assert!(!peers.contains_key(&vec![1, 0xee]), "the oldest other goes");
        assert!(peers.contains_key(&s.encoder.instance));
    }

    /// A transport whose VRAM landing registrations fail, and say they ran.
    struct NoLandings(Arc<LoopbackTransport>, Arc<AtomicBool>);

    impl KvTransport for NoLandings {
        fn backend(&self) -> String {
            self.0.backend()
        }
        fn local_agents(&self) -> Vec<DeviceAgent> {
            self.0.local_agents()
        }
        fn attach(&self, peer: &PeerSpec<'_>) -> Result<PeerId, String> {
            self.0.attach(peer)
        }
        fn detach(&self, peer: PeerId) {
            self.0.detach(peer);
        }
        fn post_read(
            &self,
            peer: PeerId,
            parts: Vec<ReadPart>,
            notifications: Vec<Vec<u8>>,
            post_by: Instant,
        ) -> Result<TransferId, String> {
            self.0.post_read(peer, parts, notifications, post_by)
        }
        fn post_read_as(
            &self,
            peer: PeerId,
            parts: Vec<ReadPart>,
            notifications: Vec<Vec<u8>>,
            post_by: Instant,
            options: ReadOptions,
        ) -> Result<TransferId, String> {
            self.0
                .post_read_as(peer, parts, notifications, post_by, options)
        }
        fn register_local(&self, region: LocalRegion) -> Result<(), String> {
            match region.mem {
                MemKind::Dram => Ok(()),
                MemKind::Vram => {
                    self.1.store(true, Ordering::Release);
                    Err("no VRAM backend".to_owned())
                }
            }
        }
        fn wait(&self, transfer: TransferId, until: Instant) -> TransferState {
            self.0.wait(transfer, until)
        }
        fn cancel_unposted(&self, transfer: TransferId) -> bool {
            self.0.cancel_unposted(transfer)
        }
        fn state(&self, transfer: TransferId) -> TransferState {
            self.0.state(transfer)
        }
        fn forget(&self, transfer: TransferId) {
            self.0.forget(transfer);
        }
        fn notify(&self, peer: PeerId, message: &[u8]) -> Result<(), String> {
            self.0.notify(peer, message)
        }
        fn take_notifications(&self) -> Vec<Vec<u8>> {
            self.0.take_notifications()
        }
    }

    #[test]
    fn gpu_rows_land_in_host_memory_when_the_device_landing_cannot_register() {
        let fabric = LoopbackFabric::new();
        // SAFETY: every read copies from `rows` into the host landing; both
        // outlive the transport.
        let (exporter, loopback) = unsafe {
            (
                LoopbackTransport::new(Arc::clone(&fabric), 1),
                Arc::new(LoopbackTransport::new_async(fabric, 1)),
            )
        };
        let tried = Arc::new(AtomicBool::new(false));
        let importer = Importer::new(
            Arc::new(NoLandings(Arc::clone(&loopback), Arc::clone(&tried))),
            Arena::unregistered(CHUNK).unwrap(),
            ImportConfig::default(),
        )
        .unwrap();
        let vram = vec![0u8; CHUNK];
        let arena = Arena::over_vram_unregistered(vram.as_ptr() as u64, vram.len(), 0).unwrap();
        importer
            .set_device_landing(arena, Arc::new(|| Ok(())))
            .unwrap();
        let encoder = Encoder {
            instance: b"encoder-1".to_vec(),
            agent: exporter.local_agents().remove(0),
        };
        let rows = vec![3u8; 4096];
        let host_rows = RemoteRows {
            addr: rows.as_ptr() as u64,
            mem: MemKind::Dram,
        };
        assert!(!importer.ready(&encoder, host_rows));
        eventually(|| importer.is_ready(&encoder.instance));
        // The landing's registration ran and was refused.
        eventually(|| tried.load(Ordering::Acquire));
        assert!(!importer.device_landing_ready());
        let now = Instant::now();
        let landed = importer
            .read(ReadRequest {
                encoder: &encoder,
                rows: RemoteRows {
                    addr: rows.as_ptr() as u64,
                    mem: MemKind::Vram,
                },
                len: rows.len(),
                notification: None,
                until: now + SECOND,
                landing_by: now + SECOND,
            })
            .unwrap();
        let Landed::Host(span) = &landed else {
            panic!("GPU rows land in host memory without a registered landing")
        };
        assert_eq!(span.as_slice(), &rows[..]);
    }
}
