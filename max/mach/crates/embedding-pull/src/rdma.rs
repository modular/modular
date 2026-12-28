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

//! Media handle reads: the engine READs an encoder's registered rows, named
//! by the media handle the router carries, with a one-sided NIXL READ over
//! EFA.
//!
//! The encoder registers its memory with a fabric of its own ([`RdmaServer`]).
//! The engine READs through its own transport, the one prefill/decode imports
//! use, with `engine_disagg::media_import`'s landing memory, quarantine and
//! warm-up. The encoder copies each finished encode into its host [`Arena`],
//! or device to device into a GPU arena; the engine READs host rows into a
//! span of its host landing arena and GPU rows into its GPU landing region.
//! Host rows are copied out of the landing as their READ completes, so a host
//! span is held only while its READ runs; a request holds a GPU span until it
//! ends.

use std::{
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError,
        atomic::{AtomicU8, AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

pub use dkv_fabric::Fabric;
use dkv_fabric::{FabricConfig, Topology};
pub use engine_disagg::{
    KvTransport, NixlTransport,
    landing::{Arena, CHUNK, DeviceMemory, Span},
    media_import::ImportStats,
};
use engine_disagg::{
    MediaHandle, MemKind,
    landing::GpuDirectFlush,
    media::{DTYPE_BF16, MediaMemory},
    media_import::{
        Encoder, Fallback, FlushFn, ImportConfig, Importer, Landed, ReadRequest, RemoteRows,
        WARM_BYTES, WarmUp,
    },
    notice,
};
use engine_telemetry::metrics::record_media_encoder_landing_copy_out;
use tokio::time::Instant;
use tracing::{debug, warn};

use crate::{DeviceRows, PulledEmbedding, Transport};

/// Longest one READ may run before the pull falls back to TCP. A healthy
/// 46 MiB READ between B200 nodes takes under a millisecond.
const READ_DEADLINE: Duration = Duration::from_millis(250);

/// The READ deadline a new puller starts with. A `fault-injection` build lets
/// `EPD_RDMA_READ_DEADLINE_US` shrink it, so tests drive real in-flight READs
/// past it in a process they cannot reach into, such as the engine.
fn initial_read_deadline_us() -> u64 {
    #[cfg(feature = "fault-injection")]
    if let Some(us) = std::env::var("EPD_RDMA_READ_DEADLINE_US")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        return us;
    }
    u64::try_from(READ_DEADLINE.as_micros()).unwrap_or(u64::MAX)
}
/// Past a detach's own wait, for the importer's thread to report back.
const DETACH_SLACK: Duration = Duration::from_millis(100);
/// The least time between two warnings that READs found the landing full.
const LANDING_FULL_WARN_EVERY: Duration = Duration::from_secs(30);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A one-agent fabric for a process with no other, such as an encoder. An
/// engine's puller READs through the engine's own transport instead
/// ([`RdmaPuller::attach_transport`]).
///
/// # Errors
///
/// Returns why NIXL could not come up, for example an unset
/// `MODULAR_NIXL_TRANSFER_BACKEND`.
pub fn fabric(name_prefix: &str) -> Result<Arc<Fabric>, String> {
    fabric_on(name_prefix, 0)
}

/// As [`fabric`], with its agent on GPU `device`, the only GPU whose memory it
/// can register.
///
/// # Errors
///
/// As [`fabric`].
pub fn fabric_on(name_prefix: &str, device: u32) -> Result<Arc<Fabric>, String> {
    Fabric::new(FabricConfig {
        name_prefix: name_prefix.to_owned(),
        devices: vec![device],
        topology: Topology::Single,
        ..FabricConfig::default()
    })
    .map_err(|e| e.to_string())
}

/// What an encoder's media handles name: its registered arena (and,
/// optionally, a GPU arena of rows that never left the device) and its
/// fabric's metadata.
#[derive(Debug)]
pub struct RdmaServer {
    arena: Arc<Arena>,
    device: Option<(Arc<Arena>, Arc<DeviceMemory>)>,
    metadata: Vec<u8>,
}

impl RdmaServer {
    /// Serves `arena`.
    ///
    /// # Errors
    ///
    /// Returns why the fabric could not describe itself.
    pub fn new(arena: Arc<Arena>) -> Result<Arc<Self>, String> {
        Self::with_device(arena, None)
    }

    /// As [`new`](Self::new), also serving rows from `device`: a GPU arena over
    /// `DeviceMemory`, registered with the same fabric as `arena` before this
    /// takes the fabric's metadata.
    ///
    /// # Errors
    ///
    /// Returns why the fabric could not describe itself.
    pub fn with_device(
        arena: Arc<Arena>,
        device: Option<(Arc<Arena>, Arc<DeviceMemory>)>,
    ) -> Result<Arc<Self>, String> {
        let metadata = arena
            .fabric()
            .ok_or("a producer's arena must be registered")?
            .local_metadata(0)
            .map_err(|e| e.to_string())?;
        Ok(Arc::new(Self {
            arena,
            device,
            metadata,
        }))
    }

    /// The GPU arena rows can be served from, and the memory under it.
    #[must_use]
    pub fn device(&self) -> Option<&(Arc<Arena>, Arc<DeviceMemory>)> {
        self.device.as_ref()
    }

    /// Device 0's agent metadata, taken once every arena registered, which
    /// media handles carry.
    #[must_use]
    pub fn metadata(&self) -> &[u8] {
        &self.metadata
    }

    /// The registered arena.
    #[must_use]
    pub fn arena(&self) -> &Arc<Arena> {
        &self.arena
    }
}

/// The engine side: reads of media handles that an [`Importer`] posts
/// through the engine's transport.
pub struct RdmaPuller {
    /// Where READs of host rows land. Registered with each transport
    /// attached, so no request waits on a registration, and handed out in
    /// spans that go back once each READ's rows are copied out.
    landing: Arc<Arena>,
    /// GPU memory READs of GPU rows land in, so the rows never touch host
    /// memory, and the flush that makes them visible to the GPU.
    device_landing: OnceLock<(Arc<Arena>, FlushFn)>,
    /// Posts every READ, while a transport is attached. Without one, no
    /// handle is read and every image is pulled over TCP.
    importer: Mutex<Option<Arc<Importer>>>,
    /// Longest one READ may run, in microseconds.
    read_deadline_us: AtomicU64,
    /// What each attached transport's importer waits for.
    import_config: Mutex<ImportConfig>,
    /// When a full landing was last logged, and READs it turned away since.
    landing_full: Mutex<(Option<std::time::Instant>, u64)>,
    /// Runs before a landed READ claims its rows, so tests can lose that race.
    #[cfg(test)]
    claim_stall: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    /// Runs once a landed READ claimed its rows, before the caller is woken.
    #[cfg(test)]
    copy_stall: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    /// Timeouts that fired after a READ had already claimed its rows.
    #[cfg(test)]
    timeouts_lost: AtomicU64,
    /// Fires the caller's timeout as its deadline would, so tests decide
    /// when it fires rather than a wall clock.
    #[cfg(test)]
    force_timeout: Mutex<Option<Arc<tokio::sync::Notify>>>,
}

impl std::fmt::Debug for RdmaPuller {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RdmaPuller")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl RdmaPuller {
    /// A puller with a `landing_bytes` host arena, which READs through the
    /// transport [`Self::attach_transport`] hands in, the engine's own, so it
    /// builds no NIXL agents of its own. No handle is read until then.
    ///
    /// # Errors
    ///
    /// Returns why the landing arena could not be allocated.
    pub fn new(landing_bytes: usize) -> Result<Arc<Self>, String> {
        Ok(Arc::new(Self {
            landing: Arena::unregistered(landing_bytes)?,
            device_landing: OnceLock::new(),
            importer: Mutex::new(None),
            read_deadline_us: AtomicU64::new(initial_read_deadline_us()),
            import_config: Mutex::new(ImportConfig::default()),
            landing_full: Mutex::new((None, 0)),
            #[cfg(test)]
            claim_stall: Mutex::new(None),
            #[cfg(test)]
            copy_stall: Mutex::new(None),
            #[cfg(test)]
            timeouts_lost: AtomicU64::new(0),
            #[cfg(test)]
            force_timeout: Mutex::new(None),
        }))
    }

    /// Hands the puller the transport to READ through, registering the
    /// landings with it now rather than on a request's path.
    ///
    /// # Errors
    ///
    /// Returns why the host landing could not be registered, or that a
    /// transport is already attached.
    pub fn attach_transport(&self, transport: Arc<dyn KvTransport>) -> Result<(), String> {
        // Held across the registration, so two attaches never both register.
        let mut slot = lock(&self.importer);
        if slot.is_some() {
            return Err("a transport is already attached".to_owned());
        }
        let importer = Importer::new(
            transport,
            Arc::clone(&self.landing),
            *lock(&self.import_config),
        )?;
        if let Some((arena, flush)) = self.device_landing.get() {
            hand_device_landing(&importer, arena, flush);
        }
        *slot = Some(importer);
        Ok(())
    }

    /// Lets go of the attached transport, waiting up to `wait` for READs
    /// still running or pending; no handle is read from here. Call it before
    /// the engine shuts down: the engine drops its fabric while the device is
    /// still up, and a transport still held keeps the fabric's registrations.
    ///
    /// Returns whether everything let go. If not, the transport is leaked
    /// instead, so its memory stays registered until the process exits rather
    /// than deregistering after the device is gone. The importer lets go on a
    /// blocking thread: releasing a remote waits on the fabric's remote
    /// registry, which a stalled first contact holds for up to a minute.
    pub async fn detach_transport(&self, wait: Duration) -> bool {
        let Some(importer) = lock(&self.importer).take() else {
            return true;
        };
        let detaching = tokio::task::spawn_blocking(move || importer.detach(wait));
        if let Ok(Ok(detached)) = tokio::time::timeout(wait + DETACH_SLACK, detaching).await {
            return detached;
        }
        warn!(
            "encoder transport release still running at detach; leaving the engine's NIXL registrations to process exit"
        );
        false
    }

    fn attached(&self) -> Option<Arc<Importer>> {
        lock(&self.importer).clone()
    }

    /// Lands READs of GPU rows in `len` bytes of GPU memory at `base` on
    /// `device`, which must outlive the process. Set once; later calls fail.
    /// The region registers off the request path; GPU rows land in host
    /// memory until it has.
    ///
    /// # Errors
    ///
    /// Returns why the region is unusable or one was already set.
    pub fn set_device_landing(&self, base: u64, len: usize, device: u32) -> Result<(), String> {
        let flush = GpuDirectFlush::new(device)?;
        self.set_landing(base, len, device, Arc::new(move || flush.flush()))
    }

    /// As [`Self::set_device_landing`], without a GPU to flush.
    #[cfg(test)]
    pub(crate) fn set_device_landing_for_tests(
        &self,
        base: u64,
        len: usize,
        device: u32,
    ) -> Result<(), String> {
        self.set_landing(base, len, device, Arc::new(|| Ok(())))
    }

    fn set_landing(
        &self,
        base: u64,
        len: usize,
        device: u32,
        flush: FlushFn,
    ) -> Result<(), String> {
        let arena = Arena::over_vram_unregistered(base, len, device)?;
        self.device_landing
            .set((arena, flush))
            .map_err(|_| "the device landing is already set".to_owned())?;
        if let (Some(importer), Some((arena, flush))) = (self.attached(), self.device_landing.get())
        {
            hand_device_landing(&importer, arena, flush);
        }
        Ok(())
    }

    fn read_deadline(&self) -> Duration {
        Duration::from_micros(self.read_deadline_us.load(Ordering::Relaxed))
    }

    /// What the attached transport's READs did so far.
    #[must_use]
    pub fn stats(&self) -> ImportStats {
        self.attached()
            .map(|importer| importer.stats())
            .unwrap_or_default()
    }

    /// Logs, at most every [`LANDING_FULL_WARN_EVERY`], that a READ found no
    /// landing memory free and its rows went over TCP. A host span is held
    /// only while its READ runs, so a full landing means more READs in
    /// flight than it fits, or spans lost to failed or stuck READs, or free
    /// memory too fragmented for the image.
    fn landing_was_full(&self) {
        let now = std::time::Instant::now();
        let mut log = lock(&self.landing_full);
        log.1 += 1;
        if log
            .0
            .is_some_and(|last| now.duration_since(last) < LANDING_FULL_WARN_EVERY)
        {
            return;
        }
        let turned_away = std::mem::take(&mut log.1);
        log.0 = Some(now);
        drop(log);
        warn!(
            landing_bytes = self.landing.capacity(),
            landing_in_use = self.landing.in_use(),
            largest_free = self.landing.largest_free(),
            turned_away,
            "encoder pull landing full; rows go over TCP and media handles are dropped unread. \
             Size --encoder-pull-rdma-landing-bytes for the largest images READ at once \
             (--encoder-pull-concurrency of them), plus room for quarantined and failed READs"
        );
    }

    /// Host landing bytes held: by reads not yet copied out, warm-ups, and
    /// quarantined, kept or leaked spans.
    #[must_use]
    pub fn landing_in_use(&self) -> usize {
        self.landing.in_use()
    }

    /// The backend of the attached transport, which an encoder's media
    /// handle must name; `None` while none is attached.
    #[must_use]
    pub fn encoder_import(&self) -> Option<String> {
        self.attached().and_then(|importer| importer.backend())
    }

    /// Reads the rows `handle` leases, through the attached transport, with
    /// the lease's `read` notice riding the read. Rows that land in host
    /// memory come back copied out of the landing, whose span is free again
    /// by then.
    ///
    /// `expect.deadline` bounds everything up to a landed READ: no READ posts
    /// after it, and a call still waiting on a READ or a GPU landing's flush
    /// then returns [`HandleMiss::Unread`], while the blocking thread frees the
    /// READ's span whenever it ends. A READ that landed before the deadline
    /// is copied out and returned even when the copy ends after it.
    ///
    /// The lease is the only thing that keeps the encoder from reusing the
    /// rows' memory, and it guards only reads that complete in time: rows are
    /// handed to the request only when the read was seen complete before
    /// `landing_by`, its lease less [`HANDLE_LANDING_MARGIN`] by this
    /// engine's clock (the encoder holds the span a further grace past the
    /// deadline it advertises, for clock skew). A read only reads encoder
    /// memory, and every other outcome is discarded: a failed read keeps its
    /// landing unused, a timed-out one is quarantined and freed unread, a
    /// late one is freed, and a warm-up's rows are never used. So a lease that
    /// ends while a read still runs, whether by its deadline, this engine's
    /// `drop` or the router's settle, costs that read, never correctness.
    /// `until` is [`HANDLE_POST_MARGIN`] before the lease ends and
    /// `landing_by` only the landing margin before it, so a read the wait sees
    /// complete is late only after a stall of over a second; a read still
    /// running at `until` is quarantined instead.
    ///
    /// Anything that keeps the read from landing is an error, and the caller
    /// pulls by endpoint: a handle that does not match `expect` or whose lease
    /// is about to end
    /// ([`HandleMiss::Refused`]), an encoder not yet warm
    /// ([`HandleMiss::Warming`]), which this starts warming with the lease's
    /// own rows, no landing memory free ([`HandleMiss::LandingFull`]), or a
    /// read that did not land ([`HandleMiss::Unread`]). A ready encoder is told
    /// to drop the lease of either of the last two.
    ///
    /// # Errors
    ///
    /// Why no rows landed, as above.
    pub async fn read_handle(
        self: &Arc<Self>,
        handle: &[u8],
        expect: HandleExpect,
    ) -> Result<PulledEmbedding, HandleMiss> {
        let importer = self.attached().ok_or(HandleMiss::Refused)?;
        let read = checked_handle(handle, &expect, importer.backend().as_deref())
            .inspect_err(|why| debug!(key = expect.key, %why, "media handle refused"))
            .map_err(|_| HandleMiss::Refused)?;
        let now = Instant::now();
        let read_notice = notice::message(notice::EPD_PREFIX, "read", read.lease, 0);
        // Clamped in `checked_handle`, so these never overflow.
        let lease_end = now + read.lease_left;
        let until = (now + self.read_deadline())
            .min(lease_end - HANDLE_POST_MARGIN)
            .min(expect.deadline);
        let landing_by = lease_end - HANDLE_LANDING_MARGIN;
        let warm_up = WarmUp {
            len: read.len.min(WARM_BYTES),
            notification: Some(read_notice.clone()),
            lease_until: Some(landing_by.into_std()),
        };
        if !importer.ready_with(&read.encoder, read.rows, warm_up) {
            return Err(HandleMiss::Warming);
        }
        let (rows, hidden) = (expect.rows, expect.hidden);
        let deadline = expect.deadline.into_std();
        // The worker's landed READ and the caller's timeout race to settle
        // this; whichever moves it off `WAITING` first decides whether the
        // rows are used.
        let outcome = Arc::new(AtomicU8::new(WAITING));
        let claim = Arc::clone(&outcome);
        let _abandoned = SettleOnDrop(Arc::clone(&outcome));
        // Wakes the caller once `outcome` is `LANDED`, or, dropped unsent, once
        // the worker returns a miss.
        let (landed_tx, landed_rx) = tokio::sync::oneshot::channel::<()>();
        #[cfg(test)]
        let (claim_stall, copy_stall) = (
            lock(&self.claim_stall).clone(),
            lock(&self.copy_stall).clone(),
        );
        let reading = tokio::task::spawn_blocking(move || {
            let drop_lease = || {
                let drop = notice::message(notice::EPD_PREFIX, "drop", read.lease, 0);
                importer.notify(&read.encoder, &drop);
            };
            // Past `until`, a READ could no longer land in time; a caller that
            // already settled the claim, timed out or dropped, wants no rows.
            if claim.load(Ordering::Acquire) != WAITING
                || std::time::Instant::now() >= until.into_std()
            {
                drop_lease();
                return Err(HandleMiss::Unread);
            }
            let landed = importer.read(ReadRequest {
                encoder: &read.encoder,
                rows: read.rows,
                len: read.len,
                notification: Some(read_notice),
                until: until.into_std(),
                landing_by: landing_by.into_std(),
            });
            match landed {
                // Landed after the request's deadline, as when a GPU flush
                // stalled: late, like one past the lease. Dropping the rows
                // frees their span.
                Ok(_) if std::time::Instant::now() > deadline => Err(HandleMiss::Unread),
                Ok(landed) => {
                    #[cfg(test)]
                    if let Some(stall) = claim_stall {
                        stall();
                    }
                    // The caller timed out first: dropping the rows frees
                    // their span.
                    if claim
                        .compare_exchange(WAITING, LANDED, Ordering::AcqRel, Ordering::Acquire)
                        .is_err()
                    {
                        return Err(HandleMiss::Unread);
                    }
                    #[cfg(test)]
                    if let Some(stall) = copy_stall {
                        stall();
                    }
                    // The caller may have timed out meanwhile and is then
                    // waiting on this task itself.
                    let _ = landed_tx.send(());
                    // Copied here, on the blocking thread that waited on the
                    // READ, so the request never holds the landing.
                    Ok(pulled(landed, rows, hidden))
                }
                // A late read moved its data, notice included.
                Err(Fallback::Late) => Err(HandleMiss::Unread),
                Err(why) => {
                    drop_lease();
                    Err(if why == Fallback::ArenaFull {
                        HandleMiss::LandingFull
                    } else {
                        HandleMiss::Unread
                    })
                }
            }
        });
        // The deadline bounds everything up to a landed READ: the wait for a
        // blocking thread, the READ and a GPU landing's flush. A READ that
        // claimed `LANDED` first is waited for past it, copy included.
        if self.timed_out(expect.deadline, landed_rx).await {
            if outcome
                .compare_exchange(WAITING, TIMED_OUT, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Err(HandleMiss::Unread);
            }
            #[cfg(test)]
            self.timeouts_lost.fetch_add(1, Ordering::Relaxed);
        }
        reading
            .await
            .map_err(|_| HandleMiss::Unread)?
            .inspect_err(|miss| {
                if *miss == HandleMiss::LandingFull {
                    self.landing_was_full();
                }
            })
    }
}

impl RdmaPuller {
    /// Whether `deadline` passed before `landed` was signalled or closed.
    #[cfg_attr(
        not(test),
        allow(clippy::unused_self, reason = "tests fire the timeout through it")
    )]
    async fn timed_out(
        &self,
        deadline: Instant,
        landed: tokio::sync::oneshot::Receiver<()>,
    ) -> bool {
        let landed = tokio::time::timeout_at(deadline, landed);
        #[cfg(test)]
        let force_timeout = lock(&self.force_timeout).clone();
        #[cfg(test)]
        if let Some(force) = force_timeout {
            return tokio::select! {
                landed = landed => landed.is_err(),
                () = force.notified() => true,
            };
        }
        landed.await.is_err()
    }
}

/// Rows a read landed, as a pull's result. Host rows are copied into bytes
/// the result owns and their span goes back to the landing at once, so the
/// landing holds only READs in flight however long requests keep their rows.
/// GPU rows stay in their span, which the result holds.
fn pulled(landed: Landed, rows: u64, hidden: u64) -> PulledEmbedding {
    let (bytes, device) = match landed {
        Landed::Host(span) => {
            let started = std::time::Instant::now();
            let bytes = Arc::<[u8]>::from(span.as_slice());
            drop(span);
            record_media_encoder_landing_copy_out(started.elapsed().as_secs_f64() * 1000.0);
            (bytes, None)
        }
        Landed::Device(span) => {
            let rows = DeviceRows::new(span.offset(), span.len(), Arc::new(span));
            (Arc::from(&[][..]), Some(rows))
        }
    };
    PulledEmbedding {
        rows,
        hidden,
        bytes,
        transport: Transport::Rdma,
        device,
    }
}

fn hand_device_landing(importer: &Arc<Importer>, arena: &Arc<Arena>, flush: &FlushFn) {
    if let Err(why) = importer.set_device_landing(Arc::clone(arena), Arc::clone(flush)) {
        warn!(%why, "GPU landing unusable; GPU rows land in host memory");
    }
}

/// How a [`RdmaPuller::read_handle`] call settled between its READ and its
/// deadline.
const WAITING: u8 = 0;
const LANDED: u8 = 1;
const TIMED_OUT: u8 = 2;

/// Settles a [`RdmaPuller::read_handle`] call still [`WAITING`] as
/// [`TIMED_OUT`] when its future is dropped, as on a cancelled request: a READ
/// that lands afterwards then loses its claim and frees its span without
/// copying rows nobody reads. A call that ends normally has settled already,
/// or its READ has returned.
struct SettleOnDrop(Arc<AtomicU8>);

impl Drop for SettleOnDrop {
    fn drop(&mut self) {
        let _ = self
            .0
            .compare_exchange(WAITING, TIMED_OUT, Ordering::AcqRel, Ordering::Acquire);
    }
}

/// A media handle's lease left this little is not read: the encoder may
/// reuse the rows before the read posts.
const HANDLE_POST_MARGIN: Duration = Duration::from_secs(2);
/// A read through a media handle that lands later than this before the lease
/// ends is not trusted.
const HANDLE_LANDING_MARGIN: Duration = Duration::from_secs(1);
/// The most lease a handle is taken to have left, whatever deadline it
/// names: far past any encoder's `--handle-lease-max-ms`, and small enough
/// that instant arithmetic never overflows.
const HANDLE_LEASE_CEILING: Duration = Duration::from_mins(10);
/// The longest encoder instance id a handle may carry; `mach-encoder` sends
/// 16 bytes.
const MAX_INSTANCE_BYTES: usize = 64;

/// What the rows behind a media handle must be, as the engine's own request
/// says.
#[derive(Clone, Copy, Debug)]
pub struct HandleExpect {
    pub key: i64,
    pub compat: [u8; 32],
    pub rows: u64,
    pub hidden: u64,
    /// The most bytes the item's rows may take.
    pub max_bytes: u64,
    /// When the request stops waiting for the rows.
    pub deadline: Instant,
}

/// Why [`RdmaPuller::read_handle`] read nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandleMiss {
    /// The handle does not match the request or this engine, or its lease is
    /// about to end.
    Refused,
    /// The encoder is not warm yet, or is turned off.
    Warming,
    /// No landing memory was free, so nothing was posted.
    LandingFull,
    /// The read did not land.
    Unread,
}

/// A media handle this engine can read.
struct HandleRead {
    encoder: Encoder,
    rows: RemoteRows,
    len: usize,
    lease: u64,
    /// How long the lease has left, by the encoder's wall clock.
    lease_left: Duration,
}

/// Decodes `bytes` and checks it against `expect` and this engine's
/// `backend`, and that its lease outlives the post margin.
fn checked_handle(
    bytes: &[u8],
    expect: &HandleExpect,
    backend: Option<&str>,
) -> Result<HandleRead, String> {
    let handle = MediaHandle::decode_checked(bytes)?;
    if handle.source_instance.is_empty() || handle.source_instance.len() > MAX_INSTANCE_BYTES {
        return Err(format!(
            "an encoder instance id of {} bytes",
            handle.source_instance.len()
        ));
    }
    if Some(handle.backend.as_str()) != backend {
        return Err(format!(
            "backend {}, this engine reads through {}",
            handle.backend,
            backend.unwrap_or("none")
        ));
    }
    if handle.compat_digest != expect.compat {
        return Err("another vision compat digest".to_owned());
    }
    if handle.content_key != expect.key {
        return Err(format!("content key {}", handle.content_key));
    }
    if (handle.rows, handle.hidden, handle.dtype) != (expect.rows, expect.hidden, DTYPE_BF16) {
        return Err(format!(
            "{} rows of {} (dtype {}), the item needs {} of {}",
            handle.rows, handle.hidden, handle.dtype, expect.rows, expect.hidden
        ));
    }
    let region = handle.region.ok_or("no region")?;
    let len = expect
        .rows
        .checked_mul(expect.hidden)
        .and_then(|n| n.checked_mul(2))
        .filter(|&n| n == region.len && n > 0 && n <= expect.max_bytes)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("a region of {} bytes", region.len))?;
    let agent = usize::try_from(region.device)
        .ok()
        .and_then(|device| handle.devices.get(device))
        .ok_or("the region names no agent")?
        .clone();
    let mem = match region.mem() {
        MediaMemory::Host => MemKind::Dram,
        MediaMemory::Device => MemKind::Vram,
    };
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
    let lease_left = Duration::from_millis(handle.lease_deadline_unix_ms.saturating_sub(now_ms))
        .min(HANDLE_LEASE_CEILING);
    if lease_left <= HANDLE_POST_MARGIN {
        return Err(format!("{} ms left on the lease", lease_left.as_millis()));
    }
    Ok(HandleRead {
        encoder: Encoder {
            instance: handle.source_instance,
            agent,
        },
        rows: RemoteRows {
            addr: region.addr,
            mem,
        },
        len,
        lease: handle.lease_id,
        lease_left,
    })
}

#[cfg(test)]
mod handle_tests {
    use engine_disagg::{
        LoopbackFabric, LoopbackTransport,
        media::{MEDIA_SCHEMA_VERSION, MediaRegion},
        media_import::Standing,
    };

    use super::*;

    const COMPAT: [u8; 32] = [4; 32];
    const KEY: i64 = 11;
    const ROWS: u64 = 64;
    const HIDDEN: u64 = 32;
    /// `ROWS * HIDDEN` bf16 values.
    const LEN: usize = 64 * 32 * 2;

    struct Setup {
        rdma: Arc<RdmaPuller>,
        engine: Arc<LoopbackTransport>,
        encoder: LoopbackTransport,
        rows: Span,
    }

    fn setup() -> Setup {
        setup_with(16 << 20)
    }

    fn setup_with(landing_bytes: usize) -> Setup {
        let fabric = LoopbackFabric::new();
        // SAFETY: reads copy from the encoder's arena, live for the test,
        // into the engine's landing arena.
        let (engine, encoder) = unsafe {
            (
                Arc::new(LoopbackTransport::new_async(Arc::clone(&fabric), 1)),
                LoopbackTransport::new(fabric, 1),
            )
        };
        let rdma = RdmaPuller::new(landing_bytes).unwrap();
        rdma.attach_transport(Arc::clone(&engine) as Arc<dyn KvTransport>)
            .unwrap();
        let rows = Arena::unregistered(4 << 20)
            .unwrap()
            .copy_in(&[0x5a; LEN])
            .unwrap();
        Setup {
            rdma,
            engine,
            encoder,
            rows,
        }
    }

    fn deadline_in(lease: Duration) -> u64 {
        u64::try_from(
            (SystemTime::now() + lease)
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis(),
        )
        .unwrap()
    }

    fn handle(setup: &Setup, lease_id: u64) -> MediaHandle {
        MediaHandle {
            schema_version: MEDIA_SCHEMA_VERSION,
            source_instance: vec![1; 16],
            backend: "loopback".to_owned(),
            devices: setup.encoder.local_agents(),
            lease_id,
            lease_deadline_unix_ms: deadline_in(Duration::from_secs(30)),
            compat_digest: COMPAT.to_vec(),
            content_key: KEY,
            rows: ROWS,
            hidden: HIDDEN,
            dtype: DTYPE_BF16,
            region: Some(MediaRegion {
                addr: setup.rows.addr(),
                len: LEN as u64,
                mem: MediaMemory::Host as i32,
                device: 0,
            }),
        }
    }

    fn expect() -> HandleExpect {
        HandleExpect {
            key: KEY,
            compat: COMPAT,
            rows: ROWS,
            hidden: HIDDEN,
            max_bytes: LEN as u64,
            deadline: Instant::now() + Duration::from_secs(5),
        }
    }

    async fn read(setup: &Setup, handle: &MediaHandle) -> Result<PulledEmbedding, HandleMiss> {
        setup
            .rdma
            .read_handle(&handle.encode_to_bytes(), expect())
            .await
    }

    async fn until_warm(setup: &Setup) {
        let importer = setup.rdma.attached().unwrap();
        for _ in 0..500 {
            if importer.is_ready(&[1; 16]) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the encoder never warmed");
    }

    fn notices(setup: &Setup) -> Vec<String> {
        setup
            .encoder
            .take_notifications()
            .into_iter()
            .map(|n| String::from_utf8(n).unwrap())
            .collect()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_new_encoder_warms_on_its_first_handle_then_its_rows_land() {
        let setup = setup();
        assert_eq!(setup.rdma.encoder_import().as_deref(), Some("loopback"));
        // First sight: the warm-up reads the lease's own rows and settles it,
        // while the request pulls by endpoint.
        assert_eq!(
            read(&setup, &handle(&setup, 5)).await.unwrap_err(),
            HandleMiss::Warming
        );
        until_warm(&setup).await;
        assert_eq!(notices(&setup), vec!["mach-epd/1 read 5 0"]);
        let pulled = read(&setup, &handle(&setup, 6)).await.unwrap();
        assert_eq!(pulled.transport, Transport::Rdma);
        assert_eq!((pulled.rows, pulled.hidden), (ROWS, HIDDEN));
        assert_eq!(pulled.row_bytes(), &[0x5a; LEN][..]);
        assert_eq!(notices(&setup), vec!["mach-epd/1 read 6 0"]);
        assert_eq!(
            setup.rdma.landing_in_use(),
            0,
            "the rows were copied out of the landing"
        );
    }

    /// The landing holds a READ only until its rows are copied out: a
    /// request, and every batch that shares its rows, keep a copy of their
    /// own, while the next READ lands in the same span.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_landing_span_is_reused_while_the_rows_read_into_it_live() {
        // One chunk, so every READ lands in the same span.
        let setup = setup_with(CHUNK);
        let _ = read(&setup, &handle(&setup, 5)).await;
        until_warm(&setup).await;
        let _ = notices(&setup);
        let first = read(&setup, &handle(&setup, 6)).await.unwrap();
        let (request, batch) = (first.clone(), Arc::clone(&first.bytes));
        assert_eq!(setup.rdma.landing_in_use(), 0);

        let other = Arena::unregistered(CHUNK)
            .unwrap()
            .copy_in(&[0xc3; LEN])
            .unwrap();
        let second = MediaHandle {
            region: Some(MediaRegion {
                addr: other.addr(),
                ..handle(&setup, 7).region.unwrap()
            }),
            ..handle(&setup, 7)
        };
        let second = read(&setup, &second).await.unwrap();
        assert_eq!(
            notices(&setup),
            vec!["mach-epd/1 read 6 0", "mach-epd/1 read 7 0"]
        );
        assert_eq!(second.row_bytes(), &[0xc3; LEN][..]);
        // The span the first READ landed in now holds the second's rows; the
        // first's copies are untouched.
        for rows in [first.row_bytes(), request.row_bytes(), &batch[..]] {
            assert_eq!(rows, &[0x5a; LEN][..]);
        }
        assert_eq!(setup.rdma.landing_in_use(), 0);
        assert_eq!(setup.rdma.stats().completed, 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_handle_that_does_not_match_or_is_about_to_expire_is_refused() {
        let setup = setup();
        let good = handle(&setup, 5);
        let bad = [
            MediaHandle {
                compat_digest: vec![9; 32],
                ..good.clone()
            },
            MediaHandle {
                content_key: KEY + 1,
                ..good.clone()
            },
            MediaHandle {
                rows: ROWS + 1,
                ..good.clone()
            },
            MediaHandle {
                backend: "LIBFABRIC".to_owned(),
                ..good.clone()
            },
            MediaHandle {
                lease_deadline_unix_ms: deadline_in(Duration::from_secs(1)),
                ..good.clone()
            },
        ];
        for handle in &bad {
            assert_eq!(
                read(&setup, handle).await.unwrap_err(),
                HandleMiss::Refused,
                "{handle:?}"
            );
        }
        assert_eq!(
            setup
                .rdma
                .read_handle(&[1, 2, 3], expect())
                .await
                .unwrap_err(),
            HandleMiss::Refused
        );
        // None of them reached the encoder, not even to warm it.
        let importer = setup.rdma.attached().unwrap();
        assert_eq!(importer.standing(&[1; 16]), Standing::Unknown);
        assert!(notices(&setup).is_empty());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_read_that_fails_tells_the_ready_encoder_to_drop_its_lease() {
        let setup = setup();
        let _ = read(&setup, &handle(&setup, 5)).await;
        until_warm(&setup).await;
        let _ = notices(&setup);
        setup.engine.fail_next_read();
        assert_eq!(
            read(&setup, &handle(&setup, 6)).await.unwrap_err(),
            HandleMiss::Unread
        );
        assert_eq!(notices(&setup), vec!["mach-epd/1 drop 6 0"]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_full_landing_drops_the_lease_unread_and_says_so() {
        let setup = setup();
        let _ = read(&setup, &handle(&setup, 5)).await;
        until_warm(&setup).await;
        let _ = notices(&setup);
        let held: Vec<Span> = std::iter::from_fn(|| setup.rdma.landing.alloc(CHUNK)).collect();
        assert!(!held.is_empty());
        assert_eq!(
            read(&setup, &handle(&setup, 6)).await.unwrap_err(),
            HandleMiss::LandingFull
        );
        assert_eq!(notices(&setup), vec!["mach-epd/1 drop 6 0"]);
        assert_eq!(setup.rdma.stats().arena_full, 1);
        assert!(
            lock(&setup.rdma.landing_full).0.is_some(),
            "the full landing is logged"
        );
        // Once the spans are free, handles read again.
        drop(held);
        let pulled = read(&setup, &handle(&setup, 7)).await.unwrap();
        assert_eq!(pulled.row_bytes(), &[0x5a; LEN][..]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_lease_far_in_the_future_is_clamped_not_overflowed() {
        let setup = setup();
        let _ = read(&setup, &handle(&setup, 5)).await;
        until_warm(&setup).await;
        let forever = MediaHandle {
            lease_deadline_unix_ms: u64::MAX,
            ..handle(&setup, 6)
        };
        let pulled = read(&setup, &forever).await.unwrap();
        assert_eq!(pulled.row_bytes(), &[0x5a; LEN][..]);
        let lease_left = checked_handle(&forever.encode_to_bytes(), &expect(), Some("loopback"))
            .map(|read| read.lease_left)
            .unwrap();
        assert_eq!(lease_left, HANDLE_LEASE_CEILING);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_empty_or_oversized_instance_id_is_refused() {
        let setup = setup();
        for instance in [Vec::new(), vec![1; MAX_INSTANCE_BYTES + 1]] {
            let bad = MediaHandle {
                source_instance: instance,
                ..handle(&setup, 5)
            };
            assert_eq!(read(&setup, &bad).await.unwrap_err(), HandleMiss::Refused);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_warm_up_reads_no_more_than_the_handles_rows() {
        let setup = setup();
        let small = MediaHandle {
            rows: 4,
            region: Some(MediaRegion {
                len: 4 * HIDDEN * 2,
                ..handle(&setup, 5).region.unwrap()
            }),
            ..handle(&setup, 5)
        };
        let expect = HandleExpect {
            rows: 4,
            max_bytes: 4 * HIDDEN * 2,
            ..expect()
        };
        assert_eq!(
            setup
                .rdma
                .read_handle(&small.encode_to_bytes(), expect)
                .await
                .unwrap_err(),
            HandleMiss::Warming
        );
        until_warm(&setup).await;
        assert_eq!(setup.engine.bytes_copied(), vec![4 * HIDDEN * 2]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_read_still_running_at_its_deadline_is_never_used() {
        let setup = setup();
        let _ = read(&setup, &handle(&setup, 5)).await;
        until_warm(&setup).await;
        let _ = notices(&setup);
        // The read is taken up and then stalls past its deadline, as when the
        // lease ends with the NIC still reading.
        setup.engine.hold_posting(true);
        assert_eq!(
            read(&setup, &handle(&setup, 6)).await.unwrap_err(),
            HandleMiss::Unread
        );
        assert_eq!(notices(&setup), vec!["mach-epd/1 drop 6 0"]);
        let importer = setup.rdma.attached().unwrap();
        assert_eq!(importer.stats().quarantined, 1);
        // It finishes later: its landing goes back unused.
        setup.engine.hold_posting(false);
        for _ in 0..500 {
            importer.sweep();
            if importer.stats().quarantined == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let stats = importer.stats();
        // Reclaimed, and never counted as rows a request got.
        assert_eq!(
            (stats.quarantined, stats.reclaimed, stats.completed),
            (0, 1, 0)
        );
        assert_eq!(setup.rdma.landing_in_use(), 0);
    }

    /// A blocking thread that comes free only after the request's deadline
    /// posts nothing: the request gives up on time and the lease is dropped.
    #[test]
    fn a_read_whose_thread_frees_after_the_deadline_posts_nothing() {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .max_blocking_threads(1)
            .enable_time()
            .build()
            .unwrap();
        runtime.block_on(async {
            let setup = setup();
            let _ = read(&setup, &handle(&setup, 5)).await;
            until_warm(&setup).await;
            let _ = notices(&setup);
            let posted = setup.engine.bytes_copied().len();
            // Holds the only blocking thread until the request has given up.
            let (release, released) = std::sync::mpsc::channel::<()>();
            let busy = tokio::task::spawn_blocking(move || {
                let _ = released.recv();
            });
            let expect = HandleExpect {
                deadline: Instant::now() + Duration::from_millis(100),
                ..expect()
            };
            let miss = watchdog(
                setup
                    .rdma
                    .read_handle(&handle(&setup, 6).encode_to_bytes(), expect),
            )
            .await
            .unwrap_err();
            assert_eq!(miss, HandleMiss::Unread);
            drop(release);
            busy.await.unwrap();
            let mut dropped = Vec::new();
            for _ in 0..500 {
                dropped.extend(notices(&setup));
                if !dropped.is_empty() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(dropped, vec!["mach-epd/1 drop 6 0"]);
            assert_eq!(setup.engine.bytes_copied().len(), posted, "no READ posted");
            assert_eq!(setup.rdma.landing_in_use(), 0);
        });
    }

    /// A caller dropped while its read waits for a blocking thread settles the
    /// read: the worker, once it runs, posts no READ and releases the lease.
    #[test]
    fn a_read_whose_caller_was_dropped_before_it_ran_posts_nothing() {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .max_blocking_threads(1)
            .enable_time()
            .build()
            .unwrap();
        runtime.block_on(async {
            let setup = setup();
            let _ = read(&setup, &handle(&setup, 5)).await;
            until_warm(&setup).await;
            let _ = notices(&setup);
            setup
                .rdma
                .read_deadline_us
                .store(60_000_000, Ordering::Relaxed);
            let posted = setup.engine.bytes_copied().len();
            // Holds the only blocking thread, so the read's worker queues.
            let (release, released) = std::sync::mpsc::channel::<()>();
            let busy = tokio::task::spawn_blocking(move || {
                let _ = released.recv();
            });
            let expect = HandleExpect {
                deadline: Instant::now() + Duration::from_secs(60),
                ..expect()
            };
            {
                let encoded = handle(&setup, 6).encode_to_bytes();
                let mut reading = std::pin::pin!(setup.rdma.read_handle(&encoded, expect));
                // One poll queues the worker; leaving the block drops the caller.
                tokio::select! {
                    biased;
                    _ = &mut reading => panic!("the read finished with no blocking thread free"),
                    () = std::future::ready(()) => {}
                }
            }
            drop(release);
            busy.await.unwrap();
            let mut dropped = Vec::new();
            for _ in 0..500 {
                dropped.extend(notices(&setup));
                if !dropped.is_empty() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(dropped, vec!["mach-epd/1 drop 6 0"]);
            assert_eq!(setup.engine.bytes_copied().len(), posted, "no READ posted");
            assert_eq!(setup.rdma.landing_in_use(), 0);
        });
    }

    /// A hook that records its entry, then blocks until `release` is dropped.
    fn gate() -> (
        Arc<dyn Fn() + Send + Sync>,
        Arc<std::sync::atomic::AtomicBool>,
        std::sync::mpsc::Sender<()>,
    ) {
        let entered = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (release, released) = std::sync::mpsc::channel::<()>();
        let released = Mutex::new(released);
        let flag = Arc::clone(&entered);
        let hook = Arc::new(move || {
            flag.store(true, Ordering::SeqCst);
            let _ = lock(&released).recv();
        });
        (hook, entered, release)
    }

    /// Awaits `waited`, failing the test rather than hanging if it never
    /// ends, as when a timeout waits for a worker the test still holds.
    pub(super) async fn watchdog<F: std::future::Future>(waited: F) -> F::Output {
        tokio::time::timeout(Duration::from_secs(30), waited)
            .await
            .expect("still waiting after 30 s")
    }

    async fn until(ready: impl Fn() -> bool, what: &str) {
        for _ in 0..6000 {
            if ready() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("{what} never happened");
    }

    /// Makes the caller's timeout fire only when the returned trigger does:
    /// neither the request's deadline nor the READ's can fire first.
    fn timeout_on_trigger(setup: &Setup) -> Arc<tokio::sync::Notify> {
        setup
            .rdma
            .read_deadline_us
            .store(60_000_000, Ordering::Relaxed);
        let trigger = Arc::new(tokio::sync::Notify::new());
        *lock(&setup.rdma.force_timeout) = Some(Arc::clone(&trigger));
        trigger
    }

    /// Reads handle `lease` of `setup`'s encoder on a task of its own, with a
    /// request deadline far enough out that it never fires.
    fn spawn_read(
        setup: &Setup,
        lease: u64,
    ) -> tokio::task::JoinHandle<Result<PulledEmbedding, HandleMiss>> {
        let deadline = Instant::now() + Duration::from_mins(1);
        let (rdma, bytes) = (
            Arc::clone(&setup.rdma),
            handle(setup, lease).encode_to_bytes(),
        );
        tokio::spawn(async move {
            rdma.read_handle(
                &bytes,
                HandleExpect {
                    deadline,
                    ..expect()
                },
            )
            .await
        })
    }

    /// Rows whose READ claimed them before the deadline are used, though the
    /// caller's timeout then fires, loses the claim, and waits for the copy.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_read_that_lands_in_time_is_used_though_its_copy_ends_late() {
        let setup = setup();
        let _ = read(&setup, &handle(&setup, 5)).await;
        until_warm(&setup).await;
        let _ = notices(&setup);
        let (hook, claimed, release) = gate();
        *lock(&setup.rdma.copy_stall) = Some(hook);
        let timeout = timeout_on_trigger(&setup);
        let reading = spawn_read(&setup, 6);
        until(
            || claimed.load(Ordering::SeqCst),
            "the READ claiming its rows",
        )
        .await;
        timeout.notify_one();
        until(
            || setup.rdma.timeouts_lost.load(Ordering::SeqCst) == 1,
            "the caller's timeout firing after the claim",
        )
        .await;
        drop(release);
        let pulled = reading.await.unwrap().unwrap();
        assert_eq!(pulled.row_bytes(), &[0x5a; LEN][..]);
        assert_eq!(notices(&setup), vec!["mach-epd/1 read 6 0"]);
        assert_eq!(setup.rdma.landing_in_use(), 0);
    }

    /// A caller whose timeout settles the read before the landed READ claims
    /// its rows gets `Unread`; the READ never reaches its copy, and its span
    /// is freed unused.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_read_that_loses_the_race_to_the_timeout_frees_its_span() {
        let setup = setup();
        let _ = read(&setup, &handle(&setup, 5)).await;
        until_warm(&setup).await;
        let _ = notices(&setup);
        let (hook, waiting, release) = gate();
        *lock(&setup.rdma.claim_stall) = Some(hook);
        let copied = Arc::new(std::sync::atomic::AtomicBool::new(false));
        *lock(&setup.rdma.copy_stall) = Some({
            let copied = Arc::clone(&copied);
            Arc::new(move || copied.store(true, Ordering::SeqCst))
        });
        let timeout = timeout_on_trigger(&setup);
        let reading = spawn_read(&setup, 6);
        until(
            || waiting.load(Ordering::SeqCst),
            "the landed READ reaching its claim",
        )
        .await;
        timeout.notify_one();
        assert_eq!(
            watchdog(reading).await.unwrap().unwrap_err(),
            HandleMiss::Unread
        );
        assert_eq!(setup.rdma.timeouts_lost.load(Ordering::SeqCst), 0);
        assert!(
            setup.rdma.landing_in_use() > 0,
            "the READ still holds its span"
        );
        drop(release);
        until(
            || setup.rdma.landing_in_use() == 0,
            "the losing READ freeing its span",
        )
        .await;
        assert!(
            !copied.load(Ordering::SeqCst),
            "the losing READ never copies"
        );
        // The lease was settled by the notice that rode the READ.
        assert_eq!(notices(&setup), vec!["mach-epd/1 read 6 0"]);
    }

    /// A caller dropped before its landed READ claims the rows, as on a
    /// cancelled request, settles the read: the READ loses its claim and
    /// frees its span without copying rows nobody reads.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dropped_caller_leaves_its_landed_read_uncopied() {
        let setup = setup();
        let _ = read(&setup, &handle(&setup, 5)).await;
        until_warm(&setup).await;
        let _ = notices(&setup);
        let (hook, waiting, release) = gate();
        *lock(&setup.rdma.claim_stall) = Some(hook);
        let copied = Arc::new(std::sync::atomic::AtomicBool::new(false));
        *lock(&setup.rdma.copy_stall) = Some({
            let copied = Arc::clone(&copied);
            Arc::new(move || copied.store(true, Ordering::SeqCst))
        });
        let reading = spawn_read(&setup, 6);
        until(
            || waiting.load(Ordering::SeqCst),
            "the landed READ reaching its claim",
        )
        .await;
        reading.abort();
        assert!(watchdog(reading).await.unwrap_err().is_cancelled());
        drop(release);
        until(
            || setup.rdma.landing_in_use() == 0,
            "the unclaimed READ freeing its span",
        )
        .await;
        assert!(
            !copied.load(Ordering::SeqCst),
            "no copy for a dropped caller"
        );
        assert_eq!(notices(&setup), vec!["mach-epd/1 read 6 0"]);
    }
}

/// The engine's own transport carrying handle reads, over fake NIXL agents a
/// settler finishes READs on, as the NIC would: attach, detach and re-attach.
#[cfg(test)]
mod transport_tests {
    use std::sync::atomic::AtomicU8;

    use dkv_fabric::{Topology, TransferStatus, testing};
    use engine_disagg::{
        handle::DeviceAgent,
        media::{MEDIA_SCHEMA_VERSION, MediaRegion},
    };

    use super::*;

    const COMPAT: [u8; 32] = [6; 32];
    const KEY: i64 = 7;
    const ROWS: u64 = 1024;
    const HIDDEN: u64 = 2048;
    const LEN: usize = 1024 * 2048 * 2;
    const BACKEND: &str = "LIBFABRIC";

    const SETTLE_COMPLETED: u8 = 0;
    const SETTLE_NONE: u8 = 2;

    /// Settles every READ on `agents` as `mode` says.
    fn settle_forever(agents: testing::FakeAgents, mode: Arc<AtomicU8>) {
        std::thread::spawn(move || {
            loop {
                if mode.load(Ordering::Relaxed) == SETTLE_COMPLETED {
                    agents.settle(TransferStatus::Completed);
                }
                std::thread::sleep(Duration::from_micros(200));
            }
        });
    }

    /// The engine's transport over its two-GPU fake fabric.
    fn engine_transport(mode: &Arc<AtomicU8>) -> (Arc<dyn KvTransport>, Arc<Fabric>) {
        let (fabric, fake) = testing::fabric(&[0, 1], Topology::PerDevice, Some(BACKEND)).unwrap();
        settle_forever(fake, Arc::clone(mode));
        // No GPU here: a landing is one CUDA allocation.
        let transport = NixlTransport::importer_with_address_range(
            Arc::clone(&fabric),
            Arc::new(|_, addr| Ok((addr, usize::MAX - addr))),
        )
        .unwrap();
        (Arc::new(transport), fabric)
    }

    /// An encoder: its registered rows and the handles that name them.
    struct Encoder {
        server: Arc<RdmaServer>,
        rows: Span,
        instance: Vec<u8>,
    }

    impl Encoder {
        fn new(instance: u8) -> Self {
            let (fabric, _agents) = testing::fabric(&[0], Topology::Single, Some(BACKEND)).unwrap();
            let server = RdmaServer::new(Arena::new(fabric, 16 << 20).unwrap()).unwrap();
            let rows = server.arena().copy_in(&vec![0x5a; LEN]).unwrap();
            Self {
                server,
                rows,
                instance: vec![instance; 16],
            }
        }

        fn handle(&self, lease_id: u64) -> Vec<u8> {
            let deadline = SystemTime::now() + Duration::from_secs(30);
            MediaHandle {
                schema_version: MEDIA_SCHEMA_VERSION,
                source_instance: self.instance.clone(),
                backend: BACKEND.to_owned(),
                devices: vec![DeviceAgent {
                    name: format!("encoder-{}", self.instance[0]),
                    metadata: self.server.metadata().to_vec(),
                    device_id: 0,
                    region_starts: Vec::new(),
                }],
                lease_id,
                lease_deadline_unix_ms: u64::try_from(
                    deadline.duration_since(UNIX_EPOCH).unwrap().as_millis(),
                )
                .unwrap(),
                compat_digest: COMPAT.to_vec(),
                content_key: KEY,
                rows: ROWS,
                hidden: HIDDEN,
                dtype: DTYPE_BF16,
                region: Some(MediaRegion {
                    addr: self.rows.addr(),
                    len: LEN as u64,
                    mem: MediaMemory::Host as i32,
                    device: 0,
                }),
            }
            .encode_to_bytes()
        }
    }

    fn expect() -> HandleExpect {
        HandleExpect {
            key: KEY,
            compat: COMPAT,
            rows: ROWS,
            hidden: HIDDEN,
            max_bytes: LEN as u64,
            deadline: Instant::now() + Duration::from_secs(5),
        }
    }

    fn is_ready(rdma: &RdmaPuller, encoder: &Encoder) -> bool {
        rdma.attached()
            .is_some_and(|importer| importer.is_ready(&encoder.instance))
    }

    /// Reads one handle of `encoder`'s, warming it first if it is new.
    async fn warm_and_read(rdma: &Arc<RdmaPuller>, encoder: &Encoder) -> PulledEmbedding {
        if !is_ready(rdma, encoder) {
            assert_eq!(
                rdma.read_handle(&encoder.handle(1), expect())
                    .await
                    .unwrap_err(),
                HandleMiss::Warming
            );
            for _ in 0..500 {
                if is_ready(rdma, encoder) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
        let got = rdma
            .read_handle(&encoder.handle(2), expect())
            .await
            .unwrap();
        // The fake NIC moves no bytes; the transport and shape are what this
        // checks.
        assert_eq!(got.transport, Transport::Rdma);
        assert_eq!((got.rows, got.hidden), (ROWS, HIDDEN));
        assert_eq!(got.row_bytes().len(), LEN);
        got
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_engines_transport_carries_every_encoders_reads_once_attached() {
        let mode = Arc::new(AtomicU8::new(SETTLE_COMPLETED));
        let (transport, _fabric) = engine_transport(&mode);
        let rdma = RdmaPuller::new(16 << 20).unwrap();
        let encoders = [Encoder::new(1), Encoder::new(2)];

        // Without a transport no handle is read, so nothing warms either.
        assert_eq!(rdma.encoder_import(), None);
        for encoder in &encoders {
            assert_eq!(
                rdma.read_handle(&encoder.handle(1), expect())
                    .await
                    .unwrap_err(),
                HandleMiss::Refused
            );
        }

        rdma.attach_transport(Arc::clone(&transport)).unwrap();
        assert!(rdma.attach_transport(Arc::clone(&transport)).is_err());
        assert_eq!(rdma.encoder_import().as_deref(), Some(BACKEND));
        // Requests keep their rows, but not the landing: each READ's span went
        // back once its rows were copied out.
        let held = [
            warm_and_read(&rdma, &encoders[0]).await,
            warm_and_read(&rdma, &encoders[1]).await,
        ];
        assert_eq!(rdma.landing_in_use(), 0);
        assert!(held.iter().all(|rows| rows.row_bytes().len() == LEN));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_device_landing_on_gpu_1_still_reads_host_rows() {
        // The landing sits on GPU 1, so READs post on GPU 1's agent, and host
        // READs, the warm-up's among them, must post there too.
        let mode = Arc::new(AtomicU8::new(SETTLE_COMPLETED));
        let rdma = RdmaPuller::new(16 << 20).unwrap();
        rdma.attach_transport(engine_transport(&mode).0).unwrap();
        let vram = vec![0u8; 2 * CHUNK];
        rdma.set_device_landing_for_tests(vram.as_ptr() as u64, vram.len(), 1)
            .unwrap();
        drop(warm_and_read(&rdma, &Encoder::new(1)).await);
    }

    /// The engine drops its fabric before the device goes, so a detached
    /// puller must hold nothing that keeps the transport, and through it the
    /// fabric, alive.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_detached_puller_lets_go_of_the_transport_and_reads_no_handle() {
        let mode = Arc::new(AtomicU8::new(SETTLE_COMPLETED));
        let (transport, _fabric) = engine_transport(&mode);
        let rdma = RdmaPuller::new(16 << 20).unwrap();
        rdma.attach_transport(Arc::clone(&transport)).unwrap();
        let encoder = Encoder::new(1);
        drop(warm_and_read(&rdma, &encoder).await);

        assert!(rdma.detach_transport(Duration::from_secs(2)).await);
        assert_eq!(Arc::strong_count(&transport), 1, "only the test holds it");
        assert_eq!(rdma.encoder_import(), None);
        assert_eq!(
            rdma.read_handle(&encoder.handle(3), expect())
                .await
                .unwrap_err(),
            HandleMiss::Refused
        );
    }

    /// A READ still running at detach holds the transport's agents, so the
    /// puller leaks the transport rather than let them go after the engine
    /// tore its device down.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_detach_with_a_read_running_leaks_the_transport() {
        let mode = Arc::new(AtomicU8::new(SETTLE_COMPLETED));
        let (transport, _fabric) = engine_transport(&mode);
        let rdma = RdmaPuller::new(16 << 20).unwrap();
        rdma.attach_transport(Arc::clone(&transport)).unwrap();
        let encoder = Arc::new(Encoder::new(1));
        drop(warm_and_read(&rdma, &encoder).await);

        // The fake NIC stops finishing READs, so the next one stays posted.
        mode.store(SETTLE_NONE, Ordering::Relaxed);
        let reading = {
            let (rdma, encoder) = (Arc::clone(&rdma), Arc::clone(&encoder));
            tokio::spawn(async move { rdma.read_handle(&encoder.handle(4), expect()).await })
        };
        while rdma.landing_in_use() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let strong = Arc::strong_count(&transport);
        assert!(!rdma.detach_transport(Duration::from_millis(20)).await);
        assert_eq!(
            Arc::strong_count(&transport),
            strong,
            "the detached transport is leaked, not dropped"
        );
        mode.store(SETTLE_COMPLETED, Ordering::Relaxed);
        let got = reading.await.unwrap().unwrap();
        assert_eq!(got.row_bytes().len(), LEN);
    }

    /// A request that goes away after its READ is posted does not free the
    /// landing: the blocking READ owns it, past its deadline it is
    /// quarantined while the NIC may still write it, and once the READ ends
    /// a sweep returns it unused.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_abandoned_read_keeps_its_landing_until_the_read_ends() {
        let mode = Arc::new(AtomicU8::new(SETTLE_COMPLETED));
        let (transport, _fabric) = engine_transport(&mode);
        let rdma = RdmaPuller::new(16 << 20).unwrap();
        rdma.read_deadline_us.store(200_000, Ordering::Relaxed);
        rdma.attach_transport(transport).unwrap();
        let encoder = Arc::new(Encoder::new(1));
        drop(warm_and_read(&rdma, &encoder).await);

        mode.store(SETTLE_NONE, Ordering::Relaxed);
        let reading = {
            let (rdma, encoder) = (Arc::clone(&rdma), Arc::clone(&encoder));
            tokio::spawn(async move { rdma.read_handle(&encoder.handle(4), expect()).await })
        };
        while rdma.landing_in_use() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        reading.abort();
        assert_eq!(
            rdma.landing_in_use(),
            LEN,
            "the READ, not the request, owns it"
        );
        assert_eq!(rdma.stats().quarantined, 0, "not yet at its deadline");
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert_eq!(rdma.stats().quarantined, 1);
        assert_eq!(rdma.landing_in_use(), LEN);

        mode.store(SETTLE_COMPLETED, Ordering::Relaxed);
        let importer = rdma.attached().unwrap();
        for _ in 0..500 {
            importer.sweep();
            if importer.stats().quarantined == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(importer.stats().quarantined, 0);
        assert_eq!(rdma.landing_in_use(), 0);
    }

    /// A read that finds the landing full is a `LandingFull` miss, so the
    /// caller pulls by endpoint, and leaves both the span that fills the
    /// landing and rows an earlier read returned alone.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_full_landing_is_a_miss_and_leaves_the_held_rows_alone() {
        let mode = Arc::new(AtomicU8::new(SETTLE_COMPLETED));
        let (transport, _fabric) = engine_transport(&mode);
        let rdma = RdmaPuller::new(LEN).unwrap();
        rdma.attach_transport(transport).unwrap();
        let encoder = Encoder::new(1);
        let returned = warm_and_read(&rdma, &encoder).await;
        assert_eq!(rdma.landing_in_use(), 0);
        // Stands for a READ still in flight, or a span a failed one kept.
        let in_flight = rdma.landing.alloc(LEN).unwrap();
        assert_eq!(
            rdma.read_handle(&encoder.handle(3), expect())
                .await
                .unwrap_err(),
            HandleMiss::LandingFull
        );
        assert_eq!(rdma.landing_in_use(), LEN);
        assert_eq!(returned.row_bytes().len(), LEN);
        drop(in_flight);
        drop(warm_and_read(&rdma, &encoder).await);
        assert_eq!(rdma.landing_in_use(), 0);
    }

    /// Rows a READ landed in GPU memory are not copied: the result holds
    /// their span of the GPU landing until it is dropped.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn gpu_rows_keep_their_span_while_the_result_lives() {
        let mode = Arc::new(AtomicU8::new(SETTLE_COMPLETED));
        let rdma = RdmaPuller::new(16 << 20).unwrap();
        rdma.attach_transport(engine_transport(&mode).0).unwrap();
        let vram = vec![0u8; 2 * LEN];
        rdma.set_device_landing_for_tests(vram.as_ptr() as u64, vram.len(), 1)
            .unwrap();
        let importer = rdma.attached().unwrap();
        for _ in 0..500 {
            if importer.device_landing_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(importer.device_landing_ready());
        let encoder = Encoder::new(1);
        drop(warm_and_read(&rdma, &encoder).await);
        let device_in_use = || rdma.device_landing.get().unwrap().0.in_use();

        let mut handle = MediaHandle::decode_checked(&encoder.handle(3)).unwrap();
        handle.region.as_mut().unwrap().mem = MediaMemory::Device as i32;
        let got = rdma
            .read_handle(&handle.encode_to_bytes(), expect())
            .await
            .unwrap();
        assert_eq!(got.transport_label(), "rdma_gpu");
        assert!(got.row_bytes().is_empty());
        assert_eq!(got.device.as_ref().map(|rows| rows.len), Some(LEN));
        assert_eq!((device_in_use(), rdma.landing_in_use()), (LEN, 0));
        drop(got);
        assert_eq!(device_in_use(), 0);
    }

    /// A GPU landing's flush that stalls after the READ completed does not
    /// hold the request past its deadline, and the READ's span is freed once
    /// the flush returns.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_stalled_flush_does_not_hold_the_request_past_its_deadline() {
        let mode = Arc::new(AtomicU8::new(SETTLE_COMPLETED));
        let rdma = RdmaPuller::new(16 << 20).unwrap();
        // Only the request's deadline, the one under test, may end the READ.
        rdma.read_deadline_us.store(60_000_000, Ordering::Relaxed);
        rdma.attach_transport(engine_transport(&mode).0).unwrap();
        let vram = vec![0u8; 2 * LEN];
        let (release, released) = std::sync::mpsc::channel::<()>();
        let released = Mutex::new(released);
        rdma.set_landing(
            vram.as_ptr() as u64,
            vram.len(),
            1,
            Arc::new(move || {
                let _ = lock(&released).recv();
                Ok(())
            }),
        )
        .unwrap();
        let importer = rdma.attached().unwrap();
        for _ in 0..500 {
            if importer.device_landing_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(importer.device_landing_ready());
        let encoder = Encoder::new(1);
        drop(warm_and_read(&rdma, &encoder).await);
        let device_in_use = || rdma.device_landing.get().unwrap().0.in_use();

        let mut handle = MediaHandle::decode_checked(&encoder.handle(3)).unwrap();
        handle.region.as_mut().unwrap().mem = MediaMemory::Device as i32;
        // The flush never returns before `release`, so returning at all is
        // returning on the deadline.
        let expect = HandleExpect {
            deadline: Instant::now() + Duration::from_secs(1),
            ..expect()
        };
        let miss =
            super::handle_tests::watchdog(rdma.read_handle(&handle.encode_to_bytes(), expect))
                .await
                .unwrap_err();
        assert_eq!(miss, HandleMiss::Unread);
        assert_eq!(device_in_use(), LEN, "the stalled flush still holds it");
        drop(release);
        for _ in 0..500 {
            if device_in_use() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(device_in_use(), 0);
    }

    /// A READ whose flush returns after the deadline is late even when the
    /// caller, not polled meanwhile, never timed out: its span is freed and
    /// the caller gets `Unread`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_that_lands_after_the_deadline_is_late_though_no_timeout_fired() {
        let mode = Arc::new(AtomicU8::new(SETTLE_COMPLETED));
        let rdma = RdmaPuller::new(16 << 20).unwrap();
        // Only the request's deadline, the one under test, may end the READ.
        rdma.read_deadline_us.store(60_000_000, Ordering::Relaxed);
        rdma.attach_transport(engine_transport(&mode).0).unwrap();
        let vram = vec![0u8; 2 * LEN];
        let (release, released) = std::sync::mpsc::channel::<()>();
        let released = Mutex::new(released);
        let flushing = Arc::new(std::sync::atomic::AtomicBool::new(false));
        rdma.set_landing(
            vram.as_ptr() as u64,
            vram.len(),
            1,
            Arc::new({
                let flushing = Arc::clone(&flushing);
                move || {
                    flushing.store(true, Ordering::SeqCst);
                    let _ = lock(&released).recv();
                    Ok(())
                }
            }),
        )
        .unwrap();
        let importer = rdma.attached().unwrap();
        for _ in 0..500 {
            if importer.device_landing_ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(importer.device_landing_ready());
        let encoder = Encoder::new(1);
        drop(warm_and_read(&rdma, &encoder).await);
        let device_in_use = || rdma.device_landing.get().unwrap().0.in_use();

        let mut handle = MediaHandle::decode_checked(&encoder.handle(3)).unwrap();
        handle.region.as_mut().unwrap().mem = MediaMemory::Device as i32;
        let bytes = handle.encode_to_bytes();
        let deadline = Instant::now() + Duration::from_secs(1);
        let reading = rdma.read_handle(
            &bytes,
            HandleExpect {
                deadline,
                ..expect()
            },
        );
        tokio::pin!(reading);
        // One poll posts the READ; the caller is not polled again until the
        // READ has ended.
        let pending = std::future::poll_fn(|cx| {
            std::task::Poll::Ready(reading.as_mut().poll(cx).is_pending())
        })
        .await;
        assert!(pending);
        // The READ completed and its flush holds it until after the deadline.
        for _ in 0..500 {
            if flushing.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(flushing.load(Ordering::SeqCst));
        tokio::time::sleep_until(deadline + Duration::from_millis(100)).await;
        assert_eq!(device_in_use(), LEN, "the stalled flush still holds it");
        drop(release);
        for _ in 0..500 {
            if device_in_use() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(device_in_use(), 0, "rejected as late, not claimed");
        assert_eq!(reading.await.unwrap_err(), HandleMiss::Unread);
    }

    /// Releasing an encoder's remote waits on the fabric's remote registry,
    /// which a load stalled on first contact holds for up to a minute. Detach
    /// must still return within its wait, leaking the transport.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_detach_returns_in_time_while_a_load_holds_the_remote_registry() {
        let mode = Arc::new(AtomicU8::new(SETTLE_COMPLETED));
        let (fabric, fake) = testing::fabric(&[0, 1], Topology::PerDevice, Some(BACKEND)).unwrap();
        settle_forever(fake.clone(), Arc::clone(&mode));
        let rdma = RdmaPuller::new(16 << 20).unwrap();
        // The importer holds the only reference, so detach drops the transport
        // and releases the encoder it has met.
        rdma.attach_transport(Arc::new(
            NixlTransport::importer_with_address_range(
                Arc::clone(&fabric),
                Arc::new(|_, addr| Ok((addr, usize::MAX - addr))),
            )
            .unwrap(),
        ))
        .unwrap();
        let encoder = Encoder::new(1);
        drop(warm_and_read(&rdma, &encoder).await);

        let gate = fake.hold_next_load("stalled-encoder");
        let loading = {
            let fabric = Arc::clone(&fabric);
            std::thread::spawn(move || {
                fabric
                    .load_remote(&testing::metadata("stalled-encoder"))
                    .map(drop)
            })
        };
        assert!(gate.wait_entered(Duration::from_secs(5)));
        let detaching = {
            let rdma = Arc::clone(&rdma);
            tokio::spawn(async move { rdma.detach_transport(Duration::from_millis(50)).await })
        };
        let detached = tokio::time::timeout(Duration::from_secs(2), detaching).await;
        drop(gate);
        loading.join().unwrap().unwrap();
        let detached = detached.expect("detach returned within its wait").unwrap();
        assert!(!detached, "the stalled release leaks the transport");
        assert!(!is_ready(&rdma, &encoder));
    }

    /// A detached transport never comes back once another is attached: the
    /// encoder warms again on the new one.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_detached_transport_is_not_reused_after_reattach() {
        let mode = Arc::new(AtomicU8::new(SETTLE_COMPLETED));
        let (first, _first_fabric) = engine_transport(&mode);
        let rdma = RdmaPuller::new(16 << 20).unwrap();
        rdma.attach_transport(Arc::clone(&first)).unwrap();
        let encoder = Encoder::new(1);
        drop(warm_and_read(&rdma, &encoder).await);
        assert!(rdma.detach_transport(Duration::from_secs(2)).await);

        rdma.attach_transport(engine_transport(&mode).0).unwrap();
        assert!(!is_ready(&rdma, &encoder), "met again from scratch");
        drop(warm_and_read(&rdma, &encoder).await);
        assert_eq!(Arc::strong_count(&first), 1, "nothing holds the first one");
    }

    /// A warm-up still running when its transport is detached and another
    /// attached must not make the encoder ready on the new one.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_warm_up_that_ends_after_a_reattach_does_not_ready_the_new_transport() {
        let mode = Arc::new(AtomicU8::new(SETTLE_NONE));
        let rdma = RdmaPuller::new(16 << 20).unwrap();
        let (_first, _first_fabric) = {
            let (transport, fabric) = engine_transport(&mode);
            rdma.attach_transport(Arc::clone(&transport)).unwrap();
            (transport, fabric)
        };
        let encoder = Encoder::new(1);
        assert_eq!(
            rdma.read_handle(&encoder.handle(1), expect())
                .await
                .unwrap_err(),
            HandleMiss::Warming
        );
        // The warm-up READ is posted and the fake NIC holds it.
        while rdma.landing_in_use() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }

        assert!(!rdma.detach_transport(Duration::from_millis(20)).await);
        let completing = Arc::new(AtomicU8::new(SETTLE_COMPLETED));
        rdma.attach_transport(engine_transport(&completing).0)
            .unwrap();

        mode.store(SETTLE_COMPLETED, Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(!is_ready(&rdma, &encoder));
    }
}
