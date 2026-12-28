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
//! Media handles: what an ensure that asks for them gets back for each image
//! whose rows sit in registered memory, and the leases that keep those rows
//! in place until the engine that reads them is done.
//!
//! A lease holds its rows' span, so a store eviction cannot free memory an
//! engine may still be reading. It ends on the `read` notice that rides the
//! engine's read, on a `drop` notice from an engine that gave up, on the
//! router's release, or at its deadline, whichever comes first.
//!
//! What a lease guarantees: an engine read that completes before the
//! handle's deadline, less the engine's landing margin, read these rows and
//! not another image's. Nothing more is needed. A read only reads this
//! memory, and the engine never uses rows from a read that did not complete
//! in time: one that failed, timed out, landed late or is still running when
//! its lease ends is discarded, its landing quarantined or freed. So a lease
//! that ends early (a `drop`, the router's settle, the deadline) while such a
//! read still runs costs that read, never another request's rows.

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use engine_disagg::{
    KvTransport, LeaseBook, LeaseOutcome, MediaHandle,
    handle::DeviceAgent,
    landing::Span,
    media::{DTYPE_BF16, MEDIA_SCHEMA_VERSION, MediaMemory, MediaRegion},
    transport::MemKind,
};
use serde::Deserialize;

/// The lease an ensure gets when it names none.
pub const DEFAULT_LEASE: Duration = Duration::from_secs(30);

/// How long a lease outlives the deadline its handle advertises. The engine
/// compares that deadline, on this encoder's wall clock, with its own clock,
/// and trusts a read only if it lands its landing margin (1 s) before it. So
/// an engine clock up to the margin plus this grace behind ours still never
/// trusts rows read after their span went back to the arena. NTP keeps
/// serving hosts within milliseconds; this covers a host that lost sync.
pub const LEASE_GRACE: Duration = Duration::from_secs(5);

/// How often the drain polls for notices while leases are held.
const BUSY_POLL: Duration = Duration::from_millis(1);
/// How often it polls with none held.
const IDLE_POLL: Duration = Duration::from_millis(50);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What an ensure that wants handles asks for.
#[derive(Clone, Debug, Deserialize)]
pub struct HandleAsk {
    /// The media handle schema the router can carry.
    pub schema: u32,
    /// The engine's transport backend, which this encoder's must equal.
    pub transport: String,
    /// How long the rows stay leased; `0` asks for [`DEFAULT_LEASE`].
    #[serde(default)]
    pub lease_ms: u64,
    /// How long the ensure may wait for its images to finish encoding.
    #[serde(default)]
    pub wait_ms: u64,
}

/// The image one handle describes.
#[derive(Clone, Copy, Debug)]
pub struct HandleRows {
    pub content_key: i64,
    pub rows: u64,
    pub hidden: u64,
}

/// What [`Exporter::stats`] reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExportStats {
    pub leases: u64,
    pub minted: u64,
    pub handle_bytes: u64,
    pub released_read: u64,
    pub released_drop: u64,
    pub released_rpc: u64,
    pub expired: u64,
}

#[derive(Default)]
struct Counters {
    minted: AtomicU64,
    handle_bytes: AtomicU64,
    released_read: AtomicU64,
    released_drop: AtomicU64,
    released_rpc: AtomicU64,
    expired: AtomicU64,
}

impl Counters {
    fn count(&self, outcome: LeaseOutcome, n: usize) {
        let counter = match outcome {
            LeaseOutcome::ReleasedRead => &self.released_read,
            LeaseOutcome::ReleasedDrop => &self.released_drop,
            LeaseOutcome::ReleasedRpc => &self.released_rpc,
            LeaseOutcome::Expired => &self.expired,
        };
        counter.fetch_add(n as u64, Ordering::Relaxed);
    }
}

/// Mints handles to rows in memory registered with `transport`, and holds
/// their leases.
pub struct Exporter {
    transport: Arc<dyn KvTransport>,
    agent: DeviceAgent,
    backend: String,
    /// Changes with every process, so an engine never reads a restarted
    /// encoder through a stale attachment.
    instance: [u8; 16],
    lease_max: Duration,
    wait_max: Duration,
    book: Mutex<Book>,
    counters: Counters,
}

#[derive(Default)]
struct Book {
    leases: LeaseBook<Arc<Span>>,
    /// Requests the router settled, and when, so an ensure still waiting for
    /// its encodes never mints a lease nothing would settle again. Kept for
    /// [`Exporter::settled_memory`], and at most [`SETTLED_CAP`]: an ensure
    /// mints only before its own deadline, so this is a second line only.
    settled: HashMap<String, Instant>,
    /// `settled` in the order it was written, to age it out cheaply.
    settled_order: VecDeque<(Instant, String)>,
}

impl Book {
    fn settle(&mut self, request_id: &str, now: Instant, memory: Duration) {
        self.forget_settled(now, memory);
        while self.settled_order.len() >= SETTLED_CAP {
            self.pop_settled();
        }
        self.settled.insert(request_id.to_owned(), now);
        self.settled_order.push_back((now, request_id.to_owned()));
    }

    fn forget_settled(&mut self, now: Instant, memory: Duration) {
        while self
            .settled_order
            .front()
            .is_some_and(|(at, _)| now.saturating_duration_since(*at) >= memory)
        {
            self.pop_settled();
        }
    }

    fn pop_settled(&mut self) {
        if let Some((at, id)) = self.settled_order.pop_front()
            && self.settled.get(&id) == Some(&at)
        {
            self.settled.remove(&id);
        }
    }
}

/// The most settled requests remembered at once.
const SETTLED_CAP: usize = 1 << 16;

impl std::fmt::Debug for Exporter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Exporter")
            .field("backend", &self.backend)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl Exporter {
    /// An exporter over `transport`, whose first agent registered the rows,
    /// leasing them for at most `lease_max` and waiting at most `wait_max` for
    /// an encode. Starts the thread that drains the engines' notices.
    ///
    /// # Errors
    ///
    /// A transport with no agent, or a drain thread that could not start.
    pub fn new(
        transport: Arc<dyn KvTransport>,
        lease_max: Duration,
        wait_max: Duration,
    ) -> Result<Arc<Self>, String> {
        let agent = transport
            .local_agents()
            .into_iter()
            .next()
            .ok_or("the transport has no agent")?;
        Self::with_agent(transport, agent, lease_max, wait_max)
    }

    /// [`Self::new`], naming `agent` in its handles: the transport's first
    /// agent, with metadata taken once every region it serves registered.
    ///
    /// # Errors
    ///
    /// A drain thread that could not start.
    pub fn with_agent(
        transport: Arc<dyn KvTransport>,
        agent: DeviceAgent,
        lease_max: Duration,
        wait_max: Duration,
    ) -> Result<Arc<Self>, String> {
        let exporter = Arc::new(Self {
            backend: transport.backend(),
            transport,
            agent,
            instance: *uuid::Uuid::new_v4().as_bytes(),
            lease_max,
            wait_max,
            book: Mutex::new(Book::default()),
            counters: Counters::default(),
        });
        let weak = Arc::downgrade(&exporter);
        std::thread::Builder::new()
            .name("encoder-lease-drain".to_owned())
            .spawn(move || drain_until_gone(&weak))
            .map_err(|e| format!("spawning the lease drain: {e}"))?;
        Ok(exporter)
    }

    /// Whether this exporter can mint what `ask` asks for.
    #[must_use]
    pub fn accepts(&self, ask: &HandleAsk) -> bool {
        ask.schema == MEDIA_SCHEMA_VERSION && ask.transport == self.backend
    }

    /// How long an ensure asking `ask` waits for its encodes.
    #[must_use]
    pub fn wait(&self, ask: &HandleAsk) -> Duration {
        Duration::from_millis(ask.wait_ms).min(self.wait_max)
    }

    /// How long `ask`'s rows stay leased.
    #[must_use]
    pub fn lease(&self, ask: &HandleAsk) -> Duration {
        match ask.lease_ms {
            0 => DEFAULT_LEASE,
            ms => Duration::from_millis(ms),
        }
        .min(self.lease_max)
    }

    /// How long after its arrival a request may still mint: a settle of it
    /// that arrived meanwhile is remembered past that
    /// ([`Self::settled_memory`]). An `/ensure` waits at most `wait_max`; an
    /// `ensure_ready` may wait longer, and mints only within this.
    #[must_use]
    pub fn mint_window(&self) -> Duration {
        self.wait_max * 2
    }

    /// How long a settled request is remembered: past any ensure of it that
    /// may still be waiting to mint.
    fn settled_memory(&self) -> Duration {
        self.wait_max * 2 + Duration::from_secs(1)
    }

    /// Leases `span`, the rows of `image`, to `request_id` for `lease`, and
    /// returns the handle that names them; `None` for a request the router
    /// already settled, or a deadline past what the wire can carry.
    pub fn mint(
        &self,
        request_id: &str,
        span: &Arc<Span>,
        image: HandleRows,
        compat: [u8; 32],
        lease: Duration,
    ) -> Option<Vec<u8>> {
        let lease = lease.min(self.lease_max);
        let mem = match span.arena().mem() {
            MemKind::Vram => MediaMemory::Device,
            MemKind::Dram => MediaMemory::Host,
        };
        let deadline = SystemTime::now()
            .checked_add(lease)
            .and_then(|at| at.duration_since(UNIX_EPOCH).ok())
            .and_then(|at| u64::try_from(at.as_millis()).ok())?;
        let mut book = lock(&self.book);
        if book.settled.contains_key(request_id) {
            return None;
        }
        // Held past the advertised deadline: see [`LEASE_GRACE`].
        let lease_id = book.leases.mint(
            Arc::clone(span),
            request_id,
            Instant::now(),
            lease + LEASE_GRACE,
        );
        drop(book);
        let bytes = MediaHandle {
            schema_version: MEDIA_SCHEMA_VERSION,
            source_instance: self.instance.to_vec(),
            backend: self.backend.clone(),
            devices: vec![self.agent.clone()],
            lease_id,
            lease_deadline_unix_ms: deadline,
            compat_digest: compat.to_vec(),
            content_key: image.content_key,
            rows: image.rows,
            hidden: image.hidden,
            dtype: DTYPE_BF16,
            region: Some(MediaRegion {
                addr: span.addr(),
                len: span.len() as u64,
                mem: mem as i32,
                device: 0,
            }),
        }
        .encode_to_bytes();
        self.counters.minted.fetch_add(1, Ordering::Relaxed);
        self.counters
            .handle_bytes
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Some(bytes)
    }

    /// Ends every lease of `request_id`, for the router's release, and
    /// refuses it any lease from here. Ending a lease while an engine read of
    /// it still runs is safe: see the module docs.
    pub fn settle(&self, request_id: &str) -> usize {
        let now = Instant::now();
        let memory = self.settled_memory();
        let mut book = lock(&self.book);
        book.settle(request_id, now, memory);
        let settled = book.leases.settle_request(request_id);
        drop(book);
        self.counters.count(LeaseOutcome::ReleasedRpc, settled);
        settled
    }

    /// Applies the notices engines sent, then ends the leases past their
    /// deadline, grace included, at `now`. A read still running then gets
    /// rows the engine will not use: see the module docs.
    pub fn drain(&self, now: Instant) {
        let notices = self.transport.take_notifications();
        let memory = self.settled_memory();
        let mut book = lock(&self.book);
        for notice in notices {
            if let Some(outcome) = book.leases.apply(&notice) {
                self.counters.count(outcome, 1);
            }
        }
        let expired = book.leases.expire(now);
        book.forget_settled(now, memory);
        drop(book);
        self.counters.count(LeaseOutcome::Expired, expired);
    }

    /// Leases still held.
    #[must_use]
    pub fn leases(&self) -> usize {
        lock(&self.book).leases.len()
    }

    #[must_use]
    pub fn stats(&self) -> ExportStats {
        let get = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let c = &self.counters;
        ExportStats {
            leases: self.leases() as u64,
            minted: get(&c.minted),
            handle_bytes: get(&c.handle_bytes),
            released_read: get(&c.released_read),
            released_drop: get(&c.released_drop),
            released_rpc: get(&c.released_rpc),
            expired: get(&c.expired),
        }
    }
}

type BuildExporter = Box<dyn FnOnce() -> Result<Arc<Exporter>, String> + Send>;

/// An [`Exporter`] built on the first ensure that asks for handles, so an
/// encoder no router asks pays for no transport, workers or drain thread.
pub struct LazyExporter {
    backend: String,
    build: Mutex<Option<BuildExporter>>,
    built: OnceLock<Option<Arc<Exporter>>>,
}

impl LazyExporter {
    /// An exporter `build` makes on first use, whose transport backend is
    /// `backend`.
    #[must_use]
    pub fn new(backend: String, build: BuildExporter) -> Self {
        Self {
            backend,
            build: Mutex::new(Some(build)),
            built: OnceLock::new(),
        }
    }

    /// One already built.
    #[must_use]
    pub fn built(exporter: Arc<Exporter>) -> Self {
        Self {
            backend: exporter.backend.clone(),
            build: Mutex::new(None),
            built: OnceLock::from(Some(exporter)),
        }
    }

    /// Whether the exporter can mint what `ask` asks for, without building it.
    #[must_use]
    pub fn accepts(&self, ask: &HandleAsk) -> bool {
        ask.schema == MEDIA_SCHEMA_VERSION && ask.transport == self.backend
    }

    /// The exporter, if it has been built.
    #[must_use]
    pub fn get(&self) -> Option<&Arc<Exporter>> {
        self.built.get().and_then(Option::as_ref)
    }

    /// The exporter, building it now on first use. A failed build is logged
    /// once and leaves this encoder without handles. Blocks while building.
    pub fn get_or_build(&self) -> Option<&Arc<Exporter>> {
        self.built
            .get_or_init(|| {
                let build = lock(&self.build).take()?;
                build()
                    .inspect(|_| tracing::info!("minting media handles for ensures that ask"))
                    .inspect_err(|error| {
                        tracing::warn!(%error, "media handles unavailable; engines pull by endpoint");
                    })
                    .ok()
            })
            .as_ref()
    }
}

fn drain_until_gone(exporter: &Weak<Exporter>) {
    loop {
        let Some(exporter) = exporter.upgrade() else {
            return;
        };
        exporter.drain(Instant::now());
        let poll = if exporter.leases() == 0 {
            IDLE_POLL
        } else {
            BUSY_POLL
        };
        drop(exporter);
        std::thread::sleep(poll);
    }
}

#[cfg(test)]
mod tests {
    use engine_disagg::{
        Desc, LoopbackFabric, LoopbackTransport, PeerSpec, ReadPart, TransferState, landing::Arena,
        notice,
    };

    use super::*;

    struct Setup {
        exporter: Arc<Exporter>,
        reader: LoopbackTransport,
        arena: Arc<Arena>,
    }

    fn setup() -> Setup {
        let fabric = LoopbackFabric::new();
        // SAFETY: reads copy from spans of `arena`, live for the test, into
        // the test's own buffers.
        let (exporter, reader) = unsafe {
            (
                LoopbackTransport::new(Arc::clone(&fabric), 1),
                LoopbackTransport::new(fabric, 1),
            )
        };
        Setup {
            exporter: Exporter::new(
                Arc::new(exporter),
                Duration::from_mins(2),
                Duration::from_secs(5),
            )
            .unwrap(),
            reader,
            arena: Arena::unregistered(4 << 20).unwrap(),
        }
    }

    fn image() -> HandleRows {
        HandleRows {
            content_key: -7,
            rows: 4,
            hidden: 8,
        }
    }

    #[test]
    fn a_handle_names_the_agent_the_rows_and_the_lease() {
        let Setup {
            exporter, arena, ..
        } = setup();
        let span = Arc::new(arena.copy_in(&[9; 64]).unwrap());
        let bytes = exporter
            .mint("req", &span, image(), [3; 32], Duration::from_secs(30))
            .unwrap();
        let handle = MediaHandle::decode_checked(&bytes).unwrap();
        assert_eq!(handle.backend, "loopback");
        assert_eq!(handle.devices, vec![exporter.agent.clone()]);
        assert_eq!(handle.source_instance.len(), 16);
        assert_eq!((handle.content_key, handle.rows, handle.hidden), (-7, 4, 8));
        assert_eq!(handle.compat_digest, vec![3; 32]);
        let region = handle.region.unwrap();
        assert_eq!((region.addr, region.len), (span.addr(), 64));
        assert_eq!(region.mem(), MediaMemory::Host);
        assert_eq!(exporter.leases(), 1);
        let stats = exporter.stats();
        assert_eq!((stats.minted, stats.handle_bytes), (1, bytes.len() as u64));
    }

    #[test]
    fn a_read_notice_lets_go_of_the_rows_after_the_store_evicted_them() {
        let Setup {
            exporter,
            reader,
            arena,
        } = setup();
        let span = Arc::new(arena.copy_in(&[5; 64]).unwrap());
        let handle = MediaHandle::decode_checked(
            &exporter
                .mint("req", &span, image(), [0; 32], Duration::from_secs(30))
                .unwrap(),
        )
        .unwrap();
        // The store evicts its entry: only the lease still holds the rows.
        drop(span);
        assert!(arena.in_use() > 0);
        let peer = reader
            .attach(&PeerSpec {
                instance: &handle.source_instance,
                devices: &handle.devices,
            })
            .unwrap();
        let mut landing = vec![0u8; 64];
        let region = handle.region.unwrap();
        let transfer = reader
            .post_read(
                peer,
                vec![ReadPart {
                    local_device: 0,
                    remote_device: 0,
                    descs: vec![Desc {
                        local: landing.as_mut_ptr() as usize,
                        remote: usize::try_from(region.addr).unwrap(),
                        len: 64,
                    }],
                }],
                vec![notice::message(
                    notice::EPD_PREFIX,
                    "read",
                    handle.lease_id,
                    0,
                )],
                Instant::now() + Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(reader.state(transfer), TransferState::Done);
        assert_eq!(landing, vec![5; 64]);
        exporter.drain(Instant::now());
        assert_eq!(exporter.leases(), 0);
        assert_eq!(arena.in_use(), 0);
        assert_eq!(exporter.stats().released_read, 1);
    }

    #[test]
    fn leases_expire_and_the_router_settles_the_rest() {
        let Setup {
            exporter, arena, ..
        } = setup();
        let span = Arc::new(arena.copy_in(&[1; 64]).unwrap());
        exporter.mint("a", &span, image(), [0; 32], Duration::from_secs(1));
        exporter.mint("b", &span, image(), [0; 32], Duration::from_secs(30));
        exporter.mint("b", &span, image(), [0; 32], Duration::from_secs(30));
        drop(span);
        exporter.drain(Instant::now() + Duration::from_secs(1) + LEASE_GRACE);
        assert_eq!(exporter.leases(), 2);
        assert_eq!(exporter.settle("b"), 2);
        assert_eq!(arena.in_use(), 0);
        let stats = exporter.stats();
        assert_eq!((stats.expired, stats.released_rpc), (1, 2));
    }

    #[test]
    fn an_ask_is_bounded_by_this_encoders_limits() {
        let Setup { exporter, .. } = setup();
        let ask = |schema, transport: &str, lease_ms, wait_ms| HandleAsk {
            schema,
            transport: transport.to_owned(),
            lease_ms,
            wait_ms,
        };
        assert!(exporter.accepts(&ask(1, "loopback", 0, 0)));
        assert!(!exporter.accepts(&ask(2, "loopback", 0, 0)));
        assert!(!exporter.accepts(&ask(1, "UCX", 0, 0)));
        assert_eq!(exporter.lease(&ask(1, "loopback", 0, 0)), DEFAULT_LEASE);
        assert_eq!(
            exporter.lease(&ask(1, "loopback", 600_000, 0)),
            Duration::from_mins(2)
        );
        assert_eq!(
            exporter.wait(&ask(1, "loopback", 0, 60_000)),
            Duration::from_secs(5)
        );
    }

    #[test]
    fn a_lease_outlives_its_advertised_deadline_by_the_grace() {
        let Setup {
            exporter, arena, ..
        } = setup();
        let span = Arc::new(arena.copy_in(&[1; 64]).unwrap());
        let minted_at = SystemTime::now();
        let handle = MediaHandle::decode_checked(
            &exporter
                .mint("a", &span, image(), [0; 32], Duration::from_secs(1))
                .unwrap(),
        )
        .unwrap();
        let minted_by = SystemTime::now();
        drop(span);
        // The handle advertises the lease the router asked for, not the grace.
        // `mint` reads the clock after `minted_at`, so the bound allows for the
        // time the call took.
        let advertised = UNIX_EPOCH + Duration::from_millis(handle.lease_deadline_unix_ms);
        let lease = advertised.duration_since(minted_at).unwrap();
        let slack = minted_by.duration_since(minted_at).unwrap();
        assert!(
            lease <= Duration::from_secs(1) + slack,
            "{lease:?} (slack {slack:?})"
        );
        // An engine clock running behind may still read until the deadline
        // plus its margin by our clock; the span holds through the grace.
        let now = Instant::now();
        exporter.drain(now + Duration::from_secs(1) + LEASE_GRACE / 2);
        assert_eq!(exporter.leases(), 1);
        assert!(arena.in_use() > 0);
        exporter.drain(now + Duration::from_secs(2) + LEASE_GRACE);
        assert_eq!(exporter.leases(), 0);
        assert_eq!(arena.in_use(), 0);
    }

    #[test]
    fn a_settled_request_gets_no_lease_minted_after_it() {
        let Setup {
            exporter, arena, ..
        } = setup();
        let span = Arc::new(arena.copy_in(&[1; 64]).unwrap());
        // The release overtook an ensure still waiting for its encode.
        assert_eq!(exporter.settle("late"), 0);
        assert!(
            exporter
                .mint("late", &span, image(), [0; 32], Duration::from_secs(30))
                .is_none()
        );
        assert_eq!(exporter.leases(), 0);
        assert!(
            exporter
                .mint("other", &span, image(), [0; 32], Duration::from_secs(30))
                .is_some()
        );
        // Remembered only past any ensure that may still mint.
        exporter.drain(Instant::now() + exporter.settled_memory() + Duration::from_secs(1));
        assert!(lock(&exporter.book).settled.is_empty());
    }

    #[test]
    fn settled_requests_are_bounded_by_count_too() {
        let mut book = Book::default();
        let now = Instant::now();
        for i in 0..SETTLED_CAP + 10 {
            book.settle(&format!("r{i}"), now, Duration::from_mins(1));
        }
        assert_eq!(book.settled.len(), SETTLED_CAP);
        assert_eq!(book.settled_order.len(), SETTLED_CAP);
        assert!(!book.settled.contains_key("r0"));
        assert!(book.settled.contains_key(&format!("r{}", SETTLED_CAP + 9)));
        // Settled again, the newer time stands when the older entry ages out.
        book.settle(
            "r100",
            now + Duration::from_secs(30),
            Duration::from_mins(1),
        );
        book.forget_settled(now + Duration::from_secs(61), Duration::from_mins(1));
        assert_eq!(book.settled.len(), 1);
        assert!(book.settled.contains_key("r100"));
    }

    #[test]
    fn a_lease_past_the_maximum_is_capped_and_never_overflows() {
        let Setup {
            exporter, arena, ..
        } = setup();
        let span = Arc::new(arena.copy_in(&[1; 64]).unwrap());
        let handle = MediaHandle::decode_checked(
            &exporter
                .mint("a", &span, image(), [0; 32], Duration::MAX)
                .unwrap(),
        )
        .unwrap();
        let now_ms = u64::try_from(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis(),
        )
        .unwrap();
        assert!(handle.lease_deadline_unix_ms <= now_ms + 120_000);
    }

    #[test]
    fn the_drain_thread_ends_a_lease_on_its_read_notice() {
        let Setup {
            exporter,
            reader,
            arena,
        } = setup();
        let span = Arc::new(arena.copy_in(&[5; 64]).unwrap());
        let handle = MediaHandle::decode_checked(
            &exporter
                .mint("req", &span, image(), [0; 32], Duration::from_secs(30))
                .unwrap(),
        )
        .unwrap();
        drop(span);
        let peer = reader
            .attach(&PeerSpec {
                instance: &handle.source_instance,
                devices: &handle.devices,
            })
            .unwrap();
        let mut landing = vec![0u8; 64];
        reader
            .post_read(
                peer,
                vec![ReadPart {
                    local_device: 0,
                    remote_device: 0,
                    descs: vec![Desc {
                        local: landing.as_mut_ptr() as usize,
                        remote: usize::try_from(handle.region.unwrap().addr).unwrap(),
                        len: 64,
                    }],
                }],
                vec![notice::message(
                    notice::EPD_PREFIX,
                    "read",
                    handle.lease_id,
                    0,
                )],
                Instant::now() + Duration::from_secs(5),
            )
            .unwrap();
        // No manual drain: the exporter's own thread applies the notice.
        let until = Instant::now() + Duration::from_secs(5);
        while exporter.leases() > 0 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(exporter.leases(), 0);
        assert_eq!(arena.in_use(), 0);
        assert_eq!(exporter.stats().released_read, 1);
    }

    #[test]
    fn a_lazy_exporter_is_built_on_first_use_only() {
        let built = Arc::new(AtomicU64::new(0));
        let count = Arc::clone(&built);
        let lazy = LazyExporter::new(
            "loopback".to_owned(),
            Box::new(move || {
                count.fetch_add(1, Ordering::SeqCst);
                Ok(setup().exporter)
            }),
        );
        let ask = HandleAsk {
            schema: 1,
            transport: "loopback".to_owned(),
            lease_ms: 0,
            wait_ms: 0,
        };
        assert!(lazy.accepts(&ask));
        assert!(lazy.get().is_none());
        assert_eq!(built.load(Ordering::SeqCst), 0);
        assert!(lazy.get_or_build().is_some());
        assert!(lazy.get_or_build().is_some());
        assert!(lazy.get().is_some());
        assert_eq!(built.load(Ordering::SeqCst), 1);
        let failing = LazyExporter::new("loopback".to_owned(), Box::new(|| Err("no".to_owned())));
        assert!(failing.get_or_build().is_none());
        assert!(failing.get_or_build().is_none());
    }
}
