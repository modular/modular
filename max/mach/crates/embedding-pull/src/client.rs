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

//! The consumer side: pull one embedding by `content_key`.

use std::{
    any::Any,
    collections::{HashMap, HashSet},
    fmt, io,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    sync::{OwnedSemaphorePermit, Semaphore},
    task::JoinSet,
    time::Instant,
};

use crate::{
    Meta, REPLY_LEN, ReplyError, VERSION_2, clamp_range, decode_reply, decode_reply_version,
    encode_request, encode_request_v2, status,
};

/// One pulled embedding: `[rows, hidden]` bf16, row-major.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PulledEmbedding {
    /// Embedding rows.
    pub rows: u64,
    /// Row width.
    pub hidden: u64,
    /// `rows * hidden * 2` bytes, or empty when [`device`](Self::device)
    /// holds them. Owned by the result: a READ into host memory is copied
    /// out of the landing as it completes.
    pub bytes: Arc<[u8]>,
    /// How the bytes arrived.
    pub transport: Transport,
    /// Where a READ landed the rows in GPU memory, instead of `bytes`.
    pub device: Option<DeviceRows>,
}

impl PulledEmbedding {
    /// The `rows * hidden * 2` row bytes when they are in host memory;
    /// empty when they landed in GPU memory.
    #[must_use]
    pub fn row_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Stable metric-attribute label for how this pull's rows arrived: `tcp`,
    /// `rdma` for a READ that landed in host memory, or `rdma_gpu` for one
    /// that landed straight in GPU memory. Per pull, not per configuration: a
    /// GPU landing still takes host rows, and GPU rows land in host memory
    /// when the link has no GPU landing.
    #[must_use]
    pub fn transport_label(&self) -> &'static str {
        match self.transport {
            Transport::Rdma if self.device.is_some() => "rdma_gpu",
            transport => transport.label(),
        }
    }
}

/// Rows a READ landed in the puller's GPU landing region: `len` bytes at
/// `offset` from its base. The region stays reserved while any clone lives.
#[derive(Clone)]
pub struct DeviceRows {
    /// Byte offset from the landing region's base.
    pub offset: usize,
    /// Byte length, `rows * hidden * 2`.
    pub len: usize,
    keep: Arc<dyn Any + Send + Sync>,
}

impl DeviceRows {
    /// Rows at `offset`, reserved while `keep` lives.
    #[must_use]
    pub fn new(offset: usize, len: usize, keep: Arc<dyn Any + Send + Sync>) -> Self {
        Self { offset, len, keep }
    }

    /// What reserves the rows; dropping every clone frees them.
    #[must_use]
    pub fn keepalive(&self) -> Arc<dyn Any + Send + Sync> {
        Arc::clone(&self.keep)
    }
}

impl fmt::Debug for DeviceRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceRows")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl PartialEq for DeviceRows {
    fn eq(&self, other: &Self) -> bool {
        self.offset == other.offset && self.len == other.len && Arc::ptr_eq(&self.keep, &other.keep)
    }
}

impl Eq for DeviceRows {}

/// How a pull's bytes crossed the network.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    /// The version 1 or 2 TCP data plane.
    Tcp,
    /// A one-sided NIXL READ through a media handle.
    Rdma,
}

impl Transport {
    /// Stable metric-attribute label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Transport::Tcp => "tcp",
            Transport::Rdma => "rdma",
        }
    }
}

/// Why a pull did not produce an embedding. Every variant is recoverable by
/// encoding locally, which is what the engine does.
#[derive(Debug)]
pub enum PullError {
    /// Connecting, writing or reading the socket failed.
    Io(io::Error),
    /// The whole pull did not finish within the caller's deadline.
    Timeout,
    /// The producer answered with a non-`OK` status (see [`status`]).
    Status(i32),
    /// The peer does not speak this protocol version.
    Protocol,
    /// The producer serves another model, tower or checkpoint.
    Incompatible,
    /// The producer described a blob the caller cannot use: an unknown dtype,
    /// an overflowing shape, or more bytes than the caller allows.
    BadMeta(Meta),
}

impl core::fmt::Display for PullError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            PullError::Io(e) => write!(f, "embedding pull i/o: {e}"),
            PullError::Timeout => f.write_str("embedding pull timed out"),
            PullError::Status(s) => {
                let name = match *s {
                    status::UNKNOWN => "unknown key",
                    status::FAILED => "encode failed",
                    status::TIMEOUT => "encode timed out",
                    _ => "unrecognized status",
                };
                write!(f, "producer refused the pull: {name} ({s})")
            }
            PullError::Protocol => f.write_str("producer speaks another embedding-pull version"),
            PullError::Incompatible => {
                f.write_str("producer serves another model, tower or checkpoint")
            }
            PullError::BadMeta(m) => write!(
                f,
                "producer described an unusable blob: dtype {} rows {} hidden {}",
                m.dtype, m.rows, m.hidden
            ),
        }
    }
}

impl std::error::Error for PullError {}

impl From<io::Error> for PullError {
    fn from(e: io::Error) -> Self {
        PullError::Io(e)
    }
}

/// Pulls `key` from the producer at `addr` (`host:port`). The producer must
/// report the caller's `compat` digest; `max_bytes` bounds the allocation its
/// reply can request; `deadline` bounds the whole exchange, and the producer is
/// told how much of it remains so it stops waiting when the caller would.
pub async fn pull(
    addr: &str,
    key: i64,
    compat: &[u8; 32],
    max_bytes: u64,
    deadline: Duration,
) -> Result<PulledEmbedding, PullError> {
    let until = Instant::now() + deadline;
    tokio::time::timeout_at(until, pull_inner(addr, key, compat, max_bytes, until))
        .await
        .map_err(|_| PullError::Timeout)?
}

async fn pull_inner(
    addr: &str,
    key: i64,
    compat: &[u8; 32],
    max_bytes: u64,
    until: Instant,
) -> Result<PulledEmbedding, PullError> {
    let mut stream = TcpStream::connect(addr).await?;
    stream.set_nodelay(true)?;
    let left = until.saturating_duration_since(Instant::now());
    let wait_ms = u32::try_from(left.as_millis()).unwrap_or(u32::MAX);
    stream.write_all(&encode_request(key, wait_ms)).await?;

    let mut hdr = [0u8; REPLY_LEN];
    stream.read_exact(&mut hdr).await?;
    let meta = decode_reply(&hdr).map_err(|e| match e {
        ReplyError::Protocol | ReplyError::Version(_) => PullError::Protocol,
        ReplyError::Status(s) => PullError::Status(s),
    })?;
    if &meta.compat != compat {
        return Err(PullError::Incompatible);
    }
    let len = meta
        .byte_len()
        .filter(|&n| n > 0 && n <= max_bytes)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(PullError::BadMeta(meta))?;

    // Read straight into the shared buffer: one allocation, no second copy.
    // SAFETY: all-zero bytes are a valid `[u8]`.
    let mut bytes: Arc<[u8]> = unsafe { Arc::<[u8]>::new_zeroed_slice(len).assume_init() };
    let buf = Arc::get_mut(&mut bytes).ok_or(PullError::BadMeta(meta))?;
    stream.read_exact(buf).await?;
    Ok(PulledEmbedding {
        rows: meta.rows,
        hidden: meta.hidden,
        bytes,
        transport: Transport::Tcp,
        device: None,
    })
}

/// No stripe is smaller than this, so a small blob uses fewer connections.
const MIN_STRIPE_BYTES: u64 = 1 << 20;
/// A pooled connection idle longer than this is dropped rather than reused; it
/// stays under the server's 30 s idle limit.
const POOL_IDLE: Duration = Duration::from_secs(20);
/// Idle connections kept per endpoint.
const POOL_CAP: usize = 64;
/// Pull slots an engine runs at once by default (`--encoder-pull-concurrency`),
/// which with the stripe count sizes the default connection cap.
const DEFAULT_PULL_SLOTS: usize = 16;
/// How often a stripe at the connection cap looks for a returned connection.
const CAP_RETRY: Duration = Duration::from_millis(1);
/// How long an endpoint that refused version 2 is pulled with version 1 before
/// version 2 is tried again (the encoder may have been upgraded).
const V1_RETRY: Duration = Duration::from_mins(1);

/// Pulls embeddings over version 2 frames, striping each blob across up to
/// `stripes` pooled connections to the producer. Shared by every pull of one
/// engine.
#[derive(Debug)]
pub struct Puller {
    stripes: usize,
    pool: Arc<Pool>,
    #[cfg(feature = "rdma")]
    rdma: Option<Arc<crate::rdma::RdmaPuller>>,
}

/// Connections per endpoint, idle and in use, and what each endpoint speaks.
#[derive(Debug)]
pub(crate) struct Pool {
    idle: Mutex<HashMap<String, Vec<Conn>>>,
    v1_until: Mutex<HashMap<String, Instant>>,
    /// Endpoints that have answered version 2: a reset from one of them is a
    /// network or load problem, never a reason to fall back to version 1.
    v2_seen: Mutex<HashSet<String>>,
    /// Open connections per endpoint, idle ones included, so one engine
    /// never holds more than `max_per_endpoint` of an encoder's connections.
    open: Mutex<HashMap<String, Arc<Semaphore>>>,
    max_per_endpoint: usize,
}

/// An open connection and the endpoint permit it holds.
#[derive(Debug)]
pub(crate) struct Conn {
    stream: TcpStream,
    since: Instant,
    _permit: OwnedSemaphorePermit,
}

/// How one stripe failed.
enum StripeError {
    /// The producer only speaks version 1: it answered a version 2 request
    /// with a version 1 header, or closed without answering (an older producer).
    OldPeer,
    Pull(PullError),
}

impl From<io::Error> for StripeError {
    fn from(e: io::Error) -> Self {
        StripeError::Pull(PullError::Io(e))
    }
}

/// The receive buffer the stripe tasks fill. Each task writes only its own
/// range through `base` and holds an `Arc` of this, so the allocation outlives
/// every writer, including tasks still running after the pull gave up.
struct StripeBuf {
    base: *mut u8,
    owner: Arc<[u8]>,
}

// SAFETY: `base` points into `owner`'s allocation, which `StripeBuf` keeps
// alive. Writers touch disjoint ranges, and `owner` is read only once every
// writer has finished.
unsafe impl Send for StripeBuf {}
// SAFETY: as above; shared access never reads or writes through `owner` while
// a writer can still run.
unsafe impl Sync for StripeBuf {}

impl Puller {
    /// A puller striping each blob over at most `stripes` connections; `1`
    /// still pools connections but sends each blob over one.
    #[must_use]
    pub fn new(stripes: usize) -> Self {
        let stripes = stripes.max(1);
        Self {
            stripes,
            pool: Arc::new(Pool::new(stripes * DEFAULT_PULL_SLOTS)),
            #[cfg(feature = "rdma")]
            rdma: None,
        }
    }

    /// Caps the connections this puller opens to any one producer, idle ones
    /// included, at `max` (at least 1). A producer's
    /// `--max-data-connections` must cover this times the engines that pull
    /// from it; past it the producer closes connections on accept.
    #[must_use]
    pub fn max_connections_per_endpoint(mut self, max: usize) -> Self {
        self.pool = Arc::new(Pool::new(max));
        self
    }

    /// Whether pulls from `addr` currently go straight to version 1.
    #[cfg(test)]
    pub(crate) fn pins_version_1(&self, addr: &str) -> bool {
        self.pool.speaks_v1_only(addr)
    }

    /// A puller that reads media handles through `rdma` and pulls by
    /// endpoint over striped TCP.
    #[cfg(feature = "rdma")]
    #[must_use]
    pub fn with_rdma(stripes: usize, rdma: Arc<crate::rdma::RdmaPuller>) -> Self {
        Self {
            rdma: Some(rdma),
            ..Self::new(stripes)
        }
    }

    /// The RDMA side of this puller, if it has one.
    #[cfg(feature = "rdma")]
    #[must_use]
    pub fn rdma(&self) -> Option<&Arc<crate::rdma::RdmaPuller>> {
        self.rdma.as_ref()
    }

    /// Drops the RDMA side, and with it the landing memory, so this puller
    /// only pulls by endpoint over TCP.
    #[cfg(feature = "rdma")]
    pub fn drop_rdma(&mut self) {
        self.rdma = None;
    }

    /// Pulls `key` from the producer at `addr`, with the same contract as
    /// [`pull`]: the producer must report `compat`, the blob may not exceed
    /// `max_bytes`, and `deadline` bounds the whole pull. Stripes are sized
    /// from `max_bytes`, which the caller derives from the image's layout, so
    /// every stripe is requested at once.
    pub async fn pull(
        &self,
        addr: &str,
        key: i64,
        compat: &[u8; 32],
        max_bytes: u64,
        deadline: Duration,
    ) -> Result<PulledEmbedding, PullError> {
        let until = Instant::now() + deadline;
        tokio::time::timeout_at(until, self.pull_inner(addr, key, compat, max_bytes, until))
            .await
            .map_err(|_| PullError::Timeout)?
    }

    async fn pull_inner(
        &self,
        addr: &str,
        key: i64,
        compat: &[u8; 32],
        max_bytes: u64,
        until: Instant,
    ) -> Result<PulledEmbedding, PullError> {
        if self.pool.speaks_v1_only(addr) {
            return pull_inner(addr, key, compat, max_bytes, until).await;
        }
        match self.pull_striped(addr, key, compat, max_bytes, until).await {
            Ok(pulled) => Ok(pulled),
            Err(StripeError::OldPeer) => {
                self.pool
                    .v1_until
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(addr.to_owned(), Instant::now() + V1_RETRY);
                pull_inner(addr, key, compat, max_bytes, until).await
            }
            Err(StripeError::Pull(e)) => Err(e),
        }
    }

    /// Runs each stripe as its own task: the kernel's copy into the buffer is
    /// the bottleneck of a large pull once the wire is striped, and one task
    /// would do every stripe's copy on one core.
    async fn pull_striped(
        &self,
        addr: &str,
        key: i64,
        compat: &[u8; 32],
        max_bytes: u64,
        until: Instant,
    ) -> Result<PulledEmbedding, StripeError> {
        let bad = || StripeError::Pull(PullError::BadMeta(Meta::default()));
        let cap = usize::try_from(max_bytes)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(bad)?;
        let wanted = usize::try_from(max_bytes.div_ceil(MIN_STRIPE_BYTES)).unwrap_or(usize::MAX);
        let stripe_len = cap.div_ceil(self.stripes.min(wanted).max(1));
        // SAFETY: all-zero bytes are a valid `[u8]`.
        let mut owner: Arc<[u8]> = unsafe { Arc::<[u8]>::new_zeroed_slice(cap).assume_init() };
        let base = Arc::get_mut(&mut owner).ok_or_else(bad)?.as_mut_ptr();
        let buf = Arc::new(StripeBuf { base, owner });
        let mut tasks = JoinSet::new();
        for offset in (0..cap).step_by(stripe_len) {
            let len = stripe_len.min(cap - offset);
            let (pool, buf, addr, compat) = (
                Arc::clone(&self.pool),
                Arc::clone(&buf),
                addr.to_owned(),
                *compat,
            );
            tasks.spawn(async move {
                // SAFETY: `[offset, offset + len)` lies inside the `cap`-byte
                // allocation, no other task's range overlaps it, and `buf`,
                // held by this task, keeps the allocation alive.
                let chunk = unsafe { std::slice::from_raw_parts_mut(buf.base.add(offset), len) };
                pool.stripe(&addr, key, &compat, max_bytes, until, offset as u64, chunk)
                    .await
            });
        }
        let mut meta: Option<Meta> = None;
        while let Some(joined) = tasks.join_next().await {
            let got =
                joined.map_err(|e| StripeError::Pull(PullError::Io(io::Error::other(e))))??;
            if meta.is_some_and(|m| m != got) {
                return Err(StripeError::Pull(PullError::BadMeta(got)));
            }
            meta = Some(got);
        }
        let meta = meta.ok_or_else(bad)?;
        let total = meta
            .byte_len()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(StripeError::Pull(PullError::BadMeta(meta)))?;
        // Every task has finished, so nothing writes through `base` any more.
        let bytes = match Arc::try_unwrap(buf) {
            Ok(buf) => buf.owner,
            // SAFETY: as above; this only reads, and no writer remains.
            Err(buf) => Arc::from(unsafe { std::slice::from_raw_parts(buf.base, cap) }),
        };
        // The layout-derived bound is exact in practice; a smaller blob
        // arrived whole in the leading stripes and is cut to size.
        let bytes = if total < cap {
            Arc::from(&bytes[..total])
        } else {
            bytes
        };
        Ok(PulledEmbedding {
            rows: meta.rows,
            hidden: meta.hidden,
            bytes,
            transport: Transport::Tcp,
            device: None,
        })
    }
}

impl Pool {
    pub(crate) fn new(max_per_endpoint: usize) -> Self {
        Self {
            idle: Mutex::default(),
            v1_until: Mutex::default(),
            v2_seen: Mutex::default(),
            open: Mutex::default(),
            max_per_endpoint: max_per_endpoint.max(1),
        }
    }

    /// A connection to `addr`: an idle one unless `fresh`, else a new one
    /// once the endpoint is under its cap. At the cap it waits for either,
    /// since connections in use come back to the idle pool, not the cap; a
    /// `fresh` checkout closes an idle connection instead, because idle ones
    /// hold permits it would otherwise wait out its deadline for.
    /// Returns whether the connection was reused.
    async fn checkout(
        &self,
        addr: &str,
        until: Instant,
        fresh: bool,
    ) -> Result<(Conn, bool), StripeError> {
        let permits = Arc::clone(
            self.open
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(addr.to_owned())
                .or_insert_with(|| Arc::new(Semaphore::new(self.max_per_endpoint))),
        );
        loop {
            if !fresh && let Some(conn) = self.take(addr) {
                return Ok((conn, true));
            }
            if let Ok(permit) = Arc::clone(&permits).try_acquire_owned() {
                let stream = TcpStream::connect(addr).await?;
                stream.set_nodelay(true)?;
                let conn = Conn {
                    stream,
                    since: Instant::now(),
                    _permit: permit,
                };
                return Ok((conn, false));
            }
            if fresh && self.evict(addr) {
                continue;
            }
            if Instant::now() >= until {
                return Err(StripeError::Pull(PullError::Timeout));
            }
            tokio::time::sleep(CAP_RETRY).await;
        }
    }

    fn speaks_v1_only(&self, addr: &str) -> bool {
        let mut v1 = self.v1_until.lock().unwrap_or_else(PoisonError::into_inner);
        match v1.get(addr) {
            Some(&until) if Instant::now() < until => true,
            Some(_) => {
                v1.remove(addr);
                false
            }
            None => false,
        }
    }

    /// Fetches the blob's `[offset, offset + chunk.len())` into `chunk` and
    /// returns the blob's validated meta. A pooled connection that fails
    /// before answering is retried once on a fresh one: it may have been
    /// closed by the producer while idle.
    #[allow(clippy::too_many_arguments)]
    async fn stripe(
        &self,
        addr: &str,
        key: i64,
        compat: &[u8; 32],
        max_bytes: u64,
        until: Instant,
        offset: u64,
        chunk: &mut [u8],
    ) -> Result<Meta, StripeError> {
        let (conn, reused) = self.checkout(addr, until, false).await?;
        let conn = if reused {
            match exchange(conn, key, compat, max_bytes, until, offset, chunk).await {
                Ok((meta, conn)) => {
                    self.put(addr, conn);
                    return Ok(meta);
                }
                // Closed by the producer while idle: retry on a new one.
                Err(Exchange::BeforeReply(_)) => self.checkout(addr, until, true).await?.0,
                Err(Exchange::OldVersion) => return Err(StripeError::OldPeer),
                Err(Exchange::After(e)) => return Err(StripeError::Pull(e)),
            }
        } else {
            conn
        };
        match exchange(conn, key, compat, max_bytes, until, offset, chunk).await {
            Ok((meta, conn)) => {
                self.lock_v2_seen().insert(addr.to_owned());
                self.put(addr, conn);
                Ok(meta)
            }
            Err(Exchange::OldVersion) => Err(StripeError::OldPeer),
            // A producer that predates the version reply closes on a
            // version 2 frame; one that has answered version 2 before is not
            // downgraded by a reset (an accept limit, a restart).
            Err(Exchange::BeforeReply(e))
                if matches!(
                    e.kind(),
                    io::ErrorKind::UnexpectedEof
                        | io::ErrorKind::ConnectionReset
                        | io::ErrorKind::BrokenPipe
                ) && !self.lock_v2_seen().contains(addr) =>
            {
                Err(StripeError::OldPeer)
            }
            Err(Exchange::BeforeReply(e)) => Err(StripeError::Pull(PullError::Io(e))),
            Err(Exchange::After(e)) => Err(StripeError::Pull(e)),
        }
    }

    fn lock_v2_seen(&self) -> std::sync::MutexGuard<'_, HashSet<String>> {
        self.v2_seen.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn take(&self, addr: &str) -> Option<Conn> {
        let mut idle = self.idle.lock().unwrap_or_else(PoisonError::into_inner);
        let conns = idle.get_mut(addr)?;
        while let Some(conn) = conns.pop() {
            if conn.since.elapsed() < POOL_IDLE {
                return Some(conn);
            }
        }
        None
    }

    /// Closes one idle connection to `addr`, returning its permit.
    fn evict(&self, addr: &str) -> bool {
        let mut idle = self.idle.lock().unwrap_or_else(PoisonError::into_inner);
        idle.get_mut(addr).and_then(Vec::pop).is_some()
    }

    pub(crate) fn put(&self, addr: &str, mut conn: Conn) {
        let mut idle = self.idle.lock().unwrap_or_else(PoisonError::into_inner);
        let conns = idle.entry(addr.to_owned()).or_default();
        if conns.len() < POOL_CAP {
            conn.since = Instant::now();
            conns.push(conn);
        }
    }
}

/// How one ranged exchange failed: before any reply byte arrived (the
/// connection may be stale, or the peer may not speak version 2), or after.
enum Exchange {
    BeforeReply(io::Error),
    /// A version 1 header: the producer does not speak version 2.
    OldVersion,
    After(PullError),
}

/// One version 2 request and its reply on `conn`, which is handed back for
/// reuse once the reply is fully read.
async fn exchange(
    mut conn: Conn,
    key: i64,
    compat: &[u8; 32],
    max_bytes: u64,
    until: Instant,
    offset: u64,
    chunk: &mut [u8],
) -> Result<(Meta, Conn), Exchange> {
    let left = until.saturating_duration_since(Instant::now());
    let wait_ms = u32::try_from(left.as_millis()).unwrap_or(u32::MAX);
    let req = encode_request_v2(key, wait_ms, offset, chunk.len() as u64);
    let stream = &mut conn.stream;
    stream
        .write_all(&req)
        .await
        .map_err(Exchange::BeforeReply)?;
    let mut hdr = [0u8; REPLY_LEN];
    stream
        .read_exact(&mut hdr)
        .await
        .map_err(Exchange::BeforeReply)?;
    let meta = decode_reply_version(VERSION_2, &hdr).map_err(|e| match e {
        ReplyError::Version(v) if v < VERSION_2 => Exchange::OldVersion,
        ReplyError::Protocol | ReplyError::Version(_) => Exchange::After(PullError::Protocol),
        ReplyError::Status(s) => Exchange::After(PullError::Status(s)),
    })?;
    if &meta.compat != compat {
        return Err(Exchange::After(PullError::Incompatible));
    }
    let total = meta
        .byte_len()
        .filter(|&n| n > 0 && n <= max_bytes)
        .ok_or(Exchange::After(PullError::BadMeta(meta)))?;
    let (_, n) = clamp_range(total, offset, chunk.len() as u64);
    let n = usize::try_from(n).map_err(|_| Exchange::After(PullError::BadMeta(meta)))?;
    stream
        .read_exact(&mut chunk[..n])
        .await
        .map_err(|e| Exchange::After(PullError::Io(e)))?;
    Ok((meta, conn))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pulled(transport: Transport, device: bool) -> PulledEmbedding {
        PulledEmbedding {
            rows: 1,
            hidden: 2,
            bytes: Arc::from(&[][..]),
            transport,
            device: device.then(|| DeviceRows::new(0, 4, Arc::new(()))),
        }
    }

    #[test]
    fn the_label_names_where_the_rows_landed() {
        assert_eq!(pulled(Transport::Tcp, false).transport_label(), "tcp");
        assert_eq!(pulled(Transport::Rdma, false).transport_label(), "rdma");
        assert_eq!(pulled(Transport::Rdma, true).transport_label(), "rdma_gpu");
    }
}
