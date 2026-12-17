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

//! The producer side: answer pulls from whatever store the producer keeps.

use std::{future::Future, io, pin::Pin, sync::Arc, time::Duration};

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::Semaphore,
};
use tracing::{debug, warn};

use crate::{
    MAGIC, Meta, RANGE_LEN, REQ_LEN, VERSION, clamp_range, decode_range, decode_request_head,
    encode_reply_version, status,
};

/// The result of looking a key up in the producer's store.
#[derive(Clone, Debug)]
pub enum Lookup {
    /// The encode finished: its shape and bytes. The served compat digest is
    /// the server's own, whatever the store put in `Meta::compat`.
    Ready(Meta, Arc<[u8]>),
    /// As `Ready`, with the bytes in registered memory that a media handle
    /// can name.
    #[cfg(feature = "rdma")]
    Registered(Meta, Arc<crate::rdma::Span>),
    /// As `Registered`, with the rows in registered GPU memory, and a host
    /// copy for pullers that fetch them over TCP.
    #[cfg(feature = "rdma")]
    Device(Meta, Arc<crate::rdma::Span>, Arc<[u8]>),
    /// The key is not (or no longer) held.
    Unknown,
    /// The encode of this key failed.
    Failed,
}

/// The producer's store as the server sees it.
pub trait EmbeddingLookup: Send + Sync + 'static {
    /// Resolves `key`, waiting for an in-flight encode of it to finish.
    /// [`serve`] bounds the wait and drops the future when the puller leaves,
    /// so it must be cancel-safe.
    fn wait_ready(&self, key: i64) -> Pin<Box<dyn Future<Output = Lookup> + Send + '_>>;
}

/// Bounds on what peers can hold on the producer.
#[derive(Clone, Copy, Debug)]
pub struct ServeLimits {
    /// Longest a pull waits for an in-flight encode, whatever the puller asks.
    pub encode_wait: Duration,
    /// How long a peer may take to send its request or to take the reply.
    pub idle: Duration,
    /// Concurrent connections; one past this is closed on accept.
    pub max_connections: usize,
}

impl ServeLimits {
    /// The limits with the given encode wait and production defaults
    /// otherwise.
    #[must_use]
    pub fn with_encode_wait(encode_wait: Duration) -> Self {
        Self {
            encode_wait,
            idle: Duration::from_secs(30),
            max_connections: 1024,
        }
    }
}

/// Everything a connection needs besides its store.
struct Ctx {
    limits: ServeLimits,
    compat: [u8; 32],
}

/// Accepts connections on `listener` forever, answering pulls from `store`
/// under the `compat` digest. A failed accept (fd exhaustion, a reset peer) is
/// logged and retried rather than ending the data plane.
pub async fn serve<S: EmbeddingLookup>(
    listener: TcpListener,
    store: Arc<S>,
    limits: ServeLimits,
    compat: [u8; 32],
) -> io::Result<()> {
    serve_ctx(listener, store, Ctx { limits, compat }).await
}

async fn serve_ctx<S: EmbeddingLookup>(
    listener: TcpListener,
    store: Arc<S>,
    ctx: Ctx,
) -> io::Result<()> {
    let ctx = Arc::new(ctx);
    let slots = Arc::new(Semaphore::new(ctx.limits.max_connections));
    loop {
        let (stream, peer) = match listener.accept().await {
            Ok(accepted) => accepted,
            Err(e) => {
                warn!(error = %e, "embedding pull accept failed");
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            }
        };
        // A refusal is the overload signal itself; logging each one would
        // flood the log at exactly that moment.
        let Ok(slot) = Arc::clone(&slots).try_acquire_owned() else {
            debug!(%peer, "embedding pull connection refused: at the connection cap");
            continue;
        };
        let (store, ctx) = (Arc::clone(&store), Arc::clone(&ctx));
        tokio::spawn(async move {
            let _slot = slot;
            if let Err(e) = handle(stream, store.as_ref(), &ctx).await
                && e.kind() != io::ErrorKind::UnexpectedEof
            {
                debug!(%peer, error = %e, "embedding pull connection failed");
            }
        });
    }
}

async fn timed<T>(limit: Duration, io: impl Future<Output = io::Result<T>>) -> io::Result<T> {
    tokio::time::timeout(limit, io)
        .await
        .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "embedding pull peer idle"))?
}

/// Resolves when the peer closes its end: after its request it sends nothing,
/// so the socket turns readable only on EOF (or a protocol violation, which
/// ends the exchange just the same).
async fn peer_gone(stream: &TcpStream) {
    let mut probe = [0u8; 1];
    loop {
        if stream.readable().await.is_err() {
            return;
        }
        match stream.try_read(&mut probe) {
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
            _ => return,
        }
    }
}

/// Serves one connection: a single version 1 exchange, or version 2
/// exchanges until the peer closes or idles past `limits.idle` between
/// requests.
async fn handle<S: EmbeddingLookup>(mut stream: TcpStream, store: &S, ctx: &Ctx) -> io::Result<()> {
    stream.set_nodelay(true)?;
    let idle = ctx.limits.idle;
    let mut first = true;
    loop {
        let mut req = [0u8; REQ_LEN];
        match timed(idle, stream.read_exact(&mut req)).await {
            Ok(_) => {}
            // A pooled connection's peer closing or idling out between
            // requests is the normal end of the connection.
            Err(_) if !first => return Ok(()),
            Err(e) => return Err(e),
        }
        first = false;
        let Some((version, key, wait_ms)) = decode_request_head(&req) else {
            // A puller of another version gets a version 1 header back, so it
            // can tell a version mismatch from a broken peer.
            if req[0..4] == MAGIC.to_le_bytes() {
                timed(
                    ctx.limits.idle,
                    stream.write_all(&encode_reply_version(
                        VERSION,
                        status::FAILED,
                        &Meta::default(),
                    )),
                )
                .await?;
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not an embedding-pull request of a known version",
            ));
        };
        let range = if version == VERSION {
            None
        } else {
            let mut tail = [0u8; RANGE_LEN];
            timed(idle, stream.read_exact(&mut tail)).await?;
            Some(decode_range(&tail))
        };
        if !answer(&mut stream, store, ctx, version, key, wait_ms, range).await? {
            return Ok(());
        }
        if version == VERSION {
            return Ok(());
        }
    }
}

/// Rows a lookup found, wherever the store keeps them.
enum Rows {
    Heap(Arc<[u8]>),
    #[cfg(feature = "rdma")]
    Registered(Arc<crate::rdma::Span>),
}

impl Rows {
    fn as_slice(&self) -> &[u8] {
        match self {
            Rows::Heap(bytes) => bytes,
            #[cfg(feature = "rdma")]
            Rows::Registered(span) => span.as_slice(),
        }
    }
}

/// Answers one request; `Ok(false)` when the peer left while it waited.
async fn answer<S: EmbeddingLookup>(
    stream: &mut TcpStream,
    store: &S,
    ctx: &Ctx,
    version: u16,
    key: i64,
    wait_ms: u32,
    range: Option<(u64, u64)>,
) -> io::Result<bool> {
    let idle = ctx.limits.idle;
    let wait = ctx
        .limits
        .encode_wait
        .min(Duration::from_millis(u64::from(wait_ms)));
    let lookup = tokio::select! {
        lookup = tokio::time::timeout(wait, store.wait_ready(key)) => lookup,
        () = peer_gone(stream) => return Ok(false),
    };
    let found = match lookup {
        Ok(Lookup::Ready(meta, bytes)) => Some((meta, Rows::Heap(bytes))),
        #[cfg(feature = "rdma")]
        Ok(Lookup::Registered(meta, span)) => Some((meta, Rows::Registered(span))),
        #[cfg(feature = "rdma")]
        Ok(Lookup::Device(meta, _, bytes)) => Some((meta, Rows::Heap(bytes))),
        Ok(Lookup::Unknown) => return reply_status(stream, idle, version, status::UNKNOWN).await,
        Ok(Lookup::Failed) => return reply_status(stream, idle, version, status::FAILED).await,
        Err(_) => return reply_status(stream, idle, version, status::TIMEOUT).await,
    };
    let Some((meta, rows)) = found else {
        unreachable!("every other lookup returned above")
    };
    let bytes = rows.as_slice();
    // A shape that disagrees with the bytes would hand the consumer a
    // truncated or misread blob as a valid one.
    if meta.byte_len() != Some(bytes.len() as u64) || bytes.is_empty() {
        warn!(
            key,
            rows = meta.rows,
            hidden = meta.hidden,
            len = bytes.len(),
            "store holds a blob whose shape disagrees with its bytes"
        );
        return reply_status(stream, idle, version, status::FAILED).await;
    }
    let meta = Meta {
        compat: ctx.compat,
        ..meta
    };
    timed(
        idle,
        stream.write_all(&encode_reply_version(version, status::OK, &meta)),
    )
    .await?;
    let body = match range {
        None => bytes,
        Some((offset, len)) => {
            // `bytes.len()` equals `meta.byte_len()`, checked above, so the
            // clamped range indexes inside it.
            let (start, n) = clamp_range(bytes.len() as u64, offset, len);
            let start = usize::try_from(start).unwrap_or(bytes.len());
            let n = usize::try_from(n).unwrap_or(0);
            &bytes[start..start + n]
        }
    };
    timed(idle, stream.write_all(body)).await?;
    Ok(true)
}

async fn reply_status(
    stream: &mut TcpStream,
    idle: Duration,
    version: u16,
    code: i32,
) -> io::Result<bool> {
    timed(
        idle,
        stream.write_all(&encode_reply_version(version, code, &Meta::default())),
    )
    .await?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use tokio::sync::Notify;

    use super::*;
    use crate::{
        DTYPE_BF16, PullError, Puller, REPLY_LEN, VERSION_2, encode_reply, encode_request, pull,
    };

    const COMPAT: [u8; 32] = [3; 32];
    const SECOND: Duration = Duration::from_secs(1);

    #[derive(Default)]
    struct MapStore {
        blobs: std::sync::Mutex<HashMap<i64, Lookup>>,
        ready: Notify,
    }

    impl MapStore {
        fn put(&self, key: i64, value: Lookup) {
            self.blobs.lock().unwrap().insert(key, value);
            self.ready.notify_waiters();
        }
    }

    impl EmbeddingLookup for MapStore {
        fn wait_ready(&self, key: i64) -> Pin<Box<dyn Future<Output = Lookup> + Send + '_>> {
            Box::pin(async move {
                loop {
                    let notified = self.ready.notified();
                    if let Some(v) = self.blobs.lock().unwrap().get(&key).cloned() {
                        return v;
                    }
                    notified.await;
                }
            })
        }
    }

    async fn start_with(store: Arc<MapStore>, limits: ServeLimits) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(serve(listener, store, limits, COMPAT));
        addr
    }

    async fn start(store: Arc<MapStore>, wait: Duration) -> String {
        start_with(store, ServeLimits::with_encode_wait(wait)).await
    }

    fn blob(rows: u64, hidden: u64) -> Lookup {
        let bytes: Vec<u8> = (0..rows * hidden * 2).map(|i| (i % 251) as u8).collect();
        Lookup::Ready(
            Meta {
                dtype: DTYPE_BF16,
                rows,
                hidden,
                compat: [0; 32],
            },
            bytes.into(),
        )
    }

    #[tokio::test]
    async fn pulls_a_ready_blob_byte_for_byte_under_the_servers_digest() {
        let store = Arc::new(MapStore::default());
        let Lookup::Ready(_, expected) = blob(3, 8) else {
            unreachable!()
        };
        store.put(7, blob(3, 8));
        let addr = start(Arc::clone(&store), SECOND).await;
        let got = pull(&addr, 7, &COMPAT, 1 << 20, SECOND).await.unwrap();
        assert_eq!((got.rows, got.hidden), (3, 8));
        assert_eq!(got.bytes, expected);
    }

    #[tokio::test]
    async fn a_producer_with_another_digest_is_refused() {
        let store = Arc::new(MapStore::default());
        store.put(7, blob(3, 8));
        let addr = start(Arc::clone(&store), SECOND).await;
        assert!(matches!(
            pull(&addr, 7, &[9; 32], 1 << 20, SECOND).await,
            Err(PullError::Incompatible)
        ));
    }

    #[tokio::test]
    async fn a_pull_waits_for_an_in_flight_encode() {
        let store = Arc::new(MapStore::default());
        let addr = start(Arc::clone(&store), SECOND).await;
        let pulling = tokio::spawn(async move { pull(&addr, 9, &COMPAT, 1 << 20, SECOND).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        store.put(9, blob(2, 4));
        let got = pulling.await.unwrap().unwrap();
        assert_eq!(got.bytes.len(), 2 * 4 * 2);
    }

    #[tokio::test]
    async fn unknown_failed_and_timed_out_keys_are_typed() {
        let store = Arc::new(MapStore::default());
        store.put(1, Lookup::Unknown);
        store.put(2, Lookup::Failed);
        let addr = start(Arc::clone(&store), Duration::from_millis(50)).await;
        assert!(matches!(
            pull(&addr, 1, &COMPAT, 1 << 20, SECOND).await,
            Err(PullError::Status(status::UNKNOWN))
        ));
        assert!(matches!(
            pull(&addr, 2, &COMPAT, 1 << 20, SECOND).await,
            Err(PullError::Status(status::FAILED))
        ));
        assert!(matches!(
            pull(&addr, 3, &COMPAT, 1 << 20, SECOND).await,
            Err(PullError::Status(status::TIMEOUT))
        ));
    }

    #[tokio::test]
    async fn an_oversized_blob_is_refused_before_allocating() {
        let store = Arc::new(MapStore::default());
        store.put(4, blob(16, 16));
        let addr = start(Arc::clone(&store), SECOND).await;
        assert!(matches!(
            pull(&addr, 4, &COMPAT, 100, SECOND).await,
            Err(PullError::BadMeta(_))
        ));
    }

    #[tokio::test]
    async fn the_client_deadline_bounds_the_whole_pull() {
        let store = Arc::new(MapStore::default());
        let addr = start(Arc::clone(&store), Duration::from_secs(10)).await;
        // The server honours the wait the puller sent, so it may answer
        // TIMEOUT just before the puller's own deadline fires.
        assert!(matches!(
            pull(&addr, 5, &COMPAT, 1 << 20, Duration::from_millis(50)).await,
            Err(PullError::Timeout | PullError::Status(status::TIMEOUT))
        ));
    }

    #[tokio::test]
    async fn an_abandoned_pull_frees_its_slot_at_once() {
        // One slot, a long server wait: a puller that gives up on a key that
        // never encodes must not keep a ready key from being served.
        let store = Arc::new(MapStore::default());
        store.put(2, blob(1, 4));
        let limits = ServeLimits {
            max_connections: 1,
            ..ServeLimits::with_encode_wait(Duration::from_secs(30))
        };
        let addr = start_with(Arc::clone(&store), limits).await;
        assert!(matches!(
            pull(&addr, 1, &COMPAT, 1 << 20, Duration::from_millis(50)).await,
            Err(PullError::Timeout | PullError::Status(status::TIMEOUT))
        ));
        tokio::time::sleep(Duration::from_millis(50)).await;
        let started = std::time::Instant::now();
        let got = pull(&addr, 2, &COMPAT, 1 << 20, SECOND).await.unwrap();
        assert_eq!(got.bytes.len(), 8);
        assert!(started.elapsed() < Duration::from_millis(500));
    }

    #[tokio::test]
    async fn a_puller_that_hangs_up_frees_its_slot_before_its_wait_ends() {
        let store = Arc::new(MapStore::default());
        store.put(2, blob(1, 4));
        let limits = ServeLimits {
            max_connections: 1,
            ..ServeLimits::with_encode_wait(Duration::from_secs(30))
        };
        let addr = start_with(Arc::clone(&store), limits).await;
        // Asks to wait 30 s for a key that never encodes, then hangs up: only
        // noticing the hang-up frees the one slot in time.
        let mut stream = TcpStream::connect(&addr).await.unwrap();
        stream.write_all(&encode_request(1, 30_000)).await.unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        drop(stream);
        tokio::time::sleep(Duration::from_millis(50)).await;
        let started = std::time::Instant::now();
        let got = pull(&addr, 2, &COMPAT, 1 << 20, SECOND).await.unwrap();
        assert_eq!(got.bytes.len(), 8);
        assert!(started.elapsed() < Duration::from_millis(500));
    }

    #[tokio::test]
    async fn a_version_mismatch_is_reported_as_one() {
        // A puller of another version gets this server's header back.
        let addr = start(Arc::new(MapStore::default()), SECOND).await;
        let mut stream = TcpStream::connect(&addr).await.unwrap();
        let mut frame = encode_request(1, 100);
        frame[4] = 9;
        stream.write_all(&frame).await.unwrap();
        let mut hdr = [0u8; REPLY_LEN];
        stream.read_exact(&mut hdr).await.unwrap();
        assert_eq!(&hdr[0..4], &MAGIC.to_le_bytes());
        assert_eq!(hdr[4], 1);

        // And a puller that gets another version's header says so.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(async move {
            let (mut peer, _) = listener.accept().await.unwrap();
            let mut req = [0u8; REQ_LEN];
            peer.read_exact(&mut req).await.unwrap();
            let mut reply = encode_reply(status::FAILED, &Meta::default());
            reply[4] = 9;
            peer.write_all(&reply).await.unwrap();
        });
        assert!(matches!(
            pull(&addr, 1, &COMPAT, 1 << 20, SECOND).await,
            Err(PullError::Protocol)
        ));
    }

    #[tokio::test]
    async fn the_server_waits_no_longer_than_the_puller_asked() {
        let store = Arc::new(MapStore::default());
        let addr = start(Arc::clone(&store), Duration::from_secs(30)).await;
        let mut stream = TcpStream::connect(&addr).await.unwrap();
        stream.write_all(&encode_request(8, 100)).await.unwrap();
        let mut hdr = [0u8; REPLY_LEN];
        tokio::time::timeout(SECOND, stream.read_exact(&mut hdr))
            .await
            .expect("answered within the asked wait")
            .unwrap();
        assert_eq!(
            crate::decode_reply(&hdr),
            Err(crate::ReplyError::Status(status::TIMEOUT))
        );
    }

    #[tokio::test]
    async fn a_foreign_or_idle_peer_is_disconnected() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let limits = ServeLimits {
            idle: Duration::from_millis(50),
            ..ServeLimits::with_encode_wait(SECOND)
        };
        tokio::spawn(serve(
            listener,
            Arc::new(MapStore::default()),
            limits,
            COMPAT,
        ));
        for frame in [vec![0u8; 5], {
            let mut f = encode_request(1, 100).to_vec();
            f[0..4].copy_from_slice(&(MAGIC ^ 1).to_le_bytes());
            f
        }] {
            let mut stream = TcpStream::connect(addr).await.unwrap();
            stream.write_all(&frame).await.unwrap();
            let mut buf = [0u8; 1];
            let read = tokio::time::timeout(SECOND, stream.read(&mut buf)).await;
            assert!(matches!(read, Ok(Ok(0) | Err(_))), "{read:?}");
        }
    }

    #[tokio::test]
    async fn a_blob_whose_shape_disagrees_with_its_bytes_is_refused() {
        let store = Arc::new(MapStore::default());
        let meta = Meta {
            dtype: DTYPE_BF16,
            rows: 2,
            hidden: 2,
            compat: [0; 32],
        };
        store.put(6, Lookup::Ready(meta, Arc::from(vec![0u8; 12])));
        let addr = start(Arc::clone(&store), SECOND).await;
        assert!(matches!(
            pull(&addr, 6, &COMPAT, 1 << 20, SECOND).await,
            Err(PullError::Status(status::FAILED))
        ));
    }

    const MIB: u64 = 1 << 20;

    fn blob_bytes(store: &MapStore, key: i64) -> Arc<[u8]> {
        match store.blobs.lock().unwrap().get(&key) {
            Some(Lookup::Ready(_, bytes)) => Arc::clone(bytes),
            _ => unreachable!(),
        }
    }

    #[tokio::test]
    async fn a_striped_pull_reassembles_the_blob_byte_for_byte() {
        let store = Arc::new(MapStore::default());
        // 4 MiB plus a ragged tail, so the last stripe is short.
        store.put(7, blob(1031, 2048));
        let expected = blob_bytes(&store, 7);
        let addr = start(Arc::clone(&store), SECOND).await;
        let puller = Puller::new(4);
        let max = expected.len() as u64;
        let got = puller.pull(&addr, 7, &COMPAT, max, SECOND).await.unwrap();
        assert_eq!((got.rows, got.hidden), (1031, 2048));
        assert_eq!(got.bytes, expected);
        // The pooled connections serve the next pull too.
        let again = puller.pull(&addr, 7, &COMPAT, max, SECOND).await.unwrap();
        assert_eq!(again.bytes, expected);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_striped_pull_abandoned_mid_transfer_leaves_the_puller_usable() {
        let store = Arc::new(MapStore::default());
        store.put(7, blob(4096, 2048));
        let expected = blob_bytes(&store, 7);
        let addr = start(Arc::clone(&store), SECOND).await;
        let puller = Puller::new(8);
        let max = expected.len() as u64;
        // Deadlines short enough to abort stripe tasks while they still write
        // into the shared buffer.
        for micros in [50, 200, 500, 1_000, 2_000] {
            let _ = puller
                .pull(&addr, 7, &COMPAT, max, Duration::from_micros(micros))
                .await;
        }
        let got = puller.pull(&addr, 7, &COMPAT, max, SECOND).await.unwrap();
        assert_eq!(got.bytes, expected);
    }

    #[tokio::test]
    async fn a_blob_smaller_than_the_bound_comes_back_at_its_size() {
        let store = Arc::new(MapStore::default());
        store.put(3, blob(600, 2048));
        let expected = blob_bytes(&store, 3);
        let addr = start(Arc::clone(&store), SECOND).await;
        let got = Puller::new(8)
            .pull(&addr, 3, &COMPAT, 8 * MIB, SECOND)
            .await
            .unwrap();
        assert_eq!(got.bytes, expected);
    }

    #[tokio::test]
    async fn a_pooled_connection_the_server_closed_is_replaced() {
        let store = Arc::new(MapStore::default());
        store.put(5, blob(64, 64));
        let limits = ServeLimits {
            idle: Duration::from_millis(50),
            ..ServeLimits::with_encode_wait(SECOND)
        };
        let addr = start_with(Arc::clone(&store), limits).await;
        let puller = Puller::new(2);
        puller.pull(&addr, 5, &COMPAT, MIB, SECOND).await.unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        let got = puller.pull(&addr, 5, &COMPAT, MIB, SECOND).await.unwrap();
        assert_eq!(got.bytes, blob_bytes(&store, 5));
    }

    #[tokio::test]
    async fn a_striped_pull_refuses_another_digest() {
        let store = Arc::new(MapStore::default());
        store.put(7, blob(1024, 2048));
        let addr = start(Arc::clone(&store), SECOND).await;
        assert!(matches!(
            Puller::new(4)
                .pull(&addr, 7, &[9; 32], 8 * MIB, SECOND)
                .await,
            Err(PullError::Incompatible)
        ));
    }

    /// A producer from before version 2: answers one version 1 exchange and
    /// closes on anything else, as the version 1 server did.
    async fn start_v1_only(rows: u64, hidden: u64) -> (String, Arc<[u8]>) {
        let Lookup::Ready(meta, bytes) = blob(rows, hidden) else {
            unreachable!()
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let served = Arc::clone(&bytes);
        tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                let bytes = Arc::clone(&served);
                tokio::spawn(async move {
                    let mut req = [0u8; REQ_LEN];
                    if stream.read_exact(&mut req).await.is_err()
                        || crate::decode_request(&req).is_none()
                    {
                        return;
                    }
                    let meta = Meta {
                        compat: COMPAT,
                        ..meta
                    };
                    let _ = stream
                        .write_all(&crate::encode_reply(status::OK, &meta))
                        .await;
                    let _ = stream.write_all(&bytes).await;
                });
            }
        });
        (addr, bytes)
    }

    #[tokio::test]
    async fn a_version_1_producer_is_pulled_with_version_1() {
        let (addr, expected) = start_v1_only(1024, 2048).await;
        let puller = Puller::new(4);
        let max = expected.len() as u64;
        let got = puller.pull(&addr, 1, &COMPAT, max, SECOND).await.unwrap();
        assert_eq!(got.bytes, expected);
        // Remembered: the next pull goes straight to version 1.
        let again = puller.pull(&addr, 1, &COMPAT, max, SECOND).await.unwrap();
        assert_eq!(again.bytes, expected);
    }

    /// A producer built from main before version 2: answers a version 1
    /// request with the blob, and any other version with a version 1
    /// `FAILED` header, then closes.
    async fn start_main_v1(rows: u64, hidden: u64) -> (String, Arc<[u8]>) {
        let Lookup::Ready(meta, bytes) = blob(rows, hidden) else {
            unreachable!()
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let served = Arc::clone(&bytes);
        tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                let bytes = Arc::clone(&served);
                tokio::spawn(async move {
                    let mut req = [0u8; REQ_LEN];
                    if stream.read_exact(&mut req).await.is_err() {
                        return;
                    }
                    if crate::decode_request(&req).is_none() {
                        let failed = crate::encode_reply(status::FAILED, &Meta::default());
                        let _ = stream.write_all(&failed).await;
                        return;
                    }
                    let meta = Meta {
                        compat: COMPAT,
                        ..meta
                    };
                    let _ = stream
                        .write_all(&crate::encode_reply(status::OK, &meta))
                        .await;
                    let _ = stream.write_all(&bytes).await;
                });
            }
        });
        (addr, bytes)
    }

    #[tokio::test]
    async fn a_producer_from_main_is_pulled_with_version_1() {
        let (addr, expected) = start_main_v1(1024, 2048).await;
        let got = Puller::new(4)
            .pull(&addr, 1, &COMPAT, expected.len() as u64, SECOND)
            .await
            .unwrap();
        assert_eq!(got.bytes, expected);
    }

    #[tokio::test]
    async fn a_reset_from_a_version_2_producer_is_not_a_downgrade() {
        // Serves one version 2 pull on the first connection, then closes
        // every later connection on accept, as a producer at its connection
        // limit does.
        let Lookup::Ready(meta, bytes) = blob(4, 8) else {
            unreachable!()
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let served = Arc::clone(&bytes);
        tokio::spawn(async move {
            let (mut first, _) = listener.accept().await.unwrap();
            let mut req = [0u8; REQ_LEN + RANGE_LEN];
            first.read_exact(&mut req).await.unwrap();
            let meta = Meta {
                compat: COMPAT,
                ..meta
            };
            first
                .write_all(&encode_reply_version(VERSION_2, status::OK, &meta))
                .await
                .unwrap();
            first.write_all(&served).await.unwrap();
            drop(first);
            loop {
                drop(listener.accept().await.unwrap());
            }
        });
        let puller = Puller::new(1);
        let max = bytes.len() as u64;
        assert_eq!(
            puller
                .pull(&addr, 1, &COMPAT, max, SECOND)
                .await
                .unwrap()
                .bytes,
            bytes
        );
        // A version 1 fallback would also fail here, so the error alone does
        // not show the peer kept version 2; the absent pin does.
        assert!(matches!(
            puller.pull(&addr, 1, &COMPAT, max, SECOND).await,
            Err(PullError::Io(_))
        ));
        assert!(!puller.pins_version_1(&addr));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn stale_connections_at_the_cap_are_replaced_before_the_deadline() {
        // Two connections for four stripes, both closed by the producer while
        // idle: a stripe whose stale connection fails must win a permit back
        // from the live connections the other stripes return to the pool.
        let store = Arc::new(MapStore::default());
        store.put(7, blob(1024, 4096));
        let limits = ServeLimits {
            idle: Duration::from_millis(50),
            ..ServeLimits::with_encode_wait(SECOND)
        };
        let addr = start_with(Arc::clone(&store), limits).await;
        let puller = Puller::new(4).max_connections_per_endpoint(2);
        let expected = blob_bytes(&store, 7);
        let max = expected.len() as u64;
        for _ in 0..5 {
            let got = puller.pull(&addr, 7, &COMPAT, max, SECOND).await.unwrap();
            assert_eq!(got.bytes, expected);
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
    }

    #[tokio::test]
    async fn a_capped_puller_fits_a_producer_with_few_connections() {
        let store = Arc::new(MapStore::default());
        store.put(7, blob(1024, 4096));
        let limits = ServeLimits {
            max_connections: 2,
            ..ServeLimits::with_encode_wait(SECOND)
        };
        let addr = start_with(Arc::clone(&store), limits).await;
        // Eight stripes would open eight connections, six of which the
        // producer closes on accept; capped at two, the stripes share them.
        let puller = Puller::new(8).max_connections_per_endpoint(2);
        let expected = blob_bytes(&store, 7);
        for _ in 0..3 {
            let got = puller
                .pull(&addr, 7, &COMPAT, expected.len() as u64, SECOND)
                .await
                .unwrap();
            assert_eq!(got.bytes, expected);
        }
    }

    #[tokio::test]
    async fn a_version_2_server_still_answers_version_1() {
        let store = Arc::new(MapStore::default());
        store.put(7, blob(3, 8));
        let addr = start(Arc::clone(&store), SECOND).await;
        let got = pull(&addr, 7, &COMPAT, 1 << 20, SECOND).await.unwrap();
        assert_eq!(got.bytes, blob_bytes(&store, 7));
    }

    /// An engine from before version 3 was retired asks for an encoder's
    /// metadata and rows with version 3 frames. It must get a version 1
    /// header back, which it reads as "no version 3 here" and pulls over
    /// version 2 instead.
    #[tokio::test]
    async fn a_retired_version_3_frame_is_answered_as_an_unknown_version() {
        let store = Arc::new(MapStore::default());
        store.put(7, blob(16, 8));
        let addr = start(Arc::clone(&store), SECOND).await;
        // META (op 1) on first contact, then PULL (op 0) on a warm link, as
        // the old client sent them.
        for op in [1u8, 0] {
            let mut stream = TcpStream::connect(&addr).await.unwrap();
            let mut frame = [0u8; REQ_LEN + RANGE_LEN];
            frame[..REQ_LEN].copy_from_slice(&encode_request(7, 100));
            frame[4] = 3;
            frame[6] = op;
            stream.write_all(&frame).await.unwrap();
            let mut hdr = [0u8; REPLY_LEN];
            stream.read_exact(&mut hdr).await.unwrap();
            assert_eq!(&hdr[0..4], &MAGIC.to_le_bytes());
            assert_eq!(u16::from_le_bytes([hdr[4], hdr[5]]), 1, "op {op}");
            // Closed after, by EOF or by a reset over the unread range tail.
            let mut rest = [0u8; 1];
            assert!(
                !matches!(stream.read(&mut rest).await, Ok(n) if n > 0),
                "op {op}"
            );
        }
        // The old client then pulls the same rows over version 2.
        let got = Puller::new(4)
            .pull(&addr, 7, &COMPAT, 1 << 20, SECOND)
            .await
            .unwrap();
        assert_eq!(got.bytes, blob_bytes(&store, 7));
    }

    /// Rows the store keeps in a registered arena, for media handles, are
    /// served over TCP like any others.
    #[cfg(feature = "rdma")]
    #[tokio::test]
    async fn registered_rows_are_pulled_over_tcp() {
        use crate::rdma::Arena;
        let Lookup::Ready(meta, bytes) = blob(16, 8) else {
            unreachable!()
        };
        let arena = Arena::unregistered(1 << 20).unwrap();
        let store = Arc::new(MapStore::default());
        store.put(
            7,
            Lookup::Registered(meta, Arc::new(arena.copy_in(&bytes).unwrap())),
        );
        let addr = start(store, SECOND).await;
        let got = Puller::new(4)
            .pull(&addr, 7, &COMPAT, bytes.len() as u64, SECOND)
            .await
            .unwrap();
        assert_eq!(got.bytes, bytes);
    }

    #[tokio::test]
    async fn a_dead_endpoint_is_an_io_error() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        drop(listener);
        assert!(matches!(
            pull(&addr, 1, &COMPAT, 1 << 20, SECOND).await,
            Err(PullError::Io(_))
        ));
    }
}
