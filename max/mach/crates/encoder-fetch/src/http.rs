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
//! The default-deny SSRF-guarded blocking `http(s)` [`Fetcher`] (behind the
//! `http` cargo feature).
//!
//! The guard mirrors mammoth's Go `net.Dialer.Control`: [`is_blocked_ip`] is
//! applied to the address the connection will *actually* dial, after DNS
//! resolution. It is wired through a custom [`ureq::Resolver`] that resolves the
//! host and then drops every blocked address, so the agent only ever connects
//! to a vetted public-unicast IP — the resolver's output *is* the connect
//! target, with no re-resolution in between, so a hostname that resolves (or
//! rebinds) to a private/loopback/metadata address is refused. ureq follows a
//! redirect by re-entering the agent, so every hop is filtered the same way.
//!
//! A caller that must also refuse the *request* can ask for a stricter answer
//! with [`HttpFetcherBuilder::any_blocked_answer_refuses`]: a host whose lookup
//! answers with one blocked address is then refused whole rather than dialed on
//! the answers that pass. That is MAX Serve's rule (`_validate_and_pin` in
//! `max/python/max/serve/router/_image_resolution.py`), which the URL-image
//! prefetch holds to, and it is off by default so the dispatch path keeps
//! dialing what the guard cleared.
//!
//! Ported from mammoth's Go `internal/orchestrator/media` HTTP fetcher.

use std::{
    cell::Cell,
    fmt,
    io::{self, Read, Write},
    net::{SocketAddr, TcpStream, ToSocketAddrs},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU8, AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use ureq::{ReadWrite, Resolver, rustls};

use crate::{DEFAULT_FETCH_TIMEOUT, DEFAULT_MAX_IMAGE_BYTES, FetchError, Fetcher, is_blocked_ip};

thread_local! {
    /// The instant the work this thread does for one fetch must finish by, set
    /// by [`HttpFetcher::fetch_metered_by`] for the request it runs. A
    /// thread-local rather than a field on the resolver or the connector: ureq
    /// calls both from the fetching thread, and one agent is shared by every
    /// request on it.
    static FETCH_DEADLINE: Cell<Option<Instant>> = const { Cell::new(None) };
    /// This thread's orphan cap, where a test set one; unset reads
    /// [`MAX_ORPHANED_LOOKUPS`].
    static THREAD_ORPHAN_CAP: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Helper threads whose waiter gave up at its deadline and which are still
/// inside the platform's resolver, counted against [`MAX_ORPHANED_LOOKUPS`].
///
/// A lookup that answers inside its deadline is bounded by that deadline, and a
/// caller bounds how many of those run at once — the orchestrator's URL-image
/// prefetch admits `MAMMOTH_ORCHESTRATOR_PREFETCH_CONCURRENCY` (128) fetches,
/// each carrying its own deadline. So a healthy lookup is never counted here:
/// counting all live lookups would refuse one of two healthy fetches whenever a
/// caller admitted more than this many at once.
///
/// Only a lookup its waiter abandoned can outlive everything that asked for it,
/// because the platform's resolver cannot be cancelled. Those are what the
/// threshold bounds, and it stays far above the prefetch's own rate: a lookup
/// becomes an orphan only when a fetch runs out of budget, and a fetch that runs
/// out of budget falls back and spends no more.
///
/// It is a threshold rather than a cap: it is read before a lookup spawns its
/// thread, so concurrent spawns can carry the count a little past it before any
/// of them finishes. What it guarantees is that the count cannot grow without
/// end.
const MAX_ORPHANED_LOOKUPS: usize = 32;

/// How many lookups are orphaned right now.
static ORPHANED_LOOKUPS: AtomicUsize = AtomicUsize::new(0);

/// The orphan cap, or the one a test set on its own thread.
///
/// Per-thread rather than global so a test can reach the cap without leaving
/// every other test in its process refused: the counter it is compared against
/// is process-wide, so a test that raises a global cap to 2 would otherwise
/// refuse a sibling test's healthy lookup.
fn orphan_cap() -> usize {
    THREAD_ORPHAN_CAP
        .with(Cell::get)
        .unwrap_or(MAX_ORPHANED_LOOKUPS)
}

/// Sets this thread's orphan cap, returning what it replaced, for a test that
/// would otherwise have to leave 33 threads blocked to reach it.
#[cfg(test)]
pub fn set_orphan_cap(cap: usize) -> Option<usize> {
    THREAD_ORPHAN_CAP.with(|current| current.replace(Some(cap)))
}

/// How many lookups are orphaned right now.
#[cfg(test)]
#[must_use]
pub fn orphaned_lookups() -> usize {
    ORPHANED_LOOKUPS.load(Ordering::Acquire)
}

/// One lookup's accounting, shared by its waiter and its thread.
///
/// Exactly one of them records the abandonment, and the other hands the slot
/// back: the waiter leaving at its deadline and the thread finishing are two
/// events that can arrive in either order, so both sides claim the same base
/// state and only the winner acts.
#[derive(Default)]
struct LookupState {
    state: AtomicU8,
}

/// Hands a lookup's slot back when its thread ends, however it ends.
///
/// A guard rather than a call at the end of the closure: `work` may panic, and
/// unwinding has to hand the slot back too or one abandoned lookup is counted
/// against the process for the rest of its life.
struct ThreadSlot(Arc<LookupState>);

impl Drop for ThreadSlot {
    fn drop(&mut self) {
        self.0.finished();
    }
}

#[cfg(test)]
thread_local! {
    /// Runs between the count and the state change in
    /// [`LookupState::abandoned`], so a test can put the thread's finish exactly
    /// in that window.
    static IN_THE_RACE: Cell<Option<fn(&LookupState)>> = const { Cell::new(None) };
}

/// Runs the race a test installed, if any.
#[cfg(test)]
fn in_the_race(state: &LookupState) {
    if let Some(race) = IN_THE_RACE.get() {
        race(state);
    }
}

/// Installs what runs between the count and the state change of an abandoned
/// lookup on this thread, for the one test that needs that window.
#[cfg(test)]
fn set_race_hook(hook: Option<fn(&LookupState)>) {
    IN_THE_RACE.set(hook);
}

/// Nobody has acted yet: the waiter is waiting and the thread is running.
const WAITING: u8 = 0;
/// The waiter gave up at its deadline, so this lookup is counted as orphaned.
const ABANDONED: u8 = 1;
/// The lookup finished before its waiter gave up, so it is counted nowhere.
const FINISHED: u8 = 2;

impl LookupState {
    /// The waiter has given up: count the lookup until its thread answers.
    ///
    /// The count goes up before the state changes, and comes back down when the
    /// state change finds the thread already there, so the loser of the race is
    /// the side that gives the slot back. Counting second read as a subtraction
    /// from zero instead: the thread's [`LookupState::finished`] sees
    /// [`ABANDONED`], gives back a slot that was never taken, and the count
    /// wraps to `usize::MAX` — refusing every lookup in the process until it
    /// settles. Counting first can read one high for two instructions, which the
    /// cap already tolerates, and never reads low.
    fn abandoned(&self) {
        ORPHANED_LOOKUPS.fetch_add(1, Ordering::AcqRel);
        #[cfg(test)]
        in_the_race(self);
        if self
            .state
            .compare_exchange(WAITING, ABANDONED, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            ORPHANED_LOOKUPS.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// The thread has answered: hand back an orphaned lookup's slot.
    fn finished(&self) {
        if self
            .state
            .compare_exchange(WAITING, FINISHED, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            ORPHANED_LOOKUPS.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Runs `work` with `deadline` bounding every lookup and every socket syscall
/// it performs on this thread, restoring whatever was in force before.
fn within<R>(deadline: Option<Instant>, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<Instant>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FETCH_DEADLINE.set(self.0);
        }
    }
    let _restore = Restore(FETCH_DEADLINE.replace(deadline));
    work()
}

/// Resolves a host, then keeps only the addresses that pass the SSRF classifier.
/// If nothing survives (the host is non-public, or rebinds/redirects to a
/// blocked range) resolution fails, so the agent never opens the connection.
struct SsrfResolver {
    /// Also admit loopback, for tests serving from 127.0.0.1. Only
    /// `HttpFetcherBuilder::allow_loopback` sets it.
    allow_loopback: bool,
    /// Refuse a host whose lookup answers with any blocked address, rather than
    /// dialing the answers that pass. Only
    /// `HttpFetcherBuilder::any_blocked_answer_refuses` sets it.
    refuse_any_blocked: bool,
    /// The resolver a test injects in place of the platform's, for a lookup it
    /// can hold open. Unset everywhere else.
    #[cfg(any(test, feature = "test-util"))]
    injected: Option<Arc<dyn Resolver>>,
}

/// The lookup a resolver makes, owned so a bounded one can run on its own
/// thread.
#[derive(Clone)]
enum Lookup {
    Platform,
    #[cfg(any(test, feature = "test-util"))]
    Injected(Arc<dyn Resolver>),
}

impl Lookup {
    fn run(self, netloc: &str) -> io::Result<Vec<SocketAddr>> {
        match self {
            Lookup::Platform => netloc.to_socket_addrs().map(Iterator::collect),
            #[cfg(any(test, feature = "test-util"))]
            Lookup::Injected(injected) => injected.resolve(netloc),
        }
    }
}

impl SsrfResolver {
    // `self` is read only with the injected resolver in the build, and cfg-ing
    // the signature instead would push the cfg onto the call site for no gain.
    #[cfg_attr(
        not(any(test, feature = "test-util")),
        allow(
            clippy::unused_self,
            reason = "the injected resolver is a field only the test builds carry"
        )
    )]
    fn lookup(&self) -> Lookup {
        #[cfg(any(test, feature = "test-util"))]
        if let Some(injected) = &self.injected {
            return Lookup::Injected(Arc::clone(injected));
        }
        Lookup::Platform
    }
}

impl Resolver for SsrfResolver {
    fn resolve(&self, netloc: &str) -> io::Result<Vec<SocketAddr>> {
        let addrs = if let Some(address) = literal_address(netloc) {
            vec![address]
        } else {
            let lookup = self.lookup();
            match FETCH_DEADLINE.get() {
                Some(deadline) => {
                    let netloc = netloc.to_owned();
                    wait_until(deadline, move || lookup.run(&netloc))?
                }
                None => lookup.run(netloc)?,
            }
        };
        let admitted = |addr: &SocketAddr| {
            (self.allow_loopback && addr.ip().is_loopback()) || !is_blocked_ip(addr.ip())
        };
        let allowed: Vec<SocketAddr> = addrs.iter().copied().filter(admitted).collect();
        if allowed.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "media host resolves only to blocked (non-public) addresses",
            ));
        }
        // One blocked answer is enough to refuse the host when the caller asked
        // for MAX's rule: MAX validates every answer before picking one, so a
        // host that mixes a public and a private address gets a 400 from it.
        if self.refuse_any_blocked && allowed.len() != addrs.len() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "media host resolves to a blocked (non-public) address",
            ));
        }
        Ok(allowed)
    }
}

/// `netloc` as the address it spells, or `None` when it spells a host name.
///
/// A literal address needs no lookup — the platform's resolver parses it — so it
/// runs inline: no helper thread, nothing for a deadline to abandon, and no
/// count against [`MAX_ORPHANED_LOOKUPS`]. That keeps the cap's blast radius to
/// names: a client that leaves real lookups hanging past their deadlines refuses
/// other prefetched *names* until they answer, and cannot spend that on a
/// destination the resolver would never have been consulted for.
fn literal_address(netloc: &str) -> Option<SocketAddr> {
    netloc.parse().ok()
}

/// `work`'s answer, waited for no later than `deadline`, on a thread of its own.
///
/// The thread is not waited for once the deadline passes: a lookup that answers
/// late finishes on its own and its answer is dropped. Only that abandoned
/// lookup is counted against [`MAX_ORPHANED_LOOKUPS`]; one that answers inside
/// the deadline is bounded by the deadline itself.
fn wait_until<T: Send + 'static>(
    deadline: Instant,
    work: impl FnOnce() -> io::Result<T> + Send + 'static,
) -> io::Result<T> {
    let remaining = deadline
        .checked_duration_since(Instant::now())
        .filter(|remaining| !remaining.is_zero())
        .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "the deadline passed first"))?;
    if ORPHANED_LOOKUPS.load(Ordering::Acquire) >= orphan_cap() {
        return Err(io::Error::other(
            "too many media host lookups are still running",
        ));
    }
    let state = Arc::new(LookupState::default());
    let thread_state = Arc::clone(&state);
    let (done, result) = mpsc::channel();
    std::thread::Builder::new()
        .name("media-resolve".to_owned())
        .spawn(move || {
            let _slot = ThreadSlot(thread_state);
            // The receiver may be long gone: that is the timeout, not an error.
            let _sent = done.send(work());
        })
        .map_err(|error| io::Error::new(error.kind(), error))?;
    match result.recv_timeout(remaining) {
        Ok(result) => result,
        Err(mpsc::RecvTimeoutError::Timeout) => {
            state.abandoned();
            Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "resolving the media host took longer than the deadline left",
            ))
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => Err(io::Error::other(
            "the resolver thread ended without an answer",
        )),
    }
}

/// How long past its deadline a call's waiter gives the call to report its own
/// timeout, as a lookup or a socket read bounded by the same deadline does,
/// before it abandons the call.
const ANSWER_GRACE: Duration = Duration::from_millis(25);

/// `call`'s answer, waited for no later than `deadline`, on a thread of its
/// own: `TimedOut` once the deadline passes first, another error when the
/// thread did not start or ended without an answer.
///
/// For the request up to its response head, whose connects ureq times from
/// their own start. Not counted against [`MAX_ORPHANED_LOOKUPS`]: an abandoned
/// call runs on only until its connects time out (one per address and
/// redirect hop at most), since every other syscall on its thread is already
/// past the deadline it carries (see [`within`]).
///
/// A thread that cannot start, or ends without an answer, is the fetcher's
/// own failure ([`FetchError::Local`]), not the URL's.
fn answer_by<T: Send + 'static>(
    deadline: Instant,
    call: impl FnOnce() -> T + Send + 'static,
) -> Result<T, FetchError> {
    let remaining = deadline
        .checked_duration_since(Instant::now())
        .ok_or_else(|| FetchError::TimedOut("the deadline passed first".to_owned()))?;
    let (done, answer) = mpsc::channel();
    std::thread::Builder::new()
        .name("media-fetch".to_owned())
        .spawn(move || {
            // The receiver may be long gone: that is the timeout, not an error.
            let _sent = done.send(call());
        })
        .map_err(|error| FetchError::Local(format!("no fetch thread: {error}")))?;
    answer.recv_timeout(remaining).map_err(|error| match error {
        mpsc::RecvTimeoutError::Timeout => {
            FetchError::TimedOut("the media host did not answer in time".to_owned())
        }
        mpsc::RecvTimeoutError::Disconnected => {
            FetchError::Local("the fetch thread ended without an answer".to_owned())
        }
    })
}

/// The longest one socket read or write may block before the wall clock is
/// consulted again.
///
/// [`DeadlineIo`] arms each syscall to the time left, so this is the slack a
/// fetch may run past its deadline: a read that runs out its slice is retried
/// with a shorter one, and the retry finds the deadline passed.
const SOCKET_TICK: Duration = Duration::from_millis(250);

/// A socket whose every read and write is bounded by the deadline of the fetch
/// it is serving.
///
/// ureq bounds a request by arming the socket's read and write timeouts, and a
/// socket timeout is per syscall: each byte an origin sends restarts it. So a
/// timeout long enough for a whole fetch does not bound anything an origin
/// drips, which is what the TLS handshake below is. This wrapper re-arms the
/// timeout before every read and write, caps one syscall at [`SOCKET_TICK`], and
/// fails once the deadline has passed, so the wall clock — not the origin's
/// pacing — decides when a fetch ends.
///
/// The deadline is read from [`FETCH_DEADLINE`] at each syscall rather than
/// kept, because ureq pools a connection and hands it to a later request: that
/// request's bound is the one that binds. A wrapper holding the bound it was
/// opened under would end its next fetch early, or refuse it outright once the
/// deadline of the fetch that opened it had passed.
///
/// What [`FETCH_DEADLINE`] holds while a fetch runs is the sooner of the
/// caller's deadline and the configured timeout, and it covers resolution,
/// connect, the TLS handshake, the request write, the response head and the body:
/// [`HttpFetcher::fetch_metered_by`] arms it around `request.call()` and again
/// around every read of the body. ureq's own deadline stream cannot bound the
/// body on its own, because it arms the socket timeout once per `fill_buf` and
/// rustls assembles a whole record inside one of those.
struct DeadlineIo {
    inner: Box<dyn ReadWrite>,
}

impl DeadlineIo {
    fn new(inner: Box<dyn ReadWrite>) -> Self {
        DeadlineIo { inner }
    }

    /// How long the next syscall may block: the time left in the fetch running
    /// on this thread, capped at [`SOCKET_TICK`], or an error once that bound
    /// has passed. `None` when the fetch has no bound of its own, leaving the
    /// socket as ureq armed it.
    fn slice() -> io::Result<Option<Duration>> {
        let Some(deadline) = FETCH_DEADLINE.get() else {
            return Ok(None);
        };
        match deadline
            .checked_duration_since(Instant::now())
            .filter(|left| !left.is_zero())
        {
            Some(left) => Ok(Some(left.min(SOCKET_TICK))),
            None => Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "the fetch's deadline passed",
            )),
        }
    }

    fn socket(&self) -> Option<&TcpStream> {
        self.inner.socket()
    }
}

impl fmt::Debug for DeadlineIo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeadlineIo").finish_non_exhaustive()
    }
}

/// Whether `error` is a syscall that ran out its slice, which the deadline —
/// not the error — decides the meaning of.
fn ran_out_its_slice(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted
    )
}

impl Read for DeadlineIo {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            let Some(slice) = Self::slice()? else {
                return self.inner.read(buf);
            };
            if let Some(socket) = self.socket() {
                socket.set_read_timeout(Some(slice))?;
            }
            match self.inner.read(buf) {
                // A read that ran out its slice proves nothing: the deadline is
                // what ends the read, and the next slice is the time left, so
                // the loop arms again.
                Err(error) if ran_out_its_slice(&error) => {}
                outcome => return outcome,
            }
        }
    }
}

impl Write for DeadlineIo {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        loop {
            let Some(slice) = Self::slice()? else {
                return self.inner.write(buf);
            };
            if let Some(socket) = self.socket() {
                socket.set_write_timeout(Some(slice))?;
            }
            match self.inner.write(buf) {
                // A write that ran out its slice put nothing on the wire: one
                // that moved part of the buffer returns that count instead, as
                // POSIX specifies for a send timeout, so `WouldBlock` and
                // `TimedOut` are a syscall that refused before it started. The
                // same buffer goes again under a fresh slice, as an interrupted
                // one does, and the loop ends when the bound does. That holds
                // for the TLS stream too: rustls reports an underlying write
                // that ran out its slice from the next call's flush of the
                // bytes an earlier one accepted, before it has taken any of
                // this buffer.
                Err(error) if ran_out_its_slice(&error) => {}
                outcome => return outcome,
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl ReadWrite for DeadlineIo {
    fn socket(&self) -> Option<&TcpStream> {
        self.inner.socket()
    }
}

/// The roots ureq's own connector uses on this build: the Mozilla set, since
/// the `native-certs` feature is off. Shared by every fetcher.
fn tls_config() -> Option<Arc<rustls::ClientConfig>> {
    static CONFIG: OnceLock<Option<Arc<rustls::ClientConfig>>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let provider = rustls::crypto::ring::default_provider();
            let builder = rustls::ClientConfig::builder_with_provider(Arc::new(provider))
                .with_safe_default_protocol_versions()
                .ok()?;
            let mut roots = rustls::RootCertStore::empty();
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            Some(Arc::new(
                builder.with_root_certificates(roots).with_no_client_auth(),
            ))
        })
        .clone()
}

/// ureq's TLS connector, with the handshake and everything after it bounded by
/// the fetch's deadline.
///
/// ureq 2.12 performs the whole rustls handshake inside its connector, where the
/// only bound is the socket timeout it armed at connect: one long enough for the
/// whole fetch, which a server that drips a handshake byte inside each window
/// restarts with every byte. So a hostile or stalled origin could hold a fetch —
/// and the blocking thread and fetch slot under it — for as long as it liked,
/// however little time the fetch had left. A [`DeadlineIo`] under the handshake
/// ends it at the deadline instead.
struct DeadlineTls {
    config: Arc<rustls::ClientConfig>,
}

impl ureq::TlsConnector for DeadlineTls {
    fn connect(
        &self,
        dns_name: &str,
        io: Box<dyn ReadWrite>,
    ) -> Result<Box<dyn ReadWrite>, ureq::Error> {
        // rustls refuses an IPv6 literal with the brackets ureq hands it.
        let name = dns_name
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
            .unwrap_or(dns_name);
        let server = rustls::pki_types::ServerName::try_from(name)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error.to_string()))?
            .to_owned();
        let session = rustls::ClientConnection::new(Arc::clone(&self.config), server)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
        let mut stream = TlsStream {
            inner: rustls::StreamOwned::new(session, DeadlineIo::new(io)),
        };
        // Everything the handshake reads or writes goes through the deadline
        // wrapper, so a handshake an origin drips ends at the deadline: rustls
        // takes the wrapper's timeout as a retry for as long as time is left,
        // and as the end of the fetch once it is not.
        stream
            .inner
            .conn
            .complete_io(&mut stream.inner.sock)
            .map_err(ureq::Error::from)?;
        Ok(Box::new(stream))
    }
}

/// A TLS stream over a [`DeadlineIo`], as the [`ReadWrite`] ureq hands back.
struct TlsStream {
    inner: rustls::StreamOwned<rustls::ClientConnection, DeadlineIo>,
}

impl Read for TlsStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
    }
}

impl Write for TlsStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl ReadWrite for TlsStream {
    fn socket(&self) -> Option<&TcpStream> {
        self.inner.sock.socket()
    }
}

impl fmt::Debug for TlsStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TlsStream").finish()
    }
}

/// A blocking `http(s)` media fetcher with a default-deny SSRF guard, a total
/// timeout, a bounded redirect chain, and a response-size cap.
///
/// Inject it as the [`Fetcher`] for [`resolve`](crate::resolve); a `data:` URL
/// still needs no fetcher.
pub struct HttpFetcher {
    agent: ureq::Agent,
    /// The build-time ceiling on one request, which a per-fetch deadline can
    /// shorten but never lengthen.
    timeout: Duration,
    max_bytes: u64,
    user_agent: Option<String>,
    require_ok: bool,
    reject_empty: bool,
    refuse_declared_over_cap: bool,
}

impl HttpFetcher {
    /// Builds a fetcher. `max_bytes` (nonzero) caps the response body; `0` is
    /// unbounded. `timeout` bounds both connect and the overall request.
    #[must_use]
    pub fn new(max_bytes: u64, timeout: Duration) -> Self {
        Self::builder(max_bytes, timeout).build()
    }

    /// A builder starting from [`HttpFetcher::new`]'s behavior, for a caller
    /// that needs a stricter or differently-identified fetch.
    pub fn builder(max_bytes: u64, timeout: Duration) -> HttpFetcherBuilder {
        HttpFetcherBuilder {
            max_bytes,
            timeout,
            connect_timeout: None,
            redirects: 5,
            user_agent: None,
            require_ok: false,
            reject_empty: false,
            refuse_declared_over_cap: false,
            allow_loopback: false,
            refuse_any_blocked: false,
            #[cfg(any(test, feature = "test-util"))]
            injected: None,
        }
    }

    /// The cap on one response body, `0` for none.
    #[must_use]
    pub fn max_bytes(&self) -> u64 {
        self.max_bytes
    }
}

impl Default for HttpFetcher {
    /// The production defaults: a 20 MiB body cap and a 10 s timeout.
    fn default() -> Self {
        Self::new(DEFAULT_MAX_IMAGE_BYTES, DEFAULT_FETCH_TIMEOUT)
    }
}

/// Configures an [`HttpFetcher`] beyond its cap and timeout. Every setting
/// defaults to what [`HttpFetcher::new`] does, so an unset one changes
/// nothing.
#[allow(clippy::struct_excessive_bools)] // independent settings, not a state
#[must_use]
pub struct HttpFetcherBuilder {
    max_bytes: u64,
    timeout: Duration,
    /// The ceiling on the TCP connect alone, `None` for [`Self::timeout`].
    connect_timeout: Option<Duration>,
    redirects: u32,
    user_agent: Option<String>,
    require_ok: bool,
    reject_empty: bool,
    refuse_declared_over_cap: bool,
    allow_loopback: bool,
    /// Refuse a host whose lookup answers with any blocked address. Off by
    /// default: the guard's job is to keep the connection off a non-public
    /// address, which dropping the blocked answers already does.
    refuse_any_blocked: bool,
    /// A test's own resolver, in place of the platform's. Never set outside
    /// tests: it is the seam the SSRF guard lives behind.
    #[cfg(any(test, feature = "test-util"))]
    injected: Option<Arc<dyn Resolver>>,
}

impl std::fmt::Debug for HttpFetcherBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut builder = f.debug_struct("HttpFetcherBuilder");
        builder
            .field("max_bytes", &self.max_bytes)
            .field("timeout", &self.timeout)
            .field("connect_timeout", &self.connect_timeout)
            .field("redirects", &self.redirects)
            .field("user_agent", &self.user_agent)
            .field("require_ok", &self.require_ok)
            .field("reject_empty", &self.reject_empty)
            .field("refuse_declared_over_cap", &self.refuse_declared_over_cap)
            .field("allow_loopback", &self.allow_loopback)
            .field("refuse_any_blocked", &self.refuse_any_blocked);
        #[cfg(any(test, feature = "test-util"))]
        builder.field("injected", &self.injected.is_some());
        builder.finish()
    }
}

impl HttpFetcherBuilder {
    /// Bounds the TCP connect by `connect` instead of by [`Self::timeout`].
    ///
    /// ureq times the connect phase with its own setting, which a per-request
    /// timeout does not shorten: a caller whose deadline is shorter than the
    /// build-time timeout needs this one too, or a stalled connect runs to the
    /// build-time value however little time the caller has left.
    pub fn connect_timeout(mut self, connect: Duration) -> Self {
        self.connect_timeout = Some(connect);
        self
    }
    /// Sets the client's redirect budget to `redirects` (default 5). ureq counts
    /// the request itself against that budget, so it follows at most
    /// `redirects - 1` hops: 5 follows four, and 1 follows none. Each hop is
    /// re-resolved through the SSRF guard, so this only bounds loops.
    pub fn redirects(mut self, redirects: u32) -> Self {
        self.redirects = redirects;
        self
    }

    /// Sends `user_agent` rather than the HTTP library's own. Some hosts
    /// refuse a library User-Agent outright.
    pub fn user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.user_agent = Some(user_agent.into());
        self
    }

    /// Refuses every status but 200 with [`FetchError::Status`]. Without it a
    /// 2xx or a non-redirect 3xx is read as the body.
    pub fn require_ok(mut self) -> Self {
        self.require_ok = true;
        self
    }

    /// Refuses an empty body with [`FetchError::Empty`].
    pub fn reject_empty(mut self) -> Self {
        self.reject_empty = true;
        self
    }

    /// Refuses a response whose `Content-Length` is over the cap with
    /// [`FetchError::ExceedsCap`] before any of its body is read. Without
    /// it the body streams until it passes the cap, which a caller that
    /// meters the pieces may rely on.
    pub fn refuse_declared_over_cap(mut self) -> Self {
        self.refuse_declared_over_cap = true;
        self
    }

    /// Refuses a host whose lookup answers with any blocked address, instead of
    /// dialing the answers that pass and skipping the rest.
    ///
    /// This is MAX Serve's rule for a media fetch: its resolver validates every
    /// address a host resolves to and refuses the request if any of them is
    /// blocked, so a host that mixes a public and a private answer gets a 400
    /// from MAX. Off by default, where the guard's guarantee is only that no
    /// connection reaches a blocked address.
    pub fn any_blocked_answer_refuses(mut self) -> Self {
        self.refuse_any_blocked = true;
        self
    }

    /// Admits loopback destinations through the SSRF guard, so a test can
    /// fetch from a server on 127.0.0.1 through the real client. Never for
    /// production: loopback is exactly what the guard exists to refuse.
    #[cfg(any(test, feature = "test-util"))]
    pub fn allow_loopback(mut self) -> Self {
        self.allow_loopback = true;
        self
    }

    /// The configured fetcher.
    #[must_use]
    pub fn build(self) -> HttpFetcher {
        let mut builder = ureq::AgentBuilder::new()
            .resolver(SsrfResolver {
                allow_loopback: self.allow_loopback,
                refuse_any_blocked: self.refuse_any_blocked,
                #[cfg(any(test, feature = "test-util"))]
                injected: self.injected,
            })
            .timeout_connect(self.connect_timeout.unwrap_or(self.timeout))
            .timeout(self.timeout)
            .redirects(self.redirects);
        // Replaces ureq's own connector, so the handshake is bounded by the same
        // deadline the request is. A TLS configuration that will not build
        // leaves ureq's connector in force: a fetch with only ureq's bound is
        // better than no fetch at all, and the ring provider cannot fail to
        // offer the default versions.
        if let Some(config) = tls_config() {
            builder = builder.tls_connector(Arc::new(DeadlineTls { config }));
        }
        let agent = builder.build();
        HttpFetcher {
            agent,
            timeout: self.timeout,
            max_bytes: self.max_bytes,
            user_agent: self.user_agent,
            require_ok: self.require_ok,
            reject_empty: self.reject_empty,
            refuse_declared_over_cap: self.refuse_declared_over_cap,
        }
    }

    /// Resolves with `resolver` instead of the platform's lookup, for a test
    /// that needs a lookup it can hold open. Never for production: the guard is
    /// the resolver this replaces.
    #[cfg(any(test, feature = "test-util"))]
    pub fn resolver(mut self, resolver: impl Resolver + 'static) -> Self {
        self.injected = Some(Arc::new(resolver));
        self
    }
}

/// What bounds one fetch beyond the agent's own configuration.
#[derive(Clone, Copy)]
pub struct Bounds<'a> {
    /// The instant every phase that can be timed must finish by, `None` for the
    /// configured timeout alone.
    ///
    /// Resolution and the request itself — connect, headers and body — end by
    /// this instant, resolution through its own helper thread and the request
    /// through a timeout shortened to the time left; the caller stops waiting
    /// for a connect at this instant too. Two phases can run on past it: a
    /// connect the deadline abandons, until the builder's
    /// [`HttpFetcherBuilder::connect_timeout`], and a lookup the deadline
    /// abandons, whose thread runs until the platform's resolver answers.
    pub deadline: Option<Instant>,
    /// Whether the caller has abandoned this fetch, checked before the request
    /// and again once the response head is read.
    pub stop: &'a dyn Fn() -> bool,
}

impl Default for Bounds<'_> {
    fn default() -> Self {
        Bounds {
            deadline: None,
            stop: &|| false,
        }
    }
}

impl HttpFetcher {
    /// [`Fetcher::fetch_metered`] within `bounds`: the request ends by the
    /// deadline or the configured timeout, whichever is sooner, and nothing is
    /// sent for a caller that stopped.
    ///
    /// The remaining time shortens this request's timeout, so headers and body
    /// end when the caller's budget does, and resolution runs under the same
    /// deadline (see [`SsrfResolver`]). ureq times each connect, a redirect's
    /// included, by the builder's connect timeout from when it starts, so the
    /// call up to the response head runs on a thread of its own that the
    /// caller stops waiting for at the deadline; a connect abandoned there
    /// ends by [`HttpFetcherBuilder::connect_timeout`] on its own.
    pub fn fetch_metered_by(
        &self,
        url: &str,
        bounds: Bounds<'_>,
        admit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Vec<u8>, FetchError> {
        if (bounds.stop)() {
            return Err(FetchError::Refused);
        }
        let remaining = match bounds.deadline {
            Some(deadline) => Some(
                deadline
                    .checked_duration_since(Instant::now())
                    .filter(|remaining| !remaining.is_zero())
                    .ok_or_else(|| {
                        FetchError::TimedOut("the fetch's deadline passed first".to_owned())
                    })?,
            ),
            None => None,
        };
        let mut request = self.agent.get(url);
        if let Some(user_agent) = &self.user_agent {
            request = request.set("User-Agent", user_agent);
        }
        if let Some(remaining) = remaining {
            request = request.timeout(remaining.min(self.timeout));
        }
        // The socket wrapper bounds each syscall, so it has to be told the same
        // bound this request's own timeout carries: the sooner of the caller's
        // deadline and the configured timeout. Handing it the deadline alone
        // would let a caller whose deadline is the later of the two hold a fetch
        // slot through a handshake that drips past the configured timeout.
        let socket_bound = bounds
            .deadline
            .map(|deadline| deadline.min(Instant::now() + self.timeout));
        // The call's lookups run on its thread, under this thread's orphan cap.
        let orphan_cap = THREAD_ORPHAN_CAP.with(Cell::get);
        #[cfg(test)]
        let race = IN_THE_RACE.get();
        let call = move || {
            THREAD_ORPHAN_CAP.with(|current| current.set(orphan_cap));
            #[cfg(test)]
            IN_THE_RACE.set(race);
            within(socket_bound, || request.call().map_err(Box::new))
        };
        let answered = match socket_bound {
            Some(bound) => answer_by(bound + ANSWER_GRACE, call)?,
            None => call(),
        };
        let resp = answered.map_err(|err| match *err {
            ureq::Error::Status(code, _) if self.require_ok => FetchError::Status(code),
            ureq::Error::Status(code, _) => FetchError::Fetch(format!("http status {code}")),
            ureq::Error::Transport(t) => transport_error(&t),
        })?;
        if self.require_ok && resp.status() != 200 {
            return Err(FetchError::Status(resp.status()));
        }
        // The caller gave up while the origin was answering: nothing of the
        // body is worth reading, and the socket closes here.
        if (bounds.stop)() {
            return Err(FetchError::Refused);
        }
        // A declared length over the cap is refused before any of the body
        // moves; the streamed cap below still holds a length that lies.
        if self.refuse_declared_over_cap
            && self.max_bytes != 0
            && resp
                .header("Content-Length")
                .and_then(|len| len.trim().parse::<u64>().ok())
                .is_some_and(|len| len > self.max_bytes)
        {
            return Err(FetchError::ExceedsCap);
        }
        // Read at most cap+1 bytes so an over-cap body is detected without
        // buffering the whole (untrusted) stream.
        let cap = if self.max_bytes == 0 {
            u64::MAX
        } else {
            self.max_bytes
        };
        let mut reader = resp.into_reader().take(cap.saturating_add(1));
        let mut body = Vec::new();
        let mut piece = vec![0u8; READ_PIECE];
        // The body is read under the bound the request ran under, as every
        // syscall of it is: ureq's own reader arms the socket timeout once per
        // `fill_buf`, and rustls assembles a whole TLS record inside one of
        // those, so an origin that drips a record a byte at a time restarts that
        // timeout for as long as it keeps sending. `DeadlineIo` caps each syscall
        // and fails once the bound has passed, which is what ends such a body.
        within(socket_bound, || -> Result<(), FetchError> {
            loop {
                let read = match reader.read(&mut piece) {
                    Ok(0) => break,
                    Ok(read) => read,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == io::ErrorKind::TimedOut => {
                        return Err(FetchError::TimedOut(e.to_string()));
                    }
                    Err(e) => return Err(FetchError::Fetch(e.to_string())),
                };
                if !admit(&piece[..read]) {
                    return Err(FetchError::Refused);
                }
                body.extend_from_slice(&piece[..read]);
            }
            Ok(())
        })?;
        if self.max_bytes != 0 && body.len() as u64 > self.max_bytes {
            return Err(FetchError::ExceedsCap);
        }
        if self.reject_empty && body.is_empty() {
            return Err(FetchError::Empty);
        }
        Ok(body)
    }
}

impl Fetcher for HttpFetcher {
    fn fetch(&self, url: &str) -> Result<Vec<u8>, FetchError> {
        self.fetch_metered(url, &mut |_| true)
    }

    fn fetch_metered(
        &self,
        url: &str,
        admit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Vec<u8>, FetchError> {
        self.fetch_metered_by(url, Bounds::default(), admit)
    }
}

/// A transport failure, told apart where a caller can act on the difference:
/// the SSRF guard's refusal (the resolver's `PermissionDenied`, which ureq
/// reports as a DNS failure), a host that does not resolve or connect, and a
/// timeout, from anything else.
fn transport_error(transport: &ureq::Transport) -> FetchError {
    let message = transport.to_string();
    let io_kind = std::error::Error::source(transport)
        .and_then(|source| source.downcast_ref::<io::Error>())
        .map(io::Error::kind);
    match (transport.kind(), io_kind) {
        (ureq::ErrorKind::InvalidUrl | ureq::ErrorKind::UnknownScheme, _) => {
            FetchError::InvalidUrl(message)
        }
        (_, Some(io::ErrorKind::TimedOut)) => FetchError::TimedOut(message),
        (ureq::ErrorKind::Dns, Some(io::ErrorKind::PermissionDenied)) => {
            FetchError::Blocked(message)
        }
        // A TLS handshake failure is a `ConnectionFailed` too, with no such
        // kind, and the resolver's own refusals (its throttle, a lost lookup
        // thread) are `Other`, not a lookup's answer: all keep their text.
        (ureq::ErrorKind::Dns, kind) if kind != Some(io::ErrorKind::Other) => {
            FetchError::Unreachable(message)
        }
        (
            ureq::ErrorKind::ConnectionFailed,
            Some(
                io::ErrorKind::ConnectionRefused
                | io::ErrorKind::ConnectionReset
                | io::ErrorKind::ConnectionAborted
                | io::ErrorKind::HostUnreachable
                | io::ErrorKind::NetworkUnreachable
                | io::ErrorKind::AddrNotAvailable,
            ),
        ) => FetchError::Unreachable(message),
        _ => FetchError::Fetch(message),
    }
}

/// The most one read offers to `admit`.
const READ_PIECE: usize = 64 << 10;

#[cfg(test)]
mod tests {
    use std::{
        io::Write,
        net::TcpListener,
        sync::{Condvar, Mutex},
        thread,
    };

    use super::*;

    #[test]
    fn a_fetch_thread_that_dies_is_the_fetchers_own_failure() {
        let deadline = Instant::now() + Duration::from_secs(5);
        let answer = answer_by::<()>(deadline, || panic!("the fetch thread died"));
        assert!(matches!(answer, Err(FetchError::Local(_))), "{answer:?}");
        let late = answer_by(Instant::now(), || ());
        assert!(matches!(late, Err(FetchError::TimedOut(_))), "{late:?}");
    }

    const GUARD: SsrfResolver = SsrfResolver {
        allow_loopback: false,
        refuse_any_blocked: false,
        #[cfg(any(test, feature = "test-util"))]
        injected: None,
    };

    /// A listener on 127.0.0.1 whose accept queue is full, so the kernel drops
    /// further SYNs and a connect to it hangs as against a dead host, with the
    /// connections that fill it.
    fn stalled_listener() -> (
        std::net::SocketAddr,
        (TcpListener, Vec<std::net::TcpStream>),
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut held = Vec::new();
        let full = (0..256).any(|_| {
            match std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(200)) {
                Ok(stream) => {
                    held.push(stream);
                    false
                }
                Err(error) => {
                    assert_eq!(error.kind(), io::ErrorKind::TimedOut, "{error}");
                    true
                }
            }
        });
        assert!(full, "the accept queue never filled");
        (addr, (listener, held))
    }

    /// Serves one canned HTTP/1.1 response per connection from 127.0.0.1,
    /// and hands back the request head of each one it served.
    fn serve(response: &'static [u8]) -> (String, std::sync::mpsc::Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/x", listener.local_addr().unwrap());
        let (heads, received) = std::sync::mpsc::channel();
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap() == 1 {
                    head.push(byte[0]);
                }
                let _ = heads.send(String::from_utf8_lossy(&head).into_owned());
                stream.write_all(response).unwrap();
            }
        });
        (url, received)
    }

    /// A fetcher that may reach [`serve`]'s loopback listener. Only the
    /// resolver differs from production, so everything else under test is
    /// the real client.
    fn local(builder: HttpFetcherBuilder) -> HttpFetcher {
        HttpFetcherBuilder {
            allow_loopback: true,
            ..builder
        }
        .build()
    }

    const OK: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nbytes";

    /// A listener answering every connection with [`OK`], and its address.
    fn answering() -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                    head.push(byte[0]);
                }
                let _ = stream.write_all(OK);
            }
        });
        address
    }

    /// A resolver that answers every host with `address`, after `wait` returns.
    /// Slow rather than stalled, or stalled until a test opens its gate.
    struct Answering {
        address: SocketAddr,
        wait: Box<dyn Fn() + Send + Sync>,
    }

    impl Resolver for Answering {
        fn resolve(&self, _netloc: &str) -> io::Result<Vec<SocketAddr>> {
            (self.wait)();
            Ok(vec![self.address])
        }
    }

    /// A fetcher over `resolver` that may reach loopback. Only the resolver
    /// differs from production.
    fn over(resolver: Answering) -> HttpFetcher {
        HttpFetcherBuilder {
            allow_loopback: true,
            ..HttpFetcher::builder(1 << 20, Duration::from_secs(30))
        }
        .resolver(resolver)
        .build()
    }

    /// Fetches `url` with one fetch's own deadline, as the prefetch does.
    fn fetch_by(
        fetcher: &HttpFetcher,
        url: &str,
        deadline: Duration,
    ) -> Result<Vec<u8>, FetchError> {
        let deadline = Instant::now() + deadline;
        fetcher.fetch_metered_by(
            url,
            Bounds {
                deadline: Some(deadline),
                stop: &|| false,
            },
            &mut |_| true,
        )
    }

    /// The orphan count is process-wide, so the tests that leave orphans behind
    /// take this in turn: one of them keeps a lookup running past its test, and
    /// its slot would otherwise land in another test's baseline.
    fn orphan_tests() -> std::sync::MutexGuard<'static, ()> {
        static SERIAL: Mutex<()> = Mutex::new(());
        SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// More concurrent lookups than the orphan threshold allows are never
    /// refused, because a lookup that answers inside its deadline is not
    /// counted: the orchestrator's prefetch admits 128 fetches at once, so a
    /// threshold on live lookups would refuse a healthy third of them.
    #[test]
    fn many_concurrent_lookups_inside_their_deadlines_are_never_refused() {
        const CONCURRENT: usize = 64;
        let fetcher = over(Answering {
            address: answering(),
            wait: Box::new(|| thread::sleep(Duration::from_millis(25))),
        });

        let failures: Vec<String> = thread::scope(|scope| {
            let handles: Vec<_> = (0..CONCURRENT)
                .map(|_| {
                    scope.spawn(|| {
                        fetch_by(&fetcher, "http://media.example/x", Duration::from_secs(5))
                    })
                })
                .collect();
            handles
                .into_iter()
                .filter_map(|handle| match handle.join() {
                    Ok(Ok(_)) => None,
                    Ok(Err(error)) => Some(error.to_string()),
                    Err(_panic) => Some("a lookup panicked".to_owned()),
                })
                .collect()
        });

        assert_eq!(
            failures,
            Vec::<String>::new(),
            "{CONCURRENT} healthy lookups"
        );
    }

    /// The threshold counts only lookups their waiter abandoned: an abandoned
    /// lookup enters the count, a count at the threshold refuses the next lookup
    /// before it spawns a thread, and the count returns as those lookups answer.
    ///
    /// The baseline is read under [`orphan_tests`] because the count is
    /// process-wide: another test in this binary leaves an abandoned lookup
    /// running, and its slot must not land inside these assertions.
    #[test]
    fn only_abandoned_lookups_are_capped() {
        let _serialized = orphan_tests();
        let baseline = orphaned_lookups();
        let previous = set_orphan_cap(baseline + 1);
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let opening = Arc::clone(&gate);
        let fetcher = over(Answering {
            address: answering(),
            wait: Box::new(move || {
                let (lock, cvar) = &*opening;
                let mut open = lock.lock().unwrap();
                while !*open {
                    open = cvar.wait(open).unwrap();
                }
            }),
        });
        let url = "http://media.example/x";

        // A fetch whose deadline expires while the resolver is stalled leaves an
        // orphaned lookup behind: one more than the baseline.
        let abandoned = fetch_by(&fetcher, url, Duration::from_millis(50));
        assert!(
            matches!(abandoned, Err(FetchError::TimedOut(_))),
            "{abandoned:?}"
        );
        assert!(
            orphaned_lookups() > baseline,
            "the lookup outlived its waiter"
        );

        // The count is at the cap now, so the next lookup is refused before it
        // spawns another thread.
        let refused = fetch_by(&fetcher, url, Duration::from_secs(5));
        assert!(
            matches!(&refused, Err(FetchError::Fetch(detail)) if detail.contains("still running")),
            "{refused:?}"
        );

        // Once the abandoned lookup answers, the count returns to where it was.
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let settled = Instant::now();
        while orphaned_lookups() > baseline && settled.elapsed() < Duration::from_secs(10) {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            orphaned_lookups(),
            baseline,
            "the answered lookup gave its slot back"
        );

        // With nothing counted against it, the cap admits lookups again.
        set_orphan_cap(usize::MAX);
        let admitted = fetch_by(&fetcher, url, Duration::from_secs(5));
        assert!(admitted.is_ok(), "{admitted:?}");

        set_orphan_cap(previous.unwrap_or(MAX_ORPHANED_LOOKUPS));
    }

    #[test]
    fn an_unconfigured_builder_reads_a_204_as_new_does() {
        let (url, _) = serve(b"HTTP/1.1 204 No Content\r\n\r\n");
        let fetcher = local(HttpFetcher::builder(1024, Duration::from_secs(2)));
        assert_eq!(
            fetcher.fetch(&url),
            Ok(Vec::new()),
            "a 204 reads as an empty body"
        );
    }

    #[test]
    fn a_configured_user_agent_is_sent() {
        let (url, heads) = serve(OK);
        let fetcher = local(
            HttpFetcher::builder(1024, Duration::from_secs(2)).user_agent("Mozilla/5.0 test"),
        );
        assert_eq!(fetcher.fetch(&url).unwrap(), b"bytes");
        let head = heads.recv().unwrap().to_ascii_lowercase();
        assert!(head.contains("user-agent: mozilla/5.0 test\r\n"), "{head}");
    }

    #[test]
    fn require_ok_refuses_every_status_but_200() {
        for (response, code) in [
            (&b"HTTP/1.1 204 No Content\r\n\r\n"[..], 204),
            (
                &b"HTTP/1.1 206 Partial Content\r\nContent-Length: 1\r\n\r\nx"[..],
                206,
            ),
            (
                &b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n"[..],
                403,
            ),
        ] {
            let (url, _) = serve(response);
            let fetcher = local(HttpFetcher::builder(1024, Duration::from_secs(2)).require_ok());
            assert_eq!(fetcher.fetch(&url), Err(FetchError::Status(code)));
        }
        let (url, _) = serve(OK);
        let fetcher = local(HttpFetcher::builder(1024, Duration::from_secs(2)).require_ok());
        assert_eq!(fetcher.fetch(&url).unwrap(), b"bytes");
    }

    #[test]
    fn a_declared_length_over_the_cap_is_refused_before_the_body() {
        let (url, _) = serve(b"HTTP/1.1 200 OK\r\nContent-Length: 2048\r\n\r\nshort");
        let fetcher =
            local(HttpFetcher::builder(1024, Duration::from_secs(2)).refuse_declared_over_cap());
        let mut offered = 0;
        assert_eq!(
            fetcher.fetch_metered(&url, &mut |piece| {
                offered += piece.len();
                true
            }),
            Err(FetchError::ExceedsCap)
        );
        assert_eq!(offered, 0, "no piece of the body was read");
    }

    #[test]
    fn a_streamed_body_over_the_cap_is_refused_without_a_length() {
        let (url, _) = serve(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n0123456789abcdef");
        let fetcher = local(HttpFetcher::builder(8, Duration::from_secs(2)));
        assert_eq!(fetcher.fetch(&url), Err(FetchError::ExceedsCap));
    }

    #[test]
    fn reject_empty_refuses_a_zero_byte_body() {
        let (url, _) = serve(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
        let fetcher = local(HttpFetcher::builder(1024, Duration::from_secs(2)).reject_empty());
        assert_eq!(fetcher.fetch(&url), Err(FetchError::Empty));
    }

    #[test]
    fn a_refused_piece_ends_the_fetch_before_it_is_kept() {
        let (url, _) = serve(OK);
        let fetcher = local(HttpFetcher::builder(1024, Duration::from_secs(2)));
        let mut offered = Vec::new();
        assert_eq!(
            fetcher.fetch_metered(&url, &mut |piece| {
                offered.push(piece.to_vec());
                false
            }),
            Err(FetchError::Refused)
        );
        assert_eq!(offered, [b"bytes".to_vec()]);

        let mut total = 0;
        assert_eq!(
            fetcher
                .fetch_metered(&url, &mut |piece| {
                    total += piece.len();
                    true
                })
                .unwrap(),
            b"bytes"
        );
        assert_eq!(total, 5, "every byte kept was offered");
    }

    #[test]
    fn loopback_stays_blocked_unless_allowed() {
        let (url, _) = serve(OK);
        let fetcher = HttpFetcher::builder(1024, Duration::from_secs(2)).build();
        let error = fetcher.fetch(&url).unwrap_err();
        assert!(matches!(error, FetchError::Blocked(_)), "{error:?}");
        assert_eq!(
            error.to_string(),
            "fetch failed: could not connect to the media host",
            "names neither the host nor the guard"
        );
        assert!(format!("{error:?}").contains("blocked"), "{error:?}");
        let allowed = local(HttpFetcher::builder(1024, Duration::from_secs(2)));
        assert_eq!(allowed.fetch(&url).unwrap(), b"bytes");
    }

    /// A refused connection reads as the guard's refusal does, so the text
    /// does not tell a down host from a blocked one.
    #[test]
    fn a_refused_connection_reads_as_a_blocked_one() {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let fetcher = local(HttpFetcher::builder(1024, Duration::from_secs(2)));
        let error = fetcher
            .fetch(&format!("http://127.0.0.1:{port}/a.png"))
            .unwrap_err();
        assert!(matches!(error, FetchError::Unreachable(_)), "{error:?}");
        assert_eq!(
            error.to_string(),
            FetchError::Blocked(String::new()).to_string()
        );
    }

    /// A TLS handshake that fails, here against an origin that answers the
    /// hello in plain HTTP, keeps its own text rather than reading as an
    /// unreachable host.
    #[test]
    fn a_failed_tls_handshake_keeps_its_own_text() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("https://{}/x", listener.local_addr().unwrap());
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut hello = [0u8; 64];
            let _ = stream.read(&mut hello);
            let _ = stream.write_all(OK);
        });
        let fetcher = local(HttpFetcher::builder(1024, Duration::from_secs(5)));
        let error = fetcher.fetch(&url).unwrap_err();
        assert!(matches!(error, FetchError::Fetch(_)), "{error:?}");
        assert_ne!(
            error.to_string(),
            FetchError::Blocked(String::new()).to_string()
        );
    }

    #[test]
    fn a_body_that_stalls_past_the_timeout_timed_out() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/x", listener.local_addr().unwrap());
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request);
            // Five of the ten bytes it declares, then nothing.
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nshort")
                .unwrap();
            thread::sleep(Duration::from_secs(5));
        });
        let fetcher = local(HttpFetcher::builder(1024, Duration::from_millis(300)));
        let error = fetcher.fetch(&url).unwrap_err();
        assert!(matches!(error, FetchError::TimedOut(_)), "{error:?}");
    }

    #[test]
    fn resolver_blocks_non_public_and_allows_public() {
        // Numeric addresses resolve without DNS, so this is offline and
        // deterministic. The classifier itself is exhaustively tested in `ssrf`.
        assert!(GUARD.resolve("127.0.0.1:80").is_err()); // loopback
        assert!(GUARD.resolve("10.0.0.1:80").is_err()); // private
        assert!(GUARD.resolve("169.254.169.254:80").is_err()); // metadata
        let ok = GUARD.resolve("8.8.8.8:80").unwrap();
        assert_eq!(ok, vec!["8.8.8.8:80".parse().unwrap()]);
    }

    /// A lookup runs under the deadline the fetch set for this thread, and one
    /// that outlives it is given up on rather than waited for: `getaddrinfo`
    /// takes no deadline of its own.
    #[test]
    fn a_lookup_outlasting_the_deadline_is_abandoned() {
        let _serialized = orphan_tests();
        let netloc = "media.example:80";
        let began = Instant::now();
        let error = within(Some(Instant::now() + Duration::from_millis(50)), || {
            wait_until(Instant::now() + Duration::from_millis(50), move || {
                thread::sleep(Duration::from_secs(5));
                Ok(Vec::<SocketAddr>::new())
            })
        })
        .expect_err(netloc);
        assert_eq!(error.kind(), io::ErrorKind::TimedOut, "{error}");
        assert!(
            began.elapsed() < Duration::from_secs(2),
            "waited {:?} for a lookup past its deadline",
            began.elapsed()
        );

        // A deadline already spent fails before any work starts, and a literal
        // address is unaffected by one: parsing it is not work that can outlive
        // anything.
        let past = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .expect("a second of uptime");
        let error = within(Some(past), || GUARD.resolve(netloc)).expect_err(netloc);
        assert_eq!(error.kind(), io::ErrorKind::TimedOut, "{error}");
        assert_eq!(
            within(Some(past), || GUARD.resolve("8.8.8.8:80"))
                .unwrap()
                .len(),
            1
        );
    }

    /// The count a finish and an abandon race over is never a huge number.
    ///
    /// The thread's finish runs here in the two instructions between the
    /// abandon's count and its state change, which is the window that made the
    /// count wrap: counting after the state change let the thread give back a
    /// slot that was never taken, so the count read `usize::MAX` and every lookup
    /// in the process was refused until it settled.
    #[test]
    fn a_finish_racing_an_abandon_never_reads_a_huge_count() {
        /// The highest count the racing finish saw, before and after its own
        /// hand-back.
        static HIGHEST: AtomicUsize = AtomicUsize::new(0);

        /// The thread finishing exactly inside the abandon's window.
        fn finish_in_the_window(state: &LookupState) {
            HIGHEST.fetch_max(orphaned_lookups(), Ordering::AcqRel);
            state.finished();
            HIGHEST.fetch_max(orphaned_lookups(), Ordering::AcqRel);
        }

        let _serialized = orphan_tests();
        let baseline = orphaned_lookups();
        HIGHEST.store(baseline, Ordering::Release);
        let state = Arc::new(LookupState::default());
        set_race_hook(Some(finish_in_the_window));
        state.abandoned();
        set_race_hook(None);

        assert_eq!(
            orphaned_lookups(),
            baseline,
            "a lookup that finished before it was counted keeps its slot"
        );
        assert!(
            HIGHEST.load(Ordering::Acquire) <= baseline.saturating_add(1),
            "the count read {} where the baseline is {baseline}",
            HIGHEST.load(Ordering::Acquire)
        );
    }

    /// A literal address needs no lookup, so it cannot be counted against the
    /// orphan cap: with the cap at its floor, a name is refused and the same
    /// address spelled as a literal still resolves.
    #[test]
    fn a_literal_address_skips_the_lookup_thread_and_its_cap() {
        let _serialized = orphan_tests();
        let previous = set_orphan_cap(0);
        let guard = SsrfResolver {
            allow_loopback: true,
            refuse_any_blocked: false,
            #[cfg(any(test, feature = "test-util"))]
            injected: None,
        };

        // Every lookup here runs under a deadline, which is the only state the
        // cap is read in: a literal answers anyway, because it never reaches the
        // helper thread the cap bounds.
        let deadline = Some(Instant::now() + Duration::from_secs(5));
        assert_eq!(
            within(deadline, || guard.resolve("8.8.8.8:80")).unwrap(),
            vec!["8.8.8.8:80".parse().unwrap()],
            "a literal is parsed, not looked up"
        );
        assert!(
            within(deadline, || guard.resolve("media.example:80")).is_err(),
            "a name still meets the cap"
        );
        // The classifier applies to a literal like any other address.
        assert!(within(deadline, || guard.resolve("10.0.0.1:80")).is_err());

        set_orphan_cap(previous.unwrap_or(MAX_ORPHANED_LOOKUPS));
    }

    /// A lookup that panics after its waiter gave up still hands its slot back:
    /// the abandonment is counted, and unwinding drops the guard that returns it.
    /// Without the guard the process would lose that slot for good.
    #[test]
    fn an_abandoned_lookup_that_panics_gives_its_slot_back() {
        let _serialized = orphan_tests();
        let baseline = orphaned_lookups();
        let error = wait_until(
            Instant::now() + Duration::from_millis(50),
            || -> io::Result<Vec<SocketAddr>> {
                thread::sleep(Duration::from_millis(150));
                panic!("a resolver that fails after its deadline");
            },
        )
        .expect_err("the lookup is abandoned at its deadline");
        assert_eq!(error.kind(), io::ErrorKind::TimedOut, "{error}");
        assert!(
            orphaned_lookups() > baseline,
            "the lookup outlived its waiter"
        );

        // The thread panics a moment later, and the guard it owns hands the slot
        // back on the way out.
        let settled = Instant::now();
        while orphaned_lookups() > baseline && settled.elapsed() < Duration::from_secs(10) {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            orphaned_lookups(),
            baseline,
            "the panicking lookup kept its slot"
        );
    }

    /// A fetch whose deadline passes mid-request ends then, not at the agent's
    /// timeout: the remaining time is the request's own.
    #[test]
    fn a_fetch_past_its_deadline_timed_out() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/x", listener.local_addr().unwrap());
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut head = [0u8; 4096];
                let _read = stream.read(&mut head);
                // Accept, then answer no byte of head or body for longer
                // than the deadline under test.
                thread::sleep(Duration::from_secs(5));
            }
        });
        let fetcher = local(HttpFetcher::builder(1024, Duration::from_secs(30)));
        let began = Instant::now();
        let error = fetcher
            .fetch_metered_by(
                &url,
                Bounds {
                    deadline: Some(Instant::now() + Duration::from_millis(150)),
                    stop: &|| false,
                },
                &mut |_| true,
            )
            .expect_err("the deadline passes");
        assert!(matches!(error, FetchError::TimedOut(_)), "{error:?}");
        assert!(
            began.elapsed() < Duration::from_secs(5),
            "waited {:?}, not the deadline",
            began.elapsed()
        );
        // A deadline already spent never sends the request.
        assert!(matches!(
            fetcher.fetch_metered_by(
                &url,
                Bounds {
                    deadline: Some(Instant::now()),
                    stop: &|| false,
                },
                &mut |_| true,
            ),
            Err(FetchError::TimedOut(_))
        ));
    }

    /// A connect that stalls ends by the caller's deadline, not the
    /// configured timeout.
    #[test]
    fn a_stalled_connect_ends_by_the_deadline() {
        let _serial = orphan_tests();
        let (stalled, _held) = stalled_listener();
        let fetcher = local(
            HttpFetcher::builder(1024, Duration::from_secs(30))
                .connect_timeout(Duration::from_secs(1)),
        );
        let began = Instant::now();
        let error = fetcher
            .fetch_metered_by(
                &format!("http://{stalled}/a.png"),
                Bounds {
                    deadline: Some(Instant::now() + Duration::from_millis(300)),
                    stop: &|| false,
                },
                &mut |_| true,
            )
            .expect_err("the connect stalls");
        assert!(matches!(error, FetchError::TimedOut(_)), "{error:?}");
        assert!(
            began.elapsed() < Duration::from_secs(1),
            "waited {:?}, not the deadline",
            began.elapsed()
        );
    }

    /// A redirect late in the budget to a host whose connect stalls ends by
    /// the deadline too: ureq times each hop's connect from its own start.
    #[test]
    fn a_late_redirect_to_a_stalled_host_ends_by_the_deadline() {
        let _serial = orphan_tests();
        let (stalled, _held) = stalled_listener();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/a.png", listener.local_addr().unwrap());
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut head = [0u8; 4096];
            let _read = stream.read(&mut head);
            thread::sleep(Duration::from_millis(250));
            let _sent = write!(
                stream,
                "HTTP/1.1 302 Found\r\nLocation: http://{stalled}/b.png\r\nContent-Length: 0\r\n\r\n"
            );
            thread::sleep(Duration::from_secs(5));
        });
        let fetcher = local(
            HttpFetcher::builder(1024, Duration::from_secs(30))
                .connect_timeout(Duration::from_secs(1)),
        );
        let began = Instant::now();
        let error = fetcher
            .fetch_metered_by(
                &url,
                Bounds {
                    deadline: Some(Instant::now() + Duration::from_millis(500)),
                    stop: &|| false,
                },
                &mut |_| true,
            )
            .expect_err("the redirected connect stalls");
        assert!(matches!(error, FetchError::TimedOut(_)), "{error:?}");
        assert!(
            began.elapsed() < Duration::from_secs(1),
            "waited {:?}, not the deadline",
            began.elapsed()
        );
    }

    /// A caller that stopped sends nothing, and reads nothing of a body whose
    /// head has already arrived.
    #[test]
    fn a_stopped_fetch_refuses_before_sending() {
        let (url, heads) = serve(OK);
        let fetcher = local(HttpFetcher::builder(1024, Duration::from_secs(2)));
        let error = fetcher
            .fetch_metered_by(
                &url,
                Bounds {
                    deadline: None,
                    stop: &|| true,
                },
                &mut |_| true,
            )
            .expect_err("the caller stopped");
        assert_eq!(error, FetchError::Refused);
        assert!(
            heads.recv_timeout(Duration::from_millis(100)).is_err(),
            "a stopped fetch reached the origin"
        );
    }

    /// A socket that answers from memory and, on request, interrupts its next
    /// writes: the wrapper's own bounds are what a test of it pins.
    #[derive(Debug)]
    struct Stub {
        payload: Vec<u8>,
        /// Writes that report an interrupted syscall before accepting anything.
        interruptions: usize,
        /// Writes that report a syscall that ran out its slice, which a send
        /// timeout does when it moved nothing.
        timeouts: usize,
    }

    impl Read for Stub {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let taken = buf.len().min(self.payload.len());
            buf[..taken].copy_from_slice(&self.payload[..taken]);
            self.payload.drain(..taken);
            Ok(taken)
        }
    }

    impl Write for Stub {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.interruptions > 0 {
                self.interruptions -= 1;
                return Err(io::Error::from(io::ErrorKind::Interrupted));
            }
            if self.timeouts > 0 {
                self.timeouts -= 1;
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "this socket's write timed out",
                ));
            }
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl ReadWrite for Stub {
        fn socket(&self) -> Option<&TcpStream> {
            None
        }
    }

    /// ureq hands a pooled connection to a later request, so the bound on its
    /// socket is that request's deadline rather than the one the connection was
    /// opened under: a wrapper keeping the opening fetch's deadline would end
    /// the next fetch early, and refuse it outright once that deadline passed.
    #[test]
    fn a_reused_socket_takes_the_next_fetches_deadline() {
        let mut io = DeadlineIo::new(Box::new(Stub {
            payload: b"four".to_vec(),
            interruptions: 0,
            timeouts: 0,
        }));
        let mut buf = [0u8; 2];
        // Opened under no deadline, as a fetch without one does.
        within(None, || assert_eq!(io.read(&mut buf).unwrap(), 2));
        // The second fetch's deadline binds, whatever opened the connection.
        let past = Instant::now()
            .checked_sub(Duration::from_millis(1))
            .expect("a clock past the epoch");
        let error = within(Some(past), || io.read(&mut buf)).expect_err("the deadline passed");
        assert_eq!(error.kind(), io::ErrorKind::TimedOut, "{error:?}");
        // And a later fetch with no deadline is not cut by the one before it.
        within(None, || assert_eq!(io.read(&mut buf).unwrap(), 2));
    }

    /// A write the kernel interrupts put nothing on the wire, so the buffer goes
    /// again rather than failing a fetch that has time left.
    #[test]
    fn an_interrupted_write_is_retried() {
        let mut io = DeadlineIo::new(Box::new(Stub {
            payload: Vec::new(),
            interruptions: 1,
            timeouts: 0,
        }));
        let written = within(Some(Instant::now() + Duration::from_secs(5)), || {
            io.write(b"hello")
        });
        assert_eq!(written.unwrap(), 5);
    }

    /// A write that times out moved nothing, so it goes again under a fresh
    /// slice: a partial send returns the count it moved, which is what POSIX
    /// specifies for a send timeout, so `WouldBlock` is a syscall that refused
    /// before it started.
    #[test]
    fn a_write_that_ran_out_its_slice_is_retried() {
        let mut io = DeadlineIo::new(Box::new(Stub {
            payload: Vec::new(),
            interruptions: 0,
            timeouts: 1,
        }));
        let written = within(Some(Instant::now() + Duration::from_secs(5)), || {
            io.write(b"hello")
        });
        assert_eq!(written.unwrap(), 5);
    }

    /// And a peer that never accepts a byte ends at the bound rather than
    /// looping: every retry re-reads the time left, and a spent bound is an
    /// error.
    #[test]
    fn a_write_that_never_leaves_its_slice_ends_at_the_bound() {
        let mut io = DeadlineIo::new(Box::new(Stub {
            payload: Vec::new(),
            interruptions: 0,
            timeouts: usize::MAX,
        }));
        let began = Instant::now();
        let written = within(Some(Instant::now() + Duration::from_millis(50)), || {
            io.write(b"hello")
        });
        let error = written.expect_err("the bound ends it");
        assert_eq!(error.kind(), io::ErrorKind::TimedOut, "{error:?}");
        assert!(
            began.elapsed() < Duration::from_secs(2),
            "it ran past the bound: {:?}",
            began.elapsed()
        );
    }

    /// The body read runs under the fetch's own bound, which is what lets
    /// [`DeadlineIo`] cap each of its syscalls: ureq's deadline stream re-arms
    /// the socket timeout once per `fill_buf`, and rustls assembles a whole
    /// record inside one, so a dripped record outlives that stream's bound
    /// without this. Read from the closure the body loop hands each piece to,
    /// which runs on that same thread.
    #[test]
    fn the_body_read_runs_under_the_fetches_bound() {
        let (url, _heads) = serve(OK);
        let fetcher = local(HttpFetcher::builder(1024, Duration::from_secs(5)));
        let seen = std::cell::Cell::new(None);
        let body = fetcher
            .fetch_metered_by(
                &url,
                Bounds {
                    deadline: Some(Instant::now() + Duration::from_secs(2)),
                    stop: &|| false,
                },
                &mut |_piece| {
                    seen.set(FETCH_DEADLINE.get());
                    true
                },
            )
            .expect("the body reads");
        assert_eq!(body, b"bytes");
        assert!(
            seen.get().is_some(),
            "the body loop read a socket with no bound armed"
        );
    }

    /// A handshake an origin drips cannot outlast the bound the fetch carries.
    ///
    /// ureq 2.12 runs the whole rustls handshake inside its connector, where the
    /// only bound is the socket timeout it armed at connect — the time left. A
    /// socket timeout is per read, so a server that sends one handshake byte
    /// inside each window restarts it and keeps the fetch going until it hangs
    /// up: the loop below drips for five seconds. The deadline connector ends it
    /// at the deadline instead.
    #[test]
    fn a_dripped_tls_handshake_ends_at_the_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("https://{}/x", listener.local_addr().unwrap());
        let dribbling = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut hello = [0u8; 4096];
            let _read = stream.read(&mut hello);
            // A TLS record header claiming 64 payload bytes, then one byte of
            // that payload every 200 ms: each one is inside the socket timeout
            // ureq armed, and together they outlast the deadline by a lot.
            if stream.write_all(b"\x16\x03\x03\x00\x40").is_err() {
                return;
            }
            for _ in 0..25 {
                thread::sleep(Duration::from_millis(200));
                if stream.write_all(b"\x02").is_err() {
                    return;
                }
            }
        });
        let fetcher = local(HttpFetcher::builder(1 << 20, Duration::from_secs(30)));
        let began = Instant::now();
        let error = fetcher
            .fetch_metered_by(
                &url,
                Bounds {
                    deadline: Some(Instant::now() + Duration::from_secs(1)),
                    stop: &|| false,
                },
                &mut |_| true,
            )
            .expect_err("the handshake cannot finish");
        let elapsed = began.elapsed();
        assert!(matches!(error, FetchError::TimedOut(_)), "{error:?}");
        assert!(
            elapsed < Duration::from_secs(2),
            "the handshake ran on the server's pace: {elapsed:?}"
        );
        let _ = dribbling.join();
    }

    /// The same drip, with a caller deadline later than the configured timeout:
    /// the handshake ends at the timeout, not at the deadline.
    ///
    /// A caller whose own budget is looser than this fetcher's — a
    /// `response_timeout` above it, say — would otherwise hold a fetch slot
    /// through a handshake that drips until the caller's deadline, long past the
    /// bound `fetch_metered_by` documents. The socket wrapper is armed with the
    /// sooner of the two for exactly this case.
    #[test]
    fn a_dripped_handshake_ends_at_the_configured_timeout_before_the_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("https://{}/x", listener.local_addr().unwrap());
        let dribbling = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut hello = [0u8; 4096];
            let _read = stream.read(&mut hello);
            if stream.write_all(b"\x16\x03\x03\x00\x40").is_err() {
                return;
            }
            for _ in 0..25 {
                thread::sleep(Duration::from_millis(200));
                if stream.write_all(b"\x02").is_err() {
                    return;
                }
            }
        });
        // A one-second timeout under a thirty-second deadline.
        let fetcher = local(HttpFetcher::builder(1 << 20, Duration::from_secs(1)));
        let began = Instant::now();
        let error = fetcher
            .fetch_metered_by(
                &url,
                Bounds {
                    deadline: Some(Instant::now() + Duration::from_secs(30)),
                    stop: &|| false,
                },
                &mut |_| true,
            )
            .expect_err("the handshake cannot finish");
        let elapsed = began.elapsed();
        assert!(matches!(error, FetchError::TimedOut(_)), "{error:?}");
        assert!(
            elapsed < Duration::from_secs(2),
            "the handshake ran past the configured timeout: {elapsed:?}"
        );
        let _ = dribbling.join();
    }

    #[test]
    fn fetch_refuses_a_loopback_url() {
        // End-to-end: the guard must refuse a loopback destination. The resolver
        // rejects 127.0.0.1 before any TCP connection, so this needs no server
        // and cannot hang; if the guard ever failed to block loopback, ureq
        // would attempt the connection and this would not be a clean error.
        let f = HttpFetcher::new(1024, Duration::from_secs(2));
        assert!(f.fetch("http://127.0.0.1:80/x").is_err());
    }
}
