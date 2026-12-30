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
//! Compiled-grammar cache with off-thread compilation.
//!
//! Compiling a grammar is expensive, and the scheduler builds a batch per tick:
//! a compile on that path stalls every unconstrained request sharing the tick.
//! So this owns the threading `formatspec_engine::GrammarRuntime` deliberately
//! does not — a concurrency cap, a queue behind it, and the callback that wakes
//! the driver loop when a compile lands. The scheduler asks whether a grammar is
//! ready; a miss starts a compile and parks the request until a later tick finds
//! it cached.
//!
//! Callers pass the grammar as the request carries it: a `FormatSpec` wire frame,
//! decoded per call. Compiles are keyed the way `GrammarRuntime` keys its own
//! caches — schema version and tag, gate excluded — so two requests that share a
//! grammar but gate it differently share its compile.

use std::{
    collections::{HashSet, VecDeque},
    hash::{BuildHasher, BuildHasherDefault, DefaultHasher},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use engine_telemetry::metrics::{
    GrammarCacheChurn, GrammarCacheGauges, record_grammar_cache_churn,
};
use formatspec_engine::{
    Gate, GrammarAdmissionError, GrammarBackend, GrammarCompiler, GrammarInternalError,
    GrammarPayload, GrammarRuntime, Lookup, MatcherSession,
};

/// Max concurrent compiles; bounds worker-thread fan-out (excess wait in `pending`).
const MAX_CONCURRENT_COMPILES: usize = 4;

/// Max grammars queued behind the concurrency cap; a miss past this is parked.
const MAX_PENDING: usize = 64;

/// Digests of grammars the cache has held as templates, kept so a compile of
/// one that was evicted counts as a recompile. Eight per default cache entry:
/// a grammar evicted and asked for again past this many newer templates is not
/// churn worth counting.
const TEMPLATE_HISTORY: usize = 1024;

/// Stack for a compile worker. xgrammar's schema converter recurses once per
/// nesting level on this thread and a stack overflow kills the engine.
/// `FormatSpec` refuses a schema whose expansion it cannot bound within
/// `MAX_SCHEMA_DEPTH`, which needs under 1 MiB. The rest is margin for the
/// converter's frames being larger than measured, not for an understated
/// depth: an unbounded understatement outgrows any stack. Sized
/// explicitly because the default was not one size: asking for Rust's 2 MiB,
/// a worker could also be handed an 8 MiB stack glibc recycled from an exited
/// xgrammar pool thread, so its limit depended on which threads ran before.
const COMPILE_STACK_BYTES: usize = 16 * 1024 * 1024;

/// Whether a constrained request can be admitted this tick.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Readiness {
    /// Compiled and cached: [`GrammarCache::session`] starts the constraint.
    Ready,
    /// Compiling, queued, or backlogged: park the request and retry.
    Compiling,
    /// The grammar will not compile. The class is the route the request takes.
    Failed(GrammarAdmissionError),
}

/// What one compile covers, keyed the way [`GrammarRuntime`] keys its own
/// caches: the schema version and the tag JSON, with the gate left out. Keying by
/// the wire frame instead would make two requests that differ only in when
/// enforcement begins each compile the one template the runtime stores once.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CompileKey {
    schema_version: u16,
    tag: String,
}

impl CompileKey {
    fn of(payload: &GrammarPayload) -> Self {
        let GrammarPayload::Xgrammar {
            schema_version,
            tag,
            ..
        } = payload;
        Self {
            schema_version: *schema_version,
            tag: tag.as_json().to_owned(),
        }
    }

    /// A fixed-seed digest, so one computed when a compile lands still matches
    /// one computed on a later tick.
    fn digest(&self) -> u64 {
        BuildHasherDefault::<DefaultHasher>::default().hash_one(self)
    }
}

/// A grammar waiting for a compile slot. Carries the decoded payload so the
/// promotion path needs no second frame parse.
struct Queued {
    key: CompileKey,
    payload: GrammarPayload,
    /// The frame's length, for the compile span. Not the tag's length.
    grammar_bytes: usize,
}

/// A decoder reservation's grammar, decoded on the caller's thread by
/// [`GrammarCache::screen_reservation`] so the scheduler grants it, and starts
/// its compile, without reading the frame again.
pub(crate) struct ReservedGrammar {
    queued: Queued,
    digest: u64,
}

impl ReservedGrammar {
    /// Names the compile, so a parked oversized one is kept for the import.
    #[must_use]
    pub(crate) fn digest(&self) -> GrammarDigest {
        GrammarDigest(self.digest)
    }
}

impl std::fmt::Debug for ReservedGrammar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReservedGrammar")
            .field("grammar_bytes", &self.queued.grammar_bytes)
            .finish_non_exhaustive()
    }
}

/// [`CompileKey::digest`] of a grammar a reservation holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct GrammarDigest(u64);

/// A compiled grammar larger than the whole byte budget, parked for the
/// requests waiting on its compile instead of cached. Each claim forks it.
struct Handoff {
    key: CompileKey,
    /// [`CompileKey::digest`] of `key`, kept so a sweep need not rehash a tag
    /// that can run to megabytes.
    digest: u64,
    session: MatcherSession,
    /// What the backend reported at compile time; the session holds all of it.
    bytes: usize,
}

struct Inner {
    runtime: GrammarRuntime,
    max_bytes: usize,
    /// Completed oversized compiles awaiting their requests, bounded by the worker cap.
    handoffs: VecDeque<Handoff>,
    /// Grammars with a compile worker in flight (<= [`MAX_CONCURRENT_COMPILES`]).
    in_flight: HashSet<CompileKey>,
    /// Grammars waiting for a compile slot (<= [`MAX_PENDING`]), drained FIFO.
    pending: VecDeque<Queued>,
    /// [`CompileKey::digest`]s of grammars stored as templates, oldest first
    /// (<= [`TEMPLATE_HISTORY`]). A template leaves the runtime only by
    /// eviction, so compiling one of these again is a recompile.
    templated: VecDeque<u64>,
    /// Compiles of a grammar in `templated`, mirroring
    /// `max.grammar.cache_recompile_count`.
    recompiles: u64,
    /// Invoked off-lock after a compile completes, to wake the driver loop
    /// (boxed `Fn` so `engine-sched` needs no tokio dependency).
    on_compile_complete: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// Where a fresh compile request goes (a pure function of pool/queue occupancy).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompileAdmission {
    /// A concurrency slot is free: spawn a compile worker now.
    SpawnNow,
    /// Concurrency full but the pending queue has room: enqueue.
    Queued,
    /// Both the pool and the pending queue are full: park (retry later).
    QueueFull,
}

/// Compiled grammars shared across requests, compiled off the scheduler's path.
#[derive(Clone)]
pub struct GrammarCache {
    /// Outside the mutex on purpose: a compile that borrowed the runtime would
    /// hold this lock for its whole duration, which is the stall being avoided.
    compiler: GrammarCompiler,
    /// See [`Self::generation`].
    generation: Arc<AtomicU64>,
    inner: Arc<Mutex<Inner>>,
}

impl std::fmt::Debug for GrammarCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrammarCache").finish_non_exhaustive()
    }
}

impl GrammarCache {
    #[must_use]
    pub fn new(backend: Arc<dyn GrammarBackend>, capacity: usize) -> Self {
        Self::with_limits(backend, capacity, 0)
    }

    /// A cache bounded by `capacity` templates and, unless `max_bytes` is `0`, by
    /// the bytes their compiled grammars hold. A count alone does not bound memory:
    /// one large tool schema compiles to GBs of token masks.
    #[must_use]
    pub fn with_limits(
        backend: Arc<dyn GrammarBackend>,
        capacity: usize,
        max_bytes: usize,
    ) -> Self {
        let capacity = std::num::NonZeroUsize::new(capacity.max(1)).expect("capacity is non-zero");
        let runtime =
            GrammarRuntime::with_limits(backend, capacity, std::num::NonZeroUsize::new(max_bytes));
        Self {
            compiler: runtime.compiler(),
            generation: Arc::new(AtomicU64::new(0)),
            inner: Arc::new(Mutex::new(Inner {
                runtime,
                max_bytes,
                handoffs: VecDeque::new(),
                in_flight: HashSet::new(),
                pending: VecDeque::new(),
                templated: VecDeque::new(),
                recompiles: 0,
                on_compile_complete: None,
            })),
        }
    }

    /// Counter of completed compiles and handoffs a claim took out, for a caller re-asking
    /// about the same frame. An unchanged count means a [`Readiness::Compiling`]
    /// answer still holds, so a parked request can skip re-reading a frame that
    /// may run to megabytes. It says nothing about [`Readiness::Failed`], which the runtime
    /// expires on a TTL without bumping this.
    ///
    /// The count moves under the cache lock, so a caller that has read an answer
    /// out of the cache has already seen the bump that answer came with.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Install a callback fired after each compile completes, to wake the driver loop.
    pub fn set_compile_wake(&self, wake: Arc<dyn Fn() + Send + Sync>) {
        self.lock().on_compile_complete = Some(wake);
    }

    /// Whether `grammar` is ready, without starting a compile.
    #[must_use]
    pub fn lookup(&self, grammar: &str) -> Readiness {
        let payload = match decode(grammar) {
            Ok(payload) => payload,
            Err(error) => return Readiness::Failed(error),
        };
        self.lock().readiness(&payload)
    }

    /// Whether `grammar` is ready, starting a compile if none is under way.
    /// Never blocks.
    #[must_use]
    pub fn ensure_compiled(&self, grammar: &str) -> Readiness {
        let payload = match decode(grammar) {
            Ok(payload) => payload,
            Err(error) => return Readiness::Failed(error),
        };
        self.ensure(Queued {
            key: CompileKey::of(&payload),
            payload,
            grammar_bytes: grammar.len(),
        })
    }

    /// Reads a decoder reservation's grammar off the scheduler thread: the
    /// frame can run to megabytes, and a full decoder is asked again and again.
    ///
    /// # Errors
    ///
    /// The compile failure the import would end with, for a grammar the
    /// compiler refused (a [`GrammarAdmissionError::Reject`]). `Ok(None)` for
    /// a frame this engine cannot read or a compile that faulted: the import
    /// meets that failure itself, and no compile is worth starting for it.
    pub(crate) fn screen_reservation(
        &self,
        grammar: &str,
    ) -> Result<Option<ReservedGrammar>, GrammarAdmissionError> {
        let payload = match decode(grammar) {
            Ok(payload) => payload,
            Err(error @ GrammarAdmissionError::Reject(_)) => return Err(error),
            Err(_) => return Ok(None),
        };
        match self.lock().readiness(&payload) {
            Readiness::Failed(error @ GrammarAdmissionError::Reject(_)) => return Err(error),
            Readiness::Failed(_) => return Ok(None),
            Readiness::Ready | Readiness::Compiling => {}
        }
        let key = CompileKey::of(&payload);
        let digest = key.digest();
        Ok(Some(ReservedGrammar {
            queued: Queued {
                key,
                payload,
                grammar_bytes: grammar.len(),
            },
            digest,
        }))
    }

    /// [`Self::ensure_compiled`] for a granted reservation's grammar, without
    /// decoding it again.
    #[must_use]
    pub(crate) fn ensure_reserved(&self, grammar: ReservedGrammar) -> Readiness {
        self.ensure(grammar.queued)
    }

    fn ensure(&self, queued: Queued) -> Readiness {
        let mut inner = self.lock();
        match inner.readiness(&queued.payload) {
            Readiness::Ready => Readiness::Ready,
            Readiness::Failed(error) => Readiness::Failed(error),
            // Already being handled (worker running or queued): park.
            Readiness::Compiling if inner.is_handled(&queued.key) => Readiness::Compiling,
            Readiness::Compiling => {
                match inner.admit_compile() {
                    CompileAdmission::SpawnNow => {
                        inner.in_flight.insert(queued.key.clone());
                        drop(inner);
                        self.spawn_compile(queued.key, queued.payload, queued.grammar_bytes);
                    }
                    CompileAdmission::Queued => inner.pending.push_back(queued),
                    // Backlog full: park; the scheduler re-requests on a later tick.
                    CompileAdmission::QueueFull => {}
                }
                Readiness::Compiling
            }
        }
    }

    /// Start a session for `grammar` from its cached template or a fork of a
    /// parked oversized compile, with the gate the frame carries. `None` when
    /// neither is available, so callers gate on [`Self::ensure_compiled`] first. The gate
    /// comes back with the session because they are one decision: a gate sourced elsewhere could hand control
    /// over on a token the grammar does not open with.
    #[must_use]
    pub fn session(&self, grammar: &str) -> Option<(MatcherSession, Gate)> {
        let payload = decode(grammar).ok()?;
        let mut inner = self.lock();
        let session = self
            .claim_handoff(&mut inner, &payload)
            .or_else(|| inner.runtime.cached_session(&payload))?;
        Some((session, payload.gate().clone()))
    }

    /// Claim only an oversized compile, leaving reusable templates untouched.
    pub(crate) fn take_handoff(&self, grammar: &str) -> Option<(MatcherSession, Gate)> {
        let payload = decode(grammar).ok()?;
        let session = self.claim_handoff(&mut self.lock(), &payload)?;
        Some((session, payload.gate().clone()))
    }

    /// Whether any oversized compile is parked, so a caller can skip building
    /// the set [`Self::release_unwanted_handoffs`] takes.
    #[must_use]
    pub fn has_handoffs(&self) -> bool {
        !self.lock().handoffs.is_empty()
    }

    /// Drop every parked oversized compile that none of `wanted` (grammar frames
    /// that may still claim one) would claim, returning how many went. A claim
    /// forks the compile rather than taking it, so this is what frees one once
    /// its waiters have all claimed it or timed out, been cancelled or been
    /// rejected, and each handoff is larger than the whole byte budget.
    ///
    /// Frames are decoded in order and the walk stops at the last parked
    /// compile's taker, so listing likely takers first (imports) saves decoding
    /// the frames behind it.
    pub fn release_unwanted_handoffs<'a>(
        &self,
        wanted: impl IntoIterator<Item = &'a str>,
    ) -> usize {
        self.release_handoffs_unless(std::iter::empty(), wanted)
    }

    /// [`Self::release_unwanted_handoffs`], also keeping the compiles named by
    /// `reserved`: those granted reservations started, whose imports have not
    /// arrived to claim them.
    pub(crate) fn release_handoffs_unless<'a>(
        &self,
        reserved: impl IntoIterator<Item = GrammarDigest>,
        wanted: impl IntoIterator<Item = &'a str>,
    ) -> usize {
        let mut untaken: HashSet<u64> = self
            .lock()
            .handoffs
            .iter()
            .map(|handoff| handoff.digest)
            .collect();
        for GrammarDigest(digest) in reserved {
            untaken.remove(&digest);
        }
        if untaken.is_empty() {
            return 0;
        }
        for grammar in wanted {
            let Ok(payload) = decode(grammar) else {
                continue;
            };
            untaken.remove(&CompileKey::of(&payload).digest());
            if untaken.is_empty() {
                return 0;
            }
        }
        // Equal keys share a digest, so a wanted compile is never in `untaken`;
        // a digest collision can only take one out, which keeps it. A compile
        // that landed after the snapshot is not in it either, so it waits for
        // the next sweep.
        let released: VecDeque<Handoff> = {
            let mut inner = self.lock();
            let (release, keep): (VecDeque<Handoff>, VecDeque<Handoff>) =
                std::mem::take(&mut inner.handoffs)
                    .into_iter()
                    .partition(|handoff| untaken.contains(&handoff.digest));
            inner.handoffs = keep;
            release
        };
        // Freed off-lock: each one can be gigabytes of masks.
        released.len()
    }

    /// Every request claiming a parked compile gets a fork of it, so identical
    /// requests that queued while it ran share the one compile rather than each
    /// compiling again in turn. The handoff stays until
    /// [`Self::release_unwanted_handoffs`] finds no request left to claim it.
    fn claim_handoff(&self, inner: &mut Inner, payload: &GrammarPayload) -> Option<MatcherSession> {
        let index = inner.handoff_index(payload)?;
        if let Some(fork) = inner.handoffs[index].session.fork() {
            return Some(fork);
        }
        let Handoff { session, .. } = inner.handoffs.remove(index)?;
        // Other requests sharing this grammar must re-check after it is claimed.
        self.generation.fetch_add(1, Ordering::Release);
        Some(session)
    }

    /// `(hits, misses, compiles)` since construction. `hits` counts sessions
    /// served from a cached template; a miss is what causes a compile, so the
    /// last two are the same number reported twice. Test-only today.
    #[must_use]
    pub fn stats(&self) -> (u64, u64, u64) {
        let stats = self.lock().runtime.cache_stats();
        (stats.hits, stats.misses, stats.misses)
    }

    /// Compiles since construction of a grammar this cache had held as a
    /// template and evicted. Test-only today, like [`Self::stats`].
    #[must_use]
    pub fn recompiles(&self) -> u64 {
        self.lock().recompiles
    }

    /// Compiled templates currently resident.
    #[must_use]
    pub fn positive_len(&self) -> usize {
        self.lock().runtime.cached_templates()
    }

    /// Bytes the resident templates' compiled grammars hold.
    #[must_use]
    pub fn positive_bytes(&self) -> usize {
        self.lock().runtime.cached_template_bytes()
    }

    /// Remembered compile failures currently resident.
    #[must_use]
    pub fn negative_len(&self) -> usize {
        self.lock().runtime.cached_failures()
    }

    /// Host memory held by cached templates and parked oversized compiles, and
    /// the compile backlog, read under one lock. A matcher a request already
    /// holds is not counted: it left the cache when the request claimed it.
    #[must_use]
    pub fn memory(&self) -> GrammarCacheGauges {
        let inner = self.lock();
        GrammarCacheGauges {
            templates: inner.runtime.cached_templates() as u64,
            template_bytes: inner.runtime.cached_template_bytes() as u64,
            handoffs: inner.handoffs.len() as u64,
            handoff_bytes: inner
                .handoffs
                .iter()
                .map(|handoff| handoff.bytes as u64)
                .sum(),
            compiles_in_flight: inner.in_flight.len() as u64,
            compiles_pending: inner.pending.len() as u64,
        }
    }

    /// Compile `grammar` on this thread and store the result, unless it is already
    /// cached or a worker is already compiling it (in which case this waits for
    /// that worker). Admits through the same concurrency cap as the off-thread
    /// path. A deterministic drain for tests and tooling; production compiles go
    /// through [`Self::ensure_compiled`].
    #[must_use]
    pub fn compile_blocking(&self, grammar: &str) -> Readiness {
        let payload = match decode(grammar) {
            Ok(payload) => payload,
            Err(error) => return Readiness::Failed(error),
        };
        let key = CompileKey::of(&payload);
        loop {
            let mut inner = self.lock();
            match inner.readiness(&payload) {
                Readiness::Ready => return Readiness::Ready,
                Readiness::Failed(error) => return Readiness::Failed(error),
                Readiness::Compiling => {
                    // A worker is mid-flight; release the lock and let it finish.
                    if inner.in_flight.contains(&key) {
                        drop(inner);
                        std::thread::yield_now();
                        continue;
                    }
                    match inner.admit_compile() {
                        CompileAdmission::SpawnNow => {
                            // Take the slot, dropping any queued copy so a pool
                            // worker will not compile it again.
                            inner.pending.retain(|queued| queued.key != key);
                            inner.in_flight.insert(key.clone());
                            drop(inner);
                            let outcome = compile_traced(&self.compiler, &payload, grammar.len());
                            self.store_result(&key, &payload, outcome);
                        }
                        // Cap reached: wait for a slot rather than exceed it (pool
                        // workers progress independently, so this cannot deadlock).
                        CompileAdmission::Queued | CompileAdmission::QueueFull => {
                            drop(inner);
                            std::thread::yield_now();
                        }
                    }
                }
            }
        }
    }

    /// A compile that never returns is not covered here; the park bound is.
    fn spawn_compile(&self, key: CompileKey, payload: GrammarPayload, grammar_bytes: usize) {
        let cache = self.clone();
        let claimed = key.clone();
        let spawned = std::thread::Builder::new()
            .name("engine:grammar-compile".into())
            .stack_size(COMPILE_STACK_BYTES)
            // The slot is built on the worker, so a spawn failure leaves nothing
            // to resolve. Built here instead, its `Drop` would remember a compile
            // failure for a grammar nothing ever tried to compile.
            .spawn(move || {
                let slot = CompileSlot::new(cache, key, payload, grammar_bytes);
                let outcome =
                    compile_traced(&slot.cache.compiler, &slot.payload, slot.grammar_bytes);
                slot.resolve(outcome);
            });
        if let Err(err) = spawned {
            tracing::error!(
                target: "engine::grammar",
                error = %err,
                "could not start a grammar compile thread"
            );
            self.release_claim(&claimed);
        }
    }

    /// Give up a claim without recording an outcome: the OS refused a thread,
    /// which says nothing about the grammar, so the next tick retries it. The
    /// claim itself must go, or that grammar is wedged for the process's life.
    fn release_claim(&self, key: &CompileKey) {
        let next = {
            let mut inner = self.lock();
            inner.in_flight.remove(key);
            // Nothing landed, but a caller that skips on an unchanged count would
            // never re-ask, leaving the released grammar to wait out its park
            // bound. Bumped under the lock for the reason `store_result` gives.
            self.generation.fetch_add(1, Ordering::Release);
            inner.take_next_pending()
        };
        if let Some(queued) = next {
            self.spawn_compile(queued.key, queued.payload, queued.grammar_bytes);
        }
    }

    fn store_result(
        &self,
        key: &CompileKey,
        payload: &GrammarPayload,
        outcome: Result<Box<dyn formatspec_engine::Matcher>, GrammarAdmissionError>,
    ) {
        // Off-lock: the tag can run to megabytes, and a compile is seconds anyway.
        let digest = key.digest();
        let (next, wake, churn) = {
            let mut inner = self.lock();
            inner.in_flight.remove(key);
            let mut outcome = outcome;
            let bytes = outcome.as_mut().map_or(0, |matcher| matcher.memory_bytes());
            let oversized = inner.max_bytes != 0 && bytes > inner.max_bytes;
            let before = inner.runtime.cache_stats();
            let session = inner.runtime.insert(payload, outcome);
            let compiled = session.is_ok();
            let after = inner.runtime.cache_stats();
            let resident = compiled && inner.runtime.lookup(payload) == Lookup::Ready;
            let churn = GrammarCacheChurn {
                evicted_for_entries: after.evicted_for_entries - before.evicted_for_entries,
                evicted_for_bytes: after.evicted_for_bytes - before.evicted_for_bytes,
                recompiled: compiled && inner.note_template(digest, resident),
            };
            if oversized && let Ok(session) = session {
                if inner.handoffs.len() == MAX_CONCURRENT_COMPILES {
                    inner.handoffs.pop_front();
                }
                inner.handoffs.push_back(Handoff {
                    key: key.clone(),
                    digest,
                    session,
                    bytes,
                });
            }
            // A backend whose matchers cannot fork caches no template, so a
            // successful compile can still read back `Absent` — re-spawning the
            // compile every tick. Fail closed rather than spin.
            if compiled && inner.readiness(payload) == Readiness::Compiling {
                drop(
                    inner.runtime.insert(
                        payload,
                        Err(GrammarInternalError::CompileFaulted(
                            "backend cannot fork a compiled grammar".to_owned(),
                        )
                        .into()),
                    ),
                );
            }
            // Under the lock, so the answer and the count that describes it
            // are published together. Bumped after the guard drops instead,
            // this compile is briefly readable as `Ready` at an unchanged
            // count, and a caller that trusts the count parks on an answer
            // already sitting there.
            self.generation.fetch_add(1, Ordering::Release);
            let next = inner.take_next_pending();
            (next, inner.on_compile_complete.clone(), churn)
        };
        if churn != GrammarCacheChurn::default() {
            record_grammar_cache_churn(churn);
        }
        if let Some(queued) = next {
            self.spawn_compile(queued.key, queued.payload, queued.grammar_bytes);
        }
        // Wake off-lock: a request parked on this grammar can now proceed or fail.
        if let Some(wake) = wake {
            wake();
        }
    }

    /// The guarded state is plain collections, so a panic that poisoned them
    /// left nothing half-written: serving continues rather than taking the
    /// engine thread down with the compile worker.
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Holds a grammar's `in_flight` slot until its compile resolves: only
/// [`GrammarCache::store_result`] wakes the requests parked on it, so a worker
/// that ends without calling it strands them permanently.
struct CompileSlot {
    cache: GrammarCache,
    key: CompileKey,
    payload: GrammarPayload,
    grammar_bytes: usize,
    resolved: bool,
}

impl CompileSlot {
    fn new(
        cache: GrammarCache,
        key: CompileKey,
        payload: GrammarPayload,
        grammar_bytes: usize,
    ) -> Self {
        Self {
            cache,
            key,
            payload,
            grammar_bytes,
            resolved: false,
        }
    }

    fn resolve(
        mut self,
        outcome: Result<Box<dyn formatspec_engine::Matcher>, GrammarAdmissionError>,
    ) {
        self.resolved = true;
        self.cache.store_result(&self.key, &self.payload, outcome);
    }
}

impl Drop for CompileSlot {
    fn drop(&mut self) {
        if !self.resolved {
            self.cache.store_result(
                &self.key,
                &self.payload,
                Err(GrammarInternalError::CompileFaulted(
                    "grammar compile worker ended without a result".to_owned(),
                )
                .into()),
            );
        }
    }
}

impl Inner {
    fn readiness(&mut self, payload: &GrammarPayload) -> Readiness {
        match self.runtime.lookup(payload) {
            Lookup::Ready => Readiness::Ready,
            Lookup::Absent if self.handoff_index(payload).is_some() => Readiness::Ready,
            Lookup::Absent => Readiness::Compiling,
            Lookup::Failed(error) => Readiness::Failed(error),
        }
    }

    fn handoff_index(&self, payload: &GrammarPayload) -> Option<usize> {
        let GrammarPayload::Xgrammar {
            schema_version,
            tag,
            ..
        } = payload;
        self.handoffs.iter().position(|handoff| {
            handoff.key.schema_version == *schema_version && handoff.key.tag == tag.as_json()
        })
    }

    /// Whether the grammar `digest` names was a template before this compile,
    /// remembering it as one now if `resident`.
    fn note_template(&mut self, digest: u64, resident: bool) -> bool {
        let seen = self.templated.iter().position(|&d| d == digest);
        if let Some(index) = seen {
            self.templated.remove(index);
            self.recompiles += 1;
        }
        if resident {
            if self.templated.len() == TEMPLATE_HISTORY {
                self.templated.pop_front();
            }
            self.templated.push_back(digest);
        }
        seen.is_some()
    }

    /// Whether a compile for `key` is already under way or queued.
    fn is_handled(&self, key: &CompileKey) -> bool {
        self.in_flight.contains(key) || self.pending.iter().any(|queued| &queued.key == key)
    }

    fn admit_compile(&self) -> CompileAdmission {
        if self.in_flight.len() < MAX_CONCURRENT_COMPILES {
            CompileAdmission::SpawnNow
        } else if self.pending.len() < MAX_PENDING {
            CompileAdmission::Queued
        } else {
            CompileAdmission::QueueFull
        }
    }

    /// Promote the oldest queued grammar to in-flight when a slot is free.
    fn take_next_pending(&mut self) -> Option<Queued> {
        if self.in_flight.len() >= MAX_CONCURRENT_COMPILES {
            return None;
        }
        let queued = self.pending.pop_front()?;
        self.in_flight.insert(queued.key.clone());
        Some(queued)
    }
}

/// Read the wire frame a request carries.
fn decode(grammar: &str) -> Result<GrammarPayload, GrammarAdmissionError> {
    GrammarPayload::from_slice(grammar.as_bytes()).map_err(GrammarAdmissionError::from)
}

/// Compile under the span that attributes a constrained request's first-token
/// spike to its grammar compile; the exporter reads the span duration as the
/// compile time. Wrapping here rather than at each caller keeps both the pool
/// worker and the blocking drain inside one span.
fn compile_traced(
    compiler: &GrammarCompiler,
    payload: &GrammarPayload,
    grammar_bytes: usize,
) -> Result<Box<dyn formatspec_engine::Matcher>, GrammarAdmissionError> {
    let _span = tracing::info_span!(
        target: "engine::grammar",
        "max.grammar.compile",
        grammar_bytes,
    )
    .entered();
    compiler.compile(payload)
}

#[cfg(test)]
mod tests {
    use std::{
        sync::Condvar,
        time::{Duration, Instant},
    };

    use formatspec_engine::{
        ProtocolError, StructuralTag, TokenSeqBackend, VocabSize, XGRAMMAR_SCHEMA_VERSION,
        token_seq_spec,
    };

    use super::*;

    const VOCAB: VocabSize = VocabSize(16);

    fn cache(capacity: usize) -> GrammarCache {
        GrammarCache::new(Arc::new(TokenSeqBackend::new(VOCAB)), capacity)
    }

    /// The wire frame for a grammar accepting `tokens`, as a request carries it.
    fn frame(tokens: &[u32]) -> String {
        serde_json::to_string(&token_seq_spec(tokens)).expect("serializes")
    }

    fn wait_for_wakes(wakes: &Arc<(Mutex<usize>, Condvar)>, expected: usize) {
        let deadline = Instant::now() + Duration::from_secs(30);
        let (count, changed) = &**wakes;
        let mut count = count.lock().expect("counter is never poisoned");
        while *count < expected {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(!remaining.is_zero(), "expected {expected} compile wakes");
            let (next, timeout) = changed
                .wait_timeout(count, remaining)
                .expect("counter is never poisoned");
            count = next;
            assert!(
                !timeout.timed_out() || *count >= expected,
                "expected {expected} compile wakes, got {}",
                *count
            );
        }
    }

    fn unique_frames(count: usize) -> Vec<String> {
        (0..count)
            .map(|index| {
                let mut value = u32::try_from(index).expect("index fits") + 1;
                let mut tokens = Vec::new();
                while value != 0 {
                    tokens.push((value - 1) % 15 + 1);
                    value = (value - 1) / 15;
                }
                frame(&tokens)
            })
            .collect()
    }

    fn matcher_size(payload: &GrammarPayload) -> usize {
        let GrammarPayload::Xgrammar { tag, .. } = payload;
        tag.as_json().len()
    }

    struct SizedBackend(TokenSeqBackend);

    struct SizedMatcher(Box<dyn formatspec_engine::Matcher>, usize);

    impl GrammarBackend for SizedBackend {
        fn compile(
            &self,
            payload: &GrammarPayload,
        ) -> Result<Box<dyn formatspec_engine::Matcher>, formatspec_engine::GrammarError> {
            Ok(Box::new(SizedMatcher(
                self.0.compile(payload)?,
                matcher_size(payload),
            )))
        }

        fn allocate_mask(&self) -> formatspec_engine::TokenMask {
            self.0.allocate_mask()
        }
    }

    impl formatspec_engine::Matcher for SizedMatcher {
        fn fill_mask(
            &mut self,
            mask: &mut formatspec_engine::TokenMask,
        ) -> formatspec_engine::MatcherStatus {
            self.0.fill_mask(mask)
        }

        fn accept_token(
            &mut self,
            token: formatspec_engine::TokenId,
        ) -> Result<formatspec_engine::Accepted, formatspec_engine::GrammarError> {
            self.0.accept_token(token)
        }

        fn rollback(
            &mut self,
            n: usize,
        ) -> Result<formatspec_engine::MatcherStatus, formatspec_engine::GrammarError> {
            self.0.rollback(n)
        }

        fn accepted_prefix_len(&mut self, tokens: &[formatspec_engine::TokenId]) -> usize {
            self.0.accepted_prefix_len(tokens)
        }

        fn fork(&mut self) -> Option<Box<dyn formatspec_engine::Matcher>> {
            Some(Box::new(Self(self.0.fork()?, self.1)))
        }

        fn memory_bytes(&mut self) -> usize {
            self.1
        }
    }

    /// A backend that parks inside `compile` until released. The grammars here
    /// compile in microseconds, so a test that just called `ensure_compiled`
    /// and looked would be racing the worker for the in-flight window rather
    /// than observing it; holding the compile makes that window a state the
    /// test controls.
    struct HeldBackend {
        inner: TokenSeqBackend,
        released: Mutex<bool>,
        proceed: Condvar,
        started: Mutex<usize>,
        started_changed: Condvar,
    }

    impl HeldBackend {
        fn new(inner: TokenSeqBackend) -> Self {
            Self {
                inner,
                released: Mutex::new(false),
                proceed: Condvar::new(),
                started: Mutex::new(0),
                started_changed: Condvar::new(),
            }
        }

        /// Let every held compile — and every later one — run.
        fn release(&self) {
            *self.released.lock().expect("gate is never poisoned") = true;
            self.proceed.notify_all();
        }

        fn wait_for_started(&self, expected: usize) {
            let deadline = Instant::now() + Duration::from_secs(30);
            let mut started = self.started.lock().expect("counter is never poisoned");
            while *started < expected {
                let remaining = deadline.saturating_duration_since(Instant::now());
                assert!(!remaining.is_zero(), "expected {expected} compile workers");
                let (next, timeout) = self
                    .started_changed
                    .wait_timeout(started, remaining)
                    .expect("counter is never poisoned");
                started = next;
                assert!(
                    !timeout.timed_out() || *started >= expected,
                    "expected {expected} compile workers, got {}",
                    *started
                );
            }
        }
    }

    impl GrammarBackend for HeldBackend {
        fn compile(
            &self,
            payload: &GrammarPayload,
        ) -> Result<Box<dyn formatspec_engine::Matcher>, formatspec_engine::GrammarError> {
            *self.started.lock().expect("counter is never poisoned") += 1;
            self.started_changed.notify_all();
            let mut released = self.released.lock().expect("gate is never poisoned");
            while !*released {
                released = self.proceed.wait(released).expect("gate is never poisoned");
            }
            // Released before compiling: the gate orders the compile, it does
            // not serialize the backend.
            drop(released);
            self.inner.compile(payload)
        }

        fn allocate_mask(&self) -> formatspec_engine::TokenMask {
            self.inner.allocate_mask()
        }
    }

    #[test]
    fn a_miss_compiles_off_thread_and_the_wake_fires() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let backend = Arc::new(HeldBackend::new(TokenSeqBackend::new(VOCAB)));
        let compiles: Arc<dyn GrammarBackend> = backend.clone();
        let cache = GrammarCache::new(compiles, 4);
        let calls = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&calls);
        cache.set_compile_wake(Arc::new(move || {
            counted.fetch_add(1, Ordering::Release);
        }));
        let grammar = frame(&[1, 2]);

        // The compile is parked in the backend, so the miss cannot have landed.
        assert_eq!(cache.ensure_compiled(&grammar), Readiness::Compiling);
        assert!(
            cache.session(&grammar).is_none(),
            "nothing is cached until the compile lands"
        );

        backend.release();
        // The worker owns the compile, so wait for the wake rather than assume it.
        while calls.load(Ordering::Acquire) == 0 {
            std::thread::yield_now();
        }
        assert_eq!(cache.ensure_compiled(&grammar), Readiness::Ready);
        assert!(cache.session(&grammar).is_some());
        assert_eq!(cache.positive_len(), 1);
    }

    #[test]
    fn a_byte_budget_handoff_preserves_a_reusable_template() {
        let small = frame(&[1]);
        let large = frame(&[2, 3, 4]);
        let small_payload = decode(&small).expect("small frame decodes");
        let large_payload = decode(&large).expect("large frame decodes");
        let budget = matcher_size(&small_payload);
        assert!(matcher_size(&large_payload) > budget);

        let cache = GrammarCache::with_limits(
            Arc::new(SizedBackend(TokenSeqBackend::new(VOCAB))),
            2,
            budget,
        );
        assert_eq!(cache.compile_blocking(&small), Readiness::Ready);
        assert_eq!(cache.positive_bytes(), budget);

        assert_eq!(cache.compile_blocking(&large), Readiness::Ready);
        assert_eq!(cache.positive_len(), 1);
        assert_eq!(cache.positive_bytes(), budget);
        assert!(
            cache.session(&large).is_some(),
            "the first caller claims handoff"
        );
        assert!(
            cache.session(&large).is_some(),
            "a second waiter forks the same compile"
        );
        assert_eq!(cache.release_unwanted_handoffs([]), 1);
        assert!(matches!(cache.lookup(&large), Readiness::Compiling));

        assert_eq!(cache.compile_blocking(&large), Readiness::Ready);
        assert!(
            cache.session(&small).is_some(),
            "the resident template survives"
        );
        assert_eq!(cache.positive_len(), 1);
        assert_eq!(cache.positive_bytes(), budget);
    }

    #[test]
    fn a_full_compile_queue_wakes_waiters_and_retries_the_parked_miss() {
        let backend = Arc::new(HeldBackend::new(TokenSeqBackend::new(VOCAB)));
        let compiles: Arc<dyn GrammarBackend> = backend.clone();
        let cache = GrammarCache::new(compiles, MAX_CONCURRENT_COMPILES + MAX_PENDING + 1);
        let wakes = Arc::new((Mutex::new(0), Condvar::new()));
        let wake_counter = Arc::clone(&wakes);
        cache.set_compile_wake(Arc::new(move || {
            let (count, changed) = &*wake_counter;
            *count.lock().expect("counter is never poisoned") += 1;
            changed.notify_all();
        }));

        let frames = unique_frames(MAX_CONCURRENT_COMPILES + MAX_PENDING + 1);
        for grammar in &frames[..MAX_CONCURRENT_COMPILES] {
            assert_eq!(cache.ensure_compiled(grammar), Readiness::Compiling);
        }
        backend.wait_for_started(MAX_CONCURRENT_COMPILES);

        for grammar in &frames[MAX_CONCURRENT_COMPILES..MAX_CONCURRENT_COMPILES + MAX_PENDING] {
            assert_eq!(cache.ensure_compiled(grammar), Readiness::Compiling);
        }
        let overflow = frames.last().expect("one overflow grammar");
        assert_eq!(cache.ensure_compiled(overflow), Readiness::Compiling);
        {
            let inner = cache.lock();
            assert_eq!(inner.in_flight.len(), MAX_CONCURRENT_COMPILES);
            assert_eq!(inner.pending.len(), MAX_PENDING);
        }

        backend.release();
        let queued_total = MAX_CONCURRENT_COMPILES + MAX_PENDING;
        backend.wait_for_started(queued_total);
        wait_for_wakes(&wakes, queued_total);
        for grammar in &frames[..queued_total] {
            assert_eq!(cache.lookup(grammar), Readiness::Ready);
        }
        assert_eq!(cache.lookup(overflow), Readiness::Compiling);

        assert_eq!(cache.ensure_compiled(overflow), Readiness::Compiling);
        backend.wait_for_started(queued_total + 1);
        wait_for_wakes(&wakes, queued_total + 1);
        assert_eq!(cache.ensure_compiled(overflow), Readiness::Ready);
        assert_eq!(
            cache.stats().1,
            u64::try_from(queued_total + 1).expect("fits")
        );
    }

    #[test]
    fn a_worker_that_ends_without_a_result_returns_its_slot() {
        let cache = cache(4);

        // Claim every slot the way `ensure_compiled` does, then lose every worker.
        let grammars: Vec<String> = (0..MAX_CONCURRENT_COMPILES)
            .map(|i| frame(&[u32::try_from(i).expect("fits") + 1]))
            .collect();
        for grammar in &grammars {
            let payload = decode(grammar).expect("the frame decodes");
            let key = CompileKey::of(&payload);
            cache.lock().in_flight.insert(key.clone());
            drop(CompileSlot::new(cache.clone(), key, payload, grammar.len()));
        }

        for grammar in &grammars {
            assert!(
                matches!(cache.lookup(grammar), Readiness::Failed(_)),
                "a request parked on this grammar would never be woken"
            );
        }
        assert!(cache.lock().in_flight.is_empty(), "slots were not returned");

        assert_eq!(cache.compile_blocking(&frame(&[9])), Readiness::Ready);
    }

    /// The generation is what lets a parked request skip re-reading its frame, so
    /// it must move only when an answer could have changed.
    #[test]
    fn the_generation_moves_only_when_a_compile_lands() {
        // Held, so the in-flight window is a state this test controls rather
        // than one it races: these grammars compile in microseconds.
        let backend = Arc::new(HeldBackend::new(TokenSeqBackend::new(VOCAB)));
        let held: Arc<dyn GrammarBackend> = backend.clone();
        let cache = GrammarCache::new(held, 4);
        let grammar = frame(&[1, 2]);
        let start = cache.generation();

        assert_eq!(cache.ensure_compiled(&grammar), Readiness::Compiling);
        assert_eq!(
            cache.generation(),
            start,
            "starting a compile decides nothing"
        );

        backend.release();
        assert_eq!(cache.compile_blocking(&grammar), Readiness::Ready);
        let landed = cache.generation();
        assert!(landed > start, "a landed compile changes an answer");

        assert_eq!(cache.ensure_compiled(&grammar), Readiness::Ready);
        assert_eq!(
            cache.generation(),
            landed,
            "a cache hit decides nothing new"
        );
    }

    #[test]
    fn compiling_an_evicted_template_again_counts_as_a_recompile() {
        let cache = cache(1);
        let (a, b) = (frame(&[1]), frame(&[2]));
        assert_eq!(cache.compile_blocking(&a), Readiness::Ready);
        assert_eq!(cache.compile_blocking(&b), Readiness::Ready);
        assert_eq!(cache.recompiles(), 0, "a first compile is not a recompile");

        assert_eq!(cache.lookup(&a), Readiness::Compiling, "b evicted a");
        assert_eq!(cache.compile_blocking(&a), Readiness::Ready);
        assert_eq!(cache.recompiles(), 1);
        assert_eq!(cache.compile_blocking(&b), Readiness::Ready);
        assert_eq!(cache.recompiles(), 2, "a evicted b in turn");
    }

    #[test]
    fn a_repeat_grammar_is_not_recompiled() {
        let cache = cache(4);
        let grammar = frame(&[1]);
        assert_eq!(cache.compile_blocking(&grammar), Readiness::Ready);
        assert_eq!(cache.compile_blocking(&grammar), Readiness::Ready);
        let (hits, misses, _) = cache.stats();
        assert_eq!((hits, misses), (0, 1), "one compile, no session taken yet");
        assert!(cache.session(&grammar).is_some());
        assert_eq!(cache.stats().0, 1);
    }

    #[test]
    fn the_cache_stays_within_capacity() {
        let cache = cache(2);
        for token in 1..=3 {
            assert_eq!(cache.compile_blocking(&frame(&[token])), Readiness::Ready);
        }
        assert_eq!(cache.positive_len(), 2);
    }

    #[test]
    fn a_grammar_the_backend_refuses_is_remembered_with_its_class() {
        let cache = cache(4);
        // A form the reference backend does not implement. The class matters: this
        // routes as a deployment error, where a schema the compiler rejects would
        // route to the client.
        let document = serde_json::json!({
            "type": "structural_tag",
            "format": {"type": "json_schema", "json_schema": {"type": "object"}},
        });
        let grammar = serde_json::to_string(&GrammarPayload::Xgrammar {
            schema_version: XGRAMMAR_SCHEMA_VERSION,
            tag: StructuralTag::from_value(&document),
            gate: Gate::default(),
        })
        .expect("serializes");

        assert!(matches!(
            cache.compile_blocking(&grammar),
            Readiness::Failed(GrammarAdmissionError::Protocol(
                ProtocolError::UnsupportedForm { .. }
            ))
        ));
        // Remembered, so a later tick fails without compiling again.
        assert!(matches!(cache.lookup(&grammar), Readiness::Failed(_)));
        assert_eq!(cache.negative_len(), 1);
    }

    /// A backend whose matchers refuse to fork. `GrammarRuntime` caches no
    /// template for one, so every lookup stays `Absent` however many times the
    /// grammar compiles.
    struct ForklessBackend(TokenSeqBackend);

    struct ForklessMatcher(Box<dyn formatspec_engine::Matcher>);

    impl GrammarBackend for ForklessBackend {
        fn compile(
            &self,
            payload: &GrammarPayload,
        ) -> Result<Box<dyn formatspec_engine::Matcher>, formatspec_engine::GrammarError> {
            Ok(Box::new(ForklessMatcher(self.0.compile(payload)?)))
        }

        fn allocate_mask(&self) -> formatspec_engine::TokenMask {
            self.0.allocate_mask()
        }
    }

    impl formatspec_engine::Matcher for ForklessMatcher {
        fn fill_mask(
            &mut self,
            mask: &mut formatspec_engine::TokenMask,
        ) -> formatspec_engine::MatcherStatus {
            self.0.fill_mask(mask)
        }

        fn accept_token(
            &mut self,
            token: formatspec_engine::TokenId,
        ) -> Result<formatspec_engine::Accepted, formatspec_engine::GrammarError> {
            self.0.accept_token(token)
        }

        fn rollback(
            &mut self,
            n: usize,
        ) -> Result<formatspec_engine::MatcherStatus, formatspec_engine::GrammarError> {
            self.0.rollback(n)
        }

        fn accepted_prefix_len(&mut self, tokens: &[formatspec_engine::TokenId]) -> usize {
            self.0.accepted_prefix_len(tokens)
        }
    }

    #[test]
    fn a_backend_that_cannot_fork_fails_the_grammar_rather_than_spinning() {
        // Nothing here is timed out: the assertion is that the call returns at
        // all. A cache that trusted the compile would loop forever, because the
        // runtime it stored into reports the grammar as still absent.
        let cache = GrammarCache::new(Arc::new(ForklessBackend(TokenSeqBackend::new(VOCAB))), 4);
        let grammar = frame(&[1, 2]);

        assert!(matches!(
            cache.compile_blocking(&grammar),
            Readiness::Failed(GrammarAdmissionError::Internal(
                GrammarInternalError::CompileFaulted(_)
            ))
        ));
        assert_eq!(cache.positive_len(), 0, "no template could be cached");
        // Remembered, so `ensure_compiled` stops re-spawning the compile.
        assert!(matches!(cache.lookup(&grammar), Readiness::Failed(_)));
    }

    /// Two frames carrying one grammar under different gates.
    fn one_grammar_two_gates() -> (String, String) {
        let payload = decode(&frame(&[1, 2])).expect("the frame decodes");
        let GrammarPayload::Xgrammar {
            schema_version,
            tag,
            ..
        } = payload;
        let gated = |suspend_until: u32| {
            serde_json::to_string(&GrammarPayload::Xgrammar {
                schema_version,
                tag: tag.clone(),
                gate: Gate {
                    suspend_until: vec![formatspec_engine::TokenId(suspend_until)],
                    trigger: Vec::new(),
                },
            })
            .expect("serializes")
        };
        (gated(3), gated(4))
    }

    #[test]
    fn two_gates_over_one_grammar_share_its_compile() {
        let cache = cache(4);
        let (first, second) = one_grammar_two_gates();

        // Claim the first frame's slot the way `ensure_compiled` does, and fill
        // the rest of the pool, so the second frame arrives with the first's
        // compile in flight and no slot left to spawn its own.
        let key = |grammar: &str| CompileKey::of(&decode(grammar).expect("the frame decodes"));
        let mut inner = cache.lock();
        inner.in_flight.insert(key(&first));
        for token in 1..u32::try_from(MAX_CONCURRENT_COMPILES).expect("fits") {
            inner.in_flight.insert(key(&frame(&[token])));
        }
        drop(inner);

        assert_eq!(cache.ensure_compiled(&second), Readiness::Compiling);
        assert!(
            cache.lock().pending.is_empty(),
            "the gate is not part of what gets compiled, so the second frame must \
             park on the first frame's compile rather than queue one of its own"
        );
    }

    #[test]
    fn two_gates_over_one_grammar_share_its_template() {
        let cache = cache(4);
        let (first, second) = one_grammar_two_gates();

        assert_eq!(cache.compile_blocking(&first), Readiness::Ready);
        assert_eq!(cache.compile_blocking(&second), Readiness::Ready);
        assert_eq!(cache.stats().1, 1, "the second gate reused the compile");
        assert_eq!(cache.positive_len(), 1);

        // Same template, but each session gates on the token its own frame named.
        let (_, first_gate) = cache.session(&first).expect("a session for the first");
        let (_, second_gate) = cache.session(&second).expect("a session for the second");
        assert_ne!(first_gate, second_gate);
    }

    #[test]
    fn a_frame_that_is_not_a_grammar_payload_is_a_protocol_failure() {
        let cache = cache(4);
        assert!(matches!(
            cache.ensure_compiled("not a wire frame"),
            Readiness::Failed(GrammarAdmissionError::Protocol(_))
        ));
        assert_eq!(cache.negative_len(), 0, "an unreadable frame is not cached");
    }
}
