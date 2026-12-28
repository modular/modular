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

//! The host-neutral serving runtime: a template cache and a per-request session.
//!
//! Compiling is the expensive step, so a repeated payload forks a cached template
//! ([`Matcher::fork`]) instead of compiling again, and a payload that failed to
//! compile fails again without paying for the compile.
//!
//! [`admit`](GrammarRuntime::admit) compiles inline. A host that cannot stall its
//! scheduling path for a compile drives the three steps itself —
//! [`lookup`](GrammarRuntime::lookup), [`GrammarCompiler::compile`],
//! [`insert`](GrammarRuntime::insert) — and only the first and last need the
//! runtime. Nothing here locks: a host that shares a [`GrammarRuntime`] across
//! requests wraps it, and holds that lock for bookkeeping only.

use std::{
    num::NonZeroUsize,
    sync::Arc,
    time::{Duration, Instant},
};

use formatspec_wire::{GrammarPayload, TokenId, VocabSize};

use crate::{
    admission::{GrammarAdmissionError, check_schema_version, classify},
    backend::{Accepted, GrammarBackend, Matcher},
    error::GrammarError,
    mask::TokenMask,
    wire_decode::validate_gate,
};

/// Compiled templates held before the least recently used is evicted.
pub const TEMPLATE_CACHE_CAPACITY: usize = 32;

/// How long a recorded compile failure fails fast before a retry is allowed.
///
/// A grammar that cannot compile keeps failing for free; a backend fault that was
/// transient gets another chance once the window passes.
pub const FAILURE_TTL: Duration = Duration::from_secs(60);

/// A payload's cache identity: the schema version and the canonical tag bytes.
///
/// The derived stop set is deliberately absent. A runtime holds one backend for its
/// lifetime, so stop classification is a function of these bytes alone; carrying the
/// stops would cost a tag scan per lookup to add nothing.
struct PayloadKey {
    schema_version: u16,
    bytes: String,
}

impl PayloadKey {
    fn of(payload: &GrammarPayload) -> Self {
        let (schema_version, bytes) = key_parts(payload);
        Self {
            schema_version,
            bytes: bytes.to_string(),
        }
    }

    fn matches(&self, schema_version: u16, bytes: &str) -> bool {
        self.schema_version == schema_version && self.bytes == bytes
    }
}

/// A payload's key parts, borrowed: a lookup costs no copy of a tag that can run
/// to megabytes.
fn key_parts(payload: &GrammarPayload) -> (u16, &str) {
    let GrammarPayload::Xgrammar {
        schema_version,
        tag,
        ..
    } = payload;
    (*schema_version, tag.as_json())
}

fn validate_payload(
    payload: &GrammarPayload,
    vocab_size: VocabSize,
) -> Result<(), GrammarAdmissionError> {
    check_schema_version(payload)?;
    validate_gate(payload.gate(), vocab_size).map_err(classify)
}

/// A cached template and the bytes its compiled grammar holds.
struct Template {
    key: PayloadKey,
    matcher: Box<dyn Matcher>,
    bytes: usize,
}

/// A compile failure and when it was recorded.
struct Failure {
    key: PayloadKey,
    error: GrammarAdmissionError,
    at: Instant,
}

/// What the runtime knows about a payload before anything is compiled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Lookup {
    /// A template is resident, so [`GrammarRuntime::cached_session`] forks it.
    Ready,
    /// Nothing is known: this payload has to be compiled.
    Absent,
    /// A compile failed within the last [`FAILURE_TTL`]. The class is the route,
    /// exactly as if the compile had just failed.
    Failed(GrammarAdmissionError),
}

/// Compiles payloads without borrowing the runtime.
///
/// This is what keeps a compile off a host's scheduling path. Sharing the runtime
/// itself would not: every other entry point needs `&mut`, so a compile that held
/// the runtime would hold the host's lock for its whole duration.
#[derive(Clone)]
pub struct GrammarCompiler {
    backend: Arc<dyn GrammarBackend>,
    vocab_size: VocabSize,
}

impl GrammarCompiler {
    /// Compile `payload`, classified into the class a host routes on.
    ///
    /// # Errors
    ///
    /// A [`GrammarAdmissionError`]: a version this engine does not implement, or
    /// whatever the backend reports.
    pub fn compile(
        &self,
        payload: &GrammarPayload,
    ) -> Result<Box<dyn Matcher>, GrammarAdmissionError> {
        validate_payload(payload, self.vocab_size)?;
        self.backend.compile(payload).map_err(classify)
    }
}

/// Template-cache hit, miss and eviction counts, for a host's cache metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    pub hits: u64,
    /// Compiles recorded through [`GrammarRuntime::insert`], counting both
    /// outcomes. A host may poll [`GrammarRuntime::lookup`] for the same payload
    /// on every tick while a compile runs, so a miss is counted where a compile
    /// happens, not where one is discovered to be needed.
    pub misses: u64,
    /// Templates evicted because the cache held its entry capacity.
    pub evicted_for_entries: u64,
    /// Templates evicted to fit the byte budget, with entries to spare.
    pub evicted_for_bytes: u64,
}

/// A backend plus bounded caches of compiled templates and compile failures.
///
/// A template is a matcher parked at its start state and never advanced; each
/// request forks its own. A backend that cannot fork caches nothing: sharing an
/// unforkable matcher would share mutable grammar state.
///
/// Templates are bounded by count and, optionally, by the bytes their compiled
/// grammars hold ([`Matcher::memory_bytes`]). Entries cost anywhere from a few KB
/// to hundreds of MB, so a count alone does not bound memory.
pub struct GrammarRuntime {
    backend: Arc<dyn GrammarBackend>,
    vocab_size: VocabSize,
    /// Most recently used first. A linear scan beats the bookkeeping a
    /// hash-plus-list LRU needs at the sizes this runs at — 128 in the engine
    /// (`scheduler.rs`), and a hit is one `PayloadKey` compare per entry.
    /// TODO(serving-sdk): past ~1k entries the scan is the wrong shape; move to
    /// a hash plus intrusive list if a host ever configures a cache that large.
    templates: Vec<Template>,
    /// Sum of the resident templates' `bytes`.
    template_bytes: usize,
    /// Evict until `template_bytes` fits; `None` bounds by count alone.
    byte_budget: Option<NonZeroUsize>,
    /// Most recently recorded first, so the tail is the oldest to evict.
    failures: Vec<Failure>,
    /// The eviction bound, applied to each cache. Not `Vec::capacity`, which
    /// `with_capacity` may over-allocate past the bound a host asked for.
    capacity: usize,
    stats: CacheStats,
}

impl GrammarRuntime {
    #[must_use]
    pub fn new(backend: Arc<dyn GrammarBackend>) -> Self {
        Self::with_capacity(
            backend,
            NonZeroUsize::new(TEMPLATE_CACHE_CAPACITY).expect("capacity is non-zero"),
        )
    }

    #[must_use]
    pub fn with_capacity(backend: Arc<dyn GrammarBackend>, capacity: NonZeroUsize) -> Self {
        Self::with_limits(backend, capacity, None)
    }

    /// A runtime that also evicts templates until their compiled grammars fit in
    /// `byte_budget`. A template larger than the whole budget is not cached: its
    /// request runs on its own copy, and a repeat compiles again.
    #[must_use]
    pub fn with_limits(
        backend: Arc<dyn GrammarBackend>,
        capacity: NonZeroUsize,
        byte_budget: Option<NonZeroUsize>,
    ) -> Self {
        let vocab_size = backend.allocate_mask().vocab_size();
        Self {
            backend,
            vocab_size,
            templates: Vec::with_capacity(capacity.get()),
            template_bytes: 0,
            byte_budget,
            failures: Vec::new(),
            capacity: capacity.get(),
            stats: CacheStats::default(),
        }
    }

    /// A handle that compiles this runtime's payloads without borrowing it.
    #[must_use]
    pub fn compiler(&self) -> GrammarCompiler {
        GrammarCompiler {
            backend: Arc::clone(&self.backend),
            vocab_size: self.vocab_size,
        }
    }

    /// What is known about `payload`, compiling nothing.
    ///
    /// Takes `&mut self` because it expires failures older than [`FAILURE_TTL`].
    pub fn lookup(&mut self, payload: &GrammarPayload) -> Lookup {
        if let Err(error) = validate_payload(payload, self.vocab_size) {
            return Lookup::Failed(error);
        }
        let (schema_version, bytes) = key_parts(payload);
        if self.template_index(schema_version, bytes).is_some() {
            return Lookup::Ready;
        }
        self.failures
            .retain(|failure| failure.at.elapsed() < FAILURE_TTL);
        match self
            .failures
            .iter()
            .find(|failure| failure.key.matches(schema_version, bytes))
        {
            Some(failure) => Lookup::Failed(failure.error.clone()),
            None => Lookup::Absent,
        }
    }

    /// A session forked from the resident template for `payload`, or `None` when
    /// none is resident or the backend cannot fork. Marks the template most
    /// recently used.
    ///
    /// No version check: only a payload that passed one can be resident, so a
    /// payload from another version matches no key.
    pub fn cached_session(&mut self, payload: &GrammarPayload) -> Option<MatcherSession> {
        let (schema_version, bytes) = key_parts(payload);
        let index = self.template_index(schema_version, bytes)?;
        // Fork before reordering: a failed fork must leave the order alone.
        let matcher = self.templates[index].matcher.fork()?;
        let entry = self.templates.remove(index);
        self.templates.insert(0, entry);
        self.stats.hits += 1;
        Some(self.start(matcher))
    }

    /// Record a [`GrammarCompiler::compile`] outcome and start the session it
    /// serves.
    ///
    /// A success caches the template when the backend forks and the template fits
    /// the byte budget; a failure is held for [`FAILURE_TTL`]. The session is the
    /// compiling caller's to keep or drop. An off-thread host can drop it when a
    /// template is resident and serve waiting requests through
    /// [`cached_session`](Self::cached_session); otherwise it must hand the
    /// returned session to a waiting request.
    ///
    /// # Errors
    ///
    /// The failure that was passed in.
    pub fn insert(
        &mut self,
        payload: &GrammarPayload,
        outcome: Result<Box<dyn Matcher>, GrammarAdmissionError>,
    ) -> Result<MatcherSession, GrammarAdmissionError> {
        self.stats.misses += 1;
        let compiled = match outcome {
            Ok(compiled) => compiled,
            Err(error) => {
                self.record_failure(payload, error.clone());
                return Err(error);
            }
        };
        self.forget_failure(payload);
        let mut compiled = compiled;
        match compiled.fork() {
            Some(matcher) => {
                self.store_template(payload, compiled);
                Ok(self.start(matcher))
            }
            None => Ok(self.start(compiled)),
        }
    }

    #[must_use]
    pub fn cache_stats(&self) -> CacheStats {
        self.stats
    }

    /// Templates currently held, for a host gauge.
    #[must_use]
    pub fn cached_templates(&self) -> usize {
        self.templates.len()
    }

    /// Bytes the resident templates' compiled grammars hold, for a host gauge.
    #[must_use]
    pub fn cached_template_bytes(&self) -> usize {
        self.template_bytes
    }

    /// Compile failures currently held, for a host gauge.
    #[must_use]
    pub fn cached_failures(&self) -> usize {
        self.failures.len()
    }

    fn template_index(&self, schema_version: u16, bytes: &str) -> Option<usize> {
        self.templates
            .iter()
            .position(|template| template.key.matches(schema_version, bytes))
    }

    /// Cache `compiled` as the template for `payload`, replacing any entry already
    /// there: two hosts compiling the same payload concurrently both insert. Evicts
    /// the least recently used until both the count and the byte budget hold.
    fn store_template(&mut self, payload: &GrammarPayload, mut compiled: Box<dyn Matcher>) {
        let size = compiled.memory_bytes();
        let (schema_version, bytes) = key_parts(payload);
        if let Some(index) = self.template_index(schema_version, bytes) {
            let replaced = self.templates.remove(index);
            self.template_bytes -= replaced.bytes;
        }
        if self.byte_budget.is_some_and(|budget| size > budget.get()) {
            return;
        }
        loop {
            let full = self.templates.len() >= self.capacity;
            if !full && !self.over_budget(size) {
                break;
            }
            let Some(evicted) = self.templates.pop() else {
                break;
            };
            self.template_bytes -= evicted.bytes;
            if full {
                self.stats.evicted_for_entries += 1;
            } else {
                self.stats.evicted_for_bytes += 1;
            }
        }
        self.template_bytes += size;
        self.templates.insert(
            0,
            Template {
                key: PayloadKey::of(payload),
                matcher: compiled,
                bytes: size,
            },
        );
    }

    fn over_budget(&self, incoming: usize) -> bool {
        self.byte_budget
            .is_some_and(|budget| self.template_bytes + incoming > budget.get())
    }

    /// Drop any failure recorded for `payload`, so a success clears it and a fresh
    /// record replaces rather than shadows it.
    fn forget_failure(&mut self, payload: &GrammarPayload) {
        let (schema_version, bytes) = key_parts(payload);
        self.failures
            .retain(|failure| !failure.key.matches(schema_version, bytes));
    }

    fn record_failure(&mut self, payload: &GrammarPayload, error: GrammarAdmissionError) {
        self.forget_failure(payload);
        self.failures.insert(
            0,
            Failure {
                key: PayloadKey::of(payload),
                error,
                at: Instant::now(),
            },
        );
        self.failures.truncate(self.capacity);
    }

    fn start(&self, matcher: Box<dyn Matcher>) -> MatcherSession {
        MatcherSession {
            matcher,
            consumed_tokens: 0,
            mask: self.backend.allocate_mask(),
            error: None,
        }
    }
}

/// One request's matcher, its reusable fill scratch, and its first error.
pub struct MatcherSession {
    matcher: Box<dyn Matcher>,
    consumed_tokens: usize,
    /// Allocated once and refilled in place each step.
    mask: TokenMask,
    error: Option<GrammarError>,
}

impl MatcherSession {
    /// Fill the mask for the next token, returning whether the grammar has
    /// terminated.
    ///
    /// A fill failure cannot surface in the return, so it lands in [`Self::error`].
    pub fn fill(&mut self) -> bool {
        let outcome = self.matcher.fill_mask(&mut self.mask);
        let error = self.matcher.take_fill_error();
        self.record(error);
        outcome.terminated
    }

    /// The mask from the last [`Self::fill`], ready for
    /// [`apply_mask_inplace_f32`](crate::apply_mask_inplace_f32).
    #[must_use]
    pub fn mask(&self) -> &TokenMask {
        &self.mask
    }

    #[must_use]
    pub fn vocab_size(&self) -> VocabSize {
        self.mask.vocab_size()
    }

    /// Query whether the root document is complete without consuming a stop
    /// token. Backends that cannot answer report `false`; query faults propagate.
    pub fn is_complete_without_stop_token(&mut self) -> Result<bool, GrammarError> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        match self.matcher.is_complete_without_stop_token() {
            Ok(completed) => Ok(completed),
            Err(error) => {
                self.record(Some(error.clone()));
                Err(error)
            }
        }
    }

    /// Advance by as many of `tokens` as the grammar accepts, returning how many
    /// were committed. Unlike [`Matcher::accepted_prefix_len`], the accepted prefix
    /// stays committed.
    pub fn try_consume_tokens(&mut self, tokens: &[TokenId]) -> usize {
        for (consumed, &token) in tokens.iter().enumerate() {
            match self.matcher.accept_token(token) {
                Ok(Accepted::Advanced(_)) => self.consumed_tokens += 1,
                // The grammar declining a token is the outcome this method
                // reports, so it stops without marking the session failed.
                Ok(Accepted::Refused) => return consumed,
                Err(error) => {
                    self.record(Some(error));
                    return consumed;
                }
            }
        }
        tokens.len()
    }

    /// Approximate host bytes of the compiled grammar behind this session, shared
    /// with every fork of it; see [`Matcher::memory_bytes`].
    #[must_use]
    pub fn memory_bytes(&mut self) -> usize {
        self.matcher.memory_bytes()
    }

    /// An independent session at this state, or `None` when the backend cannot fork.
    #[must_use]
    pub fn fork(&mut self) -> Option<MatcherSession> {
        Some(MatcherSession {
            matcher: self.matcher.fork()?,
            consumed_tokens: self.consumed_tokens,
            mask: TokenMask::new_disallow_all(self.mask.vocab_size()),
            error: None,
        })
    }

    /// Number of accepted tokens currently committed to this session.
    #[must_use]
    pub fn consumed_tokens(&self) -> usize {
        self.consumed_tokens
    }

    /// Whether this session can undo a speculative walk without a fork.
    #[must_use]
    pub fn supports_rollback(&self) -> bool {
        self.matcher.supports_rollback()
    }

    /// Run a speculative walk and restore its accepted tokens and mask scratch.
    ///
    /// # Errors
    ///
    /// Returns an error if rollback is unsupported or any backend operation
    /// fails. Such a session must not be used to continue the request.
    pub fn speculate<T>(&mut self, walk: impl FnOnce(&mut Self) -> T) -> Result<T, GrammarError> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if !self.supports_rollback() {
            return Err(GrammarError::Matcher(
                "grammar backend cannot roll back".into(),
            ));
        }
        let depth = self.consumed_tokens;
        let mask = self.mask.clone();
        let result = walk(self);
        let consumed = self.consumed_tokens - depth;
        let rollback = if consumed == 0 {
            Ok(())
        } else {
            self.matcher.rollback(consumed).map(|_| ())
        };
        self.mask = mask;
        match rollback {
            Ok(()) => self.consumed_tokens = depth,
            Err(error) => {
                self.record(Some(error.clone()));
                return Err(error);
            }
        }
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        Ok(result)
    }

    /// The first error this session hit; a later step's success does not make an
    /// earlier failure safe to drop.
    #[must_use]
    pub fn error(&self) -> Option<&GrammarError> {
        self.error.as_ref()
    }

    fn record(&mut self, error: Option<GrammarError>) {
        if self.error.is_none() {
            self.error = error;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::reference::{TokenSeqBackend, token_seq_spec};

    const VOCAB: VocabSize = VocabSize(16);

    #[test]
    fn speculation_restores_depth_mask_and_partial_acceptance() {
        let mut runtime = runtime(4);
        let mut session = runtime
            .admit(&token_seq_spec(&[1, 2, 3, 4]))
            .expect("admits");
        assert_eq!(session.try_consume_tokens(&[TokenId(1)]), 1);
        session.fill();
        let before = session.mask().clone();
        let consumed = session
            .speculate(|walk| {
                assert_eq!(walk.consumed_tokens(), 1);
                let consumed = walk.try_consume_tokens(&[TokenId(2), TokenId(3), TokenId(9)]);
                walk.fill();
                assert_eq!(walk.fork().expect("forks").consumed_tokens(), 3);
                consumed
            })
            .expect("restores");
        assert_eq!(consumed, 2);
        assert_eq!(session.consumed_tokens(), 1);
        assert_eq!(session.mask(), &before);
        session.fill();
        assert_eq!(session.mask(), &before);
        assert_eq!(
            session.try_consume_tokens(&[TokenId(2), TokenId(3), TokenId(4)]),
            3
        );
    }

    fn runtime(capacity: usize) -> GrammarRuntime {
        GrammarRuntime::with_capacity(
            Arc::new(TokenSeqBackend::new(VOCAB)),
            NonZeroUsize::new(capacity).expect("non-zero"),
        )
    }

    /// A backend whose matchers refuse to fork, exercising the no-template path.
    struct ForklessBackend(TokenSeqBackend);

    struct ForklessMatcher(Box<dyn Matcher>);

    impl GrammarBackend for ForklessBackend {
        fn compile(&self, payload: &GrammarPayload) -> Result<Box<dyn Matcher>, GrammarError> {
            Ok(Box::new(ForklessMatcher(self.0.compile(payload)?)))
        }

        fn allocate_mask(&self) -> TokenMask {
            self.0.allocate_mask()
        }
    }

    impl Matcher for ForklessMatcher {
        fn fill_mask(&mut self, mask: &mut TokenMask) -> crate::backend::MatcherStatus {
            self.0.fill_mask(mask)
        }

        fn accept_token(&mut self, token: TokenId) -> Result<Accepted, GrammarError> {
            self.0.accept_token(token)
        }

        fn rollback(&mut self, n: usize) -> Result<crate::backend::MatcherStatus, GrammarError> {
            self.0.rollback(n)
        }

        fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize {
            self.0.accepted_prefix_len(tokens)
        }
    }

    /// A backend that fails to decide rather than refusing, so the session's
    /// error latch is exercised by a real fault. The reference backend reads a
    /// fixed sequence and cannot produce one.
    struct FaultyBackend(TokenSeqBackend);

    /// Counts its faults, so a test can tell the first from the second.
    struct FaultyMatcher(Box<dyn Matcher>, usize);

    impl GrammarBackend for FaultyBackend {
        fn compile(&self, payload: &GrammarPayload) -> Result<Box<dyn Matcher>, GrammarError> {
            Ok(Box::new(FaultyMatcher(self.0.compile(payload)?, 0)))
        }

        fn allocate_mask(&self) -> TokenMask {
            self.0.allocate_mask()
        }
    }

    impl Matcher for FaultyMatcher {
        fn fill_mask(&mut self, mask: &mut TokenMask) -> crate::backend::MatcherStatus {
            self.0.fill_mask(mask)
        }

        fn accept_token(&mut self, _token: TokenId) -> Result<Accepted, GrammarError> {
            self.1 += 1;
            Err(GrammarError::Matcher(format!("fault {}", self.1)))
        }

        fn rollback(&mut self, n: usize) -> Result<crate::backend::MatcherStatus, GrammarError> {
            self.0.rollback(n)
        }

        fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize {
            self.0.accepted_prefix_len(tokens)
        }

        fn is_complete_without_stop_token(&mut self) -> Result<bool, GrammarError> {
            Err(GrammarError::Matcher("completion query fault".into()))
        }
    }

    /// A backend whose matchers report a size, so the byte budget sees them. The
    /// size is the payload's tag length: distinct, deterministic, and known to
    /// the test without compiling.
    struct SizedBackend(TokenSeqBackend);

    struct SizedMatcher(Box<dyn Matcher>, usize);

    fn size_of(payload: &GrammarPayload) -> usize {
        key_parts(payload).1.len()
    }

    impl GrammarBackend for SizedBackend {
        fn compile(&self, payload: &GrammarPayload) -> Result<Box<dyn Matcher>, GrammarError> {
            Ok(Box::new(SizedMatcher(
                self.0.compile(payload)?,
                size_of(payload),
            )))
        }

        fn allocate_mask(&self) -> TokenMask {
            self.0.allocate_mask()
        }
    }

    impl Matcher for SizedMatcher {
        fn fill_mask(&mut self, mask: &mut TokenMask) -> crate::backend::MatcherStatus {
            self.0.fill_mask(mask)
        }

        fn accept_token(&mut self, token: TokenId) -> Result<Accepted, GrammarError> {
            self.0.accept_token(token)
        }

        fn rollback(&mut self, n: usize) -> Result<crate::backend::MatcherStatus, GrammarError> {
            self.0.rollback(n)
        }

        fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize {
            self.0.accepted_prefix_len(tokens)
        }

        fn fork(&mut self) -> Option<Box<dyn Matcher>> {
            Some(Box::new(SizedMatcher(self.0.fork()?, self.1)))
        }

        fn memory_bytes(&mut self) -> usize {
            self.1
        }
    }

    fn sized_runtime(capacity: usize, budget: usize) -> GrammarRuntime {
        GrammarRuntime::with_limits(
            Arc::new(SizedBackend(TokenSeqBackend::new(VOCAB))),
            NonZeroUsize::new(capacity).expect("non-zero"),
            NonZeroUsize::new(budget),
        )
    }

    /// Stats with no evictions.
    fn hits_misses(hits: u64, misses: u64) -> CacheStats {
        CacheStats {
            hits,
            misses,
            ..CacheStats::default()
        }
    }

    fn faulty_runtime() -> GrammarRuntime {
        GrammarRuntime::with_capacity(
            Arc::new(FaultyBackend(TokenSeqBackend::new(VOCAB))),
            NonZeroUsize::new(4).expect("non-zero"),
        )
    }

    #[test]
    fn a_repeat_payload_forks_instead_of_compiling() {
        let mut runtime = runtime(4);
        let payload = token_seq_spec(&[1, 2]);

        runtime.admit(&payload).expect("first session");
        assert_eq!(runtime.cache_stats(), hits_misses(0, 1));

        runtime.admit(&payload).expect("second session");
        assert_eq!(runtime.cache_stats(), hits_misses(1, 1));
        assert_eq!(runtime.cached_templates(), 1);
    }

    #[test]
    fn distinct_payloads_do_not_share_a_template() {
        let mut runtime = runtime(4);
        runtime.admit(&token_seq_spec(&[1, 2])).expect("a");
        runtime.admit(&token_seq_spec(&[3, 4])).expect("b");
        assert_eq!(runtime.cache_stats(), hits_misses(0, 2));
        assert_eq!(runtime.cached_templates(), 2);
    }

    #[test]
    fn a_cached_template_is_never_advanced() {
        // Otherwise the second request would resume mid-grammar.
        let mut runtime = runtime(4);
        let payload = token_seq_spec(&[1, 2]);

        let mut first = runtime.admit(&payload).expect("first");
        assert_eq!(first.try_consume_tokens(&[TokenId(1), TokenId(2)]), 2);

        let mut second = runtime.admit(&payload).expect("second");
        second.fill();
        assert!(second.mask().is_allowed(TokenId(1)));
    }

    #[test]
    fn completion_query_tracks_reference_state_without_a_stop_token() {
        let mut runtime = runtime(4);
        let mut session = runtime.admit(&token_seq_spec(&[1, 2])).expect("session");

        assert!(
            !session
                .is_complete_without_stop_token()
                .expect("reference backend answers")
        );
        assert_eq!(session.try_consume_tokens(&[TokenId(1)]), 1);
        assert!(
            !session
                .is_complete_without_stop_token()
                .expect("partial root is incomplete")
        );
        assert_eq!(session.try_consume_tokens(&[TokenId(2)]), 1);
        assert!(
            session
                .is_complete_without_stop_token()
                .expect("complete root needs no stop token")
        );
    }

    #[test]
    fn completion_query_errors_are_not_converted_to_incomplete() {
        let mut runtime = faulty_runtime();
        let mut session = runtime.admit(&token_seq_spec(&[1])).expect("session");

        assert_eq!(
            session.is_complete_without_stop_token(),
            Err(GrammarError::Matcher("completion query fault".into()))
        );
        assert_eq!(
            session.error(),
            Some(&GrammarError::Matcher("completion query fault".into()))
        );
    }

    #[test]
    fn the_cache_evicts_the_least_recently_used() {
        let mut runtime = runtime(2);
        let (a, b, c) = (
            token_seq_spec(&[1]),
            token_seq_spec(&[2]),
            token_seq_spec(&[3]),
        );

        runtime.admit(&a).expect("a");
        runtime.admit(&b).expect("b");
        // Touching `a` makes `b` the least recently used, so `c` evicts `b`.
        runtime.admit(&a).expect("a again");
        runtime.admit(&c).expect("c");
        assert_eq!(runtime.cached_templates(), 2, "the cache stays bounded");
        let stats = runtime.cache_stats();
        assert_eq!(
            (stats.evicted_for_entries, stats.evicted_for_bytes),
            (1, 0),
            "a count-bound cache evicts for entries"
        );

        let before = runtime.cache_stats();
        runtime.admit(&a).expect("a is still cached");
        assert_eq!(runtime.cache_stats().hits, before.hits + 1);

        let before = runtime.cache_stats();
        runtime.admit(&b).expect("b was evicted");
        assert_eq!(
            runtime.cache_stats().misses,
            before.misses + 1,
            "the evicted template must recompile"
        );
    }

    #[test]
    fn a_backend_that_cannot_fork_caches_nothing() {
        let mut runtime = GrammarRuntime::with_capacity(
            Arc::new(ForklessBackend(TokenSeqBackend::new(VOCAB))),
            NonZeroUsize::new(4).expect("non-zero"),
        );
        let payload = token_seq_spec(&[1, 2]);

        runtime.admit(&payload).expect("first");
        runtime.admit(&payload).expect("second");
        assert_eq!(runtime.cached_templates(), 0);
        assert_eq!(runtime.cache_stats(), hits_misses(0, 2));
    }

    #[test]
    fn a_compile_needs_no_borrow_of_the_runtime() {
        // The pattern a host with a scheduling path uses: hand the compile to
        // another thread, keep the runtime available to everything else, and record
        // the outcome when it lands. Compiling under the host's own lock would defeat
        // the split, so the handle must be independent of the runtime.
        let shared = Arc::new(Mutex::new(runtime(4)));
        let payload = token_seq_spec(&[1, 2]);
        let compiler = shared.lock().expect("not poisoned").compiler();

        assert_eq!(
            shared.lock().expect("not poisoned").lookup(&payload),
            Lookup::Absent
        );

        let worker = {
            let payload = payload.clone();
            std::thread::spawn(move || compiler.compile(&payload))
        };
        let outcome = worker.join().expect("worker did not panic");

        let mut runtime = shared.lock().expect("not poisoned");
        drop(runtime.insert(&payload, outcome).expect("compiled"));
        assert_eq!(runtime.lookup(&payload), Lookup::Ready);

        let mut session = runtime.cached_session(&payload).expect("resident");
        session.fill();
        assert!(session.mask().is_allowed(TokenId(1)));
        assert_eq!(runtime.cache_stats(), hits_misses(1, 1));
    }

    #[test]
    fn concurrent_inserts_of_one_payload_leave_one_template() {
        // Two hosts can miss on the same payload and both compile it.
        let mut runtime = runtime(4);
        let payload = token_seq_spec(&[1, 2]);
        for _ in 0..2 {
            let outcome = runtime.compiler().compile(&payload);
            drop(runtime.insert(&payload, outcome).expect("compiled"));
        }
        assert_eq!(runtime.cached_templates(), 1);
    }

    #[test]
    fn the_byte_budget_evicts_the_least_recently_used() {
        let (a, b, c) = (
            token_seq_spec(&[1]),
            token_seq_spec(&[2]),
            token_seq_spec(&[3]),
        );
        let size = size_of(&a);
        assert!(size == size_of(&b) && size == size_of(&c));
        // Room for all three by count, for two by bytes.
        let mut runtime = sized_runtime(8, 2 * size);

        runtime.admit(&a).expect("a");
        runtime.admit(&b).expect("b");
        runtime.admit(&a).expect("a again");
        runtime.admit(&c).expect("c");
        assert_eq!(runtime.cached_templates(), 2);
        assert_eq!(runtime.cached_template_bytes(), 2 * size);
        let stats = runtime.cache_stats();
        assert_eq!(
            (stats.evicted_for_entries, stats.evicted_for_bytes),
            (0, 1),
            "with entries to spare, the budget is the reason"
        );

        let before = runtime.cache_stats();
        runtime.admit(&a).expect("a is still cached");
        assert_eq!(runtime.cache_stats().hits, before.hits + 1);

        let before = runtime.cache_stats();
        runtime.admit(&b).expect("b was evicted");
        assert_eq!(runtime.cache_stats().misses, before.misses + 1);
    }

    #[test]
    fn a_template_larger_than_the_budget_is_served_but_not_cached() {
        let payload = token_seq_spec(&[1, 2]);
        let mut runtime = sized_runtime(8, size_of(&payload) - 1);

        let mut session = runtime.admit(&payload).expect("compiles");
        session.fill();
        assert!(session.mask().is_allowed(TokenId(1)));
        assert_eq!(runtime.cached_templates(), 0);
        assert_eq!(runtime.cached_template_bytes(), 0);

        runtime.admit(&payload).expect("compiles again");
        assert_eq!(runtime.cache_stats(), hits_misses(0, 2));
    }

    #[test]
    fn a_replaced_template_is_counted_once() {
        let payload = token_seq_spec(&[1, 2]);
        let mut runtime = sized_runtime(8, 10 * size_of(&payload));
        for _ in 0..2 {
            let outcome = runtime.compiler().compile(&payload);
            drop(runtime.insert(&payload, outcome).expect("compiled"));
        }
        assert_eq!(runtime.cached_templates(), 1);
        assert_eq!(runtime.cached_template_bytes(), size_of(&payload));
    }

    #[test]
    fn without_a_budget_bytes_are_tracked_but_not_bounded() {
        let mut runtime = GrammarRuntime::with_capacity(
            Arc::new(SizedBackend(TokenSeqBackend::new(VOCAB))),
            NonZeroUsize::new(8).expect("non-zero"),
        );
        let (a, b) = (token_seq_spec(&[1]), token_seq_spec(&[2]));
        runtime.admit(&a).expect("a");
        runtime.admit(&b).expect("b");
        assert_eq!(runtime.cached_templates(), 2);
        assert_eq!(runtime.cached_template_bytes(), size_of(&a) + size_of(&b));
    }

    #[test]
    fn a_session_drives_the_grammar_and_reports_termination() {
        let mut runtime = runtime(4);
        let mut session = runtime.admit(&token_seq_spec(&[1, 2])).expect("session");

        assert!(!session.fill());
        assert_eq!(session.vocab_size(), VOCAB);
        assert_eq!(session.try_consume_tokens(&[TokenId(1)]), 1);
        assert!(!session.fill(), "one of the two tokens is consumed");
        assert_eq!(session.try_consume_tokens(&[TokenId(2)]), 1);
        assert!(session.fill(), "the sequence is complete");
        assert!(session.error().is_none());
    }

    /// The grammar declining a token is the answer this method reports, so the
    /// run stops at the count without the session being marked failed.
    #[test]
    fn a_partial_run_reports_what_it_committed() {
        let mut runtime = runtime(4);
        let mut session = runtime.admit(&token_seq_spec(&[1, 2])).expect("session");

        assert_eq!(
            session.try_consume_tokens(&[TokenId(1), TokenId(2), TokenId(9)]),
            2
        );
        assert!(session.error().is_none(), "a refusal is not a failure");
    }

    /// A backend that could not decide is the other case, and it must not read
    /// as a shorter prefix the grammar allowed: the state is now unknown.
    #[test]
    fn a_backend_that_cannot_decide_marks_the_session_failed() {
        let mut runtime = faulty_runtime();
        let mut session = runtime.admit(&token_seq_spec(&[1])).expect("session");

        assert_eq!(session.try_consume_tokens(&[TokenId(1)]), 0);
        assert!(session.error().is_some());
    }

    #[test]
    fn the_first_error_is_the_one_kept() {
        let mut runtime = faulty_runtime();
        let mut session = runtime.admit(&token_seq_spec(&[1])).expect("session");

        session.try_consume_tokens(&[TokenId(1)]);
        let first = session.error().expect("recorded").to_string();
        session.try_consume_tokens(&[TokenId(1)]);
        assert_eq!(session.error().expect("still recorded").to_string(), first);
        assert!(
            first.contains("fault 1"),
            "the first fault is kept: {first}"
        );
    }

    #[test]
    fn a_forked_session_advances_independently() {
        let mut runtime = runtime(4);
        let mut session = runtime.admit(&token_seq_spec(&[1, 2])).expect("session");
        let mut forked = session.fork().expect("the reference backend forks");

        assert_eq!(forked.try_consume_tokens(&[TokenId(1)]), 1);
        let mut source = session;
        source.fill();
        assert!(source.mask().is_allowed(TokenId(1)));
    }
}
