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
//! Generic per-message encoder shell.
//!
//! [`Assembler`] is the only mutable cache surface a framing touches during the
//! walk. It keeps the disjoint-borrow dance (cache lookup vs the shared output
//! buffer) inside [`MessageCache`], so a framing never holds a cache borrow and
//! a buffer borrow at the same time.

use serde_json::{Map as JsonMap, Value};
use tokenizer_core::reasoning::{ReasoningSpec, resolved_kwargs};

use crate::{
    cache::{CacheEntry, Config, EncodeStats, MessageCache},
    engine::TextEncode,
    raw::RawMessage,
};

/// The mutable cache surface a [`PerMessageFraming`] touches while assembling
/// the final token stream. A view over the framing plus the request's keys,
/// borrowed message refs, and plan: each method forwards to a `MessageCache`
/// helper that internally performs a disjoint borrow of the lookup state
/// against the shared output buffer, so the framing never sees both at once.
pub struct Assembler<'c, 'a, F: PerMessageFraming> {
    cache: &'c mut MessageCache<F::Entry>,
    keys: &'c [u64],
    framing: &'c F,
    refs: &'c [F::Ref<'a>],
    plan: &'c F::Plan<'a>,
}

impl<'a, F: PerMessageFraming> Assembler<'_, 'a, F> {
    /// Push a structural special-token id directly to the output buffer.
    pub fn push(&mut self, id: u32) {
        self.cache.buffer().push(id);
    }

    /// Encode literal/structural text (role names, separators, the default
    /// system prompt) to the output buffer via the framing's engine.
    pub fn encode_raw(&mut self, text: &str) {
        let engine = self.framing.engine();
        engine.encode_text_into(text, self.cache.buffer());
    }

    /// Encode message content to the output buffer via the framing's engine,
    /// recognizing special-token strings in it (see
    /// [`TextEncode::encode_content_into`]).
    pub fn encode_content(&mut self, text: &str) {
        let engine = self.framing.engine();
        engine.encode_content_into(text, self.cache.buffer());
    }

    /// Append a precomputed token block (e.g. a fixed default-system-prompt
    /// frame) to the output buffer — identical to the equivalent
    /// `push`/`encode_raw` sequence, without re-running BPE each call.
    pub fn extend(&mut self, tokens: &[u32]) {
        self.cache.buffer().extend_from_slice(tokens);
    }

    /// Append keyed message `i`'s tokens. On a verified cache hit the cached
    /// tokens are reused; on a miss (collision, or the entry was evicted to stay
    /// under the memory limit between the encode pass and assembly) the framing
    /// re-encodes the entry. The collision guard is the framing's own
    /// [`verify`](PerMessageFraming::verify) — the exact predicate `find_uncached`
    /// used, so the two can't drift — and the re-encode fallback keeps output
    /// correct independent of cache contents (the cache is advisory).
    pub fn push_cached(&mut self, i: usize) {
        let (framing, refs, plan) = (self.framing, self.refs, self.plan);
        self.cache.assemble_cached_or_encode(
            self.keys[i],
            |entry| framing.verify(i, refs, plan, entry),
            // The message already encoded successfully during the miss pass, so
            // re-encoding the same input cannot fail; an unexpected error appends
            // nothing rather than panicking mid-assembly.
            || {
                framing
                    .encode_entry(i, refs, plan)
                    .map(|entry| entry.tokens().to_vec())
                    .unwrap_or_default()
            },
        );
    }

    /// Request-prefix slot: append the cached prefix tokens.
    pub fn push_prefix(&mut self, hash: u64, enc: impl FnOnce() -> Vec<u32>) {
        self.cache.encode_prefix_cached_into_buffer(hash, enc);
    }

    /// Request-suffix slot: append the cached trailing tokens. Separate from
    /// [`push_prefix`](Self::push_prefix) so a framing can cache both ends of
    /// one request without them evicting each other.
    pub fn push_suffix(&mut self, hash: u64, enc: impl FnOnce() -> Vec<u32>) {
        self.cache.encode_suffix_cached_into_buffer(hash, enc);
    }
}

/// Per-family variation behind the per-message shell.
///
/// `i` is always the *keyed* index in `0..keyed_len`. For Kimi that equals the
/// message index; for DeepSeek it indexes the non-system subset, and the
/// framing maps it back through its [`Plan`](Self::Plan).
pub trait PerMessageFraming: Send + Sync + Sized {
    /// Stable family identifier (e.g. `"kimi-k2"`).
    const FAMILY: &'static str;

    /// Error code for a failed encode, defaulting to
    /// [`EncodeFailed`](crate::EncoderError). A family that rejects malformed
    /// *requests* the way its reference does overrides it, so the orchestrator
    /// answers 400 rather than 500. One code per family suffices: a native framing
    /// fails only where its reference raises.
    const ENCODE_ERROR_CODE: i32 = crate::EncoderError::EncodeFailed.to_code();

    /// Per-message cache entry (full framed tokens for Kimi; body-only for DeepSeek).
    type Entry: CacheEntry;
    /// Borrowed, `Copy` per-message view for this family.
    type Ref<'a>: Copy + Send + Sync;
    /// Request-wide derived state computed once per encode (split index, flavor,
    /// the non-system mapping, the joined system prompt, borrowed tools, …).
    type Plan<'a>: Send + Sync;
    /// The family's encode error (the shared shell maps it to a code). `Send`
    /// because entries are encoded on rayon.
    type Error: Send;
    /// The concrete BPE engine for structural encodes. A named associated type
    /// (rather than `&dyn TextEncode`) so [`Assembler::encode_raw`] dispatches
    /// statically and inlines the engine's `encode_text_into`.
    type Engine: TextEncode;
    /// Owned tool-call type materialized from the borrowed request view. The blanket
    /// [`encode_chat`](crate::ChatTokenizer::encode_chat) keeps the owned storage
    /// alive while the per-message [`Ref`](Self::Ref)s borrow it.
    type Tc: Send;

    /// The text engine for structural encodes during assembly.
    fn engine(&self) -> &Self::Engine;

    /// What this framing understands about reasoning, or `None` when its
    /// contract is unknown and its kwargs must pass through verbatim.
    ///
    /// Reported, not acted on: [`encode_core`](PerMessageEncoder::encode_core)
    /// resolves against it once before [`plan`](Self::plan), so no framing
    /// derives thinking kwargs for itself.
    fn reasoning(&self) -> Option<ReasoningSpec>;

    /// Compute the request-wide plan once. Fallible so a family whose reference
    /// rejects a request shape can refuse before any per-message slot is keyed.
    ///
    /// `kwargs` is deliberately not `'a`: by then it is the resolved map
    /// [`encode_core`](PerMessageEncoder::encode_core) owns for the call, which
    /// a plan borrowing from it would outlive. The elided lifetime is one
    /// `Plan<'a>` cannot name, so that is a compiler error rather than a rule
    /// to remember; the cost is that a plan holds owned or `&'static` words.
    fn plan<'a>(
        &self,
        refs: &[Self::Ref<'a>],
        tools: Option<&'a [Value]>,
        kwargs: Option<&JsonMap<String, Value>>,
    ) -> Result<Self::Plan<'a>, Self::Error>;

    /// Number of keyed (per-message-cached) entries.
    fn keyed_len(&self, refs: &[Self::Ref<'_>], plan: &Self::Plan<'_>) -> usize;

    /// Cache key for keyed message `i`.
    fn key(&self, i: usize, refs: &[Self::Ref<'_>], plan: &Self::Plan<'_>) -> u64;

    /// Hash-collision guard: does `entry` match keyed message `i`?
    fn verify(
        &self,
        i: usize,
        refs: &[Self::Ref<'_>],
        plan: &Self::Plan<'_>,
        entry: &Self::Entry,
    ) -> bool;

    /// Content byte estimate for keyed message `i` (drives the parallel-encode gate).
    fn content_len(&self, i: usize, refs: &[Self::Ref<'_>], plan: &Self::Plan<'_>) -> usize;

    /// Encode the cache entry for keyed message `i`. Runs on rayon for large
    /// batches, so it takes `&self` and the framing must be `Sync`.
    fn encode_entry(
        &self,
        i: usize,
        refs: &[Self::Ref<'_>],
        plan: &Self::Plan<'_>,
    ) -> Result<Self::Entry, Self::Error>;

    /// Emit any request-prefix tokens (tool schema, system prompt) before the
    /// per-message walk. Default: nothing.
    fn prefix(&self, _a: &mut Assembler<'_, '_, Self>, _plan: &Self::Plan<'_>) {}

    /// The structural walk: emit framing interleaved with `push_cached(i)` for
    /// each keyed message, plus the trailing generation prompt.
    fn assemble(
        &self,
        a: &mut Assembler<'_, '_, Self>,
        refs: &[Self::Ref<'_>],
        plan: &Self::Plan<'_>,
        add_generation_prompt: bool,
    );

    // --- Borrowed request view ---

    /// Materialize a raw message's tool calls into owned [`Tc`](Self::Tc)s, or
    /// `None` when there are none. Tool-call-bearing messages allocate here; the
    /// rest stay borrowed for the cache-hit fast path.
    fn raw_tc_to_owned(raw: &RawMessage<'_>) -> Option<Vec<Self::Tc>>;

    /// Build this family's [`Ref`](Self::Ref) from a borrowed message, its text
    /// ([`RawMessage::text`]) and its materialized tool calls (both borrowed from
    /// storage the caller keeps alive across the encode). The single place
    /// per-family field selection lives.
    fn ref_from_raw<'a>(
        raw: &'a RawMessage<'a>,
        content: Option<&'a str>,
        tool_calls: Option<&'a [Self::Tc]>,
    ) -> Self::Ref<'a>;

    /// Whole-sequence decode to raw bytes, honoring the `decode_raw`
    /// skip-special-tokens-true contract. Per-family because each decodes
    /// through its own (per-flavor) vocab. Infallible: byte-level engines throughout.
    fn decode_raw_tokens(&self, tokens: &[u32]) -> Vec<u8>;

    /// Streaming decode for the incremental detokenizer. `skip_special_tokens`
    /// is caller-controlled (the orchestrator decides per stream); per-family
    /// because each decodes through its own (per-flavor) vocab. Parallels the
    /// whole-prompt framing's `decode_result`.
    fn decode_result(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
    ) -> tokenizer_core::DecodeResult;
}

/// One blanket bridge from the [`ChatTokenizer`](crate::ChatTokenizer)
/// contract to every per-message family: materialize tool calls once, build the
/// borrowed refs via the framing's [`ref_from_raw`](PerMessageFraming::ref_from_raw),
/// and run the shared choreography. Replaces three near-identical per-family
/// `encode_chat` impls.
impl<F: PerMessageFraming> crate::ChatTokenizer for PerMessageEncoder<F> {
    fn encode_chat(
        &mut self,
        raw: &[RawMessage<'_>],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, Value>>,
    ) -> Result<&[u32], i32> {
        // Materialize tool calls once (the only owned allocation on the
        // cache-hit path; text content stays borrowed from the caller).
        // `owned` is a named binding so it outlives the `refs` that borrow it.
        let owned: Vec<_> = raw
            .iter()
            .map(|m| (m.text(), F::raw_tc_to_owned(m)))
            .collect();
        let refs: Vec<F::Ref<'_>> = raw
            .iter()
            .zip(&owned)
            .map(|(m, (text, tc))| F::ref_from_raw(m, text.as_deref(), tc.as_deref()))
            .collect();
        self.encode_core(&refs, tools, add_generation_prompt, kwargs)
            .map_err(|_| F::ENCODE_ERROR_CODE)
    }

    fn decode_raw(&self, tokens: &[u32]) -> Result<Vec<u8>, i32> {
        Ok(self.framing.decode_raw_tokens(tokens))
    }
}

/// The generic per-message encoder: cache choreography over a [`PerMessageFraming`].
pub struct PerMessageEncoder<F: PerMessageFraming> {
    pub(crate) framing: F,
    cache: MessageCache<F::Entry>,
}

impl<F: PerMessageFraming> PerMessageEncoder<F> {
    /// The reasoning contract this encoder resolves requests against; see
    /// [`PerMessageFraming::reasoning`].
    #[must_use]
    pub fn reasoning(&self) -> Option<ReasoningSpec> {
        self.framing.reasoning()
    }

    /// The backing family's stable identifier (from `F::FAMILY`).
    pub fn family_name(&self) -> &'static str {
        F::FAMILY
    }

    /// Per-message encoders take the wire `arguments` string across the
    /// wire→owned boundary verbatim, so a differential harness must feed its
    /// reference the same undecoded string (counterpart of
    /// [`crate::whole_prompt::WholePromptEncoder::decodes_tool_arguments`]).
    /// A framing may still decode it further down, as K3 does to render one
    /// `argument` element per key, where the checkpoint's reference decodes it too.
    pub fn decodes_tool_arguments(&self) -> bool {
        false
    }

    pub(crate) fn from_framing(framing: F, config: Config) -> Self {
        Self {
            framing,
            cache: MessageCache::new(config),
        }
    }

    /// Run the shared choreography over already-built `refs`. Returns a slice
    /// into the internal buffer, valid until the next mutating call.
    pub fn encode_core<'a>(
        &mut self,
        refs: &[F::Ref<'a>],
        tools: Option<&'a [Value]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, Value>>,
    ) -> Result<&[u32], F::Error> {
        self.cache.clear_buffer();

        // Resolve before planning, so every key derived from the plan is keyed
        // on the decision that renders, not the spelling the caller used.
        // `plan` is unreachable except through here.
        let resolved = resolved_kwargs(self.framing.reasoning(), kwargs);
        let plan = self.framing.plan(refs, tools, resolved.as_deref())?;
        let n = self.framing.keyed_len(refs, &plan);
        let keys: Vec<u64> = (0..n).map(|i| self.framing.key(i, refs, &plan)).collect();

        let uncached = {
            let framing = &self.framing;
            let plan = &plan;
            self.cache
                .find_uncached(&keys, |i, entry| framing.verify(i, refs, plan, entry))
        };

        if !uncached.is_empty() {
            let content_bytes: usize = uncached
                .iter()
                .map(|&i| self.framing.content_len(i, refs, &plan))
                .sum();
            let new_entries = {
                let framing = &self.framing;
                let plan = &plan;
                let keys = &keys;
                self.cache.encode_uncached(&uncached, content_bytes, |i| {
                    framing
                        .encode_entry(i, refs, plan)
                        .map(|entry| (keys[i], entry))
                })
            };
            let mut batch = Vec::with_capacity(new_entries.len());
            for result in new_entries {
                batch.push(result?);
            }
            self.cache.insert_batch(batch);
        }

        {
            let framing = &self.framing;
            let mut asm = Assembler {
                cache: &mut self.cache,
                keys: &keys,
                framing,
                refs,
                plan: &plan,
            };
            framing.prefix(&mut asm, &plan);
            framing.assemble(&mut asm, refs, &plan, add_generation_prompt);
        }

        self.cache.clear_if_disabled();
        Ok(self.cache.buffer_slice())
    }

    /// Streaming decode, forwarded to the framing. Used by the StreamDecode
    /// path; parallels the whole-prompt encoder's `decode_result`.
    pub fn decode_result(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
    ) -> tokenizer_core::DecodeResult {
        self.framing.decode_result(tokens, skip_special_tokens)
    }

    pub fn cache_len(&self) -> usize {
        self.cache.cache_len()
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear_cache();
    }

    pub fn stats(&self) -> &EncodeStats {
        self.cache.stats()
    }

    pub fn reset_stats(&mut self) {
        self.cache.reset_stats();
    }
}
