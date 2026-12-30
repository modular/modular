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
//! Generic whole-prompt encoder shell.
//!
//! The cache is keyed on a request hash and guarded by an independent verify
//! hash stored in the entry, so a 64-bit key collision can't serve the wrong
//! prompt without paying to re-render.

use std::{
    borrow::Cow,
    hash::{Hash, Hasher},
};

use serde::Serialize;
use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizer_core::{
    DecodeResult,
    families::checkpoints::KwargDefault,
    reasoning::{ReasoningSpec, resolved_kwargs},
};

use crate::{
    EncoderError,
    cache::{CacheEntry, Config, EncodeStats, MessageCache, cache_hasher},
    raw::RawMessage,
};

/// A chat template's render target, reused across calls. The capacity cap is
/// applied on the way IN: trimming after the render drops the bytes the caller
/// is about to read, which is how two of the three families carrying their own
/// copy of this encoded an oversized prompt as the empty string.
pub(crate) struct RenderBuf(Vec<u8>);

impl RenderBuf {
    const INIT_BYTES: usize = 4096;
    /// ~4M rendered tokens; past that the buffer is worth handing back.
    const RETAIN_BYTES: usize = 16 * 1024 * 1024;

    pub(crate) fn new() -> Self {
        Self(Vec::with_capacity(Self::INIT_BYTES))
    }

    fn reset(&mut self) {
        if self.0.capacity() > Self::RETAIN_BYTES {
            self.0 = Vec::with_capacity(Self::INIT_BYTES);
        } else {
            self.0.clear();
        }
    }

    /// Render into the buffer, replacing what it held. Filling and reading are
    /// separate steps so the text does not borrow the framing mutably.
    pub(crate) fn render<T>(
        &mut self,
        render: impl FnOnce(&mut Vec<u8>) -> Result<T, minijinja::Error>,
    ) -> Result<(), minijinja::Error> {
        self.reset();
        render(&mut self.0).map(|_| ())
    }

    /// Park an already-assembled prompt, for a family that caches segments.
    pub(crate) fn hold(&mut self, rendered: &str) {
        self.reset();
        self.0.extend_from_slice(rendered.as_bytes());
    }

    /// minijinja writes text, so this check is for the day a filter does not.
    pub(crate) fn as_str(&self) -> Result<&str, minijinja::Error> {
        std::str::from_utf8(&self.0).map_err(|_| {
            minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                "chat template rendered invalid UTF-8",
            )
        })
    }
}

/// Salts for the two independent request hashes: the primary keys the cache,
/// the secondary is stored and re-checked on hit so a 64-bit key collision
/// can't serve the wrong prompt without re-rendering the template.
pub(crate) const KEY_SALT: u64 = 0;
pub(crate) const VERIFY_SALT: u64 = 0x9E37_79B9_7F4A_7C15;

/// Canonical per-message field hashing shared by every whole-prompt family.
///
/// The cache key must hash identically across families (and, eventually, across
/// the borrowed and owned message views), so the field order here is
/// load-bearing and matches the pre-shell per-family `hash_request` byte for
/// byte: role, content, name, reasoning_content, tool_call_id, then tool_calls
/// (none → `0u8`; some → `1u8`, len, then each call's id, name, arguments).
pub trait HashRequestMsg {
    fn hash_fields<H: Hasher>(&self, h: &mut H);
}

/// Walked rather than serialized: a 4 KB tool schema cost 3.4 us that way, most of a
/// cache-hit request, in serde's formatting rather than the `String`. `preserve_order` is on,
/// so object iteration is deterministic; the per-node type tag keeps `"1"` from colliding
/// with `1`, and the lengths keep `["a","b"]` from `["ab"]`.
pub(crate) fn hash_json<H: Hasher>(h: &mut H, v: &JsonValue) {
    match v {
        JsonValue::Null => 0u8.hash(h),
        JsonValue::Bool(b) => {
            1u8.hash(h);
            b.hash(h);
        }
        JsonValue::Number(n) => {
            2u8.hash(h);
            // No `Hash` on `Number` and no total order on f64; its string form is exact.
            n.to_string().hash(h);
        }
        JsonValue::String(t) => {
            3u8.hash(h);
            t.hash(h);
        }
        JsonValue::Array(items) => {
            4u8.hash(h);
            items.len().hash(h);
            for item in items {
                hash_json(h, item);
            }
        }
        JsonValue::Object(map) => {
            5u8.hash(h);
            map.len().hash(h);
            for (k, val) in map {
                k.hash(h);
                hash_json(h, val);
            }
        }
    }
}

/// The tools + kwargs tail of a request key, each behind a presence sentinel. Shared with
/// [`hash_request`] so a caller keying its own cache on the same pair cannot drift from it.
pub(crate) fn hash_tools_and_kwargs<H: Hasher>(
    h: &mut H,
    tools: Option<&[JsonValue]>,
    kwargs: Option<&JsonMap<String, JsonValue>>,
) {
    match tools {
        None => 0u8.hash(h),
        Some(items) => {
            1u8.hash(h);
            items.len().hash(h);
            for item in items {
                hash_json(h, item);
            }
        }
    }
    match kwargs {
        None => 0u8.hash(h),
        Some(map) => {
            1u8.hash(h);
            map.len().hash(h);
            for (k, v) in map {
                k.hash(h);
                hash_json(h, v);
            }
        }
    }
}

/// Hash a whole chat request to a cache key. Field order is load-bearing.
pub(crate) fn hash_request<M: HashRequestMsg>(
    salt: u64,
    messages: &[M],
    tools: Option<&[JsonValue]>,
    add_generation_prompt: bool,
    kwargs: Option<&JsonMap<String, JsonValue>>,
) -> u64 {
    let mut h = cache_hasher();
    salt.hash(&mut h);
    add_generation_prompt.hash(&mut h);
    messages.len().hash(&mut h);
    for m in messages {
        m.hash_fields(&mut h);
    }
    // Normalize before hashing so semantically identical requests share a key:
    // empty tools/kwargs render the same as absent (both whole-prompt families
    // treat a zero-length tools/kwargs as None at render time).
    hash_tools_and_kwargs(
        &mut h,
        tools.filter(|t| !t.is_empty()),
        kwargs.filter(|k| !k.is_empty()),
    );
    h.finish()
}

/// Whole-prompt cache entry: the rendered+encoded tokens plus an independent
/// verify hash checked on hit (the primary request hash is the cache key).
pub(crate) struct CachedPrompt {
    verify: u64,
    tokens: Vec<u32>,
}

impl CacheEntry for CachedPrompt {
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<u64>() + self.tokens.len() * std::mem::size_of::<u32>()
    }
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

/// Per-family variation behind the whole-prompt shell.
pub trait WholePromptFraming: Send {
    /// Stable family identifier (e.g. `"universal"`).
    const FAMILY: &'static str;

    /// This instance's family identifier: [`Self::FAMILY`] unless one framing
    /// type serves several families.
    fn family_name(&self) -> &'static str {
        Self::FAMILY
    }

    /// The owned, serializable message type this family renders.
    type Msg: Serialize + HashRequestMsg;

    /// What this framing's template understands about reasoning, or `None`
    /// when the template is not one we ship and its contract is unknown.
    ///
    /// Reported rather than acted on: [`WholePromptEncoder`] resolves the
    /// request against it once, before hashing, so no framing re-derives the
    /// thinking kwargs for itself. `None` means hands off rather than "no
    /// controls" ([`ReasoningSpec::NONE`] is that), because translating for a
    /// template we cannot read would be guessing.
    fn reasoning(&self) -> Option<ReasoningSpec>;

    /// Kwargs this framing sets when a request leaves them unset, applied with
    /// the reasoning resolution and so before hashing.
    fn kwarg_defaults(&self) -> &'static [KwargDefault] {
        &[]
    }

    /// Whether ingress should normalize wire tool arguments before this renderer.
    fn decodes_tool_arguments(&self) -> bool {
        true
    }

    /// Validate before generic reasoning translation can consume a refused value.
    /// Receives the request's tools because a family may render a message the
    /// message list alone does not show (a synthetic system for tools).
    fn validate_request(
        &self,
        _messages_len: usize,
        _tools: Option<&[JsonValue]>,
        _kwargs: Option<&JsonMap<String, JsonValue>>,
    ) -> Result<(), i32> {
        Ok(())
    }

    /// Validate a *wire* request — the borrowed [`RawMessage`] path — after
    /// [`wire_kwargs`](Self::wire_kwargs) sanitized it, and so before generic
    /// reasoning translation can consume a value this family refuses. A
    /// serving frontend may resolve the effort on every request where the
    /// reference validates lazily, so the default is overridable separately
    /// from [`validate_request`](Self::validate_request).
    fn validate_wire_request(
        &self,
        messages_len: usize,
        tools: Option<&[JsonValue]>,
        kwargs: Option<&JsonMap<String, JsonValue>>,
    ) -> Result<(), i32> {
        self.validate_request(messages_len, tools, kwargs)
    }

    /// The kwargs a *wire* request renders with. The reference entry points
    /// (`WholePromptEncoder::encode_messages`, `render_prompt`) keep the
    /// kwargs the golden generator sent; a serving frontend may pass only a
    /// subset of those options, and this hook is where the wire view drops
    /// the difference — before validation, the cache hash and the render,
    /// so a wire request keys and renders the same with or without the keys
    /// its family ignores. Default: borrowed unchanged.
    fn wire_kwargs<'a>(
        &self,
        kwargs: Option<&'a JsonMap<String, JsonValue>>,
    ) -> Option<Cow<'a, JsonMap<String, JsonValue>>> {
        kwargs.map(Cow::Borrowed)
    }

    /// The kwargs every path renders with, before validation, reasoning
    /// resolution and the hash: a family whose serving frontend maps several
    /// spellings onto one option spells each as it renders, so equal prompts
    /// share a cache entry and generic resolution never reads a spelling the
    /// frontend reads otherwise. Default: borrowed unchanged.
    fn canonical_kwargs<'a>(
        &self,
        kwargs: Option<&'a JsonMap<String, JsonValue>>,
    ) -> Option<Cow<'a, JsonMap<String, JsonValue>>> {
        kwargs.map(Cow::Borrowed)
    }

    /// Whether the reference renders an empty conversation.
    fn allows_empty_messages(&self) -> bool {
        false
    }

    /// Hash the borrowed wire view only when its normalization matches the owned view.
    fn hash_borrowed_messages(&self) -> bool {
        true
    }

    /// Whether this family's template receives a [`RawContent::Parts`](crate::raw::RawContent)
    /// message as parts. Otherwise it renders and keys as the message's text, so a family
    /// whose template renders parts must override this, or its parts are flattened to text.
    fn renders_parts(&self) -> bool {
        false
    }

    /// Materialize owned messages from the borrowed request view.
    fn build_messages(&self, raw: &[RawMessage<'_>]) -> Vec<Self::Msg>;

    /// Render the chat template and BPE-encode it, appending to `out`. Gemma
    /// renders with a vendored minijinja template and encodes with the
    /// infallible applicative engine; Universal renders with an HF-hub template
    /// and encodes with the fallible HF tokenizer. Errors return the
    /// tokenize-failed code via [`EncoderError::to_code`](crate::EncoderError).
    fn render_and_encode(
        &mut self,
        messages: &[Self::Msg],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
        out: &mut Vec<u32>,
    ) -> Result<(), i32>;

    /// Whole-sequence decode to raw UTF-8 bytes (`skip_special_tokens` fixed by
    /// the `decode_raw` contract). Gemma decodes through the static applicative
    /// tokenizer; Universal through its per-instance HF tokenizer, the only `None`.
    fn decode_raw(&self, tokens: &[u32], skip_special_tokens: bool) -> Option<Vec<u8>>;

    /// Streaming decode for the incremental detokenizer.
    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult;
}

/// The generic whole-prompt encoder: cache choreography over a [`WholePromptFraming`].
pub struct WholePromptEncoder<F: WholePromptFraming> {
    pub(crate) framing: F,
    cache: MessageCache<CachedPrompt>,
}

impl<F: WholePromptFraming> WholePromptEncoder<F> {
    /// The reasoning contract this encoder resolves requests against; see
    /// [`WholePromptFraming::reasoning`].
    #[must_use]
    pub fn reasoning(&self) -> Option<ReasoningSpec> {
        self.framing.reasoning()
    }

    /// The backing family's stable identifier (from `F::FAMILY`).
    pub fn family_name(&self) -> &'static str {
        self.framing.family_name()
    }

    /// Whether ingress should decode wire `arguments` into a mapping. Jinja
    /// framings generally consume mappings; a Python-encoder port may need the
    /// original string for its fallback when parsing yields a non-object.
    pub fn decodes_tool_arguments(&self) -> bool {
        self.framing.decodes_tool_arguments()
    }

    /// Build an encoder from a constructed framing and a cache config.
    pub(crate) fn from_framing(framing: F, config: Config) -> Self {
        Self {
            framing,
            cache: MessageCache::new(config),
        }
    }

    /// Shared cache choreography for both the typed [`Self::encode_messages_ref`] and
    /// the borrowed [`crate::ChatTokenizer::encode_chat`] paths: a hit appends the
    /// cached tokens, a miss runs `render` into a fresh buffer, appends it, and
    /// caches the result. Computing `key`/`verify` at the call site lets the caller
    /// path hash the borrowed `RawMessage` view and defer owned-message
    /// materialization into `render` (the miss branch only).
    fn encode_cached(
        &mut self,
        key: u64,
        verify: u64,
        render: impl FnOnce(&mut F, &mut Vec<u32>) -> Result<(), i32>,
    ) -> Result<&[u32], i32> {
        self.cache.clear_buffer();

        let uncached = self
            .cache
            .find_uncached(&[key], |_i, entry| entry.verify == verify);

        if uncached.is_empty() {
            self.cache
                .assemble_cached(key, |entry| entry.verify == verify);
        } else {
            let mut tokens = Vec::new();
            render(&mut self.framing, &mut tokens)?;
            self.cache.buffer().extend_from_slice(&tokens);
            // Skip the Vec<u32> clone when caching is disabled (clear_if_disabled
            // wipes the cache below anyway).
            if self.cache.enable_cache() {
                self.cache
                    .insert_batch(std::iter::once((key, CachedPrompt { verify, tokens })));
            }
        }

        self.cache.clear_if_disabled();
        Ok(self.cache.buffer_slice())
    }

    /// Resolve reasoning, hash, then render, in that order, for every way into
    /// this encoder.
    ///
    /// Resolving before hashing keys the cache on the prompt that renders
    /// rather than on the spelling the caller used. Resolving before rendering
    /// translates recognized client effort values before the template sees them.
    /// Both entry points route through here so a third cannot skip either.
    fn encode_resolved<M: HashRequestMsg>(
        &mut self,
        hashable: &[M],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
        render: impl FnOnce(
            &mut F,
            Option<&JsonMap<String, JsonValue>>,
            &mut Vec<u32>,
        ) -> Result<(), i32>,
    ) -> Result<&[u32], i32> {
        if !self.framing.allows_empty_messages() {
            Self::reject_empty(hashable.len())?;
        }
        let canonical = self.framing.canonical_kwargs(kwargs);
        let kwargs = canonical.as_deref();
        self.framing
            .validate_request(hashable.len(), tools, kwargs)?;
        if let (Some(spec), Some(kwargs)) = (self.framing.reasoning(), kwargs)
            && spec.refusal(kwargs).is_some()
        {
            return Err(EncoderError::InvalidRequest.to_code());
        }
        let resolved = request_kwargs(
            self.framing.reasoning(),
            self.framing.kwarg_defaults(),
            kwargs,
        );
        let kwargs = resolved.as_deref();
        let key = hash_request(KEY_SALT, hashable, tools, add_generation_prompt, kwargs);
        let verify = hash_request(VERIFY_SALT, hashable, tools, add_generation_prompt, kwargs);
        self.encode_cached(key, verify, |framing, out| render(framing, kwargs, out))
    }

    /// A conversation with no messages is a client error, not a prompt: the reference rejects
    /// it before any template runs, while every whole-prompt template happily renders bare
    /// framing. Hence the check here rather than in each of them.
    fn reject_empty(messages_len: usize) -> Result<(), i32> {
        if messages_len == 0 {
            return Err(EncoderError::InvalidRequest.to_code());
        }
        Ok(())
    }

    /// Render + tokenize from owned messages. Returns a slice into the internal
    /// buffer valid until the next mutating call. On a cache hit no rendering or
    /// BPE work runs.
    pub fn encode_messages_ref(
        &mut self,
        messages: &[F::Msg],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
    ) -> Result<&[u32], i32> {
        self.encode_resolved(
            messages,
            tools,
            add_generation_prompt,
            kwargs,
            |framing, kwargs, out| {
                framing.render_and_encode(messages, tools, add_generation_prompt, kwargs, out)
            },
        )
    }

    /// Owned messages reach the template as given: unlike [`encode_chat`], nothing flattens
    /// a [`Content::Parts`](crate::universal::Content) message, which only a family that renders
    /// parts takes.
    ///
    /// [`encode_chat`]: crate::ChatTokenizer::encode_chat
    pub fn encode_messages(
        &mut self,
        messages: &[F::Msg],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
    ) -> Result<Vec<u32>, i32> {
        self.encode_messages_ref(messages, tools, add_generation_prompt, kwargs)
            .map(|s| s.to_vec())
    }

    /// Streaming decode, forwarded to the framing's engine. Used by the
    /// `StreamDecode` path for families that route detokenization through the
    /// encoder (Universal).
    pub fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        self.framing.decode_result(tokens, skip_special_tokens)
    }

    pub fn stats(&self) -> &EncodeStats {
        self.cache.stats()
    }

    pub fn reset_stats(&mut self) {
        self.cache.reset_stats();
    }

    pub fn cache_len(&self) -> usize {
        self.cache.cache_len()
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear_cache();
    }
}

impl<F: WholePromptFraming> crate::ChatTokenizer for WholePromptEncoder<F> {
    fn encode_chat(
        &mut self,
        raw: &[RawMessage<'_>],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> Result<&[u32], i32> {
        if !self.framing.renders_parts() && raw.iter().any(RawMessage::has_parts) {
            let texts: Vec<_> = raw.iter().map(RawMessage::text).collect();
            let flat: Vec<_> = raw
                .iter()
                .zip(&texts)
                .map(|(m, text)| m.with_text(text.as_deref()))
                .collect();
            return self.encode_chat(&flat, tools, add_generation_prompt, kwargs);
        }
        // The wire view renders with the kwargs its family's serving frontend
        // passes, which may be a subset of the reference options: sanitize
        // before validation and the cache hash as well as the render, so a
        // dropped option changes neither the key nor the prompt.
        let kwargs = self.framing.wire_kwargs(kwargs);
        let kwargs = kwargs.as_deref();
        self.framing
            .validate_wire_request(raw.len(), tools, kwargs)?;
        if !self.framing.hash_borrowed_messages() {
            let messages = self.framing.build_messages(raw);
            return self.encode_messages_ref(&messages, tools, add_generation_prompt, kwargs);
        }
        // Hash the borrowed view and only materialize owned messages on a miss,
        // so a cache hit pays no per-field String allocations (the hot path for
        // the high-QPS Universal fallback). build_messages is a pure field wrap,
        // so the borrowed hash equals the owned hash byte for byte.
        self.encode_resolved(
            raw,
            tools,
            add_generation_prompt,
            kwargs,
            |framing, kwargs, out| {
                let messages = framing.build_messages(raw);
                framing.render_and_encode(&messages, tools, add_generation_prompt, kwargs, out)
            },
        )
    }

    fn decode_raw(&self, tokens: &[u32]) -> Result<Vec<u8>, i32> {
        self.framing
            .decode_raw(tokens, true)
            .ok_or(EncoderError::DecodeFailed.to_code())
    }
}

/// The kwargs a request renders with: its reasoning resolved against `spec`,
/// then each of `defaults` it left unset.
pub(crate) fn request_kwargs<'a>(
    spec: Option<ReasoningSpec>,
    defaults: &[KwargDefault],
    kwargs: Option<&'a JsonMap<String, JsonValue>>,
) -> Option<Cow<'a, JsonMap<String, JsonValue>>> {
    let resolved = resolved_kwargs(spec, kwargs);
    let is_set = |key: &str| {
        resolved
            .as_deref()
            .is_some_and(|kwargs| kwargs.contains_key(key))
    };
    let unset: Vec<&KwargDefault> = defaults.iter().filter(|d| !is_set(d.key)).collect();
    if unset.is_empty() {
        return resolved;
    }
    let mut out = resolved.map(Cow::into_owned).unwrap_or_default();
    for default in unset {
        out.insert(default.key.to_owned(), JsonValue::Bool(default.value));
    }
    Some(Cow::Owned(out))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const KEEP: KwargDefault = KwargDefault {
        key: "clear_thinking",
        value: false,
        effect: tokenizer_core::families::checkpoints::DefaultEffect::KeepsEarlierReasoning,
    };

    fn object(value: JsonValue) -> JsonMap<String, JsonValue> {
        value.as_object().expect("object").clone()
    }

    #[test]
    fn a_default_fills_a_kwarg_the_request_left_unset() {
        assert_eq!(
            request_kwargs(None, &[KEEP], None).as_deref(),
            Some(&object(json!({ "clear_thinking": false })))
        );
        let client = object(json!({ "thinking": false }));
        assert_eq!(
            request_kwargs(None, &[KEEP], Some(&client)).as_deref(),
            Some(&object(
                json!({ "thinking": false, "clear_thinking": false })
            ))
        );
    }

    /// Any value the request sets is its answer, `null` included, as Python's
    /// `setdefault` treats it.
    #[test]
    fn a_default_never_replaces_what_the_request_set() {
        for value in [json!(false), json!(true), JsonValue::Null, json!("no")] {
            let client = object(json!({ "clear_thinking": value }));
            assert_eq!(
                request_kwargs(None, &[KEEP], Some(&client)).as_deref(),
                Some(&client)
            );
        }
    }

    #[test]
    fn no_defaults_leave_the_request_borrowed() {
        let client = object(json!({ "x": 1 }));
        assert!(matches!(
            request_kwargs(None, &[], Some(&client)),
            Some(Cow::Borrowed(_))
        ));
        assert!(request_kwargs(None, &[], None).is_none());
    }

    #[test]
    fn a_render_past_the_retain_cap_is_still_returned() {
        let mut buf = RenderBuf::new();
        let big = "x".repeat(RenderBuf::RETAIN_BYTES + 1);

        buf.render(|b| {
            b.extend_from_slice(big.as_bytes());
            Ok(())
        })
        .expect("a large render is still a render");
        assert_eq!(buf.as_str().expect("utf-8").len(), big.len());

        buf.render(|b| {
            b.extend_from_slice(b"hi");
            Ok(())
        })
        .expect("render");
        assert_eq!(buf.as_str().expect("utf-8"), "hi");
        assert!(buf.0.capacity() <= RenderBuf::RETAIN_BYTES);
    }

    #[test]
    fn a_held_prompt_obeys_the_same_cap() {
        let mut buf = RenderBuf::new();
        let big = "y".repeat(RenderBuf::RETAIN_BYTES + 1);
        buf.hold(&big);
        assert_eq!(buf.as_str().expect("utf-8").len(), big.len());
        buf.hold("hi");
        assert_eq!(buf.as_str().expect("utf-8"), "hi");
        assert!(buf.0.capacity() <= RenderBuf::RETAIN_BYTES);
    }
}
