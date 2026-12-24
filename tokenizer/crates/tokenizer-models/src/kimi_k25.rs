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
//! Per-model chat encoders for the Kimi K2.5 (Thinking) and K2.7 (Code) families.
//!
//! K2.5 is like K2 but over K2.5's vocab (which adds the `<think>`/`</think>` ids)
//! and with a history/suffix split: only the live suffix assistant turn emits its
//! `reasoning_content`, gated by the `thinking` flag. K2.6 ([`Flavor::K26`]) is
//! K2.5's template plus `preserve_thinking`, which keeps every turn's reasoning.
//! Composes the shared per-message cache shell (`PerMessageEncoder`); injects no
//! default system prompt.
//!
//! K2.7-Code ([`KimiK27Framing`]) shares K2.5's vocab and special tokens but drops
//! the history/suffix split and `thinking` gate, so it reuses the K2.5 machinery
//! with a fixed plan (`split_idx = None`, live reasoning and `thinking` on).

use std::{
    hash::{Hash, Hasher},
    sync::OnceLock,
};

use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value};
use tokenizer_core::{
    FamilySpec, Tokenizer, kimi_k2 as kimi_k2_mod, kimi_k25,
    reasoning::{ReasoningSpec, keys},
};

pub use crate::kimi_common::{EncodeMessagesError, FunctionCallInput, ToolCallInput};
use crate::{
    cache::{CacheEntry, Config, cache_hasher},
    engine::TextEncode,
    kimi_common::{
        IM_ASSISTANT_ID, IM_END_ID, IM_MIDDLE_ID, IM_SYSTEM_ID, IM_USER_ID,
        TOOL_CALL_ARGUMENT_BEGIN_ID, TOOL_CALL_BEGIN_ID, TOOL_CALL_END_ID,
        TOOL_CALLS_SECTION_BEGIN_ID, TOOL_CALLS_SECTION_END_ID, encode_content_into,
        raw_tool_calls_to_owned,
    },
    kimi_tool_ts::tool_declaration_body,
    per_message::{Assembler, PerMessageEncoder, PerMessageFraming},
    python::python_truthy,
    raw::RawMessage,
};

/// K2.5 message type extending K2's Message with `reasoning_content`.
/// The upstream `kimi_k2::Message` lacks this field (added in PR #2363),
/// so we define our own for the K2.5 encoder.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Message {
    pub role: String,
    pub content: Option<String>,
    pub name: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Option<Vec<ToolCallInput>>,
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(content.into()),
            ..Self::default()
        }
    }
}

// K2.5-specific special token IDs (shared Kimi ids live in kimi_common).
const THINK_ID: u32 = 163606;
const THINK_END_ID: u32 = 163607;

fn last_non_tool_call_assistant_idx(messages: &[Message]) -> Option<usize> {
    messages.iter().rposition(|m| {
        m.role == "assistant" && m.tool_calls.as_ref().is_none_or(|tc| tc.is_empty())
    })
}

/// Per-message cache entry: the full framed tokens for one Kimi K2.5 message
/// plus the fields (incl. is_history/live_reasoning) needed to re-verify a hit.
/// Public only because it is the `Entry` associated type of [`KimiK25Framing`]
/// (named by the public `KimiK25` alias); the encoder shell it composes is
/// crate-internal.
pub struct KimiK25CachedMessage {
    pub(crate) role: String,
    pub(crate) content: String,
    pub(crate) reasoning_content: String,
    pub(crate) name: String,
    pub(crate) tool_call_id: String,
    pub(crate) tool_calls_hash: u64,
    pub(crate) is_history: bool,
    pub(crate) live_reasoning: bool,
    tokens: Vec<u32>,
}

/// Mix the tool_calls into `hasher` (length, then each call's id, name, and
/// arguments; a string argument is hashed verbatim, any other JSON value via
/// its serialization, absent args as a 0 byte). Shared by the key and verify
/// hashes so the two cannot drift.
fn hash_tool_calls_k25_into(hasher: &mut impl Hasher, tc: Option<&[ToolCallInput]>) {
    if let Some(tool_calls) = tc {
        tool_calls.len().hash(hasher);
        for call in tool_calls {
            call.id.hash(hasher);
            call.function.name.hash(hasher);
            match &call.function.arguments {
                Some(Value::String(s)) => s.hash(hasher),
                Some(v) => {
                    let json = serde_json::to_string(v).unwrap_or_default();
                    json.hash(hasher);
                }
                None => 0u8.hash(hasher),
            }
        }
    } else {
        0u8.hash(hasher);
    }
}

/// Hash only the tool_calls portion for cache verification.
fn hash_tool_calls_k25(tc: Option<&[ToolCallInput]>) -> u64 {
    let mut hasher = cache_hasher();
    hash_tool_calls_k25_into(&mut hasher, tc);
    hasher.finish()
}

impl KimiK25CachedMessage {
    // Each arg is a distinct cache-identity field checked for a hit; grouping
    // them into a struct would relocate the args without removing any of them.
    #[allow(clippy::too_many_arguments)]
    fn matches(
        &self,
        role: &str,
        content: &str,
        rc: &str,
        name: &str,
        tool_call_id: &str,
        tc_hash: u64,
        is_history: bool,
        live_reasoning: bool,
    ) -> bool {
        self.role == role
            && self.content == content
            && self.reasoning_content == rc
            && self.name == name
            && self.tool_call_id == tool_call_id
            && self.tool_calls_hash == tc_hash
            && (self.role != "assistant" || self.is_history == is_history)
            // `live_reasoning` only changes a non-history assistant message's
            // tokens (whether reasoning_content is emitted), so it's only part of
            // the cache identity in that case — mirroring the `is_history` gate.
            && (self.role != "assistant" || is_history || self.live_reasoning == live_reasoning)
    }
}

impl CacheEntry for KimiK25CachedMessage {
    fn memory_bytes(&self) -> usize {
        self.role.len()
            + self.content.len()
            + self.reasoning_content.len()
            + self.name.len()
            + self.tool_call_id.len()
            + self.tokens.len() * 4
    }
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

#[cfg(test)]
fn hash_message_k25(message: &Message, is_history: bool, live_reasoning: bool) -> u64 {
    hash_from_parts_k25(
        &message.role,
        message.content.as_deref(),
        message.reasoning_content.as_deref(),
        message.name.as_deref(),
        message.tool_call_id.as_deref(),
        message.tool_calls.as_deref(),
        is_history,
        live_reasoning,
    )
}

/// Compute the same hash as `hash_message_k25` from borrowed references.
// Args mirror the per-message hash recipe field-for-field (parity-critical);
// a struct would add a layer without removing any of them.
#[allow(clippy::too_many_arguments)]
fn hash_from_parts_k25(
    role: &str,
    content: Option<&str>,
    reasoning_content: Option<&str>,
    name: Option<&str>,
    tool_call_id: Option<&str>,
    tool_calls: Option<&[ToolCallInput]>,
    is_history: bool,
    live_reasoning: bool,
) -> u64 {
    let mut hasher = cache_hasher();
    role.hash(&mut hasher);
    content.hash(&mut hasher);
    reasoning_content.hash(&mut hasher);
    name.hash(&mut hasher);
    // is_history only affects token output for assistant messages (controls
    // whether reasoning_content appears between <think>/<\/think>). Hashing it
    // for other roles would cause unnecessary cache misses when conversations grow.
    if role == "assistant" {
        is_history.hash(&mut hasher);
        // `live_reasoning` gates reasoning_content emission, but only for a
        // NON-history assistant message (see `encode_single_message_k25`). It
        // must be part of the cache key in exactly that case, otherwise a warm
        // pooled encoder serves the thinking=true tokens to a later
        // thinking=false request.
        if !is_history {
            live_reasoning.hash(&mut hasher);
        }
    }
    tool_call_id.hash(&mut hasher);
    hash_tool_calls_k25_into(&mut hasher, tool_calls);
    hasher.finish()
}

fn encode_single_message_k25(
    message: &Message,
    tokenizer: &Tokenizer,
    tokens: &mut Vec<u32>,
    is_history: bool,
    live_reasoning: bool,
) -> Result<(), EncodeMessagesError> {
    // The template takes `message.get('name') or message['role']`, so an empty
    // name falls back to the role as an absent one does.
    let role_name = message
        .name
        .as_deref()
        .filter(|name| !name.is_empty())
        .unwrap_or(message.role.as_str());

    // The template opens any role but these two as a system turn under its own
    // name, `developer` and `tool` included.
    tokens.push(match message.role.as_str() {
        "user" => IM_USER_ID,
        "assistant" => IM_ASSISTANT_ID,
        _ => IM_SYSTEM_ID,
    });

    tokenizer.encode_text_into(role_name, tokens);
    tokens.push(IM_MIDDLE_ID);

    if message.role == "assistant" {
        tokens.push(THINK_ID);
        if live_reasoning
            && !is_history
            && let Some(rc) = &message.reasoning_content
        {
            encode_content_into(rc, tokenizer, tokens);
        }
        tokens.push(THINK_END_ID);
        if let Some(content) = &message.content {
            encode_content_into(content.as_str(), tokenizer, tokens);
        }

        if message.tool_calls.is_some() {
            tokens.push(TOOL_CALLS_SECTION_BEGIN_ID);
            if let Some(tool_calls) = &message.tool_calls {
                for tc in tool_calls {
                    let id = tc.id.as_deref().unwrap_or("");
                    tokens.push(TOOL_CALL_BEGIN_ID);
                    tokenizer.encode_text_into(id, tokens);
                    tokens.push(TOOL_CALL_ARGUMENT_BEGIN_ID);
                    match &tc.function.arguments {
                        Some(Value::String(s)) => {
                            tokenizer.encode_text_into(s.as_str(), tokens);
                        }
                        Some(v) => {
                            let json = serde_json::to_string(v)
                                .expect("serializing arguments should never fail");
                            tokenizer.encode_text_into(json.as_str(), tokens);
                        }
                        None => {}
                    }
                    tokens.push(TOOL_CALL_END_ID);
                }
            }
            tokens.push(TOOL_CALLS_SECTION_END_ID);
        }
    } else if message.role == "tool" {
        let tool_call_id = message.tool_call_id.as_deref().unwrap_or("");
        let mut tool_text = format!("## Return of {tool_call_id}\n");
        if let Some(content) = &message.content {
            tool_text.push_str(content);
        }
        encode_content_into(tool_text.as_str(), tokenizer, tokens);
    } else if let Some(content) = &message.content {
        encode_content_into(content.as_str(), tokenizer, tokens);
    }

    tokens.push(IM_END_ID);
    Ok(())
}

fn encode_single_message_k25_vec(
    message: &Message,
    tokenizer: &Tokenizer,
    is_history: bool,
    live_reasoning: bool,
) -> Result<Vec<u32>, EncodeMessagesError> {
    let mut tokens = Vec::with_capacity(32);
    encode_single_message_k25(message, tokenizer, &mut tokens, is_history, live_reasoning)?;
    Ok(tokens)
}

fn encode_tools_prefix_k25(tools: &[Value], tokenizer: &Tokenizer, tokens: &mut Vec<u32>) {
    // The template gates the whole message on `{%- if tools -%}`, so an empty
    // list declares nothing rather than declaring an empty namespace.
    if tools.is_empty() {
        return;
    }
    tokens.push(IM_SYSTEM_ID);
    tokenizer.encode_text_into("tool_declare", tokens);
    tokens.push(IM_MIDDLE_ID);
    tokenizer.encode_text_into(&tool_declaration_body(tools), tokens);
    tokens.push(IM_END_ID);
}

fn encode_generation_prompt_k25(tokenizer: &Tokenizer, tokens: &mut Vec<u32>, thinking: bool) {
    tokens.push(IM_ASSISTANT_ID);
    tokenizer.encode_text_into("assistant", tokens);
    tokens.push(IM_MIDDLE_ID);
    tokens.push(THINK_ID);
    if !thinking {
        tokens.push(THINK_END_ID); // immediately close to skip reasoning
    }
}

/// Tokenize messages using K2.5 direct emission (for golden test comparison).
/// Unlike K2, K2.5 does NOT inject a default system prompt when the message
/// list lacks a system message — the HF chat template emits messages as-is.
pub fn tokenize_messages_direct_k25(
    messages: &[Message],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
    thinking: bool,
) -> Result<Vec<u32>, EncodeMessagesError> {
    let tokenizer = kimi_k2_mod();
    let mut tokens = Vec::new();

    if let Some(tools) = tools {
        encode_tools_prefix_k25(tools, tokenizer, &mut tokens);
    }

    let split_idx = last_non_tool_call_assistant_idx(messages);

    for (index, message) in messages.iter().enumerate() {
        let is_history = split_idx.is_some_and(|idx| index <= idx);
        encode_single_message_k25(message, tokenizer, &mut tokens, is_history, thinking)?;
    }

    if add_generation_prompt {
        encode_generation_prompt_k25(tokenizer, &mut tokens, thinking);
    }

    Ok(tokens)
}

/// Borrowed view of a Kimi K2.5 message for zero-copy hashing and cache lookup.
///
/// On cache hit, avoids owned `String` allocations for message fields.
/// Hashing tool-call arguments may still allocate via JSON serialization.
/// On cache miss, use [`MessageRef::to_owned_message`] to produce the
/// `Message` needed for encoding.
#[derive(Debug, Clone, Copy)]
pub struct MessageRef<'a> {
    pub role: &'a str,
    pub content: Option<&'a str>,
    pub name: Option<&'a str>,
    pub reasoning_content: Option<&'a str>,
    pub tool_calls: Option<&'a [ToolCallInput]>,
    pub tool_call_id: Option<&'a str>,
}

impl<'a> MessageRef<'a> {
    /// Compute the same hash as `hash_message_k25` with the given `is_history`
    /// and `live_reasoning` flags.
    pub fn hash(&self, is_history: bool, live_reasoning: bool) -> u64 {
        hash_from_parts_k25(
            self.role,
            self.content,
            self.reasoning_content,
            self.name,
            self.tool_call_id,
            self.tool_calls,
            is_history,
            live_reasoning,
        )
    }

    /// Convert to an owned `Message` (allocates). Only needed for cache misses.
    pub fn to_owned_message(&self) -> Message {
        Message {
            role: self.role.to_string(),
            content: self.content.map(|s| s.to_string()),
            name: self.name.map(|s| s.to_string()),
            reasoning_content: self.reasoning_content.map(|s| s.to_string()),
            tool_calls: self.tool_calls.map(|tc| tc.to_vec()),
            tool_call_id: self.tool_call_id.map(|s| s.to_string()),
        }
    }

    /// Borrow from an owned `Message`.
    pub fn from_message(msg: &'a Message) -> Self {
        MessageRef {
            role: &msg.role,
            content: msg.content.as_deref(),
            name: msg.name.as_deref(),
            reasoning_content: msg.reasoning_content.as_deref(),
            tool_calls: msg.tool_calls.as_deref(),
            tool_call_id: msg.tool_call_id.as_deref(),
        }
    }
}

fn last_non_tool_call_assistant_idx_refs(refs: &[MessageRef<'_>]) -> Option<usize> {
    refs.iter()
        .rposition(|r| r.role == "assistant" && r.tool_calls.is_none_or(|tc| tc.is_empty()))
}

/// Request-wide derived state for a Kimi K2.5 encode. `split_idx` is the last
/// non-tool-call assistant message; messages at or before it are history (their
/// reasoning is suppressed). `live_reasoning` gates reasoning emission for the
/// live suffix, and `thinking` whether the generation prompt leaves the think
/// block open. `tools` is borrowed for the prefix slot.
pub struct K25Plan<'a> {
    split_idx: Option<usize>,
    live_reasoning: bool,
    thinking: bool,
    tools: Option<&'a [Value]>,
    /// Per-message tool-call hash, computed once here and reused by verify and
    /// the entry store rather than re-serialized at each site. Empty when
    /// no message carries tool calls; [`tc_hash`](Self::tc_hash) then yields the
    /// shared no-tool-calls hash without this allocation.
    tc_hashes: Vec<u64>,
}

/// The per-process-seeded value `hash_tool_calls_k25(None)` produces, cached so
/// the common no-tool-calls turn substitutes it (via [`tc_hash_at`]) instead of
/// allocating and filling a per-message hash vector with it.
fn none_tool_calls_hash_k25() -> u64 {
    static H: OnceLock<u64> = OnceLock::new();
    *H.get_or_init(|| hash_tool_calls_k25(None))
}

/// Per-message tool-call hashes for a request, or an empty vec when no message
/// carries tool calls (`is_some`, not non-empty: an explicit empty list hashes
/// differently from absent). [`tc_hash_at`] substitutes the shared no-tool-calls
/// value for the empty case. Takes the per-message tool calls rather than the
/// refs themselves because K3 hashes identically over a `MessageRef` of its own.
pub(crate) fn tc_hashes<'a>(
    tool_calls: impl Iterator<Item = Option<&'a [ToolCallInput]>> + Clone,
) -> Vec<u64> {
    if tool_calls.clone().any(|tc| tc.is_some()) {
        tool_calls.map(hash_tool_calls_k25).collect()
    } else {
        Vec::new()
    }
}

/// Tool-call hash for keyed message `i`. An empty `tc_hashes` means the request
/// had no tool calls, so the hash is the same no-tool-calls value
/// `hash_tool_calls_k25(None)` would have stored in every slot.
pub(crate) fn tc_hash_at(tc_hashes: &[u64], i: usize) -> u64 {
    tc_hashes
        .get(i)
        .copied()
        .unwrap_or_else(none_tool_calls_hash_k25)
}

fn tc_hashes_for_refs(refs: &[MessageRef<'_>]) -> Vec<u64> {
    tc_hashes(refs.iter().map(|r| r.tool_calls))
}

impl K25Plan<'_> {
    fn is_history(&self, i: usize) -> bool {
        self.split_idx.is_some_and(|idx| i <= idx)
    }

    fn tc_hash(&self, i: usize) -> u64 {
        tc_hash_at(&self.tc_hashes, i)
    }
}

/// Emit the shared Kimi tool-schema prefix into the assembler's prefix-cache
/// slot. Generic over the framing because the K2.5 and K2.7 assemblers are
/// distinct `Assembler<F>` types that build the identical TypeScript prefix.
/// The whole slice is serialized once for the cache key (the array JSON encodes
/// count + per-tool structure); the key never affects token output.
fn push_kimi_tools_prefix<F: PerMessageFraming>(a: &mut Assembler<'_, '_, F>, tools: &[Value]) {
    let tools_hash = {
        let mut h = cache_hasher();
        serde_json::to_string(tools)
            .unwrap_or_default()
            .hash(&mut h);
        h.finish()
    };
    a.push_prefix(tools_hash, || {
        let mut t = Vec::new();
        encode_tools_prefix_k25(tools, kimi_k2_mod(), &mut t);
        t
    });
}

/// Which checkpoint's template a K2.5-framed encoder reproduces. K2.6 ships
/// K2.5's template plus `preserve_thinking`, and with that kwarg unset the two
/// render identically.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Flavor {
    #[default]
    K25,
    K26,
}

impl Flavor {
    /// The flavor the family registry's match rule for `model` names.
    pub fn detect(model: &str) -> Self {
        match FamilySpec::detect(model) {
            Some((_, "kimi-k2.6")) => Flavor::K26,
            _ => Flavor::K25,
        }
    }
}

/// Kimi K2.5 per-message framing: full framed tokens per message, a tool-schema
/// prefix slot, and history/thinking-gated reasoning emission. No default system
/// prompt (unlike K2).
#[derive(Debug, Clone, Copy, Default)]
pub struct KimiK25Framing {
    flavor: Flavor,
}

impl PerMessageFraming for KimiK25Framing {
    const FAMILY: &'static str = "kimi-k2.5";

    fn reasoning(&self) -> Option<ReasoningSpec> {
        Some(tokenizer_core::families::kimi_k25::KIMI_K25.reasoning)
    }
    type Entry = KimiK25CachedMessage;
    type Ref<'a> = MessageRef<'a>;
    type Plan<'a> = K25Plan<'a>;
    type Error = EncodeMessagesError;
    type Engine = Tokenizer;
    type Tc = ToolCallInput;

    fn engine(&self) -> &Self::Engine {
        kimi_k2_mod()
    }

    fn plan<'a>(
        &self,
        refs: &[MessageRef<'a>],
        tools: Option<&'a [Value]>,
        kwargs: Option<&JsonMap<String, Value>>,
    ) -> Result<K25Plan<'a>, EncodeMessagesError> {
        let kwarg = |key: &str| kwargs.and_then(|m| m.get(key));
        // The template tests `thinking is false`, which only the boolean
        // passes, so a string "false" or a 0 leaves thinking on. By the time
        // kwargs reach here the family's declared contract has already turned
        // a client's `reasoning_effort` into this key, and the orchestrator
        // mirrors vLLM's `enable_thinking` into it. The public
        // encode_from_parts path injects its explicit flag through the same key.
        let thinking = kwarg(keys::THINKING) != Some(&Value::Bool(false));
        // K2.6 tests `preserve_thinking` two ways: a truthy value keeps every
        // turn's reasoning (`if not preserve_thinking`), and a live turn drops
        // its reasoning only when the kwarg `is false` as well as `thinking`.
        // Unset defaults to false; `null` is neither, so it splits the history
        // and still keeps live reasoning.
        let preserve = match self.flavor {
            Flavor::K25 => None,
            Flavor::K26 => kwarg(keys::PRESERVE_THINKING),
        };
        let keeps_history = preserve.is_some_and(python_truthy);
        let preserve_is_false = preserve.is_none_or(|value| *value == Value::Bool(false));
        Ok(K25Plan {
            split_idx: if keeps_history {
                None
            } else {
                last_non_tool_call_assistant_idx_refs(refs)
            },
            live_reasoning: thinking || !preserve_is_false,
            thinking,
            tools,
            tc_hashes: tc_hashes_for_refs(refs),
        })
    }

    fn keyed_len(&self, refs: &[MessageRef<'_>], _plan: &K25Plan<'_>) -> usize {
        refs.len()
    }

    fn key(&self, i: usize, refs: &[MessageRef<'_>], plan: &K25Plan<'_>) -> u64 {
        refs[i].hash(plan.is_history(i), plan.live_reasoning)
    }

    fn verify(
        &self,
        i: usize,
        refs: &[MessageRef<'_>],
        plan: &K25Plan<'_>,
        entry: &KimiK25CachedMessage,
    ) -> bool {
        let r = refs[i];
        entry.matches(
            r.role,
            r.content.unwrap_or(""),
            r.reasoning_content.unwrap_or(""),
            r.name.unwrap_or(""),
            r.tool_call_id.unwrap_or(""),
            plan.tc_hash(i),
            plan.is_history(i),
            plan.live_reasoning,
        )
    }

    fn content_len(&self, i: usize, refs: &[MessageRef<'_>], _plan: &K25Plan<'_>) -> usize {
        refs[i].content.map_or(0, str::len)
    }

    fn encode_entry(
        &self,
        i: usize,
        refs: &[MessageRef<'_>],
        plan: &K25Plan<'_>,
    ) -> Result<KimiK25CachedMessage, EncodeMessagesError> {
        let is_history = plan.is_history(i);
        let msg = refs[i].to_owned_message();
        let tokens =
            encode_single_message_k25_vec(&msg, kimi_k2_mod(), is_history, plan.live_reasoning)?;
        Ok(KimiK25CachedMessage {
            role: msg.role,
            content: msg.content.unwrap_or_default(),
            reasoning_content: msg.reasoning_content.unwrap_or_default(),
            name: msg.name.unwrap_or_default(),
            tool_call_id: msg.tool_call_id.unwrap_or_default(),
            tool_calls_hash: plan.tc_hash(i),
            is_history,
            live_reasoning: plan.live_reasoning,
            tokens,
        })
    }

    fn prefix(&self, a: &mut Assembler<'_, '_, KimiK25Framing>, plan: &K25Plan<'_>) {
        if let Some(tools) = plan.tools {
            push_kimi_tools_prefix(a, tools);
        }
    }

    fn assemble(
        &self,
        a: &mut Assembler<'_, '_, KimiK25Framing>,
        refs: &[MessageRef<'_>],
        plan: &K25Plan<'_>,
        add_generation_prompt: bool,
    ) {
        for index in 0..refs.len() {
            a.push_cached(index);
        }

        if add_generation_prompt {
            // Generation prompt: open the assistant turn and the think block,
            // immediately closing it when thinking is disabled (skip reasoning).
            a.push(IM_ASSISTANT_ID);
            a.encode_raw("assistant");
            a.push(IM_MIDDLE_ID);
            a.push(THINK_ID);
            if !plan.thinking {
                a.push(THINK_END_ID);
            }
        }
    }

    fn raw_tc_to_owned(raw: &RawMessage<'_>) -> Option<Vec<ToolCallInput>> {
        raw_tool_calls_to_owned(raw)
    }

    fn ref_from_raw<'a>(
        raw: &'a RawMessage<'a>,
        content: Option<&'a str>,
        tool_calls: Option<&'a [ToolCallInput]>,
    ) -> MessageRef<'a> {
        MessageRef {
            role: raw.role,
            content,
            name: raw.name,
            reasoning_content: raw.reasoning_content,
            tool_calls,
            tool_call_id: raw.tool_call_id,
        }
    }

    fn decode_raw_tokens(&self, tokens: &[u32]) -> Vec<u8> {
        // Decode through K2.5's own vocab (media/think specials at 163602-163607),
        // matching the StreamDecode seam and the encode side rather than K2's
        // vocab. K2.5's tokenizer owns its special-token decode quirks
        // (media/think preservation and HF-compatible think-marker spacing).
        kimi_k25().decode_with(tokens, true).into_bytes()
    }

    fn decode_result(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
    ) -> tokenizer_core::DecodeResult {
        kimi_k25().decode_result(tokens, skip_special_tokens)
    }
}

/// Kimi K2.5 chat encoder composing the shared per-message cache shell. Not
/// thread-safe per instance — callers pool instances and round-robin.
pub type KimiK25 = PerMessageEncoder<KimiK25Framing>;

impl PerMessageEncoder<KimiK25Framing> {
    pub fn new() -> Self {
        Self::new_with_config(Config::default())
    }

    pub fn new_with_config(config: Config) -> Self {
        PerMessageEncoder::from_framing(KimiK25Framing::default(), config)
    }

    /// Selects which checkpoint's template this encoder reproduces. The
    /// dispatch layer picks it from the model name; direct callers get K2.5.
    pub fn with_flavor(mut self, flavor: Flavor) -> Self {
        self.framing.flavor = flavor;
        self
    }

    pub fn encode_messages_ref(
        &mut self,
        messages: &[Message],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        thinking: bool,
    ) -> Result<&[u32], EncodeMessagesError> {
        let refs: Vec<MessageRef<'_>> = messages.iter().map(MessageRef::from_message).collect();
        self.encode_from_parts(&refs, tools, add_generation_prompt, thinking)
    }

    pub fn encode_messages(
        &mut self,
        messages: &[Message],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        thinking: bool,
    ) -> Result<Vec<u32>, EncodeMessagesError> {
        self.encode_messages_ref(messages, tools, add_generation_prompt, thinking)
            .map(|s| s.to_vec())
    }

    /// Encode from borrowed `MessageRef`s. Zero-allocation on the cache-hit path:
    /// hashes come from borrowed `&str` fields and only cache-miss messages are
    /// converted to owned `Message` for encoding. The explicit `thinking` flag is
    /// passed to the framing through the canonical `chat_template_kwargs["thinking"]`
    /// key it reads in [`plan`](KimiK25Framing::plan).
    pub fn encode_from_parts(
        &mut self,
        refs: &[MessageRef<'_>],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        thinking: bool,
    ) -> Result<&[u32], EncodeMessagesError> {
        let mut kwargs = JsonMap::new();
        kwargs.insert("thinking".to_string(), Value::Bool(thinking));
        self.encode_core(refs, tools, add_generation_prompt, Some(&kwargs))
    }
}

impl Default for PerMessageEncoder<KimiK25Framing> {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Kimi K2.7-Code: same vocab + specials as K2.5, simpler framing
// ---------------------------------------------------------------------------

/// K2.7-Code direct-emission reference, anchoring the cached encoder in the
/// golden tests below. See [`KimiK27Framing`] for the framing it reproduces.
pub fn tokenize_messages_direct_k27(
    messages: &[Message],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
) -> Result<Vec<u32>, EncodeMessagesError> {
    let tokenizer = kimi_k2_mod();
    let mut tokens = Vec::new();
    if let Some(tools) = tools {
        encode_tools_prefix_k25(tools, tokenizer, &mut tokens);
    }
    for message in messages {
        encode_single_message_k25(message, tokenizer, &mut tokens, false, true)?;
    }
    if add_generation_prompt {
        encode_generation_prompt_k25(tokenizer, &mut tokens, true);
    }
    Ok(tokens)
}

/// Kimi K2.7-Code per-message framing. K2.7-Code shares K2.5's BPE and special
/// tokens (verified: byte-identical `tiktoken.model` and `added_tokens`) but its
/// chat template drops K2.5's history/suffix split and `thinking` gate: every
/// assistant turn emits `<think>{reasoning}</think>` and the generation prompt
/// always opens `<think>`. That is the K2.5 framing with `split_idx = None` and
/// reasoning always on, so it wraps a [`KimiK25Framing`] for the per-message
/// encode, cache entry, and decode; only the family id, the plan, and the
/// generation prompt differ. Parity with the K2.7 template is pinned by the
/// golden tests below.
#[derive(Debug, Clone, Copy, Default)]
pub struct KimiK27Framing {
    k25: KimiK25Framing,
}

impl PerMessageFraming for KimiK27Framing {
    const FAMILY: &'static str = "kimi-k2.7";

    /// K2.7 always reasons and its template reads no reasoning kwarg, so it
    /// shares K2.5's vocabulary but not K2.5's `thinking` switch.
    fn reasoning(&self) -> Option<ReasoningSpec> {
        Some(ReasoningSpec::NONE)
    }
    type Entry = KimiK25CachedMessage;
    type Ref<'a> = MessageRef<'a>;
    type Plan<'a> = K25Plan<'a>;
    type Error = EncodeMessagesError;
    type Engine = Tokenizer;
    type Tc = ToolCallInput;

    fn engine(&self) -> &Self::Engine {
        self.k25.engine()
    }

    fn plan<'a>(
        &self,
        refs: &[MessageRef<'a>],
        tools: Option<&'a [Value]>,
        _kwargs: Option<&JsonMap<String, Value>>,
    ) -> Result<K25Plan<'a>, EncodeMessagesError> {
        // K2.7 has no history split and no `thinking` switch: every turn is live
        // (split_idx: None) and reasoning is always emitted.
        Ok(K25Plan {
            split_idx: None,
            live_reasoning: true,
            thinking: true,
            tools,
            tc_hashes: tc_hashes_for_refs(refs),
        })
    }

    fn keyed_len(&self, refs: &[MessageRef<'_>], plan: &K25Plan<'_>) -> usize {
        self.k25.keyed_len(refs, plan)
    }

    fn key(&self, i: usize, refs: &[MessageRef<'_>], plan: &K25Plan<'_>) -> u64 {
        self.k25.key(i, refs, plan)
    }

    fn verify(
        &self,
        i: usize,
        refs: &[MessageRef<'_>],
        plan: &K25Plan<'_>,
        entry: &KimiK25CachedMessage,
    ) -> bool {
        self.k25.verify(i, refs, plan, entry)
    }

    fn content_len(&self, i: usize, refs: &[MessageRef<'_>], plan: &K25Plan<'_>) -> usize {
        self.k25.content_len(i, refs, plan)
    }

    fn encode_entry(
        &self,
        i: usize,
        refs: &[MessageRef<'_>],
        plan: &K25Plan<'_>,
    ) -> Result<KimiK25CachedMessage, EncodeMessagesError> {
        self.k25.encode_entry(i, refs, plan)
    }

    fn prefix(&self, a: &mut Assembler<'_, '_, KimiK27Framing>, plan: &K25Plan<'_>) {
        if let Some(tools) = plan.tools {
            push_kimi_tools_prefix(a, tools);
        }
    }

    fn assemble(
        &self,
        a: &mut Assembler<'_, '_, KimiK27Framing>,
        refs: &[MessageRef<'_>],
        _plan: &K25Plan<'_>,
        add_generation_prompt: bool,
    ) {
        for index in 0..refs.len() {
            a.push_cached(index);
        }
        if add_generation_prompt {
            // K2.7 always opens the think block (no `thinking`-gated close).
            a.push(IM_ASSISTANT_ID);
            a.encode_raw("assistant");
            a.push(IM_MIDDLE_ID);
            a.push(THINK_ID);
        }
    }

    fn raw_tc_to_owned(raw: &RawMessage<'_>) -> Option<Vec<ToolCallInput>> {
        KimiK25Framing::raw_tc_to_owned(raw)
    }

    fn ref_from_raw<'a>(
        raw: &'a RawMessage<'a>,
        content: Option<&'a str>,
        tool_calls: Option<&'a [ToolCallInput]>,
    ) -> MessageRef<'a> {
        KimiK25Framing::ref_from_raw(raw, content, tool_calls)
    }

    fn decode_raw_tokens(&self, tokens: &[u32]) -> Vec<u8> {
        self.k25.decode_raw_tokens(tokens)
    }

    fn decode_result(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
    ) -> tokenizer_core::DecodeResult {
        self.k25.decode_result(tokens, skip_special_tokens)
    }
}

/// Kimi K2.7-Code chat encoder composing the shared per-message cache shell. Not
/// thread-safe per instance — callers pool instances and round-robin.
pub type KimiK27 = PerMessageEncoder<KimiK27Framing>;

impl PerMessageEncoder<KimiK27Framing> {
    pub fn new() -> Self {
        Self::new_with_config(Config::default())
    }

    pub fn new_with_config(config: Config) -> Self {
        PerMessageEncoder::from_framing(KimiK27Framing::default(), config)
    }

    pub fn encode_messages_ref(
        &mut self,
        messages: &[Message],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
    ) -> Result<&[u32], EncodeMessagesError> {
        let refs: Vec<MessageRef<'_>> = messages.iter().map(MessageRef::from_message).collect();
        self.encode_core(&refs, tools, add_generation_prompt, None)
    }

    pub fn encode_messages(
        &mut self,
        messages: &[Message],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>, EncodeMessagesError> {
        self.encode_messages_ref(messages, tools, add_generation_prompt)
            .map(|s| s.to_vec())
    }
}

impl Default for PerMessageEncoder<KimiK27Framing> {
    fn default() -> Self {
        Self::new()
    }
}

// Golden parity tests compare the cached encoder against the direct emission
// path defined above. Both share the same encode_single_message_k25 function,
// so these tests verify that caching doesn't corrupt output but cannot detect
// bugs in the underlying encoding logic. Independent verification against
// HuggingFace AutoTokenizer is done in CLIN-915 (fuzz testing).
#[cfg(test)]
mod tests {
    use super::*;

    fn basic_messages() -> Vec<Message> {
        vec![
            Message::new("user", "Hello"),
            Message::new("assistant", "Hi there!"),
            Message::new("user", "How are you?"),
        ]
    }

    fn system_messages() -> Vec<Message> {
        vec![
            Message::new("system", "You are a helpful assistant."),
            Message::new("user", "Hello"),
        ]
    }

    #[test]
    fn test_golden_parity_basic() {
        let messages = basic_messages();
        let expected = tokenize_messages_direct_k25(&messages, None, true, false).unwrap();
        let mut encoder = KimiK25::new();
        let actual = encoder
            .encode_messages(&messages, None, true, false)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_golden_parity_system() {
        let messages = system_messages();
        let expected = tokenize_messages_direct_k25(&messages, None, true, false).unwrap();
        let mut encoder = KimiK25::new();
        let actual = encoder
            .encode_messages(&messages, None, true, false)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_golden_parity_no_gen_prompt() {
        let messages = basic_messages();
        let expected = tokenize_messages_direct_k25(&messages, None, false, false).unwrap();
        let mut encoder = KimiK25::new();
        let actual = encoder
            .encode_messages(&messages, None, false, false)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_golden_parity_with_reasoning() {
        let messages = vec![
            Message::new("user", "What is 2+2?"),
            Message {
                role: "assistant".into(),
                content: Some("4".into()),
                reasoning_content: Some("Let me think... 2+2=4".into()),
                ..Default::default()
            },
            Message::new("user", "And 3+3?"),
        ];
        let expected = tokenize_messages_direct_k25(&messages, None, true, false).unwrap();
        let mut encoder = KimiK25::new();
        let actual = encoder
            .encode_messages(&messages, None, true, false)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_golden_parity_history_suffix_split() {
        // First assistant is history (empty think), second is suffix (has reasoning)
        let messages = vec![
            Message::new("user", "Hello"),
            Message {
                role: "assistant".into(),
                content: Some("Hi!".into()),
                reasoning_content: Some("Greeting".into()),
                ..Default::default()
            },
            Message::new("user", "What is 2+2?"),
            Message {
                role: "assistant".into(),
                content: Some("4".into()),
                reasoning_content: Some("Simple math".into()),
                ..Default::default()
            },
        ];
        let expected = tokenize_messages_direct_k25(&messages, None, true, false).unwrap();
        let mut encoder = KimiK25::new();
        let actual = encoder
            .encode_messages(&messages, None, true, false)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_golden_parity_with_tools() {
        let messages = basic_messages();
        let tools: Vec<Value> = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather info",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"}
                    },
                    "required": ["city"]
                }
            }
        })];
        let expected = tokenize_messages_direct_k25(&messages, Some(&tools), true, false).unwrap();
        let mut encoder = KimiK25::new();
        let actual = encoder
            .encode_messages(&messages, Some(&tools), true, false)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_golden_parity_tool_calls() {
        let messages = vec![
            Message::new("user", "What's the weather?"),
            Message {
                role: "assistant".into(),
                content: None,
                reasoning_content: Some("I should check the weather".into()),
                tool_calls: Some(vec![ToolCallInput {
                    id: Some("call_1".into()),
                    function: FunctionCallInput {
                        name: Some("get_weather".into()),
                        arguments: Some(serde_json::json!({"city": "SF"})),
                    },
                }]),
                ..Default::default()
            },
            Message {
                role: "tool".into(),
                content: Some("72F and sunny".into()),
                tool_call_id: Some("call_1".into()),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                content: Some("It's 72F and sunny in SF!".into()),
                reasoning_content: Some("Got the result".into()),
                ..Default::default()
            },
        ];
        let expected = tokenize_messages_direct_k25(&messages, None, true, false).unwrap();
        let mut encoder = KimiK25::new();
        let actual = encoder
            .encode_messages(&messages, None, true, false)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_decode_raw_uses_k25_vocab_consistent_with_stream() {
        use tokenizer_core::incremental::IncrementalDecoder;

        use crate::ChatTokenizer;

        // decode_raw decodes through the K2.5 vocab, the same one the
        // StreamDecode seam uses; the two seams agree over a sequence carrying a
        // K2.5-specific special id (163606 = <think>). At skip=true the id is
        // skipped either way, so this pins seam consistency.
        let fam = crate::dispatch::for_model(
            "moonshotai/Kimi-K2.5",
            Config::default(),
            crate::dispatch::BuildMode::Auto,
        )
        .expect("K2.5 builds");
        let mut ids = kimi_k25().encode("the answer is 42", None);
        ids.insert(0, 163606);
        let whole = String::from_utf8(fam.decode_raw(&ids).unwrap()).unwrap();
        let mut dec = IncrementalDecoder::new(&[], true);
        let mut stream = String::new();
        for &id in &ids {
            stream.push_str(&dec.step(&fam, id));
        }
        stream.push_str(&dec.finish(&fam));
        assert_eq!(
            whole, stream,
            "whole-sequence and streaming decode must agree"
        );
    }

    #[test]
    fn test_cache_on_equals_cache_off() {
        let messages = basic_messages();
        let mut on = KimiK25::new();
        let mut off = KimiK25::new_with_config(Config {
            enable_cache: false,
            ..Default::default()
        });
        let result_on = on.encode_messages(&messages, None, true, false).unwrap();
        let result_off = off.encode_messages(&messages, None, true, false).unwrap();
        assert_eq!(result_on, result_off);
    }

    #[test]
    fn test_oversized_cache_entry_not_dropped() {
        let messages = basic_messages();
        let mut constrained = KimiK25::new_with_config(Config {
            cache_memory_limit: 1,
            ..Default::default()
        });
        let mut off = KimiK25::new_with_config(Config {
            enable_cache: false,
            ..Default::default()
        });

        let result_constrained = constrained
            .encode_messages(&messages, None, true, false)
            .unwrap();
        let result_off = off.encode_messages(&messages, None, true, false).unwrap();
        assert_eq!(result_constrained, result_off);
    }

    #[test]
    fn test_think_tokens_are_special_ids() {
        let messages = vec![
            Message::new("user", "Hello"),
            Message::new("assistant", "Hi"),
        ];
        let tokens = tokenize_messages_direct_k25(&messages, None, true, false).unwrap();
        assert!(tokens.contains(&THINK_ID));
        assert!(tokens.contains(&THINK_END_ID));
    }

    const TOOL_GOLDENS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/kimi_k25_tool_goldens.json"
    ));

    fn tool_goldens() -> Vec<Value> {
        serde_json::from_str(TOOL_GOLDENS).expect("valid goldens json")
    }

    fn golden_tools(case: &Value) -> &[Value] {
        case["tools"].as_array().expect("golden tools are an array")
    }

    // Offline guard for the JSON-Schema-to-TypeScript language K2.5 renders its
    // tool declaration in, which `corpus.jsonl` cannot reach: every schema there
    // is a flat string property. Regenerated by
    // `testdata/oracle/gen_kimi_k25_tool_goldens.py`.
    #[test]
    fn k25_tool_declaration_parity_vs_hf_goldens() {
        let cases = tool_goldens();
        assert!(cases.len() >= 29, "expected the full tool-schema set");
        for case in &cases {
            let name = case["name"].as_str().unwrap();
            let messages: Vec<Message> = serde_json::from_value(case["messages"].clone()).unwrap();
            let want: Vec<u32> = case["hf_ids"]
                .as_array()
                .unwrap_or_else(|| panic!("golden {name:?} has no hf_ids"))
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let got = KimiK25::new()
                .encode_messages(&messages, Some(golden_tools(case)), true, true)
                .unwrap_or_else(|e| panic!("K2.5 tool case {name:?} failed to encode: {e}"));
            assert_eq!(got, want, "K2.5 tool case {name:?} diverged from HF golden");
        }
    }

    // The ids above pin the bytes, but not which of the template's two branches
    // produced them, and the branches are far apart: one declares typed
    // functions, the other dumps the client's JSON. Each golden's name claims a
    // branch, so hold it to that claim.
    #[test]
    fn k25_tool_schemas_the_reference_refuses_are_declared_as_json() {
        let cases = tool_goldens();
        let mut refused = 0;
        for case in &cases {
            let tools = golden_tools(case);
            if tools.is_empty() {
                continue; // Declares nothing at all, so there is no body.
            }
            let name = case["name"].as_str().unwrap();
            let body = tool_declaration_body(tools);
            if name.starts_with("fallback_") {
                refused += 1;
                assert!(
                    body.starts_with('['),
                    "{name:?} claims the JSON branch but declared TypeScript: {body}"
                );
            } else {
                assert!(
                    body.starts_with("# Tools"),
                    "{name:?} claims a TypeScript declaration but fell back to JSON: {body}"
                );
            }
        }
        assert!(
            refused >= 7,
            "the refused schemas are the point of the `fallback_` goldens"
        );
    }

    #[test]
    fn test_tools_cache_reuse() {
        let tools: Vec<Value> = vec![serde_json::json!({
            "type": "function",
            "function": {"name": "foo", "parameters": {}}
        })];
        let messages = basic_messages();
        let mut encoder = KimiK25::new();

        let t1 = encoder
            .encode_messages(&messages, Some(&tools), true, false)
            .unwrap();
        let t2 = encoder
            .encode_messages(&messages, Some(&tools), true, false)
            .unwrap();
        assert_eq!(t1, t2);
    }

    // --- MessageRef / encode_from_parts tests ---

    #[test]
    fn test_hash_from_parts_k25_matches_hash_message_k25() {
        let messages = basic_messages();
        for (i, msg) in messages.iter().enumerate() {
            let is_history = i == 0; // arbitrary for testing
            let h_owned = hash_message_k25(msg, is_history, true);
            let h_ref = hash_from_parts_k25(
                &msg.role,
                msg.content.as_deref(),
                msg.reasoning_content.as_deref(),
                msg.name.as_deref(),
                msg.tool_call_id.as_deref(),
                msg.tool_calls.as_deref(),
                is_history,
                true,
            );
            assert_eq!(h_owned, h_ref, "hash mismatch for role={}", msg.role);
        }
    }

    #[test]
    fn test_thinking_flag_is_part_of_cache_key_for_suffix_assistant() {
        // A non-history assistant message (here a trailing tool-call assistant, so
        // `last_non_tool_call_assistant_idx` is None => is_history=false) carrying
        // reasoning_content tokenizes differently for thinking=true vs false
        // (`encode_single_message_k25` emits reasoning_content only when
        // `thinking && !is_history`). The per-message cache MUST key on `thinking`
        // in that case, otherwise a warm pooled encoder serves the thinking=true
        // tokens to a later thinking=false request — a silent wrong-token bug.
        let messages = vec![
            Message::new("user", "What's the weather?"),
            Message {
                role: "assistant".to_string(),
                content: Some("Let me check.".to_string()),
                reasoning_content: Some("The user wants weather; call the tool.".to_string()),
                tool_calls: Some(vec![ToolCallInput {
                    id: Some("call_1".to_string()),
                    function: FunctionCallInput {
                        name: Some("get_weather".to_string()),
                        arguments: Some(serde_json::Value::String(r#"{"city":"SF"}"#.to_string())),
                    },
                }]),
                ..Default::default()
            },
        ];

        // add_generation_prompt=false isolates the per-message cache from the
        // generation-prompt suffix (which also varies with `thinking`).
        let mut warm = KimiK25::new();
        let t_think = warm.encode_messages(&messages, None, false, true).unwrap();
        let t_nothink = warm.encode_messages(&messages, None, false, false).unwrap(); // spellchecker:disable-line
        assert_ne!(
            t_think,
            t_nothink, // spellchecker:disable-line
            "thinking flag must change the cached suffix-assistant tokens (stale-cache bug)"
        );

        // No staleness: warm-cache results must equal a cold encoder for each flag.
        let mut cold_nothink = KimiK25::new(); // spellchecker:disable-line
        assert_eq!(
            t_nothink, // spellchecker:disable-line
            cold_nothink // spellchecker:disable-line
                .encode_messages(&messages, None, false, false)
                .unwrap(),
            "warm thinking=false must match a cold encoder"
        );
        let mut cold_think = KimiK25::new();
        assert_eq!(
            t_think,
            cold_think
                .encode_messages(&messages, None, false, true)
                .unwrap(),
            "warm thinking=true must match a cold encoder"
        );
    }

    #[test]
    fn test_is_history_flag_is_part_of_cache_key_across_messages() {
        // is_history is derived from OTHER messages (the split index = the last
        // non-tool-call assistant), not from a message in isolation: a tool-call
        // assistant is the live suffix (reasoning emitted) until a later
        // non-tool-call assistant turns it into history (reasoning suppressed).
        // That cross-message flag must be folded into the per-message cache
        // identity, or a warm pooled encoder serves the suffix tokens to a later
        // request where the same message is now history. This pins the
        // "the Plan is the cross-message escape hatch" boundary.
        let tc_assistant = || Message {
            role: "assistant".to_string(),
            content: Some("Let me check.".to_string()),
            reasoning_content: Some("call the weather tool".to_string()),
            tool_calls: Some(vec![ToolCallInput {
                id: Some("c1".to_string()),
                function: FunctionCallInput {
                    name: Some("get_weather".to_string()),
                    arguments: Some(serde_json::Value::String(r#"{"city":"SF"}"#.to_string())),
                },
            }]),
            ..Default::default()
        };
        // Suffix: the tool-call assistant is the last assistant -> is_history=false.
        let suffix = vec![Message::new("user", "weather?"), tc_assistant()];
        // History: a later non-tool-call assistant makes the same tool-call
        // assistant message history -> is_history=true.
        let history = vec![
            Message::new("user", "weather?"),
            tc_assistant(),
            Message::new("user", "thanks"),
            Message::new("assistant", "You're welcome."),
        ];

        // add_generation_prompt=false isolates the per-message cache from the
        // generation-prompt suffix.
        let mut warm = KimiK25::new();
        let t_suffix = warm.encode_messages(&suffix, None, false, true).unwrap();
        let t_history = warm.encode_messages(&history, None, false, true).unwrap();

        // No staleness: each warm result must match a cold encoder. If is_history
        // dropped out of the cache identity, the warm second call would serve the
        // first call's tokens for the shared tool-call assistant and diverge.
        let mut cold_suffix = KimiK25::new();
        assert_eq!(
            t_suffix,
            cold_suffix
                .encode_messages(&suffix, None, false, true)
                .unwrap(),
            "warm suffix encode must match a cold encoder"
        );
        let mut cold_history = KimiK25::new();
        assert_eq!(
            t_history,
            cold_history
                .encode_messages(&history, None, false, true)
                .unwrap(),
            "warm history encode must match a cold encoder (is_history is part of the key)"
        );
    }

    #[test]
    fn test_encode_from_parts_matches_encode_messages() {
        let messages = basic_messages();
        let refs: Vec<MessageRef<'_>> = messages.iter().map(MessageRef::from_message).collect();

        let mut enc_owned = KimiK25::new();
        let expected = enc_owned
            .encode_messages(&messages, None, true, false)
            .unwrap();

        let mut enc_ref = KimiK25::new();
        let actual = enc_ref
            .encode_from_parts(&refs, None, true, false)
            .unwrap()
            .to_vec();

        assert_eq!(actual, expected);
    }

    #[test]
    fn test_encode_from_parts_with_reasoning() {
        let messages = vec![
            Message::new("user", "What is 2+2?"),
            Message {
                role: "assistant".into(),
                content: Some("4".into()),
                reasoning_content: Some("Let me think... 2+2=4".into()),
                ..Default::default()
            },
            Message::new("user", "And 3+3?"),
        ];
        let refs: Vec<MessageRef<'_>> = messages.iter().map(MessageRef::from_message).collect();

        let mut enc_owned = KimiK25::new();
        let expected = enc_owned
            .encode_messages(&messages, None, true, false)
            .unwrap();

        let mut enc_ref = KimiK25::new();
        let actual = enc_ref
            .encode_from_parts(&refs, None, true, false)
            .unwrap()
            .to_vec();

        assert_eq!(actual, expected);
    }

    /// The template renders `name or role`, so an empty name is no name.
    #[test]
    fn an_empty_name_renders_the_role() {
        let named = |name: Option<&str>| {
            let mut message = Message::new("user", "Hello");
            message.name = name.map(str::to_owned);
            KimiK25::new()
                .encode_messages(&[message], None, true, true)
                .unwrap()
        };
        assert_eq!(named(Some("")), named(None));
        assert_ne!(named(Some("alice")), named(None));
    }

    /// A role the template does not name renders as a system turn under that
    /// name, rather than failing the request.
    #[test]
    fn an_unknown_role_renders_as_a_system_turn() {
        let tok = kimi_k2_mod();
        let tokens = KimiK25::new()
            .encode_messages(&[Message::new("critic", "Be brief.")], None, false, true)
            .unwrap();
        let mut expected = vec![IM_SYSTEM_ID];
        tok.encode_text_into("critic", &mut expected);
        expected.push(IM_MIDDLE_ID);
        tok.encode_text_into("Be brief.", &mut expected);
        expected.push(IM_END_ID);
        assert_eq!(tokens, expected);
    }

    #[test]
    fn k26_is_detected_from_the_registry_match() {
        for model in [
            "moonshotai/Kimi-K2.6",
            "nvidia/Kimi-K2.6-NVFP4",
            "kimi-k2-6",
            "kimi-k26",
        ] {
            assert_eq!(Flavor::detect(model), Flavor::K26, "{model}");
        }
        for model in [
            "moonshotai/Kimi-K2.5",
            "nvidia/Kimi-K2.5-NVFP4",
            "kimi-k25",
            "gpt-oss",
        ] {
            assert_eq!(Flavor::detect(model), Flavor::K25, "{model}");
        }
    }

    /// `preserve_thinking` moves the history split and, with thinking off, the
    /// live-reasoning gate, so a warm encoder must never serve one setting's
    /// cached turns to another.
    #[test]
    fn k26_preserve_thinking_never_reuses_another_settings_entries() {
        let messages = [
            Message::new("user", "hi"),
            Message {
                role: "assistant".to_string(),
                content: Some("Hello!".to_string()),
                reasoning_content: Some("The user greets me.".to_string()),
                ..Default::default()
            },
            Message::new("user", "weather?"),
            Message {
                role: "assistant".to_string(),
                reasoning_content: Some("call the tool".to_string()),
                tool_calls: Some(vec![ToolCallInput {
                    id: Some("functions.get_weather:0".to_string()),
                    function: FunctionCallInput {
                        name: Some("get_weather".to_string()),
                        arguments: Some(serde_json::Value::String("{}".to_string())),
                    },
                }]),
                ..Default::default()
            },
            Message {
                role: "tool".to_string(),
                content: Some("sunny".to_string()),
                tool_call_id: Some("functions.get_weather:0".to_string()),
                ..Default::default()
            },
        ];
        let refs: Vec<MessageRef<'_>> = messages.iter().map(MessageRef::from_message).collect();
        let settings: Vec<JsonMap<String, Value>> = [
            serde_json::json!({}),
            serde_json::json!({"preserve_thinking": true}),
            serde_json::json!({"thinking": false}),
            serde_json::json!({"thinking": false, "preserve_thinking": null}),
            serde_json::json!({"thinking": false, "preserve_thinking": true}),
            serde_json::json!({"preserve_thinking": false}),
        ]
        .into_iter()
        .map(|value| value.as_object().expect("object").clone())
        .collect();
        let encode = |tok: &mut KimiK25, kwargs: &JsonMap<String, Value>| {
            tok.encode_core(&refs, None, false, Some(kwargs))
                .expect("encodes")
                .to_vec()
        };

        let mut warm = KimiK25::new().with_flavor(Flavor::K26);
        let mut distinct = std::collections::HashSet::new();
        for _ in 0..2 {
            for kwargs in &settings {
                let cold = encode(&mut KimiK25::new().with_flavor(Flavor::K26), kwargs);
                assert_eq!(encode(&mut warm, kwargs), cold, "{kwargs:?}");
                distinct.insert(cold);
            }
        }
        // With no generation prompt, `thinking` shows only on the live turn.
        // Unset, `false` and `null` keep just the live turn's reasoning (`null`
        // even with thinking off), a truthy value keeps both turns', and thinking
        // off with the kwarg unset keeps neither.
        assert_eq!(distinct.len(), 3, "the settings must reach the tokens");
    }

    #[test]
    fn test_encode_from_parts_warm_cache_zero_alloc() {
        let refs: Vec<MessageRef<'_>> = vec![
            MessageRef {
                role: "user",
                content: Some("Hello"),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
            MessageRef {
                role: "assistant",
                content: Some("Hi there!"),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
            MessageRef {
                role: "user",
                content: Some("How are you?"),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ];
        let mut encoder = KimiK25::new();

        // Cold call populates cache
        let cold = encoder
            .encode_from_parts(&refs, None, true, false)
            .unwrap()
            .to_vec();
        encoder.reset_stats();

        // Warm call should be all cache hits
        let warm = encoder
            .encode_from_parts(&refs, None, true, false)
            .unwrap()
            .to_vec();
        assert_eq!(cold, warm);
        assert_eq!(encoder.stats().cache_hits, 3);
        assert_eq!(encoder.stats().cache_misses, 0);
    }

    #[test]
    fn test_message_ref_from_message_roundtrip() {
        let messages = basic_messages();
        for msg in &messages {
            let r = MessageRef::from_message(msg);
            assert_eq!(r.role, msg.role);
            assert_eq!(r.content, msg.content.as_deref());
            assert_eq!(r.reasoning_content, msg.reasoning_content.as_deref());
        }
    }

    #[test]
    fn test_developer_role_does_not_error() {
        let dev_msgs = vec![
            Message::new("developer", "Be helpful."),
            Message::new("user", "Hello"),
        ];
        let mut encoder = KimiK25::new();
        let tokens = encoder
            .encode_messages(&dev_msgs, None, true, false)
            .unwrap();
        assert!(!tokens.is_empty());
        assert_eq!(tokens[0], IM_SYSTEM_ID);
    }

    #[test]
    fn test_developer_role_from_parts() {
        let dev_refs = vec![
            MessageRef {
                role: "developer",
                content: Some("Be helpful."),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
            MessageRef {
                role: "user",
                content: Some("Hello"),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ];
        let mut encoder = KimiK25::new();
        let tokens = encoder
            .encode_from_parts(&dev_refs, None, true, false)
            .unwrap()
            .to_vec();
        assert!(!tokens.is_empty());
        assert_eq!(tokens[0], IM_SYSTEM_ID);
    }

    #[test]
    fn test_tight_budget_eviction_does_not_drop_bodies() {
        // A cache_memory_limit small enough to evict every entry before assembly
        // must still reproduce the cache-disabled output (re-encode on miss).
        let messages = basic_messages();
        let mut off = KimiK25::new_with_config(Config {
            enable_cache: false,
            ..Default::default()
        });
        let correct = off.encode_messages(&messages, None, true, false).unwrap();
        let mut tight = KimiK25::new_with_config(Config {
            cache_memory_limit: 1,
            ..Default::default()
        });
        let got = tight.encode_messages(&messages, None, true, false).unwrap();
        assert_eq!(
            got, correct,
            "tight-budget eviction must not drop message bodies"
        );
    }

    #[test]
    fn test_cache_verify_distinguishes_different_tool_calls() {
        let msg_a = vec![
            Message::new("user", "Hello"),
            Message {
                role: "assistant".into(),
                content: Some("Sure".into()),
                tool_calls: Some(vec![ToolCallInput {
                    id: Some("call_a".into()),
                    function: FunctionCallInput {
                        name: Some("foo".into()),
                        arguments: Some(serde_json::json!({})),
                    },
                }]),
                ..Default::default()
            },
        ];
        let msg_b = vec![
            Message::new("user", "Hello"),
            Message {
                role: "assistant".into(),
                content: Some("Sure".into()),
                tool_calls: Some(vec![ToolCallInput {
                    id: Some("call_b".into()),
                    function: FunctionCallInput {
                        name: Some("bar".into()),
                        arguments: Some(serde_json::json!({})),
                    },
                }]),
                ..Default::default()
            },
        ];
        let mut encoder = KimiK25::new();
        let tokens_a = encoder.encode_messages(&msg_a, None, true, false).unwrap();
        let tokens_b = encoder.encode_messages(&msg_b, None, true, false).unwrap();
        assert_ne!(tokens_a, tokens_b);
    }

    // -----------------------------------------------------------------------
    // K2.7-Code: cached encoder matches the direct reference, and the framing
    // diverges from K2.5 (no history/suffix split).
    // -----------------------------------------------------------------------

    #[test]
    fn test_k27_golden_parity_basic() {
        let messages = basic_messages();
        let expected = tokenize_messages_direct_k27(&messages, None, true).unwrap();
        let actual = KimiK27::new()
            .encode_messages(&messages, None, true)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_k27_golden_parity_system_and_no_gen_prompt() {
        let messages = system_messages();
        let expected = tokenize_messages_direct_k27(&messages, None, false).unwrap();
        let actual = KimiK27::new()
            .encode_messages(&messages, None, false)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_k27_golden_parity_with_tools_and_tool_calls() {
        let tools: Vec<Value> = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather info",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "City name"}},
                    "required": ["city"]
                }
            }
        })];
        let messages = vec![
            Message::new("user", "What's the weather?"),
            Message {
                role: "assistant".into(),
                content: None,
                reasoning_content: Some("I should check the weather".into()),
                tool_calls: Some(vec![ToolCallInput {
                    id: Some("call_1".into()),
                    function: FunctionCallInput {
                        name: Some("get_weather".into()),
                        arguments: Some(serde_json::json!({"city": "SF"})),
                    },
                }]),
                ..Default::default()
            },
            Message {
                role: "tool".into(),
                content: Some("72F and sunny".into()),
                tool_call_id: Some("call_1".into()),
                ..Default::default()
            },
        ];
        let expected = tokenize_messages_direct_k27(&messages, Some(&tools), true).unwrap();
        let actual = KimiK27::new()
            .encode_messages(&messages, Some(&tools), true)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_k27_generation_prompt_leaves_think_open() {
        // K2.7 always opens <think> in the generation prompt and never closes it.
        let out = KimiK27::new()
            .encode_messages(&[Message::new("user", "hi")], None, true)
            .unwrap();
        assert_eq!(
            *out.last().unwrap(),
            THINK_ID,
            "K2.7 generation prompt ends with an open <think>"
        );
    }

    #[test]
    fn test_k27_has_no_history_split_unlike_k25() {
        // Two assistant turns, both carrying reasoning_content. K2.5 treats the
        // first as history and strips its reasoning to <think></think>; K2.7 has
        // no split and keeps every turn's reasoning, so its output is strictly
        // longer by the first turn's reasoning tokens.
        let messages = vec![
            Message::new("user", "Hello"),
            Message {
                role: "assistant".into(),
                content: Some("Hi!".into()),
                reasoning_content: Some("greeting".into()),
                ..Default::default()
            },
            Message::new("user", "What is 2+2?"),
            Message {
                role: "assistant".into(),
                content: Some("4".into()),
                reasoning_content: Some("simple math".into()),
                ..Default::default()
            },
        ];
        let k27 = KimiK27::new()
            .encode_messages(&messages, None, true)
            .unwrap();
        assert_eq!(
            k27,
            tokenize_messages_direct_k27(&messages, None, true).unwrap()
        );

        let k25 = KimiK25::new()
            .encode_messages(&messages, None, true, true)
            .unwrap();
        assert_ne!(k27, k25, "K2.7 must not inherit K2.5's history stripping");
        assert!(
            k27.len() > k25.len(),
            "K2.7 keeps the history turn's reasoning that K2.5 drops"
        );
    }

    #[test]
    fn test_k27_cache_on_equals_off() {
        let messages = basic_messages();
        let on = KimiK27::new()
            .encode_messages(&messages, None, true)
            .unwrap();
        let off = KimiK27::new_with_config(Config {
            enable_cache: false,
            ..Default::default()
        })
        .encode_messages(&messages, None, true)
        .unwrap();
        assert_eq!(on, off);
    }
}
