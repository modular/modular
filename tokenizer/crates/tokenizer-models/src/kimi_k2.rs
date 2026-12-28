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
//! Per-model chat encoder for the Kimi K2 family.
//!
//! Composes the tiktoken-style Kimi BPE engine with the shared per-message
//! cache shell (`PerMessageEncoder`): each message's framed tokens are cached
//! under a per-message key, so growing a conversation only re-encodes the new
//! turn. Injects K2's default system prompt and the `tool_declare` schema slot.

use std::{
    hash::{Hash, Hasher},
    sync::OnceLock,
};

use serde_json::{Map as JsonMap, Value};
use tokenizer_core::{Tokenizer, kimi_k2 as kimi_k2_mod, reasoning::ReasoningSpec};

// Re-export the message types from kimi_common so callers don't need a direct dep.
pub use crate::kimi_common::{EncodeMessagesError, FunctionCallInput, Message, ToolCallInput};
use crate::{
    cache::{CacheEntry, Config, cache_hasher},
    engine::TextEncode,
    kimi_common::{
        IM_ASSISTANT_ID, IM_END_ID, IM_MIDDLE_ID, IM_SYSTEM_ID, IM_USER_ID,
        TOOL_CALL_ARGUMENT_BEGIN_ID, TOOL_CALL_BEGIN_ID, TOOL_CALL_END_ID,
        TOOL_CALLS_SECTION_BEGIN_ID, TOOL_CALLS_SECTION_END_ID, encode_content_into,
        raw_tool_calls_to_owned, tools_to_canonical_json,
    },
    per_message::{Assembler, PerMessageEncoder, PerMessageFraming},
    raw::RawMessage,
};

const DEFAULT_SYSTEM_PROMPT: &str = "You are Kimi, an AI assistant created by Moonshot AI.";

/// Tokens for the injected default-system frame
/// (`<system>system<middle>{DEFAULT_SYSTEM_PROMPT}<end>\n`). The frame is fixed,
/// so it is encoded once and reused — byte-identical to the per-call
/// `push`/`encode_raw` sequence it replaces, encoded via the same K2 engine.
fn default_system_block() -> &'static [u32] {
    static BLOCK: OnceLock<Vec<u32>> = OnceLock::new();
    BLOCK.get_or_init(|| {
        let tok = kimi_k2_mod();
        let mut b = Vec::new();
        b.push(IM_SYSTEM_ID);
        tok.encode_text_into("system", &mut b);
        b.push(IM_MIDDLE_ID);
        tok.encode_text_into(DEFAULT_SYSTEM_PROMPT, &mut b);
        b.push(IM_END_ID);
        tok.encode_text_into("\n", &mut b);
        b
    })
}

/// Per-message cache entry: the full framed tokens for one Kimi K2 message
/// plus the fields needed to re-verify a hit. Public only because it is the
/// `Entry` associated type of [`KimiK2Framing`] (named by the public `KimiK2`
/// alias); the encoder shell it composes is crate-internal.
pub struct KimiK2CachedMessage {
    pub(crate) role: String,
    pub(crate) content: String,
    pub(crate) name: String,
    pub(crate) tool_call_id: String,
    pub(crate) tool_calls_hash: u64,
    tokens: Vec<u32>,
}

/// Mix the tool_calls (length, then each call's id, name, and JSON-serialized
/// arguments; a 0 byte sentinel when absent) into `hasher`. Shared by the key
/// and verify hashes so the two cannot drift.
fn hash_tool_calls_k2_into(hasher: &mut impl Hasher, tc: Option<&[ToolCallInput]>) {
    if let Some(tool_calls) = tc {
        tool_calls.len().hash(hasher);
        for call in tool_calls {
            call.id.hash(hasher);
            call.function.name.hash(hasher);
            if let Some(args) = &call.function.arguments {
                let json = serde_json::to_string(args).unwrap_or_default();
                json.hash(hasher);
            } else {
                0u8.hash(hasher);
            }
        }
    } else {
        0u8.hash(hasher);
    }
}

/// Hash only the tool_calls portion for cache verification.
fn hash_tool_calls_k2(tc: Option<&[ToolCallInput]>) -> u64 {
    let mut hasher = cache_hasher();
    hash_tool_calls_k2_into(&mut hasher, tc);
    hasher.finish()
}

impl KimiK2CachedMessage {
    fn matches(
        &self,
        role: &str,
        content: &str,
        name: &str,
        tool_call_id: &str,
        tc_hash: u64,
    ) -> bool {
        self.role == role
            && self.content == content
            && self.name == name
            && self.tool_call_id == tool_call_id
            && self.tool_calls_hash == tc_hash
    }
}

impl CacheEntry for KimiK2CachedMessage {
    fn memory_bytes(&self) -> usize {
        self.role.len()
            + self.content.len()
            + self.name.len()
            + self.tool_call_id.len()
            + self.tokens.len() * 4
    }
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

#[cfg(test)]
fn hash_message_k2(message: &Message) -> u64 {
    hash_from_parts_k2(
        &message.role,
        message.content.as_deref(),
        message.name.as_deref(),
        message.tool_call_id.as_deref(),
        message.tool_calls.as_deref(),
    )
}

/// Compute the same hash as `hash_message_k2` from borrowed references.
fn hash_from_parts_k2(
    role: &str,
    content: Option<&str>,
    name: Option<&str>,
    tool_call_id: Option<&str>,
    tool_calls: Option<&[ToolCallInput]>,
) -> u64 {
    let mut hasher = cache_hasher();
    role.hash(&mut hasher);
    content.hash(&mut hasher);
    name.hash(&mut hasher);
    tool_call_id.hash(&mut hasher);
    hash_tool_calls_k2_into(&mut hasher, tool_calls);
    hasher.finish()
}

fn encode_single_message_k2(
    message: &Message,
    tokenizer: &Tokenizer,
    tokens: &mut Vec<u32>,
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

    if message.role == "assistant" && message.tool_calls.is_some() {
        if let Some(content) = &message.content {
            encode_content_into(content.as_str(), tokenizer, tokens);
        }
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

fn encode_single_message_k2_vec(
    message: &Message,
    tokenizer: &Tokenizer,
) -> Result<Vec<u32>, EncodeMessagesError> {
    let mut tokens = Vec::with_capacity(32);
    encode_single_message_k2(message, tokenizer, &mut tokens)?;
    Ok(tokens)
}

fn encode_tools_prefix_k2(tools_json: &str, tokenizer: &Tokenizer, tokens: &mut Vec<u32>) {
    tokens.push(IM_SYSTEM_ID);
    tokenizer.encode_text_into("tool_declare", tokens);
    tokens.push(IM_MIDDLE_ID);
    tokenizer.encode_text_into(tools_json, tokens);
    tokens.push(IM_END_ID);
}

/// Borrowed view of a Kimi K2 message for zero-copy hashing and cache lookup.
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
    pub tool_calls: Option<&'a [ToolCallInput]>,
    pub tool_call_id: Option<&'a str>,
}

impl<'a> MessageRef<'a> {
    /// Compute the same hash as `hash_message_k2(&Message{...})` without allocating.
    pub fn hash(&self) -> u64 {
        hash_from_parts_k2(
            self.role,
            self.content,
            self.name,
            self.tool_call_id,
            self.tool_calls,
        )
    }

    /// Convert to an owned `Message` (allocates). Only needed for cache misses.
    pub fn to_owned_message(&self) -> Message {
        Message {
            role: self.role.to_string(),
            content: self.content.map(|s| s.to_string()),
            name: self.name.map(|s| s.to_string()),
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
            tool_calls: msg.tool_calls.as_deref(),
            tool_call_id: msg.tool_call_id.as_deref(),
        }
    }
}

/// The per-process-seeded value `hash_tool_calls_k2(None)` produces, cached so
/// the common no-tool-calls turn substitutes it (via [`K2Plan::tc_hash`])
/// instead of allocating and filling a per-message hash vector with it.
fn none_tool_calls_hash_k2() -> u64 {
    static H: OnceLock<u64> = OnceLock::new();
    *H.get_or_init(|| hash_tool_calls_k2(None))
}

/// Request-wide derived state for a Kimi K2 encode.
pub struct K2Plan<'a> {
    has_system_first: bool,
    tools: Option<&'a [Value]>,
    /// Per-message tool-call hash, computed once here and reused by verify and
    /// the entry store rather than re-serialized at each site. Empty when
    /// no message carries tool calls; [`tc_hash`](Self::tc_hash) then yields the
    /// shared no-tool-calls hash without this allocation.
    tc_hashes: Vec<u64>,
}

impl K2Plan<'_> {
    /// Tool-call hash for keyed message `i`. An empty `tc_hashes` means the
    /// request had no tool calls at all, so the hash is the same no-tool-calls
    /// value `hash_tool_calls_k2(None)` would have stored in every slot.
    fn tc_hash(&self, i: usize) -> u64 {
        self.tc_hashes
            .get(i)
            .copied()
            .unwrap_or_else(none_tool_calls_hash_k2)
    }
}

/// Kimi K2 per-message framing: each message maps to its full framed token
/// block, with a tool-schema prefix slot and the default-system-prompt branch.
pub struct KimiK2Framing;

impl PerMessageFraming for KimiK2Framing {
    const FAMILY: &'static str = "kimi-k2";

    fn reasoning(&self) -> Option<ReasoningSpec> {
        Some(tokenizer_core::families::kimi_k2::KIMI_K2.reasoning)
    }
    type Entry = KimiK2CachedMessage;
    type Ref<'a> = MessageRef<'a>;
    type Plan<'a> = K2Plan<'a>;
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
        _kwargs: Option<&JsonMap<String, Value>>,
    ) -> Result<K2Plan<'a>, EncodeMessagesError> {
        Ok(K2Plan {
            // Only a leading `system` turn replaces the default prompt; the
            // template renders a `developer` turn after it like any other.
            has_system_first: refs.first().is_some_and(|m| m.role == "system"),
            tools,
            // The no-tool-calls hash is identical for every message, so skip the
            // per-message vector entirely unless some message actually carries
            // tool calls (`is_some`, not non-empty: an explicit empty list hashes
            // differently from absent). tc_hash() substitutes the shared value.
            tc_hashes: if refs.iter().any(|r| r.tool_calls.is_some()) {
                refs.iter()
                    .map(|r| hash_tool_calls_k2(r.tool_calls))
                    .collect()
            } else {
                Vec::new()
            },
        })
    }

    fn keyed_len(&self, refs: &[MessageRef<'_>], _plan: &K2Plan<'_>) -> usize {
        refs.len()
    }

    fn key(&self, i: usize, refs: &[MessageRef<'_>], _plan: &K2Plan<'_>) -> u64 {
        refs[i].hash()
    }

    fn verify(
        &self,
        i: usize,
        refs: &[MessageRef<'_>],
        plan: &K2Plan<'_>,
        entry: &KimiK2CachedMessage,
    ) -> bool {
        let r = refs[i];
        entry.matches(
            r.role,
            r.content.unwrap_or(""),
            r.name.unwrap_or(""),
            r.tool_call_id.unwrap_or(""),
            plan.tc_hash(i),
        )
    }

    fn content_len(&self, i: usize, refs: &[MessageRef<'_>], _plan: &K2Plan<'_>) -> usize {
        refs[i].content.map_or(0, str::len)
    }

    fn encode_entry(
        &self,
        i: usize,
        refs: &[MessageRef<'_>],
        plan: &K2Plan<'_>,
    ) -> Result<KimiK2CachedMessage, EncodeMessagesError> {
        let msg = refs[i].to_owned_message();
        let tokens = encode_single_message_k2_vec(&msg, kimi_k2_mod())?;
        Ok(KimiK2CachedMessage {
            role: msg.role,
            content: msg.content.unwrap_or_default(),
            name: msg.name.unwrap_or_default(),
            tool_call_id: msg.tool_call_id.unwrap_or_default(),
            tool_calls_hash: plan.tc_hash(i),
            tokens,
        })
    }

    fn prefix(&self, a: &mut Assembler<'_, '_, KimiK2Framing>, plan: &K2Plan<'_>) {
        if let Some(tools) = plan.tools {
            // Serialize the canonical tool JSON once and reuse it for both the
            // cache key and (on a miss) the encode — tools_to_canonical_json
            // deep-sorts and clones the whole tool array, so doing it twice on a
            // slot miss is pure waste.
            let json = tools_to_canonical_json(tools);
            let tools_hash = {
                let mut h = cache_hasher();
                json.hash(&mut h);
                h.finish()
            };
            a.push_prefix(tools_hash, || {
                let mut t = Vec::new();
                encode_tools_prefix_k2(&json, kimi_k2_mod(), &mut t);
                t
            });
        }
    }

    fn assemble(
        &self,
        a: &mut Assembler<'_, '_, KimiK2Framing>,
        refs: &[MessageRef<'_>],
        plan: &K2Plan<'_>,
        add_generation_prompt: bool,
    ) {
        for index in 0..refs.len() {
            if index == 0 && !plan.has_system_first {
                // Default system prompt. The trailing "\n" matches the transformers
                // baseline: the template's `<|im_end|>\n  {% endif %}` renders with
                // `lstrip_blocks=True`, stripping the two-space indent and leaving one
                // newline before the first user turn.
                a.extend(default_system_block());
            }
            a.push_cached(index);
        }

        if add_generation_prompt {
            a.push(IM_ASSISTANT_ID);
            a.encode_raw("assistant");
            a.push(IM_MIDDLE_ID);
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
            tool_calls,
            tool_call_id: raw.tool_call_id,
        }
    }

    fn decode_raw_tokens(&self, tokens: &[u32]) -> Vec<u8> {
        // skip_special_tokens=true matches HF's default and vLLM's Rust-frontend
        // Kimi parser. K2's reasoning delimiters live in the vocab as regular
        // text, so skipping specials leaves them visible to a downstream matcher.
        kimi_k2_mod().decode_with(tokens, true).into_bytes()
    }

    fn decode_result(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
    ) -> tokenizer_core::DecodeResult {
        kimi_k2_mod().decode_result(tokens, skip_special_tokens)
    }
}

/// Kimi K2 chat encoder composing the shared per-message cache shell. Not
/// thread-safe per instance — callers pool instances and round-robin.
pub type KimiK2 = PerMessageEncoder<KimiK2Framing>;

impl PerMessageEncoder<KimiK2Framing> {
    pub fn new() -> Self {
        Self::new_with_config(Config::default())
    }

    pub fn new_with_config(config: Config) -> Self {
        PerMessageEncoder::from_framing(KimiK2Framing, config)
    }

    pub fn encode_messages_ref(
        &mut self,
        messages: &[Message],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
    ) -> Result<&[u32], EncodeMessagesError> {
        let refs: Vec<MessageRef<'_>> = messages.iter().map(MessageRef::from_message).collect();
        self.encode_from_parts(&refs, tools, add_generation_prompt)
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

    /// Encode from borrowed `MessageRef`s. Zero-allocation on the cache-hit path:
    /// hashes come from borrowed `&str` fields and only cache-miss messages are
    /// converted to owned `Message` for encoding.
    pub fn encode_from_parts(
        &mut self,
        refs: &[MessageRef<'_>],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
    ) -> Result<&[u32], EncodeMessagesError> {
        self.encode_core(refs, tools, add_generation_prompt, None)
    }
}

impl Default for PerMessageEncoder<KimiK2Framing> {
    fn default() -> Self {
        Self::new()
    }
}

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

    #[test]
    fn test_cache_on_equals_cache_off() {
        let messages = basic_messages();
        let mut on = KimiK2::new();
        let mut off = KimiK2::new_with_config(Config {
            enable_cache: false,
            ..Default::default()
        });
        let result_on = on.encode_messages(&messages, None, true).unwrap();
        let result_off = off.encode_messages(&messages, None, true).unwrap();
        assert_eq!(result_on, result_off);
    }

    #[test]
    fn test_oversized_cache_entry_not_dropped() {
        let messages = basic_messages();
        let mut constrained = KimiK2::new_with_config(Config {
            cache_memory_limit: 1,
            ..Default::default()
        });
        let mut off = KimiK2::new_with_config(Config {
            enable_cache: false,
            ..Default::default()
        });

        let result_constrained = constrained.encode_messages(&messages, None, true).unwrap();
        let result_off = off.encode_messages(&messages, None, true).unwrap();
        assert_eq!(result_constrained, result_off);
    }

    #[test]
    fn test_growing_conversation_prefix_compatible() {
        let mut encoder = KimiK2::new();

        let turn1 = vec![Message::new("user", "Hello")];
        let tokens1 = encoder.encode_messages(&turn1, None, false).unwrap();

        let turn2 = vec![
            Message::new("user", "Hello"),
            Message::new("assistant", "Hi!"),
            Message::new("user", "How are you?"),
        ];
        let tokens2 = encoder.encode_messages(&turn2, None, false).unwrap();

        assert_eq!(&tokens1[..], &tokens2[..tokens1.len()]);
    }

    #[test]
    fn test_tools_cache_reuse() {
        let tools: Vec<Value> = vec![serde_json::json!({
            "type": "function",
            "function": {"name": "foo", "parameters": {}}
        })];
        let messages = basic_messages();
        let mut encoder = KimiK2::new();

        // First call populates tool cache
        let t1 = encoder
            .encode_messages(&messages, Some(&tools), true)
            .unwrap();
        // Second call should reuse cached tool tokens
        let t2 = encoder
            .encode_messages(&messages, Some(&tools), true)
            .unwrap();
        assert_eq!(t1, t2);
    }

    // --- MessageRef / encode_from_parts tests ---

    fn basic_refs<'a>() -> Vec<MessageRef<'a>> {
        vec![
            MessageRef {
                role: "user",
                content: Some("Hello"),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            },
            MessageRef {
                role: "assistant",
                content: Some("Hi there!"),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            },
            MessageRef {
                role: "user",
                content: Some("How are you?"),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ]
    }

    #[test]
    fn test_hash_from_parts_k2_matches_hash_message_k2() {
        let messages = basic_messages();
        for msg in &messages {
            let h_owned = hash_message_k2(msg);
            let h_ref = hash_from_parts_k2(
                &msg.role,
                msg.content.as_deref(),
                msg.name.as_deref(),
                msg.tool_call_id.as_deref(),
                msg.tool_calls.as_deref(),
            );
            assert_eq!(h_owned, h_ref, "hash mismatch for role={}", msg.role);
        }
    }

    #[test]
    fn test_encode_from_parts_matches_encode_messages() {
        let messages = basic_messages();
        let refs: Vec<MessageRef<'_>> = messages.iter().map(MessageRef::from_message).collect();

        let mut enc_owned = KimiK2::new();
        let expected = enc_owned.encode_messages(&messages, None, true).unwrap();

        let mut enc_ref = KimiK2::new();
        let actual = enc_ref
            .encode_from_parts(&refs, None, true)
            .unwrap()
            .to_vec();

        assert_eq!(actual, expected);
    }

    #[test]
    fn tool_schema_numbers_render_as_json_dumps_does() {
        let tools: Vec<Value> = vec![
            serde_json::from_str(
                r#"{"type":"function","function":{"name":"f","parameters":{"a":1e-7,"b":0.00001,"c":3.10,"d":1e3,"e":1e15,"f":7}}}"#,
            )
            .unwrap(),
        ];
        let mut encoder = KimiK2::new();
        let ids = encoder
            .encode_messages(&basic_messages(), Some(&tools), true)
            .unwrap();
        let prompt = encoder.decode_result(&ids, false).into_string();
        assert!(
            prompt.contains(
                r#""parameters":{"a":1e-07,"b":1e-05,"c":3.1,"d":1000.0,"e":1000000000000000.0,"f":7}"#
            ),
            "{prompt}"
        );
    }

    #[test]
    fn test_encode_from_parts_with_tools() {
        let messages = basic_messages();
        let refs: Vec<MessageRef<'_>> = messages.iter().map(MessageRef::from_message).collect();
        let tools: Vec<Value> = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather info",
                "parameters": { "type": "object", "properties": { "city": {"type": "string"} } }
            }
        })];

        let mut enc_owned = KimiK2::new();
        let expected = enc_owned
            .encode_messages(&messages, Some(&tools), true)
            .unwrap();

        let mut enc_ref = KimiK2::new();
        let actual = enc_ref
            .encode_from_parts(&refs, Some(&tools), true)
            .unwrap()
            .to_vec();

        assert_eq!(actual, expected);
    }

    #[test]
    fn test_encode_from_parts_warm_cache_zero_alloc() {
        let refs = basic_refs();
        let mut encoder = KimiK2::new();

        // Cold call populates cache
        let cold = encoder
            .encode_from_parts(&refs, None, true)
            .unwrap()
            .to_vec();
        encoder.reset_stats();

        // Warm call should be all cache hits
        let warm = encoder
            .encode_from_parts(&refs, None, true)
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
        }
    }

    /// Only a leading `system` turn replaces the template's default prompt; a
    /// `developer` turn renders after it, as a system turn under its own name.
    #[test]
    fn test_a_developer_turn_follows_the_default_system_prompt() {
        let default = default_system_block();
        let developer_first = KimiK2::new()
            .encode_messages(
                &[
                    Message::new("developer", "Be helpful."),
                    Message::new("user", "Hello"),
                ],
                None,
                true,
            )
            .unwrap();
        assert!(developer_first.starts_with(default));
        assert_eq!(developer_first[default.len()], IM_SYSTEM_ID);
        let system_first = KimiK2::new()
            .encode_messages(
                &[
                    Message::new("system", "Be helpful."),
                    Message::new("user", "Hello"),
                ],
                None,
                true,
            )
            .unwrap();
        assert!(!system_first.starts_with(default));
    }

    /// The template renders `name or role`, so an empty name is no name.
    #[test]
    fn test_an_empty_name_renders_the_role() {
        let named = |name: Option<&str>| {
            let mut message = Message::new("user", "Hello");
            message.name = name.map(str::to_owned);
            KimiK2::new()
                .encode_messages(&[message], None, true)
                .unwrap()
        };
        assert_eq!(named(Some("")), named(None));
        assert_ne!(named(Some("alice")), named(None));
    }

    /// A role the template does not name renders as a system turn under that
    /// name, rather than failing the request.
    #[test]
    fn test_an_unknown_role_renders_as_a_system_turn() {
        let tok = kimi_k2_mod();
        let tokens = KimiK2::new()
            .encode_messages(
                &[
                    Message::new("system", "s"),
                    Message::new("critic", "Be brief."),
                ],
                None,
                false,
            )
            .unwrap();
        let mut expected = vec![IM_SYSTEM_ID];
        tok.encode_text_into("system", &mut expected);
        expected.push(IM_MIDDLE_ID);
        tok.encode_text_into("s", &mut expected);
        expected.extend([IM_END_ID, IM_SYSTEM_ID]);
        tok.encode_text_into("critic", &mut expected);
        expected.push(IM_MIDDLE_ID);
        tok.encode_text_into("Be brief.", &mut expected);
        expected.push(IM_END_ID);
        assert_eq!(tokens, expected);
    }

    #[test]
    fn test_developer_role_from_parts() {
        let dev_refs = vec![
            MessageRef {
                role: "developer",
                content: Some("Be helpful."),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            },
            MessageRef {
                role: "user",
                content: Some("Hello"),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ];
        let mut encoder = KimiK2::new();
        let tokens = encoder
            .encode_from_parts(&dev_refs, None, true)
            .unwrap()
            .to_vec();
        assert!(!tokens.is_empty());
        assert_eq!(tokens[0], IM_SYSTEM_ID);
    }

    #[test]
    fn test_tight_budget_eviction_does_not_drop_bodies() {
        // Regression: under a cache_memory_limit so small that insert_batch
        // evicts entries before assembly reads them back, the per-message
        // assembler must re-encode the missing entry rather than emit framing
        // with no body. Output must match the cache-disabled path regardless of
        // whether any cached entry survived to assembly.
        let messages = basic_messages();
        let mut off = KimiK2::new_with_config(Config {
            enable_cache: false,
            ..Default::default()
        });
        let correct = off.encode_messages(&messages, None, true).unwrap();
        let mut tight = KimiK2::new_with_config(Config {
            cache_memory_limit: 1,
            ..Default::default()
        });
        let got = tight.encode_messages(&messages, None, true).unwrap();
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
                name: None,
                tool_calls: Some(vec![ToolCallInput {
                    id: Some("call_a".into()),
                    function: FunctionCallInput {
                        name: Some("foo".into()),
                        arguments: Some(serde_json::json!({})),
                    },
                }]),
                tool_call_id: None,
            },
        ];
        let msg_b = vec![
            Message::new("user", "Hello"),
            Message {
                role: "assistant".into(),
                content: Some("Sure".into()),
                name: None,
                tool_calls: Some(vec![ToolCallInput {
                    id: Some("call_b".into()),
                    function: FunctionCallInput {
                        name: Some("bar".into()),
                        arguments: Some(serde_json::json!({})),
                    },
                }]),
                tool_call_id: None,
            },
        ];
        let mut encoder = KimiK2::new();
        let tokens_a = encoder.encode_messages(&msg_a, None, true).unwrap();
        let tokens_b = encoder.encode_messages(&msg_b, None, true).unwrap();
        // Different tool calls must produce different tokens
        assert_ne!(tokens_a, tokens_b);
    }
}
