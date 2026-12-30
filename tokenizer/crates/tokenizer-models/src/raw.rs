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
//! Wire-format message types shared by the [`crate::ChatTokenizer`]
//! trait impls. These borrow caller-owned request fields; conversion into
//! per-family `Message` types happens inside each impl.

use std::{
    borrow::Cow,
    hash::{Hash, Hasher},
};

use serde::Deserialize;
use serde_json::Value as JsonValue;

use crate::{chat_message, universal, whole_prompt::HashRequestMsg};

/// Decode OpenAI tool-call `arguments` (a JSON-encoded string) into the mapping
/// chat templates expect — they iterate it (`.items()`, `| dictsort`) or
/// re-serialize it (`| tojson`). Doing this once at the wire→owned boundary,
/// mirroring the serve-side `normalize_tool_call_arguments`, keeps every
/// whole-prompt family (universal, gemma4) rendering the prompt the engine does:
///
/// * `None` or `""` → an empty object (`{}`),
/// * valid JSON → the decoded value,
/// * malformed JSON → the raw string, so the template layer surfaces the
///   client's encoding error rather than this layer swallowing it.
pub(crate) fn normalize_tool_arguments(args: Option<&str>) -> JsonValue {
    match args {
        None | Some("") => JsonValue::Object(serde_json::Map::new()),
        Some(raw) => {
            serde_json::from_str(raw).unwrap_or_else(|_| JsonValue::String(raw.to_string()))
        }
    }
}

/// Serde `deserialize_with` for a `FunctionCallInput.arguments` field, shared by
/// every whole-prompt family (gemma4, universal). It brings the owned-deserialize
/// path (e.g. the pyo3 `*Encoder`s, which serde straight into the family
/// `Message`) in line with [`normalize_tool_arguments`] on the borrowed→owned
/// path: OpenAI sends `arguments` as a JSON-encoded *string*, but the templates
/// need the decoded mapping (they `.items()` / `| dictsort` / `| tojson` it). A
/// JSON-encoded string is parsed to its value (`""` → `{}`); a malformed string
/// is kept verbatim so the template surfaces the client's encoding error; an
/// already-decoded object/array/scalar passes through unchanged.
///
/// A missing or explicitly-null `arguments` becomes `{}`, matching the `None` arm of
/// [`normalize_tool_arguments`]: the borrowed view cannot distinguish the two, and a
/// zero-argument call is what both mean. Left as null, the templates iterate it
/// (`null.items()`) and abort on a request the borrowed path renders fine.
///
/// Paired with `#[serde(default = "empty_tool_arguments")]`, since serde takes the plain
/// `Default` for an absent field without consulting `deserialize_with`.
pub(crate) fn deserialize_tool_arguments<'de, D>(de: D) -> Result<JsonValue, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = JsonValue::deserialize(de)?;
    Ok(match value {
        JsonValue::String(s) => normalize_tool_arguments(Some(s.as_str())),
        JsonValue::Null => normalize_tool_arguments(None),
        other => other,
    })
}

pub(crate) fn empty_tool_arguments() -> JsonValue {
    normalize_tool_arguments(None)
}

/// Borrow OpenAI Chat Completions messages as [`RawMessage`]s: a string
/// `role`, `content` as a string or text and image parts in order, and the
/// optional `name`, `reasoning_content`, `tool_call_id` and `tool_calls`, each
/// call's `name` and `arguments` nested under `function` as OpenAI sends them.
///
/// # Errors
///
/// A message that is not an object or has no string `role`, or a content part
/// this crate cannot render, which is refused rather than dropped from the
/// prompt.
pub fn openai_messages(messages: &[JsonValue]) -> Result<Vec<RawMessage<'_>>, String> {
    messages
        .iter()
        .map(|message| {
            let text = |key: &str| message.get(key).and_then(JsonValue::as_str);
            Ok(RawMessage {
                role: text("role").ok_or("a message needs a string 'role'")?,
                content: message
                    .get("content")
                    .map(openai_content)
                    .transpose()?
                    .flatten(),
                name: text("name"),
                reasoning_content: text("reasoning_content"),
                tool_call_id: text("tool_call_id"),
                tool_calls: message
                    .get("tool_calls")
                    .and_then(JsonValue::as_array)
                    .into_iter()
                    .flatten()
                    .map(|call| RawToolCall {
                        id: call.get("id").and_then(JsonValue::as_str),
                        name: call.pointer("/function/name").and_then(JsonValue::as_str),
                        args: call
                            .pointer("/function/arguments")
                            .and_then(JsonValue::as_str),
                    })
                    .collect(),
            })
        })
        .collect()
}

/// A message's content: a string, or OpenAI content parts in order.
fn openai_content(content: &JsonValue) -> Result<Option<RawContent<'_>>, String> {
    let parts = match content {
        JsonValue::String(text) => return Ok(Some(RawContent::Text(text))),
        JsonValue::Array(parts) => parts,
        _ => return Ok(None),
    };
    parts
        .iter()
        .map(|part| match part.get("type").and_then(JsonValue::as_str) {
            Some("text") => part
                .get("text")
                .and_then(JsonValue::as_str)
                .map(RawPart::Text)
                .ok_or_else(|| "text part missing string 'text'".to_owned()),
            Some("image" | "image_url") => Ok(RawPart::Image),
            other => Err(format!("unsupported content part type {other:?}")),
        })
        .collect::<Result<_, _>>()
        .map(|parts| Some(RawContent::Parts(parts)))
}

/// The role a family whose reference names only `system` renders a turn under.
///
/// OpenAI defines `developer` as the successor of `system` for instructions, and the Chat
/// Completions schema admits it, so a family whose reference knows no such role renders it
/// as the system turn it is: an ordinary request, not the 400 the reference's own refusal
/// would produce. Families whose reference names `developer` (Kimi K2/K2.5/K2.7, DeepSeek
/// V3 and V4) frame the role themselves and must not be rewritten, which is why this is a
/// per-family decision rather than a rule at the wire.
pub(crate) fn role_as_system(role: &str) -> &str {
    if role == "developer" { "system" } else { role }
}

/// Hash one tool call — id, name, then arguments — in the order the cache key
/// requires, shared by the borrowed [`RawMessage`] and owned `Message` hashes so
/// that load-bearing order lives in one place, not three (the
/// `hash_request_rawmessage_matches_owned` invariant).
///
/// `arguments` must already be normalized (see [`normalize_tool_arguments`]) so borrowed and
/// owned hash identically.
pub(crate) fn hash_tool_call<H: Hasher>(
    h: &mut H,
    id: Option<&str>,
    name: Option<&str>,
    arguments: &JsonValue,
) {
    id.hash(h);
    name.hash(h);
    crate::whole_prompt::hash_json(h, arguments);
}

/// One chat-message slot, borrowed from the caller.
pub struct RawMessage<'a> {
    pub role: &'a str,
    pub content: Option<RawContent<'a>>,
    pub name: Option<&'a str>,
    pub reasoning_content: Option<&'a str>,
    pub tool_call_id: Option<&'a str>,
    pub tool_calls: Vec<RawToolCall<'a>>,
}

/// A message's content, flattened by the caller: consecutive text parts join with a NEWLINE,
/// a non-text part breaks adjacency without a separator. Matches `_dump_message_for_template`
/// in `vision_tokenizer.py`; plain concatenation re-tokenizes at the seam. Models with
/// placeholder markers cannot use this boundary, expansion being on the rendered prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RawContent<'a> {
    Text(&'a str),
    /// For a message with a part a template renders itself (Muse writes its image placeholder
    /// only for an image part and escapes special tokens in text).
    Parts(Vec<RawPart<'a>>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawPart<'a> {
    Text(&'a str),
    Image,
}

impl<'a> RawMessage<'a> {
    /// What a family that renders no parts reads: the text parts joined, as the caller's
    /// flattening wrote them before parts existed, and `None` when there are none.
    pub fn text(&self) -> Option<Cow<'a, str>> {
        match self.content.as_ref()? {
            RawContent::Text(text) => Some(Cow::Borrowed(text)),
            RawContent::Parts(parts) => joined_text(parts.iter().copied()).map(Cow::Owned),
        }
    }

    pub(crate) fn has_parts(&self) -> bool {
        matches!(self.content, Some(RawContent::Parts(_)))
    }

    /// This message with `content` as its text, for a family that renders no parts.
    pub(crate) fn with_text<'b>(&self, content: Option<&'b str>) -> RawMessage<'b>
    where
        'a: 'b,
    {
        RawMessage {
            role: self.role,
            content: content.map(RawContent::Text),
            name: self.name,
            reasoning_content: self.reasoning_content,
            tool_call_id: self.tool_call_id,
            tool_calls: self.tool_calls.clone(),
        }
    }
}

/// Concatenates adjacent text parts as they are: the producer has already merged them with a
/// NEWLINE (see [`RawContent`]).
pub(crate) fn joined_text<'a>(parts: impl Iterator<Item = RawPart<'a>>) -> Option<String> {
    let text: String = parts
        .filter_map(|part| match part {
            RawPart::Text(text) => Some(text),
            RawPart::Image => None,
        })
        .collect();
    (!text.is_empty()).then_some(text)
}

/// Each part's kind and text length, hashed after the other fields for a `Parts` content
/// only, so a text-only message keys as it always has. Shared with the owned Universal message.
pub(crate) fn hash_part_layout<'a, H: Hasher>(
    h: &mut H,
    parts: impl ExactSizeIterator<Item = RawPart<'a>>,
) {
    parts.len().hash(h);
    for part in parts {
        match part {
            RawPart::Text(text) => {
                0u8.hash(h);
                text.len().hash(h);
            }
            RawPart::Image => 1u8.hash(h),
        }
    }
}

/// Hash the borrowed view exactly as the owned whole-prompt `Message`s do, so a
/// whole-prompt encoder can key its cache on the `RawMessage` slice and defer
/// materializing owned messages to the miss path. The field order and the empty-`tool_calls`
/// → `0u8` sentinel mirror `chat_message::Message` and `universal::Message` byte for byte
/// (both are pure field wraps, and `Option<&str>` hashes like `Option<String>`), which
/// `hash_request_rawmessage_matches_owned` pins. Only Universal, Gemma 4 and DeepSeek-V4.1 render
/// parts; the other families see a `Parts` message as its text
/// (`WholePromptEncoder::encode_chat`), so the layout keys only what is rendered.
impl HashRequestMsg for RawMessage<'_> {
    fn hash_fields<H: Hasher>(&self, h: &mut H) {
        self.role.hash(h);
        self.text().hash(h);
        self.name.hash(h);
        self.reasoning_content.hash(h);
        self.tool_call_id.hash(h);
        if self.tool_calls.is_empty() {
            0u8.hash(h);
        } else {
            1u8.hash(h);
            self.tool_calls.len().hash(h);
            for tc in &self.tool_calls {
                hash_tool_call(h, tc.id, tc.name, &normalize_tool_arguments(tc.args));
            }
        }
        if let Some(RawContent::Parts(parts)) = &self.content {
            hash_part_layout(h, parts.iter().copied());
        }
    }
}

/// One tool-call slot inside a [`RawMessage`].
#[derive(Clone, Copy)]
pub struct RawToolCall<'a> {
    pub id: Option<&'a str>,
    pub name: Option<&'a str>,
    pub args: Option<&'a str>,
}

/// Shared iter→map→collect skeleton for the whole-prompt families
/// (Gemma 4, Universal), which must materialize owned `Message`s to render
/// the chat template. Each family supplies `tc_map` (RawToolCall → its TC
/// type) and `msg_build` (RawMessage + materialized tool_calls → its Message
/// type); this helper carries only the iteration shape and the
/// empty-slice → None convention they share. The per-message-cached families
/// (K2/K2.5/DeepSeek) skip this and borrow from `RawMessage` directly.
fn convert_messages<T, TC, F, G>(raw: &[RawMessage<'_>], tc_map: F, msg_build: G) -> Vec<T>
where
    F: Copy + Fn(&RawToolCall<'_>) -> TC,
    G: Fn(&RawMessage<'_>, Option<Vec<TC>>) -> T,
{
    raw.iter()
        .map(|m| {
            let tool_calls = if m.tool_calls.is_empty() {
                None
            } else {
                Some(m.tool_calls.iter().map(tc_map).collect())
            };
            msg_build(m, tool_calls)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, Value};

    use super::*;
    use crate::whole_prompt::{KEY_SALT, VERIFY_SALT, hash_request};

    /// The messages Gemma 4, which renders parts, builds from `raw`.
    fn gemma4_messages(raw: &[RawMessage<'_>]) -> Vec<crate::template::Message> {
        crate::whole_prompt::WholePromptFraming::build_messages(
            &crate::testing::template_encoder(
                &tokenizer_core::families::gemma4::GEMMA4,
                "thinking",
                crate::cache::Config::default(),
            )
            .framing,
            raw,
        )
    }

    fn to_template_messages(raw: &[RawMessage<'_>]) -> Vec<crate::template::Message> {
        to_chat_messages::<String>(raw)
            .into_iter()
            .map(Into::into)
            .collect()
    }

    /// A text-only message keys exactly as before parts existed: the field order spelled out
    /// here is the one the hash had then.
    #[test]
    fn a_text_only_message_keys_as_before() {
        let calls = [RawToolCall {
            id: Some("c1"),
            name: Some("f"),
            args: Some(r#"{"a":1}"#),
        }];
        for (content, tool_calls) in [(Some("hi"), &calls[..0]), (None, &calls[..])] {
            let message = RawMessage {
                role: "assistant",
                content: content.map(RawContent::Text),
                name: Some("bot"),
                reasoning_content: Some("plan"),
                tool_call_id: None,
                tool_calls: tool_calls.iter().map(|c| RawToolCall { ..*c }).collect(),
            };
            let mut before = crate::cache::cache_hasher();
            message.role.hash(&mut before);
            content.hash(&mut before);
            message.name.hash(&mut before);
            message.reasoning_content.hash(&mut before);
            message.tool_call_id.hash(&mut before);
            if tool_calls.is_empty() {
                0u8.hash(&mut before);
            } else {
                1u8.hash(&mut before);
                tool_calls.len().hash(&mut before);
                for tc in tool_calls {
                    hash_tool_call(
                        &mut before,
                        tc.id,
                        tc.name,
                        &normalize_tool_arguments(tc.args),
                    );
                }
            }
            let mut now = crate::cache::cache_hasher();
            message.hash_fields(&mut now);
            assert_eq!(now.finish(), before.finish());
        }
    }

    /// Where the parts sit is part of the key, and the owned Universal and Gemma 4 messages
    /// key alike.
    #[test]
    fn content_parts_key_the_request() {
        let with = |content| RawMessage {
            role: "user",
            content: Some(content),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        };
        let key = |raw: &[RawMessage<'_>]| hash_request(KEY_SALT, raw, None, true, None);
        let parts = [
            RawContent::Text("ab"),
            RawContent::Parts(vec![RawPart::Image, RawPart::Text("ab")]),
            RawContent::Parts(vec![RawPart::Text("a"), RawPart::Image, RawPart::Text("b")]),
        ];
        let keys: Vec<_> = parts
            .into_iter()
            .map(|content| key(&[with(content)]))
            .collect();
        assert_ne!(keys[0], keys[1]);
        assert_ne!(keys[1], keys[2]);
        let raw = [with(RawContent::Parts(vec![
            RawPart::Text("a"),
            RawPart::Image,
        ]))];
        assert_eq!(
            key(&raw),
            hash_request(KEY_SALT, &to_universal(&raw), None, true, None)
        );
        let gemma = gemma4_messages(&raw);
        assert_eq!(key(&raw), hash_request(KEY_SALT, &gemma, None, true, None));
    }

    /// A family that renders no parts sees a parts message as its text, so it renders and keys
    /// it as the owned text message, and the two entry points share the cache entry.
    #[test]
    fn a_family_without_parts_keys_a_parts_message_as_its_text() {
        let user = |content| RawMessage {
            role: "user",
            content: Some(content),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        };
        let text = [user(RawContent::Text("ab"))];
        let parts = [user(RawContent::Parts(vec![
            RawPart::Text("a"),
            RawPart::Image,
            RawPart::Text("b"),
        ]))];
        let mut encoder = crate::testing::template_encoder(
            &tokenizer_core::families::glm5::GLM5,
            "glm-5.3",
            crate::cache::Config::default(),
        );
        let owned = encoder
            .encode_messages(&to_template_messages(&text), None, true, None)
            .expect("renders");
        let wire = crate::ChatTokenizer::encode_chat(&mut encoder, &parts, None, true, None)
            .expect("renders")
            .to_vec();
        assert_eq!(wire, owned);
        assert_eq!(encoder.stats().cache_hits, 1);
    }

    /// An all-image message has no text, so a family that renders no parts sees no content,
    /// not an empty string.
    #[test]
    fn a_family_without_parts_sees_an_all_image_message_as_no_content() {
        let user = |content| RawMessage {
            role: "user",
            content,
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        };
        let parts = [user(Some(RawContent::Parts(vec![RawPart::Image])))];
        assert_eq!(parts[0].text(), None);
        let mut encoder = crate::testing::template_encoder(
            &tokenizer_core::families::glm5::GLM5,
            "glm-5.3",
            crate::cache::Config::default(),
        );
        let owned = encoder
            .encode_messages(&to_template_messages(&[user(None)]), None, true, None)
            .expect("renders");
        let wire = crate::ChatTokenizer::encode_chat(&mut encoder, &parts, None, true, None)
            .expect("renders")
            .to_vec();
        assert_eq!(wire, owned);
        assert_eq!(encoder.stats().cache_hits, 1);
    }

    #[test]
    fn hash_request_rawmessage_matches_owned() {
        // The borrowed hash MUST equal every owned one, or the shared cache (keyed on the
        // borrowed view) would never hit the entries the typed API stored.
        let raw = vec![
            RawMessage {
                role: "system",
                content: Some(RawContent::Text("be brief")),
                name: None,
                reasoning_content: None,
                tool_call_id: None,
                tool_calls: vec![],
            },
            RawMessage {
                role: "user",
                content: Some(RawContent::Text("hi")),
                name: Some("alice"),
                reasoning_content: None,
                tool_call_id: None,
                tool_calls: vec![],
            },
            RawMessage {
                role: "assistant",
                content: None,
                name: None,
                reasoning_content: Some("let me think"),
                tool_call_id: None,
                tool_calls: vec![
                    RawToolCall {
                        id: Some("c1"),
                        name: Some("get_weather"),
                        args: Some(r#"{"city":"SF"}"#),
                    },
                    RawToolCall {
                        id: Some("c2"),
                        name: Some("get_time"),
                        args: None,
                    },
                ],
            },
            RawMessage {
                role: "tool",
                content: Some(RawContent::Text("72F")),
                name: None,
                reasoning_content: None,
                tool_call_id: Some("c1"),
                tool_calls: vec![],
            },
        ];
        let owned: Vec<chat_message::Message> = to_chat_messages(&raw);
        let gemma = gemma4_messages(&raw);
        let uni = to_universal(&raw);
        let tools: Option<&[Value]> = None;
        let kwargs: Option<&Map<String, Value>> = None;
        for salt in [KEY_SALT, VERIFY_SALT] {
            for agp in [true, false] {
                let raw_h = hash_request(salt, &raw, tools, agp, kwargs);
                assert_eq!(
                    raw_h,
                    hash_request(salt, &owned, tools, agp, kwargs),
                    "RawMessage hash must equal chat_message owned (salt={salt}, agp={agp})"
                );
                assert_eq!(
                    raw_h,
                    hash_request(salt, &gemma, tools, agp, kwargs),
                    "RawMessage hash must equal gemma4 owned (salt={salt}, agp={agp})"
                );
                assert_eq!(
                    raw_h,
                    hash_request(salt, &uni, tools, agp, kwargs),
                    "RawMessage hash must equal universal owned (salt={salt}, agp={agp})"
                );
            }
        }
    }
}

pub(crate) fn to_chat_messages<C: chat_message::MessageContent>(
    raw: &[RawMessage<'_>],
) -> Vec<chat_message::Message<C>> {
    convert_messages(
        raw,
        |tc| chat_message::ToolCallInput {
            id: tc.id.map(str::to_string),
            function: chat_message::FunctionCallInput {
                name: tc.name.map(str::to_string),
                arguments: normalize_tool_arguments(tc.args),
            },
        },
        |m, tool_calls| chat_message::Message {
            role: m.role.to_string(),
            content: C::from_message(m),
            name: m.name.map(str::to_string),
            reasoning_content: m.reasoning_content.map(str::to_string),
            tool_call_id: m.tool_call_id.map(str::to_string),
            tool_calls,
        },
    )
}

pub(crate) fn to_universal(raw: &[RawMessage<'_>]) -> Vec<universal::Message> {
    convert_messages(
        raw,
        |tc| universal::ToolCallInput {
            id: tc.id.map(str::to_string),
            // OpenAI tool-call type is always "function"; templates such as
            // DeepSeek-V3 render tool['type'], so it must be present.
            kind: "function".to_string(),
            function: universal::FunctionCallInput {
                name: tc.name.map(str::to_string),
                arguments: normalize_tool_arguments(tc.args),
            },
        },
        |m, tool_calls| universal::Message {
            role: m.role.to_string(),
            content: m.content.as_ref().map(universal::Content::from_raw),
            name: m.name.map(str::to_string),
            reasoning_content: m.reasoning_content.map(str::to_string),
            tool_call_id: m.tool_call_id.map(str::to_string),
            tool_calls,
        },
    )
}

#[cfg(test)]
mod to_universal_tests {
    use super::*;

    #[test]
    fn to_universal_tags_tool_calls_as_function() {
        // The wire form has no type; to_universal must stamp the HF/OpenAI
        // invariant "function" so templates that render tool['type']
        // (DeepSeek-V3) see a defined value instead of aborting the render.
        let raw = vec![RawMessage {
            role: "assistant",
            content: None,
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![RawToolCall {
                id: Some("call_1"),
                name: Some("get_weather"),
                args: Some(r#"{"city":"SF"}"#),
            }],
        }];
        let msgs = to_universal(&raw);
        let tc = &msgs[0].tool_calls.as_ref().expect("tool calls")[0];
        assert_eq!(tc.kind, "function");
        assert_eq!(tc.function.name.as_deref(), Some("get_weather"));
    }

    #[test]
    fn normalize_tool_arguments_decodes_valid_json_to_a_mapping() {
        assert_eq!(
            normalize_tool_arguments(Some(r#"{"city":"SF","units":"C"}"#)),
            serde_json::json!({"city": "SF", "units": "C"})
        );
    }

    #[test]
    fn normalize_tool_arguments_none_or_empty_becomes_empty_object() {
        // `{}`, not null/absent — templates iterate arguments unconditionally.
        assert_eq!(normalize_tool_arguments(None), serde_json::json!({}));
        assert_eq!(normalize_tool_arguments(Some("")), serde_json::json!({}));
    }

    #[test]
    fn normalize_tool_arguments_malformed_passes_through_as_string() {
        // Preserved verbatim so the template surfaces the client's bad JSON.
        assert_eq!(
            normalize_tool_arguments(Some("{not valid json")),
            serde_json::json!("{not valid json")
        );
    }

    #[test]
    fn to_universal_and_to_chat_messages_decode_arguments_at_the_boundary() {
        // Both whole-prompt families must get the decoded mapping, not the raw
        // JSON string, so templates that iterate `arguments.items()` don't abort.
        let raw = vec![RawMessage {
            role: "assistant",
            content: None,
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![RawToolCall {
                id: Some("c1"),
                name: Some("get_weather"),
                args: Some(r#"{"city":"SF"}"#),
            }],
        }];
        let want = serde_json::json!({"city": "SF"});
        let uni = to_universal(&raw);
        assert_eq!(
            uni[0].tool_calls.as_ref().unwrap()[0].function.arguments,
            want
        );
        let gem: Vec<chat_message::Message> = to_chat_messages(&raw);
        assert_eq!(
            gem[0].tool_calls.as_ref().unwrap()[0].function.arguments,
            want
        );
    }
}
