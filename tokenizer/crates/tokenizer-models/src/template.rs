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
//! The chat encoder for every family framed by its own Jinja template.
//!
//! Such a family declares how its template renders as a
//! [`ChatSpec`](tokenizer_core::families::chat::ChatSpec): which template a
//! model name selects, the patches the template takes, and how messages,
//! tools and kwargs reach it. This encoder reads that and nothing else, so a
//! family registered from a descriptor at run time renders as a built-in one
//! does, and adding one needs no code here.
//!
//! A turn costs O(new text) on a decomposing family: the head of hoisted
//! roles renders once per configuration, each later message renders alone
//! and is cached, and the assembled prompt is checked once against a full
//! render before it is trusted.

use std::{
    borrow::Cow,
    hash::{Hash, Hasher},
};

use minijinja::{
    Environment, Error as RenderError, ErrorKind, State, Value, value::Value as JinjaValue,
};
use serde::{Deserialize, Serialize, Serializer, ser::SerializeMap};
use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizer_core::{
    DecodeResult, FamilySpec, SegmentCache, Tokenizer,
    families::{
        chat::{
            BuiltinPatch, ChatFlavor, ChatSpec, Environment as ChatEnvironment, Filter,
            KwargsTransform, TemplatePatch, ToolTransform, ToolsArg,
        },
        checkpoints::KwargDefault,
    },
    reasoning::{ReasoningSpec, keys},
};

pub use crate::chat_message::{FunctionCallInput, ToolCallInput};
use crate::{
    EncoderError,
    cache::Config,
    engine::TextDecode,
    glm5_tool_results::{ToolTurn, linearize_tool_results, order_tool_results},
    python::python_truthy,
    raw::{RawContent, RawMessage, RawPart},
    whole_prompt::{HashRequestMsg, RenderBuf, WholePromptEncoder, WholePromptFraming, hash_json},
};

/// A chat message as a template reads it. `content` is JSON so a family that
/// renders parts gets them as a list; every other family sees the text.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: Option<JsonValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    pub tool_calls: Option<Vec<ToolCallInput>>,
}

impl Message {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(JsonValue::String(content.into())),
            ..Self::default()
        }
    }

    /// The text of a string `content`.
    #[must_use]
    pub fn text(&self) -> Option<&str> {
        self.content.as_ref().and_then(JsonValue::as_str)
    }
}

impl From<crate::chat_message::Message> for Message {
    fn from(m: crate::chat_message::Message) -> Self {
        Self {
            role: m.role,
            content: m.content.map(JsonValue::String),
            name: m.name,
            reasoning_content: m.reasoning_content,
            tool_call_id: m.tool_call_id,
            tool_calls: m.tool_calls,
        }
    }
}

/// The text and image parts of a list `content`, or `None` when a part is
/// neither.
fn wire_parts(content: &JsonValue) -> Option<Vec<RawPart<'_>>> {
    content
        .as_array()?
        .iter()
        .map(|part| match part.get("type").and_then(JsonValue::as_str)? {
            "text" => part
                .get("text")
                .and_then(JsonValue::as_str)
                .map(RawPart::Text),
            "image" | "image_url" => Some(RawPart::Image),
            _ => None,
        })
        .collect()
}

/// Hashes as [`RawMessage`] does, so the borrowed and owned views of a request
/// key alike: text and part content alike hash their text, and parts then
/// hash their layout. Content of any other shape hashes as JSON.
impl HashRequestMsg for Message {
    fn hash_fields<H: Hasher>(&self, h: &mut H) {
        self.role.hash(h);
        let parts = self.content.as_ref().and_then(wire_parts);
        match (&self.content, &parts) {
            (None, _) => None::<&str>.hash(h),
            (Some(JsonValue::String(text)), _) => Some(text.as_str()).hash(h),
            (Some(_), Some(parts)) => {
                crate::raw::joined_text(parts.iter().copied())
                    .as_deref()
                    .hash(h);
            }
            (Some(other), None) => {
                2u8.hash(h);
                hash_json(h, other);
            }
        }
        self.name.hash(h);
        self.reasoning_content.hash(h);
        self.tool_call_id.hash(h);
        crate::chat_message::hash_tool_calls(h, &self.tool_calls);
        if let Some(parts) = parts {
            crate::raw::hash_part_layout(h, parts.into_iter());
        }
    }
}

impl ToolTurn for Message {
    fn role(&self) -> &str {
        &self.role
    }

    fn tool_call_id(&self) -> Option<&str> {
        self.tool_call_id.as_deref()
    }

    fn call_ids(&self) -> Option<impl ExactSizeIterator<Item = Option<&str>>> {
        self.tool_calls
            .as_ref()
            .map(|calls| calls.iter().map(|call| call.id.as_deref()))
    }
}

/// Applies `chat`'s patches to `source`, a template of `family`.
///
/// # Errors
///
/// A patch that should apply and cannot: the template changed upstream.
pub(crate) fn patch_template(
    family: &str,
    chat: &ChatSpec,
    source: &str,
) -> Result<String, String> {
    let mut out = source.to_owned();
    for patch in chat.patches {
        out = apply_patch(family, patch, out)?;
    }
    Ok(out)
}

fn apply_patch(family: &str, patch: &TemplatePatch, source: String) -> Result<String, String> {
    match *patch {
        TemplatePatch::InsertBefore {
            anchor,
            text,
            requires,
            unless,
        } => insert_before(family, anchor, text, requires, unless, source),
        TemplatePatch::ReplaceAll {
            find,
            with,
            required,
        } => {
            if source.contains(find) {
                Ok(source.replace(find, with))
            } else if required && !source.contains(with) {
                Err(format!(
                    "the {family} chat template has no {find:?} to replace; the template \
                     changed upstream, so re-read it and update this patch"
                ))
            } else {
                Ok(source)
            }
        }
        TemplatePatch::Builtin(BuiltinPatch::ReopenTurnAfterToolText) => {
            reopen_turn_after_tool_text(&source)
        }
        TemplatePatch::Builtin(BuiltinPatch::LinearToolResults) => linearize_tool_results(&source)
            .ok_or_else(|| {
                format!("the {family} chat template has no tool-result block to linearize")
            }),
        TemplatePatch::Builtin(BuiltinPatch::UnwrapGenerationBlocks) => {
            Ok(crate::universal::unwrap_generation_blocks(&source))
        }
    }
}

/// See [`TemplatePatch::InsertBefore`].
pub(crate) fn insert_before(
    family: &str,
    anchor: &str,
    text: &str,
    requires: &[&str],
    unless: &[&str],
    source: String,
) -> Result<String, String> {
    if !requires.iter().all(|r| source.contains(r)) || unless.iter().any(|u| source.contains(u)) {
        return Ok(source);
    }
    let anchors = source.matches(anchor).count();
    if anchors != 1 {
        return Err(format!(
            "expected exactly one {anchor:?} in the {family} chat template, found {anchors}; \
             the template changed upstream, so re-read it and update this patch"
        ));
    }
    Ok(source.replacen(anchor, &format!("{text}{anchor}"), 1))
}

/// Every [`TemplatePatch::InsertBefore`] any family declares, built in or
/// registered. Each guards on its own template's text, so Universal applies
/// them all to a checkpoint's own template: a family registered at run time
/// patches the prompts Universal renders for it, too.
pub(crate) fn universal_patches(source: String) -> Result<String, minijinja::Error> {
    let families = tokenizer_core::families::FAMILIES
        .iter()
        .copied()
        .chain(tokenizer_core::families::descriptor::registered());
    let mut out = source;
    for spec in families {
        let Some(chat) = spec.chat else { continue };
        for patch in chat.patches {
            if let TemplatePatch::InsertBefore {
                anchor,
                text,
                requires,
                unless,
            } = *patch
            {
                out = insert_before(spec.name, anchor, text, requires, unless, out)
                    .map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, e))?;
            }
        }
    }
    Ok(out)
}

/// Where text after tool responses closes Gemma 4's model turn. Google's template
/// guards the branch with `next_nt.found`; the NVIDIA NVFP4 checkpoints ship the
/// older template, which does not.
const TOOL_TEXT_CLOSES_TURN: [&str; 2] = [
    "{%- elif not (ns_tr_out.flag and not has_content and not next_nt.found) -%}",
    "{%- elif not (ns_tr_out.flag and not has_content) -%}",
];
/// The close that branch writes.
const CLOSE_TURN: &str = "{{- '<turn|>\\n' -}}";
/// What clears the tool-response state there, so the generation prompt opens a turn.
const REOPEN_TURN: &str = "{%- set ns.prev_message_type = None -%}";

/// Reopens the model turn for the generation prompt once text after tool responses
/// has closed it. Upstream leaves the prompt outside any turn there, and the model
/// decodes garbage from it (MXSERV-531). A template without the branch is returned
/// unchanged.
pub(crate) fn reopen_turn_after_tool_text(template: &str) -> Result<String, String> {
    let refused = || {
        format!(
            "expected one of {TOOL_TEXT_CLOSES_TURN:?} writing {CLOSE_TURN:?} in the Gemma 4 \
             chat template; the template changed upstream, so re-read it and update this patch"
        )
    };
    let anchors: Vec<usize> = TOOL_TEXT_CLOSES_TURN
        .iter()
        .flat_map(|anchor| {
            template
                .match_indices(anchor)
                .map(move |(at, _)| at + anchor.len())
        })
        .collect();
    let end = match anchors[..] {
        // A custom `--chat-template` has no such branch and serves as written.
        [] => return Ok(template.to_owned()),
        [end] => end,
        _ => return Err(refused()),
    };
    let after_close = template[end..]
        .trim_start()
        .strip_prefix(CLOSE_TURN)
        .ok_or_else(refused)?;
    let branch = after_close
        .find("{%- endif -%}")
        .map_or(after_close, |end| &after_close[..end]);
    if branch.contains(REOPEN_TURN) {
        return Ok(template.to_owned());
    }
    let (head, tail) = template.split_at(template.len() - after_close.len());
    Ok(format!("{head}\n            {REOPEN_TURN}{tail}"))
}

/// Python's argument-less `str.strip()`, `lstrip()` and `rstrip()`, which also trim
/// U+001C..U+001F; pycompat trims only Unicode white space. Every other method goes
/// to pycompat.
pub(crate) fn python_strip(
    state: &State,
    value: &JinjaValue,
    method: &str,
    args: &[JinjaValue],
) -> Result<JinjaValue, RenderError> {
    let is_space = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
    if let Some(s) = value.as_str()
        && args.is_empty()
    {
        match method {
            "strip" => return Ok(Value::from(s.trim_matches(is_space))),
            "lstrip" => return Ok(Value::from(s.trim_start_matches(is_space))),
            "rstrip" => return Ok(Value::from(s.trim_end_matches(is_space))),
            _ => {}
        }
    }
    minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args)
}

/// The environment `chat`'s `flavor` renders in, with no template yet.
fn environment(chat: &ChatSpec, flavor: &ChatFlavor) -> Environment<'static> {
    let mut env = match chat.environment {
        ChatEnvironment::Reference => crate::universal::reference_environment(),
        ChatEnvironment::ReferenceWithPythonStrip => {
            let mut env = crate::universal::universal_environment();
            env.set_unknown_method_callback(python_strip);
            env
        }
    };
    for filter in flavor.filters {
        match filter {
            Filter::PythonString => env.add_filter("string", crate::python::python_string_filter),
        }
    }
    env
}

/// A part as a parts-rendering template reads it.
fn template_part(part: &RawPart<'_>) -> JsonValue {
    match part {
        RawPart::Text(text) => serde_json::json!({"type": "text", "text": text}),
        RawPart::Image => serde_json::json!({"type": "image"}),
    }
}

/// A tool as vLLM's chat route hands it to the template (`FunctionDefinition`'s dump):
/// the template prints a tool's keys in dict order, so they follow vLLM's fields, not
/// the client's order. Absent `description` and `parameters` render as null, unset
/// `strict` and `defer_loading` not at all, and a tool-level `defer_loading` moves into
/// the function. A tool without a `function` renders as sent.
pub(crate) fn served_tool(tool: &JsonValue) -> JsonValue {
    let Some(function) = tool.get("function").and_then(JsonValue::as_object) else {
        return tool.clone();
    };
    let mut out = JsonMap::new();
    for key in ["name", "description", "parameters"] {
        out.insert(key.into(), function.get(key).cloned().unwrap_or_default());
    }
    for key in ["strict", "defer_loading"] {
        if let Some(value) = function.get(key).filter(|v| !v.is_null()) {
            out.insert(key.into(), value.clone());
        }
    }
    if let Some(value) = tool.get("defer_loading").filter(|v| !v.is_null()) {
        out.entry("defer_loading").or_insert_with(|| value.clone());
    }
    serde_json::json!({"type": "function", "function": out})
}

const HY4_THINKING_TOGGLES: [&str; 2] = [keys::ENABLE_THINKING, "thinking"];

/// The kwargs MAX Serve renders Hy4 with, a port of `normalize_hy4_reasoning_effort`
/// (`hy_v4/tokenizer.py`).
///
/// The template takes only `high` and `no_think` and raises on any other word.
/// MAX reads a false toggle, `none` or `no_think` as `no_think` and any other stated
/// effort as `high`, and leaves an unstated one to the template's `high`. The shared
/// [`ReasoningSpec`] cannot say this: it projects `none` onto the ladder's floor
/// and passes an unknown word through to the template's raise.
pub(crate) fn hy4_kwargs(
    kwargs: Option<&JsonMap<String, JsonValue>>,
) -> JsonMap<String, JsonValue> {
    let mut out = kwargs.cloned().unwrap_or_default();
    // Both toggles are popped, as MAX's list comprehension does, before either is read.
    let toggles: Vec<JsonValue> = HY4_THINKING_TOGGLES
        .iter()
        .filter_map(|key| out.remove(*key))
        .collect();
    let effort = match out.get(keys::REASONING_EFFORT) {
        _ if toggles.iter().any(|t| !python_truthy(t)) => "no_think",
        Some(JsonValue::String(word)) if word == "no_think" || word == "none" => "no_think",
        // Unstated is the template's `high`; a present null is refused, as by MAX.
        None | Some(JsonValue::Null) => return out,
        Some(_) => "high",
    };
    out.insert(keys::REASONING_EFFORT.to_owned(), effort.into());
    out
}

/// Whether a request with `kwargs` renders reasoning on under `transform`;
/// `None` when it leaves the effort to the template's default.
#[must_use]
pub fn renders_reasoning(
    transform: KwargsTransform,
    kwargs: Option<&JsonMap<String, JsonValue>>,
) -> Option<bool> {
    match transform {
        KwargsTransform::Hy4Effort => hy4_kwargs(kwargs)
            .get(keys::REASONING_EFFORT)?
            .as_str()
            .map(|effort| effort != "no_think"),
    }
}

/// Extra variables every render sees, after the kwargs so they win a clash.
struct Context(&'static [(&'static str, &'static str)]);

impl Serialize for Context {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(Some(self.0.len()))?;
        for (key, value) in self.0 {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

/// `kwargs` is flattened first so the explicit fields below win on duplicate keys
/// (minijinja's SerializeMap is last-write-wins).
#[derive(Serialize)]
struct RenderCtx<'a, M: Serialize> {
    #[serde(flatten, serialize_with = "crate::template_json::map")]
    kwargs: &'a JsonMap<String, JsonValue>,
    messages: &'a [M],
    #[serde(serialize_with = "crate::template_json::opt_slice")]
    tools: Option<&'a [JsonValue]>,
    add_generation_prompt: bool,
    #[serde(flatten)]
    context: Context,
}

/// Makes a chat render O(new messages): `base` is the head alone, `generation` what
/// `add_generation_prompt` appends, a block `render(head + [m]) - base`. Derived by
/// differencing minijinja renders, since a hand-written copy rots on the next revision.
struct Decomposed {
    key: u64,
    base: String,
    generation: String,
    /// The render of no messages and no tools, which each block is a suffix of. Cheaper
    /// to diff against than `base` by 40 of the 50 us a block cost, byte-identically.
    empty_base: String,
    validated: bool,
}

/// Client-controlled content, so capped for the same reason the whole-prompt cache is.
const BLOCK_CACHE_LIMIT: usize = 8 << 20;

/// One family's template, in its environment, over its tokenizer.
pub struct TemplateFraming {
    spec: &'static FamilySpec,
    chat: &'static ChatSpec,
    flavor: &'static ChatFlavor,
    pub(crate) env: Environment<'static>,
    /// The flavor's contract, resolved once: the framing is asked for it on
    /// every encode.
    reasoning: ReasoningSpec,
    /// The whole-prompt cache only hits on a byte-identical request; per-segment reuse
    /// makes a turn O(new text).
    pub(crate) segments: SegmentCache,
    render_buf: RenderBuf,
    /// `None` marks a message the template refuses to render alone (a `tool` message is the
    /// orphaned-tool shape a template `raise_exception`s on), so it is not retried every turn.
    blocks: std::collections::HashMap<u64, Option<String>>,
    blocks_bytes: usize,
    decomposed: Option<Decomposed>,
    /// Set once an assembled prompt differs from a full render; then it full-renders.
    decomposition_unsafe: bool,
    /// Mirrors `Config::enable_cache`, which the shell's own flag does not reach.
    caching: bool,
}

impl TemplateFraming {
    fn tokenizer(&self) -> &'static Tokenizer {
        self.spec.load()
    }

    fn hoisted_when_leading(&self, m: &Message) -> bool {
        self.chat.hoisted_roles.contains(&m.role.as_str())
    }

    /// The messages as the template reads them: roles renamed per
    /// [`ChatSpec::role_aliases`]. Borrowed unless a renamed role is present.
    fn aliased<'m>(&self, messages: &'m [Message]) -> Cow<'m, [Message]> {
        let alias = |role: &str| {
            self.chat
                .role_aliases
                .iter()
                .find(|(from, _)| *from == role)
                .map(|(_, to)| *to)
        };
        if !messages.iter().any(|m| alias(&m.role).is_some()) {
            return Cow::Borrowed(messages);
        }
        Cow::Owned(
            messages
                .iter()
                .map(|m| {
                    let mut m = m.clone();
                    if let Some(to) = alias(&m.role) {
                        to.clone_into(&mut m.role);
                    }
                    m
                })
                .collect(),
        )
    }

    /// The kwargs the template renders with: the transform's, when the family
    /// maps them itself.
    fn render_kwargs<'k>(
        &self,
        kwargs: Option<&'k JsonMap<String, JsonValue>>,
    ) -> Cow<'k, JsonMap<String, JsonValue>> {
        match self.chat.kwargs_transform {
            Some(KwargsTransform::Hy4Effort) => Cow::Owned(hy4_kwargs(kwargs)),
            None => kwargs.map_or_else(|| Cow::Owned(JsonMap::new()), Cow::Borrowed),
        }
    }

    /// Renders through `write`, a whole render or a capture into a buffer, with
    /// every transform the spec declares applied.
    fn with_ctx<T>(
        &self,
        messages: &[Message],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
        write: impl FnOnce(&minijinja::Template<'_, '_>, &dyn ErasedCtx) -> Result<T, RenderError>,
    ) -> Result<T, RenderError> {
        let messages = self.aliased(messages);
        let kwargs = self.render_kwargs(kwargs);
        let served: Option<Vec<JsonValue>> =
            self.chat
                .tool_transform
                .map(|ToolTransform::VllmFunctionDefinition| {
                    tools.into_iter().flatten().map(served_tool).collect()
                });
        let tools = served.as_deref().or(tools);
        let tools = match self.chat.tools {
            ToolsArg::AsGiven => tools,
            ToolsArg::NoneWhenEmpty => tools.filter(|t| !t.is_empty()),
            ToolsArg::EmptyList => Some(tools.unwrap_or(&[])),
        };
        let tmpl = self.env.get_template("chat")?;
        let ordered = if self.chat.orders_tool_results {
            order_tool_results(&messages)
        } else {
            None
        };
        let context = || Context(self.chat.context);
        match ordered {
            Some(ordered) => write(
                &tmpl,
                &RenderCtx {
                    kwargs: &kwargs,
                    messages: &ordered,
                    tools,
                    add_generation_prompt,
                    context: context(),
                },
            ),
            None => write(
                &tmpl,
                &RenderCtx {
                    kwargs: &kwargs,
                    messages: &messages,
                    tools,
                    add_generation_prompt,
                    context: context(),
                },
            ),
        }
    }

    pub(crate) fn render(
        &self,
        messages: &[Message],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
    ) -> Result<String, RenderError> {
        self.with_ctx(
            messages,
            tools,
            add_generation_prompt,
            kwargs,
            |tmpl, ctx| ctx.render(tmpl),
        )
    }

    /// The delimiter this contract appends after the generation prompt, which
    /// only a `Suffix` switch asks for: its template has no switch, and the
    /// renderer opens or closes the region instead.
    fn prompt_suffix(&self, kwargs: Option<&JsonMap<String, JsonValue>>) -> Option<&'static str> {
        if self.chat.kwargs_transform.is_some() {
            return None;
        }
        tokenizer_core::reasoning::resolved_suffix(Some(self.reasoning), kwargs)
    }

    fn block_key(m: &Message) -> u64 {
        let mut h = crate::cache::cache_hasher();
        m.hash_fields(&mut h);
        h.finish()
    }

    fn render_decomposed(
        &mut self,
        messages: &[Message],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
    ) -> Option<String> {
        if !self.chat.decomposes || self.decomposition_unsafe || !self.caching {
            return None;
        }
        // The template hoists a leading run of these into its opening spans, so they
        // belong to the head.
        let head_len = messages
            .iter()
            .take_while(|m| self.hoisted_when_leading(m))
            .count();
        let head = &messages[..head_len];

        let key = {
            let mut h = crate::cache::cache_hasher();
            head.len().hash(&mut h);
            for m in head {
                m.hash_fields(&mut h);
            }
            crate::whole_prompt::hash_tools_and_kwargs(&mut h, tools, kwargs);
            h.finish()
        };
        // Keyed on the config, not "is this an append": a turn appends a user AND an
        // assistant message, so "all but the last is cached" fails every turn.
        if self.decomposed.as_ref().is_none_or(|d| d.key != key) {
            let base = self.render(head, tools, false, kwargs).ok()?;
            let with_gen = self.render(head, tools, true, kwargs).ok()?;
            let generation = with_gen.strip_prefix(base.as_str())?.to_string();
            let empty_base = self.render(&[], None, false, kwargs).ok()?;
            self.blocks.clear();
            self.blocks_bytes = 0;
            self.decomposed = Some(Decomposed {
                key,
                base,
                generation,
                empty_base,
                validated: false,
            });
        }

        let mut scaffold = self.decomposed.take()?;
        let mut out = String::with_capacity(scaffold.base.len() * 2);
        out.push_str(&scaffold.base);
        let mut blockable = true;
        for m in &messages[head_len..] {
            let mkey = Self::block_key(m);
            if !self.blocks.contains_key(&mkey) {
                // Wholesale clear rather than LRU bookkeeping, matching `SegmentCache`.
                if self.blocks_bytes > BLOCK_CACHE_LIMIT {
                    self.blocks.clear();
                    self.blocks_bytes = 0;
                }
                let block = if self.hoisted_when_leading(m) {
                    // Alone it would lead and be hoisted, so it is rendered behind a user
                    // turn, where it reaches the message loop as it does in place.
                    let lead = Message::new("user", "");
                    let before = self.render(std::slice::from_ref(&lead), None, false, kwargs);
                    let after = self.render(&[lead, m.clone()], None, false, kwargs);
                    before.ok().zip(after.ok()).and_then(|(before, after)| {
                        after.strip_prefix(before.as_str()).map(str::to_string)
                    })
                } else {
                    self.render(std::slice::from_ref(m), None, false, kwargs)
                        .ok()
                        .and_then(|rendered| {
                            rendered
                                .get(scaffold.empty_base.len()..)
                                .map(str::to_string)
                        })
                };
                self.blocks_bytes += block.as_ref().map_or(0, String::len);
                self.blocks.insert(mkey, block);
            }
            match self.blocks.get(&mkey) {
                Some(Some(block)) => out.push_str(block),
                _ => {
                    blockable = false;
                    break;
                }
            }
        }
        if blockable && add_generation_prompt {
            out.push_str(&scaffold.generation);
        }
        // Earn trust once per config; a mismatch stops decomposition for this framing.
        let assembled = if !blockable {
            None
        } else if scaffold.validated {
            Some(out)
        } else {
            match self.render(messages, tools, add_generation_prompt, kwargs) {
                Ok(full) if full == out => {
                    scaffold.validated = true;
                    Some(out)
                }
                Ok(full) => {
                    self.decomposition_unsafe = true;
                    Some(full)
                }
                Err(_) => None,
            }
        };
        self.decomposed = Some(scaffold);
        assembled
    }

    /// Into a reused buffer: a fresh `String` per turn is a prompt-sized alloc and copy.
    fn render_into(
        &mut self,
        messages: &[Message],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
    ) -> Result<(), RenderError> {
        if let Some(prompt) = self.render_decomposed(messages, tools, add_generation_prompt, kwargs)
        {
            self.render_buf.hold(&prompt);
            return Ok(());
        }
        let mut buf = std::mem::replace(&mut self.render_buf, RenderBuf::new());
        let result = buf.render(|out| {
            self.with_ctx(
                messages,
                tools,
                add_generation_prompt,
                kwargs,
                |tmpl, ctx| ctx.render_to(tmpl, out),
            )
        });
        self.render_buf = buf;
        result
    }

    /// Whether decomposition is on and its assembled prompt matched a full
    /// render for the current configuration.
    pub(crate) fn decomposition_validated(&self) -> bool {
        !self.decomposition_unsafe && self.decomposed.as_ref().is_some_and(|d| d.validated)
    }

    /// Drops every cache whose contents depend on the template.
    fn template_changed(&mut self) {
        self.blocks.clear();
        self.blocks_bytes = 0;
        self.decomposed = None;
        self.decomposition_unsafe = false;
    }
}

/// A [`RenderCtx`] whatever its message type, so one closure renders both the
/// borrowed and the reordered message lists.
trait ErasedCtx {
    fn render(&self, tmpl: &minijinja::Template<'_, '_>) -> Result<String, RenderError>;
    fn render_to(
        &self,
        tmpl: &minijinja::Template<'_, '_>,
        out: &mut Vec<u8>,
    ) -> Result<(), RenderError>;
}

impl<M: Serialize> ErasedCtx for RenderCtx<'_, M> {
    fn render(&self, tmpl: &minijinja::Template<'_, '_>) -> Result<String, RenderError> {
        tmpl.render(self)
    }

    fn render_to(
        &self,
        tmpl: &minijinja::Template<'_, '_>,
        out: &mut Vec<u8>,
    ) -> Result<(), RenderError> {
        tmpl.render_captured_to(self, out).map(|_| ())
    }
}

impl WholePromptFraming for TemplateFraming {
    const FAMILY: &'static str = "template";
    type Msg = Message;

    fn family_name(&self) -> &'static str {
        self.chat.encoder
    }

    /// Hands off for a family that maps its own kwargs, which no
    /// [`ReasoningSpec`] can state.
    fn reasoning(&self) -> Option<ReasoningSpec> {
        self.chat
            .kwargs_transform
            .is_none()
            .then_some(self.reasoning)
    }

    fn kwarg_defaults(&self) -> &'static [KwargDefault] {
        self.flavor.kwarg_defaults
    }

    fn renders_parts(&self) -> bool {
        self.chat.renders_parts
    }

    fn build_messages(&self, raw: &[RawMessage<'_>]) -> Vec<Message> {
        crate::raw::to_chat_messages::<String>(raw)
            .into_iter()
            .zip(raw)
            .map(|(m, raw)| {
                let parts = match &raw.content {
                    Some(RawContent::Parts(parts)) if self.chat.renders_parts => {
                        Some(parts.iter().map(template_part).collect())
                    }
                    _ => None,
                };
                let mut m = Message::from(m);
                if let Some(parts) = parts {
                    m.content = Some(parts);
                }
                m
            })
            .collect()
    }

    fn render_and_encode(
        &mut self,
        messages: &[Message],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
        out: &mut Vec<u32>,
    ) -> Result<(), i32> {
        self.render_into(messages, tools, add_generation_prompt, kwargs)
            .map_err(|e| EncoderError::from_render(&e).to_code())?;
        let rendered = self
            .render_buf
            .as_str()
            .map_err(|_| EncoderError::EncodeFailed.to_code())?;
        // Specials arrive inline and are isolated to their ids, matching HF
        // `encode(rendered, add_special_tokens=False)`.
        let tokenizer = self.tokenizer();
        if self.caching && self.chat.caches_segments {
            tokenizer.encode_segments_cached(rendered, &mut self.segments, out);
        } else {
            out.extend_from_slice(&tokenizer.encode(rendered, None));
        }
        // A `Suffix` switch's delimiter is a single added token, so encoding it
        // alone appends exactly one id.
        if add_generation_prompt && let Some(suffix) = self.prompt_suffix(kwargs) {
            out.extend_from_slice(&tokenizer.encode(suffix, None));
        }
        Ok(())
    }

    fn decode_raw(&self, tokens: &[u32], skip_special_tokens: bool) -> Option<Vec<u8>> {
        self.tokenizer().decode_raw(tokens, skip_special_tokens)
    }

    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        self.tokenizer().decode_result(tokens, skip_special_tokens)
    }
}

/// The chat encoder of a template-framed family. Not thread-safe per
/// instance; callers pool instances and round-robin.
pub type TemplateEncoder = WholePromptEncoder<TemplateFraming>;

impl WholePromptEncoder<TemplateFraming> {
    /// `spec`'s encoder at the flavor labelled `label`, rendering `template`,
    /// the checkpoint's own, with the family's patches.
    ///
    /// # Errors
    ///
    /// A family with no [`ChatSpec`] or no tables, a label it has no flavor
    /// for, or a template its patches refuse or that does not compile.
    pub fn for_flavor(
        spec: &'static FamilySpec,
        label: &str,
        template: &str,
        config: Config,
    ) -> Result<Self, String> {
        let chat = chat_of(spec)?;
        if !spec.has_tables() {
            return Err(format!("{} has no tokenizer tables", spec.name));
        }
        let flavor = flavor_labelled(spec, chat, label)?;
        Ok(WholePromptEncoder::from_framing(
            TemplateFraming {
                spec,
                chat,
                flavor,
                env: flavor_environment(spec, chat, flavor, template)?,
                reasoning: spec.reasoning_for(flavor.label),
                segments: SegmentCache::new(spec.load()),
                render_buf: RenderBuf::new(),
                blocks: std::collections::HashMap::new(),
                blocks_bytes: 0,
                decomposed: None,
                decomposition_unsafe: false,
                caching: config.enable_cache,
            },
            config,
        ))
    }

    /// Selects the flavor labelled `label`, rendering `template`: its
    /// environment and reasoning contract with that template.
    ///
    /// Drops every cache whose contents depend on the template, so switching
    /// after an encode serves this flavor's prompt rather than the previous
    /// one's. `segments` survives: it caches per-message token runs, which the
    /// template does not shape.
    ///
    /// # Errors
    ///
    /// A label the family has no flavor for, or a template its patches refuse
    /// or that does not compile.
    pub fn with_flavor(mut self, label: &str, template: &str) -> Result<Self, String> {
        let (spec, chat) = (self.framing.spec, self.framing.chat);
        let flavor = flavor_labelled(spec, chat, label)?;
        self.framing.env = flavor_environment(spec, chat, flavor, template)?;
        self.framing.flavor = flavor;
        self.framing.reasoning = spec.reasoning_for(flavor.label);
        self.framing.template_changed();
        // Keyed on the request, not the template, and read before any render.
        self.clear_cache();
        Ok(self)
    }

    /// The family this encoder renders.
    #[must_use]
    pub fn spec(&self) -> &'static FamilySpec {
        self.framing.spec
    }

    /// The label of the flavor this encoder renders.
    #[must_use]
    pub fn flavor(&self) -> &'static str {
        self.framing.flavor.label
    }

    /// Whether this family maps its own kwargs, and how: the rule
    /// [`Self::reasoning`] cannot state.
    #[must_use]
    pub fn kwargs_transform(&self) -> Option<KwargsTransform> {
        self.framing.chat.kwargs_transform
    }

    pub fn segment_cache_len(&self) -> usize {
        self.framing.segments.len()
    }

    pub fn block_cache_len(&self) -> usize {
        self.framing.blocks.len()
    }

    /// The shell's `clear_cache` alone leaves the segment and block caches, the larger two.
    pub fn clear_all_caches(&mut self) {
        self.clear_cache();
        self.framing.segments.clear();
        self.framing.template_changed();
    }

    /// HF's `apply_chat_template(tokenize=False)`: the prompt string, unencoded.
    ///
    /// Resolves reasoning first, as the encoding path does, so a caller's
    /// generic thinking flag renders as the template's own switch here too.
    ///
    /// # Errors
    ///
    /// What the template raises.
    pub fn render_prompt(
        &self,
        messages: &[Message],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
    ) -> Result<String, minijinja::Error> {
        let resolved = tokenizer_core::reasoning::resolved_kwargs(self.framing.reasoning(), kwargs);
        let prompt =
            self.framing
                .render(messages, tools, add_generation_prompt, resolved.as_deref())?;
        Ok(match self.framing.prompt_suffix(kwargs) {
            Some(suffix) if add_generation_prompt => prompt + suffix,
            _ => prompt,
        })
    }
}

fn chat_of(spec: &'static FamilySpec) -> Result<&'static ChatSpec, String> {
    spec.chat
        .ok_or_else(|| format!("{} is not rendered through its chat template", spec.name))
}

fn flavor_labelled(
    spec: &FamilySpec,
    chat: &'static ChatSpec,
    label: &str,
) -> Result<&'static ChatFlavor, String> {
    chat.flavor_labelled(label)
        .ok_or_else(|| format!("{} has no {label:?} chat flavor", spec.name))
}

/// `flavor`'s environment with `template`, patched, as its chat template.
fn flavor_environment(
    spec: &FamilySpec,
    chat: &ChatSpec,
    flavor: &ChatFlavor,
    template: &str,
) -> Result<Environment<'static>, String> {
    let mut env = environment(chat, flavor);
    env.add_template_owned("chat", patch_template(spec.name, chat, template)?)
        .map_err(|e| format!("{}'s {} chat template: {e}", spec.name, flavor.label))?;
    Ok(env)
}

/// Where `theirs`, the checkpoint's own template, renders a prompt differently
/// from the template a registered family's descriptor carries for `model`, or
/// `None` when the fast path serves the prompt it would. A built-in family
/// carries no template to render against, so `None` for it.
pub(crate) fn template_divergence(
    spec: &'static FamilySpec,
    theirs: &str,
    model: &str,
) -> Option<String> {
    let flavor = spec.chat?.flavor(model);
    crate::universal::template_divergence(
        theirs,
        spec.template_spec(flavor.label).source?,
        &spec.reasoning_for(flavor.label),
    )
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tokenizer_core::families::{gemma4::GEMMA4, glm5::GLM5, hy4::HY4_VL, qwen35::QWEN35};

    use super::*;

    #[test]
    fn every_built_in_chat_family_builds_every_flavor() {
        for spec in tokenizer_core::families::FAMILIES {
            let Some(chat) = spec.chat else { continue };
            for flavor in chat.flavors {
                let enc = crate::testing::template_encoder(spec, flavor.label, Config::default());
                assert_eq!(enc.flavor(), flavor.label);
                assert_eq!(enc.family_name(), chat.encoder);
            }
        }
    }

    #[test]
    fn a_model_name_selects_its_flavor() {
        for (spec, model, label) in [
            (&GEMMA4, "google/gemma-4-E2B-it", "nonthinking"),
            (&GEMMA4, "google/gemma-4-31B-it", "thinking"),
            (&QWEN35, "Qwen/Qwen3.5-27B", "qwen3.5"),
            (&QWEN35, "Qwen/Qwen3.6-35B-A3B", "qwen3.6"),
            (&QWEN35, "Qwen/Qwen3.8-27B", "qwen3.8"),
            (&QWEN35, "someone/fine-tune", "qwen3.8"),
            (&GLM5, "zai-org/GLM-5.3", "glm-5.3"),
        ] {
            let chat = spec.chat.expect("a template family");
            assert_eq!(chat.flavor(model).label, label, "{model}");
        }
    }

    #[test]
    fn a_family_without_a_chat_spec_is_refused() {
        let error = TemplateEncoder::for_flavor(
            &tokenizer_core::families::llama3::LLAMA3,
            "standard",
            "",
            Config::default(),
        )
        .err()
        .expect("Llama 3 is framed in code");
        assert!(
            error.contains("not rendered through its chat template"),
            "{error}"
        );
    }

    #[test]
    fn insert_before_applies_once_and_only_where_it_qualifies() {
        let patch = |source: &str| {
            insert_before(
                "f",
                "ANCHOR",
                "NEW ",
                &["needs"],
                &["done"],
                source.to_owned(),
            )
        };
        assert_eq!(patch("needs ANCHOR").expect("applies"), "needs NEW ANCHOR");
        assert_eq!(patch("ANCHOR").expect("does not qualify"), "ANCHOR");
        assert_eq!(
            patch("needs done ANCHOR").expect("already done"),
            "needs done ANCHOR"
        );
        assert!(patch("needs ANCHOR ANCHOR").is_err());
        assert!(patch("needs").is_err());
    }

    #[test]
    fn parts_reach_a_parts_rendering_template_as_a_list() {
        let enc = crate::testing::template_encoder(&HY4_VL, "hy4-vl", Config::default());
        let raw = [RawMessage {
            role: "user",
            content: Some(RawContent::Parts(vec![RawPart::Image, RawPart::Text("hi")])),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        }];
        let built = enc.framing.build_messages(&raw);
        assert_eq!(
            built[0].content,
            Some(json!([{"type": "image"}, {"type": "text", "text": "hi"}]))
        );
    }

    #[test]
    fn text_content_hashes_as_the_shared_message_does() {
        let mut a = crate::cache::cache_hasher();
        crate::chat_message::Message::<String>::new("user", "hi").hash_fields(&mut a);
        let mut b = crate::cache::cache_hasher();
        Message::new("user", "hi").hash_fields(&mut b);
        assert_eq!(a.finish(), b.finish());
    }
}
