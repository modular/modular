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
//! Port of DeepSeek V4.1's `encoding/encoding.py`. Render once, then encode
//! text segments around image blocks whose positions the renderer records.

use std::{
    collections::{HashMap, hash_map::RandomState},
    hash::{BuildHasher, Hash, Hasher},
    ops::Range,
};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokenizer_core::{
    DecodeResult, deepseek_v41, families::deepseek_v41::REASONING, reasoning::ReasoningSpec,
};

use crate::{
    EncoderError,
    cache::Config,
    python::python_truthy,
    raw::{RawContent, RawMessage, RawPart, normalize_tool_arguments},
    universal::json_dumps,
    whole_prompt::{HashRequestMsg, WholePromptEncoder, WholePromptFraming, hash_json},
};

pub const TOKENIZER_JSON_SHA256: &str =
    "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b";
const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const SYSTEM: &str = "<｜System｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const THINK: &str = "<think>";
const END_THINK: &str = "</think>";
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
/// The source of every image block a wire message carries. The encoder only
/// needs a block to have one; the pixels come from the request's images (MAX's
/// `_IMAGE_BLOCK`).
const IMAGE_SOURCE: &str = "request.images";
const TOOLS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/data/deepseek_v41_tools.txt"
));
const DSML: &str = "｜DSML｜";
/// The markers an assistant can generate and be handed back. They stay control
/// tokens in assistant content, reasoning and tool arguments, and nowhere else.
const GROUNDING: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

/// One piece of a prompt as it is rendered.
enum Piece {
    /// Text, encoded without matching added tokens, so caller text that spells
    /// a control token stays text.
    Text(String),
    /// A control token the template placed, encoded as its own id.
    Control(&'static str),
}

/// A prompt rendered as the reference's `_Prompt`: its text, with the control
/// tokens the template placed kept apart from the text around them.
#[derive(Default)]
struct Prompt(Vec<Piece>);

impl Prompt {
    fn text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(Piece::Text(last)) = self.0.last_mut() {
            last.push_str(text);
        } else {
            self.0.push(Piece::Text(text.to_owned()));
        }
    }
    fn control(&mut self, token: &'static str) {
        self.0.push(Piece::Control(token));
    }
    /// Pushes text in which each of `tokens` is a control token.
    fn text_with(&mut self, text: &str, tokens: &[&'static str]) {
        let mut cursor = 0;
        while let Some((start, token)) = tokens
            .iter()
            .filter_map(|token| text[cursor..].find(token).map(|at| (cursor + at, *token)))
            .min_by_key(|(start, _)| *start)
        {
            self.text(&text[cursor..start]);
            self.control(token);
            cursor = start + token.len();
        }
        self.text(&text[cursor..]);
    }
    /// Pushes assistant text, the reference's `_assistant_content`.
    fn assistant(&mut self, text: &str) {
        self.text_with(text, &GROUNDING);
    }
    fn append(&mut self, other: Prompt) {
        for piece in other.0 {
            match piece {
                Piece::Text(text) => self.text(&text),
                Piece::Control(token) => self.control(token),
            }
        }
    }
}

/// A rendered prompt: its text, the byte range of each control token in it, in
/// order, and the encoder-inserted image placeholders among them.
struct Rendered {
    text: String,
    controls: Vec<Range<usize>>,
    images: Vec<ImageSlot>,
}

fn empty_content() -> Value {
    Value::String(String::new())
}

/// A client that dumps its message objects without `exclude_none` writes
/// `tool_call_id: null` on turns that have none, and the generic raw reader
/// (`m.get("tool_call_id").and_then(as_str)`) treats that as absent — so an
/// explicit null deserializes to the same empty string a missing key gives.
/// `content`'s absent-vs-null distinction does not apply here: both spellings
/// render the empty string the reference prints for a missing id.
fn tool_call_id_null_as_empty<'de, D>(de: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(de)?.unwrap_or_default())
}

/// `None` is an absent `content` field; explicit JSON null stays `Some(Null)`.
/// The two render differently (a tool result block prints `None` for one and
/// empty text for the other), so `Deserialize` must not collapse them.
fn present_content<'de, D>(de: D) -> Result<Option<Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Value::deserialize(de).map(Some)
}

/// Structured content stays intact until image preprocessing and block joining.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(
        default,
        deserialize_with = "present_content",
        skip_serializing_if = "Option::is_none"
    )]
    pub content: Option<Value>,
    #[serde(default)]
    pub content_blocks: Option<Vec<Value>>,
    #[serde(default)]
    pub reasoning_content: Value,
    #[serde(default, deserialize_with = "tool_call_id_null_as_empty")]
    pub tool_call_id: String,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub response_format: Value,
    #[serde(default)]
    pub task: Option<String>,
    #[serde(default)]
    pub wo_eos: Value,
}

impl Message {
    pub(crate) fn new(role: &str) -> Self {
        Self {
            role: role.to_owned(),
            content: None,
            content_blocks: None,
            reasoning_content: Value::Null,
            tool_call_id: String::new(),
            tool_calls: None,
            tools: None,
            response_format: Value::Null,
            task: None,
            wo_eos: Value::Null,
        }
    }
}

/// `msg.get("content")`: absent reads back as null wherever the reference does
/// not substitute a default, which [`content_text`] and [`py_text`] render as
/// `""` and `None` respectively.
pub(crate) fn content_value(content: &Option<Value>) -> &Value {
    static NULL: Value = Value::Null;
    content.as_ref().unwrap_or(&NULL)
}

fn hash_option_json<H: Hasher>(h: &mut H, value: &Option<Value>) {
    match value {
        None => 0u8.hash(h),
        Some(value) => {
            1u8.hash(h);
            hash_json(h, value);
        }
    }
}

fn hash_option_vec<H: Hasher>(h: &mut H, values: &Option<Vec<Value>>) {
    match values {
        None => 0u8.hash(h),
        Some(values) => {
            1u8.hash(h);
            values.len().hash(h);
            for value in values {
                hash_json(h, value);
            }
        }
    }
}

impl HashRequestMsg for Message {
    /// Hashed over borrowed fields; `serde_json::to_value` would allocate a
    /// JSON clone of every message per request.
    fn hash_fields<H: Hasher>(&self, h: &mut H) {
        self.role.hash(h);
        hash_option_json(h, &self.content);
        hash_option_vec(h, &self.content_blocks);
        hash_json(h, &self.reasoning_content);
        self.tool_call_id.hash(h);
        hash_option_vec(h, &self.tool_calls);
        hash_option_vec(h, &self.tools);
        hash_json(h, &self.response_format);
        self.task.hash(h);
        hash_json(h, &self.wo_eos);
    }
}

pub struct DeepSeekV41Framing;
pub type DeepSeekV41 = WholePromptEncoder<DeepSeekV41Framing>;

impl DeepSeekV41 {
    pub fn new() -> Self {
        Self::new_with_config(Config::default())
    }
    pub fn new_with_config(config: Config) -> Self {
        Self::from_framing(DeepSeekV41Framing, config)
    }
    pub fn render_prompt(
        &self,
        messages: &[Message],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        kwargs: Option<&Map<String, Value>>,
    ) -> Result<String, i32> {
        validate_effective(messages.len(), tools, kwargs)?;
        let resolved = tokenizer_core::reasoning::resolved_kwargs(Some(REASONING), kwargs);
        render_prompt(messages, tools, add_generation_prompt, resolved.as_deref())
    }

    /// Renders the prompt and returns its encoder-inserted image
    /// placeholders in prompt order.
    pub fn render_prompt_with_images(
        &self,
        messages: &[Message],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        kwargs: Option<&Map<String, Value>>,
    ) -> Result<(String, Vec<ImageSlot>), i32> {
        validate_effective(messages.len(), tools, kwargs)?;
        let resolved = tokenizer_core::reasoning::resolved_kwargs(Some(REASONING), kwargs);
        render_prompt_with_images(messages, tools, add_generation_prompt, resolved.as_deref())
    }
}
impl Default for DeepSeekV41 {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) fn invalid<T>() -> Result<T, i32> {
    Err(crate::EncoderError::InvalidRequest.to_code())
}
/// The refusal when the rendered prompt does not place each image once.
const IMAGES_UNPLACED: &str = "each image must appear exactly once in the prompt";
pub(crate) fn to_json(value: &Value) -> String {
    json_dumps(value, ", ", ": ")
}
pub(crate) fn py_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        _ => crate::python::python_repr(value),
    }
}
pub(crate) fn content_text(value: &Value) -> String {
    if python_truthy(value) {
        py_text(value)
    } else {
        String::new()
    }
}
/// The refusal for an effort this model does not serve, worded as MAX's
/// `_resolve_budget` words it so both serving paths answer alike.
const INVALID_EFFORT: &str = "invalid value for 'reasoning_effort'; supported values are none, \
     minimal, low, medium, high, xhigh, max and ultra, or an integer from 1 to 100";
fn effort(kwargs: Option<&Map<String, Value>>) -> Result<u64, i32> {
    let value = match kwargs.and_then(|k| k.get("reasoning_effort")) {
        None | Some(Value::Null) => return Ok(75),
        Some(value) => value,
    };
    let budget = match value {
        Value::String(s) => match s.as_str() {
            "minimal" | "low" => Some(50),
            "medium" | "high" | "xhigh" => Some(75),
            "max" | "ultra" => Some(100),
            // Resolved to chat mode before rendering, so the budget is unused.
            "none" => Some(75),
            _ => None,
        },
        Value::Number(n) => n.as_u64().filter(|n| (1..=100).contains(n)),
        _ => None,
    };
    budget.ok_or_else(|| EncoderError::reject(INVALID_EFFORT))
}
/// Whether the request thinks, read from kwargs the reasoning resolution already ran over.
///
/// The decision is MAX Serve's, in
/// `max/python/max/pipelines/architectures/deepseekV41/reasoning_effort.py`: `thinking` or
/// `enable_thinking`, when either is present, turns thinking on if either is truthy; absent both,
/// thinking is on; `reasoning_effort: "none"` is chat. [`REASONING`] folds all of that into one
/// `thinking` flag, written only when thinking is off. A client `thinking_mode` is no key of this
/// family's, so it is dropped there and never read.
fn thinking_on(kwargs: Option<&Map<String, Value>>) -> bool {
    kwargs
        .and_then(|k| k.get("thinking"))
        .is_none_or(python_truthy)
}
/// Refuses what MAX's `_resolve_budget` refuses, whether or not the request thinks.
fn validate_kwargs(kwargs: Option<&Map<String, Value>>) -> Result<(), i32> {
    effort(kwargs).map(drop)
}
/// Whether the request renders a message: tools or a truthy response_format
/// earn a synthetic system message even for an empty conversation, and the
/// reference validates the effort on the first rendered message.
fn validate_effective(
    messages_len: usize,
    tools: Option<&[Value]>,
    kwargs: Option<&Map<String, Value>>,
) -> Result<(), i32> {
    let renders = messages_len > 0
        || tools.is_some_and(|t| !t.is_empty())
        || kwargs
            .and_then(|k| k.get("response_format"))
            .is_some_and(python_truthy);
    if renders {
        validate_kwargs(kwargs)
    } else {
        Ok(())
    }
}
/// `field` names where the function sits in the request (`tools.function` or
/// `tool_calls.function`), for the refusal message.
fn qualified_name(
    function: &Map<String, Value>,
    namespace: Option<&Value>,
    field: &str,
) -> Result<String, i32> {
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            EncoderError::reject(format!(
                "invalid value for '{field}.name'; expected a string"
            ))
        })?;
    let namespace = namespace
        .filter(|v| !v.is_null())
        .or_else(|| function.get("namespace").filter(|v| !v.is_null()));
    let namespace = match namespace {
        Some(Value::String(s)) => Some(s.as_str()),
        Some(Value::Object(o)) => Some(o.get("name").and_then(Value::as_str).ok_or_else(|| {
            EncoderError::reject(format!(
                "invalid value for '{field}.namespace.name'; expected a string"
            ))
        })?),
        None => None,
        _ => {
            return Err(EncoderError::reject(format!(
                "invalid value for '{field}.namespace'; expected a string or an object"
            )));
        }
    };
    let (namespace, name) = if let Some((prefix, bare)) = name.split_once("::") {
        if let Some(namespace) = namespace.filter(|n| *n != prefix) {
            return Err(EncoderError::reject(format!(
                "invalid value for '{field}.namespace'; '{namespace}' conflicts with the \
                 '{prefix}' namespace in the tool name"
            )));
        }
        (Some(prefix), bare)
    } else {
        (namespace, name)
    };
    if name.contains("::") {
        return Err(EncoderError::reject(format!(
            "invalid value for '{field}.name'; a tool name may contain at most one '::'"
        )));
    }
    if namespace.is_some_and(|n| n.contains("::")) {
        return Err(EncoderError::reject(format!(
            "invalid value for '{field}.namespace'; a namespace must not contain '::'"
        )));
    }
    Ok(namespace.map_or_else(|| name.to_owned(), |n| format!("{n}::{name}")))
}
fn render_tools(tools: &[Value]) -> Result<Prompt, i32> {
    let mut schemas = Vec::new();
    for tool in tools {
        let mut function = tool
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                EncoderError::reject("invalid value for 'tools.function'; expected an object")
            })?
            .clone();
        if let Some(namespace) = tool.get("namespace").filter(|v| !v.is_null()) {
            function.insert("namespace".into(), namespace.clone());
        }
        let name = qualified_name(&function, None, "tools.function")?;
        function.insert("name".into(), Value::String(name));
        if let Some(Value::Object(namespace)) = function.shift_remove("namespace")
            && let Some(description) = namespace.get("description").filter(|v| python_truthy(v))
        {
            let description = description.as_str().ok_or_else(|| {
                EncoderError::reject(
                    "invalid value for 'tools.namespace.description'; expected a string",
                )
            })?;
            let previous = match function.get("description").filter(|v| python_truthy(v)) {
                Some(value) => value.as_str().ok_or_else(|| {
                    EncoderError::reject(
                        "invalid value for 'tools.function.description'; expected a string",
                    )
                })?,
                None => "",
            };
            function.insert(
                "description".into(),
                Value::String(format!("{description}\n{previous}")),
            );
        }
        schemas.push(to_json(&Value::Object(function)));
    }
    // Every DSML and thinking token in the template is one the reference
    // substitutes as a control token; the schemas are caller text.
    let (head, tail) = TOOLS
        .split_once("{tool_schemas}")
        .expect("the tools template holds the schemas");
    let template_tokens = [DSML, THINK, END_THINK];
    let mut prompt = Prompt::default();
    prompt.text_with(head, &template_tokens);
    prompt.text(&schemas.join("\n"));
    prompt.text_with(tail, &template_tokens);
    Ok(prompt)
}
/// Pushes `<{DSML}{tag}`, the opening of a DSML tag.
fn push_dsml_tag(prompt: &mut Prompt, open: &str, tag: &str) {
    prompt.text(open);
    prompt.control(DSML);
    prompt.text(tag);
}
fn render_calls(calls: &[Value]) -> Result<Prompt, i32> {
    let mut prompt = Prompt::default();
    push_dsml_tag(&mut prompt, "\n\n<", " calls>\n");
    for (index, call) in calls.iter().enumerate() {
        if index > 0 {
            prompt.text("\n");
        }
        let function = call
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                EncoderError::reject("invalid value for 'tool_calls.function'; expected an object")
            })?;
        let namespace = call.get("namespace").filter(|v| python_truthy(v));
        let name = qualified_name(function, namespace, "tool_calls.function")?;
        let original = function
            .get("arguments")
            .ok_or_else(|| EncoderError::reject("tool_calls.function.arguments is required"))?;
        let mut arguments = original.clone();
        for _ in 0..2 {
            let Some(s) = arguments.as_str() else { break };
            let Ok(parsed) = serde_json::from_str(s) else {
                break;
            };
            arguments = parsed;
        }
        if !arguments.is_object() {
            arguments = json!({"arguments":original});
        }
        push_dsml_tag(&mut prompt, "<", &format!(" invoke name=\"{name}\">\n"));
        for (index, (key, value)) in arguments
            .as_object()
            .ok_or_else(|| {
                EncoderError::reject(
                    "invalid value for 'tool_calls.function.arguments'; expected an object",
                )
            })?
            .iter()
            .enumerate()
        {
            let (is_string, body) = match value {
                Value::String(s) => ("true", s.clone()),
                _ => ("false", to_json(value)),
            };
            if index > 0 {
                prompt.text("\n");
            }
            push_dsml_tag(&mut prompt, "<", " parameter name=\"");
            prompt.assistant(key);
            prompt.text(&format!("\" string=\"{is_string}\">"));
            prompt.assistant(&body);
            push_dsml_tag(&mut prompt, "</", " parameter>");
        }
        push_dsml_tag(&mut prompt, "\n</", " invoke>");
    }
    push_dsml_tag(&mut prompt, "\n</", " calls>");
    Ok(prompt)
}
/// An image placeholder the encoder inserted for an image block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSlot {
    /// Byte offset of the placeholder in the prompt.
    pub offset: usize,
    /// Position of the image block among the request's image blocks.
    pub image_index: usize,
}

fn process_blocks<F: FnMut() -> String>(
    blocks: &mut [Value],
    image_text: &mut F,
) -> Result<(), i32> {
    for block in blocks {
        let Some(object) = block.as_object_mut() else {
            continue;
        };
        match object.get("type").and_then(Value::as_str) {
            Some("image" | "image_url") => {
                let valid = if object.get("type").and_then(Value::as_str) == Some("image_url") {
                    match object.get("image_url") {
                        Some(Value::String(s)) => !s.is_empty(),
                        Some(Value::Object(o)) => o.get("url").is_some_and(python_truthy),
                        _ => false,
                    }
                } else {
                    ["source", "url", "data"]
                        .iter()
                        .any(|k| object.get(*k).is_some_and(python_truthy))
                };
                if !valid {
                    return Err(EncoderError::reject(
                        "invalid image content part; expected a nonempty 'image_url.url', \
                         'source', 'url' or 'data'",
                    ));
                }
                *block = json!({"type":"text","text":image_text()});
            }
            // Caller text remains distinct from the marker inserted above.
            Some("tool_result") => {
                if let Some(Value::Array(content)) = object.get_mut("content") {
                    process_blocks(content, image_text)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}
fn process_images<F: FnMut() -> String>(
    messages: &mut [Message],
    image_text: &mut F,
) -> Result<(), i32> {
    for msg in messages {
        // The reference pops a list `content` into `content_blocks`, so the
        // field reads back absent (an empty string in `msg.get("content", "")`).
        if msg.content_blocks.is_none()
            && let Some(Value::Array(blocks)) = &msg.content
        {
            msg.content_blocks = Some(blocks.clone());
            msg.content = None;
        }
        if let Some(blocks) = msg.content_blocks.as_mut().filter(|b| !b.is_empty()) {
            process_blocks(blocks, image_text)?;
            if !content_value(&msg.content).is_string() {
                let texts = blocks
                    .iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                    .map(|b| match b.get("text") {
                        Some(v) => v.as_str().map(str::to_owned).ok_or_else(text_not_a_string),
                        None => Ok(String::new()),
                    })
                    .collect::<Result<Vec<_>, i32>>()?;
                msg.content = Some(Value::String(texts.join("\n\n")));
            }
        }
    }
    Ok(())
}
fn merge_messages(messages: Vec<Message>) -> Vec<Message> {
    let mut merged: Vec<Message> = Vec::new();
    for mut msg in messages {
        if msg.role == "tool" {
            let content = match &msg.content_blocks {
                Some(blocks)
                    if !blocks.is_empty() && !matches!(msg.content, Some(Value::String(_))) =>
                {
                    Value::Array(blocks.clone())
                }
                _ => msg.content.clone().unwrap_or_else(empty_content),
            };
            let block = json!({
                "type":"tool_result",
                "tool_use_id":msg.tool_call_id,
                "content":content,
            });
            if let Some(previous) = merged
                .last_mut()
                .filter(|m| m.role == "user" && m.content_blocks.is_some())
            {
                previous.content_blocks.as_mut().unwrap().push(block);
            } else {
                let mut user = Message::new("user");
                user.content_blocks = Some(vec![block]);
                merged.push(user);
            }
        } else if msg.role == "user" {
            let blocks = msg
                .content_blocks
                .take()
                .unwrap_or_else(|| match &msg.content {
                    Some(Value::Array(blocks)) => blocks.clone(),
                    content => vec![json!({
                        "type":"text",
                        "text":content.clone().unwrap_or_else(empty_content),
                    })],
                });
            if let Some(previous) = merged
                .last_mut()
                .filter(|m| m.role == "user" && m.content_blocks.is_some() && m.task.is_none())
            {
                previous.content_blocks.as_mut().unwrap().extend(blocks);
            } else {
                msg.content_blocks = Some(blocks);
                merged.push(msg);
            }
        } else {
            merged.push(msg);
        }
    }
    merged
}
pub(crate) fn sort_results(messages: &mut [Message]) {
    let mut order = HashMap::new();
    for msg in messages {
        if msg.role == "assistant"
            && let Some(calls) = msg.tool_calls.as_ref().filter(|c| !c.is_empty())
        {
            order.clear();
            for (i, call) in calls.iter().enumerate() {
                if let Some(id) = call
                    .get("id")
                    .filter(|v| python_truthy(v))
                    .or_else(|| call.pointer("/function/id"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    order.insert(id.to_owned(), i);
                }
            }
        } else if msg.role == "user"
            && !order.is_empty()
            && let Some(blocks) = msg.content_blocks.as_mut()
        {
            let mut tools = blocks
                .iter()
                .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
                .cloned()
                .collect::<Vec<_>>();
            tools.sort_by_key(|b| {
                order
                    .get(b.get("tool_use_id").and_then(Value::as_str).unwrap_or(""))
                    .copied()
                    .unwrap_or(0)
            });
            let mut tools = tools.into_iter();
            for block in blocks {
                if block.get("type").and_then(Value::as_str) == Some("tool_result") {
                    *block = tools.next().unwrap();
                }
            }
        }
    }
}
/// A user message holding only tool results continues the current turn, so
/// its reasoning survives `drop_thinking`.
fn last_user(messages: &[Message]) -> Option<usize> {
    messages
        .iter()
        .enumerate()
        .rfind(|(i, m)| {
            (m.role == "user" || (*i > 0 && m.role == "system"))
                && m.content_blocks
                    .as_ref()
                    .filter(|b| !b.is_empty())
                    .is_none_or(|blocks| {
                        blocks.iter().any(|b| {
                            matches!(
                                b.get("type").and_then(Value::as_str),
                                Some("text" | "image" | "image_url")
                            )
                        })
                    })
        })
        .map(|(i, _)| i)
}
fn drop_history(messages: Vec<Message>) -> Vec<Message> {
    let last = last_user(&messages);
    messages
        .into_iter()
        .enumerate()
        .filter_map(|(i, mut msg)| {
            if matches!(
                msg.role.as_str(),
                "user" | "system" | "tool" | "latest_reminder" | "direct_search_results"
            ) || last.is_none_or(|last| i >= last)
            {
                Some(msg)
            } else if msg.role == "assistant" {
                msg.reasoning_content = Value::Null;
                Some(msg)
            } else {
                None
            }
        })
        .collect()
}
fn block_not_an_object() -> i32 {
    EncoderError::reject("invalid value for 'content'; expected an array of content-part objects")
}
fn text_not_a_string() -> i32 {
    EncoderError::reject("invalid value for 'content.text'; expected a string")
}
pub(crate) fn render_blocks(blocks: &[Value]) -> Result<String, i32> {
    let mut parts = Vec::new();
    for block in blocks {
        let object = block.as_object().ok_or_else(block_not_an_object)?;
        let kind = object.get("type").and_then(Value::as_str);
        match kind {
            Some("text") => parts.push(
                match object.get("text") {
                    Some(v) => v.as_str().ok_or_else(text_not_a_string)?,
                    None => "",
                }
                .to_owned(),
            ),
            Some("tool_result") => {
                let body = match object.get("content") {
                    Some(Value::Array(blocks)) => render_blocks_as_text(blocks)?,
                    Some(value) => py_text(value),
                    None => String::new(),
                };
                parts.push(format!("<tool_result>{body}</tool_result>"));
            }
            _ => parts.push(format!("[Unsupported {}]", kind.unwrap_or("None"))),
        }
    }
    Ok(parts.join("\n\n"))
}
fn render_blocks_as_text(blocks: &[Value]) -> Result<String, i32> {
    let mut parts = Vec::new();
    for block in blocks {
        let object = block.as_object().ok_or_else(block_not_an_object)?;
        parts.push(
            if object.get("type").and_then(Value::as_str) == Some("text") {
                match object.get("text") {
                    Some(v) => v.as_str().ok_or_else(text_not_a_string)?,
                    None => "",
                }
                .to_owned()
            } else {
                format!(
                    "[Unsupported {}]",
                    object
                        .get("type")
                        .map(py_text)
                        .unwrap_or_else(|| "None".into())
                )
            },
        );
    }
    Ok(parts.join("\n\n"))
}
fn render_message(
    index: usize,
    messages: &[Message],
    thinking: bool,
    drop: bool,
    budget: u64,
    final_transition: bool,
) -> Result<Prompt, i32> {
    let msg = &messages[index];
    let last = last_user(messages);
    let mut prompt = Prompt::default();
    if index == 0 && (thinking || msg.role == "system") {
        prompt.control(SYSTEM);
    }
    if index == 0 && thinking {
        prompt.text(&format!("Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"));
    }
    match msg.role.as_str() {
        "system" => {
            if index > 0 {
                prompt.control(SYSTEM);
            }
            prompt.text(&content_text(content_value(&msg.content)));
            if let Some(tools) = msg.tools.as_ref().filter(|t| !t.is_empty()) {
                prompt.text("\n\n");
                prompt.append(render_tools(tools)?);
            }
            if python_truthy(&msg.response_format) {
                prompt.text(&format!("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",to_json(&msg.response_format)));
            }
        }
        "user" => {
            prompt.control(USER);
            prompt.text(
                &match msg.content_blocks.as_ref().filter(|b| !b.is_empty()) {
                    Some(blocks) => render_blocks(blocks)?,
                    None => content_text(content_value(&msg.content)),
                },
            );
        }
        "latest_reminder" => {
            prompt.control("<｜latest_reminder｜>");
            prompt.text(&py_text(content_value(&msg.content)));
        }
        "assistant" => {
            let previous_task = index > 0 && messages[index - 1].task.is_some();
            if thinking && !previous_task && (!drop || last.is_none_or(|last| index > last)) {
                prompt.assistant(&content_text(&msg.reasoning_content));
                prompt.control(END_THINK);
            }
            prompt.assistant(&content_text(content_value(&msg.content)));
            if let Some(calls) = msg.tool_calls.as_ref().filter(|c| !c.is_empty()) {
                prompt.append(render_calls(calls)?);
            }
            if !python_truthy(&msg.wo_eos) {
                prompt.control(EOS);
            }
        }
        role => {
            return Err(EncoderError::reject(format!(
                "'{role}' is not a supported role"
            )));
        }
    }
    if index + 1 < messages.len() {
        if !matches!(
            messages[index + 1].role.as_str(),
            "assistant" | "latest_reminder"
        ) {
            return Ok(prompt);
        }
    } else if !final_transition {
        return Ok(prompt);
    }
    if let Some(task) = &msg.task {
        let token = match task.as_str() {
            "action" => "<｜action｜>",
            "query" => "<｜query｜>",
            "authority" => "<｜authority｜>",
            "domain" => "<｜domain｜>",
            "title" => "<｜title｜>",
            "read_url" => "<｜read_url｜>",
            _ => {
                return Err(EncoderError::reject(
                    "invalid value for 'task'; supported values are action, query, authority, \
                     domain, title and read_url",
                ));
            }
        };
        if task == "action" {
            prompt.control(ASSISTANT);
            prompt.control(if thinking { THINK } else { END_THINK });
        }
        prompt.control(token);
    } else if msg.role == "user" || (msg.role == "system" && index > 0) {
        prompt.control(ASSISTANT);
        prompt.control(
            if thinking && (!drop || last.is_none_or(|last| index >= last)) {
                THINK
            } else {
                END_THINK
            },
        );
    }
    Ok(prompt)
}

fn render_prompt(
    messages: &[Message],
    tools: Option<&[Value]>,
    agp: bool,
    kwargs: Option<&Map<String, Value>>,
) -> Result<String, i32> {
    Ok(render(messages, tools, agp, kwargs)?.text)
}

fn render_prompt_with_images(
    messages: &[Message],
    tools: Option<&[Value]>,
    agp: bool,
    kwargs: Option<&Map<String, Value>>,
) -> Result<(String, Vec<ImageSlot>), i32> {
    let rendered = render(messages, tools, agp, kwargs)?;
    Ok((rendered.text, rendered.images))
}

fn render(
    messages: &[Message],
    tools: Option<&[Value]>,
    agp: bool,
    kwargs: Option<&Map<String, Value>>,
) -> Result<Rendered, i32> {
    let image_marker = fresh_image_marker();
    let thinking = thinking_on(kwargs);
    let get = |key: &str| kwargs.and_then(|k| k.get(key));
    let drop = get("drop_thinking").is_none_or(python_truthy);
    let mut messages = messages.to_vec();
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        if messages.first().is_none_or(|m| m.role != "system") {
            messages.insert(0, Message::new("system"));
        }
        messages[0].tools = Some(tools.to_vec());
    }
    if let Some(format) = get("response_format").filter(|v| python_truthy(v)) {
        if messages.first().is_none_or(|m| m.role != "system") {
            messages.insert(0, Message::new("system"));
        }
        messages[0].response_format = format.clone();
    }
    // The budget is chosen for the effective conversation: a synthetic system
    // message is a rendered message, so its request's effort is used and
    // validated there (the reference asserts in `render_reasoning_effort` on
    // the first rendered message), while a bare empty conversation renders no
    // message and never reads the effort.
    let budget = if messages.is_empty() {
        75
    } else {
        effort(kwargs)?
    };
    let context: Vec<Message> = match get("context").filter(|v| python_truthy(v)) {
        Some(value) => serde_json::from_value(value.clone()).map_err(|_| {
            EncoderError::reject("invalid value for 'context'; expected an array of messages")
        })?,
        None => Vec::new(),
    };
    let context_original_len = context.len();
    let mut full = merge_messages(context);
    process_images(&mut full, &mut || IMAGE_PLACEHOLDER.to_owned())?;
    let context_merged_len = full.len();
    // Image blocks are numbered in message order, before tool results move
    // into call order, and each renders as a marker carrying its number.
    let mut messages = merge_messages(messages);
    let mut next_image = 0usize;
    process_images(&mut messages, &mut || {
        let text = format!("{image_marker}{next_image}{IMAGE_MARKER_END}");
        next_image += 1;
        text
    })?;
    full.append(&mut messages);
    sort_results(&mut full);
    let messages = full.split_off(context_merged_len);
    let mut context = full;
    let drop = drop
        && !context
            .iter()
            .chain(&messages)
            .any(|m| m.tools.as_ref().is_some_and(|t| !t.is_empty()));
    let context_len = if thinking && drop {
        drop_history(context.clone()).len()
    } else {
        context.len()
    };
    context.extend(messages);
    let full = if thinking && drop {
        drop_history(context)
    } else {
        context
    };
    let mut prompt = Prompt::default();
    if context_original_len == 0 && get("add_default_bos_token").is_none_or(python_truthy) {
        prompt.control(BOS);
    }
    for i in context_len..full.len() {
        prompt.append(render_message(i, &full, thinking, drop, budget, agp)?);
    }
    place_images(prompt, &image_marker, next_image)
}

/// A marker prefix for one render. It is keyed by the process's random hash
/// seed, so caller text cannot predict and forge it.
fn fresh_image_marker() -> String {
    let key = RandomState::new().hash_one(());
    format!("\u{fdd0}DSV41_IMAGE_{key:016x}_")
}

const IMAGE_MARKER_END: char = '\u{fdd2}';

/// Flattens `prompt`, replacing each numbered marker in its text with an image
/// placeholder, a control token, and recording the placeholder's slot.
/// Refuses unless every image block rendered exactly once.
fn place_images(prompt: Prompt, marker: &str, image_count: usize) -> Result<Rendered, i32> {
    let mut rendered = Rendered {
        text: String::new(),
        controls: Vec::new(),
        images: Vec::with_capacity(image_count),
    };
    for piece in prompt.0 {
        let marked = match piece {
            Piece::Control(token) => {
                let start = rendered.text.len();
                rendered.text.push_str(token);
                rendered.controls.push(start..rendered.text.len());
                continue;
            }
            Piece::Text(marked) if image_count > 0 => marked,
            Piece::Text(text) => {
                rendered.text.push_str(&text);
                continue;
            }
        };
        let mut cursor = 0;
        while let Some(offset) = marked[cursor..].find(marker) {
            let start = cursor + offset;
            let index_start = start + marker.len();
            let Some(index_len) = marked[index_start..].find(IMAGE_MARKER_END) else {
                return Err(EncoderError::reject(IMAGES_UNPLACED));
            };
            let Ok(image_index) = marked[index_start..index_start + index_len].parse() else {
                return Err(EncoderError::reject(IMAGES_UNPLACED));
            };
            rendered.text.push_str(&marked[cursor..start]);
            let offset = rendered.text.len();
            rendered.images.push(ImageSlot {
                offset,
                image_index,
            });
            rendered.text.push_str(IMAGE_PLACEHOLDER);
            rendered.controls.push(offset..rendered.text.len());
            cursor = index_start + index_len + IMAGE_MARKER_END.len_utf8();
        }
        rendered.text.push_str(&marked[cursor..]);
    }
    let mut indices: Vec<usize> = rendered
        .images
        .iter()
        .map(|slot| slot.image_index)
        .collect();
    indices.sort_unstable();
    if !indices.into_iter().eq(0..image_count) {
        return Err(EncoderError::reject(IMAGES_UNPLACED));
    }
    Ok(rendered)
}

/// Replaces each numbered marker in text with the placeholder and records its
/// slot, as [`place_images`] does.
#[cfg(test)]
fn replace_image_markers(
    marked: &str,
    marker: &str,
    image_count: usize,
) -> Result<(String, Vec<ImageSlot>), i32> {
    let rendered = place_images(
        Prompt(vec![Piece::Text(marked.to_owned())]),
        marker,
        image_count,
    )?;
    Ok((rendered.text, rendered.images))
}
/// A wire message's content. A message with an image part keeps its parts as
/// blocks, as MAX's `_flatten_message` does; any other message reads as its
/// text.
fn wire_content(message: &RawMessage<'_>) -> Option<Value> {
    match &message.content {
        Some(RawContent::Parts(parts))
            if parts.iter().any(|part| matches!(part, RawPart::Image)) =>
        {
            Some(Value::Array(
                parts
                    .iter()
                    .map(|part| match part {
                        RawPart::Text(text) => json!({"type": "text", "text": text}),
                        RawPart::Image => json!({"type": "image", "data": IMAGE_SOURCE}),
                    })
                    .collect(),
            ))
        }
        _ => message.text().map(|text| Value::String(text.into_owned())),
    }
}
impl WholePromptFraming for DeepSeekV41Framing {
    const FAMILY: &'static str = "deepseek-v4.1";
    type Msg = Message;
    fn reasoning(&self) -> Option<ReasoningSpec> {
        Some(REASONING)
    }
    fn validate_request(
        &self,
        len: usize,
        tools: Option<&[Value]>,
        kwargs: Option<&Map<String, Value>>,
    ) -> Result<(), i32> {
        validate_effective(len, tools, kwargs)
    }
    /// MAX's render resolves the effort on every request — its
    /// `resolve_reasoning_effort` rejects `0`, `false` and `"brutal"` even
    /// for a conversation that renders nothing and with thinking off — so
    /// the wire path checks the raw effort unconditionally, before generic
    /// reasoning translation can consume it.
    fn validate_wire_request(
        &self,
        _len: usize,
        _tools: Option<&[Value]>,
        kwargs: Option<&Map<String, Value>>,
    ) -> Result<(), i32> {
        validate_kwargs(kwargs)
    }
    /// The serving frontend passes only the thinking keys and `drop_thinking`
    /// (MAX's V4.1 `render_prompt`), so the reference renderer's own options —
    /// `context`, `response_format` and `add_default_bos_token` — are dropped
    /// from a wire request before validation, the cache hash and the render.
    fn wire_kwargs<'a>(
        &self,
        kwargs: Option<&'a Map<String, Value>>,
    ) -> Option<std::borrow::Cow<'a, Map<String, Value>>> {
        const DROPPED: [&str; 3] = ["context", "response_format", "add_default_bos_token"];
        let kwargs = kwargs?;
        if !DROPPED.iter().any(|key| kwargs.contains_key(*key)) {
            return Some(std::borrow::Cow::Borrowed(kwargs));
        }
        let mut kept = kwargs.clone();
        for key in DROPPED {
            kept.shift_remove(key);
        }
        Some(std::borrow::Cow::Owned(kept))
    }
    fn allows_empty_messages(&self) -> bool {
        true
    }
    fn decodes_tool_arguments(&self) -> bool {
        false
    }
    fn hash_borrowed_messages(&self) -> bool {
        false
    }
    /// An image part is an image block, so the encoder places the image token
    /// at its slot. Caller text, which the encoder reads as text wherever it
    /// stands, can never place one.
    fn renders_parts(&self) -> bool {
        true
    }
    /// V4.1's reference names no `developer` role, so a wire `developer` turn
    /// is built as the `system` turn it is (see [`crate::raw::role_as_system`]).
    /// The cache key is hashed from these built messages, so the two roles key
    /// and render identically.
    fn build_messages(&self, raw: &[RawMessage<'_>]) -> Vec<Message> {
        raw.iter()
            .map(|m| Message {
                role: crate::raw::role_as_system(m.role).to_owned(),
                content: wire_content(m),
                content_blocks: None,
                reasoning_content: m
                    .reasoning_content
                    .map(|c| Value::String(c.to_owned()))
                    .unwrap_or(Value::Null),
                tool_call_id: m.tool_call_id.unwrap_or("").to_owned(),
                tool_calls: (!m.tool_calls.is_empty()).then(|| {
                    m.tool_calls
                        .iter()
                        .map(|c| json!({"id":c.id,"function":{"name":c.name,"arguments":normalize_tool_arguments(c.args)}}))
                        .collect()
                }),
                tools: None,
                response_format: Value::Null,
                task: None,
                wo_eos: Value::Null,
            })
            .collect()
    }
    fn render_and_encode(
        &mut self,
        messages: &[Message],
        tools: Option<&[Value]>,
        agp: bool,
        kwargs: Option<&Map<String, Value>>,
        out: &mut Vec<u32>,
    ) -> Result<(), i32> {
        let Rendered { text, controls, .. } = render(messages, tools, agp, kwargs)?;
        let tokenizer = deepseek_v41();
        // The reference's `tokenize_prompt`: text never matches an added
        // token, so only the template places control tokens.
        let mut cursor = 0;
        for control in controls {
            tokenizer.encode_text_only_into(&text[cursor..control.start], out);
            // Whole, a control token encodes as its own id.
            tokenizer.encode_into(&text[control.clone()], None, out);
            cursor = control.end;
        }
        tokenizer.encode_text_only_into(&text[cursor..], out);
        Ok(())
    }
    fn decode_raw(&self, tokens: &[u32], skip: bool) -> Option<Vec<u8>> {
        Some(deepseek_v41().decode_with(tokens, skip).into_bytes())
    }
    fn decode_result(&self, tokens: &[u32], skip: bool) -> DecodeResult {
        deepseek_v41().decode_result(tokens, skip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ChatTokenizer,
        raw::{RawContent, RawToolCall},
    };

    #[test]
    fn wire_tool_arguments_match_max_serve_normalization() {
        for (args, normalized) in [
            (None, json!({})),
            (Some(""), json!({})),
            (Some("1"), json!(1)),
            (Some("null"), Value::Null),
            (Some("[1]"), json!([1])),
            (Some("\"text\""), json!("text")),
            (Some("{\"unit\":\"celsius\"}"), json!({"unit":"celsius"})),
            (Some("malformed"), json!("malformed")),
        ] {
            let mut wire = user_wire("Hi").into_iter().collect::<Vec<_>>();
            wire.push(RawMessage {
                role: "assistant",
                content: Some(RawContent::Text("")),
                name: None,
                reasoning_content: Some("Plan"),
                tool_call_id: None,
                tool_calls: vec![RawToolCall {
                    id: Some("c1"),
                    name: Some("weather"),
                    args,
                }],
            });
            let messages: Vec<Message> = serde_json::from_value(json!([
                {"role":"user","content":"Hi"},
                {"role":"assistant","content":"","reasoning_content":"Plan",
                 "tool_calls":[{"id":"c1","function":{"name":"weather","arguments":normalized}}]}
            ]))
            .unwrap();
            let kwargs = kwargs_of(json!({"drop_thinking":false}));
            let expected = DeepSeekV41::new()
                .encode_messages(&messages, None, true, Some(&kwargs))
                .unwrap();
            let mut encoder = DeepSeekV41::new();
            for _ in 0..2 {
                assert_eq!(
                    encoder
                        .encode_chat(&wire, None, true, Some(&kwargs))
                        .unwrap(),
                    expected,
                    "arguments {args:?}"
                );
            }
        }
    }
    fn goldens() -> Vec<Value> {
        let document: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/testdata/deepseek_v41_edge_goldens.json"
        )))
        .unwrap();
        document["cases"].as_array().unwrap().clone()
    }
    #[test]
    fn encoding_goldens_match_prompt_bytes_and_ids_including_five_official_vectors() {
        let mut official = 0;
        let mut refused = 0;
        let mut deviated = 0;
        for case in goldens() {
            let name = case["name"].as_str().unwrap();
            if case["kind"] == "text" {
                let ids = deepseek_v41().encode(case["text"].as_str().unwrap(), None);
                assert_eq!(
                    serde_json::to_value(&ids).unwrap(),
                    case["ref_ids"],
                    "{name}"
                );
                assert_eq!(
                    deepseek_v41().decode_with(&ids, false),
                    case["decode_keep"].as_str().unwrap(),
                    "{name}"
                );
                assert_eq!(
                    deepseek_v41().decode_with(&ids, true),
                    case["decode_skip"].as_str().unwrap(),
                    "{name}"
                );
                continue;
            }
            let messages: Vec<Message> = serde_json::from_value(case["messages"].clone()).unwrap();
            let tools = case["tools"].as_array().map(Vec::as_slice);
            let kwargs = case["kwargs"].as_object().unwrap();
            let agp = case["add_generation_prompt"].as_bool().unwrap();
            let mut encoder = DeepSeekV41::new();
            crate::take_request_rejection();
            let result = encoder.encode_messages(&messages, tools, agp, Some(kwargs));
            if case.get("ref_error").is_some() {
                refused += 1;
                assert_eq!(result, Err(5), "refusal {name}");
                // The reason is what the client's 400 reads.
                assert!(
                    crate::take_request_rejection().is_some(),
                    "refusal {name} records no reason"
                );
            } else {
                let rendered = encoder
                    .render_prompt(&messages, tools, agp, Some(kwargs))
                    .unwrap_or_else(|error| panic!("rendering refused {name}: {error}"));
                assert_eq!(
                    rendered,
                    case["ref_prompt"].as_str().unwrap(),
                    "prompt {name}"
                );
                assert_eq!(
                    serde_json::to_value(result.unwrap()).unwrap(),
                    case["ref_ids"],
                    "ids {name}"
                );
                if name.starts_with("official_") {
                    official += 1;
                }
                if case.get("deviation").is_some() {
                    deviated += 1;
                }
            }
        }
        assert_eq!(official, 5);
        // The reference's refusals of a typed image placeholder are the
        // deviations; every other refusal stands.
        assert!(refused >= 28);
        assert_eq!(deviated, 5);
    }
    #[test]
    fn effort_and_block_changes_invalidate_the_cached_prompt() {
        let mut encoder = DeepSeekV41::new();
        let messages=serde_json::from_value::<Vec<Message>>(json!([{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}])).unwrap();
        let default = encoder
            .encode_messages(&messages, None, true, None)
            .unwrap();
        for effort in [json!(1), json!(50), json!(100)] {
            let kwargs = json!({"reasoning_effort":effort})
                .as_object()
                .unwrap()
                .clone();
            assert_ne!(
                encoder
                    .encode_messages(&messages, None, true, Some(&kwargs))
                    .unwrap(),
                default
            );
        }
        assert_eq!(
            encoder
                .encode_messages(&messages, None, true, None)
                .unwrap(),
            default
        );
    }
    #[test]
    fn wire_errors_and_thinking_ids_are_v41() {
        let raw = [RawMessage {
            role: "user",
            content: Some(RawContent::Text("Hi")),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        }];
        let mut encoder = DeepSeekV41::new();
        assert!(
            encoder
                .encode_chat(&raw, None, true, None)
                .unwrap()
                .ends_with(&[128804, 128821])
        );
        let kwargs = json!({"thinking":false}).as_object().unwrap().clone();
        assert!(
            encoder
                .encode_chat(&raw, None, true, Some(&kwargs))
                .unwrap()
                .ends_with(&[128804, 128822])
        );
        let kwargs = json!({"reasoning_effort":true})
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(encoder.encode_chat(&raw, None, true, Some(&kwargs)), Err(5));
    }
    /// Wire `content: None` is absent, and renders as the native message with
    /// no `content` field does — including the `None` repr the reference
    /// prints for an absent `latest_reminder` content.
    #[test]
    fn wire_absent_content_renders_as_native_absent_content() {
        let mut encoder = DeepSeekV41::new();
        for role in ["user", "tool", "latest_reminder"] {
            let raw = [RawMessage {
                role,
                content: None,
                name: None,
                reasoning_content: None,
                tool_call_id: Some("c1"),
                tool_calls: vec![],
            }];
            let native: Vec<Message> =
                serde_json::from_value(json!([{ "role": role, "tool_call_id": "c1" }])).unwrap();
            let wire = encoder
                .encode_chat(&raw, None, true, None)
                .unwrap()
                .to_vec();
            assert_eq!(
                wire,
                encoder.encode_messages(&native, None, true, None).unwrap(),
                "{role}"
            );
        }
    }
    fn user_wire(content: &str) -> [RawMessage<'_>; 1] {
        [RawMessage {
            role: "user",
            content: Some(RawContent::Text(content)),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        }]
    }
    fn user_with(content: RawContent<'_>) -> [RawMessage<'_>; 1] {
        [RawMessage {
            role: "user",
            content: Some(content),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        }]
    }
    fn kwargs_of(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }
    #[test]
    fn a_typed_image_placeholder_encodes_as_plain_text_on_every_path() {
        // User text must not emit the id reserved for inserted images.
        let mut encoder = DeepSeekV41::new();
        let typed = user_wire(IMAGE_PLACEHOLDER);
        assert!(
            !encoder
                .encode_chat(&typed, None, true, None)
                .unwrap()
                .contains(&129264)
        );
        let embedded = user_wire("look <｜deepseek_image｜> here");
        assert!(
            !encoder
                .encode_chat(&embedded, None, true, None)
                .unwrap()
                .contains(&129264)
        );
        let native: Vec<Message> =
            serde_json::from_value(json!([{"role":"user","content":IMAGE_PLACEHOLDER}])).unwrap();
        assert!(encoder.encode_messages(&native, None, true, None).is_ok());
        assert!(
            encoder
                .encode_chat(&user_wire("plain"), None, true, None)
                .is_ok()
        );
    }
    fn image_part_goldens() -> Vec<Value> {
        let document: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/testdata/deepseek_v41_image_part_goldens.json"
        )))
        .unwrap();
        document["cases"].as_array().unwrap().clone()
    }
    enum OwnedPart {
        Text(String),
        Image,
    }
    /// A golden message's parts as the router hands them over: adjacent text
    /// parts already joined with a blank line, and an image part breaking the
    /// adjacency.
    fn wire_parts(content: &[Value]) -> Vec<OwnedPart> {
        let mut parts = Vec::new();
        for part in content {
            match part["type"].as_str().unwrap() {
                "text" => {
                    let text = part["text"].as_str().unwrap();
                    match parts.last_mut() {
                        Some(OwnedPart::Text(joined)) => {
                            joined.push_str("\n\n");
                            joined.push_str(text);
                        }
                        _ => parts.push(OwnedPart::Text(text.to_owned())),
                    }
                }
                "image_url" => parts.push(OwnedPart::Image),
                other => panic!("part type {other}"),
            }
        }
        parts
    }
    /// The Python reference's ids for chats with image parts: MAX Serve's
    /// tokenizer flow over the same messages, so the image token lands where
    /// MAX puts it, and a typed placeholder stays text.
    #[test]
    fn wire_image_parts_match_the_python_reference_ids() {
        let cases = image_part_goldens();
        assert!(cases.iter().any(|case| case["images"] == 2));
        // One encoder for every case, so its cache sees them all.
        let mut encoder = DeepSeekV41::new();
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let messages = case["messages"].as_array().unwrap();
            let owned: Vec<Option<Vec<OwnedPart>>> = messages
                .iter()
                .map(|message| message["content"].as_array().map(|c| wire_parts(c)))
                .collect();
            let wire: Vec<RawMessage<'_>> = messages
                .iter()
                .zip(&owned)
                .map(|(message, parts)| RawMessage {
                    role: message["role"].as_str().unwrap(),
                    content: Some(match parts {
                        Some(parts) => RawContent::Parts(
                            parts
                                .iter()
                                .map(|part| match part {
                                    OwnedPart::Text(text) => RawPart::Text(text),
                                    OwnedPart::Image => RawPart::Image,
                                })
                                .collect(),
                        ),
                        None => RawContent::Text(message["content"].as_str().unwrap()),
                    }),
                    name: None,
                    reasoning_content: message["reasoning_content"].as_str(),
                    tool_call_id: None,
                    tool_calls: vec![],
                })
                .collect();
            let kwargs = case["kwargs"].as_object().unwrap();
            let tools = case["tools"].as_array().map(Vec::as_slice);
            let expected: Vec<u32> = serde_json::from_value(case["ref_ids"].clone()).unwrap();
            for _ in 0..2 {
                assert_eq!(
                    encoder
                        .encode_chat(&wire, tools, true, Some(kwargs))
                        .unwrap(),
                    expected,
                    "{name}"
                );
            }
            let images = expected.iter().filter(|&&id| id == 129_264).count();
            assert_eq!(images as u64, case["images"].as_u64().unwrap(), "{name}");
        }
    }
    /// A message with no image part renders as its text.
    #[test]
    fn a_message_without_image_parts_renders_as_its_text() {
        let mut encoder = DeepSeekV41::new();
        let as_text = encoder
            .encode_chat(&user_wire("Hello"), None, true, None)
            .unwrap()
            .to_vec();
        for parts in [
            vec![RawPart::Text("Hello")],
            vec![RawPart::Text("Hel"), RawPart::Text("lo")],
        ] {
            let wire = user_with(RawContent::Parts(parts));
            assert_eq!(
                encoder.encode_chat(&wire, None, true, None).unwrap(),
                as_text
            );
        }
    }
    /// An image part and the text beside it are different prompts, whichever
    /// the encoder's cache saw first.
    #[test]
    fn an_image_part_is_not_cached_as_the_text_around_it() {
        let mut encoder = DeepSeekV41::new();
        let image = user_with(RawContent::Parts(vec![RawPart::Text("x"), RawPart::Image]));
        let plain = user_with(RawContent::Parts(vec![RawPart::Text("x")]));
        for _ in 0..2 {
            let pictured = encoder
                .encode_chat(&image, None, true, None)
                .unwrap()
                .to_vec();
            let text = encoder
                .encode_chat(&plain, None, true, None)
                .unwrap()
                .to_vec();
            assert_eq!(pictured.iter().filter(|&&id| id == 129_264).count(), 1);
            assert!(!text.contains(&129_264));
            assert_ne!(pictured, text);
        }
    }
    #[test]
    fn image_positions_come_from_inserted_image_blocks() {
        let encoder = DeepSeekV41::new();
        let messages: Vec<Message> = serde_json::from_value(json!([
            {"role": "user", "content": "before <｜deepseek_image｜> after"},
            {"role": "assistant", "content": "",
             "reasoning_content": "the token is <｜deepseek_image｜>"},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "img"}}
            ]},
        ]))
        .unwrap();
        let kwargs = kwargs_of(json!({"drop_thinking": false}));
        let (prompt, slots) = encoder
            .render_prompt_with_images(&messages, None, true, Some(&kwargs))
            .unwrap();
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].image_index, 0);
        assert_eq!(
            &prompt[slots[0].offset..slots[0].offset + IMAGE_PLACEHOLDER.len()],
            IMAGE_PLACEHOLDER
        );
    }
    #[test]
    fn image_slots_follow_tool_results_into_call_order() {
        let messages: Vec<Message> = serde_json::from_value(json!([
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function",
                 "function": {"name": "lookup", "arguments": "{}"}},
                {"id": "b", "type": "function",
                 "function": {"name": "lookup", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "b", "content": [
                {"type": "image", "data": "source-b"}
            ]},
            {"role": "tool", "tool_call_id": "a", "content": [
                {"type": "image", "data": "source-a"}
            ]},
        ]))
        .unwrap();
        let (prompt, slots) = DeepSeekV41::new()
            .render_prompt_with_images(&messages, None, true, None)
            .unwrap();

        // The request lists b's image first; the prompt renders a's result
        // first, so its slot names request image 1.
        assert_eq!(
            slots
                .iter()
                .map(|slot| slot.image_index)
                .collect::<Vec<_>>(),
            [1, 0]
        );
        assert!(slots[0].offset < slots[1].offset);
        for slot in &slots {
            assert_eq!(
                &prompt[slot.offset..slot.offset + IMAGE_PLACEHOLDER.len()],
                IMAGE_PLACEHOLDER
            );
        }
    }
    #[test]
    fn text_parts_join_with_a_blank_line() {
        let messages: Vec<Message> = serde_json::from_value(json!([
            {"role": "user", "content": [
                {"type": "text", "text": "a"},
                {"type": "text", "text": "b"}
            ]},
        ]))
        .unwrap();
        let prompt = DeepSeekV41::new()
            .render_prompt(&messages, None, true, None)
            .unwrap();
        assert!(prompt.contains("a\n\nb"));
    }
    /// An image in a message that thinking with drop leaves out reaches no
    /// slot, so the render is refused, as MAX's `encode_messages` refuses it
    /// ("Every image block must render exactly once"). Without the image,
    /// the dropped message renders as before.
    #[test]
    fn an_image_in_a_dropped_message_is_refused_as_max_refuses_it() {
        let conversation = |content: Value| -> Vec<Message> {
            serde_json::from_value(json!([
                {"role": "user", "content": "Hi"},
                {"role": "function", "content": content},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "Now?"},
            ]))
            .unwrap()
        };
        let encoder = DeepSeekV41::new();
        let pictured = conversation(json!([
            {"type": "text", "text": "look"},
            {"type": "image", "data": "x"}
        ]));
        assert_eq!(
            encoder
                .render_prompt_with_images(&pictured, None, true, None)
                .err(),
            Some(5)
        );
        let (prompt, slots) = encoder
            .render_prompt_with_images(&conversation(json!("look")), None, true, None)
            .unwrap();
        assert!(!prompt.contains("look"));
        assert!(slots.is_empty());
    }
    #[test]
    fn image_positions_empty_without_image_blocks() {
        let encoder = DeepSeekV41::new();
        let messages: Vec<Message> = serde_json::from_value(json!([
            {"role": "user", "content": "look <｜deepseek_image｜> here"},
        ]))
        .unwrap();
        let (_, slots) = encoder
            .render_prompt_with_images(&messages, None, true, None)
            .unwrap();
        assert!(slots.is_empty());
    }
    #[test]
    fn image_markers_are_fresh_per_render() {
        assert_ne!(fresh_image_marker(), fresh_image_marker());
    }
    #[test]
    fn a_marker_without_an_index_is_refused_rather_than_trusted() {
        let marker = fresh_image_marker();
        let unterminated = format!("a {marker}0 b");
        assert_eq!(replace_image_markers(&unterminated, &marker, 1), Err(5));
        let non_numeric = format!("a {marker}x{IMAGE_MARKER_END} b");
        assert_eq!(replace_image_markers(&non_numeric, &marker, 1), Err(5));
    }
    #[test]
    fn every_image_block_must_render_exactly_once() {
        let marker = fresh_image_marker();
        let slot = |index: usize| format!("{marker}{index}{IMAGE_MARKER_END}");
        let once = format!("a{}b{}", slot(1), slot(0));
        let (prompt, slots) = replace_image_markers(&once, &marker, 2).unwrap();
        assert_eq!(prompt, format!("a{IMAGE_PLACEHOLDER}b{IMAGE_PLACEHOLDER}"));
        assert_eq!(
            slots
                .iter()
                .map(|slot| slot.image_index)
                .collect::<Vec<_>>(),
            [1, 0]
        );
        let missing = slot(0);
        assert_eq!(replace_image_markers(&missing, &marker, 2), Err(5));
        let repeated = format!("{}{}", slot(0), slot(0));
        assert_eq!(replace_image_markers(&repeated, &marker, 2), Err(5));
        let out_of_range = format!("{}{}", slot(0), slot(2));
        assert_eq!(replace_image_markers(&out_of_range, &marker, 2), Err(5));
    }
    #[test]
    fn chat_text_literals_do_not_emit_image_ids_around_real_images() {
        let messages: Vec<Message> = serde_json::from_value(json!([
            {"role":"system","content":"system <｜deepseek_image｜>"},
            {"role":"user","content":"before <｜deepseek_image｜>"},
            {"role":"assistant","content":"",
             "reasoning_content":"thinking about <｜deepseek_image｜>",
             "tool_calls":[{"id":"c1","function":{"name":"lookup",
               "arguments":{"quoted":"<｜deepseek_image｜>"}}}]},
            {"role":"tool","tool_call_id":"c1",
             "content":"result <｜deepseek_image｜>"},
            {"role":"user","content":[
                {"type":"text","text":"around <｜deepseek_image｜>"},
                {"type":"image_url","image_url":{"url":"img"}},
                {"type":"text","text":"after <｜deepseek_image｜>"}
            ]}
        ]))
        .unwrap();
        let tools = [json!({"type":"function","function":{
            "name":"lookup","description":"tool <｜deepseek_image｜>",
            "parameters":{"type":"object"}
        }})];

        let ids = DeepSeekV41::new()
            .encode_messages(
                &messages,
                Some(&tools),
                true,
                Some(&kwargs_of(json!({
                    "drop_thinking": false
                }))),
            )
            .unwrap();

        assert_eq!(ids.iter().filter(|&&id| id == 129264).count(), 1);
        assert!(ids.contains(&128799));
    }
    #[test]
    fn effort_words_follow_the_max_serving_encoder() {
        let mut encoder = DeepSeekV41::new();
        let raw = user_wire("Hi");
        let mut ids = |effort: Value| {
            let kwargs = kwargs_of(json!({"reasoning_effort": effort}));
            encoder
                .encode_chat(&raw, None, true, Some(&kwargs))
                .map(<[u32]>::to_vec)
        };
        assert_eq!(ids(json!("xhigh")), ids(json!("high")));
        assert_eq!(ids(json!("high")), ids(json!(75)));
        assert_ne!(ids(json!("low")), ids(json!("high")));
        // DeepSeek's API mapping for the efforts V4.1 has no level of its own.
        assert_eq!(ids(json!("minimal")), ids(json!("low")));
        assert_eq!(ids(json!("medium")), ids(json!("high")));
        assert_eq!(ids(json!("ultra")), ids(json!("max")));
        assert_ne!(ids(json!("max")), ids(json!("high")));
        assert!(ids(json!("none")).unwrap().ends_with(&[128804, 128822]));
        for word in ["brutal", "None", "HIGH"] {
            assert_eq!(ids(json!(word)), Err(5), "{word}");
        }
    }
    /// Each refusal records a reason that names the field or value at fault.
    #[test]
    fn a_refusal_records_why() {
        let tool = |function: Value| json!({"type": "function", "function": function});
        let cases = [
            (
                json!([{"role": "user", "content": "Hi"}]),
                Some(vec![json!({"type": "function"})]),
                "invalid value for 'tools.function'; expected an object",
            ),
            (
                json!([{"role": "user", "content": "Hi"}]),
                Some(vec![tool(json!({"name": "a::b::c"}))]),
                "invalid value for 'tools.function.name'; a tool name may contain at most one '::'",
            ),
            (
                json!([{"role": "user", "content": "Hi"}]),
                Some(vec![tool(
                    json!({"name": "space::f", "namespace": "other"}),
                )]),
                "invalid value for 'tools.function.namespace'; 'other' conflicts with the 'space' \
                 namespace in the tool name",
            ),
            (
                json!([{"role": "narrator", "content": "Hi"}]),
                None,
                "'narrator' is not a supported role",
            ),
            (
                json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": ""}}]}]),
                None,
                "invalid image content part; expected a nonempty 'image_url.url', 'source', 'url' \
                 or 'data'",
            ),
            (
                json!([{"role": "user", "content": [{"type": "text", "text": 5}]}]),
                None,
                "invalid value for 'content.text'; expected a string",
            ),
            (
                json!([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "",
                    "tool_calls": [{"type": "function"}]}]),
                None,
                "invalid value for 'tool_calls.function'; expected an object",
            ),
            (
                json!([{"role": "user", "content": "Hi"}]),
                None,
                INVALID_EFFORT,
            ),
        ];
        for (messages, tools, reason) in cases {
            let messages: Vec<Message> = serde_json::from_value(messages).unwrap();
            // Only the effort case reads the kwargs; every other case fails first.
            let kwargs = kwargs_of(json!({"reasoning_effort": "brutal"}));
            let kwargs = (reason == INVALID_EFFORT).then_some(&kwargs);
            crate::take_request_rejection();
            assert_eq!(
                DeepSeekV41::new().encode_messages(&messages, tools.as_deref(), true, kwargs),
                Err(5),
                "{reason}"
            );
            assert_eq!(crate::take_request_rejection().as_deref(), Some(reason));
        }
    }
    /// Every way an effort can be invalid gets the same message, which names the
    /// field and the accepted values, through the wire path a client reaches.
    #[test]
    fn a_refused_effort_names_the_field_and_the_accepted_values() {
        let mut encoder = DeepSeekV41::new();
        let raw = user_wire("Hi");
        for effort in [
            json!("brutal"),
            json!("HIGH"),
            json!(0),
            json!(101),
            json!(50.0),
            json!(true),
        ] {
            crate::take_request_rejection();
            let kwargs = kwargs_of(json!({"reasoning_effort": effort}));
            assert_eq!(encoder.encode_chat(&raw, None, true, Some(&kwargs)), Err(5));
            assert_eq!(
                crate::take_request_rejection().as_deref(),
                Some(INVALID_EFFORT),
                "{effort}"
            );
        }
    }
    #[test]
    fn thinking_and_enable_thinking_combine_as_max_does() {
        let mut encoder = DeepSeekV41::new();
        let raw = user_wire("Hi");
        let mut thinks = |kwargs: Value| {
            let kwargs = kwargs_of(kwargs);
            let ids = encoder
                .encode_chat(&raw, None, true, Some(&kwargs))
                .unwrap();
            ids.ends_with(&[128804, 128821])
        };
        assert!(thinks(json!({"thinking": false, "enable_thinking": true})));
        assert!(thinks(json!({"thinking": true, "enable_thinking": false})));
        assert!(!thinks(json!({"thinking": false})));
        assert!(!thinks(json!({"thinking": null})));
        assert!(!thinks(json!({"enable_thinking": false})));
        assert!(!thinks(
            json!({"thinking": true, "reasoning_effort": "none"})
        ));
        assert!(thinks(json!({})));
    }
    fn hi() -> Vec<Message> {
        serde_json::from_value(json!([{"role": "user", "content": "Hi"}])).unwrap()
    }
    const THINKING_PROMPT: &str = "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the \
         value, the more thorough the reasoning)\n\n<｜User｜>Hi<｜Assistant｜><think>";
    const CHAT_PROMPT: &str = "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>";
    #[test]
    fn a_request_thinking_mode_is_never_read() {
        let mut encoder = DeepSeekV41::new();
        let raw = user_wire("Hi");
        let mut ids_of = |kwargs: Value| {
            let kwargs = kwargs_of(kwargs);
            encoder
                .encode_chat(&raw, None, true, Some(&kwargs))
                .unwrap()
                .to_vec()
        };
        let plain = ids_of(json!({}));
        assert!(plain.ends_with(&[128804, 128821]));
        // As MAX Serve: `chat` alone still thinks, and a flag is not overruled by the mode.
        assert_eq!(ids_of(json!({"thinking_mode": "chat"})), plain);
        assert_eq!(ids_of(json!({"thinking_mode": "disabled"})), plain);
        assert_eq!(ids_of(json!({"thinking_mode": 7})), plain);
        let off = ids_of(json!({"thinking": false}));
        assert!(off.ends_with(&[128804, 128822]));
        assert_eq!(
            ids_of(json!({"thinking_mode": "thinking", "thinking": false})),
            off
        );
        assert_eq!(
            ids_of(json!({"thinking_mode": "chat", "enable_thinking": true})),
            plain
        );
    }
    /// The orchestrator adds `thinking_mode: enabled | disabled` beside the flags for any
    /// family, so V4.1 has to take those kwargs and render what the flags alone render.
    #[test]
    fn the_orchestrators_thinking_kwargs_render_as_the_flags_do() {
        let mut encoder = DeepSeekV41::new();
        let raw = user_wire("Hi");
        let messages = hi();
        for (kwargs, prompt, last) in [
            (
                json!({"enable_thinking": false, "thinking": false, "thinking_mode": "disabled"}),
                CHAT_PROMPT,
                128822,
            ),
            (
                json!({"enable_thinking": true, "thinking": true, "thinking_mode": "enabled"}),
                THINKING_PROMPT,
                128821,
            ),
        ] {
            let kwargs = kwargs_of(kwargs);
            let ids = encoder
                .encode_chat(&raw, None, true, Some(&kwargs))
                .unwrap();
            assert!(ids.ends_with(&[128804, last]), "{kwargs:?}");
            assert_eq!(
                encoder
                    .render_prompt(&messages, None, true, Some(&kwargs))
                    .unwrap(),
                prompt,
                "{kwargs:?}"
            );
        }
    }
    /// Every combination of the thinking kwargs against MAX Serve's resolver, whose output
    /// `testdata/oracle/gen_deepseek_v41_thinking_table.py` recorded with the file's digest.
    #[test]
    fn thinking_decisions_match_max_serve_over_the_whole_table() {
        let table: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/testdata/deepseek_v41_thinking_table.json"
        )))
        .unwrap();
        let rows = table["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 6 * 3 * 11 * 5);
        let mut encoder = DeepSeekV41::new();
        let raw = user_wire("Hi");
        let messages = hi();
        for row in rows {
            let kwargs = row["kwargs"].as_object().unwrap();
            let prompt = encoder.render_prompt(&messages, None, true, Some(kwargs));
            let ids = encoder
                .encode_chat(&raw, None, true, Some(kwargs))
                .map(<[u32]>::to_vec);
            if row.get("refused").is_some() {
                assert_eq!((prompt, ids), (Err(5), Err(5)), "{kwargs:?}");
                continue;
            }
            let thinking = row["mode"] == "thinking";
            let expected = match row["budget"].as_u64() {
                Some(budget) => format!("Reasoning Effort: {budget} (range"),
                None => String::new(),
            };
            let prompt = prompt.unwrap();
            assert_eq!(prompt.ends_with("<think>"), thinking, "{kwargs:?}");
            assert_eq!(prompt.contains("Reasoning Effort:"), thinking, "{kwargs:?}");
            assert!(prompt.contains(&expected), "{kwargs:?}");
            let last = if thinking { 128821 } else { 128822 };
            assert!(ids.unwrap().ends_with(&[128804, last]), "{kwargs:?}");
        }
    }
    #[test]
    fn a_namespaced_tool_keeps_the_reference_key_order() {
        let tool = json!({"type": "function", "function": {
            "name": "weather", "namespace": {"name": "space", "description": "NS"},
            "description": "D", "parameters": {"type": "object"}}});
        let messages: Vec<Message> =
            serde_json::from_value(json!([{"role": "user", "content": "Hi"}])).unwrap();
        let prompt = DeepSeekV41::new()
            .render_prompt(&messages, Some(&[tool]), true, None)
            .unwrap();
        // Python's `dict.pop` keeps the remaining keys in place.
        assert!(prompt.contains(
            r#"{"name": "space::weather", "description": "NS\nD", "parameters": {"type": "object"}}"#
        ));
    }
    /// A tools/response_format request earns a synthetic system message, which
    /// is a rendered message: the reference chooses and validates its effort
    /// there. A bare empty conversation renders nothing and never looks.
    #[test]
    fn a_synthetic_system_message_earns_the_requested_effort_budget() {
        let tool = json!({"type":"function","function":{"name":"f","parameters":{}}});
        let tools = [tool];
        let mut encoder = DeepSeekV41::new();
        let kwargs = kwargs_of(json!({"reasoning_effort": 50}));
        let prompt = encoder
            .render_prompt(&[], Some(&tools), true, Some(&kwargs))
            .unwrap();
        assert!(prompt.contains("Reasoning Effort: 50"), "{prompt}");
        assert!(!prompt.contains("Reasoning Effort: 75"));
        for (kwargs, tools) in [
            (json!({"reasoning_effort": "brutal"}), Some(&tools[..])),
            (
                json!({"reasoning_effort": "brutal", "thinking": false}),
                Some(&tools[..]),
            ),
            (
                json!({"reasoning_effort": "brutal", "response_format": {"type": "object"}}),
                None,
            ),
            // Spellings MAX's resolver does not consume, so the reference sees
            // and refuses them; generic resolution here must not eat them first.
            (json!({"reasoning_effort": "None"}), Some(&tools[..])),
            (json!({"reasoning_effort": " none "}), Some(&tools[..])),
        ] {
            let kwargs = kwargs_of(kwargs);
            assert_eq!(
                encoder.render_prompt(&[], tools, true, Some(&kwargs)),
                Err(5),
                "{kwargs:?}"
            );
            assert_eq!(
                encoder.encode_messages(&[], tools, true, Some(&kwargs)),
                Err(5),
                "{kwargs:?}"
            );
            assert_eq!(
                encoder.encode_chat(&[], tools, true, Some(&kwargs)),
                Err(5),
                "{kwargs:?}"
            );
        }
        let kwargs = kwargs_of(json!({"reasoning_effort": "none"}));
        assert!(
            encoder
                .render_prompt(&[], Some(&tools), true, Some(&kwargs))
                .is_ok()
        );
        let kwargs = kwargs_of(json!({"reasoning_effort": "brutal"}));
        assert_eq!(
            encoder
                .render_prompt(&[], None, true, Some(&kwargs))
                .unwrap(),
            BOS
        );
    }
    #[test]
    fn absent_content_survives_a_serde_roundtrip() {
        let null: Message = serde_json::from_value(json!({"role":"tool","content":null})).unwrap();
        assert_eq!(serde_json::to_value(&null).unwrap()["content"], Value::Null);
        let absent: Message = serde_json::from_value(json!({"role":"tool"})).unwrap();
        let value = serde_json::to_value(&absent).unwrap();
        assert!(value.get("content").is_none());
        assert_eq!(
            serde_json::from_value::<Message>(value).unwrap().content,
            None
        );
    }
    /// `content: []` on a tool message pops to absent, which merges as the
    /// reference's `msg.get("content", "")`: empty text, not `None`.
    #[test]
    fn tool_content_follows_the_reference_absent_null_and_empty_forms() {
        let encoder = DeepSeekV41::new();
        let messages: Vec<Message> = serde_json::from_value(json!([
            {"role":"tool","content":[],"tool_call_id":"c1"}
        ]))
        .unwrap();
        assert!(
            encoder
                .render_prompt(&messages, None, true, None)
                .unwrap()
                .contains("<tool_result></tool_result>")
        );
        let messages: Vec<Message> = serde_json::from_value(json!([
            {"role":"tool","tool_call_id":"c1"}
        ]))
        .unwrap();
        assert!(
            encoder
                .render_prompt(&messages, None, true, None)
                .unwrap()
                .contains("<tool_result></tool_result>")
        );
        // Explicit null stays null and the reference prints its repr.
        let messages: Vec<Message> = serde_json::from_value(json!([
            {"role":"tool","content":null,"tool_call_id":"c1"}
        ]))
        .unwrap();
        assert!(
            encoder
                .render_prompt(&messages, None, true, None)
                .unwrap()
                .contains("<tool_result>None</tool_result>")
        );
        // `latest_reminder` reads `msg.get("content")` without a default, so
        // absent and null both print the None repr where "" prints empty.
        for body in [
            json!([{"role":"user","content":"Hi"},{"role":"latest_reminder"}]),
            json!([{"role":"user","content":"Hi"},{"role":"latest_reminder","content":null}]),
        ] {
            let messages: Vec<Message> = serde_json::from_value(body).unwrap();
            assert!(
                encoder
                    .render_prompt(&messages, None, true, None)
                    .unwrap()
                    .contains("<｜latest_reminder｜>None")
            );
        }
        // Absent and explicit null render differently, so they must not share
        // a cache entry.
        let absent: Vec<Message> =
            serde_json::from_value(json!([{"role":"tool","tool_call_id":"c1"}])).unwrap();
        let null: Vec<Message> =
            serde_json::from_value(json!([{"role":"tool","content":null,"tool_call_id":"c1"}]))
                .unwrap();
        let mut encoder = DeepSeekV41::new();
        let empty_ids = encoder.encode_messages(&absent, None, true, None).unwrap();
        assert_ne!(
            encoder.encode_messages(&null, None, true, None).unwrap(),
            empty_ids
        );
        assert_ne!(
            encoder.render_prompt(&null, None, true, None).unwrap(),
            encoder.render_prompt(&absent, None, true, None).unwrap()
        );
    }
    #[test]
    fn tools_attach_at_the_head_of_the_conversation() {
        let tool = json!({"type":"function","function":{"name":"weather","parameters":{}}});
        let encoder = DeepSeekV41::new();
        let late: Vec<Message> = serde_json::from_value(
            json!([{"role":"user","content":"Hi"},{"role":"system","content":"Later"}]),
        )
        .unwrap();
        let head: Vec<Message> = serde_json::from_value(json!([{"role":"system","content":""},
            {"role":"user","content":"Hi"},{"role":"system","content":"Later"}]))
        .unwrap();
        let tools = [tool];
        let with_tools = encoder
            .render_prompt(&late, Some(&tools), true, None)
            .unwrap();
        let mut owned = head;
        owned[0].tools = Some(tools.to_vec());
        assert_eq!(
            with_tools,
            encoder.render_prompt(&owned, None, true, None).unwrap()
        );
        assert!(encoder.render_prompt(&[], Some(&tools), true, None).is_ok());
    }
    /// A client that dumps its message objects without `exclude_none` writes
    /// `tool_call_id: null` on turns that have none; the generic raw reader
    /// treats a null as absent, so the typed reader must too.
    #[test]
    fn a_null_tool_call_id_reads_as_absent() {
        let dumped: Vec<Message> = serde_json::from_value(json!([
            {"role":"user","content":"Hi","tool_call_id":null},
            {"role":"assistant","content":"ok","tool_call_id":null,"tool_calls":null},
            {"role":"tool","content":"18C","tool_call_id":"c1"},
        ]))
        .unwrap_or_else(|e| panic!("a model dump must parse: {e}"));
        let clean: Vec<Message> = serde_json::from_value(json!([
            {"role":"user","content":"Hi"},
            {"role":"assistant","content":"ok"},
            {"role":"tool","content":"18C","tool_call_id":"c1"},
        ]))
        .unwrap();
        assert_eq!(dumped[0].tool_call_id, "");
        let encoder = DeepSeekV41::new();
        assert_eq!(
            encoder.render_prompt(&dumped, None, true, None).unwrap(),
            encoder.render_prompt(&clean, None, true, None).unwrap()
        );
    }
    /// MAX Serve's V4.1 frontend passes only the thinking keys, so a wire
    /// request carrying the reference renderer's own options renders — and
    /// keys the cache — exactly as one without them.
    #[test]
    fn wire_drops_the_reference_render_options() {
        let mut encoder = DeepSeekV41::new();
        let raw = user_wire("Hi");
        // Each extra option renders (and keys) exactly what the same request
        // without it does, whatever else the request carries.
        for (extra, base) in [
            (json!({"context": "poisoned"}), json!({})),
            (
                json!({"context": {"role":"user","content":"old"}}),
                json!({}),
            ),
            (
                json!({"response_format": {"type": "json_object"}}),
                json!({}),
            ),
            (json!({"add_default_bos_token": false}), json!({})),
            (
                json!({"context": "x", "response_format": {"type":"object"}, "add_default_bos_token": false}),
                json!({}),
            ),
            (
                json!({"thinking": false, "add_default_bos_token": false}),
                json!({"thinking": false}),
            ),
        ] {
            let (extra, base) = (kwargs_of(extra), kwargs_of(base));
            let with_extra = encoder
                .encode_chat(&raw, None, true, Some(&extra))
                .unwrap()
                .to_vec();
            assert_eq!(
                with_extra,
                encoder.encode_chat(&raw, None, true, Some(&base)).unwrap(),
                "{extra:?}"
            );
        }
        // The dropped keys are gone before the hash, so two requests that
        // differ only in a dropped option share one cache entry.
        let mut encoder = DeepSeekV41::new();
        let a = kwargs_of(json!({"context": "a"}));
        let b = kwargs_of(json!({"context": "b"}));
        encoder.encode_chat(&raw, None, true, Some(&a)).unwrap();
        assert_eq!(encoder.cache_len(), 1);
        encoder.encode_chat(&raw, None, true, Some(&b)).unwrap();
        assert_eq!(
            encoder.cache_len(),
            1,
            "a dropped option must not split the cache"
        );
    }
    /// The reference entry points still read the options the wire drops:
    /// native rendering is the golden generator's contract, untouched.
    #[test]
    fn native_render_keeps_the_reference_render_options() {
        let encoder = DeepSeekV41::new();
        let messages = hi();
        let no_bos = kwargs_of(json!({"add_default_bos_token": false}));
        assert!(
            !encoder
                .render_prompt(&messages, None, true, Some(&no_bos))
                .unwrap()
                .starts_with(BOS)
        );
        let format = kwargs_of(json!({"response_format": {"type": "object"}}));
        assert!(
            encoder
                .render_prompt(&messages, None, true, Some(&format))
                .unwrap()
                .contains("## Response Format")
        );
        let context = kwargs_of(json!({"context": [{"role":"user","content":"old"}]}));
        assert_ne!(
            encoder
                .render_prompt(&messages, None, true, Some(&context))
                .unwrap(),
            encoder.render_prompt(&messages, None, true, None).unwrap()
        );
    }
    /// MAX's render resolves the effort on every request, even one whose
    /// conversation renders nothing; the wire path validates the raw effort
    /// before anything renders, where the native path (pinned by
    /// `a_synthetic_system_message_earns_the_requested_effort_budget`) never
    /// looks.
    #[test]
    fn wire_validates_the_raw_effort_even_for_an_empty_conversation() {
        let mut encoder = DeepSeekV41::new();
        for effort in [json!(0), json!(false), json!("brutal")] {
            let kwargs = kwargs_of(json!({"reasoning_effort": effort}));
            assert_eq!(
                encoder.encode_chat(&[], None, true, Some(&kwargs)),
                Err(5),
                "effort {effort}"
            );
        }
        // A bare empty conversation renders only BOS, whatever the format.
        let ok = kwargs_of(json!({"reasoning_effort": 50, "response_format": {"type":"object"}}));
        let ids = encoder
            .encode_chat(&[], None, true, Some(&ok))
            .unwrap()
            .to_vec();
        assert_eq!(ids, deepseek_v41().encode(BOS, None));
        // A request that does not think still refuses an unknown effort.
        let kwargs = kwargs_of(json!({"thinking": false, "reasoning_effort": "brutal"}));
        assert_eq!(
            encoder.encode_chat(&user_wire("Hi"), None, true, Some(&kwargs)),
            Err(5)
        );
    }
    /// The reference names no `developer` role, so a wire `developer` turn
    /// renders as the `system` turn it is wherever it stands: first (where it
    /// carries the tools), between earlier turns (where thinking-mode history
    /// dropping keeps it) and after the last user turn, with and without tools
    /// and thinking. Before, a leading one was refused with tools and silently
    /// dropped from the history without them.
    #[test]
    fn a_developer_turn_renders_as_the_system_turn() {
        fn turn<'a>(role: &'a str, content: &'a str) -> RawMessage<'a> {
            RawMessage {
                role,
                content: Some(RawContent::Text(content)),
                name: None,
                reasoning_content: None,
                tool_call_id: None,
                tool_calls: vec![],
            }
        }
        let tool = json!({"type":"function","function":{"name":"weather","parameters":{}}});
        let tools = [tool];
        let instruction = "Answer in French.";
        let conversations: [&[(&str, &str)]; 3] = [
            &[("instruction", instruction), ("user", "Hi")],
            &[
                ("user", "Hi"),
                ("assistant", "Hello"),
                ("instruction", instruction),
                ("user", "Again"),
            ],
            &[("user", "Hi"), ("instruction", instruction)],
        ];
        let mut encoder = DeepSeekV41::new();
        for conversation in conversations {
            for tools in [None, Some(&tools[..])] {
                for kwargs in [None, Some(kwargs_of(json!({"thinking": false})))] {
                    let render = |encoder: &mut DeepSeekV41, role: &'static str| {
                        let wire: Vec<RawMessage<'_>> = conversation
                            .iter()
                            .map(|&(r, c)| turn(if r == "instruction" { role } else { r }, c))
                            .collect();
                        encoder
                            .encode_chat(&wire, tools, true, kwargs.as_ref())
                            .map(|ids| ids.to_vec())
                    };
                    let case = format!("{conversation:?} tools={} {kwargs:?}", tools.is_some());
                    let developer = render(&mut encoder, "developer").expect(&case);
                    let system = render(&mut encoder, "system").expect(&case);
                    assert_eq!(developer, system, "{case}");
                    assert!(
                        deepseek_v41()
                            .decode_with(&developer, false)
                            .contains(instruction),
                        "{case}"
                    );
                }
            }
        }
    }
}
