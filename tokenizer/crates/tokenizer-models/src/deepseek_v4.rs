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
//! Port of DeepSeek-V4-Flash-0731's `encoding/encoding_dsv4.py`, behind MAX
//! Serve's `deepseekV4_modulev3/tokenizer.py` `render_prompt`, which picks the
//! thinking mode and effort and attaches the request's tools.

use std::borrow::Cow;

use serde_json::{Map, Value, json};
use tokenizer_core::{
    DecodeResult, deepseek_v4, families::deepseek_v4::REASONING, reasoning::ReasoningSpec,
};

use crate::{
    cache::Config,
    deepseek_v41::{
        Message, content_text, content_value, invalid, py_text, render_blocks, sort_results,
        to_json,
    },
    python::python_truthy,
    raw::RawMessage,
    whole_prompt::{WholePromptEncoder, WholePromptFraming, request_kwargs},
};

pub const TOKENIZER_JSON_SHA256: &str =
    "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf";
const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const LATEST_REMINDER: &str = "<｜latest_reminder｜>";
const THINK: &str = "<think>";
const END_THINK: &str = "</think>";
const TOOLS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/data/deepseek_v4_tools.txt"
));
const EFFORT_HIGH: &str = "Reasoning Effort: Absolute maximum with no shortcuts permitted.\nYou MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\nExplicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n";
const EFFORT_MAX: &str = "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\nYou MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\nDo not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n";

pub struct DeepSeekV4Framing;
pub type DeepSeekV4 = WholePromptEncoder<DeepSeekV4Framing>;

impl DeepSeekV4 {
    pub fn new() -> Self {
        Self::new_with_config(Config::default())
    }
    pub fn new_with_config(config: Config) -> Self {
        Self::from_framing(DeepSeekV4Framing, config)
    }
    /// The prompt the encoder tokenizes, for kwargs as a request sends them.
    pub fn render_prompt(
        &self,
        messages: &[Message],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        kwargs: Option<&Map<String, Value>>,
    ) -> Result<String, i32> {
        let canonical = canonical_kwargs(kwargs);
        let resolved = request_kwargs(Some(REASONING), &[], canonical.as_deref());
        render_prompt(messages, tools, add_generation_prompt, resolved.as_deref())
    }
}
impl Default for DeepSeekV4 {
    fn default() -> Self {
        Self::new()
    }
}

/// MAX's `render_prompt` decision, spelled as the renderer reads it: `thinking`
/// or `enable_thinking`, when either is present, thinks if either is truthy;
/// `reasoning_effort: "none"` is chat; `max` is max, `low`, `minimal` and
/// `medium` are low, and anything else, a non-string included, is high. Every
/// spelling of one prompt keys one cache entry, and nothing else MAX ignores
/// reaches the renderer.
fn canonical_kwargs(kwargs: Option<&Map<String, Value>>) -> Option<Cow<'_, Map<String, Value>>> {
    let kwargs = kwargs?;
    let flags = ["thinking", "enable_thinking"];
    let mut thinking = !flags.iter().any(|key| kwargs.contains_key(*key))
        || flags
            .iter()
            .any(|key| kwargs.get(*key).is_some_and(python_truthy));
    let effort = match kwargs.get("reasoning_effort").and_then(Value::as_str) {
        Some("none") => {
            thinking = false;
            None
        }
        Some("max") => Some("max"),
        Some("low" | "minimal" | "medium") => Some("low"),
        _ => None,
    };
    let mut out = Map::new();
    if !thinking {
        out.insert("thinking".to_owned(), Value::Bool(false));
    } else if let Some(effort) = effort {
        out.insert(
            "reasoning_effort".to_owned(),
            Value::String(effort.to_owned()),
        );
    }
    if kwargs
        .get("drop_thinking")
        .is_some_and(|v| !python_truthy(v))
    {
        out.insert("drop_thinking".to_owned(), Value::Bool(false));
    }
    Some(Cow::Owned(out))
}

fn system_message() -> Message {
    let mut system = Message::new("system");
    system.content = Some(Value::String(String::new()));
    system
}

/// `tools_from_openai_format`: each tool's `function`, required.
fn functions(tools: Option<&Vec<Value>>) -> Result<Option<Vec<&Value>>, i32> {
    match tools.filter(|t| !t.is_empty()) {
        Some(tools) => tools
            .iter()
            .map(|tool| tool.as_object().and_then(|t| t.get("function")).ok_or(5))
            .collect::<Result<Vec<_>, _>>()
            .map(Some),
        None => Ok(None),
    }
}

fn render_tools(functions: &[&Value]) -> String {
    let schemas: Vec<String> = functions.iter().map(|f| to_json(f)).collect();
    TOOLS.replace("{tool_schemas}", &schemas.join("\n"))
}

fn render_response_format(format: &Value) -> String {
    format!(
        "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
        to_json(format)
    )
}

/// `tool_calls_from_openai_format`: each call's `function` `name` and
/// `arguments`, both required.
fn calls(tool_calls: Option<&Vec<Value>>) -> Result<Vec<(&Value, &Value)>, i32> {
    let Some(tool_calls) = tool_calls.filter(|c| !c.is_empty()) else {
        return Ok(Vec::new());
    };
    tool_calls
        .iter()
        .map(|call| {
            let function = call
                .as_object()
                .and_then(|c| c.get("function"))
                .and_then(Value::as_object)
                .ok_or(5)?;
            Ok((
                function.get("name").ok_or(5)?,
                function.get("arguments").ok_or(5)?,
            ))
        })
        .collect()
}

/// `encode_arguments_to_dsml`: one `json.loads`, and anything that is not a
/// JSON string becomes `{"arguments": raw}`; a decoded non-object is refused,
/// where the reference raises.
fn render_arguments(raw: &Value) -> Result<String, i32> {
    let decoded = match raw {
        Value::String(text) => serde_json::from_str(text).ok(),
        _ => None,
    };
    let arguments = decoded.unwrap_or_else(|| json!({ "arguments": raw }));
    let parameters: Vec<String> = arguments
        .as_object()
        .ok_or(5)?
        .iter()
        .map(|(key, value)| {
            let (is_string, body) = match value {
                Value::String(s) => ("true", s.clone()),
                _ => ("false", to_json(value)),
            };
            format!(
                "<｜DSML｜parameter name=\"{key}\" string=\"{is_string}\">{body}</｜DSML｜parameter>"
            )
        })
        .collect();
    Ok(parameters.join("\n"))
}

fn render_calls(calls: &[(&Value, &Value)]) -> Result<String, i32> {
    let mut invokes = Vec::with_capacity(calls.len());
    for (name, arguments) in calls {
        invokes.push(format!(
            "<｜DSML｜invoke name=\"{}\">\n{}\n</｜DSML｜invoke>",
            py_text(name),
            render_arguments(arguments)?
        ));
    }
    Ok(format!(
        "\n\n<｜DSML｜tool_calls>\n{}\n</｜DSML｜tool_calls>",
        invokes.join("\n")
    ))
}

/// `merge_tool_messages`: a tool result joins the user turn before it, or opens
/// one, and a user turn joins a preceding user turn without a task. A user
/// turn keeps only its text, `task` and `wo_eos`.
fn merge(messages: Vec<Message>) -> Vec<Message> {
    let mut merged: Vec<Message> = Vec::with_capacity(messages.len());
    for msg in messages {
        match msg.role.as_str() {
            "tool" => {
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id,
                    "content": msg.content.unwrap_or_else(|| Value::String(String::new())),
                });
                match merged
                    .last_mut()
                    .filter(|m| m.role == "user" && m.content_blocks.is_some())
                {
                    Some(previous) => previous.content_blocks.as_mut().unwrap().push(block),
                    None => {
                        let mut user = Message::new("user");
                        user.content_blocks = Some(vec![block]);
                        merged.push(user);
                    }
                }
            }
            "user" => {
                let text = msg.content.unwrap_or_else(|| Value::String(String::new()));
                let block = json!({"type": "text", "text": text});
                match merged
                    .last_mut()
                    .filter(|m| m.role == "user" && m.content_blocks.is_some() && m.task.is_none())
                {
                    Some(previous) => previous.content_blocks.as_mut().unwrap().push(block),
                    None => {
                        let mut user = Message::new("user");
                        user.content = Some(text);
                        user.content_blocks = Some(vec![block]);
                        user.task = msg.task;
                        user.wo_eos = msg.wo_eos;
                        merged.push(user);
                    }
                }
            }
            _ => merged.push(msg),
        }
    }
    merged
}

/// `find_last_user_index`: a user turn made only of tool results counts, and so
/// does a developer turn.
fn last_user(messages: &[Message]) -> Option<usize> {
    messages
        .iter()
        .rposition(|m| matches!(m.role.as_str(), "user" | "developer"))
}

/// `_drop_thinking_messages`: before the last user turn, assistant reasoning is
/// dropped and so is every developer turn.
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

struct Mode {
    thinking: bool,
    drop: bool,
    effort: &'static str,
}

fn render_message(
    index: usize,
    messages: &[Message],
    last: Option<usize>,
    mode: &Mode,
    final_transition: bool,
) -> Result<String, i32> {
    let msg = &messages[index];
    let tools = functions(msg.tools.as_ref())?;
    let calls = calls(msg.tool_calls.as_ref())?;
    let mut prompt = String::new();
    if index == 0 && mode.thinking {
        prompt.push_str(mode.effort);
    }
    match msg.role.as_str() {
        "system" | "developer" => {
            if msg.role == "developer" {
                match content_value(&msg.content) {
                    Value::String(content) if !content.is_empty() => {
                        prompt.push_str(USER);
                        prompt.push_str(content);
                    }
                    _ => return invalid(),
                }
            } else {
                prompt.push_str(&content_text(content_value(&msg.content)));
            }
            if let Some(tools) = tools {
                prompt.push_str("\n\n");
                prompt.push_str(&render_tools(&tools));
            }
            if python_truthy(&msg.response_format) {
                prompt.push_str(&render_response_format(&msg.response_format));
            }
        }
        "user" => {
            prompt.push_str(USER);
            prompt.push_str(
                &match msg.content_blocks.as_ref().filter(|b| !b.is_empty()) {
                    Some(blocks) => render_blocks(blocks)?,
                    None => content_text(content_value(&msg.content)),
                },
            );
        }
        "latest_reminder" => {
            prompt.push_str(LATEST_REMINDER);
            prompt.push_str(&py_text(content_value(&msg.content)));
        }
        "assistant" => {
            let previous_task = index > 0 && messages[index - 1].task.is_some();
            if mode.thinking
                && !previous_task
                && (!mode.drop || last.is_none_or(|last| index > last))
            {
                prompt.push_str(&content_text(&msg.reasoning_content));
                prompt.push_str(END_THINK);
            }
            prompt.push_str(&content_text(content_value(&msg.content)));
            if !calls.is_empty() {
                prompt.push_str(&render_calls(&calls)?);
            }
            if !python_truthy(&msg.wo_eos) {
                prompt.push_str(EOS);
            }
        }
        _ => return invalid(),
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
        if !matches!(
            task.as_str(),
            "action" | "query" | "authority" | "domain" | "title" | "read_url"
        ) {
            return invalid();
        }
        if task == "action" {
            prompt.push_str(ASSISTANT);
            prompt.push_str(if mode.thinking { THINK } else { END_THINK });
        }
        prompt.push_str(&format!("<｜{task}｜>"));
    } else if matches!(msg.role.as_str(), "user" | "developer") {
        prompt.push_str(ASSISTANT);
        prompt.push_str(
            if mode.thinking && (!mode.drop || last.is_none_or(|last| index >= last)) {
                THINK
            } else {
                END_THINK
            },
        );
    }
    Ok(prompt)
}

/// Renders kwargs that [`canonical_kwargs`] and reasoning resolution produced.
/// `add_generation_prompt: false` omits the last message's transition, as an
/// empty system message after it would.
fn render_prompt(
    messages: &[Message],
    tools: Option<&[Value]>,
    agp: bool,
    kwargs: Option<&Map<String, Value>>,
) -> Result<String, i32> {
    let get = |key: &str| kwargs.and_then(|k| k.get(key));
    let thinking = get("thinking").is_none_or(python_truthy);
    let effort = match get("reasoning_effort").and_then(Value::as_str) {
        Some("low") => "",
        Some("max") => EFFORT_MAX,
        _ => EFFORT_HIGH,
    };
    let mut conversation = messages.to_vec();
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        if conversation.first().is_none_or(|m| m.role != "system") {
            conversation.insert(0, system_message());
        }
        conversation[0].tools = Some(tools.to_vec());
    }
    let mut conversation = merge(conversation);
    sort_results(&mut conversation);
    let drop = get("drop_thinking").is_none_or(python_truthy)
        && !conversation
            .iter()
            .any(|m| m.tools.as_ref().is_some_and(|t| !t.is_empty()));
    let conversation = if thinking && drop {
        drop_history(conversation)
    } else {
        conversation
    };
    let last = last_user(&conversation);
    let mode = Mode {
        thinking,
        drop,
        effort,
    };
    let mut prompt = BOS.to_owned();
    for i in 0..conversation.len() {
        let final_transition = agp || i + 1 < conversation.len();
        prompt.push_str(&render_message(
            i,
            &conversation,
            last,
            &mode,
            final_transition,
        )?);
    }
    Ok(prompt)
}

impl WholePromptFraming for DeepSeekV4Framing {
    const FAMILY: &'static str = "deepseek-v4";
    type Msg = Message;
    fn reasoning(&self) -> Option<ReasoningSpec> {
        Some(REASONING)
    }
    fn canonical_kwargs<'a>(
        &self,
        kwargs: Option<&'a Map<String, Value>>,
    ) -> Option<Cow<'a, Map<String, Value>>> {
        canonical_kwargs(kwargs)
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
    /// As MAX's message flattening: content is always text. Tool-call
    /// arguments stay the client's JSON string, the form the encoder decodes;
    /// MAX's own normalization hands it a mapping, which the encoder wraps whole
    /// under one `arguments` parameter. A missing or empty string is `{}`.
    fn build_messages(&self, raw: &[RawMessage<'_>]) -> Vec<Message> {
        raw.iter()
            .map(|m| {
                let mut msg = Message::new(m.role);
                msg.content = Some(Value::String(
                    m.text().map(Cow::into_owned).unwrap_or_default(),
                ));
                msg.reasoning_content = m
                    .reasoning_content
                    .map_or(Value::Null, |c| Value::String(c.to_owned()));
                msg.tool_call_id = m.tool_call_id.unwrap_or("").to_owned();
                msg.tool_calls = (!m.tool_calls.is_empty()).then(|| {
                    m.tool_calls
                        .iter()
                        .map(|c| {
                            let arguments = c.args.filter(|a| !a.is_empty()).unwrap_or("{}");
                            json!({"id": c.id, "function": {"name": c.name, "arguments": arguments}})
                        })
                        .collect()
                });
                msg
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
        let prompt = render_prompt(messages, tools, agp, kwargs)?;
        deepseek_v4().encode_into(prompt.as_str(), None, out);
        Ok(())
    }
    fn decode_raw(&self, tokens: &[u32], skip: bool) -> Option<Vec<u8>> {
        Some(deepseek_v4().decode_with(tokens, skip).into_bytes())
    }
    fn decode_result(&self, tokens: &[u32], skip: bool) -> DecodeResult {
        deepseek_v4().decode_result(tokens, skip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ChatTokenizer,
        raw::{RawContent, RawPart, RawToolCall},
    };

    fn kwargs_of(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }
    fn messages_of(value: Value) -> Vec<Message> {
        serde_json::from_value(value).unwrap()
    }
    fn wire<'a>(role: &'a str, content: Option<&'a str>) -> RawMessage<'a> {
        RawMessage {
            role,
            content: content.map(RawContent::Text),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        }
    }

    #[test]
    fn goldens_match_the_reference_prompt_bytes_and_ids_including_four_official_vectors() {
        let document: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/testdata/deepseek_v4_edge_goldens.json"
        )))
        .unwrap();
        assert_eq!(
            document["reference"]["tokenizer_json_sha256"],
            TOKENIZER_JSON_SHA256
        );
        let (mut official, mut refused, mut rendered) = (0, 0, 0);
        for case in document["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            if case["kind"] == "text" {
                let ids = deepseek_v4().encode(case["text"].as_str().unwrap(), None);
                assert_eq!(json!(ids), case["ref_ids"], "{name}");
                for (skip, key) in [(false, "decode_keep"), (true, "decode_skip")] {
                    assert_eq!(deepseek_v4().decode_with(&ids, skip), case[key], "{name}");
                }
                continue;
            }
            let messages = messages_of(case["messages"].clone());
            let tools = case["tools"].as_array().map(Vec::as_slice);
            let kwargs = case["kwargs"].as_object();
            let agp = case["add_generation_prompt"].as_bool().unwrap();
            let mut encoder = DeepSeekV4::new();
            let ids = encoder.encode_messages(&messages, tools, agp, kwargs);
            if case.get("ref_error").is_some() {
                refused += 1;
                assert_eq!(ids, Err(5), "refusal {name}");
                continue;
            }
            let prompt = encoder
                .render_prompt(&messages, tools, agp, kwargs)
                .unwrap_or_else(|error| panic!("{name} refused with {error}"));
            assert_eq!(prompt, case["ref_prompt"], "prompt {name}");
            assert_eq!(json!(ids.unwrap()), case["ref_ids"], "ids {name}");
            rendered += 1;
            official += usize::from(name.starts_with("official_"));
        }
        assert_eq!(official, 4);
        assert!(refused >= 15 && rendered >= 160, "{refused} {rendered}");
    }

    /// Wire turns arrive as text joined with `"\n"`, null content as `""`,
    /// and tool-call arguments as the client's JSON string.
    #[test]
    fn the_wire_renders_what_max_hands_the_encoder() {
        let mut encoder = DeepSeekV4::new();
        let raw = [RawMessage {
            content: Some(RawContent::Parts(vec![
                RawPart::Text("a"),
                RawPart::Text("\n"),
                RawPart::Text("b"),
            ])),
            ..wire("user", None)
        }];
        let native = messages_of(json!([{"role": "user", "content": "a\nb"}]));
        assert_eq!(
            encoder
                .encode_chat(&raw, None, true, None)
                .unwrap()
                .to_vec(),
            encoder.encode_messages(&native, None, true, None).unwrap()
        );

        for (args, native_args) in [
            (
                Some(r#"{"city":"東京","n":[1,2.50]}"#),
                json!(r#"{"city":"東京","n":[1,2.50]}"#),
            ),
            (Some("not json"), json!("not json")),
            (Some(""), json!("{}")),
            (None, json!("{}")),
        ] {
            let raw = [
                wire("user", Some("Hi")),
                RawMessage {
                    reasoning_content: Some("Plan"),
                    tool_calls: vec![RawToolCall {
                        id: Some("c1"),
                        name: Some("weather"),
                        args,
                    }],
                    ..wire("assistant", None)
                },
                RawMessage {
                    tool_call_id: Some("c1"),
                    ..wire("tool", Some("18C"))
                },
            ];
            let native = messages_of(json!([
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "", "reasoning_content": "Plan",
                 "tool_calls": [{"id": "c1", "function": {"name": "weather", "arguments": native_args}}]},
                {"role": "tool", "content": "18C", "tool_call_id": "c1"},
            ]));
            assert_eq!(
                encoder
                    .encode_chat(&raw, None, true, None)
                    .unwrap()
                    .to_vec(),
                encoder.encode_messages(&native, None, true, None).unwrap(),
                "{args:?}"
            );
        }
        let prompt = encoder
            .render_prompt(
                &messages_of(json!([{"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "function": {"name": "f", "arguments": "{\"city\": \"Oslo\"}"}}]}])),
                None,
                true,
                None,
            )
            .unwrap();
        assert!(
            prompt.contains(
                "<｜DSML｜parameter name=\"city\" string=\"true\">Oslo</｜DSML｜parameter>"
            )
        );

        let raw = [wire("user", Some("Hi")), wire("latest_reminder", None)];
        let native = messages_of(json!([{"role": "user", "content": "Hi"},
            {"role": "latest_reminder", "content": ""}]));
        assert_eq!(
            encoder
                .encode_chat(&raw, None, true, None)
                .unwrap()
                .to_vec(),
            encoder.encode_messages(&native, None, true, None).unwrap()
        );
    }

    /// Every spelling MAX renders alike keys one cache entry, and a word the
    /// generic resolver would read as "none" still thinks, as MAX renders it.
    #[test]
    fn effort_spellings_share_what_max_renders() {
        let mut encoder = DeepSeekV4::new();
        let raw = [wire("user", Some("Hi"))];
        let mut ids = |kwargs: Value| {
            encoder
                .encode_chat(&raw, None, true, Some(&kwargs_of(kwargs)))
                .unwrap()
                .to_vec()
        };
        let high = ids(json!({}));
        assert!(high.ends_with(&[128804, 128821]));
        for effort in [
            json!("high"),
            json!("xhigh"),
            json!("bogus"),
            json!("None"),
            json!(" none"),
            json!(50),
            json!(null),
            json!(true),
        ] {
            assert_eq!(ids(json!({"reasoning_effort": effort})), high, "{effort}");
        }
        let low = ids(json!({"reasoning_effort": "low"}));
        assert_ne!(low, high);
        for effort in ["minimal", "medium"] {
            assert_eq!(ids(json!({"reasoning_effort": effort})), low, "{effort}");
        }
        assert_ne!(ids(json!({"reasoning_effort": "max"})), high);
        let chat = ids(json!({"reasoning_effort": "none"}));
        assert!(chat.ends_with(&[128804, 128822]));
        assert_eq!(
            ids(json!({"thinking": false, "reasoning_effort": "max"})),
            chat
        );
        assert_eq!(
            ids(json!({"thinking": true, "reasoning_effort": "none"})),
            chat
        );
        assert_eq!(ids(json!({"context": "x", "drop_thinking": 1})), high);
        assert_eq!(encoder.cache_len(), 4);
    }

    #[test]
    fn decoding_keeps_the_markers_a_parser_reads() {
        let encoder = DeepSeekV4::new();
        let ids = deepseek_v4().encode("<think>r</think>a<｜end▁of▁sentence｜>", None);
        assert_eq!(
            String::from_utf8(encoder.decode_raw(&ids).unwrap()).unwrap(),
            "<think>r</think>a"
        );
    }
}
