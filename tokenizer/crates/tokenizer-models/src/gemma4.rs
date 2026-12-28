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
//! The Gemma 4 family, which [`TemplateEncoder`](crate::template::TemplateEncoder) renders over
//! [`GEMMA4`](tokenizer_core::families::gemma4::GEMMA4), which declares how its
//! template renders.

#[cfg(test)]
use minijinja::Environment;
#[cfg(test)]
use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizer_core::families::gemma4::GEMMA4;

#[cfg(test)]
use crate::cache::Config;
#[cfg(test)]
use crate::template::reopen_turn_after_tool_text;
pub use crate::template::{FunctionCallInput, Message, ToolCallInput};

/// Gemma 4 chat-template variant. The whole family shares one vocab; the
/// templates differ only in the generation prompt's thinking scaffold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Flavor {
    /// `gemma-4-31B`, `gemma-4-26B-A4B`: the generation prompt appends a
    /// `<|channel>thought\n<channel|>` scaffold unless `enable_thinking` is set.
    #[default]
    Thinking,
    /// `gemma-4-E2B`, `gemma-4-E4B`: the generation prompt never appends the
    /// thought scaffold (otherwise identical to the thinking template).
    NonThinking,
}

impl Flavor {
    /// Classify a model name as [`GEMMA4`]'s chat flavors do.
    pub fn detect(model: &str) -> Self {
        match GEMMA4.chat.map(|chat| chat.flavor(model).label) {
            Some("nonthinking") => Flavor::NonThinking,
            _ => Flavor::Thinking,
        }
    }

    /// The `FamilySpec` template label this flavor selects.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Flavor::Thinking => "thinking",
            Flavor::NonThinking => "nonthinking",
        }
    }

    #[cfg(test)]
    fn chat_template(self) -> &'static str {
        crate::testing::vendored_template(&GEMMA4, self.label())
    }
}

#[cfg(test)]
fn build_env(template: &str) -> Environment<'static> {
    let mut env = crate::universal::reference_environment();
    let reopened = reopen_turn_after_tool_text(template).unwrap_or_else(|error| panic!("{error}"));
    env.add_template_owned("chat".to_string(), reopened)
        .expect("Gemma 4 chat template must compile");
    env
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::TemplateEncoder;

    fn gemma4(flavor: Flavor) -> TemplateEncoder {
        crate::testing::template_encoder(&GEMMA4, flavor.label(), Config::default())
    }

    fn basic_chat() -> Vec<Message> {
        vec![
            Message::new("user", "Hello"),
            Message::new("assistant", "Hi there!"),
            Message::new("user", "How are you?"),
        ]
    }

    #[test]
    fn encode_basic_chat_returns_some_tokens() {
        let mut enc = gemma4(Flavor::Thinking);
        let toks = enc
            .encode_messages_ref(&basic_chat(), None, true, None)
            .expect("encode must succeed");
        assert!(!toks.is_empty());
        assert_eq!(toks[0], 2, "Gemma chat template starts with <bos>");
    }

    #[test]
    fn encode_tool_call_with_mapping_arguments_succeeds() {
        // Gemma 4's template pipes `function['arguments'] | dictsort`, which needs
        // a mapping (decoded at the wire→owned boundary), not a JSON string.
        let mut asst = Message::new("assistant", "");
        asst.tool_calls = Some(vec![ToolCallInput {
            id: Some("c1".into()),
            function: FunctionCallInput {
                name: Some("get_weather".into()),
                arguments: serde_json::json!({"city": "SF"}),
            },
        }]);
        let msgs = vec![Message::new("user", "weather?"), asst];
        let toks = gemma4(Flavor::Thinking)
            .encode_messages(&msgs, None, true, None)
            .expect("tool-call turn must render + encode");
        assert!(!toks.is_empty());
    }

    // --- Tool-call argument normalization + template contract (PR #91688 review) ---

    /// Render the Thinking-flavor template to its raw string so a test can
    /// assert on the exact prompt, not just the token count.
    fn render_thinking(
        msgs: &[Message],
        kwargs: Option<&JsonMap<String, JsonValue>>,
    ) -> Result<String, minijinja::Error> {
        gemma4(Flavor::Thinking)
            .framing
            .render(msgs, None, true, kwargs)
    }

    /// Render the Thinking template from a raw JSON context, bypassing the typed
    /// [`Message`] (whose `content` is a flattened string). Needed to exercise the
    /// dict-shaped content-parts branches (image/audio/video) the way an HF/OpenAI
    /// caller feeds them.
    fn render_raw(ctx: JsonValue) -> String {
        build_env(Flavor::Thinking.chat_template())
            .get_template("chat")
            .expect("template compiles")
            .render(ctx)
            .expect("raw context must render")
    }

    fn tool_call_msg(arguments: JsonValue) -> Message {
        let mut asst = Message::new("assistant", "");
        asst.tool_calls = Some(vec![ToolCallInput {
            id: Some("c1".into()),
            function: FunctionCallInput {
                name: Some("get_weather".into()),
                arguments,
            },
        }]);
        asst
    }

    #[test]
    fn tool_call_string_arguments_deserialize_to_mapping() {
        // The pyo3 `TemplateEncoder` path deserializes messages straight from the
        // OpenAI JSON shape, where `arguments` is a JSON-encoded *string*. The
        // custom deserializer must decode it to the mapping the template needs so
        // it never hits `raise_exception`.
        let m: Message = serde_json::from_value(serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c1",
                "function": {"name": "get_weather", "arguments": "{\"city\": \"SF\"}"}
            }]
        }))
        .expect("message must deserialize");
        let args = &m.tool_calls.as_ref().unwrap()[0].function.arguments;
        assert!(
            args.is_object(),
            "string arguments must decode to a mapping, got {args:?}"
        );
        assert_eq!(args["city"], serde_json::json!("SF"));
    }

    #[test]
    fn tool_call_string_and_object_arguments_render_identically() {
        // A wire string `{"city":"SF"}` and an already-decoded object must produce
        // byte-identical prompts — the point of normalizing at the deserialize
        // boundary so pyo3 and the borrowed→owned path agree.
        let from_string: Message = serde_json::from_value(serde_json::json!({
            "role": "assistant", "content": "",
            "tool_calls": [{"id": "c1", "function": {
                "name": "get_weather", "arguments": "{\"city\": \"SF\"}"}}]
        }))
        .unwrap();
        let from_object = tool_call_msg(serde_json::json!({"city": "SF"}));

        let user = Message::new("user", "weather?");
        let s1 = render_thinking(&[user.clone(), from_string], None).expect("renders");
        let s2 = render_thinking(&[user, from_object], None).expect("renders");
        assert_eq!(
            s1, s2,
            "string- and object-shaped args must render identically"
        );
        assert!(
            s1.contains("call:get_weather{"),
            "tool call must render: {s1}"
        );
    }

    #[test]
    fn tool_call_empty_string_arguments_render_as_empty_object() {
        // `""` and absent args both normalize to `{}` → the template's `is mapping`
        // branch with an empty body, never the raise.
        let from_empty: Message = serde_json::from_value(serde_json::json!({
            "role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": "ping", "arguments": ""}}]
        }))
        .unwrap();
        let s = render_thinking(&[Message::new("user", "hi"), from_empty], None)
            .expect("empty-string args must render, not raise");
        assert!(s.contains("call:ping{}"), "empty args → empty object: {s}");
    }

    #[test]
    fn tool_call_malformed_arguments_surface_as_clean_render_error() {
        // Malformed-JSON `arguments` stays a string (both normalizers preserve it),
        // so the template's `raise_exception` fires. It must surface as a clean
        // render error naming the contract — not a panic.
        let bad: Message = serde_json::from_value(serde_json::json!({
            "role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": "f", "arguments": "{not valid json"}}]
        }))
        .unwrap();
        assert!(
            bad.tool_calls.as_ref().unwrap()[0]
                .function
                .arguments
                .is_string(),
            "malformed JSON must be preserved verbatim as a string"
        );
        let err = render_thinking(&[Message::new("user", "hi"), bad], None)
            .expect_err("malformed args must raise");
        assert!(
            err.to_string().contains("must be a JSON object"),
            "raise must name the contract, got: {err}"
        );
    }

    #[test]
    fn tool_call_non_object_arguments_raise() {
        // Valid JSON that is not an object (a bare number) is still a malformed
        // tool call per the OpenAI shape; the template rejects it. Pins the
        // faithful-to-upstream behavior.
        let n: Message = serde_json::from_value(serde_json::json!({
            "role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": "f", "arguments": "42"}}]
        }))
        .unwrap();
        assert!(
            n.tool_calls.as_ref().unwrap()[0]
                .function
                .arguments
                .is_number()
        );
        let err = render_thinking(&[Message::new("user", "hi"), n], None)
            .expect_err("non-object args must raise");
        assert!(err.to_string().contains("must be a JSON object"));
    }

    #[test]
    fn image_and_image_url_content_parts_both_emit_placeholder() {
        // Alex: OpenAI content parts spell images `image_url`; the template accepts
        // both `image` and `image_url`. The wire's typed parts spell only `image`.
        let one_part = |ty: &str| {
            serde_json::json!({
                "messages": [{"role": "user", "content": [{"type": ty}]}],
                "tools": [],
                "add_generation_prompt": false,
                "bos_token": "<bos>",
                "eos_token": "<eos>",
            })
        };
        assert!(render_raw(one_part("image_url")).contains("<|image|>"));
        assert!(render_raw(one_part("image")).contains("<|image|>"));
        assert!(
            !render_raw(one_part("text")).contains("<|image|>"),
            "a non-image part must not emit an image placeholder"
        );
    }

    /// A wire image part renders the placeholder where it sits, as the same text
    /// with the placeholder spelled out does, and a text message renders as the
    /// owned text message does.
    #[test]
    fn a_wire_image_part_renders_its_placeholder_in_place() {
        use crate::raw::{RawContent, RawMessage, RawPart};
        let user = |content| RawMessage {
            role: "user",
            content: Some(content),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        };
        let encode_wire = |raw: &[RawMessage<'_>]| {
            crate::ChatTokenizer::encode_chat(&mut gemma4(Flavor::Thinking), raw, None, true, None)
                .expect("renders")
                .to_vec()
        };
        let encode_owned = |text: &str| {
            gemma4(Flavor::Thinking)
                .encode_messages(&[Message::new("user", text)], None, true, None)
                .expect("renders")
        };
        let parts = encode_wire(&[user(RawContent::Parts(vec![
            RawPart::Text("Look:"),
            RawPart::Image,
            RawPart::Text("What is it?"),
        ]))]);
        assert_eq!(parts, encode_owned("Look:<|image|>What is it?"));
        let without = encode_owned("Look:What is it?");
        assert_eq!(parts.len(), without.len() + 1, "one placeholder token");

        let text = encode_wire(&[user(RawContent::Text("Look: What is it?"))]);
        assert_eq!(text, encode_owned("Look: What is it?"));
    }

    #[test]
    fn enable_thinking_kwarg_controls_thought_scaffold() {
        // `enable_thinking` reaches the template only through the render kwargs.
        // Default (absent) suppresses reasoning via the closed empty scaffold;
        // true opens it (the `<|think|>` preamble appears, the closed scaffold
        // drops). Pins the wiring the serving callers must thread.
        let msgs = vec![Message::new("user", "hi")];

        let default = render_thinking(&msgs, None).unwrap();
        assert!(
            default.contains("<|channel>thought\n<channel|>"),
            "thinking-off must emit the closed scaffold: {default}"
        );
        assert!(
            !default.contains("<|think|>"),
            "no reasoning preamble when thinking is off"
        );

        let mut kwargs = JsonMap::new();
        kwargs.insert("enable_thinking".into(), JsonValue::Bool(true));
        let on = render_thinking(&msgs, Some(&kwargs)).unwrap();
        assert!(
            on.contains("<|think|>"),
            "enable_thinking=true must open reasoning: {on}"
        );
        assert!(
            !on.contains("<|channel>thought\n<channel|>"),
            "enable_thinking=true must drop the closed scaffold: {on}"
        );
    }

    #[test]
    fn preserve_thinking_kwarg_reemits_prior_tool_call_reasoning() {
        // `preserve_thinking` re-emits reasoning on a pre-final-turn assistant
        // tool-call message (thinking_gate: `preserve_thinking and tool_calls`).
        // Without it, only reasoning after the last user message renders.
        let mut asst = tool_call_msg(serde_json::json!({"q": "x"}));
        asst.reasoning_content = Some("BECAUSE_REASON".into());
        let msgs = vec![Message::new("user", "q1"), asst, Message::new("user", "q2")];

        let without = render_thinking(&msgs, None).unwrap();
        assert!(
            !without.contains("BECAUSE_REASON"),
            "prior-turn reasoning suppressed by default: {without}"
        );

        let mut kwargs = JsonMap::new();
        kwargs.insert("preserve_thinking".into(), JsonValue::Bool(true));
        let with = render_thinking(&msgs, Some(&kwargs)).unwrap();
        assert!(
            with.contains("BECAUSE_REASON"),
            "preserve_thinking must re-emit prior reasoning: {with}"
        );
    }

    fn render_flavor(flavor: Flavor, msgs: &[Message], enable_thinking: bool) -> String {
        let mut kwargs = JsonMap::new();
        kwargs.insert("enable_thinking".into(), JsonValue::Bool(enable_thinking));
        gemma4(flavor)
            .framing
            .render(msgs, None, true, Some(&kwargs))
            .expect("renders")
    }

    /// A user turn, an assistant tool call carrying `content`, and its result.
    fn tool_round_trip(content: Option<&str>) -> Vec<Message> {
        let mut asst = tool_call_msg(serde_json::json!({"city": "SF"}));
        asst.content = content.map(Into::into);
        let mut tool = Message::new("tool", "sunny");
        tool.tool_call_id = Some("c1".into());
        vec![Message::new("user", "weather?"), asst, tool]
    }

    const FLAVORS: [Flavor; 2] = [Flavor::Thinking, Flavor::NonThinking];

    /// What the generation prompt appends to open a fresh model turn.
    fn fresh_model_turn(flavor: Flavor, enable_thinking: bool) -> &'static str {
        match (flavor, enable_thinking) {
            (Flavor::Thinking, false) => "<|turn>model\n<|channel>thought\n<channel|>",
            _ => "<|turn>model\n",
        }
    }

    /// Text after an assistant's tool results closes its turn, so the
    /// generation prompt has to open a new one. Upstream's template leaves the
    /// prompt outside any turn here, and the model decodes garbage from it.
    #[test]
    fn content_after_tool_results_reopens_the_model_turn() {
        let mut wrong = Vec::new();
        for flavor in FLAVORS {
            for thinking in [false, true] {
                for content in ["thought\n", "Reading again."] {
                    let out = render_flavor(flavor, &tool_round_trip(Some(content)), thinking);
                    let tail = format!(
                        "<tool_response|>{}<turn|>\n{}",
                        content.trim(),
                        fresh_model_turn(flavor, thinking)
                    );
                    if !out.ends_with(&tail) {
                        wrong.push(format!(
                            "{flavor:?} thinking={thinking} {content:?}: {out:?}"
                        ));
                    }
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "no open model turn:\n{}",
            wrong.join("\n")
        );
    }

    /// The vendored templates are the checkpoints' own, so without the patch the
    /// generation prompt after tool text sits outside any turn.
    #[test]
    fn the_unpatched_template_leaves_the_prompt_outside_a_turn() {
        for flavor in FLAVORS {
            let mut unpatched = crate::universal::reference_environment();
            unpatched
                .add_template("chat", flavor.chat_template())
                .expect("compiles");
            let ctx = serde_json::json!({
                "messages": tool_round_trip(Some("Reading again.")),
                "add_generation_prompt": true,
                "bos_token": "<bos>",
            });
            let out = unpatched
                .get_template("chat")
                .expect("compiles")
                .render(ctx)
                .expect("renders");
            assert!(
                out.ends_with("Reading again.<turn|>\n"),
                "{flavor:?}: {out:?}"
            );
        }
    }

    /// Patching a template that already reopens the turn changes nothing; a
    /// template with no branch is returned as written, and one with several is refused.
    #[test]
    fn the_reopened_turn_patch_is_idempotent_and_anchored() {
        for flavor in FLAVORS {
            let once = reopen_turn_after_tool_text(flavor.chat_template()).expect("patches");
            assert_ne!(once, flavor.chat_template());
            assert_eq!(
                reopen_turn_after_tool_text(&once).as_deref(),
                Ok(once.as_str())
            );
        }
        // A custom template without the branch serves as written (MXSERV-1388).
        assert_eq!(
            reopen_turn_after_tool_text("{{ messages[0]['content'] }}").as_deref(),
            Ok("{{ messages[0]['content'] }}")
        );
        let twice = format!(
            "{}{}",
            Flavor::Thinking.chat_template(),
            Flavor::Thinking.chat_template()
        );
        assert!(reopen_turn_after_tool_text(&twice).is_err());
    }

    /// NVIDIA's NVFP4 checkpoints ship an older template, without the
    /// `next_nt.found` guard. It still needs the patch, and must boot (MXSERV-1423).
    #[test]
    fn the_nvfp4_checkpoint_template_reopens_the_model_turn() {
        let nvfp4 = include_str!("../testdata/checkpoint_templates/gemma-4-nvfp4.jinja");
        let patched = reopen_turn_after_tool_text(nvfp4).expect("patches");
        assert_ne!(patched, nvfp4);
        assert_eq!(
            reopen_turn_after_tool_text(&patched).as_deref(),
            Ok(patched.as_str())
        );
        let mut env = crate::universal::reference_environment();
        env.add_template_owned("chat".to_string(), patched)
            .expect("compiles");
        let out = env
            .get_template("chat")
            .expect("compiles")
            .render(serde_json::json!({
                "messages": tool_round_trip(Some("Reading again.")),
                "add_generation_prompt": true,
                "bos_token": "<bos>",
            }))
            .expect("renders");
        assert!(
            out.ends_with("Reading again.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"),
            "{out:?}"
        );
    }

    /// The common agentic shape: no text after the tool results, so the model
    /// continues the same turn. Pinned byte-for-byte, as prefix caches key on it.
    #[test]
    fn empty_content_after_tool_results_continues_the_model_turn() {
        let history = "<|turn>user\nweather?<turn|>\n<|turn>model\n\
<|tool_call>call:get_weather{city:<|\"|>SF<|\"|>}<tool_call|>\
<|tool_response>response:get_weather{value:<|\"|>sunny<|\"|>}<tool_response|>";
        for flavor in FLAVORS {
            for content in [None, Some("")] {
                assert_eq!(
                    render_flavor(flavor, &tool_round_trip(content), false),
                    format!("<bos>{history}"),
                    "{flavor:?} content={content:?}"
                );
                assert_eq!(
                    render_flavor(flavor, &tool_round_trip(content), true),
                    format!("<bos><|turn>system\n<|think|>\n<turn|>\n{history}<|channel>thought\n"),
                    "{flavor:?} content={content:?} thinking"
                );
            }
        }
    }

    /// Prompts without tool results keep their exact bytes.
    #[test]
    fn prompts_without_tool_results_are_unchanged() {
        let single = vec![Message::new("user", "hi")];
        let multi = basic_chat();
        let multi_history = "<|turn>user\nHello<turn|>\n<|turn>model\nHi there!<turn|>\n\
<|turn>user\nHow are you?<turn|>\n";
        for flavor in FLAVORS {
            for thinking in [false, true] {
                let system = if thinking {
                    "<|turn>system\n<|think|>\n<turn|>\n"
                } else {
                    ""
                };
                let open = fresh_model_turn(flavor, thinking);
                assert_eq!(
                    render_flavor(flavor, &single, thinking),
                    format!("<bos>{system}<|turn>user\nhi<turn|>\n{open}"),
                    "{flavor:?} thinking={thinking} single"
                );
                assert_eq!(
                    render_flavor(flavor, &multi, thinking),
                    format!("<bos>{system}{multi_history}{open}"),
                    "{flavor:?} thinking={thinking} multi"
                );
            }
        }
    }

    #[test]
    fn test_flavor_detect() {
        assert_eq!(Flavor::detect("google/gemma-4-E2B-it"), Flavor::NonThinking);
        assert_eq!(Flavor::detect("google/gemma-4-E4B-it"), Flavor::NonThinking);
        assert_eq!(Flavor::detect("google/gemma-4-31B-it"), Flavor::Thinking);
        assert_eq!(
            Flavor::detect("google/gemma-4-26B-A4B-it"),
            Flavor::Thinking
        );
        // Unversioned/default names use the thinking template.
        assert_eq!(Flavor::detect("gemma-4"), Flavor::Thinking);
    }

    #[test]
    fn test_nonthinking_flavor_omits_thought_scaffold() {
        // The thinking template appends `<|channel>thought\n<channel|>` to the
        // generation prompt; the E2B/E4B template omits it. So the non-thinking
        // output is a strict prefix of the thinking output for the same request.
        let msgs = vec![Message::new("user", "Hi")];
        let thinking = gemma4(Flavor::Thinking)
            .encode_messages(&msgs, None, true, None)
            .unwrap();
        let non_thinking = gemma4(Flavor::NonThinking)
            .encode_messages(&msgs, None, true, None)
            .unwrap();
        assert!(
            thinking.len() > non_thinking.len(),
            "thinking prompt must carry extra scaffold tokens"
        );
        assert_eq!(&thinking[..non_thinking.len()], non_thinking.as_slice());
    }

    #[test]
    fn cache_returns_same_tokens_on_hit() {
        let mut enc = gemma4(Flavor::Thinking);
        let msgs = basic_chat();
        let first = enc
            .encode_messages_ref(&msgs, None, true, None)
            .unwrap()
            .to_vec();
        let second = enc
            .encode_messages_ref(&msgs, None, true, None)
            .unwrap()
            .to_vec();
        assert_eq!(first, second);
        // Whole-prompt cache counts one hit/miss per request (not per message).
        assert!(enc.stats().cache_hits >= 1);
    }

    #[test]
    fn cache_miss_after_message_change() {
        let mut enc = gemma4(Flavor::Thinking);
        let m1 = vec![Message::new("user", "hello")];
        let m2 = vec![Message::new("user", "hi")];
        let t1 = enc
            .encode_messages_ref(&m1, None, true, None)
            .unwrap()
            .to_vec();
        let t2 = enc
            .encode_messages_ref(&m2, None, true, None)
            .unwrap()
            .to_vec();
        assert_ne!(t1, t2);
        // Two distinct requests → two misses.
        assert!(enc.stats().cache_misses >= 2);
    }

    #[test]
    fn cache_busts_on_add_generation_prompt_flip() {
        let mut enc = gemma4(Flavor::Thinking);
        let msgs = basic_chat();
        let with_gen = enc
            .encode_messages_ref(&msgs, None, true, None)
            .unwrap()
            .to_vec();
        let without_gen = enc
            .encode_messages_ref(&msgs, None, false, None)
            .unwrap()
            .to_vec();
        assert_ne!(
            with_gen, without_gen,
            "add_generation_prompt must affect output"
        );
    }

    #[test]
    fn cache_busts_on_kwargs_change() {
        let mut enc = gemma4(Flavor::Thinking);
        let msgs = basic_chat();
        let flag = |on: bool| {
            let mut k = JsonMap::new();
            k.insert("enable_thinking".to_string(), JsonValue::Bool(on));
            k
        };
        let thinking = enc
            .encode_messages_ref(&msgs, None, true, Some(&flag(true)))
            .unwrap()
            .to_vec();
        let not_thinking = enc
            .encode_messages_ref(&msgs, None, true, Some(&flag(false)))
            .unwrap()
            .to_vec();
        assert_ne!(thinking, not_thinking, "the switch changes the prompt");
        assert!(
            enc.stats().cache_misses >= 2,
            "so the two must not share an entry"
        );
    }

    /// A stated effort turns thinking on even where the template has no effort
    /// setting to read.
    ///
    /// Gemma has a switch and no levels, so every level other than `none` means
    /// the same on and they share one cache entry.
    ///
    /// This diverges from `apply_chat_template` on purpose, which hands the
    /// unread key to the template and renders the bare prompt: `reasoning_effort`
    /// is the client's field, not the template's. No oracle golden can pin the
    /// choice, because a golden records the reference.
    #[test]
    fn a_stated_effort_reaches_gemmas_switch() {
        let mut enc = gemma4(Flavor::Thinking);
        let msgs = basic_chat();
        let effort = |level: &str| {
            let mut k = JsonMap::new();
            k.insert(
                "reasoning_effort".to_string(),
                JsonValue::String(level.into()),
            );
            k
        };
        let bare = enc
            .encode_messages_ref(&msgs, None, true, None)
            .unwrap()
            .to_vec();
        let low = enc
            .encode_messages_ref(&msgs, None, true, Some(&effort("low")))
            .unwrap()
            .to_vec();
        let high = enc
            .encode_messages_ref(&msgs, None, true, Some(&effort("high")))
            .unwrap()
            .to_vec();
        assert_ne!(low, bare, "a level must turn the switch on");
        assert_eq!(low, high, "gemma has no level to tell them apart by");
        assert_eq!(
            enc.stats().cache_misses,
            2,
            "one entry for bare, one shared by both levels"
        );
    }

    #[test]
    fn cache_disabled_via_config() {
        let cfg = Config {
            enable_cache: false,
            ..Config::default()
        };
        let mut enc = crate::testing::template_encoder(&GEMMA4, Flavor::Thinking.label(), cfg);
        let msgs = basic_chat();
        let _ = enc.encode_messages_ref(&msgs, None, true, None).unwrap();
        let _ = enc.encode_messages_ref(&msgs, None, true, None).unwrap();
        assert_eq!(enc.cache_len(), 0);
    }

    #[test]
    fn clear_cache_drops_entries() {
        let mut enc = gemma4(Flavor::Thinking);
        let _ = enc
            .encode_messages_ref(&basic_chat(), None, true, None)
            .unwrap();
        assert!(enc.cache_len() >= 1);
        enc.clear_cache();
        assert_eq!(enc.cache_len(), 0);
    }
}
