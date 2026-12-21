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
//! Chat encoder for MiMo-V2.6-Flash: the checkpoint's own template, rendered as
//! `apply_chat_template` renders it and encoded on the compiled vocab.

use minijinja::Environment;
use serde::Serialize;
use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizer_core::{DecodeResult, SegmentCache, mimo_v2, reasoning::ReasoningSpec};

use crate::{
    EncoderError,
    cache::Config,
    engine::TextDecode,
    raw::RawMessage,
    whole_prompt::{RenderBuf, WholePromptEncoder, WholePromptFraming},
};
pub use crate::{
    chat_message::{FunctionCallInput, ToolCallInput},
    universal::{Content, Part},
};

/// A MiMo message. Its content keeps image parts, which the template renders as
/// `<|vision_start|><|image_pad|><|vision_end|>`.
pub type Message = crate::chat_message::Message<Content>;

/// The template label [`tokenizer_core::families::mimo_v2::MIMO_V2`] ships.
pub(crate) const LABEL: &str = "mimo-v2.6-flash";

fn build_env(template: &str) -> Result<Environment<'static>, String> {
    let mut env = crate::universal::reference_environment();
    // Not in the reference environment: the other families' templates render with the
    // builtin, and switching it there changes their prompts.
    env.add_test("iterable", is_iterable_test);
    env.add_template_owned("chat", template.to_owned())
        .map_err(|error| format!("the MiMo chat template: {error}"))?;
    Ok(env)
}

/// jinja2's `iterable` test is whether `iter(value)` succeeds, which `None` fails and
/// jinja2's `Undefined` passes. minijinja's builtin iterates `none` as empty, so the
/// template's `tools is iterable and tools | length > 0` reaches `length` on `none` and
/// aborts every request that carries no tools.
fn is_iterable_test(value: &minijinja::Value) -> bool {
    !value.is_none() && value.try_iter().is_ok()
}

/// `kwargs` is flattened first so the explicit fields below win duplicate keys.
#[derive(Serialize)]
struct RenderCtx<'a> {
    #[serde(flatten, serialize_with = "crate::template_json::map")]
    kwargs: &'a JsonMap<String, JsonValue>,
    messages: &'a [Message],
    #[serde(serialize_with = "crate::template_json::opt_slice")]
    tools: Option<&'a [JsonValue]>,
    add_generation_prompt: bool,
}

pub struct MimoV2Framing {
    env: Environment<'static>,
    segments: SegmentCache,
    render_buf: RenderBuf,
    caching: bool,
}

impl WholePromptFraming for MimoV2Framing {
    fn reasoning(&self) -> Option<ReasoningSpec> {
        Some(tokenizer_core::families::mimo_v2::MIMO_V2.reasoning_for(LABEL))
    }

    const FAMILY: &'static str = "mimo-v2";
    type Msg = Message;

    /// The template writes an image marker only for an image part.
    fn renders_parts(&self) -> bool {
        true
    }

    fn build_messages(&self, raw: &[RawMessage<'_>]) -> Vec<Message> {
        crate::raw::to_chat_messages(raw)
    }

    fn render_and_encode(
        &mut self,
        messages: &[Message],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
        out: &mut Vec<u32>,
    ) -> Result<(), i32> {
        let empty_kwargs = JsonMap::new();
        let ctx = RenderCtx {
            kwargs: kwargs.unwrap_or(&empty_kwargs),
            messages,
            // `[]` renders as `None` does: the template guards on `tools | length > 0`.
            tools: tools.filter(|t| !t.is_empty()),
            add_generation_prompt,
        };
        let tmpl = self
            .env
            .get_template("chat")
            .map_err(|_| EncoderError::EncodeFailed.to_code())?;
        self.render_buf
            .render(|buf| tmpl.render_captured_to(ctx, buf))
            .map_err(|e| EncoderError::from_render(&e).to_code())?;
        let rendered = self
            .render_buf
            .as_str()
            .map_err(|_| EncoderError::EncodeFailed.to_code())?;
        if self.caching {
            mimo_v2::mimo_v2().encode_segments_cached(rendered, &mut self.segments, out);
        } else {
            out.extend_from_slice(&mimo_v2::mimo_v2().encode(rendered, None));
        }
        Ok(())
    }

    fn decode_raw(&self, tokens: &[u32], skip_special_tokens: bool) -> Option<Vec<u8>> {
        mimo_v2::mimo_v2().decode_raw(tokens, skip_special_tokens)
    }

    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        mimo_v2::mimo_v2().decode_result(tokens, skip_special_tokens)
    }
}

/// Chat encoder for MiMo-V2.6-Flash. Not thread-safe per instance; callers pool.
pub type MimoV2 = WholePromptEncoder<MimoV2Framing>;

impl WholePromptEncoder<MimoV2Framing> {
    /// The encoder rendering `template`, the checkpoint's own.
    ///
    /// # Errors
    ///
    /// A template that does not compile.
    pub fn new(template: &str, config: Config) -> Result<Self, String> {
        Ok(WholePromptEncoder::from_framing(
            MimoV2Framing {
                env: build_env(template)?,
                segments: SegmentCache::new(mimo_v2::mimo_v2()),
                render_buf: RenderBuf::new(),
                caching: config.enable_cache,
            },
            config,
        ))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tokenizer_core::incremental::{IncrementalDecoder, StreamDecode};

    use super::*;
    use crate::dispatch::{BuildMode, for_model};

    fn mimo() -> MimoV2 {
        let template =
            crate::testing::vendored_template(&tokenizer_core::families::mimo_v2::MIMO_V2, LABEL);
        MimoV2::new(template, Config::default()).expect("the MiMo template compiles")
    }

    /// Offline guard for the pre-tokenizer, the added tokens and the template's framing.
    /// Regenerated by `testdata/oracle/gen_mimo_v2_edge_goldens.py`.
    const GOLDENS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/mimo_v2_edge_goldens.json"
    ));

    fn hf_ids(case: &JsonValue) -> Vec<u32> {
        case["hf_ids"]
            .as_array()
            .expect("every MiMo golden carries hf_ids")
            .iter()
            .map(|v| u32::try_from(v.as_u64().expect("an id")).expect("a u32 id"))
            .collect()
    }

    #[test]
    fn mimo_edge_case_parity_vs_hf_goldens() {
        let cases: Vec<JsonValue> = serde_json::from_str(GOLDENS).expect("valid goldens json");
        let (mut texts, mut chats) = (0, 0);
        for case in &cases {
            let name = case["name"].as_str().expect("a name");
            let ours = match case["kind"].as_str() {
                Some("text") => {
                    texts += 1;
                    mimo_v2::mimo_v2().encode(case["text"].as_str().expect("text"), None)
                }
                Some("chat") => {
                    chats += 1;
                    let messages: Vec<Message> =
                        serde_json::from_value(case["messages"].clone()).expect("messages");
                    let tools: Option<Vec<JsonValue>> =
                        serde_json::from_value(case["tools"].clone()).expect("tools");
                    let kwargs: JsonMap<String, JsonValue> =
                        serde_json::from_value(case["kwargs"].clone()).expect("kwargs");
                    let agp = case["add_generation_prompt"].as_bool().expect("a flag");
                    mimo()
                        .encode_messages(&messages, tools.as_deref(), agp, Some(&kwargs))
                        .unwrap_or_else(|e| panic!("MiMo golden {name:?} failed to encode: {e}"))
                }
                other => panic!("golden {name:?} has unknown kind {other:?}"),
            };
            assert_eq!(ours, hf_ids(case), "MiMo golden {name:?} diverged from HF");
        }
        assert!(
            texts >= 60 && chats >= 25,
            "expected the full MiMo set, got {texts} text and {chats} chat"
        );
    }

    /// Whole and streamed decode under `skip_special_tokens`, which keeps exactly the
    /// twelve `special: false` markers the tool-call and reasoning parsers read.
    #[test]
    fn mimo_goldens_decode_as_hf_does() {
        let tok = for_model(
            "XiaomiMiMo/MiMo-V2.6-Flash-RL",
            Config::default(),
            BuildMode::RequireOptimized,
        )
        .expect("the fast path builds");
        let cases: Vec<JsonValue> = serde_json::from_str(GOLDENS).expect("valid goldens json");
        for case in &cases {
            let name = case["name"].as_str().expect("a name");
            let ids = hf_ids(case);
            let want = case["hf_decode_skip"].as_str().expect("a decode");
            assert_eq!(
                tok.decode_result(&ids, true).into_string(),
                want,
                "{name} whole"
            );
            let mut dec = IncrementalDecoder::new(&[], true);
            let mut streamed = String::new();
            for &id in &ids {
                streamed.push_str(&dec.step(&tok, id));
            }
            streamed.push_str(&dec.finish(&tok));
            assert_eq!(streamed, want, "{name} streamed");
        }
    }

    #[test]
    fn iterable_test_matches_jinja2() {
        // Both expected strings are what Python's `ImmutableSandboxedEnvironment`
        // renders. The second is the template's tools guard with `tools=None`, which
        // transformers passes for a request without tools.
        let env = build_env("").expect("an empty template compiles");
        let classes = env
            .render_str(
                r#"{% for v in [none, missing, "ab", [1], {"k": 1}, 3, true] %}{{ "y" if v is iterable else "n" }}{% endfor %}|{{ "y" if nothing is iterable else "n" }}"#,
                (),
            )
            .expect("renders");
        assert_eq!(classes, "nyyyynn|y");

        let guard = "{%- if tools is defined and tools is iterable and tools | length > 0 -%}T{%- endif -%}ok";
        let render = |tools: JsonValue| {
            env.render_str(guard, minijinja::context! { tools => tools })
                .expect("the guard short-circuits before `length`")
        };
        assert_eq!(render(JsonValue::Null), "ok");
        assert_eq!(render(json!([1])), "Tok");
    }

    fn rendered(
        messages: &[Message],
        tools: Option<&[JsonValue]>,
        kwargs: Option<JsonValue>,
    ) -> String {
        let kwargs = kwargs.map(|k| k.as_object().expect("kwargs object").clone());
        let ids = mimo()
            .encode_messages(messages, tools, true, kwargs.as_ref())
            .expect("encode succeeds");
        mimo_v2::mimo_v2().decode_with(&ids, false)
    }

    /// No newline closes a turn, and the generation prompt leaves `<think>` to the model
    /// unless thinking is switched off.
    #[test]
    fn turns_abut_and_thinking_is_on_by_default() {
        let messages = [
            Message::new("system", "Be brief."),
            Message::new("user", "hi"),
        ];
        assert_eq!(
            rendered(&messages, None, None),
            "<|im_start|>system\nBe brief.<|im_end|><|im_start|>user\nhi<|im_end|><|im_start|>assistant\n"
        );
        assert_eq!(
            rendered(&messages, None, Some(json!({"enable_thinking": true}))),
            rendered(&messages, None, None)
        );
        assert!(
            rendered(&messages, None, Some(json!({"enable_thinking": false})))
                .ends_with("<|im_start|>assistant\n<think></think>")
        );
    }

    #[test]
    fn a_past_assistant_turn_keeps_its_reasoning_and_spells_calls_as_xml() {
        let mut answer = Message::new("assistant", "");
        answer.reasoning_content = Some("look it up".to_string());
        answer.tool_calls = Some(vec![ToolCallInput {
            id: Some("call_1".to_string()),
            function: FunctionCallInput {
                name: Some("get_weather".to_string()),
                arguments: json!({"city": "Paris", "days": 3}),
            },
        }]);
        let text = rendered(&[Message::new("user", "weather?"), answer], None, None);
        assert!(
            text.contains(
                "<|im_start|>assistant\n<think>look it up</think><tool_call><function=get_weather>\
                 <parameter=city>Paris</parameter><parameter=days>3</parameter>\
                 </function></tool_call><|im_end|>"
            ),
            "{text}"
        );
    }

    /// A request's image parts reach the prompt as the template writes them, one marker
    /// per image, which the engine counts against the request's images. Pro serves the
    /// checkpoint's own template, so both templates render the request, and the cache
    /// keys where the images sit.
    #[test]
    fn image_parts_render_one_marker_each() {
        use crate::ChatTokenizer;

        const PRO: &str = include_str!("../testdata/checkpoint_templates/mimo-v2.6-pro.jinja");
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,"}});
        let text = json!({"type": "text", "text": "What is the highest bar?"});
        let around = [json!({"role": "user", "content": [image, text, image]})];
        let after = [json!({"role": "user", "content": [text, image]})];
        let around = crate::raw::openai_messages(&around).expect("the parts are accepted");
        let after = crate::raw::openai_messages(&after).expect("the parts are accepted");
        let pro = MimoV2::new(PRO, Config::default()).expect("Pro's template compiles");
        for (name, mut encoder) in [("flash", mimo()), ("pro", pro)] {
            let mut prompt = |raw: &[RawMessage<'_>]| {
                let ids = encoder
                    .encode_chat(raw, None, true, None)
                    .expect("encode succeeds");
                mimo_v2::mimo_v2().decode_with(ids, false)
            };
            let first = prompt(&around);
            assert_eq!(
                first,
                "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\
                 What is the highest bar?<|vision_start|><|image_pad|><|vision_end|>\
                 <|im_end|><|im_start|>assistant\n",
                "{name}"
            );
            assert_eq!(prompt(&around), first, "{name} from the cache");
            assert_eq!(
                prompt(&after),
                "<|im_start|>user\nWhat is the highest bar?\
                 <|vision_start|><|image_pad|><|vision_end|><|im_end|><|im_start|>assistant\n",
                "{name} with the image moved"
            );
        }
    }

    #[test]
    fn tools_open_a_system_block_of_their_own() {
        let tools = [json!({"type": "function", "function": {"name": "f"}})];
        let text = rendered(&[Message::new("user", "hi")], Some(&tools), None);
        assert!(
            text.starts_with(
                "<|im_start|>system\nYou are provided with the following tools:\n\n<tools>\n\
                 {\"type\": \"function\", \"function\": {\"name\": \"f\"}}\n</tools><|im_end|>"
            ),
            "{text}"
        );
        assert_eq!(
            rendered(&[Message::new("user", "hi")], Some(&[]), None),
            rendered(&[Message::new("user", "hi")], None, None),
            "an empty tool list is no tool list"
        );
    }
}
