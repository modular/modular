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
//! Per-model chat encoder for the Llama 3.x family (3.1 / 3.2 text / 3.3).
//!
//! Composes `tokenizer_core::llama3()` (Meta's own tiktoken-family BPE) with a
//! minijinja renderer for the vendored real Llama chat templates and the
//! shared whole-prompt cache shell (`WholePromptEncoder`). Llama 3.0 and the
//! 3.2 Vision (`mllama`) variants are out of scope here — see [`Flavor`] and
//! `dispatch::Family::detect` — and fall back to `Universal`.

use minijinja::Environment;
use serde::Serialize;
use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizer_core::{DecodeResult, llama3 as llama3_bpe, reasoning::ReasoningSpec};

use crate::{
    EncoderError,
    cache::Config,
    raw::RawMessage,
    strftime::strftime_now,
    whole_prompt::{WholePromptEncoder, WholePromptFraming},
};

/// Llama 3.x chat-template variant. The whole family shares one vocab; the
/// templates differ in tool-calling support and the date-header mechanism.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Flavor {
    /// 3.1 and 3.3 Instruct (byte-identical templates): built-in-tool support
    /// (`Environment: ipython`, `<|python_tag|>`/`<|eom_id|>` framing) plus a
    /// fixed `Cutting Knowledge Date` / `Today Date` header.
    #[default]
    Standard,
    /// 3.2 text-only Instruct (1B/3B; NOT the Vision variant): drops
    /// built-in-tool support and `<|python_tag|>` framing entirely, and
    /// computes the date header via `strftime_now` when available.
    Lite,
}

impl Flavor {
    /// Classify a model name (case-insensitive), using the same bounded,
    /// leading-repo-component check `Family::detect` used to route here —
    /// not a bare substring scan, which could disagree with it (e.g. a 3.1
    /// checkpoint suffixed `-v3.2` would otherwise read as Lite).
    pub fn detect(model: &str) -> Self {
        let lower = model.to_lowercase();
        let repo = lower.rsplit('/').next().unwrap_or(lower.as_str());
        if crate::dispatch::contains_token(repo, "3.2")
            || crate::dispatch::contains_token(repo, "3-2")
        {
            Flavor::Lite
        } else {
            Flavor::Standard
        }
    }

    /// The `FamilySpec` template label this flavor selects.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Flavor::Standard => "standard",
            Flavor::Lite => "lite",
        }
    }
}

// `universal::Message`, not `chat_message::Message`: the Llama template gates
// tool-call framing on `'tool_calls' in message` (a literal key-presence
// test, same as gpt-oss/harmony), which needs the key OMITTED for a plain
// message rather than present-as-null. `chat_message::Message` always emits
// the key.
pub use crate::universal::{FunctionCallInput, Message, ToolCallInput};

/// Build the minijinja environment for a given chat template: the shared
/// pycompat/`raise_exception`/`tojson` base plus `strftime_now`, which the
/// `Lite` template calls for its date header (`Standard` never calls it).
fn build_env(template: &str) -> Result<Environment<'static>, String> {
    let mut env = crate::universal::reference_environment();
    env.add_function("strftime_now", |fmt: String| strftime_now(&fmt));
    env.add_template_owned("chat".to_string(), template.to_string())
        .map_err(|error| format!("the Llama 3 chat template: {error}"))?;
    Ok(env)
}

fn reasoning_for(flavor: Flavor) -> ReasoningSpec {
    tokenizer_core::families::llama3::LLAMA3.reasoning_for(flavor.label())
}

/// Llama 3 whole-prompt framing: the vendored minijinja environment (chosen
/// by [`Flavor`] at construction) plus render + decode against the static
/// Llama 3 tokenizer.
pub struct Llama3Framing {
    env: Environment<'static>,
    /// The contract of the template `env` renders.
    reasoning: ReasoningSpec,
}

/// Borrowed render context serialized straight into minijinja. Mirrors
/// `gemma4::RenderCtx`, but `tools` stays `Option` (not defaulted to `&[]`):
/// the template branches on `tools is not none`, so an absent-tools request
/// must serialize as JSON `null`, not `[]`.
#[derive(Serialize)]
struct RenderCtx<'a> {
    #[serde(flatten, serialize_with = "crate::template_json::map")]
    kwargs: &'a JsonMap<String, JsonValue>,
    messages: &'a [Message],
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "crate::template_json::opt_slice"
    )]
    tools: Option<&'a [JsonValue]>,
    add_generation_prompt: bool,
    bos_token: &'a str,
}

impl Llama3Framing {
    fn render(
        &self,
        messages: &[Message],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
    ) -> Result<String, minijinja::Error> {
        let empty_kwargs = JsonMap::new();
        let ctx = RenderCtx {
            kwargs: kwargs.unwrap_or(&empty_kwargs),
            messages,
            tools,
            add_generation_prompt,
            bos_token: "<|begin_of_text|>",
        };

        self.env.get_template("chat")?.render(ctx)
    }
}

impl WholePromptFraming for Llama3Framing {
    fn reasoning(&self) -> Option<ReasoningSpec> {
        Some(self.reasoning)
    }

    const FAMILY: &'static str = "llama3";
    type Msg = Message;

    fn build_messages(&self, raw: &[RawMessage<'_>]) -> Vec<Message> {
        crate::raw::to_universal(raw)
    }

    fn render_and_encode(
        &mut self,
        messages: &[Message],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
        out: &mut Vec<u32>,
    ) -> Result<(), i32> {
        let rendered = self
            .render(messages, tools, add_generation_prompt, kwargs)
            .map_err(|e| EncoderError::from_render(&e).to_code())?;
        // `encode`, not `encode_text_only`: the rendered template embeds literal
        // special-token strings (`<|start_header_id|>...`, `<|eot_id|>`) that
        // must be recognized here, unlike per-message families that push
        // structural ids directly and only ever encode pure content text.
        out.extend(llama3_bpe().encode(&rendered, None));
        Ok(())
    }

    fn decode_raw(&self, tokens: &[u32], skip_special_tokens: bool) -> Option<Vec<u8>> {
        // skip_special_tokens=true (HF default): every added token in the real
        // vocab is `special: true`, so none are preserved under skip=true,
        // matching HF/vLLM (see `build_llama3_tokenizer`).
        Some(
            llama3_bpe()
                .decode_with(tokens, skip_special_tokens)
                .into_bytes(),
        )
    }

    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        llama3_bpe().decode_result(tokens, skip_special_tokens)
    }
}

/// Chat encoder for the Llama 3.x family. Not thread-safe per instance —
/// callers pool instances and round-robin.
pub type Llama3 = WholePromptEncoder<Llama3Framing>;

impl WholePromptEncoder<Llama3Framing> {
    /// `flavor`'s encoder, rendering `template`, the checkpoint's own.
    /// `config.enable_cache` and `config.cache_memory_limit` control the
    /// whole-prompt cache (memory accounting + LRU eviction live in the shared
    /// `MessageCache`).
    ///
    /// # Errors
    ///
    /// A template that does not compile.
    pub fn new(flavor: Flavor, template: &str, config: Config) -> Result<Self, String> {
        Ok(WholePromptEncoder::from_framing(
            Llama3Framing {
                env: build_env(template)?,
                reasoning: reasoning_for(flavor),
            },
            config,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::universal::Content;

    /// Offline guard for Llama-specific template behavior the shared corpus
    /// cannot carry. Regenerated by `testdata/oracle/gen_llama3_edge_goldens.py`.
    const GOLDENS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/llama3_edge_goldens.json"
    ));

    /// One golden case's inputs, in the order `encode_messages` takes them.
    type GoldenInputs = (
        Vec<Message>,
        Option<Vec<JsonValue>>,
        JsonMap<String, JsonValue>,
        bool,
        Flavor,
    );

    fn golden_chat_inputs(c: &JsonValue) -> GoldenInputs {
        let msgs: Vec<Message> = serde_json::from_value(c["messages"].clone()).unwrap();
        let tools: Option<Vec<JsonValue>> = if c["tools"].is_null() {
            None
        } else {
            serde_json::from_value(c["tools"].clone()).unwrap()
        };
        let kwargs: JsonMap<String, JsonValue> =
            serde_json::from_value(c["kwargs"].clone()).unwrap_or_default();
        let agp = c["add_generation_prompt"].as_bool().unwrap_or(true);
        let flavor = match c["flavor"].as_str().unwrap() {
            "standard" => Flavor::Standard,
            "lite" => Flavor::Lite,
            f => panic!("unknown golden flavor {f:?}"),
        };
        (msgs, tools, kwargs, agp, flavor)
    }

    #[test]
    fn llama3_edge_case_parity_vs_hf_goldens() {
        let cases: Vec<JsonValue> = serde_json::from_str(GOLDENS).expect("valid goldens json");
        assert!(cases.len() >= 50, "expected the full Llama 3 edge-case set");
        for c in &cases {
            let name = c["name"].as_str().unwrap();
            if c["hf_error"].is_string() {
                continue; // Asserted by `llama3_inputs_the_template_refuses_are_refused_here_too`.
            }
            let hf: Vec<u32> = c["hf_ids"]
                .as_array()
                .unwrap_or_else(|| panic!("golden {name:?} has neither hf_ids nor hf_error"))
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let (msgs, tools, kwargs, agp, flavor) = golden_chat_inputs(c);
            let ours = llama3(flavor)
                .encode_messages(&msgs, tools.as_deref(), agp, Some(&kwargs))
                .unwrap_or_else(|e| panic!("Llama 3 edge case {name:?} failed to encode: {e}"));
            assert_eq!(
                ours, hf,
                "Llama 3 edge case {name:?} diverged from HF golden"
            );
        }
    }

    // The other half of parity: a request HF's template aborts on must not encode here
    // either. Rendering something plausible instead sends the model a prompt no
    // reference implementation would have produced.
    #[test]
    fn llama3_inputs_the_template_refuses_are_refused_here_too() {
        let cases: Vec<JsonValue> = serde_json::from_str(GOLDENS).expect("valid goldens json");
        let refused: Vec<&JsonValue> = cases.iter().filter(|c| c["hf_error"].is_string()).collect();
        assert!(
            refused.len() >= 5,
            "the HF-refused shapes are the point of the `_err_` goldens; found {}",
            refused.len()
        );
        for c in refused {
            let name = c["name"].as_str().unwrap();
            let hf_error = c["hf_error"].as_str().unwrap();
            let (msgs, tools, kwargs, agp, flavor) = golden_chat_inputs(c);
            let Err(err) =
                llama3(flavor).encode_messages(&msgs, tools.as_deref(), agp, Some(&kwargs))
            else {
                panic!("Llama 3 edge case {name:?} encoded, but HF refused it: {hf_error}")
            };
            assert_eq!(
                err,
                crate::EncoderError::InvalidRequest.to_code(),
                "Llama 3 edge case {name:?} failed with an unexpected code {err}"
            );
        }
    }

    fn llama3(flavor: Flavor) -> Llama3 {
        let template = crate::testing::vendored_template(
            &tokenizer_core::families::llama3::LLAMA3,
            flavor.label(),
        );
        Llama3::new(flavor, template, Config::default()).expect("the Llama 3 template compiles")
    }

    fn basic_chat() -> Vec<Message> {
        vec![
            Message::new("system", "You are a helpful assistant."),
            Message::new("user", "What is 2+2?"),
        ]
    }

    fn encode(flavor: Flavor, messages: &[Message], tools: Option<&[JsonValue]>) -> Vec<u32> {
        llama3(flavor)
            .encode_messages(messages, tools, true, None)
            .expect("encode succeeds")
    }

    #[test]
    fn flavor_detect_routes_by_version_token() {
        assert_eq!(
            Flavor::detect("meta-llama/Llama-3.1-8B-Instruct"),
            Flavor::Standard
        );
        assert_eq!(
            Flavor::detect("unsloth/Llama-3.3-70B-Instruct"),
            Flavor::Standard
        );
        assert_eq!(
            Flavor::detect("meta-llama/Llama-3.2-1B-Instruct"),
            Flavor::Lite
        );
        assert_eq!(
            Flavor::detect("meta-llama/Llama-3.2-3B-Instruct"),
            Flavor::Lite
        );
    }

    #[test]
    fn flavor_detect_ignores_a_version_suffix_outside_the_repo_name() {
        // A 3.1 checkpoint whose fine-tune suffix happens to spell "3.2" must still read
        // as Standard: a bare substring scan of the whole name would wrongly pick Lite here.
        assert_eq!(
            Flavor::detect("myorg/Llama-3.1-8B-Instruct-v3.2"),
            Flavor::Standard
        );
    }

    #[test]
    fn basic_chat_renders_llama_header_framing() {
        let tok = llama3_bpe();
        let ids = encode(Flavor::Standard, &basic_chat(), None);
        let text = tok.decode_with(&ids, false);
        assert!(text.starts_with("<|begin_of_text|><|start_header_id|>system<|end_header_id|>"));
        assert!(text.contains("What is 2+2?"));
        assert!(text.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
    }

    #[test]
    fn no_tools_omits_ipython_environment_header() {
        // `tools` absent must serialize as JSON null, not `[]` — an empty-but-present
        // array would incorrectly trip `tools is not none` and emit the ipython header.
        let tok = llama3_bpe();
        let ids = encode(Flavor::Standard, &basic_chat(), None);
        let text = tok.decode_with(&ids, false);
        assert!(!text.contains("Environment: ipython"));
    }

    #[test]
    fn tools_present_emits_ipython_environment_header_and_schema() {
        let tok = llama3_bpe();
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        })];
        let ids = encode(Flavor::Standard, &basic_chat(), Some(&tools));
        let text = tok.decode_with(&ids, false);
        assert!(text.contains("Environment: ipython"));
        assert!(text.contains("get_weather"));
    }

    #[test]
    fn assistant_tool_call_renders_json_call_and_eot() {
        let tok = llama3_bpe();
        let mut messages = basic_chat();
        messages.push(Message {
            role: "assistant".to_string(),
            content: Some(Content::Text(String::new())),
            tool_calls: Some(vec![ToolCallInput {
                id: Some("call_1".to_string()),
                kind: "function".to_string(),
                function: FunctionCallInput {
                    name: Some("get_weather".to_string()),
                    arguments: serde_json::json!({"city": "SF"}),
                },
            }]),
            ..Message::default()
        });
        let ids = encode(Flavor::Standard, &messages, None);
        let text = tok.decode_with(&ids, false);
        assert!(text.contains(r#"{"name": "get_weather", "parameters": {"city": "SF"}}"#));
        assert!(text.contains("<|eot_id|>"));
        assert!(
            !text.contains("<|python_tag|>"),
            "not a builtin tool, so no python_tag"
        );
    }

    #[test]
    fn tool_result_message_renders_ipython_role() {
        let tok = llama3_bpe();
        let mut messages = basic_chat();
        messages.push(Message {
            role: "tool".to_string(),
            content: Some(Content::Text("72F and sunny".to_string())),
            tool_call_id: Some("call_1".to_string()),
            ..Message::default()
        });
        let ids = encode(Flavor::Standard, &messages, None);
        let text = tok.decode_with(&ids, false);
        assert!(text.contains("<|start_header_id|>ipython<|end_header_id|>"));
        assert!(text.contains("72F and sunny"));
    }

    #[test]
    fn tool_result_without_content_renders_null_in_both_flavors() {
        // HF renders a null as `None` and `""` as `""`. This pins `null`, which this
        // path has always produced and a jinja2-accurate `iterable` test in the
        // reference environment would change to `none`.
        let tok = llama3_bpe();
        let mut messages = basic_chat();
        messages.push(Message {
            role: "tool".to_string(),
            content: None,
            ..Message::default()
        });
        for flavor in [Flavor::Standard, Flavor::Lite] {
            let text = tok.decode_with(&encode(flavor, &messages, None), false);
            assert!(
                text.contains("<|start_header_id|>ipython<|end_header_id|>\n\nnull<|eot_id|>"),
                "{flavor:?}: {text:?}"
            );
        }
    }

    #[test]
    fn lite_flavor_never_emits_python_tag_or_eom() {
        let tok = llama3_bpe();
        let mut messages = basic_chat();
        messages.push(Message {
            role: "assistant".to_string(),
            content: Some(Content::Text(String::new())),
            tool_calls: Some(vec![ToolCallInput {
                id: Some("call_1".to_string()),
                kind: "function".to_string(),
                function: FunctionCallInput {
                    name: Some("code_interpreter".to_string()),
                    arguments: serde_json::json!({"code": "1+1"}),
                },
            }]),
            ..Message::default()
        });
        let ids = encode(Flavor::Lite, &messages, None);
        let text = tok.decode_with(&ids, false);
        assert!(!text.contains("<|python_tag|>"));
        assert!(!text.contains("<|eom_id|>"));
        assert!(text.contains("<|eot_id|>"));
    }
}
