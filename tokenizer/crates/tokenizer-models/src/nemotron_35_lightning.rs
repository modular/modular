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
//! Chat encoder for Nemotron-3.5-Lightning.
//!
//! Lightning's chat template is the same `Qwen3_5`-derived Jinja the
//! Nemotron-3-Nano family uses, with one extra wrinkle: the assistant
//! branch walks `loop.previtem` and `loop.nextitem` to keep a multi-turn
//! tool-call block under one `<|im_start|>user` frame. minijinja's
//! `loopcontrols` contrib provides those, so the renderer reuses the
//! shared [`crate::universal::reference_environment`] and adds only what
//! Lightning's template needs beyond it.
use minijinja::Environment;
use serde::Serialize;
use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizer_core::{
    DecodeResult, SegmentCache,
    nemotron_35_lightning::{NEMOTRON_35_LIGHTNING, nemotron_35_lightning},
    reasoning::ReasoningSpec,
};

pub use crate::chat_message::{FunctionCallInput, Message, ToolCallInput};
use crate::{
    EncoderError,
    cache::Config,
    engine::TextDecode,
    raw::RawMessage,
    whole_prompt::{RenderBuf, WholePromptEncoder, WholePromptFraming},
};
/// The template label [`tokenizer_core::families::nemotron_35_lightning::NEMOTRON_35_LIGHTNING`] ships.
pub(crate) const LABEL: &str = "nemotron-3.5-lightning";
fn build_env(template: &str) -> Result<Environment<'static>, String> {
    // The reference environment already enables `loopcontrols`, so
    // `loop.previtem` and `loop.nextitem` resolve in the assistant branch,
    // and `tojson` is the spaced Python serializer. No `strftime_now`:
    // Lightning's template never calls it.
    //
    // Lightning's template guards tools with `tools is iterable and tools |
    // length > 0`; jinja2's `iterable` test rejects `None`/`Undefined`, but
    // minijinja's default iterates both, so a request with no tools blows up
    // at `length`. The `iterable_test` filter below replicates jinja2's
    // semantics, mirroring what MiMo-V2 and Universal do.
    let mut env = crate::universal::reference_environment();
    env.add_test("iterable", is_iterable_test);
    // The template spells scalar and schema values with `| string` and `| trim`, which are
    // CPython's `str()`: `True`/`None`, `1e+16`, and `['a', 'b']` for a list.
    env.add_filter("string", crate::python::python_string_filter);
    env.add_filter("trim", crate::python::python_trim_filter);
    env.add_template_owned("chat", template.to_owned())
        .map_err(|error| format!("the Lightning chat template: {error}"))?;
    Ok(env)
}

/// jinja2's `iterable` test is whether `iter(value)` succeeds, which `None`
/// fails and jinja2's `Undefined` passes. minijinja's builtin iterates `none`
/// as empty, so the template's `tools is iterable and tools | length > 0`
/// reaches `length` on `none` and aborts every request that carries no tools.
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
pub struct Nemotron35LightningFraming {
    env: Environment<'static>,
    segments: SegmentCache,
    render_buf: RenderBuf,
    caching: bool,
}
impl WholePromptFraming for Nemotron35LightningFraming {
    fn reasoning(&self) -> Option<ReasoningSpec> {
        Some(NEMOTRON_35_LIGHTNING.reasoning_for(LABEL))
    }
    const FAMILY: &'static str = "nemotron-3.5-lightning";
    type Msg = Message;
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
            nemotron_35_lightning().encode_segments_cached(rendered, &mut self.segments, out);
        } else {
            out.extend_from_slice(&nemotron_35_lightning().encode(rendered, None));
        }
        Ok(())
    }
    fn decode_raw(&self, tokens: &[u32], skip_special_tokens: bool) -> Option<Vec<u8>> {
        nemotron_35_lightning().decode_raw(tokens, skip_special_tokens)
    }
    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        nemotron_35_lightning().decode_result(tokens, skip_special_tokens)
    }
}
/// Chat encoder for Nemotron-3.5-Lightning. Not thread-safe per instance;
/// callers pool.
pub type Nemotron35Lightning = WholePromptEncoder<Nemotron35LightningFraming>;
impl WholePromptEncoder<Nemotron35LightningFraming> {
    /// The encoder rendering `template`, the checkpoint's own.
    ///
    /// # Errors
    ///
    /// A template that does not compile.
    pub fn new(template: &str, config: Config) -> Result<Self, String> {
        Ok(WholePromptEncoder::from_framing(
            Nemotron35LightningFraming {
                env: build_env(template)?,
                segments: SegmentCache::new(nemotron_35_lightning()),
                render_buf: RenderBuf::new(),
                caching: config.enable_cache,
            },
            config,
        ))
    }
}

/// The encoder rendering the vendored template, for tests.
#[cfg(test)]
pub(crate) fn lightning(config: Config) -> Nemotron35Lightning {
    let template = crate::testing::vendored_template(&NEMOTRON_35_LIGHTNING, LABEL);
    Nemotron35Lightning::new(template, config).expect("the Lightning template compiles")
}

#[cfg(test)]
#[path = "nemotron_35_lightning_chat_tests.rs"]
mod chat_template_tests;

#[cfg(test)]
mod tests {
    use serde_json::Value as JsonValue;

    use super::*;
    use crate::{
        dispatch::{BuildMode, for_model},
        incremental::{IncrementalDecoder, StreamDecode},
    };

    /// Offline guard for the pre-tokenizer, the added tokens and the chat
    /// template's framing. Regenerated by
    /// `testdata/oracle/gen_nemotron_35_lightning_edge_goldens.py`.
    const GOLDENS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/nemotron_35_lightning_edge_goldens.json"
    ));

    fn hf_ids(case: &JsonValue) -> Vec<u32> {
        case["hf_ids"]
            .as_array()
            .expect("every Lightning golden carries hf_ids")
            .iter()
            .map(|v| u32::try_from(v.as_u64().expect("an id")).expect("a u32 id"))
            .collect()
    }

    /// The chat template wraps each role in `<|im_start|>{role}\\n ... <|im_end|>\\n`
    /// and the generation prompt closes with `<|im_start|>assistant\\n<think>\\n`.
    /// Every marker is a single id; we check the encoded output decodes back
    /// to text containing those exact markers, without pinning every id.
    #[test]
    fn the_chat_template_renders_a_simple_turn() {
        let mut enc = lightning(Config::default());
        let messages = [
            Message::new("system", "You are helpful."),
            Message::new("user", "Hi!"),
        ];
        let ids = enc
            .encode_messages(&messages, None, true, None)
            .expect("encode succeeds");
        let tok = tokenizer_core::nemotron_35_lightning::nemotron_35_lightning();
        let text = tok.decode_with(&ids, false);
        // Each marker is a single id, so the decoded string carries them
        // verbatim under `skip_special_tokens=false`.
        assert!(
            text.starts_with("<|im_start|>system\nYou are helpful.<|im_end|>"),
            "unexpected prompt head: {text:?}"
        );
        assert!(
            text.contains("<|im_start|>user\nHi!<|im_end|>"),
            "missing user turn: {text:?}"
        );
        assert!(
            text.ends_with("<|im_start|>assistant\n<think>\n"),
            "unexpected prompt tail: {text:?}"
        );
    }

    /// Every committed edge case (text and chat) round-trips through the
    /// Lightning fast path with the same ids HuggingFace's
    /// `tokenizers.encode` and `apply_chat_template` produce.
    #[test]
    fn lightning_edge_case_parity_vs_hf_goldens() {
        let cases: Vec<JsonValue> = serde_json::from_str(GOLDENS).expect("valid goldens json");
        let (mut texts, mut chats) = (0, 0);
        for case in &cases {
            let name = case["name"].as_str().expect("a name");
            let ours = match case["kind"].as_str() {
                Some("text") => {
                    texts += 1;
                    nemotron_35_lightning().encode(case["text"].as_str().expect("text"), None)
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
                    lightning(Config::default())
                        .encode_messages(&messages, tools.as_deref(), agp, Some(&kwargs))
                        .unwrap_or_else(|e| {
                            panic!("Lightning golden {name:?} failed to encode: {e}")
                        })
                        .to_vec()
                }
                other => panic!("golden {name:?} has unknown kind {other:?}"),
            };
            let want = hf_ids(case);
            if ours != want {
                let first_diff = ours.iter().zip(want.iter()).position(|(a, b)| a != b);
                panic!(
                    "Lightning golden {name:?} diverged from HF at index {:?}: ours={:?}, want={:?}",
                    first_diff,
                    &ours[..ours.len().min(want.len() + 5)],
                    &want[..want.len().min(ours.len() + 5)]
                );
            }
        }
        assert!(
            texts >= 30 && chats >= 20,
            "expected the full Lightning set, got {texts} text and {chats} chat"
        );
    }

    /// Whole and streamed decode under `skip_special_tokens=True`, which keeps
    /// exactly the six `special: false` markers the reasoning and tool-call
    /// parsers read.
    #[test]
    fn lightning_goldens_decode_as_hf_does() {
        let tok = for_model(
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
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

    /// The dispatcher routes Lightning repo names to this framing.
    #[test]
    fn the_framing_is_what_dispatch_routes_to() {
        let model = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16";
        assert_eq!(
            crate::dispatch::Family::detect(model),
            crate::dispatch::Family::Nemotron35Lightning
        );
        let nvfp4 = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4";
        assert_eq!(
            crate::dispatch::Family::detect(nvfp4),
            crate::dispatch::Family::Nemotron35Lightning
        );
    }
}
