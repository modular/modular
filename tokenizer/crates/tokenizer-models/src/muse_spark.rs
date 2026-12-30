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
//! Chat encoder for Muse Spark: the checkpoint's own template, rendered as Universal
//! renders it and encoded on the compiled Muse Spark vocabulary.
//!
//! The request reaches the template as it does on Universal: the same messages (list
//! content as parts, an image as an image part), the client's tools and kwargs as sent,
//! and `reasoning_effort` left to the template, which raises on a word it does not know.

use minijinja::Environment;
use serde::Serialize;
use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizer_core::{
    DecodeResult, SegmentCache, families::muse_spark::muse_spark, reasoning::ReasoningSpec,
};

use crate::{
    EncoderError,
    cache::Config,
    engine::TextDecode,
    raw::RawMessage,
    universal::Message,
    whole_prompt::{RenderBuf, WholePromptEncoder, WholePromptFraming},
};

pub(crate) const LABEL: &str = "muse-spark";
/// The checkpoint's `bos_token` and `eos_token`; the template prints the first.
const BOS: &str = "<|begin_of_text|>";
const EOS: &str = "<|end_of_text|>";

/// `kwargs` is flattened first so the explicit fields below win duplicate keys.
#[derive(Serialize)]
struct RenderCtx<'a> {
    #[serde(flatten, serialize_with = "crate::template_json::map")]
    kwargs: &'a JsonMap<String, JsonValue>,
    messages: &'a [Message],
    #[serde(serialize_with = "crate::template_json::opt_slice")]
    tools: Option<&'a [JsonValue]>,
    add_generation_prompt: bool,
    bos_token: &'a str,
    eos_token: &'a str,
}

pub struct MuseSparkFraming {
    env: Environment<'static>,
    segments: SegmentCache,
    render_buf: RenderBuf,
    caching: bool,
}

impl WholePromptFraming for MuseSparkFraming {
    /// None: the template's own `reasoning_effort` check refuses what it does not take.
    fn reasoning(&self) -> Option<ReasoningSpec> {
        None
    }

    const FAMILY: &'static str = "muse-spark";
    type Msg = Message;

    /// The template writes `<|patch|>` only for an image part.
    fn renders_parts(&self) -> bool {
        true
    }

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
        let empty_kwargs = JsonMap::new();
        let ctx = RenderCtx {
            kwargs: kwargs.unwrap_or(&empty_kwargs),
            messages,
            // transformers passes `tools=None` for a request without tools.
            tools: tools.filter(|t| !t.is_empty()),
            add_generation_prompt,
            bos_token: BOS,
            eos_token: EOS,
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
            muse_spark().encode_segments_cached(rendered, &mut self.segments, out);
        } else {
            out.extend_from_slice(&muse_spark().encode(rendered, None));
        }
        Ok(())
    }

    fn decode_raw(&self, tokens: &[u32], skip_special_tokens: bool) -> Option<Vec<u8>> {
        muse_spark().decode_raw(tokens, skip_special_tokens)
    }

    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        muse_spark().decode_result(tokens, skip_special_tokens)
    }
}

/// Chat encoder for Muse Spark. Not thread-safe per instance; callers pool.
pub type MuseSpark = WholePromptEncoder<MuseSparkFraming>;

impl WholePromptEncoder<MuseSparkFraming> {
    /// The encoder rendering `template`, the checkpoint's own.
    ///
    /// # Errors
    ///
    /// A template that does not compile.
    pub fn new(template: &str, config: Config) -> Result<Self, String> {
        // `strftime_now` for a request without `current_date`, as transformers registers it.
        let mut env = crate::universal::universal_environment();
        env.add_template_owned("chat", crate::universal::unwrap_generation_blocks(template))
            .map_err(|error| format!("the Muse Spark chat template: {error}"))?;
        Ok(WholePromptEncoder::from_framing(
            MuseSparkFraming {
                env,
                segments: SegmentCache::new(muse_spark()),
                render_buf: RenderBuf::new(),
                caching: config.enable_cache,
            },
            config,
        ))
    }
}

#[cfg(test)]
mod tests {
    use tokenizer_core::incremental::{IncrementalDecoder, StreamDecode};

    use super::*;
    use crate::{
        ChatTokenizer,
        dispatch::{BuildMode, FamilyTokenizer, for_model},
        raw::{RawContent, RawPart, RawToolCall},
    };

    const MODEL: &str = "meta-models/Muse-Spark-Open-816B-A42B-NVFP4";

    fn muse_spark_encoder() -> MuseSpark {
        let template = crate::testing::vendored_template(
            &tokenizer_core::families::muse_spark::MUSE_SPARK,
            LABEL,
        );
        MuseSpark::new(template, Config::default()).expect("the Muse Spark template compiles")
    }

    /// `gen_muse_spark_edge_goldens.py`: HF transformers 5.21.0 over the checkpoint at rev
    /// 4239e4db, with tool-call arguments decoded and list content as parts.
    const GOLDENS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/muse_spark_edge_goldens.json"
    ));

    /// The prompts Universal's render test pins, as transformers renders them.
    const RENDERS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/muse_spark_chat_renders.json"
    ));

    fn cases(kind: &str) -> Vec<JsonValue> {
        let all: Vec<JsonValue> = serde_json::from_str(GOLDENS).expect("valid goldens json");
        all.into_iter().filter(|c| c["kind"] == kind).collect()
    }

    fn name(case: &JsonValue) -> &str {
        case["name"].as_str().expect("a name")
    }

    fn hf_ids(case: &JsonValue) -> Vec<u32> {
        serde_json::from_value(case["hf_ids"].clone()).expect("hf_ids")
    }

    fn build(enable_cache: bool) -> FamilyTokenizer {
        let cfg = Config {
            enable_cache,
            ..Config::default()
        };
        for_model(MODEL, cfg, BuildMode::RequireOptimized).expect("the fast path builds")
    }

    /// The golden's messages as the orchestrator borrows them: tool arguments the
    /// client's JSON string, and list content as text and image parts.
    fn wire_messages(messages: &JsonValue) -> Vec<RawMessage<'_>> {
        fn text<'a>(v: &'a JsonValue, key: &str) -> Option<&'a str> {
            v.get(key).and_then(JsonValue::as_str)
        }
        fn content(m: &JsonValue) -> Option<RawContent<'_>> {
            let Some(parts) = m["content"].as_array() else {
                return text(m, "content").map(RawContent::Text);
            };
            Some(RawContent::Parts(
                parts
                    .iter()
                    .map(|part| text(part, "text").map_or(RawPart::Image, RawPart::Text))
                    .collect(),
            ))
        }
        messages
            .as_array()
            .expect("messages")
            .iter()
            .map(|m| RawMessage {
                role: text(m, "role").expect("a role"),
                content: content(m),
                name: text(m, "name"),
                reasoning_content: text(m, "reasoning_content"),
                tool_call_id: text(m, "tool_call_id"),
                tool_calls: m
                    .get("tool_calls")
                    .and_then(JsonValue::as_array)
                    .into_iter()
                    .flatten()
                    .map(|tc| RawToolCall {
                        id: text(tc, "id"),
                        name: text(&tc["function"], "name"),
                        args: text(&tc["function"], "arguments"),
                    })
                    .collect(),
            })
            .collect()
    }

    #[test]
    fn muse_spark_text_goldens_match_hf() {
        let texts = cases("text");
        for case in &texts {
            let text = case["text"].as_str().expect("text");
            assert_eq!(
                muse_spark().encode(text, None),
                hf_ids(case),
                "{}",
                name(case)
            );
        }
        assert!(
            texts.len() >= 41,
            "expected the full text set, got {}",
            texts.len()
        );
    }

    /// Every chat case through the borrowed wire path the orchestrator calls, cold,
    /// cached and repeated; a case HF refuses is refused.
    #[test]
    fn muse_spark_chat_goldens_match_hf_through_dispatch() {
        let (mut cold, mut warm) = (build(false), build(true));
        assert_eq!(warm.family_name(), "muse-spark");
        let chats = cases("chat");
        for case in &chats {
            let tools: Option<Vec<JsonValue>> =
                serde_json::from_value(case["tools"].clone()).expect("tools");
            let kwargs: JsonMap<String, JsonValue> =
                serde_json::from_value(case["kwargs"].clone()).expect("kwargs");
            let raw = wire_messages(&case["messages"]);
            let generation = case["add_generation_prompt"].as_bool().expect("a flag");
            let encode = |tok: &mut FamilyTokenizer| {
                tok.encode_chat(&raw, tools.as_deref(), generation, Some(&kwargs))
                    .map(<[u32]>::to_vec)
            };
            if case.get("hf_error").is_some() {
                assert!(encode(&mut cold).is_err(), "{}: HF refuses it", name(case));
                continue;
            }
            let want = Ok(hf_ids(case));
            assert_eq!(encode(&mut cold), want, "{}", name(case));
            assert_eq!(encode(&mut warm), want, "{}: cached", name(case));
            assert_eq!(encode(&mut warm), want, "{}: cache hit", name(case));
        }
        let images = chats
            .iter()
            .filter(|c| {
                c["hf_ids"]
                    .as_array()
                    .is_some_and(|ids| ids.contains(&200_092.into()))
            })
            .count();
        let refused = chats.iter().filter(|c| c.get("hf_error").is_some()).count();
        assert!(
            chats.len() >= 77 && images >= 10 && refused >= 8,
            "expected the full chat set, got {} ({images} with images, {refused} refused)",
            chats.len()
        );
    }

    /// Whole and streamed decode under `skip_special_tokens`, which drops every added token.
    #[test]
    fn muse_spark_goldens_decode_as_hf_does() {
        let tok = build(true);
        for case in cases("text").iter().chain(&cases("chat")) {
            let Some(want) = case["hf_decode_skip"].as_str() else {
                continue;
            };
            let ids = hf_ids(case);
            assert_eq!(
                tok.decode_result(&ids, true).into_string(),
                want,
                "{} whole",
                name(case)
            );
            let mut dec = IncrementalDecoder::new(&[], true);
            let mut streamed = String::new();
            for &id in &ids {
                streamed.push_str(&dec.step(&tok, id));
            }
            streamed.push_str(&dec.finish(&tok));
            assert_eq!(streamed, want, "{} streamed", name(case));
        }
    }

    /// The prompts Universal renders for this checkpoint render here too.
    #[test]
    fn universal_s_muse_spark_renders_render_the_same() {
        #[derive(serde::Deserialize)]
        struct RenderCase {
            name: String,
            messages: Vec<Message>,
            tools: Option<Vec<JsonValue>>,
            kwargs: JsonMap<String, JsonValue>,
            rendered: String,
        }
        let cases: Vec<RenderCase> = serde_json::from_str(RENDERS).expect("goldens");
        let mut enc = muse_spark_encoder();
        for case in &cases {
            let ids = enc
                .encode_messages(
                    &case.messages,
                    case.tools.as_deref(),
                    true,
                    Some(&case.kwargs),
                )
                .expect("encodes");
            assert_eq!(
                enc.decode_result(&ids, false).into_string(),
                case.rendered,
                "{}",
                case.name
            );
            assert_eq!(
                ids,
                muse_spark().encode(&case.rendered, None),
                "{}",
                case.name
            );
        }
        assert_eq!(cases.len(), 5);
    }
}
