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
//! Hy4-preview and Hy4 VL, which [`TemplateEncoder`](crate::template::TemplateEncoder)
//! renders over [`HY4`](tokenizer_core::families::hy4::HY4) and
//! [`HY4_VL`](tokenizer_core::families::hy4::HY4_VL), which declare how their
//! templates render. MAX Serve
//! maps a request's reasoning kwargs itself, which the specs state as
//! [`KwargsTransform::Hy4Effort`].

use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizer_core::families::chat::KwargsTransform;
#[cfg(test)]
use tokenizer_core::families::hy4::{HY4, HY4_VL};

pub use crate::template::{FunctionCallInput, Message, ToolCallInput};
#[cfg(test)]
use crate::{cache::Config, template::TemplateEncoder};
#[cfg(test)]
use crate::{raw::RawPart, template::hy4_kwargs as max_kwargs};

/// Whether a request with `kwargs` renders reasoning on, as MAX Serve maps
/// them; `None` when it leaves the effort to the template's `high`.
#[must_use]
pub fn renders_reasoning(kwargs: Option<&JsonMap<String, JsonValue>>) -> Option<bool> {
    crate::template::renders_reasoning(KwargsTransform::Hy4Effort, kwargs)
}

#[cfg(test)]
mod tests {
    use tokenizer_core::{
        families::hy4::hy4,
        incremental::{IncrementalDecoder, StreamDecode},
    };

    use super::*;
    use crate::{
        ChatTokenizer,
        dispatch::{BuildMode, for_model},
        raw::{RawContent, RawMessage, RawToolCall},
    };

    /// HF transformers 5.17.0 over `tencent/Hy4-preview-FP8` rev 4215ec29, with MAX
    /// Serve's kwarg normalization and tool-argument decoding applied first.
    const GOLDENS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/hy4_edge_goldens.json"
    ));

    /// `gen_hy4_vl_edge_goldens.py`: HF transformers 5.23.0 over `tencent/Hy4-FP8` rev
    /// d063b585 with the same mapping and tools shaped as vLLM serves them, list content as
    /// parts.
    const VL_GOLDENS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/hy4_vl_edge_goldens.json"
    ));

    fn cases_in(goldens: &str, kind: &str) -> Vec<JsonValue> {
        let all: Vec<JsonValue> = serde_json::from_str(goldens).expect("valid goldens json");
        all.into_iter().filter(|c| c["kind"] == kind).collect()
    }

    fn cases(kind: &str) -> Vec<JsonValue> {
        cases_in(GOLDENS, kind)
    }

    fn name(case: &JsonValue) -> &str {
        case["name"].as_str().expect("a name")
    }

    fn hf_ids(case: &JsonValue) -> Vec<u32> {
        serde_json::from_value(case["hf_ids"].clone()).expect("hf_ids")
    }

    struct Request {
        messages: Vec<Message>,
        tools: Option<Vec<JsonValue>>,
        add_generation_prompt: bool,
        kwargs: JsonMap<String, JsonValue>,
    }

    fn request(case: &JsonValue) -> Request {
        Request {
            messages: serde_json::from_value(case["messages"].clone()).expect("messages"),
            tools: serde_json::from_value(case["tools"].clone()).expect("tools"),
            add_generation_prompt: case["add_generation_prompt"].as_bool().expect("a flag"),
            kwargs: serde_json::from_value(case["kwargs"].clone()).expect("kwargs"),
        }
    }

    fn encode(enc: &mut TemplateEncoder, req: &Request) -> Result<Vec<u32>, i32> {
        enc.encode_messages(
            &req.messages,
            req.tools.as_deref(),
            req.add_generation_prompt,
            Some(&req.kwargs),
        )
    }

    #[test]
    fn hy4_text_goldens_match_hf() {
        let texts = cases("text");
        for case in &texts {
            let text = case["text"].as_str().expect("text");
            assert_eq!(hy4().encode(text, None), hf_ids(case), "{}", name(case));
        }
        assert!(
            texts.len() >= 35,
            "expected the full text set, got {}",
            texts.len()
        );
    }

    /// Every chat case with the client's own kwargs, cached, uncached and repeated, so
    /// the prompt cache cannot serve one request's prompt to another.
    #[test]
    fn hy4_chat_goldens_match_hf_as_max_serve_renders_them() {
        let chats = cases("chat");
        let mut warm = crate::testing::template_encoder(&HY4, "hy4-preview", Config::default());
        let mut cold = crate::testing::template_encoder(
            &HY4,
            "hy4-preview",
            Config {
                enable_cache: false,
                ..Config::default()
            },
        );
        for case in &chats {
            let req = request(case);
            if case.get("hf_error").is_some() {
                assert!(
                    encode(&mut cold, &req).is_err(),
                    "{}: HF refuses it",
                    name(case)
                );
                continue;
            }
            let want = hf_ids(case);
            assert_eq!(encode(&mut cold, &req), Ok(want.clone()), "{}", name(case));
            assert_eq!(
                encode(&mut warm, &req),
                Ok(want.clone()),
                "{}: cached",
                name(case)
            );
            assert_eq!(
                encode(&mut warm, &req),
                Ok(want),
                "{}: cache hit",
                name(case)
            );
        }
        assert!(
            chats.len() >= 70,
            "expected the full chat set, got {}",
            chats.len()
        );
    }

    /// The golden's messages as the orchestrator borrows them: tool arguments still the
    /// client's JSON string, and a non-text part an image slot.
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

    /// Every chat case through the borrowed wire path the orchestrator calls, cold,
    /// cached and repeated; a case HF refuses is refused.
    fn check_wire_goldens(model: &str, family: &str, goldens: &str) {
        let build = |enable_cache| {
            let cfg = Config {
                enable_cache,
                ..Config::default()
            };
            for_model(model, cfg, BuildMode::RequireOptimized).expect("the fast path builds")
        };
        let (mut cold, mut warm) = (build(false), build(true));
        assert_eq!(warm.family_name(), family);
        for case in cases_in(goldens, "chat") {
            let tools: Option<Vec<JsonValue>> =
                serde_json::from_value(case["tools"].clone()).expect("tools");
            let kwargs: JsonMap<String, JsonValue> =
                serde_json::from_value(case["kwargs"].clone()).expect("kwargs");
            let raw = wire_messages(&case["messages"]);
            let generation = case["add_generation_prompt"].as_bool().expect("a flag");
            let encode = |tok: &mut crate::dispatch::FamilyTokenizer| {
                tok.encode_chat(&raw, tools.as_deref(), generation, Some(&kwargs))
                    .map(<[u32]>::to_vec)
            };
            if case.get("hf_error").is_some() {
                assert!(encode(&mut cold).is_err(), "{}: HF refuses it", name(&case));
                continue;
            }
            let want = Ok(hf_ids(&case));
            assert_eq!(encode(&mut cold), want, "{}", name(&case));
            assert_eq!(encode(&mut warm), want, "{}: cached", name(&case));
            assert_eq!(encode(&mut warm), want, "{}: cache hit", name(&case));
        }
    }

    #[test]
    fn hy4_chat_goldens_match_through_dispatch() {
        check_wire_goldens("tencent/Hy4-preview-FP8", "hy4", GOLDENS);
    }

    /// Image parts render as the template writes parts, so image and list-content chats
    /// match too.
    #[test]
    fn hy4_vl_chat_goldens_match_through_dispatch() {
        let chats = cases_in(VL_GOLDENS, "chat");
        let images = chats
            .iter()
            .filter(|case| {
                case["hf_ids"]
                    .as_array()
                    .is_some_and(|ids| ids.contains(&120_120.into()))
            })
            .count();
        assert!(
            chats.len() >= 87 && images >= 11,
            "expected the full chat set, got {} ({images} with images)",
            chats.len()
        );
        check_wire_goldens("tencent/Hy4-FP8", "hy4-vl", VL_GOLDENS);
    }

    #[test]
    fn hy4_vl_text_goldens_match_hf() {
        let texts = cases_in(VL_GOLDENS, "text");
        for case in &texts {
            let text = case["text"].as_str().expect("text");
            assert_eq!(
                HY4_VL.load().encode(text, None),
                hf_ids(case),
                "{}",
                name(case)
            );
        }
        assert!(
            texts.len() >= 45,
            "expected the full text set, got {}",
            texts.len()
        );
    }

    /// Whole and streamed decode under `skip_special_tokens`, which keeps the
    /// `special: false` think and tool-call markers (and Hy4-preview's grounding ones).
    fn check_decode_goldens(model: &str, goldens: &str) {
        let tok = for_model(model, Config::default(), BuildMode::RequireOptimized)
            .expect("the fast path builds");
        for case in cases_in(goldens, "text")
            .iter()
            .chain(&cases_in(goldens, "chat"))
        {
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

    #[test]
    fn hy4_goldens_decode_as_hf_does() {
        check_decode_goldens("tencent/Hy4-preview", GOLDENS);
    }

    #[test]
    fn hy4_vl_goldens_decode_as_hf_does() {
        check_decode_goldens("tencent/Hy4-FP8", VL_GOLDENS);
    }

    /// A false toggle or a `none` effort turns reasoning off whatever else the
    /// request says, as the rendered prompt does.
    #[test]
    fn renders_reasoning_follows_the_rendered_effort() {
        for (kwargs, want) in [
            (serde_json::json!({}), None),
            (serde_json::json!({"enable_thinking": true}), None),
            (serde_json::json!({"reasoning_effort": "low"}), Some(true)),
            (
                serde_json::json!({"enable_thinking": true, "reasoning_effort": "none"}),
                Some(false),
            ),
            (
                serde_json::json!({"enable_thinking": true, "thinking": false}),
                Some(false),
            ),
        ] {
            assert_eq!(renders_reasoning(kwargs.as_object()), want, "{kwargs}");
        }
    }

    #[test]
    fn max_kwargs_is_max_serve_s_mapping() {
        let map = |kwargs: JsonValue| max_kwargs(kwargs.as_object());
        for (kwargs, want) in [
            (serde_json::json!({}), serde_json::json!({})),
            (serde_json::json!({"x": 1}), serde_json::json!({"x": 1})),
            (
                serde_json::json!({"reasoning_effort": "none"}),
                serde_json::json!({"reasoning_effort": "no_think"}),
            ),
            (
                serde_json::json!({"reasoning_effort": "low"}),
                serde_json::json!({"reasoning_effort": "high"}),
            ),
            (
                serde_json::json!({"reasoning_effort": null}),
                serde_json::json!({"reasoning_effort": null}),
            ),
            (
                serde_json::json!({"thinking": null, "reasoning_effort": "high"}),
                serde_json::json!({"reasoning_effort": "no_think"}),
            ),
            (
                serde_json::json!({"enable_thinking": true}),
                serde_json::json!({}),
            ),
            (
                serde_json::json!({"enable_thinking": false, "thinking": true}),
                serde_json::json!({"reasoning_effort": "no_think"}),
            ),
        ] {
            assert_eq!(JsonValue::Object(map(kwargs.clone())), want, "{kwargs}");
        }
    }
}
