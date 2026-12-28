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
//! Checks that a reasoning request reaches the tokens, not just the contract.
//!
//! `reasoning_specs` proves each declaration matches its template. This proves
//! the encoder consults the declaration at all: the wiring, not the data.
//!
//! Only the tokenizer half. The effort is placed in `chat_template_kwargs`
//! here, whereas an OpenAI client sends it top level and the orchestrator still
//! has to forward it.

use std::collections::BTreeMap;

use serde_json::json;

use crate::{
    ChatTokenizer,
    cache::Config,
    dispatch::{BuildMode, for_model},
    raw::{RawContent, RawMessage},
};

fn tokens_for(effort: Option<&str>) -> Vec<u32> {
    let mut tok = for_model(
        "RadixArk/Qwen3.8-27B-NVFP4",
        Config::default(),
        BuildMode::Auto,
    )
    .expect("qwen 3.8 dispatches to its fast path");
    let mut kwargs = serde_json::Map::new();
    if let Some(effort) = effort {
        kwargs.insert("reasoning_effort".to_owned(), json!(effort));
    }
    let raw = [RawMessage {
        role: "user",
        content: Some(RawContent::Text("hi")),
        name: None,
        reasoning_content: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }];
    tok.encode_chat(&raw, None, true, Some(&kwargs))
        .expect("encode succeeds")
        .to_vec()
}

/// Distinct efforts must produce distinct token sequences on Qwen 3.8, and
/// `none` must stop the model thinking.
#[test]
fn distinct_efforts_render_distinct_prompts() {
    let mut by_tokens: BTreeMap<Vec<u32>, Vec<&str>> = BTreeMap::new();
    for effort in [
        None,
        Some("low"),
        Some("medium"),
        Some("high"),
        Some("none"),
    ] {
        by_tokens
            .entry(tokens_for(effort))
            .or_default()
            .push(effort.unwrap_or("unset"));
    }
    // `high` still shares with `unset` by declaration: both are `xhigh`.
    assert_eq!(
        by_tokens.len(),
        4,
        "expected low / medium / (high == unset) / none, got {:?}",
        by_tokens.values().collect::<Vec<_>>()
    );
}

/// K3 is framed in Rust, not Jinja, and its ladder is `low | high | max`, so
/// the client's six levels collapse onto three prompts and `high`/`xhigh` land
/// on the default the reference already applies.
fn k3_tokens(kwargs: serde_json::Map<String, serde_json::Value>) -> Vec<u32> {
    let messages = [crate::kimi_k3::Message::new("user", "hi")];
    crate::kimi_k3::KimiK3::new()
        .encode_messages(&messages, None, true, Some(&kwargs))
        .expect("encode succeeds")
}

fn k3_effort(effort: &str) -> Vec<u32> {
    k3_tokens(
        [("reasoning_effort".to_owned(), json!(effort))]
            .into_iter()
            .collect(),
    )
}

#[test]
fn the_client_ladder_reaches_kimi_k3() {
    let unset = k3_tokens(serde_json::Map::new());
    let native_high = k3_tokens(
        [("thinking_effort".to_owned(), json!("high"))]
            .into_iter()
            .collect(),
    );
    assert_eq!(k3_effort("high"), native_high);
    assert_eq!(k3_effort("medium"), native_high);
    assert_eq!(
        k3_effort("xhigh"),
        unset,
        "xhigh selects the default max level"
    );
    assert_eq!(
        k3_effort("minimal"),
        k3_effort("low"),
        "K3 has no rung below low"
    );
    for pair in [("low", "high"), ("high", "xhigh")] {
        assert_ne!(
            k3_effort(pair.0),
            k3_effort(pair.1),
            "{} and {} must not render alike",
            pair.0,
            pair.1
        );
    }
}

/// `none` is an off switch, not a level, and K3 defaults to thinking on.
#[test]
fn none_turns_kimi_k3_thinking_off() {
    let off = k3_tokens(
        [("thinking".to_owned(), json!(false))]
            .into_iter()
            .collect(),
    );
    assert_eq!(
        k3_effort("none"),
        off,
        "none must render as the reference's thinking-off prompt"
    );
    assert_ne!(
        off,
        k3_tokens(serde_json::Map::new()),
        "K3 thinks by default"
    );
}

#[test]
fn an_explicit_thinking_effort_beats_a_translated_one() {
    let native: serde_json::Map<String, serde_json::Value> =
        [("thinking_effort".to_owned(), json!("low"))]
            .into_iter()
            .collect();
    let both: serde_json::Map<String, serde_json::Value> = [
        ("thinking_effort".to_owned(), json!("low")),
        ("reasoning_effort".to_owned(), json!("medium")),
    ]
    .into_iter()
    .collect();
    assert_eq!(k3_tokens(both), k3_tokens(native));
}

/// A level the renderer already applies must not cost a second cache entry.
///
/// Qwen thinks with no kwargs at all, so `high` resolves to the switch it
/// already has on. Writing that anyway rendered the same prompt under a
/// different key, which is the commonest pair in real traffic.
#[test]
fn a_redundant_level_shares_the_unset_entry() {
    let mut tok = crate::testing::template_encoder(
        &tokenizer_core::families::qwen35::QWEN35,
        "qwen3.8",
        Config::default(),
    );
    let raw = [RawMessage {
        role: "user",
        content: Some(RawContent::Text("hi")),
        name: None,
        reasoning_content: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }];
    let unset = tok.encode_chat(&raw, None, true, None).unwrap().to_vec();
    let mut kwargs = serde_json::Map::new();
    kwargs.insert("reasoning_effort".to_owned(), json!("high"));
    let high = tok
        .encode_chat(&raw, None, true, Some(&kwargs))
        .unwrap()
        .to_vec();
    assert_eq!(unset, high, "high is Qwen's own default");
    assert_eq!(tok.stats().cache_misses, 1, "one prompt, one entry");
}

/// The Kimi checkpoints served in production, K2.6 among them because it
/// ships K2.5's tokenizer and framing.
const KIMI_K25_LINE: [&str; 2] = ["nvidia/Kimi-K2.5-NVFP4", "moonshotai/Kimi-K2.6"];

fn kimi_tokens(model: &str, kwargs: &[(&str, serde_json::Value)]) -> Vec<u32> {
    let mut tok = for_model(model, Config::default(), BuildMode::Auto)
        .unwrap_or_else(|err| panic!("{model} dispatches: {err}"));
    let kwargs: serde_json::Map<String, serde_json::Value> = kwargs
        .iter()
        .map(|(key, value)| ((*key).to_owned(), value.clone()))
        .collect();
    let raw = [RawMessage {
        role: "user",
        content: Some(RawContent::Text("hi")),
        name: None,
        reasoning_content: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }];
    tok.encode_chat(&raw, None, true, Some(&kwargs))
        .expect("encode succeeds")
        .to_vec()
}

/// `none` must reach K2.5's switch: it thinks by default, and until its
/// contract was declared the client had no way to turn that off.
#[test]
fn none_turns_kimi_k25_thinking_off() {
    for model in KIMI_K25_LINE {
        let off = kimi_tokens(model, &[("thinking", json!(false))]);
        assert_eq!(
            kimi_tokens(model, &[("reasoning_effort", json!("none"))]),
            off,
            "{model}: none must render the reference's thinking-off prompt"
        );
        assert_ne!(off, kimi_tokens(model, &[]), "{model} thinks by default");
    }
}

/// K2.5 has a switch and no scale, so every level renders the default, which
/// is already thinking on.
#[test]
fn a_level_leaves_kimi_k25_thinking_on() {
    for model in KIMI_K25_LINE {
        let unset = kimi_tokens(model, &[]);
        for effort in ["minimal", "low", "medium", "high", "xhigh", "max"] {
            assert_eq!(
                kimi_tokens(model, &[("reasoning_effort", json!(effort))]),
                unset,
                "{model}: {effort}"
            );
        }
    }
}

/// An explicit `thinking` is the client answering the question outright, so
/// the effort field does not override it in either direction.
#[test]
fn an_explicit_thinking_kwarg_beats_the_effort_on_kimi_k25() {
    for model in KIMI_K25_LINE {
        assert_eq!(
            kimi_tokens(
                model,
                &[
                    ("thinking", json!(true)),
                    ("reasoning_effort", json!("none"))
                ]
            ),
            kimi_tokens(model, &[]),
            "{model}"
        );
        assert_eq!(
            kimi_tokens(
                model,
                &[
                    ("thinking", json!(false)),
                    ("reasoning_effort", json!("high"))
                ]
            ),
            kimi_tokens(model, &[("thinking", json!(false))]),
            "{model}"
        );
    }
}

/// The reference tests `thinking is false`, which holds for the boolean alone,
/// so the string and number spellings of false leave thinking on.
#[test]
fn kimi_k25_reads_thinking_as_its_template_does() {
    for model in KIMI_K25_LINE {
        let on = kimi_tokens(model, &[]);
        assert_ne!(
            kimi_tokens(model, &[("thinking", json!(false))]),
            on,
            "{model}"
        );
        for value in [
            json!("false"),
            json!("False"),
            json!("0"),
            json!(0),
            json!(0.0),
            json!(""),
            serde_json::Value::Null,
        ] {
            assert_eq!(
                kimi_tokens(model, &[("thinking", value.clone())]),
                on,
                "{model}: thinking={value}"
            );
        }
    }
}

/// Asserts `model` renders `messages` as `expected`, a reference prompt with its
/// special tokens spelled out, down to the ids that prompt encodes to.
fn assert_kimi_renders(
    model: &str,
    messages: &[RawMessage<'_>],
    kwargs: &[(&str, serde_json::Value)],
    expected: &str,
) {
    let mut tok = for_model(model, Config::default(), BuildMode::Auto)
        .unwrap_or_else(|err| panic!("{model} dispatches: {err}"));
    let kwargs_map: serde_json::Map<String, serde_json::Value> = kwargs
        .iter()
        .map(|(key, value)| ((*key).to_owned(), value.clone()))
        .collect();
    let ids = tok
        .encode_chat(messages, None, true, Some(&kwargs_map))
        .expect("encode succeeds")
        .to_vec();
    let vocab = tokenizer_core::kimi_k25();
    assert_eq!(
        vocab.decode_with(&ids, false),
        expected,
        "{model}: {kwargs:?}"
    );
    assert_eq!(ids, vocab.encode(expected, None), "{model}: {kwargs:?}");
}

fn turn<'a>(role: &'a str, content: &'a str, reasoning: Option<&'a str>) -> RawMessage<'a> {
    RawMessage {
        role,
        content: Some(RawContent::Text(content)),
        name: None,
        reasoning_content: reasoning,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }
}

/// K2.6's template keeps every turn's reasoning when `preserve_thinking` is
/// truthy; K2.5's has no such kwarg. The expected prompts are the reference
/// templates rendered by jinja2 (moonshotai/Kimi-K2.5@4d01dfe0,
/// moonshotai/Kimi-K2.6@7eb5002f).
#[test]
fn kimi_k26_preserve_thinking_keeps_the_history_reasoning() {
    let conversation = [
        turn("user", "hi", None),
        turn("assistant", "Hello!", Some("The user greets me.")),
        turn("user", "how are you", None),
    ];
    let expected = |history_reasoning: &str, thinking: bool| {
        format!(
            "<|im_user|>user<|im_middle|>hi<|im_end|><|im_assistant|>assistant<|im_middle|>\
             <think>{history_reasoning}</think>Hello!<|im_end|><|im_user|>user<|im_middle|>\
             how are you<|im_end|><|im_assistant|>assistant<|im_middle|><think>{}",
            if thinking { "" } else { "</think>" }
        )
    };
    let preserve_values = [
        None,
        Some(json!(false)),
        Some(json!(true)),
        Some(json!("false")),
        Some(json!(0)),
        Some(serde_json::Value::Null),
    ];
    for (model, reads_preserve) in [
        ("moonshotai/Kimi-K2.5", false),
        ("moonshotai/Kimi-K2.6", true),
    ] {
        for thinking in [None, Some(false)] {
            for preserve in &preserve_values {
                let mut kwargs = Vec::new();
                if let Some(thinking) = thinking {
                    kwargs.push(("thinking", json!(thinking)));
                }
                if let Some(preserve) = preserve {
                    kwargs.push(("preserve_thinking", preserve.clone()));
                }
                let keeps =
                    reads_preserve && preserve.as_ref().is_some_and(crate::python::python_truthy);
                assert_kimi_renders(
                    model,
                    &conversation,
                    &kwargs,
                    &expected(
                        if keeps { "The user greets me." } else { "" },
                        thinking.is_none(),
                    ),
                );
            }
        }
    }
}

/// With thinking off, K2.6 drops a live turn's reasoning only when
/// `preserve_thinking is false`, so an explicit `null` or `0` keeps it.
#[test]
fn kimi_k26_drops_live_reasoning_only_when_preserve_thinking_is_false() {
    let conversation = [
        turn("user", "weather?", None),
        RawMessage {
            role: "assistant",
            content: None,
            name: None,
            reasoning_content: Some("call the tool"),
            tool_call_id: None,
            tool_calls: vec![crate::raw::RawToolCall {
                id: Some("functions.get_weather:0"),
                name: Some("get_weather"),
                args: Some("{}"),
            }],
        },
        RawMessage {
            role: "tool",
            content: Some(RawContent::Text("sunny")),
            name: None,
            reasoning_content: None,
            tool_call_id: Some("functions.get_weather:0"),
            tool_calls: Vec::new(),
        },
    ];
    let expected = |reasoning: &str| {
        format!(
            "<|im_user|>user<|im_middle|>weather?<|im_end|><|im_assistant|>assistant\
             <|im_middle|><think>{reasoning}</think><|tool_calls_section_begin|>\
             <|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{{}}\
             <|tool_call_end|><|tool_calls_section_end|><|im_end|><|im_system|>tool\
             <|im_middle|>## Return of functions.get_weather:0\nsunny<|im_end|>\
             <|im_assistant|>assistant<|im_middle|><think></think>"
        )
    };
    for (preserve, kept) in [
        (None, false),
        (Some(json!(false)), false),
        (Some(json!(true)), true),
        (Some(serde_json::Value::Null), true),
        (Some(json!(0)), true),
    ] {
        let mut kwargs = vec![("thinking", json!(false))];
        if let Some(preserve) = &preserve {
            kwargs.push(("preserve_thinking", preserve.clone()));
        }
        assert_kimi_renders(
            "moonshotai/Kimi-K2.6",
            &conversation,
            &kwargs,
            &expected(if kept { "call the tool" } else { "" }),
        );
        // K2.5's template has no `preserve_thinking`.
        assert_kimi_renders(
            "moonshotai/Kimi-K2.5",
            &conversation,
            &kwargs,
            &expected(""),
        );
    }
}

/// K2.7 always reasons: its template reads no reasoning kwarg, so neither the
/// effort field nor K2.5's switch can change its prompt.
#[test]
fn kimi_k27_ignores_every_reasoning_control() {
    let model = "nvidia/Kimi-K2.7-Code-NVFP4";
    let unset = kimi_tokens(model, &[]);
    for kwargs in [
        [("reasoning_effort", json!("none"))],
        [("reasoning_effort", json!("low"))],
        [("thinking", json!(false))],
    ] {
        assert_eq!(kimi_tokens(model, &kwargs), unset, "{kwargs:?}");
    }
}

/// The DeepSeek checkpoints whose template reads `thinking`.
const DEEPSEEK_THINKING_SWITCH: [&str; 4] = [
    "deepseek-ai/DeepSeek-V3.1",
    "nvidia/DeepSeek-V3.1-NVFP4",
    "deepseek-ai/DeepSeek-V3.1-Terminus",
    "deepseek-ai/DeepSeek-V3.2-Exp",
];

/// DeepSeek checkpoints whose prompt no reasoning control can change: the R1
/// line reads none, and V3.2's thinking mode is not framed.
const DEEPSEEK_NO_SWITCH: [&str; 4] = [
    "deepseek-ai/DeepSeek-R1",
    "deepseek-ai/DeepSeek-R1-0528",
    "nvidia/DeepSeek-R1-0528-FP4-V2",
    "nvidia/DeepSeek-V3.2-NVFP4",
];

const USER_HI: RawMessage<'static> = RawMessage {
    role: "user",
    content: Some(RawContent::Text("hi")),
    name: None,
    reasoning_content: None,
    tool_call_id: None,
    tool_calls: Vec::new(),
};

fn deepseek_tokens(
    model: &str,
    messages: &[RawMessage<'_>],
    kwargs: &[(&str, serde_json::Value)],
) -> Vec<u32> {
    let mut tok = for_model(model, Config::default(), BuildMode::Auto)
        .unwrap_or_else(|err| panic!("{model} dispatches: {err}"));
    let kwargs: serde_json::Map<String, serde_json::Value> = kwargs
        .iter()
        .map(|(key, value)| ((*key).to_owned(), value.clone()))
        .collect();
    tok.encode_chat(messages, None, true, Some(&kwargs))
        .expect("encode succeeds")
        .to_vec()
}

fn deepseek_special(name: &str) -> u32 {
    *tokenizer_core::deepseek_32()
        .special_tokens()
        .and_then(|specials| specials.get(name))
        .unwrap_or_else(|| panic!("{name} is a DeepSeek special"))
}

/// Until V3.1's switch was declared, its generation prompt always closed the
/// reasoning block, so no request could make it think.
#[test]
fn a_level_turns_deepseek_v31_thinking_on() {
    let think = deepseek_special("<think>");
    let unthink = deepseek_special("</think>");
    for model in DEEPSEEK_THINKING_SWITCH {
        let unset = deepseek_tokens(model, &[USER_HI], &[]);
        let on = deepseek_tokens(model, &[USER_HI], &[("thinking", json!(true))]);
        assert_eq!(
            unset.last(),
            Some(&unthink),
            "{model} does not think by default"
        );
        assert_eq!(on.last(), Some(&think), "{model}");
        for effort in ["minimal", "low", "medium", "high", "xhigh", "max"] {
            assert_eq!(
                deepseek_tokens(model, &[USER_HI], &[("reasoning_effort", json!(effort))]),
                on,
                "{model}: {effort}"
            );
        }
        assert_eq!(
            deepseek_tokens(model, &[USER_HI], &[("reasoning_effort", json!("none"))]),
            unset,
            "{model}: none"
        );
    }
}

/// The reference tests `not thinking` with Jinja's truthiness and never looks
/// at `enable_thinking`, and an explicit `thinking` is not overridden by the
/// effort field in either direction.
#[test]
fn deepseek_v31_reads_thinking_as_its_template_does() {
    for model in DEEPSEEK_THINKING_SWITCH {
        let unset = deepseek_tokens(model, &[USER_HI], &[]);
        let on = deepseek_tokens(model, &[USER_HI], &[("thinking", json!(true))]);
        assert_ne!(on, unset, "{model}: thinking must reach the prompt");
        for (kwargs, want) in [
            (vec![("thinking", json!("false"))], &on),
            (vec![("thinking", serde_json::Value::Null)], &unset),
            (vec![("enable_thinking", json!(true))], &unset),
            (
                vec![
                    ("thinking", json!(true)),
                    ("reasoning_effort", json!("none")),
                ],
                &on,
            ),
            (
                vec![
                    ("thinking", json!(false)),
                    ("reasoning_effort", json!("high")),
                ],
                &unset,
            ),
        ] {
            assert_eq!(
                &deepseek_tokens(model, &[USER_HI], &kwargs),
                want,
                "{model}: {kwargs:?}"
            );
        }
    }
}

/// A conversation ending on a tool result gets no generation prompt, so there
/// is nothing for the switch to open.
#[test]
fn thinking_leaves_a_deepseek_tool_result_alone() {
    let conversation = [
        USER_HI,
        RawMessage {
            role: "assistant",
            content: None,
            name: None,
            reasoning_content: Some("Need the weather."),
            tool_call_id: None,
            tool_calls: vec![crate::raw::RawToolCall {
                id: Some("call_1"),
                name: Some("get_weather"),
                args: Some(r#"{"city": "SF"}"#),
            }],
        },
        RawMessage {
            role: "tool",
            content: Some(RawContent::Text("72F")),
            name: None,
            reasoning_content: None,
            tool_call_id: Some("call_1"),
            tool_calls: Vec::new(),
        },
    ];
    for model in DEEPSEEK_THINKING_SWITCH {
        assert_eq!(
            deepseek_tokens(model, &conversation, &[("reasoning_effort", json!("high"))]),
            deepseek_tokens(model, &conversation, &[]),
            "{model}"
        );
    }
}

/// R1 used to render as V3.1, closing the reasoning block R1's own template
/// opens. Each checkpoint now ends where its reference does.
#[test]
fn each_deepseek_r1_checkpoint_ends_on_its_own_generation_prompt() {
    let assistant = deepseek_special("<｜Assistant｜>");
    let think = deepseek_special("<think>");
    let unthink = deepseek_special("</think>");
    let newline = tokenizer_core::deepseek_32().encode_text_only("\n");

    let r1 = deepseek_tokens("deepseek-ai/DeepSeek-R1", &[USER_HI], &[]);
    assert_eq!(
        r1[r1.len() - 3..],
        [&[assistant, think][..], &newline].concat()
    );
    for model in [
        "deepseek-ai/DeepSeek-R1-0528",
        "nvidia/DeepSeek-R1-0528-FP4-V2",
    ] {
        let got = deepseek_tokens(model, &[USER_HI], &[]);
        assert_eq!(got.last(), Some(&assistant), "{model}");
        assert!(!got.contains(&unthink), "{model} must not close the block");
    }
}

/// The guard on the other side: the switch must not leak onto a checkpoint
/// whose reference has none, V3.2 included although it shares V3.2-Exp's
/// framing.
#[test]
fn no_reasoning_control_reaches_deepseek_r1_or_v32() {
    for model in DEEPSEEK_NO_SWITCH {
        let unset = deepseek_tokens(model, &[USER_HI], &[]);
        for kwargs in [
            ("reasoning_effort", json!("none")),
            ("reasoning_effort", json!("high")),
            ("thinking", json!(true)),
            ("thinking", json!(false)),
            ("enable_thinking", json!(true)),
        ] {
            assert_eq!(
                deepseek_tokens(model, &[USER_HI], std::slice::from_ref(&kwargs)),
                unset,
                "{model}: {kwargs:?}"
            );
        }
    }
}
