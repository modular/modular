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

//! Keeps the grammar and parser aligned on reasoning-region exits.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintRequest, Constraints, InitialReasoningState, ParserSeed, PromptContext, PromptOrigin,
    ReasoningIntent, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, plan_constraints, spec_from_json,
    specs::QWEN3_5,
};
use formatspec_engine::{GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;

const STOP: TokenId = TokenId(0);
const BYTE_BASE: u32 = 1;

fn vocab() -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = vec![Vec::new()];
    encoded.extend((0u16..256).map(|byte| vec![byte as u8]));
    VocabInfo {
        encoded_vocab: encoded,
        vocab_size: VocabSize(257),
        eos_token_ids: vec![STOP],
        specials: Vec::new(),
    }
}

fn byte(b: u8) -> TokenId {
    TokenId(BYTE_BASE + u32::from(b))
}

const ONE_TOOL: &str = r#"[{"type":"function","function":{"name":"opt_tool",
    "parameters":{"type":"object","properties":{"a":{"type":"string"}}}}}]"#;

fn active_plan() -> Constraints {
    let spec = spec_from_json(QWEN3_5).expect("the shipped Qwen 3.5 spec is valid");
    plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: ONE_TOOL,
            tool_choice: ToolChoice::Required,
            response_schema: None,
            parallel_tool_calls: false,
            reasoning_intent: ReasoningIntent::On,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::Pretokenized,
            explicit_initial_state: Some(InitialReasoningState::Active),
        },
    )
    .expect("the front door plans this request")
}

fn session(constraints: &Constraints) -> MatcherSession {
    let payload = constraints
        .payload
        .as_ref()
        .expect("a tools request carries a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .expect("the fold's grammar is admitted")
}

fn admits(constraints: &Constraints, text: &str) -> Result<(), usize> {
    let mut session = session(constraints);
    for (step, &b) in text.as_bytes().iter().enumerate() {
        session.fill();
        if !session.mask().is_allowed(byte(b)) {
            return Err(step);
        }
        session.try_consume_tokens(&[byte(b)]);
    }
    Ok(())
}

fn events_with_seed(seed: &ParserSeed, text: &str) -> Vec<Event> {
    let spec = spec_from_json(QWEN3_5).expect("valid");
    let parser = parser_for(&spec, seed).expect("the shipped document builds a parser");
    let pieces: Vec<Piece> = text
        .chars()
        .map(|c| Piece::Text {
            text: c.to_string(),
        })
        .collect();
    run(parser, &pieces)
}

fn events_for(text: &str) -> Vec<Event> {
    events_with_seed(
        &ParserSeed::without_value_plans(
            formatspec::ReasoningMode::On,
            InitialReasoningState::Active,
            true,
        ),
        text,
    )
}

fn channel_text(events: &[Event], reasoning: bool) -> String {
    events
        .iter()
        .filter_map(|event| match (event, reasoning) {
            (Event::ReasoningDelta { text }, true) | (Event::ContentDelta { text }, false) => {
                Some(text.as_str())
            }
            _ => None,
        })
        .collect()
}

fn call_names(events: &[Event]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCallName { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect()
}

/// Structural literals visible to a Qwen turn.
const CANDIDATES: [&str; 11] = [
    "<tool_call>",
    "</tool_call>",
    "</think>",
    "<|im_end|>",
    "<function=f>",
    "</function>",
    "<parameter=a>",
    "</parameter>",
    "<think>",
    "<tool_response>",
    "<tools>",
];

const BEFORE: &str = "abc";
const AFTER: &str = "def";

#[test]
fn the_grammar_and_the_parser_end_the_reasoning_region_on_the_same_literals() {
    let constraints = active_plan();
    for literal in CANDIDATES {
        let stream = format!("{BEFORE}{literal}{AFTER}");
        let parser_leaves = !channel_text(&events_for(&stream), true).contains(AFTER);
        let grammar_refuses = admits(&constraints, &stream).is_err();
        assert_eq!(
            grammar_refuses, parser_leaves,
            "{literal:?}: the grammar and the parser disagree about the region's end"
        );
    }
}

#[test]
fn a_tool_less_schema_request_keeps_call_markers_inside_reasoning() {
    let spec = spec_from_json(QWEN3_5).expect("valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: "[]",
            tool_choice: ToolChoice::None,
            response_schema: Some(r#"{"type":"object","properties":{"a":{"type":"string"}}}"#),
            parallel_tool_calls: false,
            reasoning_intent: ReasoningIntent::On,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::Pretokenized,
            explicit_initial_state: Some(InitialReasoningState::Active),
        },
    )
    .expect("the front door plans a schema request");

    let stream = "thinking privately </tool_call> still thinking";
    assert!(
        channel_text(&events_with_seed(&constraints.seed, stream), true).contains("still thinking"),
        "a request with no tools has no call marker to leave reasoning on"
    );
    admits(&constraints, stream).expect("the grammar follows the same request-specific boundary");

    admits(&constraints, "weighing it up\n</think>\n\n{\"a\": \"x\"}")
        .expect("an honest schema answer still drives");
}

#[test]
fn a_tool_less_answer_preserves_a_literal_call_frame_as_content() {
    let constraints = plan_constraints(
        &spec_from_json(QWEN3_5).expect("valid"),
        &ConstraintRequest {
            tools_json: "[]",
            tool_choice: ToolChoice::None,
            response_schema: None,
            parallel_tool_calls: false,
            reasoning_intent: ReasoningIntent::On,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::Pretokenized,
            explicit_initial_state: Some(InitialReasoningState::Active),
        },
    )
    .expect("plain reasoning still plans");
    let marker = "<tool_call>\n<function=example>\n</function>\n</tool_call>";
    let stream = format!("thinking</think>\n\nliteral: {marker}");
    let events = events_with_seed(&constraints.seed, &stream);

    assert!(call_names(&events).is_empty());
    assert_eq!(channel_text(&events, false), format!("literal: {marker}"));
}

#[test]
fn reasoning_off_still_closes_an_already_open_region() {
    let seed = ParserSeed::without_value_plans(
        formatspec::ReasoningMode::Off,
        InitialReasoningState::Active,
        false,
    );
    let events = events_with_seed(&seed, "private</think>\n\nanswer");

    assert_eq!(channel_text(&events, true), "private");
    assert_eq!(channel_text(&events, false), "answer");
}

#[test]
fn a_partial_mention_of_a_forbidden_marker_is_still_writable() {
    let constraints = active_plan();
    admits(
        &constraints,
        "I would write <tool_cal but not the whole thing",
    )
    .expect("a prefix of a marker is ordinary reasoning text");

    let refused = admits(&constraints, "<tool_call>").expect_err("the whole marker is refused");
    assert_eq!(
        refused,
        "<tool_call".len(),
        "only the closing angle bracket is refused"
    );
}

#[test]
fn the_reasoning_open_stays_writable_inside_the_region() {
    admits(&active_plan(), "as if I had written <think> again")
        .expect("the reasoning open is not a region exit");
}

#[test]
fn a_call_spelled_inside_the_reasoning_block_is_refused_by_the_grammar() {
    let example = "<tool_call>\n<function=nope>\n<parameter=a>\nx\n</parameter>\n\
                   </function>\n</tool_call>";
    let stream = format!("Here is one for nope: {example} but that is wrong.\n</think>\n\n");

    let events = events_for(&stream);
    assert_eq!(
        call_names(&events),
        ["nope"],
        "the parser does read an undeclared call out of the reasoning block"
    );

    let refused = admits(&active_plan(), &stream).expect_err("the grammar must refuse it");
    assert_eq!(
        refused,
        "Here is one for nope: <tool_call".len(),
        "refused at the marker that would open the unconstrained call"
    );
}

#[test]
fn reasoning_after_a_region_exit_would_be_delivered_as_content() {
    let constraints = active_plan();
    for literal in ["</tool_call>", "<|im_end|>"] {
        let stream = format!("thinking privately {literal} still thinking");
        let events = events_for(&stream);
        assert!(
            channel_text(&events, false).contains("still thinking"),
            "{literal:?}: the parser routes the rest of the reasoning to content"
        );
        assert!(
            call_names(&events).is_empty(),
            "{literal:?}: no call is opened, so this is a leak and not a spurious call"
        );
        admits(&constraints, &stream)
            .expect_err("the grammar must refuse the literal that causes the leak");
    }
}

const ADAPTIVE_OPEN: TokenId = TokenId(300);
const ADAPTIVE_CLOSE: TokenId = TokenId(301);
const TWO_TOOLS: &str = r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"a":{"type":"string"}}}}},{"type":"function","function":{"name":"create_order","parameters":{"type":"object","properties":{"a":{"type":"string"}}}}}]"#;

fn adaptive_call(name: &str) -> String {
    format!(
        "<tool_call>\n<function={name}>\n<parameter=a>\nvalue\n</parameter>\n</function>\n</tool_call>"
    )
}

fn adaptive_delivery_plan(text_close: bool) -> (formatspec::FormatSpec, Constraints) {
    let mut document: serde_json::Value = serde_json::from_str(QWEN3_5).unwrap();
    document["reasoning"]["open"] = serde_json::json!({"id":300,"text":"<think>"});
    document["reasoning"]["close"] = if text_close {
        serde_json::json!({"text":"</think>"})
    } else {
        serde_json::json!({"id":301,"text":"</think>"})
    };
    if !text_close {
        document["reasoning"]["close_suffix"] = serde_json::json!("");
    }
    let spec = spec_from_json(&document.to_string()).expect("a mixed-delivery spec");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: TWO_TOOLS,
            tool_choice: ToolChoice::Named("get_weather".into()),
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Adaptive,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("adaptive named output plans");
    (spec, constraints)
}

fn adaptive_session(constraints: &Constraints, special: bool) -> MatcherSession {
    let mut vocabulary = vocab();
    vocabulary.encoded_vocab.resize(302, Vec::new());
    vocabulary.encoded_vocab[300] = b"<think>".to_vec();
    vocabulary.encoded_vocab[301] = b"</think>".to_vec();
    vocabulary.vocab_size = VocabSize(302);
    if special {
        vocabulary.specials = vec![
            (ADAPTIVE_OPEN, b"<think>".to_vec()),
            (ADAPTIVE_CLOSE, b"</think>".to_vec()),
        ];
    }
    let backend = XgrammarBackend::try_new(&vocabulary).expect("mixed vocabulary");
    GrammarRuntime::new(Arc::new(backend))
        .admit(constraints.payload.as_ref().unwrap())
        .expect("mixed grammar")
}

fn adaptive_drive(session: &mut MatcherSession, tokens: &[TokenId]) -> bool {
    for &token in tokens {
        session.fill();
        if !session.mask().is_allowed(token) {
            return false;
        }
        assert_eq!(session.try_consume_tokens(&[token]), 1);
    }
    true
}

#[test]
fn token_reasoning_rejects_text_tool_exits_and_keeps_named_inventory() {
    let (spec, constraints) = adaptive_delivery_plan(false);
    for special in [false, true] {
        let mut matcher = adaptive_session(&constraints, special);
        assert!(adaptive_drive(&mut matcher, &[ADAPTIVE_OPEN]));
        assert!(adaptive_drive(
            &mut matcher,
            &b"private".iter().copied().map(byte).collect::<Vec<_>>()
        ));
        let forbidden = adaptive_call("create_order");
        assert!(
            !adaptive_drive(
                &mut matcher,
                &forbidden.bytes().map(byte).collect::<Vec<_>>()
            ),
            "full call exit must be masked"
        );
        let mut valid = adaptive_session(&constraints, special);
        assert!(adaptive_drive(&mut valid, &[ADAPTIVE_OPEN, ADAPTIVE_CLOSE]));
        assert!(adaptive_drive(
            &mut valid,
            &adaptive_call("get_weather")
                .bytes()
                .map(byte)
                .collect::<Vec<_>>()
        ));
        valid.fill();
        assert!(valid.mask().is_allowed(STOP));
    }
    // A text call really exits token-delivered reasoning in the parser. The
    // grammar must reject that escape before an unselected call can be emitted.
    let escaped = run(
        parser_for(&spec, &constraints.seed).unwrap(),
        &[
            Piece::Special { id: ADAPTIVE_OPEN },
            Piece::Text {
                text: adaptive_call("create_order"),
            },
            Piece::Special { id: ADAPTIVE_CLOSE },
            Piece::Text {
                text: adaptive_call("get_weather"),
            },
        ],
    );
    assert_eq!(call_names(&escaped), ["create_order", "get_weather"]);
    // The parser inventory remains complete; it recognizes either offered name
    // even though the named-output grammar only admits get_weather.
    for name in ["get_weather", "create_order"] {
        let parser = parser_for(&spec, &constraints.seed).unwrap();
        let events = run(
            parser,
            &[Piece::Text {
                text: adaptive_call(name),
            }],
        );
        assert_eq!(call_names(&events), [name]);
    }
}

#[test]
fn token_open_text_close_requires_id_and_routes_split_reasoning() {
    let (spec, constraints) = adaptive_delivery_plan(true);
    for special in [false, true] {
        let mut spelled = adaptive_session(&constraints, special);
        assert!(!adaptive_drive(
            &mut spelled,
            &b"<think>".iter().copied().map(byte).collect::<Vec<_>>()
        ));
        for thought in ["", "private"] {
            let mut valid = adaptive_session(&constraints, special);
            assert!(adaptive_drive(&mut valid, &[ADAPTIVE_OPEN]));
            let tail = format!("{thought}</think>\n\n{}", adaptive_call("get_weather"));
            assert!(adaptive_drive(
                &mut valid,
                &tail.bytes().map(byte).collect::<Vec<_>>()
            ));
            valid.fill();
            assert!(valid.mask().is_allowed(STOP));
        }
    }
    for thought in ["", "private"] {
        let mut pieces = vec![Piece::Special { id: ADAPTIVE_OPEN }];
        pieces.extend(
            format!("{thought}</think>\n\n{}", adaptive_call("get_weather"))
                .chars()
                .map(|c| Piece::Text {
                    text: c.to_string(),
                }),
        );
        let events = run(parser_for(&spec, &constraints.seed).unwrap(), &pieces);
        assert_eq!(channel_text(&events, true), thought);
        assert_eq!(channel_text(&events, false), "");
        assert_eq!(call_names(&events), ["get_weather"]);
    }
}
