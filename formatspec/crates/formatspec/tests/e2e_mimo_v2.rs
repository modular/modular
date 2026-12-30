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

//! Drive the MiMo-V2 document's grammar with the chat template's own bytes, and
//! with the token stream the checkpoint's tokenizer cuts them into.

#![cfg(feature = "xgrammar-e2e")]

use std::{collections::BTreeMap, sync::Arc};

use formatspec::{
    ConstraintRequest, Constraints, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, spec_from_json,
    specs::MIMO_V2,
    testing::plan_holding_schemas,
};
use formatspec_engine::{GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::Value;

const ORACLE: &str = include_str!("../testdata/mimo_v2_parse_oracle.json");

/// Id 0 is the stop, ids 1..=256 are one byte each, and every multi-byte piece
/// the checkpoint's tokenizer produced for a recorded generation follows.
const STOP: TokenId = TokenId(0);
const BYTE_BASE: u32 = 1;

struct Vocab {
    info: VocabInfo,
    pieces: BTreeMap<String, TokenId>,
}

fn vocab() -> Vocab {
    let oracle: Value = serde_json::from_str(ORACLE).expect("the oracle fixture is JSON");
    let mut encoded: Vec<Vec<u8>> = vec![Vec::new()];
    encoded.extend((0u16..256).map(|byte| vec![byte as u8]));
    let mut pieces = BTreeMap::new();
    for case in oracle["cases"].as_array().expect("cases") {
        for piece in case["pieces"].as_array().expect("pieces") {
            let piece = piece.as_str().expect("piece");
            if piece.len() > 1 && !pieces.contains_key(piece) {
                let id = TokenId(u32::try_from(encoded.len()).expect("a small fixture"));
                pieces.insert(piece.to_string(), id);
                encoded.push(piece.as_bytes().to_vec());
            }
        }
    }
    Vocab {
        info: VocabInfo {
            vocab_size: VocabSize(u32::try_from(encoded.len()).expect("a small fixture")),
            encoded_vocab: encoded,
            eos_token_ids: vec![STOP],
            specials: Vec::new(),
        },
        pieces,
    }
}

fn byte(b: u8) -> TokenId {
    TokenId(BYTE_BASE + u32::from(b))
}

fn bytes_of(text: &str) -> Vec<TokenId> {
    text.bytes().map(byte).collect()
}

const WEATHER: &str = r#"[{"type":"function","function":{"name":"get_weather",
    "parameters":{"type":"object","properties":{"city":{"type":"string"}},
    "required":["city"]}}}]"#;

const TWO_TOOLS: &str = r#"[
    {"type":"function","function":{"name":"get_weather",
     "parameters":{"type":"object","properties":{"city":{"type":"string"}},
     "required":["city"]}}},
    {"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}
]"#;

const SEARCH: &str = r#"[{"type":"function","function":{"name":"search",
    "parameters":{"type":"object","properties":{"query":{"type":"string"},
    "limit":{"type":"integer"},"filters":{"type":"object"},"exact":{"type":"boolean"}},
    "required":["query"]}}}]"#;

const ANSWER_SCHEMA: &str =
    r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}"#;

/// The template's rendering of `get_weather(city="Paris")`.
const ONE_CALL: &str =
    "<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>";

/// Plans as the orchestrator does: a certified template, and no state beyond
/// what the document itself implies.
fn plan_with(
    tools: &str,
    tool_choice: ToolChoice,
    response_schema: Option<&str>,
    intent: ReasoningIntent,
    parallel: bool,
) -> Constraints {
    let spec = spec_from_json(MIMO_V2).expect("the shipped MiMo-V2 spec is valid");
    plan_holding_schemas(
        &spec,
        &ConstraintRequest {
            tools_json: tools,
            tool_choice,
            response_schema,
            parallel_tool_calls: parallel,
            reasoning_intent: intent,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request")
}

fn plan(tools: &str, tool_choice: ToolChoice, intent: ReasoningIntent) -> Constraints {
    plan_with(tools, tool_choice, None, intent, true)
}

fn session_over(constraints: &Constraints, vocab: &VocabInfo) -> MatcherSession {
    let payload = constraints
        .payload
        .as_ref()
        .expect("a constrained request carries a grammar");
    let backend = XgrammarBackend::try_new(vocab).expect("the vocab builds a backend");
    GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .expect("the fold's grammar is admitted")
}

fn session(constraints: &Constraints) -> MatcherSession {
    session_over(constraints, &vocab().info)
}

/// Feeds `tokens`, requiring each in turn, so a failure names the token that
/// diverged rather than a dead grammar further along.
fn drive_tokens(session: &mut MatcherSession, tokens: &[TokenId], what: &str) {
    for (step, &token) in tokens.iter().enumerate() {
        session.fill();
        assert!(
            session.error().is_none(),
            "{what} step {step}: {:?}",
            session.error()
        );
        assert!(
            session.mask().is_allowed(token),
            "{what} step {step}: the grammar forbids token {token}"
        );
        assert_eq!(
            session.try_consume_tokens(&[token]),
            1,
            "{what} step {step}"
        );
    }
}

fn drive(constraints: &Constraints, text: &str) -> MatcherSession {
    let mut session = session(constraints);
    drive_tokens(&mut session, &bytes_of(text), text);
    session
}

fn admits(constraints: &Constraints, text: &str) -> bool {
    let mut session = session(constraints);
    for &token in &bytes_of(text) {
        session.fill();
        if !session.mask().is_allowed(token) {
            return false;
        }
        session.try_consume_tokens(&[token]);
    }
    true
}

/// xgrammar admits the stop token exactly in an accepting state, so this asks
/// whether the turn may end here.
fn is_satisfied(session: &mut MatcherSession) -> bool {
    session.fill();
    session.mask().is_allowed(STOP)
}

fn allows(session: &mut MatcherSession, token: TokenId) -> bool {
    session.fill();
    session.mask().is_allowed(token)
}

#[test]
fn a_forced_call_drives_the_templates_own_bytes() {
    let mut session = drive(
        &plan(WEATHER, ToolChoice::Required, ReasoningIntent::Off),
        ONE_CALL,
    );
    assert!(is_satisfied(&mut session));
}

#[test]
fn a_forced_call_with_no_arguments_drives_the_templates_bytes() {
    let mut session = drive(
        &plan(TWO_TOOLS, ToolChoice::Required, ReasoningIntent::Off),
        "<tool_call><function=ping></function></tool_call>",
    );
    assert!(is_satisfied(&mut session));
}

#[test]
fn a_forced_call_refuses_an_unoffered_function_name() {
    let mut session = drive(
        &plan(WEATHER, ToolChoice::Required, ReasoningIntent::Off),
        "<tool_call><function=get_",
    );
    assert!(!allows(&mut session, byte(b't')));
}

#[test]
fn a_thinking_off_turn_constrains_a_forced_call_from_the_first_byte() {
    let mut session = session(&plan(WEATHER, ToolChoice::Required, ReasoningIntent::Off));
    assert!(allows(&mut session, byte(b'<')));
    assert!(
        !allows(&mut session, byte(b'w')),
        "no reasoning block to write"
    );
}

#[test]
fn an_auto_call_waits_through_prose_and_then_constrains_the_call() {
    let constraints = plan(WEATHER, ToolChoice::Auto, ReasoningIntent::Off);
    let mut session = drive(&constraints, &format!("Let me look that up.{ONE_CALL}"));
    assert!(is_satisfied(&mut session));
    assert!(
        !admits(
            &constraints,
            "<tool_call><function=get_weather><parameter=town>"
        ),
        "the call is constrained once it opens"
    );
}

#[test]
fn parallel_calls_join_with_nothing_between() {
    let second = "<tool_call><function=ping></function></tool_call>";
    for choice in [ToolChoice::Auto, ToolChoice::Required] {
        let mut session = drive(
            &plan(TWO_TOOLS, choice.clone(), ReasoningIntent::Off),
            &format!("{ONE_CALL}{second}"),
        );
        assert!(is_satisfied(&mut session), "{choice:?}");
    }
}

/// With thinking on the model writes its own `<think>`, so the block is the
/// model's to write or to skip, and `</think>` hands straight to the call.
#[test]
fn a_thinking_turn_may_write_its_own_block_before_a_forced_call() {
    for intent in [ReasoningIntent::Unspecified, ReasoningIntent::On] {
        let constraints = plan(WEATHER, ToolChoice::Required, intent);
        let mut written = drive(
            &constraints,
            &format!("<think>weighing it up</think>{ONE_CALL}"),
        );
        assert!(is_satisfied(&mut written), "{intent:?}");
        let mut skipped = drive(&constraints, ONE_CALL);
        assert!(is_satisfied(&mut skipped), "{intent:?}");
    }
}

#[test]
fn nothing_separates_the_block_from_a_forced_call() {
    let mut session = drive(
        &plan(WEATHER, ToolChoice::Required, ReasoningIntent::Unspecified),
        "<think>weighing it up</think>",
    );
    assert!(allows(&mut session, byte(b'<')));
    assert!(
        !allows(&mut session, byte(b'\n')),
        "the template writes nothing after `</think>`"
    );
}

#[test]
fn an_open_block_cannot_start_a_call_or_end_the_turn() {
    let constraints = plan(WEATHER, ToolChoice::Required, ReasoningIntent::Unspecified);
    let mut open = drive(&constraints, "<think>weighing it up");
    assert!(!is_satisfied(&mut open), "the block is still open");
    let mut opener = drive(&constraints, "<think>weighing it up<tool_call");
    assert!(
        !allows(&mut opener, byte(b'>')),
        "a call cannot open inside the block"
    );
}

#[test]
fn an_auto_thinking_turn_admits_a_block_prose_and_a_call() {
    let mut session = drive(
        &plan(WEATHER, ToolChoice::Auto, ReasoningIntent::Unspecified),
        &format!("<think>R</think>Let me check.{ONE_CALL}"),
    );
    assert!(is_satisfied(&mut session));
}

/// Non-string values are the template's `tojson`, which separates with `", "`
/// and `": "`.
#[test]
fn typed_values_take_the_templates_tojson_spelling() {
    let constraints = plan(SEARCH, ToolChoice::Required, ReasoningIntent::Off);
    let call = "<tool_call><function=search><parameter=query>rust</parameter>\
                <parameter=limit>5</parameter>\
                <parameter=filters>{\"lang\": \"en\", \"tags\": [\"a\", \"b\"]}</parameter>\
                <parameter=exact>true</parameter></function></tool_call>";
    let mut session = drive(&constraints, call);
    assert!(is_satisfied(&mut session));
    assert!(
        !admits(
            &constraints,
            "<tool_call><function=search><parameter=query>rust</parameter><parameter=limit>x"
        ),
        "an integer parameter is spelled as one"
    );
}

#[test]
fn a_response_format_follows_an_optional_block() {
    let constraints = plan_with(
        "[]",
        ToolChoice::None,
        Some(ANSWER_SCHEMA),
        ReasoningIntent::Unspecified,
        false,
    );
    for text in ["<think>R</think>{\"answer\":\"42\"}", "{\"answer\":\"42\"}"] {
        let mut session = drive(&constraints, text);
        assert!(is_satisfied(&mut session), "{text:?}");
    }
}

#[test]
fn a_named_tool_choice_admits_only_that_tool() {
    let constraints = plan(
        TWO_TOOLS,
        ToolChoice::Named("ping".to_string()),
        ReasoningIntent::Unspecified,
    );
    let mut session = drive(
        &constraints,
        "<think>R</think><tool_call><function=ping></function></tool_call>",
    );
    assert!(is_satisfied(&mut session));
    assert!(
        !admits(&constraints, "<tool_call><function=get_"),
        "the named tool is the only one on offer"
    );
}

#[test]
fn a_thinking_off_response_format_is_constrained_from_the_first_byte() {
    let constraints = plan_with(
        "[]",
        ToolChoice::None,
        Some(ANSWER_SCHEMA),
        ReasoningIntent::Off,
        false,
    );
    let mut session = drive(&constraints, "{\"answer\":\"42\"}");
    assert!(is_satisfied(&mut session));
    assert!(
        !admits(&constraints, "<think>"),
        "with thinking off the template already closed the block"
    );
}

/// A client prompt that prefills `<think>` (151667) leaves the block open, so
/// the grammar makes the model close it before a forced call, and the gate still
/// has no id to wait on.
#[test]
fn a_prefilled_opener_is_closed_before_a_forced_call() {
    let spec = spec_from_json(MIMO_V2).expect("the shipped MiMo-V2 spec is valid");
    let constraints = plan_holding_schemas(
        &spec,
        &ConstraintRequest {
            tools_json: WEATHER,
            tool_choice: ToolChoice::Required,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: &[151_644, 77_091, 198, 151_667],
            origin: PromptOrigin::Pretokenized,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request");
    let mut session = drive(&constraints, &format!("weighing it up</think>{ONE_CALL}"));
    assert!(is_satisfied(&mut session));
    assert!(
        !admits(&constraints, ONE_CALL),
        "the open block has to close first"
    );
    let gate = constraints.payload.as_ref().expect("a grammar").gate();
    assert!(gate.suspend_until.is_empty() && gate.trigger.is_empty());
}

#[test]
fn a_text_delimited_document_leaves_the_gate_empty() {
    for choice in [ToolChoice::Auto, ToolChoice::Required] {
        let constraints = plan(WEATHER, choice, ReasoningIntent::On);
        let gate = constraints.payload.as_ref().expect("a grammar").gate();
        assert!(
            gate.suspend_until.is_empty() && gate.trigger.is_empty(),
            "a text-delivered marker has no id to gate on"
        );
    }
}

/// The recorded token streams of well-formed turns, cut the way MiMo's
/// tokenizer cuts them: pieces such as `><`, `></` and `>\n\n` straddle two
/// grammar elements, and `<think>`, `<tool_call>` arrive whole.
#[test]
fn the_tokenizers_own_cut_of_each_well_formed_turn_is_admitted() {
    let oracle: Value = serde_json::from_str(ORACLE).expect("the oracle fixture is JSON");
    let vocab = vocab();
    for (name, prose) in [
        ("single_call", false),
        ("call_without_reasoning", false),
        ("content_before_call", true),
        ("typed_arguments", false),
        ("parallel_calls", false),
        ("parallel_mixed_calls", false),
        ("html_entity_in_a_string", false),
        ("null_spelled_in_a_string", false),
        ("value_with_edge_newlines", false),
        ("value_with_edge_spaces", false),
        ("value_containing_call_open", false),
        ("indented_code_edit", false),
        ("file_content_ending_in_a_newline", false),
        ("value_with_edge_spaces_on_both_sides", false),
        ("value_with_edge_tabs", false),
        ("value_with_edge_carriage_returns", false),
        ("value_of_only_whitespace", false),
        ("value_of_one_space", false),
        ("value_of_one_newline", false),
        ("empty_value", false),
        ("several_empty_values", false),
    ] {
        let case = oracle["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .find(|c| c["name"] == name)
            .unwrap_or_else(|| panic!("no recorded case {name:?}"));
        let tools = oracle["tools"][case["tools"].as_str().expect("a tool set")].to_string();
        let tokens: Vec<TokenId> = case["pieces"]
            .as_array()
            .expect("pieces")
            .iter()
            .flat_map(|piece| {
                let piece = piece.as_str().expect("piece");
                match vocab.pieces.get(piece) {
                    Some(&id) => vec![id],
                    None => bytes_of(piece),
                }
            })
            .collect();
        let choices: &[ToolChoice] = if prose {
            &[ToolChoice::Auto]
        } else {
            &[ToolChoice::Auto, ToolChoice::Required]
        };
        for choice in choices {
            let constraints = plan(&tools, choice.clone(), ReasoningIntent::Unspecified);
            let mut session = session_over(&constraints, &vocab.info);
            drive_tokens(&mut session, &tokens, name);
            assert!(is_satisfied(&mut session), "{name} under {choice:?}");
        }
    }
}

fn reasoning_text(text: &str) -> String {
    let spec = spec_from_json(MIMO_V2).expect("valid");
    let constraints = plan(WEATHER, ToolChoice::Required, ReasoningIntent::Unspecified);
    let parser = parser_for(&spec, &constraints.seed).expect("a parser");
    let pieces: Vec<Piece> = text
        .chars()
        .map(|c| Piece::Text {
            text: c.to_string(),
        })
        .collect();
    run(parser, &pieces)
        .into_iter()
        .filter_map(|event| match event {
            Event::ReasoningDelta { text } => Some(text),
            _ => None,
        })
        .collect()
}

/// The grammar's block and the parser's channel must end on the same literals,
/// or the parser reads a call the grammar never constrained as reasoning, or
/// the reverse.
#[test]
fn the_grammar_and_the_parser_end_the_block_on_the_same_literals() {
    let constraints = plan(WEATHER, ToolChoice::Required, ReasoningIntent::Unspecified);
    for literal in [
        "<tool_call>",
        "</tool_call>",
        "</think>",
        "<|im_end|>",
        "<function=get_weather>",
        "</function>",
        "<parameter=city>",
        "</parameter>",
        "<think>",
        "<tool_response>",
        "<tools>",
    ] {
        let stream = format!("<think>abc{literal}def");
        let parser_leaves = !reasoning_text(&stream).contains("def");
        let grammar_refuses = !admits(&constraints, &stream);
        assert_eq!(
            grammar_refuses, parser_leaves,
            "{literal:?}: the grammar and the parser disagree about the block's end"
        );
    }
}

const OPEN_RECORD: &str = r#"[{"type":"function","function":{"name":"update_record",
    "parameters":{"type":"object","properties":{"id":{"type":"string"}},
    "required":["id"],"additionalProperties":{"type":"string"}}}}]"#;

/// The arguments the parser reads out of `text`, one character per piece.
fn read_arguments(tools: &str, text: &str) -> (Value, bool) {
    let spec = spec_from_json(MIMO_V2).expect("valid");
    let constraints = plan(tools, ToolChoice::Required, ReasoningIntent::Off);
    let parser = parser_for(&spec, &constraints.seed).expect("a parser");
    let pieces: Vec<Piece> = text
        .chars()
        .map(|c| Piece::Text {
            text: c.to_string(),
        })
        .collect();
    let mut arguments = String::new();
    let mut partial = true;
    for event in run(parser, &pieces) {
        match event {
            Event::ToolCallArgsDelta { text, .. } => arguments.push_str(&text),
            Event::ToolCallEnd { partial: p, .. } => partial = p,
            _ => {}
        }
    }
    (
        serde_json::from_str(&arguments).expect("the arguments are JSON"),
        partial,
    )
}

/// The template writes an undeclared key verbatim, so the grammar lets the
/// model write any key its reader takes back and the reader returns it
/// unchanged, instead of the model rewriting `備考` as `remarks` (AGENT-920).
/// A declared name still cannot be repeated as an undeclared one, even with
/// a trailing space the reader would strip.
#[test]
fn an_undeclared_non_ascii_key_is_written_and_read_back_unchanged() {
    let constraints = plan(OPEN_RECORD, ToolChoice::Required, ReasoningIntent::Off);
    let call = "<tool_call><function=update_record><parameter=id>A-17</parameter>\
                <parameter=備考>要確認</parameter><parameter=Offset (°C)>-2</parameter>\
                <parameter=km/h>80</parameter></function></tool_call>";
    let mut session = drive(&constraints, call);
    assert!(is_satisfied(&mut session));
    let (arguments, partial) = read_arguments(OPEN_RECORD, call);
    assert!(!partial);
    assert_eq!(
        arguments,
        serde_json::json!({"id": "A-17", "備考": "要確認", "Offset (°C)": "-2", "km/h": "80"})
    );
    for key in ["id", "id ", " lead", "a<b"] {
        let call = format!(
            "<tool_call><function=update_record><parameter=id>A</parameter>\
             <parameter={key}>x</parameter></function></tool_call>"
        );
        assert!(!admits(&constraints, &call), "{key:?}");
    }
}
