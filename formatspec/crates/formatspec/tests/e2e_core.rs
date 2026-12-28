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

//! The core composed against the real grammar engine, so the two layers cannot each
//! pass their own fixtures and still disagree: the grammar is the one the fold
//! emits, compiled by the engine that will serve it, and the stream the parser
//! reads is the one that grammar accepted.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintPolicy, ConstraintRequest, Constraints, FormatSpec, InitialReasoningState,
    PlanOptions, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice,
    events::{
        Event, Piece,
        testing::{args_of, run},
    },
    parser_for, plan_constraints_with,
    testing::{
        STRICT_WEATHER_TOOLS, WEATHER_TOOLS, certified_prompt, plan_holding_schemas,
        synthetic_reasoning_spec, synthetic_spec,
    },
};
use formatspec_engine::{
    Gate, GrammarPayload, GrammarRuntime, MatcherSession, StructuralTag, TokenId, VocabInfo,
    VocabSize, XGRAMMAR_SCHEMA_VERSION,
};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::{Value, json};

/// Ids the two synthetic specs deliver as tokens.
const CALL_BEGIN: u32 = 100;
const CALL_END: u32 = 101;
const SECTION_BEGIN: u32 = 102;
const SECTION_END: u32 = 103;
const CALL_SEP: u32 = 104;
const STRING_DELIM: u32 = 52;
const REASON_OPEN: u32 = 200;
const REASON_CLOSE: u32 = 201;
const CLOSE_SPELLING: &str = "</think>";

/// Id 0 is unused by both specs, so it can be the stop.
const STOP: TokenId = TokenId(0);
/// Byte `b` is the token at `BYTE_BASE + b`: the marker ids sit in the byte range,
/// so a byte-per-id vocab would shadow `e`-`h`, which the tool name needs.
const BYTE_BASE: u32 = 256;
const VOCAB: VocabSize = VocabSize(512);

fn vocab() -> VocabInfo {
    let markers = [
        (STOP.get(), ""),
        (STRING_DELIM, "\""),
        (CALL_BEGIN, "<tool_call>"),
        (CALL_END, "</tool_call>"),
        (SECTION_BEGIN, "<tool_calls>"),
        (SECTION_END, "</tool_calls>"),
        (CALL_SEP, ":"),
        (REASON_OPEN, "<think>"),
        (REASON_CLOSE, "</think>"),
    ];
    // Unreachable filler still needs bytes: an empty token reads as a second stop.
    let mut encoded: Vec<Vec<u8>> = (0..BYTE_BASE)
        .map(|id| format!("<unused{id}>").into_bytes())
        .collect();
    for (id, text) in markers {
        encoded[id as usize] = text.as_bytes().to_vec();
    }
    encoded.extend((0u16..256).map(|byte| vec![byte as u8]));
    VocabInfo {
        encoded_vocab: encoded,
        vocab_size: VOCAB,
        eos_token_ids: vec![STOP],
        specials: Vec::new(),
    }
}

fn plan(spec: &FormatSpec, intent: ReasoningIntent) -> Constraints {
    plan_holding_schemas(
        spec,
        &ConstraintRequest {
            tools_json: WEATHER_TOOLS,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: false,
            reasoning_intent: intent,
        },
        &certified_prompt(),
    )
    .expect("the front door plans this request")
}

/// One step of the intended stream: a marker id, or text emitted byte per token.
enum Emit {
    Id(u32),
    Text(&'static str),
}

fn tokens_of(emits: &[Emit]) -> Vec<TokenId> {
    emits
        .iter()
        .flat_map(|emit| match emit {
            Emit::Id(id) => vec![TokenId(*id)],
            Emit::Text(text) => text
                .bytes()
                .map(|byte| TokenId(BYTE_BASE + u32::from(byte)))
                .collect(),
        })
        .collect()
}

/// The same stream as `tokens_of` at the granularity a host feeds its parser: a
/// byte run coalesces into one `Text`, the way a detokenizer emits it.
fn pieces_of(emits: &[Emit]) -> Vec<Piece> {
    emits
        .iter()
        .map(|emit| match emit {
            Emit::Id(id) => Piece::Special { id: TokenId(*id) },
            Emit::Text(text) => Piece::Text {
                text: (*text).to_string(),
            },
        })
        .collect()
}

/// Asserting allowance per step localizes a divergence to the token that caused it,
/// rather than to a dead grammar later.
fn drive(constraints: &Constraints, tokens: &[TokenId]) {
    let mut session = session_for(constraints);
    for (step, &token) in tokens.iter().enumerate() {
        session.fill();
        assert!(
            session.error().is_none(),
            "step {step}: {:?}",
            session.error()
        );
        assert!(
            session.mask().is_allowed(token),
            "step {step}: the grammar forbids token {token}"
        );
        assert_eq!(
            session.try_consume_tokens(&[token]),
            1,
            "step {step}: token {token} was allowed but not accepted"
        );
    }
}

fn session_for(constraints: &Constraints) -> MatcherSession {
    let payload = constraints
        .payload
        .as_ref()
        .expect("a tools request carries a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    // The runtime is dropped here; a session outlives it by holding its own matcher.
    GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .expect("the fold's grammar is admitted")
}

/// The name and arguments the parser recovered, asserting the call closed cleanly.
fn parsed_call(spec: &FormatSpec, constraints: &Constraints, emits: &[Emit]) -> (String, String) {
    let parser = parser_for(spec, &constraints.seed).expect("the spec has a parser");
    let events = run(parser, &pieces_of(emits));

    let name = events
        .iter()
        .find_map(|event| match event {
            Event::ToolCallName { name, .. } => Some(name.clone()),
            _ => None,
        })
        .unwrap_or_default();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::ToolCallEnd { partial: false, .. })),
        "the call must close cleanly, got {events:?}"
    );
    (name, args_of(&events))
}

#[test]
fn a_sectioned_json_call_round_trips_through_the_grammar_and_the_parser() {
    let spec = synthetic_spec();
    let constraints = plan(&spec, ReasoningIntent::Off);

    let emits = [
        Emit::Id(SECTION_BEGIN),
        Emit::Id(CALL_BEGIN),
        Emit::Text("functions.get_weather:0"),
        Emit::Id(CALL_SEP),
        Emit::Text(r#"{"location":"Paris"}"#),
        Emit::Id(CALL_END),
        Emit::Id(SECTION_END),
    ];

    drive(&constraints, &tokens_of(&emits));
    let (name, args) = parsed_call(&spec, &constraints, &emits);
    assert_eq!(
        name, "get_weather",
        "the layout's prefix and index are stripped"
    );
    assert_eq!(args, r#"{"location":"Paris"}"#);
}

#[test]
fn a_reasoning_on_call_drives_the_free_region_then_the_constrained_call() {
    let spec = synthetic_reasoning_spec();
    let constraints = plan(&spec, ReasoningIntent::On);

    // Prefilled on, so the stream starts inside the free region and leaves it by
    // emitting the close; the body is the key-value surface, quotes as an id.
    let emits = [
        Emit::Text("thinking"),
        Emit::Id(REASON_CLOSE),
        Emit::Id(CALL_BEGIN),
        Emit::Text("call:get_weather{location:"),
        Emit::Id(STRING_DELIM),
        Emit::Text("Paris"),
        Emit::Id(STRING_DELIM),
        Emit::Text("}"),
        Emit::Id(CALL_END),
    ];

    drive(&constraints, &tokens_of(&emits));
    let (name, args) = parsed_call(&spec, &constraints, &emits);
    assert_eq!(name, "get_weather");
    assert_eq!(
        args, r#"{"location":"Paris"}"#,
        "the key-value body decodes to normalized JSON"
    );
}

/// A request carrying both a strict tool and a `response_format` folds into a
/// choice between them, and the whole point is that the choice is enforced: the model
/// may open a call or open the schema, and may not write prose instead.
///
/// The fold builds this without the trigger the tools-only envelope uses, because
/// a trigger's free region admits every token — the alternation would compile and
/// constrain nothing. Driving the real backend is what tells the two apart, so
/// this asserts the negative as well as the positive.
#[test]
fn tools_with_a_response_format_enforce_the_choice_from_the_first_token() {
    let spec = synthetic_spec();
    let constraints = plan_holding_schemas(
        &spec,
        &ConstraintRequest {
            tools_json: STRICT_WEATHER_TOOLS,
            tool_choice: ToolChoice::Auto,
            response_schema: Some(r#"{"type":"object","properties":{"answer":{"type":"string"}}}"#),
            parallel_tool_calls: false,
            reasoning_intent: ReasoningIntent::Off,
        },
        &certified_prompt(),
    )
    .expect("the front door plans a request carrying both");

    let mut session = session_for(&constraints);
    session.fill();
    assert!(
        session.mask().is_allowed(TokenId(SECTION_BEGIN)),
        "a tool call may open"
    );
    assert!(
        session
            .mask()
            .is_allowed(TokenId(BYTE_BASE + u32::from(b'{'))),
        "or the response schema may open"
    );
    assert!(
        !session
            .mask()
            .is_allowed(TokenId(BYTE_BASE + u32::from(b'z'))),
        "but prose may not: neither branch leaves a free region"
    );

    // Committing to the schema branch keeps the schema enforced, which the
    // triggered form could not do.
    drive(&constraints, &[TokenId(BYTE_BASE + u32::from(b'{'))]);
    let mut session = session_for(&constraints);
    session.fill();
    assert_eq!(
        session.try_consume_tokens(&[TokenId(BYTE_BASE + u32::from(b'{'))]),
        1
    );
    session.fill();
    assert!(
        !session
            .mask()
            .is_allowed(TokenId(BYTE_BASE + u32::from(b'z'))),
        "an object cannot continue with prose"
    );
    assert!(
        session
            .mask()
            .is_allowed(TokenId(BYTE_BASE + u32::from(b'"'))),
        "a key may follow the open brace"
    );
}

#[test]
fn the_grammar_is_free_before_its_trigger_and_constrained_after() {
    // Without this, every `is_allowed` above would also pass against a grammar that
    // admitted the whole vocabulary.
    let spec = synthetic_spec();
    let constraints = plan(&spec, ReasoningIntent::Off);
    let mut session = session_for(&constraints);

    session.fill();
    assert!(
        session.mask().is_allowed(TokenId(SECTION_BEGIN)),
        "the trigger must be reachable from the start"
    );
    assert!(
        session.mask().is_allowed(TokenId(CALL_END)),
        "before the trigger the envelope is free, so a marker is just content"
    );

    for token in tokens_of(&[Emit::Id(SECTION_BEGIN), Emit::Id(CALL_BEGIN)]) {
        session.fill();
        assert_eq!(session.try_consume_tokens(&[token]), 1);
    }

    // Inside the tag the name is a fixed literal, so a divergent byte is forbidden;
    // filler id 1 is unreachable by any rule.
    session.fill();
    for forbidden in [BYTE_BASE + u32::from(b'Z'), 1] {
        assert!(
            !session.mask().is_allowed(TokenId(forbidden)),
            "token {forbidden} cannot continue the call name"
        );
    }
    assert_eq!(
        session.try_consume_tokens(&[TokenId(BYTE_BASE + u32::from(b'Z'))]),
        0,
        "a forbidden token must not advance the matcher"
    );
    assert!(
        session.error().is_none(),
        "a forbidden token is the grammar's answer, not a failure of the session"
    );
}

#[test]
fn a_schema_under_thinking_admits_an_optional_reasoning_channel() {
    let constraints = fresh_thinking_plan(
        "[]",
        ToolChoice::Auto,
        Some(r#"{"type":"object","properties":{"answer":{"type":"string"}}}"#),
    );

    let mut session = session_for(&constraints);
    session.fill();
    assert!(
        session.mask().is_allowed(TokenId(REASON_OPEN)),
        "the model may open a reasoning block"
    );
    assert!(
        session
            .mask()
            .is_allowed(TokenId(BYTE_BASE + u32::from(b'{'))),
        "or answer straight away, because the channel is optional"
    );
    assert!(
        !session
            .mask()
            .is_allowed(TokenId(BYTE_BASE + u32::from(b'z'))),
        "but bare prose is still masked: the channel is the only free region"
    );

    for token in tokens_of(&[
        Emit::Id(REASON_OPEN),
        Emit::Text("weighing it up"),
        Emit::Id(REASON_CLOSE),
    ]) {
        session.fill();
        assert!(
            session.mask().is_allowed(token),
            "the reasoning channel forbids token {token}"
        );
        assert_eq!(session.try_consume_tokens(&[token]), 1);
    }

    session.fill();
    assert!(
        session
            .mask()
            .is_allowed(TokenId(BYTE_BASE + u32::from(b'{'))),
        "the schema is enforced once the channel closes"
    );
    assert!(
        !session
            .mask()
            .is_allowed(TokenId(BYTE_BASE + u32::from(b'z'))),
        "and prose is not"
    );
}

#[test]
fn a_mandatory_call_under_thinking_admits_an_optional_reasoning_channel() {
    let spec = synthetic_reasoning_spec();
    let constraints = fresh_thinking_plan(WEATHER_TOOLS, ToolChoice::Required, None);

    let mut session = session_for(&constraints);
    session.fill();
    assert!(
        session.mask().is_allowed(TokenId(REASON_OPEN)),
        "the model may open a reasoning block"
    );
    assert!(
        session.mask().is_allowed(TokenId(CALL_BEGIN)),
        "or open the forced call straight away"
    );
    assert!(
        !session
            .mask()
            .is_allowed(TokenId(BYTE_BASE + u32::from(b'z'))),
        "but bare prose is still masked: the call is mandatory"
    );

    let emits = [
        Emit::Id(REASON_OPEN),
        Emit::Text("weighing it up"),
        Emit::Id(REASON_CLOSE),
        Emit::Id(CALL_BEGIN),
        Emit::Text("call:get_weather{location:"),
        Emit::Id(STRING_DELIM),
        Emit::Text("Paris"),
        Emit::Id(STRING_DELIM),
        Emit::Text("}"),
        Emit::Id(CALL_END),
    ];

    drive(&constraints, &tokens_of(&emits));
    let (name, args) = parsed_call(&spec, &constraints, &emits);
    assert_eq!(name, "get_weather");
    assert_eq!(args, r#"{"location":"Paris"}"#);
}

/// `auto` beside a `response_format` keeps a non-strict tool's call open under
/// every policy. Under `force_unconstrained` no grammar holds the call itself:
/// between the call markers it is any text, even to an undeclared name.
#[test]
fn non_strict_tools_with_a_response_format_keep_the_call_under_every_policy() {
    let plan = |policy| {
        plan_constraints_with(
            &synthetic_spec(),
            &ConstraintRequest {
                tools_json: WEATHER_TOOLS,
                tool_choice: ToolChoice::Auto,
                response_schema: Some(
                    r#"{"type":"object","properties":{"answer":{"type":"string"}}}"#,
                ),
                parallel_tool_calls: false,
                reasoning_intent: ReasoningIntent::Off,
            },
            &certified_prompt(),
            &PlanOptions::strict().with_tool_call_policy(policy),
        )
        .expect("the front door plans a request carrying both")
    };
    for policy in [
        ConstraintPolicy::DefaultStrictFalseAndBestEffort,
        ConstraintPolicy::ForceUnconstrained,
    ] {
        let mut session = session_for(&plan(policy));
        session.fill();
        let opens_a_call = session.mask().is_allowed(TokenId(SECTION_BEGIN))
            || session.mask().is_allowed(TokenId(CALL_BEGIN));
        assert!(opens_a_call, "{policy}");
        assert!(
            !session
                .mask()
                .is_allowed(TokenId(BYTE_BASE + u32::from(b'z'))),
            "{policy}: bare prose is not a branch"
        );
    }
    drive(
        &plan(ConstraintPolicy::ForceUnconstrained),
        &tokens_of(&[
            Emit::Id(SECTION_BEGIN),
            Emit::Id(CALL_BEGIN),
            Emit::Text("functions.lookup:0 not json"),
            Emit::Id(CALL_END),
            Emit::Id(SECTION_END),
        ]),
    );
}

#[test]
fn tools_and_schema_remain_constrained_after_optional_reasoning() {
    let spec = synthetic_reasoning_spec();
    let constraints = fresh_thinking_plan(
        STRICT_WEATHER_TOOLS,
        ToolChoice::Auto,
        Some(r#"{"type":"object","properties":{"answer":{"type":"string"}}}"#),
    );

    let mut session = session_for(&constraints);
    for token in tokens_of(&[Emit::Id(REASON_OPEN), Emit::Text("weighing both branches")]) {
        session.fill();
        assert!(session.mask().is_allowed(token));
        assert_eq!(session.try_consume_tokens(&[token]), 1);
    }
    session.fill();
    assert!(
        !session.mask().is_allowed(TokenId(CALL_BEGIN)),
        "a call opener cannot leave reasoning without its close"
    );
    assert_eq!(
        session.try_consume_tokens(&[TokenId(REASON_CLOSE)]),
        1,
        "the reasoning close must remain available"
    );

    session.fill();
    assert!(
        session.mask().is_allowed(TokenId(CALL_BEGIN)),
        "the tool branch may open after reasoning"
    );
    assert!(
        session
            .mask()
            .is_allowed(TokenId(BYTE_BASE + u32::from(b'{'))),
        "the response schema may open after reasoning"
    );
    assert!(
        !session
            .mask()
            .is_allowed(TokenId(BYTE_BASE + u32::from(b'z'))),
        "bare prose is not a third branch"
    );

    let call = [
        Emit::Id(REASON_OPEN),
        Emit::Text("weighing both branches"),
        Emit::Id(REASON_CLOSE),
        Emit::Id(CALL_BEGIN),
        Emit::Text("call:get_weather{location:"),
        Emit::Id(STRING_DELIM),
        Emit::Text("Paris"),
        Emit::Id(STRING_DELIM),
        Emit::Text("}"),
        Emit::Id(CALL_END),
    ];
    drive(&constraints, &tokens_of(&call));
    let (name, args) = parsed_call(&spec, &constraints, &call);
    assert_eq!(name, "get_weather");
    assert_eq!(args, r#"{"location":"Paris"}"#);

    drive(
        &constraints,
        &tokens_of(&[
            Emit::Id(REASON_OPEN),
            Emit::Text("weighing both branches"),
            Emit::Id(REASON_CLOSE),
            Emit::Text(r#"{"answer":"direct"}"#),
        ]),
    );
}

/// The parser recognizes this close by token id, so text cannot close the grammar.
#[test]
fn the_reasoning_body_cannot_spell_its_own_close() {
    let excluded = spelled_close_bytes_accepted(&[CLOSE_SPELLING]);
    assert!(
        excluded < CLOSE_SPELLING.len(),
        "the body must refuse to complete the close spelling, accepted {excluded} bytes"
    );
    assert_eq!(
        spelled_close_bytes_accepted(&[]),
        CLOSE_SPELLING.len(),
        "and without the exclusion it absorbs the whole spelling as body text"
    );
}

fn spelled_close_bytes_accepted(excludes: &[&str]) -> usize {
    let payload = GrammarPayload::Xgrammar {
        schema_version: XGRAMMAR_SCHEMA_VERSION,
        tag: StructuralTag::from_value(&reasoning_channel_then_object(excludes)),
        gate: Gate::default(),
    };
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    let mut session = GrammarRuntime::new(Arc::new(backend))
        .admit(&payload)
        .expect("a hand-built channel is admitted");
    session.fill();
    assert_eq!(session.try_consume_tokens(&[TokenId(REASON_OPEN)]), 1);

    let mut accepted = 0;
    for token in tokens_of(&[Emit::Text(CLOSE_SPELLING)]) {
        session.fill();
        if session.try_consume_tokens(&[token]) != 1 {
            break;
        }
        accepted += 1;
    }
    accepted
}

fn fresh_thinking_plan(
    tools_json: &str,
    tool_choice: ToolChoice,
    response_schema: Option<&str>,
) -> Constraints {
    plan_holding_schemas(
        &synthetic_reasoning_spec(),
        &ConstraintRequest {
            tools_json,
            tool_choice,
            response_schema,
            parallel_tool_calls: false,
            reasoning_intent: ReasoningIntent::On,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: Some(InitialReasoningState::Inactive),
        },
    )
    .expect("the front door plans a fresh thinking turn")
}

fn reasoning_channel_then_object(excludes: &[&str]) -> Value {
    json!({
        "type": "structural_tag",
        "format": {"type": "sequence", "elements": [
            {"type": "optional", "content": {
                "type": "tag",
                "begin": {"type": "token", "token": REASON_OPEN},
                "content": {"type": "sequence", "elements": [
                    {"type": "any_text", "excludes": excludes}
                ]},
                "end": {"type": "token", "token": REASON_CLOSE}
            }},
            {"type": "json_schema", "json_schema": {"type": "object"},
             "any_whitespace": false, "separators": [",", ":"]}
        ]}
    })
}
