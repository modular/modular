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

//! A Laguna call frame against the real grammar engine: whatever the model
//! writes into a bare argument value, it can always close that value.
//!
//! Laguna serves the `glm_xml` surface over a vocabulary that spells the
//! argument markers as ordinary bytes rather than single tokens, so a bare
//! value's close is text the value may legally begin. The front door drops
//! the lower length bound there and reports it, and the tests here measure
//! what that costs and buys against the backend. The reasoning is written
//! once, on `formatspec::ArgumentMarkers`; `glm5_3_grammar.rs` drives the
//! other spelling.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintRequest, Constraints, DroppedConstraint, FormatSpec, InitialReasoningState,
    PlanOptions, PromptContext, PromptOrigin, ReasoningIntent, ResolvedRequest, ToolChoice,
    ToolChoiceMode, ToolSchema,
    events::{Event, Piece, testing::run},
    grammar_for, parser_for, plan_constraints_with, resolve_reasoning, spec_from_json,
    specs::LAGUNA,
};
use formatspec_engine::{
    GrammarBackend, GrammarPayload, GrammarRuntime, TokenId, VocabInfo, VocabSize,
};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::{Value, json};

/// The checkpoint's own ids for the frame markers, which are single tokens.
/// The argument markers are not in the vocabulary at any id — that absence is
/// what this file is about — so the bytes below carry them.
const EOS: u32 = 2;
const THINK_CLOSE: u32 = 19;
const ASSISTANT_CLOSE: u32 = 24;
const CALL_OPEN: u32 = 25;
const CALL_CLOSE: u32 = 26;

const BYTE_BASE: u32 = 256;
const VOCAB: VocabSize = VocabSize(BYTE_BASE + 256);

fn vocab() -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = (0..BYTE_BASE)
        .map(|id| format!("<unused{id}>").into_bytes())
        .collect();
    for (id, text) in [
        (EOS, "\u{3008}|EOS|\u{3009}"),
        (THINK_CLOSE, "</think>"),
        (ASSISTANT_CLOSE, "</assistant>"),
        (CALL_OPEN, "<tool_call>"),
        (CALL_CLOSE, "</tool_call>"),
    ] {
        encoded[id as usize] = text.as_bytes().to_vec();
    }
    encoded.extend((0u16..256).map(|byte| vec![byte as u8]));
    VocabInfo {
        encoded_vocab: encoded,
        vocab_size: VOCAB,
        eos_token_ids: vec![TokenId(EOS)],
        specials: Vec::new(),
    }
}

fn byte(byte: u8) -> TokenId {
    TokenId(BYTE_BASE + u32::from(byte))
}

fn emit_tool(parameters: &Value) -> String {
    json!([{
        "type": "function",
        "function": {
            "name": "emit",
            "description": "Emit a value.",
            "parameters": parameters,
            "strict": true,
        },
    }])
    .to_string()
}

/// One named-`emit` request planned the way the orchestrator plans it.
fn planned(spec_json: &str, parameters: &Value) -> Constraints {
    planned_as(spec_json, parameters, ToolChoice::Named("emit".to_string()))
}

/// One `emit` request under `tool_choice`, planned the way the orchestrator
/// plans it: on a turn that resumes inside reasoning, the checkpoint's default.
fn planned_as(spec_json: &str, parameters: &Value, tool_choice: ToolChoice) -> Constraints {
    let spec: FormatSpec = spec_from_json(spec_json).expect("a shipped spec is valid");
    plan_constraints_with(
        &spec,
        &ConstraintRequest {
            tools_json: &emit_tool(parameters),
            tool_choice,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
        &PlanOptions::relaxed(),
    )
    .expect("the front door plans this request")
}

fn payload(constraints: &Constraints) -> &GrammarPayload {
    constraints
        .payload
        .as_ref()
        .expect("a tools request carries a grammar")
}

/// Drives the call frame up to `body`, then reports whether `next` is allowed.
/// `body` is the text after `<tool_call>`, one byte per token, as the
/// checkpoint's vocabulary has no token for any of the argument markers. A plan
/// that resumes inside reasoning closes it first, with nothing written there.
fn allowed_after(constraints: &Constraints, body: &str, next: TokenId) -> bool {
    let close = (constraints.seed.initial_state == InitialReasoningState::Active)
        .then_some(TokenId(THINK_CLOSE));
    let tokens: Vec<TokenId> = close
        .into_iter()
        .chain(std::iter::once(TokenId(CALL_OPEN)))
        .chain(body.bytes().map(byte))
        .collect();
    allowed_after_tokens(constraints, &tokens, next)
}

/// Feeds `tokens` to a fresh session of the plan's grammar, each one checked
/// against the mask first, then reports whether `next` is allowed.
fn allowed_after_tokens(constraints: &Constraints, tokens: &[TokenId], next: TokenId) -> bool {
    let vocab = vocab();
    let backend = XgrammarBackend::try_new(&vocab).expect("the vocab builds a backend");
    let mut session = GrammarRuntime::new(Arc::new(backend))
        .admit(payload(constraints))
        .expect("the fold's grammar is admitted");
    for &token in tokens {
        session.fill();
        assert!(
            session.mask().is_allowed(token),
            "the grammar forbids {token:?} in {tokens:?}"
        );
        assert_eq!(session.try_consume_tokens(&[token]), 1);
    }
    session.fill();
    session.mask().is_allowed(next)
}

/// A forced call on a turn that resumes inside reasoning cannot leave the
/// grammar through that reasoning. Behind a suspend gate the matcher saw
/// nothing before the reasoning close, while the parser also ends the
/// reasoning at a call open or a terminator: a call opened there reached the
/// client unconstrained, and a turn that ended there carried no call. With the
/// reasoning in the grammar the close is its only exit, and after a required
/// call comes another call or the end of the turn, never text.
#[test]
fn a_forced_call_cannot_leave_the_grammar_through_open_reasoning() {
    let parameters = json!({"type": "object", "properties": {"value": {"type": "integer"}},
                            "required": ["value"], "additionalProperties": false});
    let constraints = planned_as(LAGUNA, &parameters, ToolChoice::Required);
    assert_eq!(
        constraints.seed.initial_state,
        InitialReasoningState::Active,
        "the checkpoint's turn resumes inside reasoning"
    );
    let gate = payload(&constraints).gate();
    assert!(gate.is_immediate(), "nothing is left to a gate: {gate:?}");

    let thought: Vec<TokenId> = "I will call emit.".bytes().map(byte).collect();
    for exit in [CALL_OPEN, ASSISTANT_CLOSE, EOS] {
        assert!(
            !allowed_after_tokens(&constraints, &thought, TokenId(exit)),
            "token {exit} leaves the reasoning before its close"
        );
    }
    let mut call = thought;
    call.extend([TokenId(THINK_CLOSE), TokenId(CALL_OPEN)]);
    call.extend(
        "emit<arg_key>value</arg_key><arg_value>1</arg_value>"
            .bytes()
            .map(byte),
    );
    call.push(TokenId(CALL_CLOSE));
    assert!(
        !allowed_after_tokens(&constraints, &call, byte(b'x')),
        "no text beside a required call"
    );
    assert!(
        allowed_after_tokens(&constraints, &call, TokenId(CALL_OPEN)),
        "a parallel call may follow"
    );
    assert!(
        allowed_after_tokens(&constraints, &call, TokenId(ASSISTANT_CLOSE)),
        "or the turn may end"
    );
}

fn minlength_drops(dropped: &[DroppedConstraint]) -> Vec<(&str, &str)> {
    dropped
        .iter()
        .filter(|drop| drop.keyword == "minLength")
        .map(|drop| (drop.tool.as_str(), drop.parameter.as_str()))
        .collect()
}

/// A value shorter than a `minLength` could once be written only by running
/// on forever or by ending the call mid-value: the bound masked away the byte
/// that would finish `</arg_value>` while `</tool_call>` stayed open, and the
/// model took the second. The bound is dropped at the front door instead, so
/// the close is always reachable.
#[test]
fn a_short_bare_value_can_still_close() {
    for parameters in [
        json!({"type": "object", "properties": {"value": {"minLength": 2}},
               "required": ["value"], "additionalProperties": false}),
        json!({"type": "object", "properties": {"value": {"type": "string", "minLength": 2}},
               "required": ["value"], "additionalProperties": false}),
        // The draft 7 suite spells the same bound as a decimal, which the
        // compiler reads as the same minimum and trapped the same way.
        json!({"type": "object", "properties": {"value": {"minLength": 2.0}},
               "required": ["value"], "additionalProperties": false}),
        // The compiler flattens an `allOf` member's own `allOf` into the value,
        // so a minimum nested there trapped the same way too.
        json!({"type": "object",
               "properties": {"value": {"type": "string",
                                        "allOf": [{"allOf": [{"minLength": 2}]}]}},
               "required": ["value"], "additionalProperties": false}),
    ] {
        let constraints = planned(LAGUNA, &parameters);
        assert_eq!(
            minlength_drops(&constraints.dropped),
            vec![("emit", "value")],
            "the bound is dropped and reported: {:?}",
            constraints.dropped
        );
        assert!(
            allowed_after(
                &constraints,
                "emit<arg_key>value</arg_key><arg_value>1</arg_value",
                byte(b'>'),
            ),
            "a one-character value cannot finish its close"
        );
    }
}

/// What the drop above is for, measured: the same request with the bound left
/// in place. The document is Laguna's with one word changed, so the backend
/// still matches the close byte by byte while the plan believes the minimum is
/// enforceable and keeps it. The model that wrote one character and began the
/// close then has its only way out in ending the call itself. A minimum nested
/// in an `allOf` member's `allOf` is one the backend merges into the value, so
/// it strands the value the same way.
#[test]
fn keeping_the_bound_strands_a_short_value_mid_close() {
    let kept = LAGUNA.replace(
        r#""argument_markers": "text","#,
        r#""argument_markers": "tokens","#,
    );
    assert_ne!(kept, LAGUNA, "the document states its marker spelling");
    for value in [
        json!({"type": "string", "minLength": 2}),
        json!({"type": "string", "allOf": [{"allOf": [{"minLength": 2}]}]}),
    ] {
        let constraints = planned(
            &kept,
            &json!({"type": "object", "properties": {"value": value},
                    "required": ["value"], "additionalProperties": false}),
        );
        assert!(
            minlength_drops(&constraints.dropped).is_empty(),
            "{value}: the bound is kept: {:?}",
            constraints.dropped
        );
        assert!(
            !allowed_after(
                &constraints,
                "emit<arg_key>value</arg_key><arg_value>1</arg_value",
                byte(b'>'),
            ),
            "{value}: the close cannot be finished under the bound"
        );
        assert!(
            allowed_after(
                &constraints,
                "emit<arg_key>value</arg_key><arg_value>1</arg_value",
                TokenId(CALL_CLOSE),
            ),
            "{value}: and the call's own end marker is the way out the model takes"
        );
    }
}

/// The other half of the bound is untouched: an upper bound masks content past
/// the bound and leaves the value's close open.
#[test]
fn an_upper_bound_masks_content_past_the_bound_and_leaves_the_close_open() {
    let constraints = planned(
        LAGUNA,
        &json!({"type": "object", "properties": {"value": {"type": "string", "maxLength": 2}},
                "required": ["value"], "additionalProperties": false}),
    );
    assert!(
        minlength_drops(&constraints.dropped).is_empty(),
        "nothing to drop: {:?}",
        constraints.dropped
    );
    assert!(
        allowed_after(
            &constraints,
            "emit<arg_key>value</arg_key><arg_value>12",
            byte(b'<'),
        ),
        "a value at its bound may begin the close"
    );
    assert!(
        !allowed_after(
            &constraints,
            "emit<arg_key>value</arg_key><arg_value>12",
            byte(b'3'),
        ),
        "a third character would overrun maxLength"
    );
}

/// The backend counts a byte-closed value against its automaton budget and
/// refuses a maximum it cannot afford, failing the whole request. The front
/// door drops exactly the maxima the backend refuses, at the boundary, so a
/// kept bound always builds. A maximum nested in an `allOf` member's `allOf`
/// is one the backend merges into the value and counts the same way.
#[test]
fn the_planner_keeps_exactly_the_maxima_the_backend_builds() {
    let spec = spec_from_json(LAGUNA).expect("the shipped Laguna spec is valid");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    let values = [(87, true), (88, false)]
        .into_iter()
        .flat_map(|(bound, kept)| {
            [
                (json!({"type": "string", "maxLength": bound}), kept),
                (
                    json!({"type": "string", "allOf": [{"allOf": [{"maxLength": bound}]}]}),
                    kept,
                ),
            ]
        });
    for (value, kept) in values {
        let parameters = json!({"type": "object",
            "properties": {"value": value},
            "required": ["value"], "additionalProperties": false});
        let declared = ResolvedRequest {
            tool_choice: ToolChoiceMode::Auto,
            reasoning: resolve_reasoning(
                &spec,
                ReasoningIntent::Off,
                &PromptContext {
                    token_ids: &[],
                    origin: PromptOrigin::Pretokenized,
                    explicit_initial_state: Some(InitialReasoningState::Inactive),
                },
            )
            .expect("the reasoning resolves"),
            allow_multiple: true,
            parse_tool_calls: true,
            unconstrained_calls: false,
            tools: vec![ToolSchema {
                name: "emit".to_string(),
                parameters: Some(parameters.clone()),
            }],
            response_schema: None,
        };
        let as_declared = grammar_for(&spec, &declared).expect("the fold succeeds");
        assert_eq!(
            backend.compile(&as_declared).is_ok(),
            kept,
            "{value} as declared"
        );

        let constraints = planned(LAGUNA, &parameters);
        let drops: Vec<_> = constraints
            .dropped
            .iter()
            .map(|drop| (drop.parameter.as_str(), drop.keyword))
            .collect();
        let expected = if kept {
            vec![]
        } else {
            vec![("value", "maxLength")]
        };
        assert_eq!(drops, expected, "{value}");
        assert!(
            backend.compile(payload(&constraints)).is_ok(),
            "{value}: what the plan keeps builds"
        );
    }
}

/// A root that is not an object schema, such as an `enum` of objects, has no
/// key for `<arg_key>` to name: the compiler spells it as JSON straight after
/// the bare name. The parser reads that JSON as the arguments, not as more of
/// the name, including when a string in it spells the key-open marker.
#[test]
fn a_non_object_root_reads_back_as_the_call_s_arguments() {
    let spec = spec_from_json(LAGUNA).expect("the shipped Laguna spec is valid");
    for (parameters, arguments) in [
        (json!({"enum": [{"a": "b"}]}), r#"{"a":"b"}"#),
        (
            json!({"definitions": {"a_string": {"type": "string"}},
                   "enum": [{"$ref": "#/definitions/a_string"}]}),
            r##"{"$ref":"#/definitions/a_string"}"##,
        ),
        (json!({"const": {"a": "<arg_key>"}}), r#"{"a":"<arg_key>"}"#),
    ] {
        let constraints = plan_constraints_with(
            &spec,
            &ConstraintRequest {
                tools_json: &emit_tool(&parameters),
                tool_choice: ToolChoice::Required,
                response_schema: None,
                parallel_tool_calls: false,
                reasoning_intent: ReasoningIntent::Off,
            },
            &PromptContext {
                token_ids: &[],
                origin: PromptOrigin::CertifiedTemplate,
                explicit_initial_state: None,
            },
            &PlanOptions::relaxed(),
        )
        .expect("the front door plans this request");
        let body = format!("emit{arguments}");
        assert!(
            allowed_after(&constraints, &body, TokenId(CALL_CLOSE)),
            "{parameters}: the grammar writes {body:?}"
        );

        let parser = parser_for(&spec, &constraints.seed).expect("the spec has a parser");
        let events = run(
            parser,
            &[
                Piece::Special {
                    id: TokenId(CALL_OPEN),
                },
                Piece::Text { text: body },
                Piece::Special {
                    id: TokenId(CALL_CLOSE),
                },
            ],
        );
        let name: String = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallName { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        let args: String = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallArgsDelta { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(name, "emit", "{parameters}");
        assert_eq!(
            serde_json::from_str::<Value>(&args).ok(),
            serde_json::from_str::<Value>(arguments).ok(),
            "{parameters}"
        );
    }
}
