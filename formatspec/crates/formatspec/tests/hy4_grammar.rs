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

//! The `hy_v4` document against the real grammar engine: which argument
//! frames the planned grammar admits after a tool's name, for each tool
//! MAX Serve's `hy_v4` tag (`tool_parser.py` `_call`) frames differently,
//! and that the parser reads an admitted call back under its own name.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintPolicy, ConstraintRequest, Constraints, FormatSpec, PlanError, PlanOptions,
    PromptContext, PromptOrigin, ReasoningIntent, RejectReason, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, plan_constraints_with, spec_from_json,
    specs::HY_V4,
};
use formatspec_engine::{GrammarRuntime, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::{Value, json};

/// The Hy4-preview marker ids. Every one is an ordinary added token; the
/// argument markers are not frame markers, so the parser reads their text.
const HY_END: u32 = 120_025;
const THINK_OPEN: u32 = 120_029;
const THINK_CLOSE: u32 = 120_030;
const CALL_OPEN: u32 = 120_033;
const CALL_CLOSE: u32 = 120_034;
const SECTION_OPEN: u32 = 120_035;
const SECTION_CLOSE: u32 = 120_036;
const KEY_OPEN: (u32, &str) = (120_040, "<arg_key:opensource>");
const KEY_CLOSE: (u32, &str) = (120_041, "</arg_key:opensource>");
const VALUE_OPEN: (u32, &str) = (120_042, "<arg_value:opensource>");
const VALUE_CLOSE: (u32, &str) = (120_043, "</arg_value:opensource>");

const BYTE_BASE: u32 = 130_000;
const VOCAB: VocabSize = VocabSize(130_256);

fn vocab() -> VocabInfo {
    let markers = [
        (HY_END, "<｜hy_end:opensource｜>"),
        (THINK_OPEN, "<think:opensource>"),
        (THINK_CLOSE, "</think:opensource>"),
        (CALL_OPEN, "<tool_call:opensource>"),
        (CALL_CLOSE, "</tool_call:opensource>"),
        (SECTION_OPEN, "<tool_calls:opensource>"),
        (SECTION_CLOSE, "</tool_calls:opensource>"),
        KEY_OPEN,
        KEY_CLOSE,
        VALUE_OPEN,
        VALUE_CLOSE,
    ];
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
        eos_token_ids: vec![TokenId(HY_END)],
        specials: Vec::new(),
    }
}

fn spec() -> FormatSpec {
    spec_from_json(HY_V4).expect("the shipped Hy4 spec is valid")
}

/// Plans `tool` with the default policy's strictness, a tool strict only when
/// it says so, under the `_reject_unsupported` suffix, so what the tag cannot
/// hold for a strict tool is refused.
fn plan(tool: Value, tool_choice: ToolChoice) -> Result<Constraints, PlanError> {
    plan_under(
        tool,
        tool_choice,
        PlanOptions::strict()
            .with_tool_call_policy(ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported),
    )
}

fn plan_under(
    tool: Value,
    tool_choice: ToolChoice,
    options: PlanOptions,
) -> Result<Constraints, PlanError> {
    plan_constraints_with(
        &spec(),
        &ConstraintRequest {
            tools_json: &json!([tool]).to_string(),
            tool_choice,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: &[THINK_OPEN],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
        &options,
    )
}

fn plan_required(tool: Value) -> Constraints {
    plan(tool, ToolChoice::Required).expect("the front door plans this request")
}

fn emit_tool(parameters: Value, strict: Option<bool>) -> Value {
    let mut function = json!({"name": "emit", "parameters": parameters});
    if let Some(strict) = strict {
        function["strict"] = json!(strict);
    }
    json!({"type": "function", "function": function})
}

/// `constrained_decoding`'s ref[17] schema: a root `enum` of one object.
fn ref17() -> Value {
    json!({
        "definitions": {"a_string": {"type": "string"}},
        "enum": [{"$ref": "#/definitions/a_string"}]
    })
}

#[derive(Clone)]
enum Emit {
    Id(u32),
    /// An argument marker: one token the parser reads as its text.
    Marker((u32, &'static str)),
    /// One byte per token.
    Text(String),
}

fn text(s: &str) -> Emit {
    Emit::Text(s.to_string())
}

/// One reasoning-closed section holding one `emit` call with `body` after
/// the name.
fn section(body: Vec<Emit>) -> Vec<Emit> {
    let mut emits = vec![
        text("R."),
        Emit::Id(THINK_CLOSE),
        Emit::Id(SECTION_OPEN),
        Emit::Id(CALL_OPEN),
        text("emit"),
    ];
    emits.extend(body);
    emits.extend([Emit::Id(CALL_CLOSE), Emit::Id(SECTION_CLOSE)]);
    emits
}

fn pair(key: &str, value: &str) -> Vec<Emit> {
    vec![
        Emit::Marker(KEY_OPEN),
        text(key),
        Emit::Marker(KEY_CLOSE),
        Emit::Marker(VALUE_OPEN),
        text(value),
        Emit::Marker(VALUE_CLOSE),
    ]
}

fn tokens_of(emits: &[Emit]) -> Vec<TokenId> {
    emits
        .iter()
        .flat_map(|emit| match emit {
            Emit::Id(id) | Emit::Marker((id, _)) => vec![TokenId(*id)],
            Emit::Text(text) => text
                .bytes()
                .map(|byte| TokenId(BYTE_BASE + u32::from(byte)))
                .collect(),
        })
        .collect()
}

/// Whether the compiled grammar admits every token of `emits` and then the
/// turn end.
fn admits(constraints: &Constraints, emits: &[Emit]) -> bool {
    let payload = constraints
        .payload
        .as_ref()
        .expect("a tools request has a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    let mut runtime = GrammarRuntime::new(Arc::new(backend));
    let mut session = runtime.admit(payload).expect("the grammar compiles");
    // A forced call's grammar holds from the first token, so the matcher also
    // reads the rest of the reasoning the prompt left open.
    for token in tokens_of(emits).into_iter().chain([TokenId(HY_END)]) {
        session.fill();
        if !session.mask().is_allowed(token) || session.try_consume_tokens(&[token]) != 1 {
            return false;
        }
    }
    true
}

/// The calls the parser reads from `emits`, as `(name, arguments)`.
fn calls(constraints: &Constraints, emits: &[Emit]) -> Vec<(String, Value)> {
    let pieces: Vec<Piece> = emits
        .iter()
        .map(|emit| match emit {
            Emit::Id(id) => Piece::Special { id: TokenId(*id) },
            Emit::Marker((_, text)) => Piece::Text {
                text: (*text).to_string(),
            },
            Emit::Text(text) => Piece::Text { text: text.clone() },
        })
        .collect();
    let parser = parser_for(&spec(), &constraints.seed).expect("the document builds a parser");
    let mut calls: Vec<(String, String)> = Vec::new();
    for event in run(parser, &pieces) {
        match event {
            Event::ToolCallStart { .. } => calls.push(Default::default()),
            Event::ToolCallName { index, name } => calls[index.0 as usize].0 = name,
            Event::ToolCallArgsDelta { index, text } => calls[index.0 as usize].1.push_str(&text),
            _ => {}
        }
    }
    calls
        .into_iter()
        .map(|(name, args)| {
            (
                name,
                serde_json::from_str(&args).expect("arguments are JSON"),
            )
        })
        .collect()
}

/// ref[17]'s `strict: false` tool under `tool_choice: required`: MAX Serve
/// gives it free pairs, so a pair follows the name and reads back under the
/// name `emit`. The raw JSON its schema alone would admit is refused, so it
/// cannot run on into the name.
#[test]
fn a_non_strict_tool_takes_free_pairs_after_its_name() {
    let constraints = plan_required(emit_tool(ref17(), Some(false)));
    let paired = section(pair("value", "42"));
    assert!(admits(&constraints, &paired));
    assert_eq!(
        calls(&constraints, &paired),
        vec![("emit".to_string(), json!({"value": "42"}))]
    );
    assert!(!admits(
        &constraints,
        &section(vec![text(r##"{"$ref":"#/definitions/a_string"}"##)])
    ));
    // The tags are tokens, as MAX Serve frames them: their bytes alone do
    // not spell them.
    assert!(!admits(
        &constraints,
        &section(vec![text(
            "<arg_key:opensource>value</arg_key:opensource><arg_value:opensource>42</arg_value:opensource>"
        )])
    ));
}

/// A strict tool without keys whose schema neither closes the object nor
/// admits any object is refused: the tag holds a strict tool only by its
/// keys, and free pairs would break the schema the host asked to enforce.
/// Without `strict` the same tool takes free pairs, and so does a strict
/// tool whose schema admits any object.
#[test]
fn a_keyless_strict_tool_is_refused() {
    // `constrained_decoding`'s ref[15] schema: a root `allOf` and `$id`.
    let ref15 = json!({
        "$id": "https://example.com/schema-with-anchor",
        "allOf": [{"type": "integer"}],
        "definitions": {"A": {"$id": "#foo", "type": "integer"}}
    });
    for schema in [ref15, ref17()] {
        for choice in [ToolChoice::Required, ToolChoice::Auto] {
            let refused = plan(emit_tool(schema.clone(), Some(true)), choice);
            assert!(
                matches!(
                    refused,
                    Err(PlanError::Reject(RejectReason::ToolParameterSchema { .. }))
                ),
                "{schema}: {refused:?}"
            );
        }
    }
    let constraints = plan_required(emit_tool(ref17(), None));
    let mut pairs = pair("a", "x");
    pairs.extend(pair("b", "{\"y\": 1}"));
    assert!(admits(&constraints, &section(pairs.clone())));
    assert!(admits(&constraints, &section(Vec::new())));
    for schema in [json!({}), json!({"type": "object"}), Value::Null] {
        for choice in [ToolChoice::Required, ToolChoice::Auto] {
            let mut tool = emit_tool(schema.clone(), Some(true));
            if schema.is_null() {
                tool["function"]
                    .as_object_mut()
                    .unwrap()
                    .remove("parameters");
            }
            let open = plan(tool, choice).unwrap();
            assert!(admits(&open, &section(pairs.clone())), "{schema}");
        }
    }
}

/// A strict keyless tool whose schema closes the object takes its name alone,
/// with no pair and no raw JSON.
#[test]
fn a_closed_keyless_tool_takes_no_arguments() {
    let mut closed = ref17();
    closed["additionalProperties"] = json!(false);
    let constraints = plan_required(emit_tool(closed, Some(true)));
    assert!(admits(&constraints, &section(Vec::new())));
    assert!(!admits(&constraints, &section(pair("a", "x"))));
    assert!(!admits(&constraints, &section(vec![text("{}")])));
}

/// `tool_schema_validation`'s two closed schemas, under a forced call: a strict
/// tool with keys is held to them, so a call cannot drop a required key or add
/// an undeclared one.
#[test]
fn a_forced_keyed_tool_is_held_to_its_keys() {
    let create_user = json!({
        "type": "object",
        "properties": {"username": {"type": "string"}, "email": {"type": "string"}},
        "required": ["username", "email"],
        "additionalProperties": false
    });
    let set_volume = json!({
        "type": "object",
        "properties": {"level": {"type": "integer"}},
        "required": ["level"],
        "additionalProperties": false
    });
    let mut both = pair("username", "alice");
    both.extend(pair("email", "a@example.com"));
    let mut extra = pair("level", "5");
    extra.extend(pair("muted", "true"));
    let named = || ToolChoice::Named("emit".to_string());
    for choice in [ToolChoice::Required, named()] {
        let user = plan(emit_tool(create_user.clone(), Some(true)), choice.clone()).unwrap();
        assert!(admits(&user, &section(both.clone())), "{choice:?}");
        assert_eq!(
            calls(&user, &section(both.clone())),
            vec![(
                "emit".to_string(),
                json!({"username": "alice", "email": "a@example.com"})
            )]
        );
        assert!(
            !admits(&user, &section(pair("username", "alice"))),
            "{choice:?}"
        );
        let volume = plan(emit_tool(set_volume.clone(), Some(true)), choice.clone()).unwrap();
        assert!(admits(&volume, &section(pair("level", "5"))));
        assert!(!admits(&volume, &section(extra.clone())), "{choice:?}");
    }
}

/// Where the choice does not force a call, only a strict tool with keys is
/// held to its schema; any other takes any pair, as under MAX Serve's
/// default policy.
#[test]
fn under_auto_only_a_strict_keyed_tool_is_held_to_its_schema() {
    let schema = json!({
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": false
    });
    let other = section(pair("town", "Paris"));
    let strict = plan(emit_tool(schema.clone(), Some(true)), ToolChoice::Auto).unwrap();
    assert!(admits(&strict, &section(pair("city", "Paris"))));
    assert!(!admits(&strict, &other));
    for strict in [Some(false), None] {
        let loose = plan(emit_tool(schema.clone(), strict), ToolChoice::Auto).unwrap();
        assert!(admits(&loose, &other), "strict {strict:?}");
    }
}

/// The parser reads calls without their section as calls, so a strict tool
/// holds each call of that run: under `auto`, where the gate also opens on the
/// call marker, and under `required` with reasoning off, where the grammar
/// starts at the call. With reasoning on, a forced call keeps its section.
#[test]
fn a_call_run_without_its_section_is_held_to_its_schema() {
    let schema = json!({
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": false
    });
    let tool = || emit_tool(schema.clone(), Some(true));
    let call = |body: Vec<Emit>| {
        let mut emits = vec![Emit::Id(CALL_OPEN), text("emit")];
        emits.extend(body);
        emits.push(Emit::Id(CALL_CLOSE));
        emits
    };
    let run = |prefix: &[Emit], bodies: Vec<Vec<Emit>>| {
        let mut emits = prefix.to_vec();
        emits.extend(bodies.into_iter().flat_map(call));
        emits
    };

    let auto = plan(tool(), ToolChoice::Auto).unwrap();
    let gate = auto.payload.as_ref().expect("a grammar").gate();
    assert!(gate.trigger.contains(&TokenId(CALL_OPEN)), "{gate:?}");
    let forced = plan_constraints_with(
        &spec(),
        &ConstraintRequest {
            tools_json: &json!([tool()]).to_string(),
            tool_choice: ToolChoice::Required,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Off,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
        &PlanOptions::strict()
            .with_tool_call_policy(ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported),
    )
    .unwrap();

    let reasoned = [text("R."), Emit::Id(THINK_CLOSE)];
    for (name, constraints, prefix) in [
        ("auto", &auto, &reasoned[..]),
        ("required", &forced, &[][..]),
    ] {
        let two = run(prefix, vec![pair("city", "Paris"), pair("city", "Rome")]);
        assert!(admits(constraints, &two), "{name}");
        assert_eq!(
            calls(constraints, &two),
            vec![
                ("emit".to_string(), json!({"city": "Paris"})),
                ("emit".to_string(), json!({"city": "Rome"})),
            ],
            "{name}"
        );
        let bad = run(prefix, vec![pair("city", "Paris"), pair("town", "Rome")]);
        assert!(!admits(constraints, &bad), "{name}");
    }
}

/// A policy keeps its own word: a best-effort policy serves a strict keyless
/// tool with free pairs rather than refusing it, and a tool the policy
/// resolves non-strict takes free pairs even when a forced call names it.
#[test]
fn a_policy_keeps_free_pairs_where_it_says_so() {
    let mut pairs = pair("a", "x");
    pairs.extend(pair("b", "y"));
    let best_effort = PlanOptions::strict()
        .with_tool_call_policy(ConstraintPolicy::DefaultStrictFalseAndBestEffort);
    let keyless = plan_under(
        emit_tool(ref17(), Some(true)),
        ToolChoice::Required,
        best_effort,
    );
    assert!(admits(&keyless.unwrap(), &section(pairs.clone())));
    let keyed = json!({
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": false
    });
    let named = ToolChoice::Named("emit".to_string());
    let loose = plan_under(
        emit_tool(keyed, None),
        named,
        PlanOptions::strict().with_tool_call_policy(ConstraintPolicy::ForceStrictFalse),
    );
    assert!(admits(&loose.unwrap(), &section(pairs)));
}
