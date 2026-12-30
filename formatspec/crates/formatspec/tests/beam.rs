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

//! Holds the shipped Beam document's parser to vLLM's `beam` reasoning and
//! tool parsers, and pins what it plans.
//!
//! `testdata/beam_parse_oracle.json` records, for each canned generation, the
//! pieces a host feeds the parser (each token's decoded text, a terminator as
//! its id) and what vLLM reads from the same output: the gsm8k answers of the
//! full checkpoint and the edge, tool-call and chat-template cases in
//! `testdata/beam_parse_cases.py`. Every case is read whole and token by
//! token, and both readings must equal vLLM's. Regenerate the fixture with
//! `testdata/gen_beam_parse_oracle_vllm.py`.

use formatspec::{
    ConstraintPolicy, ConstraintRequest, FormatSpec, InitialReasoningState, ParserSeed, PlanError,
    PlanOptions, PromptContext, PromptOrigin, ReasoningIntent, RejectReason, ToolChoice,
    events::{Event, Piece, StreamingParser, testing::run},
    parser_after, parser_for, plan_constraints_with, spec_from_json,
    specs::BEAM,
    testing::{holding_schemas, plan_holding_schemas},
};
use formatspec_wire::TokenId;
use serde_json::{Number, Value, json};

const ORACLE: &str = include_str!("../testdata/beam_parse_oracle.json");

fn plan(
    tools: &str,
    choice: ToolChoice,
    schema: Option<&str>,
    active: bool,
) -> Result<formatspec::Constraints, PlanError> {
    plan_from(
        tools,
        choice,
        schema,
        active,
        PromptOrigin::CertifiedTemplate,
    )
}

fn plan_from(
    tools: &str,
    choice: ToolChoice,
    schema: Option<&str>,
    active: bool,
    origin: PromptOrigin,
) -> Result<formatspec::Constraints, PlanError> {
    let spec = spec_from_json(BEAM).expect("the shipped Beam document loads");
    plan_holding_schemas(
        &spec,
        &ConstraintRequest {
            tools_json: tools,
            tool_choice: choice,
            response_schema: schema,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: &[],
            origin,
            explicit_initial_state: active.then_some(InitialReasoningState::Active),
        },
    )
}

fn plan_under(
    tools: &str,
    choice: ToolChoice,
    parallel_tool_calls: bool,
    policy: ConstraintPolicy,
    origin: PromptOrigin,
) -> Result<formatspec::Constraints, PlanError> {
    let spec = spec_from_json(BEAM).expect("the shipped Beam document loads");
    plan_constraints_with(
        &spec,
        &ConstraintRequest {
            tools_json: tools,
            tool_choice: choice,
            response_schema: None,
            parallel_tool_calls,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: &[],
            origin,
            explicit_initial_state: None,
        },
        &PlanOptions::strict().with_tool_call_policy(policy),
    )
}

/// The reading a client assembles: reasoning, content, and each call's name
/// and arguments.
fn read(events: &[Event]) -> (String, String, Vec<(String, Value)>) {
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut calls: Vec<(String, String)> = Vec::new();
    for event in events {
        match event {
            Event::ReasoningDelta { text } => reasoning.push_str(text),
            Event::ContentDelta { text } => content.push_str(text),
            Event::ToolCallStart { .. } => calls.push(Default::default()),
            Event::ToolCallName { name, .. } => calls.last_mut().expect("started").0 = name.clone(),
            Event::ToolCallArgsDelta { text, .. } => {
                calls.last_mut().expect("started").1.push_str(text)
            }
            _ => {}
        }
    }
    let calls = calls
        .into_iter()
        .map(|(name, arguments)| {
            (
                name,
                serde_json::from_str(&arguments).expect("arguments are JSON"),
            )
        })
        .collect();
    (reasoning, content, calls)
}

fn integer(n: &Number) -> Option<i128> {
    n.as_i64()
        .map(i128::from)
        .or_else(|| n.as_u64().map(i128::from))
}

/// JSON equality with two integers compared exactly and any other numbers by
/// value, since Python and Rust spell the same float differently (`1e+16` and
/// `1e16`), and a float cannot tell apart integers past 2^53.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => match integer(x).zip(integer(y)) {
            Some((x, y)) => x == y,
            None => {
                x.to_string() == y.to_string()
                    || x.as_f64().zip(y.as_f64()).is_some_and(|(x, y)| x == y)
            }
        },
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y)
                    .all(|((kx, vx), (ky, vy))| kx == ky && same(vx, vy))
        }
        _ => a == b,
    }
}

fn pieces(case: &Value, streamed: bool) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut run = String::new();
    for piece in case["pieces"].as_array().expect("pieces") {
        match piece {
            Value::String(text) if streamed => out.push(Piece::Text { text: text.clone() }),
            Value::String(text) => run.push_str(text),
            _ => {
                if !run.is_empty() {
                    out.push(Piece::Text {
                        text: std::mem::take(&mut run),
                    });
                }
                let id = piece["id"].as_u64().expect("a terminator id");
                out.push(Piece::Special {
                    id: TokenId(u32::try_from(id).expect("u32")),
                });
            }
        }
    }
    if !run.is_empty() {
        out.push(Piece::Text { text: run });
    }
    out
}

/// A Harmony call reads each name once, from a tag that spells it between
/// quotes, so the plan reports a name no tag spells and a count that needs
/// two mandatory extras rather than holding a call the reader cannot return.
#[test]
fn the_plan_reports_what_a_harmony_call_cannot_read_back() {
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object",
        "properties": {"": {"type": "string"}, "city": {"type": "string"}},
        "required": ["city"],
        "minProperties": 3
    }}}])
    .to_string();
    let planned = plan(&tools, ToolChoice::Auto, None, false).expect("plans");
    let dropped: Vec<_> = planned
        .dropped
        .iter()
        .map(|dropped| (dropped.parameter.as_str(), dropped.keyword))
        .collect();
    assert_eq!(dropped, [("", "properties"), ("", "minProperties")]);
}

/// A union whose branches share a `$ref` would cost its branch count raised to
/// the depth bound to fold, so the plan stops before folding: a request that
/// promises nothing is served without a grammar, as before Beam had one, and
/// one that promises a call is refused. A call the walker reads with that
/// schema is read in time.
#[test]
fn a_union_that_fans_out_is_refused_before_the_fold() {
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object",
        "properties": {"x": {"$ref": "#/$defs/L"}},
        "$defs": {"L": {"anyOf": [{"$ref": "#/$defs/L"}, {"$ref": "#/$defs/L"},
            {"$ref": "#/$defs/L"}, {"$ref": "#/$defs/L"}]}}
    }}}])
    .to_string();
    let planned = plan(&tools, ToolChoice::Auto, None, false);
    assert!(served_without_a_grammar(&planned), "{planned:?}");
    assert!(refused_as_too_large(&plan(
        &tools,
        ToolChoice::Required,
        None,
        false
    )));
    let spec = spec_from_json(BEAM).expect("loads");
    let output = "<|channel|>analysis<|message|>t<|end|><|start|>assistant to=f<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"x\">\n1\n</rfl:parameter>";
    let parser = parser_for(&spec, &planned.expect("plans").seed).expect("parser");
    let (_, _, calls) = read(&run(
        parser,
        &[Piece::Text {
            text: output.into(),
        }],
    ));
    assert_eq!(calls, [("f".to_string(), json!({"x": "1"}))]);
}

fn plan_relaxed(tools: &str) -> Result<formatspec::Constraints, PlanError> {
    plan_options(tools, &holding_schemas(PlanOptions::relaxed()), None)
}

/// Whether a Beam request too large to fold was served as it was before Beam
/// had a grammar: no payload, every tool read leniently.
fn served_without_a_grammar(planned: &Result<formatspec::Constraints, PlanError>) -> bool {
    planned.as_ref().is_ok_and(|planned| {
        planned.payload.is_none()
            && planned
                .offered
                .iter()
                .all(|offered| offered.enforcement == formatspec::ToolEnforcement::None)
    })
}

fn refused_as_too_large(planned: &Result<formatspec::Constraints, PlanError>) -> bool {
    matches!(
        planned,
        Err(PlanError::Reject(RejectReason::ToolParameterSchema { .. }))
    )
}

fn plan_options(
    tools: &str,
    options: &PlanOptions,
    schema: Option<&str>,
) -> Result<formatspec::Constraints, PlanError> {
    let spec = spec_from_json(BEAM).expect("the shipped Beam document loads");
    plan_constraints_with(
        &spec,
        &ConstraintRequest {
            tools_json: tools,
            tool_choice: ToolChoice::Auto,
            response_schema: schema,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
        options,
    )
}

/// A tool too large to fold as declared, here a thousand-property definition
/// six hundred branches each copy, leaves a request that promises nothing
/// served without a grammar, under strict and relaxed options alike, and a
/// request that promises a call refused.
#[test]
fn a_tool_too_large_to_fold_is_served_without_a_grammar() {
    let wide: serde_json::Map<String, Value> = (0..1000)
        .map(|i| (format!("p{i}"), json!({"type": "string"})))
        .collect();
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object",
        "properties": {"x": {"anyOf": vec![json!({"$ref": "#/$defs/D"}); 600]}},
        "$defs": {"D": {"type": "object", "properties": wide}}
    }}}])
    .to_string();
    assert!(served_without_a_grammar(&plan(
        &tools,
        ToolChoice::Auto,
        None,
        false
    )));
    assert!(served_without_a_grammar(&plan_relaxed(&tools)));
    assert!(refused_as_too_large(&plan(
        &tools,
        ToolChoice::Required,
        None,
        false
    )));
}

/// Tool schemas too heavy to fold are refused before any pass reads them,
/// so a request that promises nothing is served without a grammar, as before
/// Beam had one, and one that promises a call is refused.
#[test]
fn a_schema_past_the_limit_is_served_without_a_grammar() {
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"x": {"enum": vec![0; 1_100_000]}}
    }}}])
    .to_string();
    assert!(served_without_a_grammar(&plan(
        &tools,
        ToolChoice::Auto,
        None,
        false
    )));
    assert!(served_without_a_grammar(&plan_relaxed(&tools)));
    assert!(refused_as_too_large(&plan(
        &tools,
        ToolChoice::Required,
        None,
        false
    )));
}

/// The open re-plan after an engine or frame failure serves a request that
/// promises nothing without a grammar, and opens every copy of a tool declared
/// twice for one that promises a strict tool, so the grammar holds no copy of
/// the schema the first plan could not fold.
#[test]
fn the_open_replan_opens_every_copy_of_a_tool() {
    let copies = |strict: bool| {
        let copy = json!({"type": "function", "function": {"name": "f", "strict": strict,
            "parameters": {"type": "object", "properties": {"x": {"type": "integer", "minimum": 1}}}}});
        json!([copy, copy]).to_string()
    };
    let open = PlanOptions::relaxed()
        .with_open_tools()
        .with_tool_call_policy(ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported);
    assert!(served_without_a_grammar(&plan_options(
        &copies(false),
        &open,
        None
    )));
    let opened = plan_options(&copies(true), &open, None).expect("re-plans");
    assert_eq!(opened.relaxed.len(), 2, "{:?}", opened.relaxed);
    let wire = opened
        .payload
        .expect("a grammar")
        .to_wire()
        .expect("the grammar encodes");
    assert!(
        !wire.contains("minimum"),
        "no copy keeps the declared schema"
    );
}

/// The open re-plan replaces a tool's schema with its opened one, so it does
/// not charge the schema it replaces: a strict tool the first plan refused as
/// too large to fold is served opened.
#[test]
fn the_open_replan_does_not_charge_the_schema_it_replaces() {
    let wide: serde_json::Map<String, Value> = (0..1000)
        .map(|i| (format!("p{i}"), json!({"type": "string"})))
        .collect();
    let tools = json!([{"type": "function", "function": {"name": "f", "strict": true,
    "parameters": {
        "type": "object",
        "properties": {"x": {"anyOf": vec![json!({"$ref": "#/$defs/D"}); 600]}},
        "$defs": {"D": {"type": "object", "properties": wide}}
    }}}])
    .to_string();
    let rejecting = ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported;
    assert!(refused_as_too_large(&plan_options(
        &tools,
        &PlanOptions::relaxed().with_tool_call_policy(rejecting),
        None
    )));
    let opened = plan_options(
        &tools,
        &PlanOptions::relaxed()
            .with_open_tools()
            .with_tool_call_policy(rejecting),
        None,
    )
    .expect("re-plans");
    assert!(opened.payload.is_some(), "the opened tool keeps a grammar");
    assert_eq!(opened.relaxed.len(), 1, "{:?}", opened.relaxed);
}

/// The budget charges the schema the fold spells: a name no tag spells is
/// dropped first, so the extra tag it kept from being counted is charged once
/// per extra the count allows.
#[test]
fn the_budget_charges_extras_after_unspellable_names_go() {
    let wide: serde_json::Map<String, Value> = (0..10_000)
        .map(|i| (format!("p{i}"), json!({"type": "string"})))
        .collect();
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object",
        "properties": {"\"q": {"type": "string"}},
        "additionalProperties": {"$ref": "#/$defs/D"},
        "maxProperties": 32,
        "$defs": {"D": {"type": "object", "properties": wide}}
    }}}])
    .to_string();
    assert!(refused_as_too_large(&plan(
        &tools,
        ToolChoice::Required,
        None,
        false
    )));
}

/// Nested `$id`s around a large value would copy it into every reference
/// index the plan builds, so the plan charges that before building one.
#[test]
fn nested_ids_are_charged_before_any_index() {
    let mut nested = json!({"blob": vec![0; 20_000]});
    for level in 0..60 {
        nested = json!({"$id": format!("a://x/{level}"), "p": nested});
    }
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"v": nested}
    }}}])
    .to_string();
    assert!(served_without_a_grammar(&plan_relaxed(&tools)));
    assert!(refused_as_too_large(&plan(
        &tools,
        ToolChoice::Required,
        None,
        false
    )));
}

/// The fold writes a tag per parameter whatever its schema costs, so a tool
/// with very many parameters overdraws the budget even when each is `{}`.
#[test]
fn the_tags_around_many_parameters_are_charged() {
    let properties: serde_json::Map<String, Value> = (0..10_000)
        .rev()
        .map(|i| (format!("p{i}"), json!({})))
        .collect();
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": properties
    }}}])
    .to_string();
    assert!(served_without_a_grammar(&plan_relaxed(&tools)));
    assert!(refused_as_too_large(&plan(
        &tools,
        ToolChoice::Required,
        None,
        false
    )));
}

/// A long string costs what copying it costs, so a large description every
/// value copies in overdraws the budget though it is one node.
#[test]
fn a_long_string_is_charged_by_its_bytes() {
    let properties: serde_json::Map<String, Value> = (0..100)
        .rev()
        .map(|i| (format!("p{i}"), json!({"$ref": "#/$defs/D"})))
        .collect();
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object",
        "properties": properties,
        "$defs": {"D": {"type": "integer", "description": "x".repeat(1 << 20)}}
    }}}])
    .to_string();
    assert!(refused_as_too_large(&plan(
        &tools,
        ToolChoice::Required,
        None,
        false
    )));
}

/// A JSON value copies in only the definitions it reaches, so a definition
/// nothing reaches costs the grammar nothing, however many values there are.
#[test]
fn a_value_copies_only_the_definitions_it_reaches() {
    let unused: serde_json::Map<String, Value> = (0..2000)
        .map(|i| (format!("unused{i}"), json!({"type": "integer"})))
        .collect();
    let mut properties: serde_json::Map<String, Value> = (0..2000)
        .rev()
        .map(|i| (format!("n{i}"), json!({"type": "integer"})))
        .collect();
    properties.insert("used".into(), json!({"$ref": "#/$defs/Used"}));
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object",
        "properties": properties,
        "$defs": {
            "Used": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Next"}}},
            "Next": {"type": "integer"},
            "Unused": {"type": "object", "properties": unused}
        }
    }}}])
    .to_string();
    let planned = plan(&tools, ToolChoice::Auto, None, false).expect("plans");
    let wire = planned
        .payload
        .expect("a grammar")
        .to_wire()
        .expect("the grammar encodes");
    assert!(wire.contains("Next"), "the used chain is kept");
    assert!(
        !wire.contains("unused0"),
        "an unreached definition is not copied"
    );
}

/// A call no grammar held reads as the reference reads loose text, by each
/// property's `type` alone: an untyped enum stays text, as vLLM keeps it.
#[test]
fn a_call_no_grammar_held_reads_as_the_reference() {
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"pick": {"enum": [1, 2]}, "n": {"type": "integer"}}
    }}}])
    .to_string();
    let spec = spec_from_json(BEAM).expect("loads");
    let planned = plan_from(
        &tools,
        ToolChoice::Auto,
        None,
        false,
        PromptOrigin::Pretokenized,
    )
    .expect("plans");
    let output = "<|channel|>analysis<|message|>t<|end|><|start|>assistant to=f<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"pick\">\n1\n</rfl:parameter>\n<rfl:parameter name=\"n\">\n2\n</rfl:parameter>";
    let parser = parser_for(&spec, &planned.seed).expect("parser");
    let (_, _, calls) = read(&run(
        parser,
        &[Piece::Text {
            text: output.into(),
        }],
    ));
    assert_eq!(calls, [("f".to_string(), json!({"pick": "1", "n": 2}))]);
}

/// The oracle cases whose calls the walker reads differently from vLLM on
/// purpose, with its own reading of their arguments. An untyped `enum` or
/// `const` is typed by its values, as the grammar spells it, so a value the
/// grammar held to a number reads back as one; vLLM reads only `type` and
/// keeps the text, which breaks the schema it was held to.
const DEPARTURES: [(&str, &str); 1] = [(
    "tool/u64_and_untyped_enum",
    r#"[["tally", "{\"total\": 18446744073709551615, \"pick\": 1}"]]"#,
)];

#[test]
fn every_case_reads_as_vllm_reads_it() {
    let oracle: Value = serde_json::from_str(ORACLE).expect("the oracle is JSON");
    let spec = spec_from_json(BEAM).expect("the shipped Beam document loads");
    let cases = oracle["cases"].as_array().expect("cases");
    let mut failures = Vec::new();
    for case in cases {
        let id = case["id"].as_str().expect("id");
        let tools = case["tools"]
            .as_str()
            .map_or_else(|| "[]".to_string(), |key| oracle["tools"][key].to_string());
        let planned = plan(
            &tools,
            ToolChoice::Auto,
            None,
            case["reasoning_active"] == true,
        )
        .unwrap_or_else(|error| panic!("{id}: {error}"));
        let expect = &case["expect"];
        let departed = DEPARTURES
            .iter()
            .find(|(departed, _)| *departed == id)
            .map(|(_, calls)| serde_json::from_str::<Value>(calls).expect("JSON"));
        let calls: Vec<(String, Value)> = departed
            .as_ref()
            .unwrap_or(&expect["tool_calls"])
            .as_array()
            .expect("tool_calls")
            .iter()
            .map(|call| {
                let arguments = call[1].as_str().expect("arguments");
                (
                    call[0].as_str().expect("name").to_string(),
                    serde_json::from_str(arguments).expect("JSON"),
                )
            })
            .collect();
        for streamed in [false, true] {
            let parser = parser_for(&spec, &planned.seed).expect("the Beam surface has a parser");
            let (reasoning, content, got) = read(&run(parser, &pieces(case, streamed)));
            let calls_match = got.len() == calls.len()
                && got
                    .iter()
                    .zip(&calls)
                    .all(|(g, e)| g.0 == e.0 && same(&g.1, &e.1));
            if reasoning != expect["reasoning"] || content != expect["content"] || !calls_match {
                failures.push(format!(
                    "{id} (streamed: {streamed}): got {reasoning:?} / {content:?} / {got:?}, vLLM {expect}"
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

const WEATHER: &str = r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#;
const STRICT_WEATHER: &str = r#"[{"type":"function","function":{"name":"get_weather","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#;

/// A prompt rendered from the template ends at the message start, so every
/// request, with or without tools and a `response_format`, plans a grammar
/// that holds the turn from its first token.
#[test]
fn a_rendered_prompt_plans_a_grammar_from_the_first_token() {
    let schema = r#"{"type":"object"}"#;
    for origin in [
        PromptOrigin::CertifiedTemplate,
        PromptOrigin::CustomTemplate,
    ] {
        for (tools, choice, schema) in [
            ("[]", ToolChoice::Auto, None),
            (WEATHER, ToolChoice::Auto, None),
            (STRICT_WEATHER, ToolChoice::Auto, None),
            ("[]", ToolChoice::Auto, Some(schema)),
            (WEATHER, ToolChoice::Auto, Some(schema)),
            (WEATHER, ToolChoice::Required, None),
            (WEATHER, ToolChoice::Named("get_weather".into()), None),
            (WEATHER, ToolChoice::None, None),
            (STRICT_WEATHER, ToolChoice::None, None),
        ] {
            let planned = plan_from(tools, choice.clone(), schema, false, origin)
                .unwrap_or_else(|error| panic!("{origin:?} {choice:?}: {error}"));
            let payload = planned.payload.expect("a grammar");
            assert!(payload.gate().is_immediate(), "{origin:?} {choice:?}");
            assert_eq!(planned.seed.initial_state, InitialReasoningState::Inactive);
        }
    }
}

/// The stop ids end the turn only where the grammar is complete, so the
/// grammar names neither: a token node would make one a grammar token that
/// text could spell.
#[test]
fn the_grammar_names_no_stop_id() {
    let planned = plan(WEATHER, ToolChoice::Auto, None, false).expect("plans");
    let grammar = planned
        .payload
        .expect("a grammar")
        .to_wire()
        .expect("encodes");
    assert!(!grammar.contains(r#""type":"token""#), "{grammar}");
}

/// No id marks which message a pretokenized prompt left open, so its output
/// is read, not constrained: a request plans no grammar, and one that asks for
/// what only a grammar could guarantee is refused rather than served without
/// it.
#[test]
fn a_pretokenized_prompt_is_read_not_constrained() {
    let pretokenized = |tools, choice: &ToolChoice, schema| {
        plan_from(
            tools,
            choice.clone(),
            schema,
            false,
            PromptOrigin::Pretokenized,
        )
    };
    for (tools, choice) in [
        (WEATHER, ToolChoice::Auto),
        (WEATHER, ToolChoice::None),
        (STRICT_WEATHER, ToolChoice::None),
        ("[]", ToolChoice::Auto),
    ] {
        let planned = pretokenized(tools, &choice, None).expect("plans");
        assert!(planned.payload.is_none(), "{choice:?}");
        assert_eq!(planned.seed.initial_state, InitialReasoningState::Inactive);
    }
    let schema = r#"{"type":"object"}"#;
    for (tools, choice, schema, guarantee) in [
        ("[]", ToolChoice::Auto, Some(schema), "response_format"),
        (WEATHER, ToolChoice::Auto, Some(schema), "response_format"),
        (
            WEATHER,
            ToolChoice::Required,
            None,
            "tool_choice \"required\"",
        ),
        (
            WEATHER,
            ToolChoice::Named("get_weather".into()),
            None,
            "a named tool_choice",
        ),
    ] {
        assert_eq!(
            pretokenized(tools, &choice, schema).err(),
            Some(PlanError::Reject(RejectReason::NeedsConstrainedDecoding(
                guarantee
            ))),
            "{choice:?}"
        );
    }
}

/// On a rendered prompt every policy but `force_unconstrained` folds the
/// tools into the grammar. On a pretokenized one, under a best-effort policy
/// a strict tool is served with what the grammar holds, which there is
/// nothing; only a policy that rejects what it cannot hold refuses it.
#[test]
fn a_strict_tool_is_refused_only_unconstrained_under_a_rejecting_policy() {
    for policy in ConstraintPolicy::ALL {
        for (tools, requested) in [(WEATHER, None), (STRICT_WEATHER, Some(true))] {
            let rendered = plan_under(
                tools,
                ToolChoice::Auto,
                true,
                policy,
                PromptOrigin::CertifiedTemplate,
            )
            .unwrap_or_else(|error| panic!("{policy}: {error}"));
            assert_eq!(
                rendered.payload.is_some(),
                policy != ConstraintPolicy::ForceUnconstrained,
                "{policy} {requested:?}"
            );
            let planned = plan_under(
                tools,
                ToolChoice::Auto,
                true,
                policy,
                PromptOrigin::Pretokenized,
            );
            if policy.resolve_strict(requested) && policy.reject_unsupported() {
                assert_eq!(
                    planned.err(),
                    Some(PlanError::Reject(RejectReason::NeedsConstrainedDecoding(
                        "a strict tool"
                    ))),
                    "{policy} {requested:?}"
                );
            } else {
                let planned = planned.unwrap_or_else(|error| panic!("{policy}: {error}"));
                assert!(planned.payload.is_none(), "{policy} {requested:?}");
            }
        }
    }
}

/// Only a grammar holds a turn to one call. A rendered prompt plans one; a
/// pretokenized prompt that offers a tool and asks for at most one is
/// refused. With no tool to call, or under `force_unconstrained`, there is
/// nothing to hold, though a rendered prompt still holds a declared tool
/// uncalled under `none`.
#[test]
fn a_single_call_is_held_by_the_grammar() {
    let tools = r#"[{"type":"function","function":{"name":"f"}}]"#;
    let rendered = plan_under(
        tools,
        ToolChoice::Auto,
        false,
        formatspec::DEFAULT_TOOL_CALL_POLICY,
        PromptOrigin::CertifiedTemplate,
    )
    .expect("plans");
    assert!(rendered.payload.is_some());
    assert_eq!(
        plan_under(
            tools,
            ToolChoice::Auto,
            false,
            formatspec::DEFAULT_TOOL_CALL_POLICY,
            PromptOrigin::Pretokenized
        )
        .err(),
        Some(PlanError::Reject(RejectReason::NeedsConstrainedDecoding(
            "parallel_tool_calls: false"
        )))
    );
    for (tools, choice, policy, rendered_grammar) in [
        (
            "[]",
            ToolChoice::Auto,
            formatspec::DEFAULT_TOOL_CALL_POLICY,
            true,
        ),
        (
            tools,
            ToolChoice::None,
            formatspec::DEFAULT_TOOL_CALL_POLICY,
            true,
        ),
        (
            tools,
            ToolChoice::Auto,
            ConstraintPolicy::ForceUnconstrained,
            false,
        ),
        (
            tools,
            ToolChoice::None,
            ConstraintPolicy::ForceUnconstrained,
            false,
        ),
    ] {
        for (origin, grammar) in [
            (PromptOrigin::CertifiedTemplate, rendered_grammar),
            (PromptOrigin::Pretokenized, false),
        ] {
            let planned = plan_under(tools, choice.clone(), false, policy, origin)
                .unwrap_or_else(|error| panic!("{choice:?} {policy:?}: {error}"));
            assert_eq!(
                planned.payload.is_some(),
                grammar,
                "{choice:?} {policy:?} {origin:?}"
            );
        }
    }
}

/// The output read whole, and streamed a character at a time.
fn whole_and_streamed(output: &str) -> [Vec<Piece>; 2] {
    [
        vec![Piece::Text {
            text: output.into(),
        }],
        output
            .chars()
            .map(|c| Piece::Text { text: c.into() })
            .collect(),
    ]
}

/// The parser for an output that continues `prompt`, each of whose
/// characters stands in for a token, and the windows it decoded.
fn after(
    spec: &FormatSpec,
    seed: &ParserSeed,
    prompt: &str,
) -> (Box<dyn StreamingParser>, Vec<usize>) {
    let chars: Vec<char> = prompt.chars().collect();
    let mut windows = Vec::new();
    let parser = parser_after(spec, seed, chars.len(), |tokens| {
        windows.push(tokens);
        chars[chars.len() - tokens..].iter().collect()
    })
    .expect("the Beam surface has a parser");
    (parser, windows)
}

/// A prompt that prefills past the message start leaves that message open,
/// and the output continues it, as vLLM continues the prompt it reads as its
/// prefix (each expectation below is what vLLM read). Nothing the prompt
/// wrote is emitted, but a call it began is read whole. Where vLLM drops the
/// output of a prompt with no assistant turn, the walker answers with it, as
/// MAX's Python Beam parser does.
#[test]
fn the_output_continues_the_message_the_prompt_left_open() {
    const USER: &str = "<|start|>user<|message|>hi<|end|>";
    const CALL: &str = "<|start|>assistant to=f<|channel|>analysis <|constrain|>xml<|message|>";
    const BODY: &str = "<rfl:parameter name=\"k\">\nv\n</rfl:parameter><|call|>";
    let tools = r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"k":{"type":"string"}}}}}]"#;
    let spec = spec_from_json(BEAM).expect("loads");
    let call = |value: &str| vec![("f".to_string(), json!({ "k": value }))];
    // Prefills that leave the message start far behind the prompt's end.
    let long = "x".repeat(5000);
    let cases = [
        (
            tools,
            format!("{USER}<|start|>assistant"),
            "<|channel|>final<|message|>Hello",
            ("", "Hello", vec![]),
        ),
        (
            tools,
            format!("{USER}<|start|>assistant<|channel|>final<|message|>"),
            "Hello",
            ("", "Hello", vec![]),
        ),
        (
            tools,
            format!("{USER}<|start|>assistant<|channel|>final<|message|>Pre"),
            "fix",
            ("", "fix", vec![]),
        ),
        (
            tools,
            format!("{USER}<|start|>assistant<|channel|>final"),
            "<|message|>Hello",
            ("", "Hello", vec![]),
        ),
        (
            tools,
            format!("{USER}<|start|>assistant<|channel|>analysis<|message|>"),
            "think<|end|><|start|>assistant<|channel|>final<|message|>hi",
            ("think", "hi", vec![]),
        ),
        (
            tools,
            format!("{USER}<|start|>assistant<|channel|>analysis<|message|>t<|end|>"),
            "more<|end|><|start|>assistant<|channel|>final<|message|>hi",
            ("more", "hi", vec![]),
        ),
        (
            tools,
            format!("{USER}<|start|>assistant<|channel|>analysis<|message|>{long}"),
            "more<|end|><|start|>assistant<|channel|>final<|message|>hi",
            ("more", "hi", vec![]),
        ),
        (tools, format!("{USER}{CALL}"), BODY, ("", "", call("v"))),
        (
            tools,
            format!("{USER}{CALL}<rfl:parameter name=\"k\">\n"),
            "v\n</rfl:parameter><|call|>",
            ("", "", call("v")),
        ),
        (
            tools,
            format!("{USER}{CALL}<rfl:parameter name=\"k\">\n{long}"),
            "\n</rfl:parameter><|call|>",
            ("", "", call(&long)),
        ),
        ("[]", format!("{USER}{CALL}"), BODY, ("", BODY, vec![])),
        (tools, USER.to_string(), "Hello", ("", "Hello", vec![])),
        (
            tools,
            "Once upon a time".to_string(),
            " there was",
            ("", " there was", vec![]),
        ),
    ];
    for (tools, prompt, output, (reasoning, content, calls)) in cases {
        let planned = plan(tools, ToolChoice::Auto, None, false).expect("plans");
        for pieces in whole_and_streamed(output) {
            let (parser, _) = after(&spec, &planned.seed, &prompt);
            assert_eq!(
                read(&run(parser, &pieces)),
                (reasoning.to_string(), content.to_string(), calls.clone()),
                "{:?} then {output:?}",
                &prompt[..prompt.len().min(120)]
            );
        }
    }
}

/// The prompt is decoded back only as far as its last message start: one
/// window when it ends in the generation prompt, more behind a long prefill,
/// and the whole prompt when it has no assistant turn.
#[test]
fn the_prompt_is_decoded_back_to_its_last_message_start() {
    let spec = spec_from_json(BEAM).expect("loads");
    let planned = plan("[]", ToolChoice::Auto, None, false).expect("plans");
    let filler = "x".repeat(10_000);
    let prefilled = format!("<|start|>assistant<|channel|>final<|message|>{filler}");
    for (prompt, windows) in [
        (format!("{filler}<|start|>assistant"), vec![512]),
        (prefilled.clone(), vec![512, 4096, prefilled.len()]),
        (filler.clone(), vec![512, 4096, filler.len()]),
    ] {
        assert_eq!(after(&spec, &planned.seed, &prompt).1, windows);
    }
}

/// With calls unread, a call passes through as content as the output wrote
/// it, so one the output stopped in at `<|end|>` gains no message start.
/// vLLM completes that close and passes `<|start|>assistant` through, text
/// the model never wrote; the walker departs from it here on purpose.
#[test]
fn an_unread_call_cut_off_at_its_end_marker_gains_no_text() {
    let spec = spec_from_json(BEAM).expect("loads");
    let planned = plan("[]", ToolChoice::Auto, None, false).expect("plans");
    let call = " to=f<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"k\">\nv\n</rfl:parameter><|end|>";
    let output = format!("<|channel|>analysis<|message|>t<|end|><|start|>assistant{call}");
    for pieces in whole_and_streamed(&output) {
        let parser = parser_for(&spec, &planned.seed).expect("parser");
        assert_eq!(
            read(&run(parser, &pieces)),
            ("t".to_string(), call.to_string(), vec![])
        );
    }
}

/// A call the output stopped inside is reported, as vLLM reports it, but
/// flagged partial; one its call close ended is whole, and one an answer's
/// terminator ended is not.
#[test]
fn only_a_cut_off_call_is_partial() {
    let tools = r#"[{"type":"function","function":{"name":"f"}}]"#;
    let planned = plan(tools, ToolChoice::Auto, None, false).expect("plans");
    let spec = spec_from_json(BEAM).expect("loads");
    let text = Piece::Text {
        text: "<|channel|>analysis<|message|>t<|end|><|start|>assistant to=f<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"a\">\nx\n</rfl:parameter>".into(),
    };
    for (pieces, partial) in [
        (
            vec![
                text.clone(),
                Piece::Special {
                    id: TokenId(151_675),
                },
            ],
            false,
        ),
        (
            vec![
                text.clone(),
                Piece::Special {
                    id: TokenId(151_674),
                },
            ],
            true,
        ),
        (vec![text], true),
    ] {
        let events = run(parser_for(&spec, &planned.seed).expect("parser"), &pieces);
        let ends: Vec<bool> = events
            .iter()
            .filter_map(|e| match e {
                Event::ToolCallEnd { partial, .. } => Some(*partial),
                _ => None,
            })
            .collect();
        assert_eq!(ends, [partial]);
    }
}
