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

//! What a Qwen tool call's arguments come back as, from the front door to the
//! parser, over the bytes the chat template really writes.
//!
//! Every fixture here is built by [`call_frame`] and [`wire_value`] from the
//! template's own two rules rather than typed by hand, because a fixture that
//! spells a frame the template cannot produce proves nothing however green it
//! is. The property each case asserts is a round trip: declare a tool, hand the
//! template a set of arguments, and get those same arguments back.

use formatspec::{
    ConstraintRequest, Constraints, FormatSpec, GuardedParameter, InitialReasoningState,
    ParserSeed, PlanError, ReasoningIntent, ReasoningMode, RejectReason, SchemaPlanCause,
    SchemaPlanError, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, spec_from_json,
    specs::{MIMO_V2, QWEN3_5},
    testing::{certified_prompt, plan_holding_schemas},
};
use serde_json::{Value, json};

fn wire_value(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// One call frame, per the chat template's lines 128-143: `<tool_call>\n
/// <function=NAME>\n`, then `<parameter=KEY>\n` VALUE `\n</parameter>\n` per
/// argument, then `</function>\n</tool_call>`.
fn call_frame(name: &str, arguments: &Value) -> String {
    let mut frame = format!("<tool_call>\n<function={name}>\n");
    for (key, value) in arguments.as_object().expect("arguments are an object") {
        frame.push_str(&format!(
            "<parameter={key}>\n{}\n</parameter>\n",
            wire_value(value)
        ));
    }
    frame.push_str("</function>\n</tool_call>");
    frame
}

fn qwen() -> FormatSpec {
    spec_from_json(QWEN3_5).expect("the shipped Qwen 3.5 spec loads")
}

fn planned(
    spec: &FormatSpec,
    tools: &Value,
    tool_choice: ToolChoice,
) -> Result<Constraints, String> {
    plan_holding_schemas(
        spec,
        &ConstraintRequest {
            tools_json: &tools.to_string(),
            tool_choice,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Off,
        },
        &certified_prompt(),
    )
    .map_err(|error| error.to_string())
}

fn plan(spec: &FormatSpec, tools: &Value) -> Constraints {
    planned(spec, tools, ToolChoice::Auto).expect("the front door plans this request")
}

fn tools_declaring(name: &str, parameters: &Value) -> Value {
    json!([{"type": "function", "function": {"name": name, "parameters": parameters}}])
}

fn plan_error(parameters: &Value) -> String {
    planned(&qwen(), &tools_declaring("f", parameters), ToolChoice::Auto)
        .expect_err("this schema is refused")
}

fn raw_call(spec: &FormatSpec, constraints: &Constraints, text: &str) -> (Option<String>, bool) {
    let parser = parser_for(spec, &constraints.seed).expect("the Qwen spec has a parser");
    let events = run(
        parser,
        &[Piece::Text {
            text: text.to_string(),
        }],
    );
    let mut arguments = None;
    let mut partial = false;
    for event in &events {
        match event {
            Event::ToolCallArgsDelta { text, .. } => {
                arguments.get_or_insert_with(String::new).push_str(text);
            }
            Event::ToolCallEnd {
                partial: closed, ..
            } => partial = *closed,
            _ => {}
        }
    }
    (arguments, partial)
}

fn calls_from_pieces(
    spec: &FormatSpec,
    constraints: &Constraints,
    pieces: &[Piece],
) -> Vec<(String, Value, bool)> {
    let parser = parser_for(spec, &constraints.seed).expect("the Qwen spec has a parser");
    let events = run(parser, pieces);
    let mut out: Vec<(String, Value, bool)> = Vec::new();
    for event in &events {
        match event {
            Event::ToolCallStart { .. } => out.push((String::new(), json!({}), false)),
            Event::ToolCallName { name, .. } => {
                out.last_mut().expect("a name follows a start").0 = name.clone();
            }
            Event::ToolCallArgsDelta { text, .. } => {
                out.last_mut().expect("args follow a start").1 = serde_json::from_str(text)
                    .unwrap_or_else(|error| {
                        panic!("arguments {text:?} are not JSON: {error}");
                    });
            }
            Event::ToolCallEnd { partial, .. } => {
                out.last_mut().expect("an end follows a start").2 = *partial;
            }
            _ => {}
        }
    }
    out
}

fn calls(spec: &FormatSpec, constraints: &Constraints, text: &str) -> Vec<(String, Value, bool)> {
    calls_from_pieces(
        spec,
        constraints,
        &[Piece::Text {
            text: text.to_string(),
        }],
    )
}

/// The one call in `text`, asserting it closed cleanly.
fn one_call(spec: &FormatSpec, constraints: &Constraints, text: &str) -> (String, Value) {
    let mut calls = calls(spec, constraints, text);
    assert_eq!(calls.len(), 1, "expected exactly one call: {calls:?}");
    let (name, arguments, partial) = calls.remove(0);
    assert!(!partial, "the call must close cleanly: {arguments}");
    (name, arguments)
}

fn per_character(text: &str) -> Vec<Piece> {
    text.chars()
        .map(|character| Piece::Text {
            text: character.to_string(),
        })
        .collect()
}

fn content_text(events: &[Event]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            Event::ContentDelta { text } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

/// Declare `parameters`, write `arguments` through the template, and return what
/// the parser read back.
fn round_trip(parameters: &Value, arguments: &Value) -> Value {
    let spec = qwen();
    let constraints = plan(&spec, &tools_declaring("f", parameters));
    let (name, recovered) = one_call(&spec, &constraints, &call_frame("f", arguments));
    assert_eq!(name, "f");
    recovered
}

/// A closed object declaring every property a string.
fn all_strings(names: &[&str]) -> Value {
    let properties: serde_json::Map<String, Value> = names
        .iter()
        .map(|name| ((*name).to_string(), json!({"type": "string"})))
        .collect();
    json!({"type": "object", "properties": properties, "additionalProperties": false})
}

#[test]
fn a_string_declared_parameter_holding_digits_stays_a_string() {
    let arguments = json!({"account_id": "123", "flag": "true"});
    assert_eq!(
        round_trip(&all_strings(&["account_id", "flag"]), &arguments),
        arguments
    );
}

#[test]
fn a_string_survives_every_spelling_a_scalar_could_claim() {
    let names = [
        "digits",
        "float",
        "yes",
        "python_yes",
        "nothing",
        "document",
    ];
    let arguments = json!({
        "digits": "007",
        "float": "1.5",
        "yes": "true",
        "python_yes": "True",
        "nothing": "null",
        "document": "{\"k\": 1}"
    });
    assert_eq!(round_trip(&all_strings(&names), &arguments), arguments);
}

#[test]
fn declared_json_property_names_do_not_need_to_look_like_identifiers() {
    let names = ["", "2fa code", "city.name", "café", "payload$", "<", "\t"];
    let arguments = json!({
        "": "empty",
        "2fa code": "123",
        "city.name": "Paris",
        "café": "open",
        "payload$": "7",
        "<": "less",
        "\t": "tab"
    });
    assert_eq!(round_trip(&all_strings(&names), &arguments), arguments);

    let required_only = json!({
        "type": "object",
        "required": ["2fa code"],
        "additionalProperties": {"type": "integer"}
    });
    assert_eq!(
        round_trip(&required_only, &json!({"2fa code": 7})),
        json!({"2fa code": 7})
    );
}

#[test]
fn parameter_names_that_break_the_tag_or_grammar_are_refused() {
    for name in [">", "\"", "\\", "\n", "\0"] {
        let message = plan_error(&all_strings(&[name]));
        assert!(message.contains("cannot be spelled in a parameter tag"));
    }
}

#[test]
fn declared_scalars_read_back_as_themselves() {
    let parameters = json!({
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "ratio": {"type": "number"},
            "enabled": {"type": "boolean"},
            "absent": {"type": "null"}
        },
        "additionalProperties": false
    });
    let arguments = json!({"count": 7, "ratio": 0.5, "enabled": true, "absent": null});
    assert_eq!(round_trip(&parameters, &arguments), arguments);
}

#[test]
fn arrays_and_nested_objects_read_back_whole() {
    let parameters = json!({
        "type": "object",
        "properties": {
            "tags": {"type": "array", "items": {"type": "string"}},
            "where": {
                "type": "object",
                "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}}
            }
        },
        "additionalProperties": false
    });
    let arguments = json!({"tags": ["a", "b"], "where": {"lat": 1.5, "lon": -2.0}});
    assert_eq!(round_trip(&parameters, &arguments), arguments);
}

#[test]
fn an_enum_member_reads_back_as_its_declared_value() {
    let parameters = json!({
        "type": "object",
        "properties": {"colour": {"enum": ["red", "blue"]}},
        "additionalProperties": false
    });
    let arguments = json!({"colour": "red"});
    assert_eq!(round_trip(&parameters, &arguments), arguments);
}

#[test]
fn an_integral_const_or_enum_spelled_with_a_decimal_or_exponent_reads_back() {
    for (property, token) in [
        (r#"{"type":"integer","const":1.0}"#, "1.0"),
        (r#"{"type":"integer","enum":[1e3]}"#, "1e3"),
    ] {
        let parameters: Value = serde_json::from_str(&format!(
            r#"{{"type":"object","properties":{{"count":{property}}},"additionalProperties":false}}"#
        ))
        .expect("schema is JSON");
        let arguments: Value =
            serde_json::from_str(&format!(r#"{{"count":{token}}}"#)).expect("arguments are JSON");
        assert_eq!(round_trip(&parameters, &arguments), arguments, "{token}");
    }
}

#[test]
fn a_string_keeps_its_own_newlines_and_its_own_blanks() {
    let names = ["note", "empty", "space"];
    let arguments = json!({"note": "line one\nline two", "empty": "", "space": " "});
    assert_eq!(round_trip(&all_strings(&names), &arguments), arguments);
}

/// Containers whose strings and keys spell the close literal: a key pattern
/// below the tag admits such a key, so the reader must take the container as
/// one balanced value rather than stop at the first close literal.
fn close_literal_containers() -> (Value, Value) {
    let keyed = json!({"type": "object", "patternProperties": {"^.*$": {"type": "string"}}});
    let parameters = json!({
        "type": "object",
        "properties": {
            "tags": {"type": "array", "items": {"type": "string"}},
            "m": keyed.clone(),
            "rows": {"type": "array", "items": keyed}
        },
        "additionalProperties": false
    });
    let arguments = json!({
        "tags": ["</parameter>", "plain"],
        "m": {"</parameter>": "x"},
        "rows": [{"</parameter>\n</function>": "</tool_call>"}]
    });
    (parameters, arguments)
}

#[test]
fn a_container_may_hold_the_parameter_close_literal() {
    let (parameters, arguments) = close_literal_containers();
    assert_eq!(round_trip(&parameters, &arguments), arguments);
}

#[test]
fn a_streamed_container_may_hold_the_parameter_close_literal() {
    let spec = qwen();
    let (parameters, arguments) = close_literal_containers();
    let constraints = plan(&spec, &tools_declaring("f", &parameters));
    let pieces: Vec<_> = call_frame("f", &arguments)
        .chars()
        .map(|character| Piece::Text {
            text: character.to_string(),
        })
        .collect();

    assert_eq!(
        calls_from_pieces(&spec, &constraints, &pieces),
        vec![("f".to_string(), arguments, false)]
    );
}

/// A string arm may write text that opens with a balanced container and goes
/// on past it. The grammar ends that raw string at its first close literal, so
/// the reader must too, whole or streamed, instead of waiting for a close that
/// never follows the container.
#[test]
fn a_string_that_opens_with_a_container_ends_at_its_first_close_literal() {
    let spec = qwen();
    for schema in [
        json!({}),
        json!({"anyOf": [{"type": "string"}, {"type": "object"}]}),
        json!({"anyOf": [{"type": "string"}, {"type": "array"}]}),
    ] {
        let parameters = json!({
            "type": "object",
            "properties": {"v": schema},
            "additionalProperties": false
        });
        let constraints = plan(&spec, &tools_declaring("f", &parameters));
        for value in [r#"{"a": 1} trailing text"#, r#"[1, 2] and more"#] {
            let arguments = json!({"v": value});
            let frame = call_frame("f", &arguments);
            let expected = vec![("f".to_string(), arguments.clone(), false)];
            assert_eq!(
                calls(&spec, &constraints, &frame),
                expected,
                "{schema} {value}"
            );
            assert_eq!(
                calls_from_pieces(&spec, &constraints, &per_character(&frame)),
                expected,
                "streamed {schema} {value}"
            );
        }
    }
}

/// Until the text after a balanced container rules its close out, a streamed
/// container may still be the whole value, so its inner close literal must not
/// end the parameter early.
#[test]
fn a_streamed_container_waits_for_its_own_close_before_falling_back() {
    let spec = qwen();
    let parameters = json!({
        "type": "object",
        "properties": {"o": {"anyOf": [{"type": "string"}, {"type": "object"}]}},
        "additionalProperties": false
    });
    let constraints = plan(&spec, &tools_declaring("f", &parameters));
    let arguments = json!({"o": {"k": "</parameter>"}});
    assert_eq!(
        calls_from_pieces(
            &spec,
            &constraints,
            &per_character(&call_frame("f", &arguments))
        ),
        vec![("f".to_string(), arguments, false)]
    );
}

#[test]
fn reasoning_off_leaves_a_think_marker_inside_an_argument() {
    let spec = qwen();
    let parameters = all_strings(&["location"]);
    let arguments = json!({"location": "<think>Paris"});
    let constraints = plan(&spec, &tools_declaring("f", &parameters));

    assert_eq!(
        calls(&spec, &constraints, &call_frame("f", &arguments)),
        vec![("f".to_string(), arguments, false)]
    );
}

#[test]
fn a_declared_string_ends_at_the_first_close_literal() {
    let spec = qwen();
    let constraints = plan(&spec, &tools_declaring("f", &all_strings(&["note"])));
    let text = "<tool_call>\n<function=f>\n\
                <parameter=note>\na</parameter>b\n</parameter>\n\
                </function>\n</tool_call>";
    assert_eq!(
        calls(&spec, &constraints, text),
        vec![("f".to_string(), json!({"note": "a"}), false)]
    );
}

/// An undeclared parameter's schema is the empty one, so its value reads as
/// the JSON it spells, and as the `True` a `| string` history renders for
/// `true`. Only text that spells no value stays a string.
#[test]
fn an_undeclared_parameter_reads_as_the_json_it_spells() {
    let parameters = json!({
        "type": "object",
        "properties": {"city": {"type": "string"}}
    });
    let written = json!({
        "city": "Paris", "値": 42, "Offset (°C)": 1.5, "メール通知": "True",
        "note": "hi", "listed": [1, 2]
    });
    assert_eq!(
        round_trip(&parameters, &written),
        json!({
            "city": "Paris", "値": 42, "Offset (°C)": 1.5, "メール通知": true,
            "note": "hi", "listed": [1, 2]
        })
    );
}

/// A key only `additionalProperties` types reads by that schema: a string
/// stays the text, `12.50` included.
#[test]
fn an_undeclared_parameter_reads_by_its_additional_properties_schema() {
    let parameters = json!({"type": "object", "additionalProperties": {"type": "string"}});
    let arguments = json!({"Unit price (€)": "12.50", "Lead time, days": "3", "km/h": "80"});
    assert_eq!(round_trip(&parameters, &arguments), arguments);
}

#[test]
fn a_tool_with_no_schema_reads_like_the_empty_schema() {
    let spec = qwen();
    let tools = json!([{"type": "function", "function": {"name": "f"}}]);
    let constraints = plan(&spec, &tools);
    let (name, recovered) = one_call(
        &spec,
        &constraints,
        &call_frame("f", &json!({"anything": "5"})),
    );
    assert_eq!(name, "f");
    assert_eq!(recovered, json!({"anything": 5}));
}

/// A call to a tool the request never declared keeps its values as text, as
/// vLLM's `qwen3_coder` parser does.
#[test]
fn a_call_naming_an_undeclared_tool_falls_back_to_the_open_rule() {
    let spec = qwen();
    let constraints = plan(&spec, &tools_declaring("f", &all_strings(&["city"])));
    let arguments = json!({"city": "5"});
    let (name, recovered) = one_call(&spec, &constraints, &call_frame("ghost", &arguments));
    assert_eq!(name, "ghost");
    assert_eq!(recovered, arguments);
}

#[test]
fn each_call_reads_against_its_own_tools_plan() {
    let spec = qwen();
    let tools = json!([
        {"type": "function", "function": {"name": "label", "parameters": all_strings(&["v"])}},
        {"type": "function", "function": {"name": "count", "parameters": {
            "type": "object",
            "properties": {"v": {"type": "integer"}},
            "additionalProperties": false
        }}}
    ]);
    let constraints = plan(&spec, &tools);
    let text = format!(
        "{}\n{}",
        call_frame("label", &json!({"v": "5"})),
        call_frame("count", &json!({"v": 5}))
    );
    let calls = calls(&spec, &constraints, &text);
    assert_eq!(
        calls,
        vec![
            ("label".to_string(), json!({"v": "5"}), false),
            ("count".to_string(), json!({"v": 5}), false),
        ]
    );
}

#[test]
fn a_tool_the_choice_never_offered_is_still_typed_by_its_own_schema() {
    let spec = qwen();
    let parameters = json!({
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "additionalProperties": false
    });
    let constraints = planned(&spec, &tools_declaring("f", &parameters), ToolChoice::None)
        .expect("a request that asked for no tool calling still plans");
    assert!(constraints.payload.is_none(), "none constrains nothing");
    assert_eq!(
        one_call(&spec, &constraints, &call_frame("f", &json!({"count": 7}))),
        ("f".to_string(), json!({"count": 7}))
    );
}

#[test]
fn a_schema_response_does_not_turn_its_own_string_into_a_call() {
    let spec = qwen();
    let tools = tools_declaring("f", &json!({"type": "object"}));
    let schema =
        r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}"#;
    let body = r#"{"answer":"<tool_call><function=f></function></tool_call>"}"#;
    for choice in [ToolChoice::None, ToolChoice::Auto] {
        let constraints = plan_holding_schemas(
            &spec,
            &ConstraintRequest {
                tools_json: &tools.to_string(),
                tool_choice: choice.clone(),
                response_schema: Some(schema),
                parallel_tool_calls: true,
                reasoning_intent: ReasoningIntent::Off,
            },
            &certified_prompt(),
        )
        .unwrap_or_else(|error| panic!("{choice:?} must plan: {error}"));
        for pieces in [
            vec![Piece::Text {
                text: body.to_string(),
            }],
            per_character(body),
        ] {
            assert!(
                calls_from_pieces(&spec, &constraints, &pieces).is_empty(),
                "{choice:?} must not emit a tool call"
            );
            let events = run(
                parser_for(&spec, &constraints.seed).expect("the Qwen spec has a parser"),
                &pieces,
            );
            assert_eq!(content_text(&events), body, "{choice:?}");
        }
    }
}

#[test]
fn auto_plus_a_schema_still_reads_a_leading_strict_call() {
    let spec = qwen();
    let parameters = json!({
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "additionalProperties": false
    });
    let tools = json!([
        {"type": "function", "function": {"name": "f", "strict": true, "parameters": parameters}}
    ]);
    let constraints = plan_holding_schemas(
        &spec,
        &ConstraintRequest {
            tools_json: &tools.to_string(),
            tool_choice: ToolChoice::Auto,
            response_schema: Some(r#"{"type":"object"}"#),
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Off,
        },
        &certified_prompt(),
    )
    .expect("auto plus a schema still plans");
    let arguments = json!({"count": 7});
    let frame = call_frame("f", &arguments);
    let with_leading_ws = format!("\n{frame}");
    let expected = vec![("f".to_string(), arguments, false)];
    for text in [&frame, &with_leading_ws] {
        assert_eq!(calls(&spec, &constraints, text), expected);
        assert_eq!(
            calls_from_pieces(&spec, &constraints, &per_character(text)),
            expected
        );
    }
}

#[test]
fn an_unreadable_schema_is_fatal_only_for_a_callable_tool() {
    let spec = qwen();
    // A name a parameter tag cannot spell: the surface has nowhere to put it.
    let unreadable = json!({
        "type": "object",
        "properties": {"x>y": {"type": "string"}},
        "additionalProperties": false
    });
    let readable = json!({
        "type": "object",
        "properties": {"v": {"type": "integer"}},
        "additionalProperties": false
    });
    let tools = json!([
        {"type": "function", "function": {"name": "plain", "parameters": readable}},
        {"type": "function", "function": {"name": "narrowed", "parameters": unreadable}}
    ]);

    let error = planned(&spec, &tools, ToolChoice::Named("narrowed".to_string()))
        .expect_err("the caller asked for a tool this surface cannot read back");
    assert!(error.contains("\"narrowed\""), "{error}");
    assert!(error.contains("x>y"), "{error}");

    for choice in [ToolChoice::Named("plain".to_string()), ToolChoice::None] {
        let constraints = planned(&spec, &tools, choice.clone())
            .unwrap_or_else(|error| panic!("{choice:?} must still plan: {error}"));
        assert_eq!(
            one_call(&spec, &constraints, &call_frame("plain", &json!({"v": 7}))),
            ("plain".to_string(), json!({"v": 7})),
            "{choice:?}"
        );
    }
}

#[test]
fn a_refused_body_closes_the_call_with_an_empty_object() {
    let spec = qwen();
    let parameters = json!({
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}
    });
    let constraints = plan(&spec, &tools_declaring("f", &parameters));
    let text = "<tool_call>\n<function=f>\n<parameter=b>\nabc\n</parameter>\n\
                </function>\n</tool_call>";
    assert_eq!(
        raw_call(&spec, &constraints, text),
        (Some("{}".to_string()), true)
    );
}

#[test]
fn a_cut_inside_the_function_close_keeps_the_argument_it_already_decoded() {
    let spec = qwen();
    let constraints = plan(&spec, &tools_declaring("f", &all_strings(&["a"])));
    let text = "<tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</fun";
    assert_eq!(
        raw_call(&spec, &constraints, text),
        (Some(r#"{"a":"x"}"#.to_string()), true)
    );
}

#[test]
fn a_root_all_of_types_its_parameters() {
    let parameters = json!({
        "allOf": [{"$ref": "#/definitions/Query"}],
        "definitions": {"Query": {
            "type": "object",
            "properties": {"count": {"type": "integer"}, "label": {"type": "string"}},
            "additionalProperties": false
        }}
    });
    let arguments = json!({"count": 7, "label": "7"});
    assert_eq!(round_trip(&parameters, &arguments), arguments);
}

#[test]
fn a_root_the_plan_cannot_follow_is_refused_by_name() {
    let object = json!({"type": "object", "properties": {"count": {"type": "integer"}}});
    for (parameters, keyword) in [
        (json!({"anyOf": [object.clone()]}), "anyOf"),
        (json!({"oneOf": [object.clone()]}), "oneOf"),
        (json!({"const": {"count": 7}}), "const"),
        (json!({"enum": [{"count": 7}, {"count": 8}]}), "enum"),
    ] {
        let message = plan_error(&parameters);
        assert!(message.contains("\"f\""), "{parameters}: {message}");
        assert!(
            message.contains(&format!("unsupported schema keyword {keyword:?}")),
            "{parameters}: {message}"
        );
    }
    // A root that is not an object is no schema at all: the tools array is
    // malformed before any keyword is read.
    for parameters in [json!("hello"), json!(42), json!([1, 2])] {
        assert_eq!(
            plan_error(&parameters),
            "malformed tools array",
            "{parameters}"
        );
    }
    assert_eq!(
        plan_holding_schemas(
            &qwen(),
            &ConstraintRequest {
                tools_json: &tools_declaring("f", &json!({"const": {"count": 7}})).to_string(),
                tool_choice: ToolChoice::Auto,
                response_schema: None,
                parallel_tool_calls: true,
                reasoning_intent: ReasoningIntent::Off,
            },
            &certified_prompt(),
        )
        .unwrap_err(),
        PlanError::Reject(RejectReason::ToolParameterSchema {
            tool: "f".into(),
            error: SchemaPlanError {
                parameter: None,
                cause: SchemaPlanCause::UnsupportedKeyword("const"),
            },
        })
    );
}

#[test]
fn a_parameter_two_arms_could_claim_reads_by_precedence() {
    let parameters = json!({
        "type": "object",
        "properties": {"v": {"type": ["string", "integer"]}},
        "additionalProperties": false
    });
    assert_eq!(round_trip(&parameters, &json!({"v": 5})), json!({"v": 5}));
    assert_eq!(
        round_trip(&parameters, &json!({"v": "5x"})),
        json!({"v": "5x"})
    );

    let nullable = json!({
        "type": "object",
        "properties": {"v": {"type": ["string", "null"]}},
        "additionalProperties": false
    });
    assert_eq!(
        round_trip(&nullable, &json!({"v": null})),
        json!({"v": null})
    );
    assert_eq!(round_trip(&nullable, &json!({"v": "x"})), json!({"v": "x"}));

    // An empty schema admits every kind, and `true` already planned.
    let open = json!({
        "type": "object",
        "properties": {"plan": {"type": "string"}},
        "additionalProperties": {}
    });
    let arguments = json!({"plan": "ship it", "note": "x"});
    assert_eq!(round_trip(&open, &arguments), arguments);
}

/// The shapes a string arm and a narrowed arm can both claim, by the
/// reductions' ids: the JSON reading, when the schema admits it, and the text
/// as written when it does not. F01, F02 and F05 were reduced untyped, which
/// the compiler types by their keywords (see [`untyped_shapes`]), so here each
/// is spelled with the string arm it stood for.
fn two_reading_shapes() -> [(&'static str, Value, &'static str, Value, &'static str); 5] {
    [
        (
            "F01",
            json!({"type": ["string", "array"], "maxItems": 2}),
            "[1,2]",
            json!([1, 2]),
            "[1,2,3]",
        ),
        (
            "F02",
            json!({"type": ["string", "array"], "items": {"type": "string"}}),
            r#"["a"]"#,
            json!(["a"]),
            "[1]",
        ),
        (
            "F03",
            json!({"anyOf": [{"type": "string"}, {"type": "array", "maxItems": 2}]}),
            "[1,2]",
            json!([1, 2]),
            "[1,2,3]",
        ),
        (
            "F04",
            json!({"type": ["string", "integer"], "maximum": 5}),
            "3",
            json!(3),
            "42",
        ),
        (
            "F05",
            json!({
                "type": ["string", "object"],
                "required": ["a"],
                "properties": {"a": {"type": "string"}}
            }),
            r#"{"a":"x"}"#,
            json!({"a": "x"}),
            r#"{"b":1}"#,
        ),
    ]
}

/// The reductions' untyped spellings, which the compiler types by the one
/// kind their keywords imply and the plan types the same way: one reading,
/// the container, so no string for the reader to fall back to.
fn untyped_shapes() -> [(&'static str, Value, &'static str, Value, &'static str); 3] {
    [
        (
            "F01",
            json!({"maxItems": 2}),
            "[1,2]",
            json!([1, 2]),
            "[1,2,3]",
        ),
        (
            "F02",
            json!({"items": {"type": "string"}}),
            r#"["a"]"#,
            json!(["a"]),
            "[1]",
        ),
        (
            "F05",
            json!({"required": ["a"], "properties": {"a": {"type": "string"}}}),
            r#"{"a":"x"}"#,
            json!({"a": "x"}),
            r#"{"b":1}"#,
        ),
    ]
}

/// Shapes whose valid value the reader used to return as its text, because
/// the check could not decide a reference, a union inside the arm, a format
/// on a number, or an untyped value the compiler types. Each parameter set
/// carries the `$defs` its references name.
fn decided_shapes() -> [(&'static str, Value, &'static str, Value); 7] {
    let item = json!({
        "type": "object",
        "properties": {"name": {"type": "string", "description": "the name"}},
        "required": ["name"]
    });
    let with_item = |schema: Value| {
        json!({
            "type": "object",
            "properties": {"v": schema},
            "required": ["v"],
            "$defs": {"Item": item.clone()}
        })
    };
    [
        (
            "untyped items reference",
            with_item(json!({"items": {"$ref": "#/$defs/Item"}})),
            r#"[{"name": "x"}]"#,
            json!([{"name": "x"}]),
        ),
        (
            "untyped items format",
            with_item(json!({"items": {"type": "string", "format": "date"}})),
            r#"["2026-10-01"]"#,
            json!(["2026-10-01"]),
        ),
        (
            "Union[str, list[Item]]",
            with_item(json!({"anyOf": [
                {"type": "string"},
                {"type": "array", "items": {"$ref": "#/$defs/Item"}}
            ]})),
            r#"[{"name": "x"}]"#,
            json!([{"name": "x"}]),
        ),
        (
            "Union[str, Model] with an optional field",
            with_item(json!({"anyOf": [
                {"type": "string"},
                {"type": "object", "properties": {"a": {
                    "anyOf": [{"type": "integer"}, {"type": "null"}],
                    "default": null
                }}}
            ]})),
            r#"{"a": 1}"#,
            json!({"a": 1}),
        ),
        (
            "string or int32",
            with_item(json!({"anyOf": [
                {"type": "string"},
                {"type": "integer", "format": "int32", "minimum": 0}
            ]})),
            "3",
            json!(3),
        ),
        (
            "untyped minimum",
            with_item(json!({"minimum": 0})),
            "3",
            json!(3),
        ),
        (
            "untyped minLength",
            with_item(json!({"minLength": 1})),
            "[1]",
            json!("[1]"),
        ),
    ]
}

fn one_parameter(schema: &Value) -> Value {
    json!({"type": "object", "properties": {"v": schema}, "additionalProperties": false})
}

/// What the parser reads back for the template's spelling of `v = raw`,
/// whole and one character per piece, asserting the two agree.
fn read_whole_and_streamed(spec: &FormatSpec, parameters: &Value, raw: &str) -> Value {
    let constraints = plan(spec, &tools_declaring("f", parameters));
    let text = call_frame("f", &json!({"v": raw}));
    let (_, whole) = one_call(spec, &constraints, &text);
    let streamed = calls_from_pieces(spec, &constraints, &per_character(&text));
    assert_eq!(
        streamed,
        vec![("f".to_string(), whole.clone(), false)],
        "streamed and whole reads differ for {raw:?}"
    );
    whole["v"].clone()
}

#[test]
fn a_reading_that_skips_a_narrowing_is_taken_only_when_it_validates() {
    let spec = qwen();
    for (id, schema, valid, json, invalid) in two_reading_shapes() {
        let parameters = one_parameter(&schema);
        assert_eq!(
            read_whole_and_streamed(&spec, &parameters, valid),
            json,
            "{id}"
        );
        assert_eq!(
            read_whole_and_streamed(&spec, &parameters, invalid),
            json!(invalid),
            "{id}"
        );
    }
    for (id, schema, valid, json, invalid) in untyped_shapes() {
        let parameters = one_parameter(&schema);
        assert_eq!(
            read_whole_and_streamed(&spec, &parameters, valid),
            json,
            "{id}"
        );
        let container: Value = serde_json::from_str(invalid).expect("JSON");
        assert_eq!(
            read_whole_and_streamed(&spec, &parameters, invalid),
            container,
            "{id}"
        );
    }

    // A nested `pattern` is beyond the check, so even a value that meets it
    // is read as the text rather than taken on trust.
    let patterned = one_parameter(&json!({
        "type": ["string", "array"],
        "items": {"type": "string", "pattern": "^[a-z]+$"}
    }));
    assert_eq!(
        read_whole_and_streamed(&spec, &patterned, r#"["ab"]"#),
        json!(r#"["ab"]"#)
    );
}

#[test]
fn a_valid_value_the_check_used_to_leave_undecided_reads_as_json() {
    let spec = qwen();
    for (id, parameters, valid, json) in decided_shapes() {
        assert_eq!(
            read_whole_and_streamed(&spec, &parameters, valid),
            json,
            "{id}"
        );
    }
}

/// MiMo V2 writes a value with no seam around it and shares this reader.
#[test]
fn an_empty_seam_reads_a_guarded_value_the_same_way() {
    let spec = spec_from_json(MIMO_V2).expect("the shipped MiMo-V2 spec loads");
    for (id, schema, valid, json, invalid) in two_reading_shapes() {
        let parameters = one_parameter(&schema);
        let constraints = plan(&spec, &tools_declaring("f", &parameters));
        for (raw, want) in [(valid, json), (invalid, json!(invalid))] {
            let text = format!(
                "<tool_call><function=f><parameter=v>{raw}</parameter></function></tool_call>"
            );
            let (_, whole) = one_call(&spec, &constraints, &text);
            assert_eq!(whole, json!({"v": want}), "{id} {raw}");
            let streamed = calls_from_pieces(&spec, &constraints, &per_character(&text));
            assert_eq!(
                streamed,
                vec![("f".to_string(), whole, false)],
                "{id} {raw}"
            );
        }
    }
}

/// The plan reports every parameter it guards, so a fallback that replaced a
/// refusal can be counted, with the keyword that makes one certain.
#[test]
fn a_guarded_parameter_is_reported_with_any_keyword_its_check_never_decides() {
    let parameters = json!({
        "type": "object",
        "properties": {
            "decided": {"type": ["string", "array"], "maxItems": 2},
            "patterned": {
                "type": ["string", "array"],
                "items": {"type": "string", "pattern": "^[a-z]+$"}
            },
            "plain": {"type": ["string", "integer"]},
            "typed": {"maxItems": 2}
        },
        "additionalProperties": {"type": ["string", "integer"], "minimum": 0}
    });
    let constraints = plan(&qwen(), &tools_declaring("f", &parameters));
    let guarded = |parameter: Option<&str>, undecided: Option<&str>| GuardedParameter {
        tool: "f".to_string(),
        parameter: parameter.map(str::to_string),
        undecided: undecided.map(str::to_string),
    };
    assert_eq!(
        constraints.guarded,
        vec![
            guarded(Some("decided"), None),
            guarded(Some("patterned"), Some("pattern")),
            guarded(None, None),
        ]
    );
    assert!(
        plan(&qwen(), &tools_declaring("f", &all_strings(&["a"])))
            .guarded
            .is_empty()
    );
}

/// A schema whose shared references would multiply the plan's walk, as an
/// `allOf` of two references to the level below does at every level, plans in
/// a walk of each level once, into a guard of one fragment per level.
#[test]
fn a_reference_diamond_plans_quickly() {
    let item: serde_json::Map<String, Value> = (0..40)
        .map(|index| (format!("p{index}"), json!({"type": "integer"})))
        .collect();
    for (base, depth) in [
        (json!(["string", "array"]), 14),
        (json!(["string", "array"]), 16),
        (json!("array"), 18),
    ] {
        let mut definitions = serde_json::Map::new();
        definitions.insert(
            "D0".to_string(),
            json!({"type": base, "maxItems": 5, "items": {"type": "object", "properties": item}}),
        );
        for level in 1..=depth {
            let below = format!("#/$defs/D{}", level - 1);
            definitions.insert(
                format!("D{level}"),
                json!({"allOf": [{"$ref": below}, {"$ref": below}], "minItems": 0}),
            );
        }
        let parameters = json!({
            "type": "object",
            "properties": {"v": {"$ref": format!("#/$defs/D{depth}")}},
            "$defs": definitions
        });
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let started = std::time::Instant::now();
            let planned = planned(
                &qwen(),
                &tools_declaring("f", &parameters),
                ToolChoice::Auto,
            );
            let _ = sender.send((
                planned.map(|constraints| constraints.seed),
                started.elapsed(),
            ));
        });
        let (seed, elapsed) = receiver
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap_or_else(|_| panic!("depth {depth} did not plan within 5 s"));
        let seed = serde_json::to_string(&seed.expect("the diamond plans")).expect("serializes");
        assert!(
            seed.len() < 16 * 1024,
            "depth {depth}: a {}-byte seed",
            seed.len()
        );
        assert!(
            elapsed < std::time::Duration::from_millis(100),
            "depth {depth} took {elapsed:?}"
        );
    }
}

#[test]
fn a_narrowed_string_arm_keeps_the_two_reading_refusal_by_name() {
    let message = plan_error(&one_parameter(&json!({
        "anyOf": [
            {"type": "string", "pattern": "^[a-z]+$"},
            {"type": "array", "maxItems": 2}
        ]
    })));
    assert!(message.contains("\"f\""), "{message}");
    assert!(message.contains("parameter \"v\""), "{message}");
    assert!(message.contains("more than one JSON reading"), "{message}");
}

/// The refusals that belong to the compiler, not to the plan.
#[cfg(feature = "xgrammar-e2e")]
mod compiled {
    use std::sync::Arc;

    use formatspec::{
        Constraints, ReasoningIntent, ResolvedRequest, ToolChoice, ToolChoiceMode, ToolSchema,
        grammar_for, resolve_reasoning, testing::certified_prompt,
    };
    use formatspec_engine::{
        GrammarPayload, GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize,
    };
    use formatspec_xgrammar::XgrammarBackend;
    use serde_json::{Value, json};

    use super::{
        all_strings, call_frame, decided_shapes, one_call, one_parameter, plan, planned, qwen,
        tools_declaring, two_reading_shapes, untyped_shapes,
    };

    const BYTE_BASE: u32 = 256;

    fn vocab() -> VocabInfo {
        let mut encoded: Vec<Vec<u8>> = (0..BYTE_BASE)
            .map(|id| format!("<unused{id}>").into_bytes())
            .collect();
        encoded[0] = Vec::new();
        encoded.extend((0u16..256).map(|byte| vec![byte as u8]));
        VocabInfo {
            encoded_vocab: encoded,
            vocab_size: VocabSize(512),
            eos_token_ids: vec![TokenId(0)],
            specials: Vec::new(),
        }
    }

    fn session(constraints: &Constraints) -> Result<MatcherSession, String> {
        compile(
            constraints
                .payload
                .as_ref()
                .expect("a tools request carries a grammar"),
        )
    }

    fn compile(payload: &GrammarPayload) -> Result<MatcherSession, String> {
        let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
        GrammarRuntime::new(Arc::new(backend))
            .admit(payload)
            .map_err(|error| error.to_string())
    }

    fn admit(constraints: &Constraints) -> Result<(), String> {
        session(constraints).map(|_| ())
    }

    /// Whether a forced call to `f` whose parameter `v` has `schema` takes the
    /// template's own spelling of `value` to the end, and reads it back.
    fn serves(schema: &Value, value: &str) -> bool {
        let spec = qwen();
        let parameters = json!({
            "type": "object", "properties": {"v": schema}, "required": ["v"]
        });
        let tools = tools_declaring("f", &parameters);
        let constraints =
            planned(&spec, &tools, ToolChoice::Required).expect("the front door plans it");
        let mut session = session(&constraints).expect("the compiler admits it");
        let text = call_frame("f", &json!({"v": value}));
        for byte in text.bytes() {
            let token = TokenId(256 + u32::from(byte));
            session.fill();
            if !session.mask().is_allowed(token) {
                return false;
            }
            assert_eq!(session.try_consume_tokens(&[token]), 1);
        }
        session.fill();
        if !session.mask().is_allowed(TokenId(0)) {
            return false;
        }
        assert_eq!(
            one_call(&spec, &constraints, &text).1,
            json!({"v": value}),
            "the reader returns what the grammar took"
        );
        true
    }

    /// The compiler's verdict on `schema` as the tool declared it, before the
    /// front door drops what it cannot enforce.
    fn as_declared(schema: &Value) -> Result<(), String> {
        let spec = qwen();
        let request = ResolvedRequest {
            tool_choice: ToolChoiceMode::Auto,
            reasoning: resolve_reasoning(&spec, ReasoningIntent::Off, &certified_prompt())
                .expect("the reasoning resolves"),
            allow_multiple: true,
            parse_tool_calls: true,
            unconstrained_calls: false,
            tools: vec![ToolSchema {
                name: "f".to_string(),
                parameters: Some(json!({"type": "object", "properties": {"v": schema}})),
            }],
            response_schema: None,
        };
        let payload = grammar_for(&spec, &request).expect("the fold renders it");
        compile(&payload).map(|_| ())
    }

    fn refusal(schema: &Value) -> String {
        as_declared(schema).expect_err("the compiler refuses it")
    }

    /// Whether the grammar takes the text to an accepting end.
    fn drives(constraints: &Constraints, text: &str) -> bool {
        let mut session = session(constraints).expect("the compiler admits it");
        for byte in text.bytes() {
            let token = TokenId(256 + u32::from(byte));
            session.fill();
            if !session.mask().is_allowed(token) {
                return false;
            }
            assert_eq!(session.try_consume_tokens(&[token]), 1);
        }
        session.fill();
        session.mask().is_allowed(TokenId(0))
    }

    /// The bare value's string arm admits text that opens with a balanced
    /// container and continues past it, and the reader returns it whole.
    #[test]
    fn a_string_that_opens_with_a_container_is_served_and_read_back() {
        for schema in [
            json!({}),
            json!({"anyOf": [{"type": "string"}, {"type": "object"}]}),
        ] {
            assert!(serves(&schema, r#"{"a": 1} trailing text"#), "{schema}");
        }
    }

    /// The front door drops exactly the keywords the compiler refuses on a bare
    /// value, at each rule's boundary, and keeps the ones it enforces.
    #[test]
    fn the_front_door_drops_only_what_the_compiler_refuses() {
        for (schema, dropped) in [
            (json!({"type": "string", "maxLength": 87}), vec![]),
            (
                json!({"type": "string", "maxLength": 88}),
                vec!["maxLength"],
            ),
            (
                json!({"type": "string", "maxLength": 1000}),
                vec!["maxLength"],
            ),
            (json!({"type": "string", "minLength": 87}), vec![]),
            (
                json!({"type": "string", "minLength": 88}),
                vec!["minLength"],
            ),
            (
                json!({"type": "string", "minLength": 1, "maxLength": 87}),
                vec![],
            ),
            (
                json!({"type": "string", "minLength": 1, "maxLength": 256}),
                vec!["maxLength"],
            ),
            (
                json!({"type": "string", "pattern": "^[a-z]+$", "maxLength": 10}),
                vec!["maxLength"],
            ),
            (
                json!({"type": "string", "format": "uri", "maxLength": 100}),
                vec!["maxLength"],
            ),
            (
                json!({"type": "string", "allOf": [
                    {"pattern": "^[a-z]+$"},
                    {"pattern": "^[a-c]+$"}
                ]}),
                vec!["pattern"],
            ),
            (json!({"type": "string", "pattern": "^[a-z0-9-]+$"}), vec![]),
            (json!({"type": "string", "pattern": "^(a|b)$"}), vec![]),
            (json!({"type": "string", "pattern": "^[\\w.-]+$"}), vec![]),
            (json!({"type": "string", "pattern": "^[=-?]$"}), vec![]),
            (
                json!({"type": "string", "pattern": "^https"}),
                vec!["pattern"],
            ),
            (
                json!({"type": "string", "pattern": "^a|b$"}),
                vec!["pattern"],
            ),
            (
                json!({"type": "string", "pattern": "^.+$"}),
                vec!["pattern"],
            ),
            (
                json!({"type": "string", "pattern": "^\\S+$"}),
                vec!["pattern"],
            ),
            (
                json!({"type": "string", "pattern": "^[ -~]+$"}),
                vec!["pattern"],
            ),
            (
                json!({"type": "string", "pattern": "^\\x3c$"}),
                vec!["pattern"],
            ),
            (json!({"type": "string", "format": "uri"}), vec![]),
            (json!({"type": "string", "format": "date-time"}), vec![]),
            (json!({"type": "string", "format": "email"}), vec!["format"]),
            (
                json!({"type": "string", "format": "json-pointer"}),
                vec!["format"],
            ),
            (
                json!({"type": "string", "format": "x-custom"}),
                vec!["format"],
            ),
            (
                json!({"type": "string", "format": "uri", "pattern": "^https://[a-z.]+$"}),
                vec!["format"],
            ),
        ] {
            let parameters = json!({"type": "object", "properties": {"v": schema}});
            let constraints = plan(&qwen(), &tools_declaring("f", &parameters));
            let keywords: Vec<&str> = constraints.dropped.iter().map(|d| d.keyword).collect();
            assert_eq!(keywords, dropped, "{schema}");
            assert_eq!(
                as_declared(&schema).is_ok(),
                dropped.is_empty(),
                "the compiler refuses {schema} as declared exactly when a keyword is dropped"
            );
            admit(&constraints).unwrap_or_else(|error| panic!("{schema}: {error}"));
        }
    }

    /// A union's string arm is a bare value too. The pin is on the loosened
    /// schema itself, which the front door's unit tests show it produces.
    #[test]
    fn a_union_string_arm_is_loosened_to_what_the_compiler_enforces() {
        for (declared, loosened) in [
            (
                json!({"anyOf": [{"type": "string", "maxLength": 1000}, {"type": "null"}]}),
                json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
            ),
            (
                json!({"anyOf": [{"type": "string", "pattern": "^https"}, {"type": "null"}]}),
                json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
            ),
        ] {
            assert!(as_declared(&declared).is_err(), "{declared}");
            as_declared(&loosened).unwrap_or_else(|error| panic!("{loosened}: {error}"));
        }
    }

    /// A client sends every tool it has on every request, so one parameter the
    /// compiler refuses used to fail them all. Tool names are synthetic.
    #[test]
    fn a_tool_set_with_unenforceable_strings_plans_and_serves_the_rest() {
        let spec = qwen();
        let tools = json!([
            {"type": "function", "function": {"name": "run_shell", "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "summary": {"type": "string", "maxLength": 1000},
                    "timeout": {"type": "integer", "maximum": 600}
                },
                "required": ["command"],
                "additionalProperties": false
            }}},
            {"type": "function", "function": {"name": "open_file", "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "pattern": "^[A-Za-z0-9_./-]+$", "minLength": 1},
                    "replace_all": {"type": "boolean"}
                },
                "required": ["path"],
                "additionalProperties": false
            }}},
            {"type": "function", "function": {"name": "tag_release", "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "allOf": [
                        {"pattern": "^[a-z0-9-]+$"},
                        {"pattern": "^[a-z].*$"}
                    ]},
                    "notes": {"type": "string", "minLength": 1, "maxLength": 200}
                },
                "required": ["name"],
                "additionalProperties": false
            }}}
        ]);
        let constraints =
            planned(&spec, &tools, ToolChoice::Required).expect("the front door plans it");
        let dropped: Vec<(&str, &str, &str)> = constraints
            .dropped
            .iter()
            .map(|d| (d.tool.as_str(), d.parameter.as_str(), d.keyword))
            .collect();
        assert_eq!(
            dropped,
            vec![
                ("run_shell", "summary", "maxLength"),
                ("open_file", "path", "minLength"),
                ("tag_release", "name", "pattern"),
                ("tag_release", "notes", "maxLength"),
            ]
        );

        let call = |name: &str, arguments: Value| {
            let text = call_frame(name, &arguments);
            let served = drives(&constraints, &text);
            if served {
                assert_eq!(
                    one_call(&spec, &constraints, &text),
                    (name.to_string(), arguments)
                );
            }
            served
        };
        let long = "x".repeat(1200);
        assert!(call(
            "run_shell",
            json!({"command": "ls -la", "summary": long})
        ));
        assert!(call("run_shell", json!({"command": "ls", "timeout": 600})));
        assert!(!call("run_shell", json!({"command": "ls", "timeout": 601})));
        assert!(!call("run_shell", json!({"command": "ls", "cwd": "/"})));
        assert!(call(
            "open_file",
            json!({"path": "src/main.rs", "replace_all": true})
        ));
        assert!(!call("open_file", json!({"path": "src/my main.rs"})));
        assert!(!call(
            "open_file",
            json!({"path": "a", "replace_all": "yes"})
        ));
        assert!(call("tag_release", json!({"name": "v2-rc1", "notes": "n"})));
        assert!(!call("tag_release", json!({"name": "V2"})));
        assert!(!call("tag_release", json!({"name": "v2", "notes": ""})));
    }

    #[test]
    fn a_narrowed_top_level_string_is_enforced_by_the_compiler() {
        let path = json!({"type": "string", "minLength": 1});
        assert!(serves(&path, "/etc/hostname"));
        assert!(!serves(&path, ""));

        let name = json!({"type": "string", "maxLength": 8});
        assert!(serves(&name, "hub-one"));
        assert!(!serves(&name, "hub-number-one"));

        let slug = json!({"type": "string", "pattern": "^[a-z0-9-]+$"});
        assert!(serves(&slug, "my-collection"));
        assert!(!serves(&slug, "My Collection"));

        let url = json!({"type": "string", "format": "uri"});
        assert!(serves(&url, "https://example.com/a?b=c"));
        assert!(!serves(&url, "example dot com"));
    }

    /// What a forced call to `f` with `parameters` reads back for the
    /// template's spelling of `v = raw`, or `None` when the grammar does not
    /// take it to the end.
    fn read_back_in(parameters: &Value, raw: &str) -> Option<Value> {
        let spec = qwen();
        let constraints = planned(
            &spec,
            &tools_declaring("f", parameters),
            ToolChoice::Required,
        )
        .expect("the front door plans it");
        let text = call_frame("f", &json!({"v": raw}));
        drives(&constraints, &text).then(|| one_call(&spec, &constraints, &text).1["v"].clone())
    }

    fn read_back(schema: &Value, raw: &str) -> Option<Value> {
        read_back_in(
            &json!({"type": "object", "properties": {"v": schema}, "required": ["v"]}),
            raw,
        )
    }

    /// Every shape compiles, and its valid value reads back as JSON in the
    /// template's own `tojson` spelling, while the string arm admits the
    /// invalid text, which reads back as that text. The untyped spellings the
    /// compiler types by their keywords never emit the string, so there the
    /// invalid text is not admitted at all.
    #[test]
    fn two_reading_values_compile_and_read_as_json_only_when_valid() {
        let spellings = [
            ("[1, 2]", "[1, 2, 3]"),
            (r#"["a"]"#, "[1]"),
            ("[1, 2]", "[1, 2, 3]"),
            ("3", "42"),
            (r#"{"a": "x"}"#, r#"{"b": 1}"#),
        ];
        for ((id, schema, _, json, _), (valid, invalid)) in
            two_reading_shapes().into_iter().zip(spellings)
        {
            assert_eq!(read_back(&schema, valid), Some(json), "{id}");
            assert_eq!(read_back(&schema, invalid), Some(json!(invalid)), "{id}");
        }
        let spellings = [
            ("[1, 2]", "[1, 2, 3]"),
            (r#"["a"]"#, "[1]"),
            (r#"{"a": "x"}"#, r#"{"b": 1}"#),
        ];
        for ((id, schema, _, json, _), (valid, invalid)) in
            untyped_shapes().into_iter().zip(spellings)
        {
            assert_eq!(read_back(&schema, valid), Some(json), "{id}");
            assert_eq!(read_back(&schema, invalid), None, "{id}");
        }
    }

    /// The grammar emits each container, and the reader now returns it as
    /// JSON rather than as its text.
    #[test]
    fn a_valid_value_the_check_used_to_leave_undecided_compiles_and_reads_as_json() {
        for (id, parameters, valid, json) in decided_shapes() {
            assert_eq!(read_back_in(&parameters, valid), Some(json), "{id}");
        }
        // The text the untyped string admits is the string, not an array.
        let min_length =
            json!({"type": "object", "properties": {"v": {"minLength": 1}}, "required": ["v"]});
        assert_eq!(read_back_in(&min_length, "x"), Some(json!("x")));
    }

    /// The shape the reader test leaves undecided is one the compiler serves,
    /// unlike `uniqueItems`, which it refuses outright.
    #[test]
    fn an_undecided_guard_belongs_to_a_tool_the_compiler_serves() {
        let patterned = json!({
            "type": ["string", "array"],
            "items": {"type": "string", "pattern": "^[a-z]+$"}
        });
        assert_eq!(read_back(&patterned, r#"["ab"]"#), Some(json!(r#"["ab"]"#)));
        assert_eq!(read_back(&patterned, r#"["AB"]"#), Some(json!(r#"["AB"]"#)));
        let message = admit(&plan(
            &qwen(),
            &tools_declaring(
                "f",
                &one_parameter(&json!({"type": ["string", "array"], "uniqueItems": true})),
            ),
        ))
        .expect_err("the compiler refuses uniqueItems");
        assert!(message.contains("uniqueItems"), "{message}");
    }

    #[test]
    fn a_top_level_pattern_the_compiler_cannot_enforce_exactly_is_refused_there() {
        let message = refusal(&json!({"type": "string", "pattern": "^https"}));
        assert!(message.contains("anchored at both ends"), "{message}");
        let message = refusal(&json!({"type": "string", "pattern": "^.+$"}));
        assert!(message.contains("closing delimiter"), "{message}");
    }

    #[test]
    fn declared_non_identifier_property_names_compile() {
        let spec = qwen();
        let parameters = all_strings(&["", "2fa code", "city.name", "café", "payload$", "<", "\t"]);
        admit(&plan(&spec, &tools_declaring("f", &parameters)))
            .expect("the converter can render these literal property names");

        let required_only = json!({
            "type": "object",
            "required": ["2fa code"],
            "additionalProperties": {"type": "integer"}
        });
        admit(&plan(&spec, &tools_declaring("f", &required_only)))
            .expect("a required-only literal property name compiles");
    }

    #[test]
    fn a_one_of_the_compiler_cannot_separate_is_refused_there() {
        let spec = qwen();
        let two_objects = json!({
            "type": "object",
            "properties": {"v": {"oneOf": [{"type": "object"}, {"type": "object"}]}},
            "additionalProperties": false
        });
        let error = admit(&plan(&spec, &tools_declaring("f", &two_objects)))
            .expect_err("the compiler cannot separate two bare objects");
        assert!(error.contains("oneOf"), "{error}");

        let disjoint = json!({
            "type": "object",
            "properties": {"v": {"oneOf": [{"type": "integer"}, {"type": "null"}]}},
            "additionalProperties": false
        });
        admit(&plan(&spec, &tools_declaring("f", &disjoint))).expect("a disjoint oneOf compiles");
    }

    #[test]
    fn an_all_of_that_closes_over_another_branches_key_is_refused_by_the_compiler() {
        let spec = qwen();
        let parameters = json!({"allOf": [
            {"type": "object", "properties": {"a": {"type": "integer"}},
             "additionalProperties": false},
            {"type": "object", "properties": {"b": {"type": "string"}}}
        ]});
        let error = admit(&plan(&spec, &tools_declaring("f", &parameters)))
            .expect_err("the compiler refuses a closed branch beside a declared key");
        assert!(error.contains("allOf"), "{error}");
    }
}

#[test]
fn a_serialized_seed_preserves_schema_derived_value_plans() {
    let spec = qwen();
    let tools = tools_declaring(
        "tally",
        &json!({"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}),
    );
    let mut constraints = plan(&spec, &tools);
    let encoded = serde_json::to_vec(&constraints.seed).expect("seed serializes");
    constraints.seed = serde_json::from_slice::<ParserSeed>(&encoded).expect("seed deserializes");
    let text = call_frame("tally", &json!({"count": 123}));
    assert_eq!(
        one_call(&spec, &constraints, &text),
        ("tally".to_string(), json!({"count": 123}))
    );
    constraints.seed =
        ParserSeed::without_value_plans(ReasoningMode::Off, InitialReasoningState::Inactive, true);
    assert_eq!(
        one_call(&spec, &constraints, &text),
        ("tally".to_string(), json!({"count": "123"}))
    );
}
