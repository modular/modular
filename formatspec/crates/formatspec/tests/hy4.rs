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

//! Parses canned Hy4 generations with the shipped document, the way the
//! orchestrator feeds the parser: marker token ids as `Special` pieces, every
//! other character as its own text piece, so each case streams one token at a
//! time.
//!
//! The first cases come from MAX's `hy_v4` tests (`test_reasoning.py`,
//! `test_tool_call_grammar.py`, `test_llm.py`) and the parsers' docstrings:
//! reasoning ends at `</think:opensource>` or at `<tool_calls:opensource>`, a
//! later opener is content, and a value is typed by its parameter's schema.
//! The `hy4_vllm_*` cases come from vLLM's `hy_v4` parsers at 7bce843.

use formatspec::{
    ConstraintPolicy, ConstraintRequest, InitialReasoningState, PlanError, PlanOptions,
    PromptContext, PromptOrigin, ReasoningIntent, ReasoningMode, RejectReason, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, plan_constraints_with, resolve_reasoning, spec_from_json,
    specs::HY_V4,
    testing::plan_holding_schemas,
};
use formatspec_wire::TokenId;
use serde_json::{Value, json};

const THINK_OPEN: (&str, u32) = ("<think:opensource>", 120_029);
const THINK_CLOSE: (&str, u32) = ("</think:opensource>", 120_030);
const CALL_OPEN: (&str, u32) = ("<tool_call:opensource>", 120_033);
const CALL_CLOSE: (&str, u32) = ("</tool_call:opensource>", 120_034);
const SECTION_OPEN: (&str, u32) = ("<tool_calls:opensource>", 120_035);
const SECTION_CLOSE: (&str, u32) = ("</tool_calls:opensource>", 120_036);
const HY_END: (&str, u32) = ("<｜hy_end:opensource｜>", 120_025);

/// The markers the document delivers as ids. The argument markers are not
/// among them: they are ordinary tokens the decoder spells as text.
const ID_MARKERS: [(&str, u32); 7] = [
    THINK_OPEN,
    THINK_CLOSE,
    CALL_OPEN,
    CALL_CLOSE,
    SECTION_OPEN,
    SECTION_CLOSE,
    HY_END,
];

const WEATHER: &str = r#"[{"type":"function","function":{"name":"get_weather","parameters":{
    "type":"object",
    "properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"}},
    "required":["city"]}}}]"#;

fn arg(key: &str, value: &str) -> String {
    format!(
        "<arg_key:opensource>{key}</arg_key:opensource><arg_value:opensource>{value}</arg_value:opensource>"
    )
}

/// One section holding `calls`, each a name followed by its argument pairs.
fn section(calls: &[String]) -> String {
    let body: String = calls
        .iter()
        .map(|call| format!("{}{call}{}", CALL_OPEN.0, CALL_CLOSE.0))
        .collect();
    format!("{}{body}{}", SECTION_OPEN.0, SECTION_CLOSE.0)
}

/// One piece per marker id, and one per character or per whole text run.
fn pieces(text: &str, whole_runs: bool) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if let Some((spelling, id)) = ID_MARKERS.iter().find(|(s, _)| rest.starts_with(s)) {
            out.push(Piece::Special { id: TokenId(*id) });
            rest = &rest[spelling.len()..];
        } else {
            match out.last_mut() {
                Some(Piece::Text { text }) if whole_runs => text.push(c),
                _ => out.push(Piece::Text {
                    text: c.to_string(),
                }),
            }
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

#[derive(Debug, Default, PartialEq)]
struct Outcome {
    reasoning: String,
    content: String,
    /// `(name, arguments)`, in call order.
    calls: Vec<(String, Value)>,
    /// Calls the stream cut off before their close; no case expects one.
    partial: usize,
}

fn assemble(events: &[Event]) -> Outcome {
    let mut outcome = Outcome::default();
    let mut arguments: Vec<String> = Vec::new();
    for event in events {
        match event {
            Event::ReasoningDelta { text } => outcome.reasoning.push_str(text),
            Event::ContentDelta { text } => outcome.content.push_str(text),
            Event::ToolCallStart { .. } => {
                outcome.calls.push((String::new(), Value::Null));
                arguments.push(String::new());
            }
            Event::ToolCallName { index, name } => outcome.calls[index.0 as usize].0 = name.clone(),
            Event::ToolCallArgsDelta { index, text } => arguments[index.0 as usize].push_str(text),
            Event::ToolCallEnd { index, partial } => {
                let i = index.0 as usize;
                outcome.partial += usize::from(*partial);
                outcome.calls[i].1 = serde_json::from_str(&arguments[i])
                    .expect("a closed call's arguments are JSON");
            }
            _ => {}
        }
    }
    outcome
}

/// Plans the request with `prompt_tail` as the end of the rendered prompt and
/// parses `text` one token at a time.
fn parse_after(prompt_tail: &[u32], tools: &str, text: &str) -> Outcome {
    parse_pieces(prompt_tail, tools, &pieces(text, false))
}

fn parse_pieces(prompt_tail: &[u32], tools: &str, pieces: &[Piece]) -> Outcome {
    let spec = spec_from_json(HY_V4).expect("the shipped Hy4 spec is valid");
    let constraints = plan_holding_schemas(
        &spec,
        &ConstraintRequest {
            tools_json: tools,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: prompt_tail,
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request");
    let parser = parser_for(&spec, &constraints.seed).expect("the document builds a parser");
    assemble(&run(parser, pieces))
}

/// The default `reasoning_effort` ends the generation prompt with the opener.
fn parse(tools: &str, text: &str) -> Outcome {
    parse_after(&[THINK_OPEN.1], tools, text)
}

fn outcome(reasoning: &str, content: &str, calls: Vec<(&str, Value)>) -> Outcome {
    Outcome {
        reasoning: reasoning.to_string(),
        content: content.to_string(),
        calls: calls
            .into_iter()
            .map(|(name, args)| (name.to_string(), args))
            .collect(),
        partial: 0,
    }
}

fn paris() -> String {
    format!("get_weather{}", arg("city", "Paris"))
}

#[test]
fn hy4_reasoning_ends_at_its_close() {
    assert_eq!(
        parse("[]", &format!("Add them.{}2 + 2 = 4.", THINK_CLOSE.0)),
        outcome("Add them.", "2 + 2 = 4.", vec![])
    );
}

/// `test_stream_ends_reasoning[tool_start_ends]`: a forced call written inside
/// still-open reasoning, where `</think:opensource>` never follows.
#[test]
fn hy4_reasoning_ends_at_the_section_open() {
    assert_eq!(
        parse(WEATHER, &format!("Need it.{}", section(&[paris()]))),
        outcome(
            "Need it.",
            "",
            vec![("get_weather", json!({"city": "Paris"}))]
        )
    );
}

/// `test_stream_ends_reasoning[tool_start_after_open]`: an opener at the
/// start of an open block opens nothing new.
#[test]
fn hy4_an_opener_inside_open_reasoning_is_dropped() {
    assert_eq!(
        parse(
            WEATHER,
            &format!("{}Need it.{}", THINK_OPEN.0, section(&[paris()]))
        ),
        outcome(
            "Need it.",
            "",
            vec![("get_weather", json!({"city": "Paris"}))]
        )
    );
}

/// `test_stream_ends_reasoning[think_end_consumed]`.
#[test]
fn hy4_a_call_after_the_close_is_a_call() {
    assert_eq!(
        parse(
            WEATHER,
            &format!("Need it.{}{}", THINK_CLOSE.0, section(&[paris()]))
        ),
        outcome(
            "Need it.",
            "",
            vec![("get_weather", json!({"city": "Paris"}))]
        )
    );
}

/// `test_stream_tool_start_does_not_reopen_reasoning`: under `no_think` the
/// prompt closes the block, and a section opens no reasoning.
#[test]
fn hy4_a_closed_prompt_starts_in_content() {
    assert_eq!(
        parse_after(
            &[THINK_OPEN.1, THINK_CLOSE.1],
            WEATHER,
            &format!("Sure.{}", section(&[paris()]))
        ),
        outcome("", "Sure.", vec![("get_weather", json!({"city": "Paris"}))])
    );
}

/// `HYV4ReasoningParser`: once reasoning has closed, in the output or in the
/// prompt, a later `<think:opensource>` is content.
#[test]
fn hy4_a_later_opener_is_content() {
    let after_close = format!("Think.{}Use {} here.", THINK_CLOSE.0, THINK_OPEN.0);
    assert_eq!(
        parse("[]", &after_close),
        outcome("Think.", &format!("Use {} here.", THINK_OPEN.0), vec![])
    );
    assert_eq!(
        parse_after(
            &[THINK_OPEN.1, THINK_CLOSE.1],
            "[]",
            &format!("Use {} here.", THINK_OPEN.0)
        ),
        outcome("", &format!("Use {} here.", THINK_OPEN.0), vec![])
    );
}

/// A call marker without the section also ends reasoning here, where MAX's
/// parser keeps it in the thought; the spec documents the difference.
#[test]
fn hy4_a_bare_call_marker_ends_reasoning() {
    assert_eq!(
        parse(
            WEATHER,
            &format!("Need it.{}{}{}", CALL_OPEN.0, paris(), CALL_CLOSE.0)
        ),
        outcome(
            "Need it.",
            "",
            vec![("get_weather", json!({"city": "Paris"}))]
        )
    );
}

/// `will_reason_after_prompt`: the last think tag decides, so a closed block
/// from an earlier turn does not leave this one inside reasoning, and a
/// prompt that closes the block turns reasoning off for the turn.
#[test]
fn hy4_the_prompt_tail_resolves_the_reasoning_state() {
    let spec = spec_from_json(HY_V4).expect("valid");
    let resolve = |tail: &[u32]| {
        let resolved = resolve_reasoning(
            &spec,
            ReasoningIntent::Unspecified,
            &PromptContext {
                token_ids: tail,
                origin: PromptOrigin::CertifiedTemplate,
                explicit_initial_state: None,
            },
        )
        .expect("resolves");
        (resolved.initial_state, resolved.mode)
    };
    let (open, close) = (THINK_OPEN.1, THINK_CLOSE.1);
    assert_eq!(
        resolve(&[open, 7, close, 9, open]),
        (InitialReasoningState::Active, ReasoningMode::On)
    );
    assert_eq!(
        resolve(&[open, 7, close, 9, open, close]),
        (InitialReasoningState::Inactive, ReasoningMode::On)
    );
}

/// The docstring's call, and parallel calls in one section.
#[test]
fn hy4_calls_read_whole_and_in_order() {
    let rome = format!("get_weather{}{}", arg("city", "Rome"), arg("days", "3"));
    assert_eq!(
        parse(
            WEATHER,
            &format!("Hm.{}Checking.{}", THINK_CLOSE.0, section(&[paris(), rome]))
        ),
        outcome(
            "Hm.",
            "Checking.",
            vec![
                ("get_weather", json!({"city": "Paris"})),
                ("get_weather", json!({"city": "Rome", "days": 3})),
            ]
        )
    );
}

/// `test_every_value_kind_accepted_and_typed`: a declared tool's values take
/// their schema's types; an undeclared argument stays text.
#[test]
fn hy4_values_are_typed_by_the_tools_schema() {
    let call = format!(
        "get_weather{}{}{}{}",
        arg("city", "5"),
        arg("days", "4"),
        arg("metric", "true"),
        arg("note", "7")
    );
    assert_eq!(
        parse(WEATHER, &format!("{}{}", THINK_CLOSE.0, section(&[call]))).calls,
        [(
            "get_weather".to_string(),
            json!({"city": "5", "days": 4, "metric": true, "note": "7"})
        )]
    );
}

/// `test_angle_bracket_in_json_string_accepted`: a value's own `<` and `>`
/// are its text.
#[test]
fn hy4_angle_brackets_in_a_value_are_text() {
    let call = format!("get_weather{}", arg("city", "a <b> c"));
    assert_eq!(
        parse(WEATHER, &format!("{}{}", THINK_CLOSE.0, section(&[call]))).calls,
        [("get_weather".to_string(), json!({"city": "a <b> c"}))]
    );
}

/// The turn's end marker is no text.
#[test]
fn hy4_the_turn_end_is_not_content() {
    assert_eq!(
        parse("[]", &format!("x{}Done.{}", THINK_CLOSE.0, HY_END.0)),
        outcome("x", "Done.", vec![])
    );
}

/// What the planned grammar puts after `emit`'s name for a required call.
fn argument_part(parameters: Value, strict: Option<bool>) -> Result<Value, PlanError> {
    fn find(node: &Value) -> Option<Value> {
        match node {
            Value::Array(items) => items.iter().find_map(find),
            Value::Object(fields) => {
                if let Some(Value::Array(elements)) = fields.get("elements") {
                    let at = elements
                        .iter()
                        .position(|e| e["type"] == "const_string" && e["value"] == "emit");
                    if let Some(at) = at {
                        return elements.get(at + 1).cloned();
                    }
                }
                fields.values().find_map(find)
            }
            _ => None,
        }
    }
    let mut function = json!({"name": "emit", "parameters": parameters});
    if let Some(strict) = strict {
        function["strict"] = json!(strict);
    }
    let spec = spec_from_json(HY_V4).expect("the shipped Hy4 spec is valid");
    let constraints = plan_constraints_with(
        &spec,
        &ConstraintRequest {
            tools_json: &json!([{"type": "function", "function": function}]).to_string(),
            tool_choice: ToolChoice::Required,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: &[THINK_OPEN.1],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
        &PlanOptions::strict()
            .with_tool_call_policy(ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported),
    )?;
    let payload = serde_json::to_value(constraints.payload.expect("a grammar")).unwrap();
    Ok(find(&payload).expect("the call body names emit"))
}

/// MAX Serve's `hy_v4` tag (`tool_parser.py` `_call`) holds only a strict
/// tool with keys to its schema and gives every other tool free pairs
/// (`StarFormat(_argument())`), forced or not. A strict keyless tool that
/// closes the object takes no arguments, and one whose schema admits any object
/// takes free pairs. A strict keyless tool with any other schema is refused
/// under a `_reject_unsupported` policy, since free pairs would break the
/// schema the host asked to enforce. A tool that does not say `strict` is not
/// strict under the default policy.
#[test]
fn hy4_tool_arguments_by_strict_and_keys() {
    let keyed = json!({"type": "object", "properties": {"city": {"type": "string"}}});
    let ref17 = json!({
        "definitions": {"a_string": {"type": "string"}},
        "enum": [{"$ref": "#/definitions/a_string"}]
    });
    // The tags are tokens, as `_argument()`'s `TokenFormat` frames them.
    let free_pairs = json!({"type": "star", "content": {"type": "sequence", "elements": [
        {"type": "token", "token": 120_040},
        {"type": "any_text", "excludes": ["</arg_key:opensource>"]},
        {"type": "token", "token": 120_041},
        {"type": "token", "token": 120_042},
        {"type": "any_text", "excludes": ["</arg_value:opensource>"]},
        {"type": "token", "token": 120_043},
    ]}});

    let held = argument_part(keyed.clone(), Some(true)).unwrap();
    assert_eq!(held["type"], "json_schema");
    assert_eq!(held["json_schema"], keyed);
    assert_eq!(held["style"], "hy_v4_xml");
    assert_eq!(held["strict_mode"], false);
    assert_eq!(held["require_object_root"], true);
    assert_eq!(held["max_whitespace_cnt"], 1);
    for strict in [None, Some(false)] {
        assert_eq!(argument_part(keyed.clone(), strict).unwrap(), free_pairs);
        let pairs = argument_part(ref17.clone(), strict).unwrap();
        assert_eq!(pairs, free_pairs, "{strict:?}");
    }
    for strict in [Some(true), None, Some(false)] {
        let pairs = argument_part(json!({}), strict).unwrap();
        assert_eq!(pairs, free_pairs, "{strict:?}");
    }
    {
        let refused = argument_part(ref17.clone(), Some(true));
        assert!(
            matches!(
                refused,
                Err(PlanError::Reject(RejectReason::ToolParameterSchema { .. }))
            ),
            "{refused:?}"
        );
    }
    let closed = json!({"type": "object", "additionalProperties": false});
    let mut closed_ref17 = ref17;
    closed_ref17["additionalProperties"] = json!(false);
    assert_eq!(
        argument_part(closed_ref17.clone(), Some(true)).unwrap()["json_schema"],
        closed
    );
    assert_eq!(
        argument_part(closed_ref17, Some(false)).unwrap(),
        free_pairs
    );
}

// Cases below come from vLLM's `hy_v4` parsers at 7bce843
// (`tests/tool_parsers/test_hy_v4_tool_parser.py`, and one case per parser
// change since the Hy4-preview image's vLLM). Each runs one piece per
// character and again with each text run whole, and both must read the same.

/// The prompt tail of a `no_think` turn: the output starts in content.
const NO_THINK: [u32; 2] = [THINK_OPEN.1, THINK_CLOSE.1];

/// `text` parsed after `prompt_tail`, read the same in fine and coarse pieces.
fn parse_both(prompt_tail: &[u32], tools: &Value, text: &str) -> Outcome {
    let tools = tools.to_string();
    let fine = parse_after(prompt_tail, &tools, text);
    let coarse = parse_pieces(prompt_tail, &tools, &pieces(text, true));
    assert_eq!(fine, coarse, "fine and coarse pieces disagree on {text:?}");
    fine
}

fn record_tool(properties: Value) -> Value {
    json!([{"type": "function", "function": {"name": "record",
        "parameters": {"type": "object", "properties": properties}}}])
}

/// `record` called once per entry of `calls`, all in one section.
fn records(calls: &[&[(&str, &str)]]) -> String {
    let calls: Vec<String> = calls
        .iter()
        .map(|pairs| {
            let args: String = pairs.iter().map(|(k, v)| arg(k, v)).collect();
            format!("record{args}")
        })
        .collect();
    section(&calls)
}

fn calls_of(outcome: Outcome) -> Vec<Value> {
    assert_eq!(
        (outcome.reasoning.as_str(), outcome.content.as_str()),
        ("", "")
    );
    outcome
        .calls
        .into_iter()
        .map(|(name, args)| {
            assert_eq!(name, "record");
            args
        })
        .collect()
}

/// `test_whitespace_argument_name_preserves_value_type`: a key is the exact
/// schema property, whitespace included, and its value keeps its type.
#[test]
fn hy4_vllm_whitespace_key_keeps_its_value_type() {
    let values = [
        ("string", r#"  a"b\c  "#, json!(r#"  a"b\c  "#)),
        ("integer", "7", json!(7)),
        ("number", "1.5", json!(1.5)),
        ("boolean", "true", json!(true)),
        ("array", "[1, 2]", json!([1, 2])),
        ("object", r#"{"x": 1}"#, json!({"x": 1})),
        ("null", "null", Value::Null),
    ];
    for key in [" count ", "\tcount\n", " \t "] {
        for (kind, raw, value) in &values {
            let tools = record_tool(json!({ key: {"type": kind} }));
            assert_eq!(
                calls_of(parse_both(&NO_THINK, &tools, &records(&[&[(key, raw)]]))),
                [json!({ key: value })],
                "{key:?} {kind}"
            );
        }
    }
}

/// `test_whitespace_distinguishes_argument_names`.
#[test]
fn hy4_vllm_whitespace_distinguishes_keys() {
    for padded_is_integer in [true, false] {
        let (plain, padded) = if padded_is_integer {
            ("string", "integer")
        } else {
            ("integer", "string")
        };
        let tools = record_tool(json!({"count": {"type": plain}, " count ": {"type": padded}}));
        let expected = if padded_is_integer {
            json!({"count": "2", " count ": 7})
        } else {
            json!({"count": 2, " count ": "7"})
        };
        for pairs in [
            [("count", "2"), (" count ", "7")],
            [(" count ", "7"), ("count", "2")],
        ] {
            assert_eq!(
                calls_of(parse_both(&NO_THINK, &tools, &records(&[&pairs]))),
                std::slice::from_ref(&expected)
            );
        }
    }
}

/// `test_whitespace_argument_state_resets_between_calls`.
#[test]
fn hy4_vllm_argument_state_resets_between_calls() {
    let tools = record_tool(json!({" count ": {"type": "integer"}, " label ": {"type": "string"}}));
    let text = records(&[
        &[(" count ", "7"), (" label ", "first")],
        &[(" count ", "9")],
        &[(" label ", "last")],
    ]);
    assert_eq!(
        calls_of(parse_both(&NO_THINK, &tools, &text)),
        [
            json!({" count ": 7, " label ": "first"}),
            json!({" count ": 9}),
            json!({" label ": "last"}),
        ]
    );
}

/// vLLM resolves an argument's local `$ref` (pointer, escaped pointer or
/// anchor) up to three hops, and its `anyOf`/`oneOf` branches recursively;
/// a nullable value spelled `null` is null.
#[test]
fn hy4_vllm_schema_references_and_nulls_type_values() {
    let defs = json!({
        "N": {"type": "integer"},
        "A": {"$ref": "#/$defs/B"},
        "B": {"$ref": "#/$defs/C"},
        "C": {"$ref": "#/$defs/N"},
        "a/b": {"type": "integer"},
        "a b": {"type": "integer"},
        "T": {"$anchor": "count", "type": "integer"},
        "L": {"$ref": "#/$defs/L"},
    });
    let ref_or_null = json!({"anyOf": [{"$ref": "#/$defs/N"}, {"type": "null"}]});
    let nested = json!({"anyOf": [{"anyOf": [{"type": "integer"}]}, {"type": "boolean"}]});
    let int_or_null = json!({"oneOf": [{"type": ["integer", "null"]}]});
    let cases = [
        (json!({"$ref": "#/$defs/N"}), "7", json!(7)),
        (json!({"$ref": "#/$defs/a~1b"}), "7", json!(7)),
        (json!({"$ref": "#/$defs/a%20b"}), "7", json!(7)),
        (json!({"$ref": "#count"}), "7", json!(7)),
        (json!({"$ref": "#/$defs/B"}), "7", json!(7)),
        (json!({"$ref": "#/$defs/A"}), "7", json!("7")),
        (json!({"$ref": "#/$defs/L"}), "7", json!("7")),
        (ref_or_null.clone(), "7", json!(7)),
        (ref_or_null, "null", Value::Null),
        (nested.clone(), "7", json!(7)),
        (nested, "true", json!(true)),
        (int_or_null.clone(), "null", Value::Null),
        (int_or_null, "3", json!(3)),
        (json!({"type": ["string", "null"]}), "null", Value::Null),
        (json!({"type": ["string", "null"]}), "abc", json!("abc")),
        (
            json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
            "null",
            Value::Null,
        ),
    ];
    for (schema, raw, value) in cases {
        let tools = json!([{"type": "function", "function": {"name": "record", "parameters":
            {"type": "object", "properties": {"n": schema}, "$defs": defs}}}]);
        assert_eq!(
            calls_of(parse_both(&NO_THINK, &tools, &records(&[&[("n", raw)]]))),
            [json!({"n": value})],
            "{schema} {raw}"
        );
    }
}

/// vLLM reads a call marker without its section as a call, takes a name only
/// up to its own call's close, and keeps the last of a repeated key.
#[test]
fn hy4_vllm_call_framing() {
    let tools = json!([
        {"type": "function", "function": {"name": "ping",
            "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "record",
            "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}},
    ]);
    let ping = format!("{}ping{}", CALL_OPEN.0, CALL_CLOSE.0);
    let record = format!("{}record{}{}", CALL_OPEN.0, arg("n", "7"), CALL_CLOSE.0);
    let both = || vec![("ping", json!({})), ("record", json!({"n": 7}))];
    assert_eq!(
        parse_both(&NO_THINK, &tools, &format!("Hi{record}")),
        outcome("", "Hi", vec![("record", json!({"n": 7}))])
    );
    assert_eq!(
        parse_both(&NO_THINK, &tools, &format!("{ping}\n{record}")),
        outcome("", "", both())
    );
    assert_eq!(
        parse_both(
            &NO_THINK,
            &tools,
            &format!("{ping}{}{record}{}", SECTION_OPEN.0, SECTION_CLOSE.0)
        ),
        outcome("", "", both())
    );
    assert_eq!(
        parse_both(
            &NO_THINK,
            &tools,
            &format!("{}{ping}{record}{}", SECTION_OPEN.0, SECTION_CLOSE.0)
        ),
        outcome("", "", both())
    );
    // Once a section opens, text outside a call is not content.
    assert_eq!(
        parse_both(
            &NO_THINK,
            &tools,
            &format!("{}{ping}\n{record}{}", SECTION_OPEN.0, SECTION_CLOSE.0)
        ),
        outcome("", "", both())
    );
    let one = || vec![("record", json!({"n": 7}))];
    assert_eq!(
        parse_both(
            &NO_THINK,
            &tools,
            &format!("Hi{}{record}{}Done", SECTION_OPEN.0, SECTION_CLOSE.0)
        ),
        outcome("", "Hi", one())
    );
    assert_eq!(
        parse_both(&NO_THINK, &tools, &format!("Hi{record} Done")),
        outcome("", "Hi", one())
    );
    // A stray section close opens nothing: the text after it stays content.
    assert_eq!(
        parse_both(&NO_THINK, &tools, &format!("A{}B", SECTION_CLOSE.0)),
        outcome("", "AB", vec![])
    );
    let repeated = format!("record{}{}", arg("n", "1"), arg("n", "2"));
    assert_eq!(
        parse_both(&NO_THINK, &tools, &section(&[repeated])),
        outcome("", "", vec![("record", json!({"n": 2}))])
    );
}

/// vLLM's streamed reasoning drops every opener before the close, reads a
/// later one as content, and keeps an unclosed thought as reasoning.
#[test]
fn hy4_vllm_reasoning_streams() {
    let (open, close) = (THINK_OPEN.0, THINK_CLOSE.0);
    let none = json!([]);
    let thinking = [THINK_OPEN.1];
    assert_eq!(
        parse_both(&thinking, &none, &format!("A{open}B{close}C")),
        outcome("AB", "C", vec![])
    );
    assert_eq!(
        parse_both(&thinking, &none, &format!("R{close}C{open}D")),
        outcome("R", &format!("C{open}D"), vec![])
    );
    assert_eq!(
        parse_both(&thinking, &none, "Thinking"),
        outcome("Thinking", "", vec![])
    );
}
