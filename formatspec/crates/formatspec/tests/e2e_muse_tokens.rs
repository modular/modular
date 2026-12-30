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

//! The shipped Muse grammars, compiled by the real backend and driven byte by
//! byte from the token after `<|eom|>`, where the gate starts them: each
//! parameter's value is held to its schema the way the template writes it, a
//! string bare and every other type as JSON. An `auto` turn is free, channel
//! framing ids included, until the model opens the call section.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintRequest, Constraints, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice,
    events::{
        Piece,
        testing::{args_of, run},
    },
    parser_for, plan_constraints, spec_from_json,
    specs::MUSE,
};
use formatspec_engine::{GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::{Value, json};

/// The channel markers the checkpoint's vocabulary marks `special`.
const SPECIAL_ADDED: [(u32, &str); 4] = [
    (200_007, "<|eom|>"),
    (200_008, "<|eot|>"),
    (200_022, "<|start|>"),
    (200_023, "<|message|>"),
];

/// Byte `b` is token `b`, the loosest tokenization a mask has to be right for.
fn vocab() -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = vec![Vec::new(); 200_064];
    for byte in 0u16..256 {
        encoded[usize::from(byte)] = vec![byte as u8];
    }
    for (id, text) in SPECIAL_ADDED {
        encoded[id as usize] = text.as_bytes().to_vec();
    }
    VocabInfo {
        vocab_size: VocabSize(200_064),
        encoded_vocab: encoded,
        eos_token_ids: vec![TokenId(200_008)],
        specials: SPECIAL_ADDED
            .iter()
            .map(|&(id, text)| (TokenId(id), text.as_bytes().to_vec()))
            .collect(),
    }
}

fn required(parameters: &Value) -> Constraints {
    plan(parameters, ToolChoice::Required, true)
}

fn plan(parameters: &Value, tool_choice: ToolChoice, parallel_tool_calls: bool) -> Constraints {
    let constraints = planned(parameters, tool_choice, parallel_tool_calls);
    assert!(constraints.dropped.is_empty(), "{:?}", constraints.dropped);
    constraints
}

fn planned(parameters: &Value, tool_choice: ToolChoice, parallel_tool_calls: bool) -> Constraints {
    let spec = spec_from_json(MUSE).expect("the shipped Muse spec is valid");
    let tools = json!([{"type": "function", "function": {
        "name": "f", "strict": true, "parameters": parameters,
    }}])
    .to_string();
    plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: &tools,
            tool_choice,
            response_schema: None,
            parallel_tool_calls,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request")
}

fn session(constraints: &Constraints) -> MatcherSession {
    let payload = constraints.payload.as_ref().expect("tools need a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .expect("the fold's grammar is admitted")
}

/// Whether the grammar takes `text` byte by byte from where `session` is,
/// consuming what it takes.
fn takes(session: &mut MatcherSession, text: &str) -> bool {
    for b in text.bytes() {
        session.fill();
        let token = TokenId(u32::from(b));
        if session.error().is_some() || !session.mask().is_allowed(token) {
            return false;
        }
        assert_eq!(session.try_consume_tokens(&[token]), 1);
    }
    true
}

/// Whether the mask at `session`'s position allows `token`.
fn allows(session: &mut MatcherSession, token: u32) -> bool {
    session.fill();
    session.error().is_none() && session.mask().is_allowed(TokenId(token))
}

/// Takes the special `token`, which the mask must allow.
fn take(session: &mut MatcherSession, token: u32) {
    assert!(allows(session, token), "{token} is masked");
    assert_eq!(session.try_consume_tokens(&[TokenId(token)]), 1);
}

const HEAD: &str = "<atem:function_calls>\n<atem:invoke name=\"f\">\n";

fn parameter(key: &str, value: &str) -> String {
    format!("<atem:parameter name=\"{key}\">{value}</atem:parameter>\n")
}

/// Whether a call writing `parameters` in order is taken through its close.
/// The section closes right after the invoke: the fold has no seam there.
fn admits(schema: &Value, parameters: &[(&str, &str)]) -> bool {
    let mut session = session(&required(schema));
    let body: String = parameters.iter().map(|(k, v)| parameter(k, v)).collect();
    takes(
        &mut session,
        &format!("{HEAD}{body}</atem:invoke></atem:function_calls>"),
    )
}

#[test]
fn a_string_const_is_spelled() {
    let schema = json!({"type": "object", "properties": {
        "version": {"const": "2.0"}, "name": {"type": "string"},
    }, "required": ["version", "name"], "additionalProperties": false});
    assert!(admits(&schema, &[("version", "2.0"), ("name", "my-api")]));
    assert!(!admits(&schema, &[("version", "3"), ("name", "my-api")]));
    assert!(!admits(&schema, &[("name", "my-api")]));
}

#[test]
fn a_string_is_any_text_and_other_types_are_json() {
    let schema = json!({"type": "object", "properties": {
        "zip": {"type": "string"},
        "count": {"type": "integer"},
        "score": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "tags": {"type": ["array", "null"], "items": {"type": "string"}},
    }, "required": ["zip", "count", "score", "tags"], "additionalProperties": false});
    let call = |count, score, tags| {
        admits(
            &schema,
            &[
                ("zip", "62701"),
                ("count", count),
                ("score", score),
                ("tags", tags),
            ],
        )
    };
    assert!(call("42", "null", r#"["a", "b"]"#));
    assert!(call("42", "1.5", "null"));
    assert!(!call("forty", "null", "null"));
    assert!(!call("42", "true", "null"));
    assert!(!call("42", "null", "[1, 2]"));
}

#[test]
fn an_enum_branch_is_spelled_beside_its_json_branch() {
    let schema = json!({"type": "object", "properties": {
        "priority": {"anyOf": [
            {"type": "string", "enum": ["low", "medium", "high"]}, {"type": "integer"},
        ]},
    }, "required": ["priority"], "additionalProperties": false});
    assert!(admits(&schema, &[("priority", "low")]));
    assert!(admits(&schema, &[("priority", "5")]));
    assert!(!admits(&schema, &[("priority", "urgent")]));
}

/// A recursive `$defs` entry reached from a top-level value compiles and holds
/// its nested enum.
#[test]
fn a_referenced_value_carries_its_definitions() {
    let schema = json!({"type": "object", "properties": {"root": {"$ref": "#/$defs/Node"}},
        "$defs": {"Node": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["file", "directory"]},
            "children": {"type": ["array", "null"], "items": {"$ref": "#/$defs/Node"}},
        }, "required": ["kind", "children"]}},
        "required": ["root"], "additionalProperties": false});
    let node = |kind: &str| {
        format!(r#"{{"kind": "directory", "children": [{{"kind": "{kind}", "children": null}}]}}"#)
    };
    assert!(admits(&schema, &[("root", &node("file"))]));
    assert!(!admits(&schema, &[("root", &node("socket"))]));
}

/// An open object takes extra names, but never a declared one, whose value
/// only its own tag reads.
#[test]
fn an_extra_parameter_cannot_reuse_a_declared_name() {
    let schema = json!({"type": "object", "properties": {
        "name": {"type": "string"}, "count": {"type": "integer"},
    }, "required": ["name"]});
    assert!(admits(&schema, &[("name", "a"), ("count", "1")]));
    assert!(admits(&schema, &[("name", "a"), ("note", "anything")]));
    assert!(!admits(
        &schema,
        &[("name", "a"), ("note", "x"), ("count", "1")]
    ));
    assert!(!admits(&schema, &[("name", "a"), ("count", "one")]));
}

/// A property count over an open object whose declared properties are all
/// required is held by the number of extra tags.
#[test]
fn a_property_count_is_held_by_the_extra_tags() {
    let schema = json!({"type": "object", "properties": {"name": {"type": "string"}},
        "required": ["name"], "minProperties": 3});
    assert!(admits(
        &schema,
        &[("name", "Alice"), ("age", "30"), ("email", "a@b.c")]
    ));
    assert!(!admits(&schema, &[("name", "Alice"), ("age", "30")]));
}

const EOM: u32 = 200_007;
const EOT: u32 = 200_008;
const START: u32 = 200_022;
const MESSAGE: u32 = 200_023;
const FRAMING: [u32; 4] = [START, MESSAGE, EOM, EOT];

const COUNTED: &str = r#"{"type": "object", "properties": {"count": {"type": "integer"}},
    "required": ["count"], "additionalProperties": false}"#;

fn auto(parallel_tool_calls: bool) -> MatcherSession {
    let schema: Value = serde_json::from_str(COUNTED).expect("JSON");
    let constraints = plan(&schema, ToolChoice::Auto, parallel_tool_calls);
    let payload = constraints.payload.as_ref().expect("tools need a grammar");
    assert_eq!(payload.gate().suspend_until, vec![TokenId(EOM)]);
    assert!(payload.gate().trigger.is_empty());
    session(&constraints)
}

/// Opens `recipient`'s message the way the template frames it.
fn open(session: &mut MatcherSession, recipient: &str) {
    take(session, START);
    assert!(takes(session, &format!("assistant to={recipient}")));
    take(session, MESSAGE);
}

/// Before the section every framing id and any text is open; inside it the
/// value fold holds, and the framing ids are masked until the section closes.
#[test]
fn an_auto_turn_is_free_until_the_section_opens() {
    let call = |count: &str| {
        let mut session = auto(true);
        for id in FRAMING {
            assert!(
                allows(&mut session, id),
                "{id} is masked before the section"
            );
        }
        open(&mut session, "commentary");
        assert!(takes(
            &mut session,
            "Checking <atem:function_call first, {\"count\": \"x\"}."
        ));
        for id in FRAMING {
            assert!(allows(&mut session, id), "{id} is masked in a free body");
        }
        take(&mut session, EOM);
        open(&mut session, "f");
        assert!(takes(&mut session, HEAD));
        for id in FRAMING {
            assert!(!allows(&mut session, id), "{id} is open inside the section");
        }
        if !takes(&mut session, &parameter("count", count)) {
            return false;
        }
        assert!(takes(&mut session, "</atem:invoke></atem:function_calls>"));
        for id in FRAMING {
            assert!(allows(&mut session, id), "{id} is masked after the section");
        }
        true
    };
    assert!(call("42"));
    assert!(!call("\"42\""));
    assert!(!call("forty-two"));
}

/// A turn that answers in text, a header at a time, never needs the section.
#[test]
fn an_auto_turn_may_answer_in_text() {
    let mut session = auto(true);
    open(&mut session, "user");
    assert!(takes(
        &mut session,
        "It is sunny in Paris.\n<atem:invoke> stays text here."
    ));
    assert!(allows(&mut session, EOT));
}

/// `parallel_tool_calls: false` admits one section; the parallel default
/// opens one per call message.
#[test]
fn a_serial_auto_turn_takes_one_section() {
    let second = |parallel| {
        let mut session = auto(parallel);
        open(&mut session, "f");
        let section = format!(
            "{HEAD}{}</atem:invoke></atem:function_calls>",
            parameter("count", "1")
        );
        assert!(takes(&mut session, &section));
        take(&mut session, EOM);
        open(&mut session, "f");
        takes(&mut session, &section)
    };
    assert!(second(true));
    assert!(!second(false));
}

/// A strict tool whose one required parameter, `value`, takes `schema`.
fn wrapped(schema: &Value) -> Value {
    json!({"type": "object", "properties": {"value": schema},
        "required": ["value"], "additionalProperties": false})
}

/// The arguments the channel reader returns for the call writing `call`.
fn read(constraints: &Constraints, call: &str) -> Value {
    let spec = spec_from_json(MUSE).expect("the shipped Muse spec is valid");
    let parser = parser_for(&spec, &constraints.seed).expect("the plan seeds a parser");
    let pieces = [
        Piece::Special { id: TokenId(START) },
        Piece::Text {
            text: "assistant".to_owned(),
        },
        Piece::Special {
            id: TokenId(MESSAGE),
        },
        Piece::Text {
            text: call.to_owned(),
        },
        Piece::Special { id: TokenId(EOM) },
    ];
    serde_json::from_str(&args_of(&run(parser, &pieces))).expect("the reader writes JSON")
}

/// Text at a position the fold spells bare is free, so the reader keeps its
/// JSON reading only where the schema admits it; otherwise the raw text,
/// which the schema accepts as a string. Each value breaks its schema read
/// as JSON.
#[test]
fn bare_text_is_read_as_json_only_where_the_schema_admits_it() {
    let kept = [
        (
            json!({"items": [{}], "additionalItems": {"type": "integer"}}),
            r#"[1, "not-an-integer"]"#,
        ),
        (
            json!({"items": {"type": "integer"}, "additionalItems": {"type": "string"}}),
            r#"["1", "2", "3"]"#,
        ),
        (
            json!({"properties": {"foo": {}, "bar": {}}, "patternProperties": {"^v": {}},
                "additionalProperties": false}),
            r#"{"foo": 1, "baz": 2}"#,
        ),
        (
            json!({"properties": {"foo": {}, "bar": {}},
                "additionalProperties": {"type": "boolean"}}),
            r#"{"value": {"foo": "hello", "bar": 42, "extraFlag": "true"}}"#,
        ),
        (
            json!({"anyOf": [
                {"properties": {"bar": {"type": "integer"}}, "required": ["bar"]},
                {"properties": {"foo": {"type": "string"}}, "required": ["foo"]},
            ]}),
            r#"{"bar": "42"}"#,
        ),
        (json!({"contains": {"minimum": 5}}), "[1, 2, 3, 4]"),
        (json!({"contains": {"const": 5}}), "[1, 2, 3, 4]"),
        (json!({"contains": false}), "[1, 2, 3]"),
        (json!({"items": {"type": "integer"}}), r#"[1, "2"]"#),
        (
            json!({"items": [{"type": "boolean"}, {"type": "boolean"}], "uniqueItems": false}),
            r#"["true", false]"#,
        ),
        (
            json!({"type": ["string", "array"], "items": {"type": "integer"}}),
            r#"[1, "2"]"#,
        ),
    ];
    let decoded = [
        (
            json!({"items": {"type": "integer"}}),
            "[1, 2]",
            json!([1, 2]),
        ),
        (
            json!({"type": ["string", "array"], "items": {"type": "integer"}}),
            "[1, 2]",
            json!([1, 2]),
        ),
        (
            json!({"type": "array", "items": {"type": "integer"}}),
            "[1, 2]",
            json!([1, 2]),
        ),
        (
            json!({"properties": {"bar": {"type": "integer"}}, "required": ["bar"]}),
            r#"{"bar": 42}"#,
            json!({"bar": 42}),
        ),
        (
            json!({"items": {"type": "integer"}}),
            "hello world",
            json!("hello world"),
        ),
    ];
    let cases = kept
        .into_iter()
        .map(|(schema, text)| (schema, text, json!(text)))
        .chain(decoded);
    for (schema, text, expected) in cases {
        for choice in [ToolChoice::Required, ToolChoice::Named("f".into())] {
            let constraints = plan(&wrapped(&schema), choice, true);
            let call = format!(
                "{HEAD}{}</atem:invoke></atem:function_calls>",
                parameter("value", text)
            );
            assert!(takes(&mut session(&constraints), &call), "{schema} {text}");
            assert_eq!(
                read(&constraints, &call),
                json!({"value": expected}),
                "{schema} {text}"
            );
        }
    }
}

/// A value nothing satisfies cannot be spelled, so a strict tool with one is
/// refused rather than served free text.
#[test]
fn a_false_value_schema_is_dropped() {
    for schema in [json!(false), json!({"anyOf": [false, false]})] {
        for choice in [ToolChoice::Required, ToolChoice::Named("f".into())] {
            let constraints = planned(&wrapped(&schema), choice, true);
            let dropped: Vec<_> = constraints
                .dropped
                .iter()
                .map(|d| (d.tool.as_str(), d.parameter.as_str(), d.keyword))
                .collect();
            assert_eq!(dropped, [("f", "value", "false")], "{schema}");
            assert!(constraints.offered.iter().all(|offered| offered.strict));
        }
    }
}
