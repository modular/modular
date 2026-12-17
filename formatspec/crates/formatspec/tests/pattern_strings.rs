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

//! A `pattern`-constrained string spelled as JSON, through the front door and
//! the compiled grammar, for a Qwen parameter's nested JSON and for a
//! `response_format` schema.
//!
//! A JSON Schema pattern constrains the decoded string, so the grammar has to
//! admit the escaped spelling of every character the pattern lets through, and
//! a top-level alternation has to stay inside the string's quotes.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintRequest, Constraints, FormatSpec, ReasoningIntent, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, spec_from_json,
    specs::QWEN3_5,
    testing::{certified_prompt, plan_holding_schemas},
};
use formatspec_engine::{GrammarRuntime, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::{Value, json};

/// Ids 0 to 255 are the stop and unused markers; each id from 256 is one byte.
const BYTE_BASE: u32 = 256;
const STOP: TokenId = TokenId(0);

fn vocab() -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = (0..BYTE_BASE)
        .map(|id| format!("<unused{id}>").into_bytes())
        .collect();
    encoded[0] = Vec::new();
    encoded.extend((0u16..256).map(|byte| vec![byte as u8]));
    VocabInfo {
        encoded_vocab: encoded,
        vocab_size: VocabSize(512),
        eos_token_ids: vec![STOP],
        specials: Vec::new(),
    }
}

fn qwen() -> FormatSpec {
    spec_from_json(QWEN3_5).expect("the shipped Qwen 3.5 spec loads")
}

fn plan_request(
    spec: &FormatSpec,
    tools: &Value,
    tool_choice: ToolChoice,
    response_schema: Option<&str>,
) -> Constraints {
    plan_holding_schemas(
        spec,
        &ConstraintRequest {
            tools_json: &tools.to_string(),
            tool_choice,
            response_schema,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Off,
        },
        &certified_prompt(),
    )
    .expect("the front door plans this request")
}

/// A forced call to `f` whose one parameter `p` has `parameter`.
fn plan_tool(spec: &FormatSpec, parameter: &Value) -> Constraints {
    let parameters = json!({"type": "object", "properties": {"p": parameter}, "required": ["p"]});
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": parameters}}]);
    plan_request(spec, &tools, ToolChoice::Required, None)
}

/// A turn whose whole output is `schema`.
fn plan_response(spec: &FormatSpec, schema: &Value) -> Constraints {
    plan_request(
        spec,
        &json!([]),
        ToolChoice::None,
        Some(&schema.to_string()),
    )
}

/// An object holding one string `s` constrained by `pattern`.
fn holder(pattern: &str) -> Value {
    json!({
        "type": "object",
        "properties": {"s": {"type": "string", "pattern": pattern}},
        "required": ["s"]
    })
}

/// The call frame the chat template writes for `p` holding `wire`, a value
/// already spelled as the template spells it.
fn call_frame(wire: &str) -> String {
    format!(
        "<tool_call>\n<function=f>\n<parameter=p>\n{wire}\n</parameter>\n</function>\n</tool_call>"
    )
}

/// `{"s": ...}` as `tojson` spells it, with the string's JSON escapes.
fn nested(s: &str) -> String {
    format!("{{\"s\": {}}}", Value::from(s))
}

/// Whether the grammar takes `text` byte by byte and may end the turn after it.
fn serves(constraints: &Constraints, text: &str) -> bool {
    let payload = constraints
        .payload
        .as_ref()
        .expect("the request carries a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    let mut session = GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .expect("a pattern-constrained string compiles");
    for byte in text.bytes() {
        let token = TokenId(BYTE_BASE + u32::from(byte));
        session.fill();
        if !session.mask().is_allowed(token) {
            return false;
        }
        assert_eq!(session.try_consume_tokens(&[token]), 1);
    }
    session.fill();
    session.mask().is_allowed(STOP)
}

/// The arguments the parser reads back from `text`, asserting the call closed.
fn read_back(spec: &FormatSpec, constraints: &Constraints, text: &str) -> Value {
    read_back_pieces(spec, constraints, &[text])
}

/// The arguments the parser reads back from `pieces` streamed in order.
fn read_back_pieces(spec: &FormatSpec, constraints: &Constraints, pieces: &[&str]) -> Value {
    let parser = parser_for(spec, &constraints.seed).expect("the Qwen spec has a parser");
    let pieces: Vec<Piece> = pieces
        .iter()
        .map(|text| Piece::Text {
            text: (*text).to_string(),
        })
        .collect();
    let events = run(parser, &pieces);
    let mut arguments = String::new();
    for event in &events {
        match event {
            Event::ToolCallArgsDelta { text, .. } => arguments.push_str(text),
            Event::ToolCallEnd { partial, .. } => assert!(!partial, "{arguments}"),
            _ => {}
        }
    }
    serde_json::from_str(&arguments).expect("the arguments are JSON")
}

/// `.` admits `"`, `\` and a tab in the decoded string, so their JSON
/// escapes must pass where a pattern constrains a nested JSON string.
#[test]
fn a_dot_pattern_in_nested_json_admits_escapes() {
    let spec = qwen();
    let constraints = plan_tool(&spec, &holder("^.+$"));
    for decoded in ["abc", "say \"hi\"", "a\\b", "a\tb"] {
        let text = call_frame(&nested(decoded));
        assert!(serves(&constraints, &text), "{text:?}");
        assert_eq!(
            read_back(&spec, &constraints, &text),
            json!({"p": {"s": decoded}})
        );
    }
    for raw in ["{\"s\": \"a\u{1}b\"}", "{\"s\": \"a\nb\"}"] {
        assert!(!serves(&constraints, &call_frame(raw)), "{raw:?}");
    }
}

/// ECMA-262 `.` matches no line terminator, so neither its escape nor its raw
/// character passes.
#[test]
fn a_dot_pattern_refuses_line_terminators() {
    let spec = qwen();
    let constraints = plan_tool(&spec, &holder("^.+$"));
    for decoded in ["a\nb", "a\rb", "a\u{2028}b", "a\u{2029}b"] {
        let text = call_frame(&nested(decoded));
        assert!(!serves(&constraints, &text), "{text:?}");
    }
}

/// A negated class or shorthand admits the escape of each JSON-unsafe
/// character it admits, and not the escape of one it excludes.
#[test]
fn negated_atoms_admit_exactly_the_escapes_of_what_they_admit() {
    let spec = qwen();
    for (pattern, admitted, refused) in [
        ("^[^\"]+$", &["a\\b", "a\nb"][..], &["a\"b"][..]),
        ("^[^\\\\]+$", &["a\"b", "a\nb"], &["a\\b"]),
        ("^[^\\n]+$", &["a\"b", "a\tb"], &["a\nb"]),
        ("^\\D+$", &["a\"b", "a\\b", "a\nb"], &["a1b"]),
        ("^\\W+$", &["\"", "\\", "\n"], &["a"]),
        ("^\\S+$", &["a\"b", "a\\b", "a[b"], &["a\nb", "a b"]),
    ] {
        let constraints = plan_tool(&spec, &holder(pattern));
        for decoded in admitted {
            let text = call_frame(&nested(decoded));
            assert!(serves(&constraints, &text), "{pattern} {text:?}");
            assert_eq!(
                read_back(&spec, &constraints, &text),
                json!({"p": {"s": decoded}})
            );
        }
        for decoded in refused {
            let text = call_frame(&nested(decoded));
            assert!(!serves(&constraints, &text), "{pattern} {text:?}");
        }
    }
}

/// Under a counted repeat the negated atoms keep their escape-free class, so
/// plain text passes and a character that needs an escape does not.
#[test]
fn a_counted_repeat_admits_only_escape_free_text() {
    let spec = qwen();
    for (pattern, admitted, refused) in [
        ("^.{1,100}$", "plain text", "say \"hi\""),
        ("^[^<>]{1,256}$", "plain text", "a\\b"),
        ("^(a.){1,3}$", "abac", "a\""),
    ] {
        let constraints = plan_tool(&spec, &holder(pattern));
        let text = call_frame(&nested(admitted));
        assert!(serves(&constraints, &text), "{pattern} {text:?}");
        assert_eq!(
            read_back(&spec, &constraints, &text),
            json!({"p": {"s": admitted}})
        );
        let text = call_frame(&nested(refused));
        assert!(!serves(&constraints, &text), "{pattern} {text:?}");
    }
}

/// A patternProperties key is a quoted string too, so each branch of a
/// top-level alternation opens and closes the key.
#[test]
fn an_alternation_key_pattern_closes_every_branch() {
    let spec = qwen();
    let parameter = json!({
        "type": "object",
        "patternProperties": {"^a$|^b$": {"type": "integer"}}
    });
    let constraints = plan_tool(&spec, &parameter);
    for (wire, arguments) in [
        ("{\"a\": 1}", json!({"a": 1})),
        ("{\"b\": 2}", json!({"b": 2})),
    ] {
        let text = call_frame(wire);
        assert!(serves(&constraints, &text), "{text:?}");
        assert_eq!(
            read_back(&spec, &constraints, &text),
            json!({"p": arguments})
        );
    }
    assert!(!serves(&constraints, &call_frame("{\"c\": 1}")));
}

/// The length analysis drops the anchors that start and end each branch, so
/// a bounded alternation is measured and served rather than refused.
#[test]
fn an_anchored_alternation_with_a_length_bound_is_served() {
    let spec = qwen();
    let parameter = json!({"type": "string", "pattern": "^a$|^bb$", "maxLength": 5});
    let constraints = plan_tool(
        &spec,
        &json!({"type": "object", "properties": {"s": parameter}, "required": ["s"]}),
    );
    for decoded in ["a", "bb"] {
        assert!(
            serves(&constraints, &call_frame(&nested(decoded))),
            "{decoded:?}"
        );
    }
    assert!(!serves(&constraints, &call_frame(&nested("ab"))));
}

/// The parser reads an escape back whole when a stream splits it.
#[test]
fn a_stream_split_inside_an_escape_reads_back_whole() {
    let spec = qwen();
    let constraints = plan_tool(&spec, &holder("^.+$"));
    let decoded = "say \"hi\" a\\b";
    let text = call_frame(&nested(decoded));
    assert!(serves(&constraints, &text), "{text:?}");
    for (at, _) in text.match_indices('\\') {
        let pieces = [&text[..=at], &text[at + 1..]];
        assert_eq!(
            read_back_pieces(&spec, &constraints, &pieces),
            json!({"p": {"s": decoded}}),
            "split after byte {at}"
        );
    }
}

/// A top-level alternation is one string body, so each branch opens and
/// closes the same quotes.
#[test]
fn an_alternation_pattern_in_nested_json_closes_every_branch() {
    let spec = qwen();
    let constraints = plan_tool(&spec, &holder("^[a-z]+$|^[0-9]+$"));
    for decoded in ["abc", "123"] {
        let text = call_frame(&nested(decoded));
        assert!(serves(&constraints, &text), "{text:?}");
        assert_eq!(
            read_back(&spec, &constraints, &text),
            json!({"p": {"s": decoded}})
        );
    }
    for decoded in ["12a", "abc123", ""] {
        assert!(
            !serves(&constraints, &call_frame(&nested(decoded))),
            "{decoded:?}"
        );
    }
}

#[test]
fn a_response_format_pattern_admits_escapes_and_alternations() {
    let spec = qwen();
    let dot = plan_response(&spec, &holder("^.+$"));
    for decoded in ["say \"hi\"", "a\\b", "a\tb"] {
        assert!(serves(&dot, &nested(decoded)), "{decoded:?}");
    }
    for decoded in ["a\nb", "a\rb", "a\u{2028}b"] {
        assert!(!serves(&dot, &nested(decoded)), "{decoded:?}");
    }
    assert!(!serves(&dot, "{\"s\": \"a\u{1}b\"}"));

    let counted = plan_response(&spec, &holder("^.{1,100}$"));
    assert!(serves(&counted, &nested("plain text")));
    assert!(!serves(&counted, &nested("say \"hi\"")));

    let alternation = plan_response(&spec, &holder("^[a-z]+$|^[0-9]+$"));
    assert!(serves(&alternation, &nested("abc")));
    assert!(serves(&alternation, &nested("123")));
    assert!(!serves(&alternation, &nested("12a")));
}

/// What already worked keeps working: a grouped alternation, a positive class,
/// and a bare top-level Qwen value, whose bytes are the decoded string itself.
#[test]
fn patterns_that_already_held_are_unchanged() {
    let spec = qwen();
    let grouped = plan_tool(&spec, &holder("^([a-z]+|[0-9]+)$"));
    for decoded in ["abc", "123"] {
        assert!(
            serves(&grouped, &call_frame(&nested(decoded))),
            "{decoded:?}"
        );
    }
    assert!(!serves(&grouped, &call_frame(&nested("12a"))));

    let positive = plan_tool(&spec, &holder("^[a-z]+$"));
    assert!(serves(&positive, &call_frame(&nested("abc"))));
    assert!(!serves(&positive, &call_frame(&nested("ABC"))));
    assert!(!serves(&positive, &call_frame(&nested("a\\b"))));

    let bare_dot = plan_tool(&spec, &json!({"type": "string", "pattern": "^.+$"}));
    for raw in ["say \"hi\"", "a\\b"] {
        let text = call_frame(raw);
        assert!(serves(&bare_dot, &text), "{raw:?}");
        assert_eq!(read_back(&spec, &bare_dot, &text), json!({"p": raw}));
    }
    let bare_class = plan_tool(&spec, &json!({"type": "string", "pattern": "^[a-z]+$"}));
    assert!(serves(&bare_class, &call_frame("abc")));
    assert!(!serves(&bare_class, &call_frame("ABC")));
}
