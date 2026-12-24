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

//! A Qwen parameter holding an object whose keys a pattern names, from the front
//! door through the compiled grammar to the parser, over the bytes the chat
//! template writes.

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

fn plan(spec: &FormatSpec, parameters: &Value) -> Constraints {
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": parameters}}]);
    plan_holding_schemas(
        spec,
        &ConstraintRequest {
            tools_json: &tools.to_string(),
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Off,
        },
        &certified_prompt(),
    )
    .expect("the front door plans this request")
}

/// One call frame as the chat template writes it: `<parameter=KEY>\n` VALUE
/// `\n</parameter>\n` per argument, a container value as `tojson` spells it.
fn call_frame(arguments: &Value) -> String {
    let mut frame = String::from("<tool_call>\n<function=f>\n");
    for (key, value) in arguments.as_object().expect("arguments are an object") {
        let value = tojson(value);
        frame.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
    }
    frame.push_str("</function>\n</tool_call>");
    frame
}

/// `value` with the `", "` and `": "` separators of the template's `tojson`.
fn tojson(value: &Value) -> String {
    match value {
        Value::Object(members) => {
            let members: Vec<String> = members
                .iter()
                .map(|(key, value)| format!("{}: {}", Value::from(key.as_str()), tojson(value)))
                .collect();
            format!("{{{}}}", members.join(", "))
        }
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(tojson).collect();
            format!("[{}]", items.join(", "))
        }
        scalar => scalar.to_string(),
    }
}

/// Whether the grammar takes `text` byte by byte and may end the turn after it.
fn serves(constraints: &Constraints, text: &str) -> bool {
    let payload = constraints
        .payload
        .as_ref()
        .expect("a tools request carries a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    let mut session = GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .expect("a pattern-keyed object below the tag compiles");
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
    read_back_pieces(
        spec,
        constraints,
        &[Piece::Text {
            text: text.to_string(),
        }],
    )
}

/// [`read_back`] with `text` streamed one character per piece.
fn read_back_streamed(spec: &FormatSpec, constraints: &Constraints, text: &str) -> Value {
    let pieces: Vec<Piece> = text
        .chars()
        .map(|character| Piece::Text {
            text: character.to_string(),
        })
        .collect();
    read_back_pieces(spec, constraints, &pieces)
}

fn read_back_pieces(spec: &FormatSpec, constraints: &Constraints, pieces: &[Piece]) -> Value {
    let parser = parser_for(spec, &constraints.seed).expect("the Qwen spec has a parser");
    let events = run(parser, pieces);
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

/// Production's two most refused shapes, reduced: a parameter holding an
/// object whose keys a pattern names, open and closed.
#[test]
fn a_pattern_keyed_object_parameter_compiles_serves_and_reads_back() {
    let spec = qwen();
    let open = json!({
        "type": "object",
        "properties": {"m": {
            "type": "object",
            "patternProperties": {"^[a-z_]+$": {"type": "string"}}
        }},
        "required": ["m"]
    });
    let closed = json!({
        "type": "object",
        "properties": {"m": {
            "type": "object",
            "patternProperties": {"^[A-Z_]+$": {"type": "string"}},
            "additionalProperties": false
        }},
        "required": ["m"]
    });
    for (parameters, arguments, stray) in [
        (
            open,
            json!({"m": {"abc_def": "x", "b": "y"}}),
            json!({"m": {"ABC": "x"}}),
        ),
        (
            closed,
            json!({"m": {"ABC_D": "x"}}),
            json!({"m": {"abc": "x"}}),
        ),
    ] {
        let constraints = plan(&spec, &parameters);
        let text = call_frame(&arguments);
        assert!(serves(&constraints, &text), "{arguments}");
        assert!(!serves(&constraints, &call_frame(&stray)), "{stray}");
        assert_eq!(read_back(&spec, &constraints, &text), arguments);
    }
}

/// An object-valued parameter is read as one balanced JSON value, so a nested
/// key or string value may spell the parameter's close literal.
#[test]
fn a_nested_close_literal_compiles_serves_and_reads_back() {
    let spec = qwen();
    let pattern_keyed = json!({
        "type": "object",
        "properties": {"m": {
            "type": "object",
            "patternProperties": {"^[a-z_]+$": {"type": "string"}}
        }},
        "required": ["m"]
    });
    let open = json!({
        "type": "object",
        "properties": {"m": {"type": "object", "additionalProperties": {"type": "string"}}},
        "required": ["m"]
    });
    for (parameters, arguments) in [
        (
            pattern_keyed,
            json!({"m": {"a": "</parameter>", "b": "x\n</parameter>\n</function>"}}),
        ),
        (
            open,
            json!({"m": {"</parameter>": "</parameter>", "a\"</parameter>": "y"}}),
        ),
    ] {
        let constraints = plan(&spec, &parameters);
        let text = call_frame(&arguments);
        assert!(serves(&constraints, &text), "{arguments}");
        assert_eq!(read_back(&spec, &constraints, &text), arguments);
        assert_eq!(read_back_streamed(&spec, &constraints, &text), arguments);
    }
}

/// A key pattern that can spell the close literal compiles too, since the reader
/// reads the whole balanced value.
#[test]
fn a_key_pattern_that_can_spell_the_close_literal_compiles_serves_and_reads_back() {
    let spec = qwen();
    for (pattern, arguments, stray) in [
        (
            "^.*$",
            json!({"m": {"</parameter>": "x", "</function></tool_call>": "</parameter>"}}),
            None,
        ),
        (
            "^[^/]+$",
            json!({"m": {"<parameter=m>": "x", "a<b": "</parameter>"}}),
            Some(json!({"m": {"</parameter>": "x"}})),
        ),
    ] {
        let parameters = json!({
            "type": "object",
            "properties": {"m": {
                "type": "object",
                "patternProperties": {pattern: {"type": "string"}}
            }},
            "required": ["m"]
        });
        let constraints = plan(&spec, &parameters);
        let text = call_frame(&arguments);
        assert!(serves(&constraints, &text), "{arguments}");
        if let Some(stray) = stray {
            assert!(!serves(&constraints, &call_frame(&stray)), "{stray}");
        }
        assert_eq!(read_back(&spec, &constraints, &text), arguments);
        assert_eq!(read_back_streamed(&spec, &constraints, &text), arguments);
    }
}
