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

//! Gemma 4's argument keys and string values, written by the shipped spec's
//! grammar and read back by its parser.
//!
//! The template writes every key verbatim before its colon, at every depth, so
//! a key the schema does not list may be any name the reader takes back:
//! `備考`, `Offset (°C)`, `Lead time, days`. A grammar holding such a key to an
//! identifier charset makes the model rewrite it (`remarks`), so a replayed
//! call comes back changed (AGENT-920).

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintRequest, Constraints, ReasoningIntent, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, spec_from_json,
    specs::GEMMA4,
    testing::{certified_prompt, plan_holding_schemas},
};
use formatspec_engine::{GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::{Value, json};

const STOP: TokenId = TokenId(0);
/// Byte `b` is the token at `BYTE_BASE + b`, clear of the spec's marker ids.
const BYTE_BASE: u32 = 256;
const TOOL_CALL_OPEN: u32 = 48;
const TOOL_CALL_CLOSE: u32 = 49;
const STRING_DELIM: u32 = 52;

/// The spec's id-delivered markers at their ids, then one token per byte.
fn vocab() -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = (0..BYTE_BASE)
        .map(|id| format!("<unused{id}>").into_bytes())
        .collect();
    encoded[0] = Vec::new();
    encoded[TOOL_CALL_OPEN as usize] = b"<|tool_call>".to_vec();
    encoded[TOOL_CALL_CLOSE as usize] = b"<tool_call|>".to_vec();
    encoded[STRING_DELIM as usize] = b"<|\"|>".to_vec();
    encoded[106] = b"<turn|>".to_vec();
    encoded[50] = b"<|tool_response>".to_vec();
    encoded.extend((0u16..256).map(|byte| vec![byte as u8]));
    VocabInfo {
        encoded_vocab: encoded,
        vocab_size: VocabSize(512),
        eos_token_ids: vec![STOP],
        specials: Vec::new(),
    }
}

fn plan(tools: &Value) -> Constraints {
    plan_holding_schemas(
        &spec_from_json(GEMMA4).expect("the shipped Gemma 4 spec loads"),
        &ConstraintRequest {
            tools_json: &tools.to_string(),
            tool_choice: ToolChoice::Required,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Off,
        },
        &certified_prompt(),
    )
    .expect("the front door plans the request")
}

fn update_record(parameters: Value) -> Value {
    json!([{"type": "function", "function": {"name": "update_record", "parameters": parameters}}])
}

/// The call cut into its markers, as their token ids, and its characters.
fn segments(call: &str) -> Vec<Result<u32, char>> {
    let markers = [
        ("<|tool_call>", TOOL_CALL_OPEN),
        ("<tool_call|>", TOOL_CALL_CLOSE),
        ("<|\"|>", STRING_DELIM),
    ];
    let mut out = Vec::new();
    let mut rest = call;
    while let Some(c) = rest.chars().next() {
        if let Some((text, id)) = markers.iter().find(|(text, _)| rest.starts_with(text)) {
            out.push(Ok(*id));
            rest = &rest[text.len()..];
        } else {
            out.push(Err(c));
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

/// The call's pieces: each marker as its token, every other character as text.
fn pieces(call: &str) -> Vec<Piece> {
    segments(call)
        .into_iter()
        .map(|segment| match segment {
            Ok(id) => Piece::Special { id: TokenId(id) },
            Err(c) => Piece::Text {
                text: c.to_string(),
            },
        })
        .collect()
}

/// The call as a byte-per-token vocabulary emits it.
fn tokens(call: &str) -> Vec<TokenId> {
    segments(call)
        .into_iter()
        .flat_map(|segment| match segment {
            Ok(id) => vec![TokenId(id)],
            Err(c) => c
                .to_string()
                .bytes()
                .map(|b| TokenId(BYTE_BASE + u32::from(b)))
                .collect(),
        })
        .collect()
}

fn session(constraints: &Constraints) -> MatcherSession {
    let payload = constraints.payload.as_ref().expect("a grammar");
    GrammarRuntime::new(Arc::new(
        XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend"),
    ))
    .admit(payload)
    .expect("the fold's grammar is admitted")
}

/// Whether the grammar takes the whole call and may stop after it.
fn writes(constraints: &Constraints, call: &str) -> bool {
    let mut session = session(constraints);
    for token in tokens(call) {
        session.fill();
        if !session.mask().is_allowed(token) {
            return false;
        }
        assert_eq!(session.try_consume_tokens(&[token]), 1);
    }
    session.fill();
    session.mask().is_allowed(STOP)
}

/// The arguments the parser reads out of `call`, streamed a piece at a time,
/// and whether it called them partial.
fn read_arguments(constraints: &Constraints, call: &str) -> (Value, bool) {
    let spec = spec_from_json(GEMMA4).expect("the shipped Gemma 4 spec loads");
    let parser = parser_for(&spec, &constraints.seed).expect("a parser");
    let mut arguments = String::new();
    let mut partial = true;
    for event in run(parser, &pieces(call)) {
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

/// An undeclared key at the top level, in a nested any-key object, and inside
/// an array's objects is written and read back unchanged. A declared name is
/// still not repeated as an undeclared one, a trailing space included.
#[test]
fn a_non_ascii_or_punctuated_key_is_written_and_read_back_unchanged() {
    let constraints = plan(&update_record(json!({"type": "object",
        "properties": {
            "id": {"type": "string"},
            "fields": {"type": "object", "additionalProperties": {"type": "number"}},
            "rows": {"type": "array", "items": {"type": "object"}}
        },
        "required": ["id"], "additionalProperties": {"type": "string"}})));
    let call = "<|tool_call>call:update_record{id:<|\"|>A-17<|\"|>,\
                fields:{Offset (°C):-2.5,Lead time, days:3},\
                rows:[{メール通知:true},{km/h:80}],\
                備考:<|\"|>要確認<|\"|>,Unit price (€):<|\"|>12.50<|\"|>}<tool_call|>";
    assert!(writes(&constraints, call));
    let (arguments, partial) = read_arguments(&constraints, call);
    assert!(!partial);
    assert_eq!(
        arguments,
        json!({
            "id": "A-17",
            "fields": {"Offset (°C)": -2.5, "Lead time, days": 3},
            "rows": [{"メール通知": true}, {"km/h": 80}],
            "備考": "要確認",
            "Unit price (€)": "12.50"
        })
    );
    for key in ["id", "id ", " lead", ",lead", "a:b", "a]b"] {
        let call = format!(
            "<|tool_call>call:update_record{{id:<|\"|>A<|\"|>,{key}:<|\"|>x<|\"|>}}<tool_call|>"
        );
        assert!(!writes(&constraints, &call), "{key:?}");
    }
}

/// A declared key with a space, a comma or a Latin-1 sign before a hex digit
/// compiles and is written as declared.
#[test]
fn a_declared_punctuated_key_is_written_as_declared() {
    let constraints = plan(&update_record(json!({"type": "object",
        "properties": {"Offset (°C)": {"type": "number"}, "Lead time, days": {"type": "integer"}},
        "required": ["Offset (°C)", "Lead time, days"]})));
    let call = "<|tool_call>call:update_record{Offset (°C):1.5,Lead time, days:3}<tool_call|>";
    assert!(writes(&constraints, call));
    let (arguments, partial) = read_arguments(&constraints, call);
    assert!(!partial);
    assert_eq!(arguments, json!({"Offset (°C)": 1.5, "Lead time, days": 3}));
}

/// A string an `enum` or `const` names is written raw between the delimiters,
/// because the reader takes that span back verbatim. A JSON escape there would
/// read back as its own characters.
#[test]
fn a_fixed_string_is_written_raw_and_read_back_unchanged() {
    for (schema, members) in [
        (
            json!({"enum": ["foo\nbar", "foo\rbar"]}),
            &[("foo\nbar", "foo\\nbar"), ("foo\rbar", "foo\\rbar")][..],
        ),
        (
            json!({"const": "hello\u{0}there"}),
            &[("hello\u{0}there", "hello\\u0000there")],
        ),
        (
            json!({"enum": ["C:\\temp", "D:\\"]}),
            &[("C:\\temp", "C:\\\\temp"), ("D:\\", "D:\\\\")],
        ),
        (
            json!({"const": "say \"hi\""}),
            &[("say \"hi\"", "say \\\"hi\\\"")],
        ),
    ] {
        let constraints = plan(&update_record(json!({"type": "object",
            "properties": {"value": schema}, "required": ["value"]})));
        let call = |value: &str| {
            format!("<|tool_call>call:update_record{{value:<|\"|>{value}<|\"|>}}<tool_call|>")
        };
        for &(raw, escaped) in members {
            assert!(writes(&constraints, &call(raw)), "{schema}: {raw:?}");
            assert!(
                !writes(&constraints, &call(escaped)),
                "{schema}: {escaped:?}"
            );
            let (arguments, partial) = read_arguments(&constraints, &call(raw));
            assert!(!partial);
            assert_eq!(arguments, json!({"value": raw}), "{schema}");
        }
    }
}

/// One hundred non-strict tools with distinct declared names beside an open
/// object stay within the compiler's expression limit: the exclusion trie
/// pays for the trailing-whitespace rule only past a declared name.
#[test]
fn a_hundred_open_tools_compile() {
    let tools: Vec<Value> = (0..100u32)
        .map(|i| {
            json!({"type": "function", "function": {
                "name": format!("tool_{i}"),
                "parameters": {"type": "object",
                    "properties": {
                        format!("query_{i}"): {"type": "string"},
                        format!("limit_{i}"): {"type": "integer"},
                        format!("備考_{i}"): {"type": "string"},
                        format!("Offset (°C) {i}"): {"type": "number"},
                        format!("nested_{i}"): {"type": "object",
                            "properties": {format!("inner_{i}"): {"type": "string"}},
                            "additionalProperties": {"type": "string"}}
                    },
                    "required": [format!("query_{i}")],
                    "additionalProperties": {"type": "string"}}
            }})
        })
        .collect();
    let constraints = plan_holding_schemas(
        &spec_from_json(GEMMA4).expect("the shipped Gemma 4 spec loads"),
        &ConstraintRequest {
            tools_json: &Value::Array(tools).to_string(),
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Off,
        },
        &certified_prompt(),
    )
    .expect("the front door plans the request");
    session(&constraints);
}
