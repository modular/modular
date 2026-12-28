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

//! A length bound the grammar cannot keep without refusing escapes.
//!
//! The compiler compiles a JSON-schema string body carrying `minLength` or
//! `maxLength` as the character class `[^"\\\x00-\x1F]`, repeated N to M times,
//! which bans the backslash byte: inside such a string the model can never
//! write `\"`, `\\`, `\n`, `\t`, `\uXXXX` or `\/`, so a value that needs one
//! is refused mid-stream while the request returned 200. The front door drops
//! each such bound and reports it as a `DroppedConstraint`. A `parameter_tags`
//! tool's top-level bare values keep their bound: its parameters, a root
//! `additionalProperties` or `unevaluatedProperties` value, a root `allOf`
//! member's properties, and a `$ref` target only those reach. They go through
//! the counted-bare-value path, which admits a backslash and still refuses an
//! over-long value.
//!
//! Every fixture here starts at the front door and ends at the real compiler
//! over the byte vocabulary, because a grammar spelled by hand proves nothing
//! about the one the fold emits. Where a case claims what the compiler does
//! with the schema as declared, it compiles that schema too. Names and values
//! are synthetic.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintRequest, Constraints, FormatSpec, ReasoningIntent, ResolvedRequest, ToolChoice,
    ToolChoiceMode, ToolSchema, grammar_for, resolve_reasoning, spec_from_json,
    specs::{GEMMA4, QWEN3_5},
    testing::{certified_prompt, plan_holding_schemas},
};
use formatspec_engine::{
    GrammarPayload, GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize,
};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::{Value, json};

const BYTE_BASE: u32 = 256;
const STOP: TokenId = TokenId(0);

/// Byte vocabulary with id-delivered markers at their spec ids, then bytes at
/// 256+. Gemma's markers sit at 48 / 49 / 52 / 106 / 50; Qwen's are
/// text-delivered so we only need bytes plus the terminator token id 0.
fn gemma_vocab() -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = (0..BYTE_BASE)
        .map(|id| format!("<unused{id}>").into_bytes())
        .collect();
    encoded[0] = Vec::new();
    encoded[48] = b"<|tool_call>".to_vec();
    encoded[49] = b"<tool_call|>".to_vec();
    encoded[52] = b"<|\"|>".to_vec();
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

fn qwen_vocab() -> VocabInfo {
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

fn gemma() -> FormatSpec {
    spec_from_json(GEMMA4).expect("the shipped Gemma 4 spec loads")
}

fn planned(
    spec: &FormatSpec,
    tools: &Value,
    tool_choice: ToolChoice,
    response_schema: Option<&str>,
) -> Result<Constraints, String> {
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
    .map_err(|error| error.to_string())
}

fn tools_declaring(name: &str, parameters: &Value) -> Value {
    json!([{"type": "function", "function": {"name": name, "parameters": parameters}}])
}

/// The grammar the fold renders for a forced call to `f` taking `parameters`
/// as declared, before the front door drops anything.
fn as_declared(spec: &FormatSpec, parameters: &Value) -> GrammarPayload {
    let request = ResolvedRequest {
        tool_choice: ToolChoiceMode::Required,
        reasoning: resolve_reasoning(spec, ReasoningIntent::Off, &certified_prompt())
            .expect("the reasoning resolves"),
        allow_multiple: true,
        parse_tool_calls: true,
        unconstrained_calls: false,
        tools: vec![ToolSchema {
            name: "f".to_string(),
            parameters: Some(parameters.clone()),
        }],
        response_schema: None,
    };
    grammar_for(spec, &request).expect("the fold renders it")
}

/// The grammar the fold renders for `schema` as a `response_format`, before the
/// front door drops anything.
fn response_as_declared(spec: &FormatSpec, schema: &Value) -> GrammarPayload {
    let request = ResolvedRequest {
        tool_choice: ToolChoiceMode::None,
        reasoning: resolve_reasoning(spec, ReasoningIntent::Off, &certified_prompt())
            .expect("the reasoning resolves"),
        allow_multiple: false,
        parse_tool_calls: false,
        unconstrained_calls: false,
        tools: Vec::new(),
        response_schema: Some(schema.clone()),
    };
    grammar_for(spec, &request).expect("the fold renders it")
}

fn payload(constraints: &Constraints) -> &GrammarPayload {
    constraints
        .payload
        .as_ref()
        .expect("a constrained request carries a grammar")
}

fn session(vocab: &VocabInfo, payload: &GrammarPayload) -> Result<MatcherSession, String> {
    let backend = XgrammarBackend::try_new(vocab).expect("the vocab builds a backend");
    GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .map_err(|error| error.to_string())
}

/// Whether the grammar takes `tokens` to the end of the call, where the EOS
/// token is the only thing allowed next.
fn drives_tokens(vocab: &VocabInfo, payload: &GrammarPayload, tokens: &[TokenId]) -> bool {
    let mut session = session(vocab, payload).expect("the compiler admits the grammar");
    for &token in tokens {
        session.fill();
        if !session.mask().is_allowed(token) {
            return false;
        }
        assert_eq!(session.try_consume_tokens(&[token]), 1);
    }
    session.fill();
    session.mask().is_allowed(STOP)
}

fn byte(byte: u8) -> TokenId {
    TokenId(BYTE_BASE + u32::from(byte))
}

/// Whether the grammar takes `text` byte by byte to the end of the call.
fn drives(vocab: &VocabInfo, payload: &GrammarPayload, text: &str) -> bool {
    drives_tokens(vocab, payload, &text.bytes().map(byte).collect::<Vec<_>>())
}

/// One Qwen call frame. The chat template's markers are text-delivered, so the
/// byte tokens carry them.
fn qwen_call_frame(name: &str, parameters: &[(&str, &str)]) -> String {
    let mut frame = format!("<tool_call>\n<function={name}>\n");
    for (key, value) in parameters {
        frame.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
    }
    frame.push_str("</function>\n</tool_call>");
    frame
}

/// String fixtures: each needs a JSON escape (or a raw byte the delimited body
/// forbids) to be written exactly. The Rust literals serialize to the JSON
/// spellings the chat template's `tojson` would produce.
const ESCAPE_VALUES: [&str; 4] = ["say \"hi\"", "a\\b", "line1\nline2", "C:\\Users\\x\\f.txt"];

/// A value with nothing to escape, inside every bound below, so a grammar that
/// refuses an escaped value refuses it for the escape alone.
const PLAIN_VALUE: &str = "plain text";

fn qwen_nested_bound(keyword: &str, bound: u64) -> Value {
    json!({
        "type": "object",
        "properties": {"o": {"type": "object", "properties": {"s": {
            "type": "string", keyword: bound
        }}}},
        "required": ["o"]
    })
}

/// A call to `f` whose object parameter `o` holds `value` under `s`, spaced as
/// Qwen writes JSON (`": "` / `", "`).
fn nested_call(value: &str) -> String {
    let value = serde_json::to_string(value).expect("the value serializes");
    qwen_call_frame("f", &[("o", &format!("{{\"s\": {value}}}"))])
}

/// As declared, the bound admits the plain value and refuses every escaped
/// one, so the escape is what it refuses. Planned, the bound is dropped and
/// every value goes through.
fn assert_the_nested_bound_is_dropped_for_its_escapes(keyword: &str, bound: u64) {
    let spec = qwen();
    let parameters = qwen_nested_bound(keyword, bound);
    let declared = as_declared(&spec, &parameters);
    assert!(
        drives(&qwen_vocab(), &declared, &nested_call(PLAIN_VALUE)),
        "{keyword}: as declared, the bound admits {PLAIN_VALUE:?}"
    );
    for value in ESCAPE_VALUES {
        assert!(
            !drives(&qwen_vocab(), &declared, &nested_call(value)),
            "{keyword}: as declared, {value:?} is refused for its escape"
        );
    }

    let tools = tools_declaring("f", &parameters);
    let constraints =
        planned(&spec, &tools, ToolChoice::Required, None).expect("the front door plans it");
    let keywords: Vec<&str> = constraints.dropped.iter().map(|d| d.keyword).collect();
    assert_eq!(keywords, vec![keyword], "the nested bound is dropped");
    for value in ESCAPE_VALUES.into_iter().chain([PLAIN_VALUE]) {
        assert!(
            drives(&qwen_vocab(), payload(&constraints), &nested_call(value)),
            "{keyword}: {value:?} must reach the end of the call"
        );
    }
}

#[test]
fn a_nested_qwen_string_with_a_max_length_admits_every_escape() {
    assert_the_nested_bound_is_dropped_for_its_escapes("maxLength", 50);
}

#[test]
fn a_nested_qwen_string_with_a_min_length_admits_every_escape() {
    assert_the_nested_bound_is_dropped_for_its_escapes("minLength", 2);
}

/// `minLength: 0` bounds nothing: the compiler builds the plain string body
/// for it, which admits every escape, so it is neither dropped nor reported.
#[test]
fn a_nested_qwen_min_length_of_zero_is_left_and_admits_every_escape() {
    let tools = tools_declaring("f", &qwen_nested_bound("minLength", 0));
    let constraints =
        planned(&qwen(), &tools, ToolChoice::Required, None).expect("the front door plans it");
    assert_eq!(constraints.dropped, vec![], "nothing is dropped");
    for value in ESCAPE_VALUES {
        assert!(
            drives(&qwen_vocab(), payload(&constraints), &nested_call(value)),
            "{value:?} must reach the end of the call"
        );
    }
}

/// A nested pattern beside a bound it does not imply is a pair the compiler
/// refuses outright. The bound is dropped for that reason, and the request
/// serves with the pattern still enforced.
#[test]
fn a_nested_qwen_pattern_beside_a_binding_bound_serves_with_the_pattern() {
    let spec = qwen();
    let parameters = json!({
        "type": "object",
        "properties": {"o": {"type": "object", "properties": {"s": {
            "type": "string", "pattern": "^[a-z]+$", "maxLength": 8
        }}}},
        "required": ["o"]
    });
    let refusal = session(&qwen_vocab(), &as_declared(&spec, &parameters))
        .err()
        .expect("the compiler refuses the pair as declared");
    assert!(
        refusal.contains("\"pattern\" and the length bounds"),
        "{refusal}"
    );

    let tools = tools_declaring("f", &parameters);
    let constraints =
        planned(&spec, &tools, ToolChoice::Required, None).expect("the front door plans it");
    let dropped: Vec<(&str, &str, &str)> = constraints
        .dropped
        .iter()
        .map(|d| (d.parameter.as_str(), d.keyword, d.reason))
        .collect();
    assert_eq!(
        dropped,
        vec![(
            "o.s",
            "maxLength",
            "a length bound beside a pattern or format is not enforced"
        )]
    );
    assert!(
        drives(
            &qwen_vocab(),
            payload(&constraints),
            &nested_call("abcdefghijkl")
        ),
        "the bound is gone"
    );
    assert!(
        !drives(&qwen_vocab(), payload(&constraints), &nested_call("abc1")),
        "the pattern still holds"
    );
}

/// The compiler takes `unevaluatedProperties` and `unevaluatedItems` as value
/// schemas and builds a quoted key from `propertyNames`, each with the bounded
/// body a nested string has.
#[test]
fn a_nested_qwen_unevaluated_value_or_key_with_a_bound_admits_an_escape() {
    let spec = qwen();
    for (schema, plain, escaped) in [
        (
            json!({"type": "object", "unevaluatedProperties": {"type": "string", "maxLength": 50}}),
            r#"{"k": "ab"}"#,
            r#"{"k": "a\\b"}"#,
        ),
        (
            json!({"type": "array", "unevaluatedItems": {"type": "string", "maxLength": 50}}),
            r#"["ab"]"#,
            r#"["a\\b"]"#,
        ),
        (
            json!({"type": "object", "propertyNames": {"maxLength": 50}}),
            r#"{"ab": 1}"#,
            r#"{"a\\b": 1}"#,
        ),
    ] {
        let parameters = json!({"type": "object", "properties": {"o": schema}, "required": ["o"]});
        let call = |value: &str| qwen_call_frame("f", &[("o", value)]);
        let declared = as_declared(&spec, &parameters);
        assert!(
            drives(&qwen_vocab(), &declared, &call(plain)),
            "{schema}: as declared, the bound admits {plain}"
        );
        assert!(
            !drives(&qwen_vocab(), &declared, &call(escaped)),
            "{schema}: as declared, {escaped} is refused for its escape"
        );

        let tools = tools_declaring("f", &parameters);
        let constraints =
            planned(&spec, &tools, ToolChoice::Required, None).expect("the front door plans it");
        let keywords: Vec<&str> = constraints.dropped.iter().map(|d| d.keyword).collect();
        assert_eq!(keywords, vec!["maxLength"], "{schema}");
        for value in [plain, escaped] {
            assert!(
                drives(&qwen_vocab(), payload(&constraints), &call(value)),
                "{schema}: {value} must reach the end of the call"
            );
        }
    }
}

/// A Qwen `response_format` string keeps its bounds: the client validates the
/// answer against the schema it sent, and the model never sees the bound. The
/// bounded body refuses escapes, which is the price of holding it.
#[test]
fn a_qwen_response_format_string_keeps_its_bound() {
    let spec = qwen();
    let schema = json!({
        "type": "object",
        "properties": {"s": {"type": "string", "minLength": 2, "maxLength": 50}},
        "required": ["s"]
    })
    .to_string();
    let constraints = planned(&spec, &json!([]), ToolChoice::None, Some(&schema))
        .expect("the front door plans it");
    assert_eq!(
        constraints.dropped,
        vec![],
        "the response_format bounds are kept"
    );
    let answer = |value: &str| format!("{{\"s\": \"{value}\"}}");
    assert!(
        drives(
            &qwen_vocab(),
            payload(&constraints),
            &answer("within the bound")
        ),
        "a value inside the bound must reach the end of the turn"
    );
    assert!(
        !drives(
            &qwen_vocab(),
            payload(&constraints),
            &answer(&"x".repeat(51))
        ),
        "a value past maxLength must be refused"
    );
    assert!(
        !drives(&qwen_vocab(), payload(&constraints), &answer("x")),
        "a value short of minLength must be refused"
    );
}

/// JSON forbids a raw control character inside a string, so the bounded body
/// refuses one as the unbounded body does.
#[test]
fn a_qwen_response_format_bounded_string_refuses_a_raw_control_character() {
    let schema = json!({"type": "string", "minLength": 1, "maxLength": 5}).to_string();
    let constraints = planned(&qwen(), &json!([]), ToolChoice::None, Some(&schema))
        .expect("the front door plans it");
    assert_eq!(constraints.dropped, vec![], "the bounds are kept");
    assert!(
        drives(&qwen_vocab(), payload(&constraints), "\"abc\""),
        "a plain value must reach the end of the turn"
    );
    for raw in ["a\tb", "a\u{0}b", "a\u{1f}b"] {
        assert!(
            !drives(&qwen_vocab(), payload(&constraints), &format!("\"{raw}\"")),
            "{raw:?} must be refused"
        );
    }
}

/// A bound and a pattern that meet only once the compiler merges `allOf` are a
/// pair it refuses, so the bound is dropped and the pattern still holds.
#[test]
fn a_qwen_response_format_bound_merged_beside_a_pattern_serves_with_the_pattern() {
    let spec = qwen();
    let pattern = json!({"pattern": "^[a-z]+$"});
    for (s, dropped) in [
        (
            json!({"type": "string", "allOf": [pattern, {"maxLength": 8}]}),
            vec![("s.1", "maxLength")],
        ),
        (
            json!({"type": "string", "pattern": "^[a-z]+$", "allOf": [{"maxLength": 8}]}),
            vec![("s.0", "maxLength")],
        ),
        (
            json!({"type": "string", "allOf": [{"allOf": [pattern]}, {"maxLength": 8}]}),
            vec![("s.1", "maxLength")],
        ),
    ] {
        let schema = json!({"type": "object", "properties": {"s": s}, "required": ["s"]});
        let refusal = session(&qwen_vocab(), &response_as_declared(&spec, &schema))
            .err()
            .expect("the compiler refuses the merged pair as declared");
        assert!(
            refusal.contains("\"pattern\" and the length bounds"),
            "{s}: {refusal}"
        );

        let constraints = planned(
            &spec,
            &json!([]),
            ToolChoice::None,
            Some(&schema.to_string()),
        )
        .expect("the front door plans it");
        let actual: Vec<(&str, &str, &str)> = constraints
            .dropped
            .iter()
            .map(|d| (d.parameter.as_str(), d.keyword, d.reason))
            .collect();
        let reason = "a length bound beside a pattern or format is not enforced";
        let dropped: Vec<(&str, &str, &str)> = dropped
            .into_iter()
            .map(|(parameter, keyword)| (parameter, keyword, reason))
            .collect();
        assert_eq!(actual, dropped, "{s}");
        let answer = |value: &str| format!("{{\"s\": \"{value}\"}}");
        assert!(
            drives(
                &qwen_vocab(),
                payload(&constraints),
                &answer("abcdefghijkl")
            ),
            "{s}: the bound is gone"
        );
        assert!(
            !drives(&qwen_vocab(), payload(&constraints), &answer("abc1")),
            "{s}: the pattern still holds"
        );
    }
}

/// A Gemma 4 tool string is bracketed by the `<|"|>` delimiter token, and the
/// delimited body with a bound also refuses a raw backslash and a raw
/// newline. The bound is dropped; the values go through.
#[test]
fn a_gemma_tool_string_with_a_bound_admits_a_raw_newline_and_backslash() {
    let spec = gemma();
    let parameters = json!({
        "type": "object",
        "properties": {"s": {"type": "string", "maxLength": 50}},
        "required": ["s"]
    });
    let tools = tools_declaring("f", &parameters);
    let constraints =
        planned(&spec, &tools, ToolChoice::Required, None).expect("the front door plans it");
    let keywords: Vec<&str> = constraints.dropped.iter().map(|d| d.keyword).collect();
    assert_eq!(keywords, vec!["maxLength"], "the gemma bound is dropped");

    // Gemma call body: `[BEGIN] call:f { s: [DELIM] value [DELIM] } [END]`.
    // The marker tokens are id-delivered; the name layout's `{`, `}` and the
    // `call:` prefix are text bytes.
    let begin = TokenId(48);
    let end = TokenId(49);
    let delim = TokenId(52);
    let text = b"call:f{s:";
    for value in [b"line1\nline2".as_slice(), b"a\\b".as_slice()] {
        let mut session =
            session(&gemma_vocab(), payload(&constraints)).expect("the compiler admits it");
        let mut stream: Vec<TokenId> = Vec::new();
        stream.push(begin);
        stream.extend(text.iter().map(|&b| byte(b)));
        stream.push(delim);
        stream.extend(value.iter().map(|&b| byte(b)));
        stream.push(delim);
        stream.push(byte(b'}'));
        stream.push(end);
        for (offset, token) in stream.iter().copied().enumerate() {
            session.fill();
            assert!(
                session.mask().is_allowed(token),
                "step {offset}: the grammar forbids token {token}"
            );
            assert_eq!(session.try_consume_tokens(&[token]), 1, "step {offset}");
        }
        session.fill();
        assert!(
            session.mask().is_allowed(STOP),
            "gemma: {:?} must reach the end of the call",
            std::str::from_utf8(value).unwrap()
        );
    }
}

/// Every key a Gemma tool writes is a bare name, which the compiler bounds
/// exactly, so a `propertyNames` bound is kept and enforced.
#[test]
fn a_gemma_key_bound_is_kept_and_enforced() {
    let parameters = json!({
        "type": "object",
        "properties": {"o": {"type": "object", "propertyNames": {"maxLength": 3}}},
        "required": ["o"]
    });
    let tools = tools_declaring("f", &parameters);
    let constraints =
        planned(&gemma(), &tools, ToolChoice::Required, None).expect("the front door plans it");
    assert_eq!(constraints.dropped, vec![], "the key bound is kept");
    let call = |key: &str| {
        let mut stream = vec![TokenId(48)];
        stream.extend(format!("call:f{{o:{{{key}:1}}}}").bytes().map(byte));
        stream.push(TokenId(49));
        drives_tokens(&gemma_vocab(), payload(&constraints), &stream)
    };
    assert!(call("abc"), "three characters fit the bound");
    assert!(
        !call("abcd"),
        "four characters must be refused at the bound"
    );
}

/// The control: a top-level Qwen bare string's bound is kept and enforced.
/// `maxLength: 5` still refuses a six-character value, escapes aside.
#[test]
fn a_top_level_qwen_bare_string_keeps_its_bound() {
    let spec = qwen();
    let parameters = json!({
        "type": "object",
        "properties": {"v": {"type": "string", "maxLength": 5}},
        "required": ["v"]
    });
    let tools = tools_declaring("f", &parameters);
    let constraints =
        planned(&spec, &tools, ToolChoice::Required, None).expect("the front door plans it");
    assert!(
        constraints.dropped.is_empty(),
        "the bare value's bound is kept: {:?}",
        constraints.dropped
    );

    let short = qwen_call_frame("f", &[("v", "abcde")]);
    assert!(
        drives(&qwen_vocab(), payload(&constraints), &short),
        "five characters fit the bound"
    );
    let long = qwen_call_frame("f", &[("v", "abcdef")]);
    assert!(
        !drives(&qwen_vocab(), payload(&constraints), &long),
        "six characters must be refused at the bound"
    );
}

/// A root `additionalProperties` or `unevaluatedProperties` value, a `$ref`
/// target a declared parameter names, a root `allOf` member's property and the
/// parameters of a root `$ref` target are bare values as much as a declared
/// parameter is, so each keeps its bound: the compiler admits a backslash there
/// and still refuses an over-long value.
#[test]
fn a_root_level_qwen_bare_string_keeps_its_bound() {
    let bound = json!({"type": "string", "maxLength": 5});
    for (parameters, key) in [
        (
            json!({"type": "object", "additionalProperties": bound}),
            "x",
        ),
        (
            json!({
                "type": "object",
                "properties": {"v": {"$ref": "#/$defs/S"}},
                "required": ["v"],
                "$defs": {"S": bound}
            }),
            "v",
        ),
        (
            json!({
                "type": "object",
                "allOf": [{"properties": {"v": bound}, "required": ["v"]}]
            }),
            "v",
        ),
        (
            json!({"type": "object", "unevaluatedProperties": bound}),
            "x",
        ),
        (
            json!({
                "$ref": "#/$defs/P",
                "$defs": {"P": {
                    "type": "object", "properties": {"v": bound}, "required": ["v"]
                }}
            }),
            "v",
        ),
    ] {
        let tools = tools_declaring("f", &parameters);
        let constraints =
            planned(&qwen(), &tools, ToolChoice::Required, None).expect("the front door plans it");
        assert_eq!(
            constraints.dropped,
            vec![],
            "{parameters}: the bound is kept"
        );
        for value in ["abcde", "a\\b"] {
            assert!(
                drives(
                    &qwen_vocab(),
                    payload(&constraints),
                    &qwen_call_frame("f", &[(key, value)])
                ),
                "{parameters}: {value:?} fits the bound"
            );
        }
        assert!(
            !drives(
                &qwen_vocab(),
                payload(&constraints),
                &qwen_call_frame("f", &[(key, "abcdefghij")])
            ),
            "{parameters}: ten characters must be refused at the bound"
        );
    }
}

/// A value the compiler builds both bare and nested gets the rules of both: a
/// `$ref: "#"` rebuilds the whole parameters object as a nested value, and a
/// named target serves a parameter and a nested string alike. As declared, the
/// bare build refuses a pattern that can spell the closing tag.
#[test]
fn a_qwen_value_built_both_bare_and_nested_takes_both_rules() {
    let spec = qwen();
    let unsafe_pattern = json!({"type": "string", "pattern": "^\\S+$"});
    for (parameters, call) in [
        (
            json!({
                "type": "object",
                "properties": {
                    "name": unsafe_pattern,
                    "kids": {"type": "array", "items": {"$ref": "#"}}
                },
                "required": ["name"]
            }),
            qwen_call_frame("f", &[("name", "a"), ("kids", r#"[{"name": "b"}]"#)]),
        ),
        (
            json!({
                "type": "object",
                "properties": {
                    "v": {"$ref": "#/$defs/S"},
                    "o": {"type": "object", "properties": {"s": {"$ref": "#/$defs/S"}}}
                },
                "required": ["v", "o"],
                "$defs": {"S": unsafe_pattern}
            }),
            qwen_call_frame("f", &[("v", "a"), ("o", r#"{"s": "b"}"#)]),
        ),
    ] {
        let refusal = session(&qwen_vocab(), &as_declared(&spec, &parameters)).err();
        assert!(
            refusal
                .as_deref()
                .is_some_and(|refusal| refusal.contains("closing delimiter")),
            "{parameters}: as declared, the bare build refuses the pattern: {refusal:?}"
        );
        let tools = tools_declaring("f", &parameters);
        let constraints =
            planned(&spec, &tools, ToolChoice::Required, None).expect("the front door plans it");
        let keywords: Vec<&str> = constraints.dropped.iter().map(|d| d.keyword).collect();
        assert_eq!(keywords, vec!["pattern"], "{parameters}");
        assert!(
            drives(&qwen_vocab(), payload(&constraints), &call),
            "{parameters}: {call:?} must reach the end of the call"
        );
    }
}

/// The compiler merges a parameter that the root and a root `allOf` member
/// both declare into one value, so a bound in one beside a pattern in the
/// other is the pair it refuses outright. The bound is dropped for that reason.
#[test]
fn a_root_all_of_parameter_declared_twice_drops_a_bound_beside_its_pattern() {
    let spec = qwen();
    let parameters = json!({
        "type": "object",
        "properties": {"v": {"type": "string", "pattern": "^[a-z]+$"}},
        "required": ["v"],
        "allOf": [{"properties": {"v": {"maxLength": 10}}}]
    });
    let refusal = session(&qwen_vocab(), &as_declared(&spec, &parameters))
        .err()
        .expect("the compiler refuses the merged pair as declared");
    assert!(
        refusal.contains("\"pattern\" and the length bounds"),
        "{refusal}"
    );

    let tools = tools_declaring("f", &parameters);
    let constraints =
        planned(&spec, &tools, ToolChoice::Required, None).expect("the front door plans it");
    let dropped: Vec<(&str, &str, &str)> = constraints
        .dropped
        .iter()
        .map(|d| (d.parameter.as_str(), d.keyword, d.reason))
        .collect();
    assert_eq!(
        dropped,
        vec![(
            "v",
            "maxLength",
            "a length bound beside a pattern or format is not enforced"
        )]
    );
    let call = |value: &str| qwen_call_frame("f", &[("v", value)]);
    assert!(
        drives(&qwen_vocab(), payload(&constraints), &call("abcdefghijkl")),
        "the bound is gone"
    );
    assert!(
        !drives(&qwen_vocab(), payload(&constraints), &call("abc1")),
        "the pattern still holds"
    );
}

/// A Qwen root key is a bare parameter name, which the compiler bounds exactly,
/// and a `response_format` key keeps its bound like a `response_format` value.
#[test]
fn a_root_key_bound_is_kept_on_qwen_and_on_response_format() {
    let parameters = json!({"type": "object", "propertyNames": {"maxLength": 4}});
    let tools = tools_declaring("f", &parameters);
    let constraints =
        planned(&qwen(), &tools, ToolChoice::Required, None).expect("the front door plans it");
    assert_eq!(constraints.dropped, vec![], "the root key bound is kept");
    let call = |key: &str| qwen_call_frame("f", &[(key, "1")]);
    assert!(
        drives(&qwen_vocab(), payload(&constraints), &call("abcd")),
        "four characters fit the bound"
    );
    assert!(
        !drives(&qwen_vocab(), payload(&constraints), &call("abcdefg")),
        "seven characters must be refused at the bound"
    );

    let schema = json!({"type": "object", "propertyNames": {"maxLength": 10}}).to_string();
    let constraints = planned(&qwen(), &json!([]), ToolChoice::None, Some(&schema))
        .expect("the front door plans it");
    assert_eq!(constraints.dropped, vec![], "the quoted key bound is kept");
    assert!(
        drives(&qwen_vocab(), payload(&constraints), r#"{"abc": 1}"#),
        "a key inside the bound must reach the end of the turn"
    );
    assert!(
        !drives(
            &qwen_vocab(),
            payload(&constraints),
            r#"{"abcdefghijk": 1}"#
        ),
        "a key past maxLength must be refused"
    );
}

/// A nested bound the compiler refuses as malformed or unsatisfiable is left in
/// place, so the request is refused as it was rather than served unbounded.
#[test]
fn a_nested_qwen_bound_the_compiler_refuses_is_left_for_it_to_refuse() {
    for (string, refusal) in [
        (
            json!({"type": "string", "maxLength": "10"}),
            "maxLength must be an integer",
        ),
        (
            json!({"type": "string", "minLength": 9, "maxLength": 3}),
            "minLength 9 is greater than maxLength 3",
        ),
    ] {
        let parameters = json!({
            "type": "object",
            "properties": {"o": {"type": "object", "properties": {"s": string}}},
            "required": ["o"]
        });
        let tools = tools_declaring("f", &parameters);
        let constraints =
            planned(&qwen(), &tools, ToolChoice::Required, None).expect("the front door plans it");
        assert_eq!(
            constraints.dropped,
            vec![],
            "{parameters}: nothing is dropped"
        );
        let error = session(&qwen_vocab(), payload(&constraints))
            .err()
            .expect("the compiler refuses it");
        assert!(error.contains(refusal), "{parameters}: {error}");
    }
}
