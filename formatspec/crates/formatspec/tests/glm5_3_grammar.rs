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

//! The `glm5_3` document against the real grammar engine and the CG4 compile
//! battery: the grammar the fold emits, compiled by the backend that will
//! serve it, driving the same stream the parser reads back — and the
//! spec-level schema set compiling GPU-free, with a 100-tool grammar's
//! compile p99 under the CG4 bound.

#![cfg(feature = "xgrammar-e2e")]

use std::{sync::Arc, time::Instant};

use formatspec::{
    ConstraintPolicy, ConstraintRequest, Constraints, FormatSpec, PlanOptions, PromptContext,
    PromptOrigin, ReasoningIntent, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, plan_constraints_with, spec_from_json,
    specs::GLM5_3,
    testing::plan_holding_schemas,
};
use formatspec_engine::{GrammarRuntime, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::{Map, Value, json};

/// The GLM marker ids, as the `glm5` vocabulary spells them. The argument
/// markers must be real tokens here: the backend's `glm_xml` style resolves
/// them by their spelling and refuses to compile without them.
const THINK_OPEN: u32 = 154_841;
const THINK_CLOSE: u32 = 154_842;
const CALL_OPEN: u32 = 154_843;
const CALL_CLOSE: u32 = 154_844;
const KEY_OPEN: u32 = 154_847;
const KEY_CLOSE: u32 = 154_848;
const VALUE_OPEN: u32 = 154_849;
const VALUE_CLOSE: u32 = 154_850;

/// A real-shaped GLM vocabulary: the marker tokens at their checkpoint ids,
/// one token per byte for everything the model would spell as text, and
/// unreachable filler that keeps the ids stable.
const BYTE_BASE: u32 = 155_000;
const VOCAB: VocabSize = VocabSize(155_256);
const STOP: TokenId = TokenId(154_820);

fn vocab() -> VocabInfo {
    let markers = [
        (THINK_OPEN, "<think>"),
        (THINK_CLOSE, "</think>"),
        (CALL_OPEN, "<tool_call>"),
        (CALL_CLOSE, "</tool_call>"),
        (KEY_OPEN, "<arg_key>"),
        (KEY_CLOSE, "</arg_key>"),
        (VALUE_OPEN, "<arg_value>"),
        (VALUE_CLOSE, "</arg_value>"),
        (154_820, "<|endoftext|>"),
        (154_827, "<|user|>"),
        (154_829, "<|observation|>"),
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
        eos_token_ids: vec![STOP],
        specials: Vec::new(),
    }
}

fn spec() -> FormatSpec {
    spec_from_json(GLM5_3).expect("the shipped GLM-5.3 spec is valid")
}

fn plan(tools: &str, choice: ToolChoice, schema: Option<&str>, parallel: bool) -> Constraints {
    plan_holding_schemas(
        &spec(),
        &ConstraintRequest {
            tools_json: tools,
            tool_choice: choice,
            response_schema: schema,
            parallel_tool_calls: parallel,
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

enum Emit {
    /// A frame marker: one token whose decoded text the parser drops.
    Id(u32),
    /// An argument marker: one token, whose decoded text the parser reads —
    /// it is not a frame marker, so the orchestrator delivers it as text.
    Marker { id: u32, text: &'static str },
    /// Ordinary text: one byte per token, one `Text` piece for the parser.
    Text(String),
}

fn tokens_of(emits: &[Emit]) -> Vec<TokenId> {
    emits
        .iter()
        .flat_map(|emit| match emit {
            Emit::Id(id) | Emit::Marker { id, .. } => vec![TokenId(*id)],
            Emit::Text(text) => text
                .bytes()
                .map(|byte| TokenId(BYTE_BASE + u32::from(byte)))
                .collect(),
        })
        .collect()
}

fn pieces_of(emits: &[Emit]) -> Vec<Piece> {
    emits
        .iter()
        .map(|emit| match emit {
            Emit::Id(id) => Piece::Special { id: TokenId(*id) },
            Emit::Marker { text, .. } => Piece::Text {
                text: text.to_string(),
            },
            Emit::Text(text) => Piece::Text { text: text.clone() },
        })
        .collect()
}

/// Asserts each token of `emits` is what the compiled grammar allows, then
/// that the parser reads the same stream back into the expected channels.
fn drive_and_parse(
    constraints: &Constraints,
    emits: &[Emit],
) -> (String, String, Vec<(String, Value)>) {
    let payload = constraints
        .payload
        .as_ref()
        .expect("a tools request carries a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    let mut runtime = GrammarRuntime::new(Arc::new(backend));
    let mut session = runtime
        .admit(payload)
        .expect("the fold's grammar is admitted");
    let tokens = tokens_of(emits);
    for (step, &token) in tokens.iter().enumerate() {
        session.fill();
        assert!(
            session.error().is_none(),
            "step {step}: {:?}",
            session.error()
        );
        assert!(
            session.mask().is_allowed(token),
            "step {step}: the grammar forbids token {token}"
        );
        assert_eq!(
            session.try_consume_tokens(&[token]),
            1,
            "step {step}: token {token} was allowed but not accepted"
        );
    }
    session.fill();
    assert!(
        session.mask().is_allowed(STOP),
        "a completed call leaves the turn terminator allowed"
    );

    let parser = parser_for(&spec(), &constraints.seed).expect("the spec has a parser");
    let events = run(parser, &pieces_of(emits));
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut arguments: Vec<String> = Vec::new();
    for event in events {
        match event {
            Event::ReasoningDelta { text } => reasoning.push_str(&text),
            Event::ContentDelta { text } => content.push_str(&text),
            Event::ToolCallStart { .. } => {
                calls.push((String::new(), String::new()));
                arguments.push(String::new());
            }
            Event::ToolCallName { index, name } => calls[index.0 as usize].0 = name,
            Event::ToolCallArgsDelta { index, text } => arguments[index.0 as usize].push_str(&text),
            Event::ToolCallEnd { .. } => {}
            _ => {}
        }
    }
    let parsed: Vec<(String, Value)> = calls
        .iter()
        .zip(arguments)
        .map(|((name, _), args)| {
            (
                name.clone(),
                serde_json::from_str::<Value>(&args).unwrap_or(Value::String(args.clone())),
            )
        })
        .collect();
    (reasoning, content, parsed)
}

const WEATHER: &str = r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#;

const KEY_OPEN_TEXT: &str = "<arg_key>";
const KEY_CLOSE_TEXT: &str = "</arg_key>";
const VALUE_OPEN_TEXT: &str = "<arg_value>";
const VALUE_CLOSE_TEXT: &str = "</arg_value>";

/// One call frame as the model emits it, for building `Emit` streams by hand.
fn call_emits(name: &str, pairs: &[(&str, &str)]) -> Vec<Emit> {
    let mut emits = vec![Emit::Id(CALL_OPEN), Emit::Text(name.to_string())];
    for (key, value) in pairs {
        emits.push(Emit::Marker {
            id: KEY_OPEN,
            text: KEY_OPEN_TEXT,
        });
        emits.push(Emit::Text((*key).to_string()));
        emits.push(Emit::Marker {
            id: KEY_CLOSE,
            text: KEY_CLOSE_TEXT,
        });
        emits.push(Emit::Marker {
            id: VALUE_OPEN,
            text: VALUE_OPEN_TEXT,
        });
        emits.push(Emit::Text((*value).to_string()));
        emits.push(Emit::Marker {
            id: VALUE_CLOSE,
            text: VALUE_CLOSE_TEXT,
        });
    }
    emits.push(Emit::Id(CALL_CLOSE));
    emits
}

/// The grammar the fold emits, compiled by the backend, accepts the model's
/// real stream — reasoning, close, call with bare name and pairs — and the
/// parser reads that same stream back into the same channels: the two layers
/// cannot each pass alone and disagree.
#[test]
fn the_grammar_accepts_what_the_parser_reads_back() {
    let constraints = plan(WEATHER, ToolChoice::Auto, None, true);
    let emits = {
        let mut e = vec![
            Emit::Text("Need the weather.".to_string()),
            Emit::Id(THINK_CLOSE),
        ];
        e.extend(call_emits("get_weather", &[("city", "Paris")]));
        e
    };
    let (reasoning, content, calls) = drive_and_parse(&constraints, &emits);
    assert_eq!(reasoning, "Need the weather.");
    assert!(content.is_empty(), "{content}");
    assert_eq!(
        calls,
        vec![("get_weather".to_string(), json!({"city": "Paris"}))]
    );
}

/// A zero-argument call compiles and parses: the schema's empty object
/// produces nothing between the bare name and the close.
#[test]
fn a_zero_argument_call_compiles_and_parses() {
    let tools = r#"[{"type":"function","function":{"name":"ping"}}]"#;
    let constraints = plan(tools, ToolChoice::Auto, None, true);
    let emits = {
        let mut e = vec![Emit::Text("R.".to_string()), Emit::Id(THINK_CLOSE)];
        e.extend(call_emits("ping", &[]));
        e
    };
    let (_reasoning, _content, calls) = drive_and_parse(&constraints, &emits);
    assert_eq!(calls, vec![("ping".to_string(), json!({}))]);
}

/// Under a tool-call policy a non-strict tool's grammar is its envelope: an
/// undeclared argument is admitted in place of the required one, and reads
/// back as written.
#[test]
fn a_non_strict_tool_under_a_policy_takes_any_arguments() {
    let constraints = plan_constraints_with(
        &spec(),
        &ConstraintRequest {
            tools_json: WEATHER,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
        &PlanOptions::relaxed()
            .with_tool_call_policy(ConstraintPolicy::DefaultStrictFalseAndBestEffort),
    )
    .expect("the front door plans this request");
    let emits = {
        let mut e = vec![Emit::Text("R.".to_string()), Emit::Id(THINK_CLOSE)];
        e.extend(call_emits("get_weather", &[("unit", "metric")]));
        e
    };
    let (_reasoning, _content, calls) = drive_and_parse(&constraints, &emits);
    assert_eq!(
        calls,
        vec![("get_weather".to_string(), json!({"unit": "metric"}))]
    );
}

/// A bare string value holds no marker in either spelling: the parser splits
/// on marker text, so the marker token and the byte that would complete a
/// marker's text are refused, while an ordinary byte continues the value and
/// the value-close token still closes it.
#[test]
fn a_string_value_holds_no_marker_in_either_spelling() {
    let constraints = plan(WEATHER, ToolChoice::Auto, None, true);
    let payload = constraints.payload.as_ref().expect("a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the backend builds");
    let mut runtime = GrammarRuntime::new(Arc::new(backend));
    // Inside a string value, the marker token is refused while an ordinary
    // byte is not.
    let mut in_string = runtime.admit(payload).expect("admitted");
    let call = tokens_of(&call_emits("get_weather", &[("city", "Paris")]));
    for &token in &call[..call.len() - 2] {
        in_string.fill();
        assert_eq!(in_string.try_consume_tokens(&[token]), 1);
    }
    in_string.fill();
    assert!(
        !in_string.mask().is_allowed(TokenId(KEY_OPEN)),
        "a marker token must not satisfy a bare string value"
    );
    assert!(
        in_string
            .mask()
            .is_allowed(TokenId(BYTE_BASE + u32::from(b'P'))),
        "an ordinary byte continues the value"
    );
    for &byte in b"</arg_value" {
        assert_eq!(
            in_string.try_consume_tokens(&[TokenId(BYTE_BASE + u32::from(byte))]),
            1
        );
        in_string.fill();
    }
    let mask = in_string.mask();
    assert!(
        !mask.is_allowed(TokenId(BYTE_BASE + u32::from(b'>'))),
        "a byte must not complete the value-close text"
    );
    assert!(mask.is_allowed(TokenId(VALUE_CLOSE)));
}

/// Whether the compiled grammar allows every token of `emits` in order and
/// then the turn terminator. The error is the first refused step, the
/// terminator's being one past the last token.
fn grammar_accepts(constraints: &Constraints, emits: &[Emit]) -> Result<(), usize> {
    let payload = constraints.payload.as_ref().expect("a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the backend builds");
    let mut runtime = GrammarRuntime::new(Arc::new(backend));
    let mut session = runtime.admit(payload).expect("the grammar compiles");
    let tokens = tokens_of(emits);
    for (step, &token) in tokens.iter().enumerate() {
        session.fill();
        if !session.mask().is_allowed(token) {
            return Err(step);
        }
        assert_eq!(session.try_consume_tokens(&[token]), 1);
    }
    session.fill();
    if !session.mask().is_allowed(STOP) {
        return Err(tokens.len());
    }
    Ok(())
}

/// The calls the shipped parser reads from `emits`, arguments as JSON.
fn parse_calls(constraints: &Constraints, emits: &[Emit]) -> Vec<(String, Value)> {
    let parser = parser_for(&spec(), &constraints.seed).expect("the spec has a parser");
    let mut names: Vec<String> = Vec::new();
    let mut args: Vec<String> = Vec::new();
    for event in run(parser, &pieces_of(emits)) {
        match event {
            Event::ToolCallStart { .. } => {
                names.push(String::new());
                args.push(String::new());
            }
            Event::ToolCallName { index, name } => names[index.0 as usize] = name,
            Event::ToolCallArgsDelta { index, text } => args[index.0 as usize].push_str(&text),
            _ => {}
        }
    }
    names
        .into_iter()
        .zip(args)
        .map(|(name, args)| {
            (
                name,
                serde_json::from_str(&args).unwrap_or(Value::String(args)),
            )
        })
        .collect()
}

/// Two closed tools as a coding client declares them: `bash` takes one
/// string, `ls` one array of strings, and neither takes another key.
const CLOSED_TOOLS: &str = r#"[
    {"type":"function","function":{"name":"bash","parameters":{"type":"object",
        "properties":{"command":{"type":"string"}},"required":["command"],"additionalProperties":false}}},
    {"type":"function","function":{"name":"ls","parameters":{"type":"object",
        "properties":{"paths":{"type":"array","items":{"type":"string"}}},"required":["paths"],"additionalProperties":false}}}]"#;

/// A complete turn: the reasoning close, then one call spelled with marker
/// tokens around `pairs`.
fn turn(name: &str, pairs: &[(&str, &str)]) -> Vec<Emit> {
    let mut emits = vec![Emit::Id(THINK_CLOSE)];
    emits.extend(call_emits(name, pairs));
    emits
}

/// Every stream the grammar accepts parses back to the arguments it spells,
/// so the arguments validate against the client schema. The parser reads the
/// argument markers as text, so a bare value that spells marker text with
/// ordinary tokens must be refused: otherwise the reader splits the value
/// there and returns an undeclared key or a cut value with the grammar
/// satisfied.
#[test]
fn every_accepted_stream_parses_to_the_arguments_it_spells() {
    let constraints = plan(CLOSED_TOOLS, ToolChoice::Auto, None, true);
    let second_key = "ls -la</arg_value><arg_key>timeout</arg_key><arg_value>30";
    let close_only = "grep -rn '</arg_value>' src/ | head";
    let cases = [
        (
            "second key",
            "bash",
            "command",
            second_key,
            json!(second_key),
        ),
        (
            "close only",
            "bash",
            "command",
            close_only,
            json!(close_only),
        ),
    ];
    let mut failures = Vec::new();
    for (case, tool, key, value, written) in cases {
        let emits = turn(tool, &[(key, value)]);
        let verdict = grammar_accepts(&constraints, &emits);
        println!("{case}: grammar refuses at step = {verdict:?}");
        // One token per byte: the refusal belongs at the byte that would
        // complete the value-close text, and anywhere else is another fault.
        let before_marker = &value[..value.find(VALUE_CLOSE_TEXT).expect("a marker")];
        let marker_end =
            tokens_of(&turn(tool, &[(key, before_marker)])).len() - 2 + VALUE_CLOSE_TEXT.len() - 1;
        if let Err(step) = verdict {
            assert_eq!(
                step, marker_end,
                "{case}: refused away from the marker's last byte"
            );
        } else {
            let calls = parse_calls(&constraints, &emits);
            println!("{case}: parsed = {calls:?}");
            let expected = vec![(tool.to_string(), json!({ key: written }))];
            if calls != expected {
                failures.push(format!("{case}: accepted, but parsed {calls:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");

    // Control: an undeclared key spelled with the marker token is refused.
    let mut emits = turn("bash", &[("command", "ls")]);
    emits.pop();
    emits.push(Emit::Marker {
        id: KEY_OPEN,
        text: KEY_OPEN_TEXT,
    });
    emits.push(Emit::Text("timeout".to_string()));
    let verdict = grammar_accepts(&constraints, &emits);
    println!("marker-token control: grammar refuses at step = {verdict:?}");
    assert!(verdict.is_err());
}

/// The grammar takes the argument markers as their tokens only, so a marker
/// spelled with ordinary tokens is refused where a marker belongs, at its
/// first byte.
#[test]
fn text_spelled_markers_are_refused() {
    let constraints = plan(CLOSED_TOOLS, ToolChoice::Auto, None, true);
    let emits = vec![
        Emit::Id(THINK_CLOSE),
        Emit::Id(CALL_OPEN),
        Emit::Text("bash<arg_key>command</arg_key><arg_value>ls</arg_value>".to_string()),
        Emit::Id(CALL_CLOSE),
    ];
    assert_eq!(grammar_accepts(&constraints, &emits), Err(6));
}

/// Text that only resembles a marker stays legal, in a bare value and in a
/// JSON string inside a value, and reads back intact.
#[test]
fn near_marker_text_fills_a_value_intact() {
    let constraints = plan(CLOSED_TOOLS, ToolChoice::Auto, None, true);
    let text = "a < b </div> arg_x </arg_valu <arg_keys> <<arg_ke </arg_key <</arg_value";
    for (tool, key, value, expected) in [
        ("bash", "command", text.to_string(), json!(text)),
        ("ls", "paths", json!([text]).to_string(), json!([text])),
    ] {
        let (_reasoning, _content, calls) =
            drive_and_parse(&constraints, &turn(tool, &[(key, &value)]));
        assert_eq!(calls, vec![(tool.to_string(), json!({ key: expected }))]);
    }
}

/// The CG4 schema battery: the constructs the golden battery sends —
/// `enum`/`const`, `format`+`pattern`, hyphenated and dotted keys, nested
/// containers, and a `propertyNames` root — all plan and compile against the
/// backend, GPU-free.
#[test]
fn the_cg4_schema_battery_compiles() {
    let battery = [
        r#"{"type":"object","properties":{"unit":{"type":"string","enum":["celsius","fahrenheit"]}}}"#,
        r#"{"type":"object","properties":{"version":{"const":"2.0"}}}"#,
        r#"{"type":"object","properties":{"when":{"type":"string","format":"date-time"},"slug":{"type":"string","pattern":"^[a-z-]+$"}}}"#,
        r#"{"type":"object","properties":{"hyphen-key":{"type":"string"},"a.dot":{"type":"integer"},"deep":{"type":"object","properties":{"also-deep":{"type":"boolean"}}}}}"#,
        r#"{"type":"object","properties":{"list":{"type":"array","items":{"type":"string"}},"flags":{"type":"object","additionalProperties":{"type":"boolean"}}}}"#,
        r#"{"type":"object","propertyNames":{"type":"string","maxLength":4},"additionalProperties":{"type":"boolean"}}"#,
    ];
    let mut name = 0;
    for schema in battery {
        name += 1;
        let tools = json!([{"type":"function","function":{"name": format!("tool_{name}"), "parameters": serde_json::from_str::<Value>(schema).expect("a schema")}}]).to_string();
        let constraints = plan(&tools, ToolChoice::Auto, None, true);
        let payload = constraints.payload.as_ref().expect("a grammar");
        let backend = XgrammarBackend::try_new(&vocab()).expect("the backend builds");
        GrammarRuntime::new(Arc::new(backend))
            .admit(payload)
            .unwrap_or_else(|error| panic!("schema {name} refuses to compile: {error}"));
    }
}

/// A top-level `glm_xml` value is bare, closed by the value-close token, so
/// its length bounds survive planning — a bare value holds no escapes — and
/// the compiled grammar stops at them. Nested strings are quoted JSON, whose
/// bounds the escape rule drops.
#[test]
fn a_bare_top_level_value_keeps_and_enforces_its_length_bound() {
    let tools = r#"[{"type":"function","function":{"name":"get_weather","parameters":{
        "type":"object",
        "properties":{"code":{"type":"string","maxLength":10},
                      "nest":{"type":"object","properties":{"x":{"type":"string","maxLength":10}}}},
        "required":["code"]}}}]"#;
    let constraints = plan(tools, ToolChoice::Auto, None, true);
    assert!(
        constraints.dropped.iter().all(|d| d.parameter == "nest.x"),
        "only the nested bound drops: {:?}",
        constraints.dropped
    );
    let payload = constraints.payload.as_ref().expect("a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the backend builds");
    let mut runtime = GrammarRuntime::new(Arc::new(backend));
    let session = runtime
        .admit(payload)
        .expect("a kept bound must still compile");
    let mut session = session;
    // Everything through the value open and ten value bytes, stopping inside
    // the value: the pair's close and the call's close stay unconsumed.
    let mut prefix: Vec<TokenId> = std::iter::once(TokenId(THINK_CLOSE))
        .chain(tokens_of(&call_emits(
            "get_weather",
            &[("code", "aaaaaaaaaa")],
        )))
        .collect();
    prefix.pop();
    prefix.pop();
    for &token in &prefix {
        session.fill();
        assert!(
            session.mask().is_allowed(token),
            "ten characters are inside the bound"
        );
        assert_eq!(session.try_consume_tokens(&[token]), 1);
    }
    session.fill();
    assert!(
        !session
            .mask()
            .is_allowed(TokenId(BYTE_BASE + u32::from(b'a'))),
        "the eleventh character is past maxLength 10"
    );
    assert!(
        session.mask().is_allowed(TokenId(VALUE_CLOSE)),
        "the value closes at the bound"
    );
}

/// The other half of the bound, which the backend treats quite differently:
/// with `</arg_value>` a single token, a value of any length closes, the empty
/// one included, so the front door leaves the minimum where the client put it,
/// and where an `allOf` member's own `allOf` nests it too. See
/// `formatspec::ArgumentMarkers`; `tests/laguna_grammar.rs` drives the
/// byte-spelled half.
#[test]
fn a_bare_value_minimum_does_not_bite_where_the_close_is_a_token() {
    for code in [
        r#"{"type":"string","minLength":3}"#,
        r#"{"type":"string","allOf":[{"allOf":[{"minLength":3}]}]}"#,
    ] {
        let tools = format!(
            r#"[{{"type":"function","function":{{"name":"get_weather","parameters":{{
            "type":"object","properties":{{"code":{code}}},"required":["code"]}}}}}}]"#
        );
        let constraints = plan(&tools, ToolChoice::Auto, None, true);
        assert!(
            constraints.dropped.is_empty(),
            "{code}: nothing is dropped, so no promise is reported broken: {:?}",
            constraints.dropped
        );
        let wire = constraints
            .payload
            .as_ref()
            .expect("a grammar")
            .to_wire()
            .expect("the plan fits the wire");
        assert!(
            wire.contains(r#""minLength":3"#),
            "{code}: the keyword reaches the backend, which is what makes the rest \
             of this test a measurement of the backend and not of the plan"
        );
        for value in ["", "a", "ab", "abc"] {
            assert!(
                accepts_value(&constraints, value),
                "{code}: {value:?} closes its value despite minLength 3"
            );
        }
    }
}

/// Whether the compiled grammar allows every token of one `get_weather` call
/// carrying `value`, driven after the reasoning close.
fn accepts_value(constraints: &Constraints, value: &str) -> bool {
    let payload = constraints.payload.as_ref().expect("a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the backend builds");
    let mut runtime = GrammarRuntime::new(Arc::new(backend));
    let mut session = runtime.admit(payload).expect("the grammar compiles");
    let tokens: Vec<TokenId> = std::iter::once(TokenId(THINK_CLOSE))
        .chain(tokens_of(&call_emits("get_weather", &[("code", value)])))
        .collect();
    for &token in &tokens {
        session.fill();
        if !session.mask().is_allowed(token) {
            return false;
        }
        assert_eq!(session.try_consume_tokens(&[token]), 1);
    }
    true
}

/// CG4's compile bound, GPU-free: one hundred tools with distinct, realistic
/// schemas — per-tool property names and the constructs the golden battery
/// sends — each grammar compiled by the backend, the worst run under a
/// generous wall-clock budget. The plan's own gate (compile p99 < 1 s at 100
/// tools, section 10.2) is the CG4 harness's to measure over the real corpus;
/// this battery pins the proxy against pathological compile growth, because a
/// grammar whose tool schemas are identical apart from the name compiles an
/// order of magnitude faster than one whose schemas are distinct.
#[test]
fn a_hundred_distinct_tools_compile_within_the_gpu_free_budget() {
    const RUNS: usize = 5;
    const BUDGET_MS: u128 = 30_000;
    let mut worst = 0;
    for _run in 0..RUNS {
        let tools: Vec<Value> = (0..100u32)
            .map(|i| {
                let mut properties = Map::new();
                properties.insert(format!("query_{i}"), json!({"type": "string"}));
                properties.insert(format!("limit_{i}"), json!({"type": "integer"}));
                properties.insert(format!("exact_{i}"), json!({"type": "boolean"}));
                match i % 5 {
                    0 => {
                        properties.insert(
                            format!("unit_{i}"),
                            json!({"type": "string", "enum": ["celsius", "fahrenheit"]}),
                        );
                    }
                    1 => {
                        properties.insert(
                            format!("when_{i}"),
                            json!({"type": "string", "format": "date-time"}),
                        );
                        properties.insert(
                            format!("slug_{i}"),
                            json!({"type": "string", "pattern": "^[a-z-]+$"}),
                        );
                    }
                    2 => {
                        let mut nested = Map::new();
                        nested.insert(format!("a.dot_{i}"), json!({"type": "integer"}));
                        properties.insert(
                            format!("nested_{i}"),
                            json!({"type": "object", "properties": nested}),
                        );
                    }
                    3 => {
                        properties.insert(
                            format!("list_{i}"),
                            json!({"type": "array", "items": {"type": "string"}}),
                        );
                    }
                    _ => {
                        properties.insert(format!("version_{i}"), json!({"const": "2.0"}));
                        properties.insert(format!("hyphen-key_{i}"), json!({"type": "string"}));
                    }
                }
                json!({"type":"function","function":{
                    "name": format!("tool_{i}"),
                    "parameters": {"type":"object","properties": properties,
                        "required":[format!("query_{i}")]}
                }})
            })
            .collect();
        let constraints = plan(
            &serde_json::to_string(&tools).expect("serializes"),
            ToolChoice::Auto,
            None,
            true,
        );
        let payload = constraints.payload.as_ref().expect("a grammar");
        let backend = XgrammarBackend::try_new(&vocab()).expect("the backend builds");
        let started = Instant::now();
        GrammarRuntime::new(Arc::new(backend))
            .admit(payload)
            .expect("the 100-tool grammar compiles");
        worst = worst.max(started.elapsed().as_millis());
    }
    assert!(
        worst < BUDGET_MS,
        "the worst 100-distinct-tool compile is {worst} ms, over the GPU-free budget of {BUDGET_MS} ms"
    );
}

// simple: consume a's one at a time on the same session and report
