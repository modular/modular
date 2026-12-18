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

/// The calls the shipped parser reads from `emits`, arguments as streamed.
fn parse_raw_calls(constraints: &Constraints, emits: &[Emit]) -> Vec<(String, String)> {
    let parser = parser_for(&spec(), &constraints.seed).expect("the spec has a parser");
    let mut calls: Vec<(String, String)> = Vec::new();
    for event in run(parser, &pieces_of(emits)) {
        match event {
            Event::ToolCallStart { .. } => calls.push((String::new(), String::new())),
            Event::ToolCallName { index, name } => calls[index.0 as usize].0 = name,
            Event::ToolCallArgsDelta { index, text } => calls[index.0 as usize].1.push_str(&text),
            _ => {}
        }
    }
    calls
}

/// The calls the shipped parser reads from `emits`, arguments as JSON.
fn parse_calls(constraints: &Constraints, emits: &[Emit]) -> Vec<(String, Value)> {
    parse_raw_calls(constraints, emits)
        .into_iter()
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

/// `tools` planned under the `DefaultStrictFalseAndBestEffort` tool-call
/// policy, which holds a strict tool to its full schema.
fn plan_strict(tools: &str) -> Constraints {
    plan_constraints_with(
        &spec(),
        &ConstraintRequest {
            tools_json: tools,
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
    .expect("the front door plans this request")
}

const STRICT_PAIR: &str = r#"[{"type":"function","function":{"name":"lookup","strict":true,
    "parameters":{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"boolean"}},
    "required":["a","b"]}}}]"#;

const STRICT_NESTED: &str = r#"[{"type":"function","function":{"name":"lookup","strict":true,
    "parameters":{"type":"object","properties":{
        "a":{"type":"string"},
        "opts":{"type":"object","properties":{"x":{"type":"string"},"y":{"type":"integer"}},
                "required":["x","y"]}},
    "required":["a","opts"]}}}]"#;

/// The model writes a held tool's keys in its own order, and the template and
/// parser take any order. A grammar that holds declared order masks the key
/// close after a later key, so the model glues the next token onto the key.
#[test]
fn a_strict_tool_takes_its_arguments_in_any_order() {
    let constraints = plan_strict(STRICT_PAIR);
    let (_reasoning, _content, calls) =
        drive_and_parse(&constraints, &turn("lookup", &[("b", "true"), ("a", "x")]));
    assert_eq!(
        calls,
        vec![("lookup".to_string(), json!({"b": true, "a": "x"}))]
    );
}

/// The same holds inside a nested object's JSON value.
#[test]
fn a_strict_tool_takes_nested_keys_in_any_order() {
    let constraints = plan_strict(STRICT_NESTED);
    let (_reasoning, _content, calls) = drive_and_parse(
        &constraints,
        &turn("lookup", &[("a", "x"), ("opts", r#"{"y": 2, "x": "s"}"#)]),
    );
    assert_eq!(
        calls,
        vec![(
            "lookup".to_string(),
            json!({"a": "x", "opts": {"y": 2, "x": "s"}})
        )]
    );
}

const STRICT_OPTIONAL: &str = r#"[{"type":"function","function":{"name":"lookup","strict":true,
    "parameters":{"type":"object","properties":{
        "a":{"type":"string"},
        "c":{"type":"string"},
        "opts":{"type":"object","properties":{"x":{"type":"string"},"z":{"type":"integer"}},
                "required":["x"]}},
    "required":["a"]}}}]"#;

/// Any order still requires each required key by name: no optional or
/// undeclared key takes its place, at the top level or inside a nested object.
#[test]
fn any_order_still_requires_each_required_key() {
    let constraints = plan_strict(STRICT_OPTIONAL);
    for pairs in [vec![("c", "z")], vec![("other", "z")]] {
        let emits = turn("lookup", &pairs);
        let call_close = tokens_of(&emits).len() - 1;
        assert_eq!(
            grammar_accepts(&constraints, &emits),
            Err(call_close),
            "{pairs:?} lacks the required `a`"
        );
    }
    assert_eq!(
        grammar_accepts(&constraints, &turn("lookup", &[("c", "z"), ("a", "x")])),
        Ok(())
    );
    assert_eq!(
        grammar_accepts(
            &constraints,
            &turn("lookup", &[("opts", r#"{"z": 1, "x": "s"}"#), ("a", "x")])
        ),
        Ok(())
    );
    let emits = turn("lookup", &[("a", "x"), ("opts", r#"{"z": 1}"#)]);
    assert!(
        grammar_accepts(&constraints, &emits).is_err(),
        "the nested object lacks the required `x`"
    );
}

/// A required key is written once: a second one is refused, at the top level
/// and inside a nested object. The schema is open, so the name could still
/// grow into an undeclared key: the refusal lands on the key close.
#[test]
fn a_required_key_is_refused_a_second_time() {
    let constraints = plan_strict(STRICT_PAIR);
    let second_key_close = tokens_of(&turn("lookup", &[("a", "x")])).len() + 1;
    assert_eq!(
        grammar_accepts(&constraints, &turn("lookup", &[("a", "x"), ("a", "y")])),
        Err(second_key_close)
    );

    let constraints = plan_strict(STRICT_NESTED);
    let emits = turn(
        "lookup",
        &[("a", "x"), ("opts", r#"{"x": "s", "x": "t", "y": 2}"#)],
    );
    assert!(grammar_accepts(&constraints, &emits).is_err());
}

/// An optional key may repeat in the grammar, but never reaches the client
/// twice: the parser keeps its last value, at the top level and inside a
/// nested object.
#[test]
fn a_repeated_optional_key_reads_back_once() {
    let constraints = plan_strict(STRICT_OPTIONAL);
    for (pairs, expected) in [
        (
            vec![("a", "x"), ("c", "1"), ("c", "2")],
            json!({"a": "x", "c": "2"}),
        ),
        (
            vec![("a", "x"), ("opts", r#"{"x": "s", "z": 1, "z": 2}"#)],
            json!({"a": "x", "opts": {"x": "s", "z": 2}}),
        ),
    ] {
        let emits = turn("lookup", &pairs);
        assert_eq!(grammar_accepts(&constraints, &emits), Ok(()), "{pairs:?}");
        assert_eq!(
            parse_calls(&constraints, &emits),
            vec![("lookup".to_string(), expected)]
        );
        let [(_, raw)] = &parse_raw_calls(&constraints, &emits)[..] else {
            panic!("one call")
        };
        for key in ["\"c\":", "\"z\":"] {
            assert!(raw.matches(key).count() <= 1, "{key} twice in {raw}");
        }
    }
}

/// A tool named `name` with `n` required string keys `k0`..`k{n-1}`.
fn required_keys_tool(name: &str, n: usize) -> Value {
    let properties: Map<String, Value> = (0..n)
        .map(|i| (format!("k{i}"), json!({"type": "string"})))
        .collect();
    let required: Vec<String> = (0..n).map(|i| format!("k{i}")).collect();
    json!({"type":"function","function":{"name":name,"strict":true,
        "parameters":{"type":"object","properties":properties,"required":required}}})
}

/// Whether the grammar takes a call to `name` with its `n` keys in declared
/// order, and with them reversed.
fn takes_orders(constraints: &Constraints, name: &str, n: usize) -> (bool, bool) {
    let keys: Vec<String> = (0..n).map(|i| format!("k{i}")).collect();
    let declared: Vec<(&str, &str)> = keys.iter().map(|k| (k.as_str(), "v")).collect();
    let reversed: Vec<(&str, &str)> = declared.iter().rev().copied().collect();
    (
        grammar_accepts(constraints, &turn(name, &declared)).is_ok(),
        grammar_accepts(constraints, &turn(name, &reversed)).is_ok(),
    )
}

/// Any order costs `2^r` grammar rules for `r` required keys: an object takes
/// any order up to eight required keys and keeps declared order past them.
#[test]
fn any_order_holds_up_to_eight_required_keys() {
    for (n, any_order) in [(8, true), (9, false)] {
        let tools = json!([required_keys_tool("lookup", n)]).to_string();
        assert_eq!(
            takes_orders(&plan_strict(&tools), "lookup", n),
            (true, any_order),
            "{n} required keys"
        );
    }
}

/// A request whose any-order rules pass the backend's expression limit still
/// compiles, in declared order, as it would without any order.
#[test]
fn a_grammar_too_large_for_any_order_compiles_in_declared_order() {
    let mut tools = vec![required_keys_tool("t0", 8), any_order_parameter_tool()];
    tools.extend((1..20).map(|t| {
        let properties: Map<String, Value> = (0..12)
            .map(|i| {
                let schema = match i % 4 {
                    0 => json!({"type": "string"}),
                    1 => json!({"type": "integer"}),
                    2 => json!({"type": "boolean"}),
                    _ => json!({"type": "string", "enum": ["one", "two", "three"]}),
                };
                (format!("t{t}_k{i}"), schema)
            })
            .collect();
        let required: Vec<String> = (0..8).map(|i| format!("t{t}_k{i}")).collect();
        json!({"type":"function","function":{"name":format!("t{t}"),"strict":true,
            "parameters":{"type":"object","properties":properties,"required":required}}})
    }));
    let constraints = plan_strict(&Value::Array(tools).to_string());
    assert_eq!(takes_orders(&constraints, "t0", 8), (true, false));
    assert_eq!(
        grammar_accepts(&constraints, &turn("flags", &[("any_order", "v")])),
        Ok(()),
        "a parameter named like the backend's option survives the retry"
    );
}

/// A closed tool whose one required parameter is named `any_order`.
fn any_order_parameter_tool() -> Value {
    json!({"type":"function","function":{"name":"flags","strict":true,
        "parameters":{"type":"object","properties":{"any_order":{"type":"string"}},
        "required":["any_order"],"additionalProperties":false}}})
}

/// An object with a property count the subset rules do not track keeps
/// declared order.
#[test]
fn a_property_count_bound_keeps_declared_order() {
    let mut tool = required_keys_tool("lookup", 2);
    tool["function"]["parameters"]["maxProperties"] = json!(2);
    let constraints = plan_strict(&json!([tool]).to_string());
    assert_eq!(takes_orders(&constraints, "lookup", 2), (true, false));
}

/// A closed schema keeps any order for its declared keys and still refuses
/// an undeclared one.
#[test]
fn a_closed_strict_tool_takes_any_order_and_refuses_other_keys() {
    let constraints = plan_strict(CLOSED_PAIR);
    let (_reasoning, _content, calls) =
        drive_and_parse(&constraints, &turn("lookup", &[("b", "false"), ("a", "x")]));
    assert_eq!(
        calls,
        vec![("lookup".to_string(), json!({"b": false, "a": "x"}))]
    );

    let mut emits = turn("lookup", &[("b", "false")]);
    emits.pop();
    emits.push(Emit::Marker {
        id: KEY_OPEN,
        text: KEY_OPEN_TEXT,
    });
    emits.push(Emit::Text("c".to_string()));
    let refused_at = tokens_of(&emits).len() - 1;
    assert_eq!(grammar_accepts(&constraints, &emits), Err(refused_at));
}

const CLOSED_PAIR: &str = r#"[{"type":"function","function":{"name":"lookup","strict":true,
    "parameters":{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"boolean"}},
    "required":["a","b"],"additionalProperties":false}}}]"#;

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

/// An `enum` no value of which meets its sibling `type` or `items` is a pair
/// the backend refuses. A best-effort plan of a strict tool drops the `enum`,
/// so the grammar compiles and still holds the siblings: an integer is
/// accepted, a string is not.
#[test]
fn an_enum_no_value_meets_compiles_once_dropped() {
    let tools = r#"[{"type":"function","function":{"name":"book","strict":true,"parameters":{"type":"object","properties":{"guests":{"type":"integer","enum":["1","any"]},"tags":{"type":"array","items":{"type":"string"},"enum":["a"]}}}}}]"#;
    let constraints = plan_constraints_with(
        &spec(),
        &ConstraintRequest {
            tools_json: tools,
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
    let booking = |guests| turn("book", &[("guests", guests), ("tags", r#"["x"]"#)]);
    assert_eq!(grammar_accepts(&constraints, &booking("2")), Ok(()));
    assert!(grammar_accepts(&constraints, &booking("any")).is_err());
    let dropped: Vec<(&str, &str)> = constraints
        .dropped
        .iter()
        .map(|record| (record.parameter.as_str(), record.keyword))
        .collect();
    assert_eq!(dropped, [("tags", "enum"), ("guests", "enum")]);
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

/// Plans `tools` under prod's policy, every declared tool strict.
fn plan_under_prod_policy(tools: &str) -> Constraints {
    plan_constraints_with(
        &spec(),
        &ConstraintRequest {
            tools_json: tools,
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
            .with_tool_call_policy(ConstraintPolicy::ForceStrictTrueAndBestEffort),
    )
    .expect("the front door plans this request")
}

/// One refused shape: a label, the property's declared schema, its name,
/// the value as the model spells it, the value it reads back as, and the
/// keyword the plan reports dropping, `None` where the rewrite is exact.
type RewriteCase = (
    &'static str,
    Value,
    &'static str,
    &'static str,
    Value,
    Option<&'static str>,
);

/// Shapes the converter refuses as declared, seen in production and in a
/// BFCL run: the planner rewrites each into one it compiles, without
/// opening the tool, and the call reads back through the rewritten grammar.
#[test]
fn the_planner_rewrites_what_the_converter_refuses() {
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    let cases: [RewriteCase; 10] = [
        (
            "format beside pattern",
            json!({"type":"string", "format":"date",
                   "pattern":"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"}),
            "day",
            "2026-12-11",
            json!("2026-12-11"),
            Some("format"),
        ),
        (
            "an integer bound past the 64-bit range",
            json!({"type":"integer", "maximum":1e19}),
            "count",
            "4",
            json!(4),
            Some("maximum"),
        ),
        (
            "a fractional integer bound",
            json!({"type":"integer", "minimum":0.5}),
            "count",
            "4",
            json!(4),
            Some("minimum"),
        ),
        (
            "an enum no value of which meets its type",
            json!({"type":"boolean", "enum":["True", "False", "dontcare"]}),
            "has_wifi",
            "true",
            json!(true),
            Some("enum"),
        ),
        (
            "an anyOf branch closed over a name the base declares",
            json!({"type":"object", "properties":{"question":{"type":"string"}},
                   "anyOf":[{"properties":{"answer":{"type":"string"}},
                             "additionalProperties":false},
                            {"required":["question"]}]}),
            "ask",
            r#"{"question": "q", "answer": "a"}"#,
            json!({"question": "q", "answer": "a"}),
            Some("anyOf"),
        ),
        (
            "an anyOf branch and its base both setting type and required",
            json!({"type":"object",
                   "properties":{"role":{"type":"string"}, "content":{"type":"string"}},
                   "required":["role"],
                   "anyOf":[{"type":"object", "required":["content"]},
                            {"required":["tool_calls"]}]}),
            "message",
            r#"{"role": "user", "content": "hi"}"#,
            json!({"role": "user", "content": "hi"}),
            None,
        ),
        (
            "a disjoint oneOf whose branches repeat the base type",
            json!({"type":"object",
                   "oneOf":[{"type":"object", "properties":{"kind":{"const":"a"}},
                             "required":["kind"]},
                            {"type":"object", "properties":{"kind":{"const":"b"}},
                             "required":["kind"]}]}),
            "pick",
            r#"{"kind": "b"}"#,
            json!({"kind": "b"}),
            None,
        ),
        (
            "an overlapping oneOf beside a base required",
            json!({"type":"object", "properties":{"id":{"type":"string"}},
                   "required":["id"],
                   "oneOf":[{"required":["a"]}, {"required":["b"]}]}),
            "lookup",
            r#"{"id": "x", "a": 1}"#,
            json!({"id": "x", "a": 1}),
            Some("oneOf"),
        ),
        (
            "allOf members with two patterns",
            json!({"type":"string", "allOf":[{"pattern":"^[a-z]+$"}, {"pattern":"^.{1,8}$"}]}),
            "slug",
            "abc",
            json!("abc"),
            Some("pattern"),
        ),
        (
            "allOf members with two types",
            json!({"type":"string", "allOf":[{"type":["string", "null"]}, {"minLength":1}]}),
            "label",
            "x",
            json!("x"),
            None,
        ),
    ];
    let mut runtime = GrammarRuntime::new(Arc::new(backend));
    for (label, property, key, spelled, value, keyword) in cases {
        let parameters = json!({"type":"object", "properties":{key: property.clone()},
                                "required":[key], "additionalProperties":false});
        let tools = json!([{"type":"function", "function":{"name":"act",
                            "parameters": parameters}}])
        .to_string();
        let constraints = plan_under_prod_policy(&tools);
        let payload = constraints.payload.as_ref().expect("a grammar");
        let mut declared = serde_json::to_value(payload).expect("the payload serializes");
        assert!(
            restore_property(&mut declared, key, &property),
            "{label}: the frame holds no `{key}` property"
        );
        let declared = serde_json::from_value(declared).expect("the frame deserializes");
        assert!(
            runtime.admit(&declared).is_err(),
            "{label}: the converter compiles the declared schema, so the rule is moot"
        );
        assert!(
            constraints.relaxed.is_empty(),
            "{label}: the tool was opened: {:?}",
            constraints.relaxed
        );
        if let Some(keyword) = keyword {
            assert!(
                constraints
                    .dropped
                    .iter()
                    .any(|drop| drop.tool == "act" && drop.keyword == keyword),
                "{label}: no {keyword} drop reported: {:?}",
                constraints.dropped
            );
        }
        let emits = {
            let mut e = vec![Emit::Text("R.".to_string()), Emit::Id(THINK_CLOSE)];
            e.extend(call_emits("act", &[(key, spelled)]));
            e
        };
        let (_reasoning, _content, calls) = drive_and_parse(&constraints, &emits);
        assert_eq!(
            calls,
            vec![("act".to_string(), json!({key: value}))],
            "{label}"
        );
    }
}

/// Puts `declared` back as `key`'s schema wherever the frame declares that
/// property, so the frame carries the schema as the client sent it.
fn restore_property(node: &mut Value, key: &str, declared: &Value) -> bool {
    match node {
        Value::Object(object) => {
            let mut restored = false;
            if let Some(Value::Object(properties)) = object.get_mut("properties")
                && let Some(slot) = properties.get_mut(key)
            {
                *slot = declared.clone();
                restored = true;
            }
            for child in object.values_mut() {
                restored |= restore_property(child, key, declared);
            }
            restored
        }
        Value::Array(items) => {
            let mut restored = false;
            for item in items {
                restored |= restore_property(item, key, declared);
            }
            restored
        }
        _ => false,
    }
}
