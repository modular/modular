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

//! Parses canned GLM-5.3 generations with the shipped document, the way the
//! orchestrator feeds the parser: marker token ids as `Special` pieces,
//! everything else as decoded text.
//!
//! The generations here are the spec-level half of the CG3 battery — marker
//! look-alike, hyphen and dot keys, enum and const typing, zero-argument
//! calls, several calls in one delta, a truncated call, and a `response_format`
//! answer beside tools — each held against the reading the parity parser
//! (`glm5_1_modulev3/tool_parser.py`) produces. The oracle fixture in `testdata/` and
//! the generators beside it record what vLLM's and SGLang's GLM parsers make
//! of the same cases; live-server oracle runs are recorded as pending.
//!
//! This surface emits a call's arguments atomically at its close, so the
//! streamed and whole readings compared here agree exactly; the engines
//! stream each completed pair, a divergence the atomic emission is chosen
//! over for now.

use formatspec::{
    ConstraintRequest, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, plan_constraints, spec_from_json,
    specs::GLM5_3,
};
use formatspec_wire::TokenId;
use serde_json::Value;

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";
const KEY_OPEN: &str = "<arg_key>";
const KEY_CLOSE: &str = "</arg_key>";
const VALUE_OPEN: &str = "<arg_value>";
const VALUE_CLOSE: &str = "</arg_value>";

/// The marker spellings the document delivers as token ids, so a
/// generation's text splits into `Special` pieces and text pieces exactly the
/// way the engine's commits and the decoder's text would. The argument-pair
/// markers are deliberately absent: they are not frame markers, so their
/// tokens stay `Text` pieces carrying the decoded spelling, which is what the
/// walker's pair reader scans for.
const ID_MARKERS: [(&str, u32); 5] = [
    (THINK_OPEN, 154_841),
    (THINK_CLOSE, 154_842),
    (CALL_OPEN, 154_843),
    (CALL_CLOSE, 154_844),
    ("<|endoftext|>", 154_820),
];

/// One `key-open k key-close value-open v value-close` pair, spelled as the
/// template writes it: nothing between the key close and the value open.
fn pair(k: &str, v: &str) -> String {
    format!("{KEY_OPEN}{k}{KEY_CLOSE}{VALUE_OPEN}{v}{VALUE_CLOSE}")
}

/// One call frame: `open name pairs close`.
fn frame(name: &str, pairs: &str) -> String {
    format!("{CALL_OPEN}{name}{pairs}{CALL_CLOSE}")
}

/// The pieces a generation's text becomes: an id-delivered marker's spelling
/// is the token the engine commits, everything else — the argument markers
/// included — is decoded text.
fn pieces(text: &str) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut rest = text;
    'outer: while !rest.is_empty() {
        for (spelling, id) in ID_MARKERS {
            if let Some(tail) = rest.strip_prefix(spelling) {
                out.push(Piece::Special { id: TokenId(id) });
                rest = tail;
                continue 'outer;
            }
        }
        let end = ID_MARKERS
            .iter()
            .filter_map(|(spelling, _)| rest.find(spelling))
            .min()
            .unwrap_or(rest.len());
        out.push(Piece::Text {
            text: rest[..end].to_string(),
        });
        rest = &rest[end..];
    }
    out
}

const WEATHER: &str = r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#;
const TYPED: &str = r#"[
    {"type":"function","function":{"name":"search","parameters":{
        "type":"object",
        "properties":{
            "query":{"type":"string"},
            "limit":{"type":"integer"},
            "exact":{"type":"boolean"},
            "version":{"const":"2.0"},
            "nested":{"type":"object","properties":{"deep-key":{"type":"string"},"a.dot":{"type":"integer"}}},
            "hyphen-key":{"type":"string"}
        },
        "required":["query"]
    }}}
]"#;
const NO_ARGS: &str = r#"[{"type":"function","function":{"name":"ping"}}]"#;

#[derive(Default)]
struct Outcome {
    reasoning: String,
    content: String,
    /// `(name, arguments, partial)`, in call order.
    calls: Vec<(String, Value, bool)>,
}

/// Plans the request the orchestrator would and parses `text`'s pieces with
/// the seed the plan hands back. An unspecified intent resolves inside the
/// reasoning block: the template prefills its open marker.
fn parse(tools: &str, choice: ToolChoice, text: &str) -> Outcome {
    let spec = spec_from_json(GLM5_3).expect("the shipped GLM-5.3 spec is valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: tools,
            tool_choice: choice,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request");
    let parser = parser_for(&spec, &constraints.seed).expect("the document builds a parser");
    let assembled = assemble(&run(parser, &pieces(text)));
    assert_eq!(
        constraints.seed.initial_state,
        formatspec::InitialReasoningState::Active,
        "the template prefills the reasoning open marker"
    );
    assembled
}

fn assemble(events: &[Event]) -> Outcome {
    let mut outcome = Outcome::default();
    let mut arguments: Vec<String> = Vec::new();
    for event in events {
        match event {
            Event::ReasoningDelta { text } => outcome.reasoning.push_str(text),
            Event::ContentDelta { text } => outcome.content.push_str(text),
            Event::ToolCallStart { index } => {
                assert_eq!(
                    index.0 as usize,
                    outcome.calls.len(),
                    "calls open in order: {events:?}"
                );
                outcome.calls.push((String::new(), Value::Null, false));
                arguments.push(String::new());
            }
            Event::ToolCallName { index, name } => outcome.calls[index.0 as usize].0 = name.clone(),
            Event::ToolCallArgsDelta { index, text } => arguments[index.0 as usize].push_str(text),
            Event::ToolCallEnd { index, partial } => {
                let i = index.0 as usize;
                outcome.calls[i].1 = serde_json::from_str(&arguments[i])
                    .expect("a closed call's arguments are JSON");
                outcome.calls[i].2 = *partial;
            }
            _ => {}
        }
    }
    outcome
}

fn call(name: &str, arguments: Value) -> (String, Value, bool) {
    (name.to_string(), arguments, false)
}

/// Reasoning the template prefilled open, then the answer: the first channel
/// holds everything up to the close, the second the rest.
#[test]
fn reasoning_then_content_split_at_the_channel_markers() {
    let outcome = parse(
        "[]",
        ToolChoice::Auto,
        &format!("Let me add the numbers.{THINK_CLOSE}2 + 2 = 4."),
    );
    assert_eq!(outcome.reasoning, "Let me add the numbers.");
    assert_eq!(outcome.content, "2 + 2 = 4.");
    assert!(outcome.calls.is_empty());
}

/// A call with a bare string argument: the frame's markers are structure,
/// never content, and the value keeps every byte.
#[test]
fn a_call_reports_its_bare_name_and_json_arguments() {
    let outcome = parse(
        WEATHER,
        ToolChoice::Auto,
        &format!(
            "Need the weather.{}",
            frame("get_weather", &pair("city", "Paris"))
        ),
    );
    assert_eq!(outcome.reasoning, "Need the weather.");
    assert!(outcome.content.is_empty());
    assert_eq!(
        outcome.calls,
        vec![call("get_weather", serde_json::json!({"city": "Paris"}))]
    );
}

/// A call whose schema declares no parameters: the arguments object is empty,
/// the name is the whole bare body.
#[test]
fn a_zero_argument_call_reports_an_empty_arguments_object() {
    let outcome = parse(NO_ARGS, ToolChoice::Auto, &frame("ping", ""));
    assert_eq!(outcome.calls, vec![call("ping", serde_json::json!({}))]);
}

/// Typed, const-typed, hyphenated and dotted keys: the value decodes
/// JSON-first, the string `const` pins its type, and the key texts round-trip.
#[test]
fn typed_and_awkward_keys_read_back_as_declared() {
    let outcome = parse(
        TYPED,
        ToolChoice::Auto,
        &format!(
            "R.{}",
            frame(
                "search",
                &format!(
                    "{}{}{}{}",
                    pair("query", "rust closures"),
                    pair("limit", "5"),
                    pair("exact", "true"),
                    format_args!(
                        "{}{}",
                        pair("version", "2.0"),
                        format!(
                            "{}{}",
                            pair("nested", r#"{"deep-key":"42","a.dot":7}"#),
                            pair("hyphen-key", "x-y")
                        )
                    )
                )
            )
        ),
    );
    assert_eq!(
        outcome.calls,
        vec![call(
            "search",
            serde_json::json!({
                "query": "rust closures",
                "limit": 5,
                "exact": true,
                "version": "2.0",
                "nested": {"deep-key": "42", "a.dot": 7},
                "hyphen-key": "x-y",
            })
        )],
        "the const string coerces, the rest decode as their JSON types"
    );
}

/// Several calls in one generation — and the same generation split at every
/// different chunk boundary — read the same: the walker's recovery is
/// independent of how the stream was chunked.
#[test]
fn several_calls_in_one_generation_read_the_same_however_chunked() {
    let text = format!(
        "R.{}{}",
        frame("get_weather", &pair("city", "Paris")),
        frame("get_weather", &pair("city", "Rome"))
    );
    let coarse = parse(WEATHER, ToolChoice::Auto, &text);

    // The finest chunking: every character its own piece, markers their own
    // specials — the way a slow stream would arrive.
    let fine_pieces: Vec<Piece> = {
        let mut out = Vec::new();
        for piece in pieces(&text) {
            match piece {
                Piece::Special { id } => out.push(Piece::Special { id }),
                Piece::Text { text } => {
                    for c in text.chars() {
                        out.push(Piece::Text {
                            text: c.to_string(),
                        });
                    }
                }
                _ => {}
            }
        }
        out
    };
    let spec = spec_from_json(GLM5_3).expect("valid");
    let constraints = plan_constraints(
        &spec,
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
    )
    .expect("plans");
    let parser = parser_for(&spec, &constraints.seed).expect("builds");
    let fine = assemble(&run(parser, &fine_pieces));

    assert_eq!(coarse.calls.len(), 2, "{:?}", coarse.calls);
    assert_eq!(coarse.reasoning, "R.");
    assert_eq!(fine.reasoning, coarse.reasoning);
    assert_eq!(fine.content, coarse.content);
    assert_eq!(
        fine.calls,
        vec![
            call("get_weather", serde_json::json!({"city": "Paris"})),
            call("get_weather", serde_json::json!({"city": "Rome"})),
        ]
    );
}

/// A stream cut inside a value: the completed pairs survive, the call is
/// partial, and the truncated pair is dropped — the parity parser's
/// `_ARG_PAIR_RE` reading.
#[test]
fn a_call_cut_mid_value_recovers_its_completed_pairs_as_partial() {
    // The stream stops inside the second value: no value close, no call close.
    let truncated = format!("{KEY_OPEN}units{KEY_CLOSE} {VALUE_OPEN}c");
    let completed = pair("city", "Paris");
    let text = format!("R.{CALL_OPEN}get_weather{completed}{truncated}");
    let outcome = parse(WEATHER, ToolChoice::Auto, &text);
    assert_eq!(
        outcome.calls,
        vec![(
            "get_weather".to_string(),
            serde_json::json!({"city": "Paris"}),
            true
        )],
        "the truncated pair is dropped and the call is partial"
    );
}

/// Marker look-alike — text that resembles the markers but is not their
/// exact spelling, so the tokenizer emits ordinary tokens for it — are
/// content, not structure: the classifier keys on token ids, and the walker
/// on id-delivered markers only.
#[test]
fn marker_look_alike_in_plain_content_stays_content() {
    let text = "Use <tool_call -ish tags in <arg_key brackets freely.</think. Like this.";
    let outcome = parse("[]", ToolChoice::Auto, &format!("R.{THINK_CLOSE}{text}"));
    assert_eq!(outcome.reasoning, "R.");
    assert_eq!(outcome.content, text, "the look-alike is plain text");
    assert!(outcome.calls.is_empty(), "{:?}", outcome.calls);
}

/// A stray call-close with no open is a no-op, and content flows around it.
#[test]
fn a_stray_call_close_is_a_no_op() {
    let outcome = parse(
        WEATHER,
        ToolChoice::Auto,
        &format!("R.{THINK_CLOSE}Here you go.{CALL_CLOSE}And more."),
    );
    assert_eq!(outcome.reasoning, "R.");
    assert!(outcome.calls.is_empty());
    assert_eq!(outcome.content, "Here you go.And more.");
}

/// A think-open id the answer quotes after the channel closed is the text it
/// spells, not a reopened channel: GLM-5.3's open marker is a plain token
/// the model can emit mid-answer, so only the turn's first one opens it and
/// a special one (which cannot appear as content) may reopen.
#[test]
fn a_post_close_open_id_is_answer_text_not_a_reopened_channel() {
    let outcome = parse(
        "[]",
        ToolChoice::Auto,
        &format!("Need the sum.{THINK_CLOSE}It is 4.{THINK_OPEN}Wrap it in these tags."),
    );
    assert_eq!(
        outcome.reasoning, "Need the sum.",
        "only the first block is reasoning"
    );
    assert_eq!(
        outcome.content,
        format!("It is 4.{THINK_OPEN}Wrap it in these tags."),
        "the stray open stays answer text"
    );
    assert!(outcome.calls.is_empty(), "{:?}", outcome.calls);
}

/// A `response_format` beside tools: once the schema answer commits, a call
/// marker inside it is data, not the opening of a call — and, because the
/// marker tokens are plain, the answer keeps the bytes they spell. A strict
/// tool keeps both branches in the seed, so the gate and the walker both run.
#[test]
fn a_response_format_answer_locks_out_call_scanning() {
    let spec = spec_from_json(GLM5_3).expect("the shipped GLM-5.3 spec is valid");
    let strict_weather = r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},"strict":true}}]"#;
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: strict_weather,
            tool_choice: ToolChoice::Auto,
            response_schema: Some(r#"{"type":"object","properties":{"note":{"type":"string"}}}"#),
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("plans");
    let parser = parser_for(&spec, &constraints.seed).expect("builds");
    // The answer commits its schema, then marker ids arrive inside it —
    // mask-loose, but each must read as the text it spells, never open a
    // call and never re-open the reasoning channel.
    let text = format!("R.{THINK_CLOSE}{{\"note\": \"a {CALL_OPEN} b {THINK_OPEN} c\"}}");
    let outcome = assemble(&run(parser, &pieces(&text)));
    assert_eq!(outcome.reasoning, "R.");
    assert!(
        outcome.calls.is_empty(),
        "a marker inside the schema answer opened a phantom call: {:?}",
        outcome.calls
    );
    assert_eq!(
        outcome.content,
        format!("{{\"note\": \"a {CALL_OPEN} b {THINK_OPEN} c\"}}"),
        "the schema answer keeps the bytes its marker ids spell"
    );
}

/// Without a strict tool, `auto` beside a schema answers with the schema
/// alone: the parser is the plain content one, and it too keeps the bytes a
/// marker id spells inside the answer.
#[test]
fn a_schema_only_answer_still_keeps_the_marker_bytes() {
    let spec = spec_from_json(GLM5_3).expect("the shipped GLM-5.3 spec is valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: WEATHER,
            tool_choice: ToolChoice::Auto,
            response_schema: Some(r#"{"type":"object","properties":{"note":{"type":"string"}}}"#),
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("plans");
    let parser = parser_for(&spec, &constraints.seed).expect("builds");
    let text = format!("R.{THINK_CLOSE}{{\"note\": \"a {CALL_OPEN} b\"}}");
    let outcome = assemble(&run(parser, &pieces(&text)));
    assert_eq!(outcome.reasoning, "R.");
    assert!(outcome.calls.is_empty(), "{:?}", outcome.calls);
    assert_eq!(
        outcome.content,
        format!("{{\"note\": \"a {CALL_OPEN} b\"}}"),
        "the schema-only answer keeps the bytes its marker ids spell"
    );
}

/// `parallel_tool_calls: false` still parses every call the model emits; the
/// single-call rule is the grammar's, not the parser's.
#[test]
fn parallel_tool_calls_false_parses_both_calls_anyway() {
    let spec = spec_from_json(GLM5_3).expect("the shipped GLM-5.3 spec is valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: WEATHER,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: false,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("plans");
    let parser = parser_for(&spec, &constraints.seed).expect("builds");
    let text = format!(
        "R.{}{}",
        frame("get_weather", &pair("city", "Paris")),
        frame("get_weather", &pair("city", "Rome"))
    );
    let outcome = assemble(&run(parser, &pieces(&text)));
    assert_eq!(outcome.calls.len(), 2);
}

/// The recorded-oracle harness: what vLLM's and SGLang's GLM parsers make of
/// every canned generation, replayed through this document's parser. The
/// `agrees_with` lists are the parity record — a competitor change that moves
/// one of them fails the claim — and the three cases where no engine agrees
/// are genuine divergences, stated in the table rather than papered over.
const VLLM: &str = "vllm";
const VLLM_STREAM: &str = "vllm_stream";
const SGLANG: &str = "sglang";
const SGLANG_STREAM: &str = "sglang_stream";
const ALL: &[&str] = &[VLLM, VLLM_STREAM, SGLANG, SGLANG_STREAM];
const SGLANG_BOTH: &[&str] = &[SGLANG, SGLANG_STREAM];
const NONE: &[&str] = &[];

struct OracleCase {
    name: &'static str,
    /// What this document's parser produces: reasoning, content, calls.
    reasoning: String,
    content: String,
    /// `(name, arguments as JSON text)`, in call order.
    calls: Vec<(String, Value)>,
    agrees_with: &'static [&'static str],
}

fn parse_oracle_case(oracle: &Value, case: &Value) -> OracleCase {
    let spec = spec_from_json(GLM5_3).expect("the shipped GLM-5.3 spec is valid");
    let tools = case["tools"]
        .as_str()
        .map(|set| oracle["tools"][set].to_string())
        .unwrap_or_else(|| "[]".to_string());
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: &tools,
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
    )
    .expect("the front door plans this request");
    let parser = parser_for(&spec, &constraints.seed).expect("the document builds a parser");
    let events = run(parser, &pieces(case["output"].as_str().expect("an output")));
    let outcome = assemble(&events);
    let calls = outcome
        .calls
        .into_iter()
        .map(|(name, arguments, _)| (name, arguments))
        .collect();
    OracleCase {
        name: "",
        reasoning: outcome.reasoning,
        content: outcome.content,
        calls,
        agrees_with: &[],
    }
}

fn recorded(engine: &str, case: &Value) -> Value {
    case.get(engine)
        .unwrap_or_else(|| panic!("the oracle records {} for {}", engine, case["name"]))
        .clone()
}

fn assert_agrees(case: &OracleCase, engine: &str, recorded: &Value) {
    let mine = serde_json::json!({
        "reasoning": case.reasoning,
        "content": case.content,
        "calls": case.calls.iter().map(|(name, arguments)| serde_json::json!({
            "name": name,
            "arguments": arguments,
        })).collect::<Vec<_>>(),
    });
    assert_eq!(&mine, recorded, "{} disagrees with {}", case.name, engine);
}

/// A single call to `name` with one string parameter, the common shape.
fn call_with(name: &str, key: &str, value: &str) -> (String, Value) {
    (name.to_string(), serde_json::json!({ key: value }))
}

#[test]
fn the_recorded_oracle_holds_for_every_case() {
    let oracle: Value = serde_json::from_str(include_str!("../testdata/glm5_3_parse_oracle.json"))
        .expect("the oracle fixture is JSON");

    // The live-server oracle runs the plan's CG3 asks for are recorded as
    // pending, not skipped silently.
    assert!(
        oracle["pending"]["sglang_live_server"].is_string()
            && oracle["pending"]["vllm_live_server"].is_string()
            && oracle["pending"]["max"].is_string(),
        "the live-server oracle runs must stay recorded as pending: {}",
        oracle["pending"]
    );

    let cases = oracle["cases"].as_array().expect("the fixture's cases");
    let by_name = |name: &str| {
        cases
            .iter()
            .find(|c| c["name"] == name)
            .unwrap_or_else(|| panic!("the fixture records no case {name:?}"))
    };

    let weather = call_with("get_weather", "city", "Paris");
    let rome = call_with("get_weather", "city", "Rome");
    let typed = (
        "search".to_string(),
        serde_json::json!({
            "query": "rust closures",
            "limit": 5,
            "exact": true,
            "version": "2.0",
            "nested": {"deep-key": "42", "a.dot": 7},
            "hyphen-key": "x-y",
        }),
    );
    // The exact marker spellings inside a value: every marker token the
    // vocabulary does not mark special arrives as the text it spells, so the
    // value keeps the bytes of both, the way the streaming engines read it.
    let markers_in_a_value = (
        "search".to_string(),
        serde_json::json!({
            "query": format!("use {THINK_CLOSE} tag-ish {KEY_CLOSE} freely"),
        }),
    );

    let expected: Vec<OracleCase> = vec![
        OracleCase {
            name: "reasoning_then_content",
            reasoning: "Need the sum.".to_string(),
            content: "2 + 2 = 4.".to_string(),
            calls: vec![],
            agrees_with: ALL,
        },
        OracleCase {
            name: "multiline_reasoning",
            // vLLM strips the newline before the close marker; SGLang's
            // glm45, reasoning forced the way its server forces it, keeps
            // the byte-exact span this parser (and MAX's) keeps.
            reasoning: "\nStep one.\nStep two.\n".to_string(),
            content: "\n\nThe answer is 4.".to_string(),
            calls: vec![],
            agrees_with: SGLANG_BOTH,
        },
        OracleCase {
            name: "no_reasoning_close",
            reasoning: "Everything I write is reasoning.".to_string(),
            content: String::new(),
            calls: vec![],
            agrees_with: ALL,
        },
        OracleCase {
            name: "single_call",
            reasoning: "Need the weather.".to_string(),
            content: String::new(),
            calls: vec![weather.clone()],
            agrees_with: ALL,
        },
        OracleCase {
            name: "call_without_reasoning",
            reasoning: String::new(),
            content: String::new(),
            calls: vec![weather.clone()],
            agrees_with: ALL,
        },
        OracleCase {
            name: "content_around_a_call",
            reasoning: "Let me check.".to_string(),
            content: "Sure thing.Done.".to_string(),
            calls: vec![weather.clone()],
            agrees_with: &[VLLM_STREAM, SGLANG, SGLANG_STREAM],
        },
        OracleCase {
            name: "zero_arg_call",
            reasoning: "R.".to_string(),
            content: String::new(),
            calls: vec![("ping".to_string(), serde_json::json!({}))],
            agrees_with: ALL,
        },
        OracleCase {
            name: "typed_and_awkward_keys",
            reasoning: "R.".to_string(),
            content: String::new(),
            calls: vec![typed],
            agrees_with: ALL,
        },
        OracleCase {
            name: "parallel_calls",
            reasoning: "R.".to_string(),
            content: String::new(),
            calls: vec![weather.clone(), rome],
            agrees_with: ALL,
        },
        OracleCase {
            name: "call_opens_inside_reasoning",
            reasoning: "Need it now.".to_string(),
            content: String::new(),
            calls: vec![weather.clone()],
            agrees_with: ALL,
        },
        OracleCase {
            name: "value_holding_marker_look_alike",
            reasoning: "R.".to_string(),
            content: String::new(),
            calls: vec![markers_in_a_value],
            agrees_with: &[VLLM_STREAM, SGLANG, SGLANG_STREAM],
        },
        OracleCase {
            name: "truncated_mid_value",
            reasoning: "R.".to_string(),
            content: String::new(),
            calls: vec![weather.clone()],
            agrees_with: &[VLLM],
        },
        OracleCase {
            name: "truncated_mid_name",
            // No engine recovers a name from a cut stream the same way:
            // this parser reports the partial name it holds, vLLM reports
            // no call, SGLang keeps the text as content.
            reasoning: "R.".to_string(),
            content: String::new(),
            calls: vec![("get_wea".to_string(), serde_json::json!({}))],
            agrees_with: NONE,
        },
        OracleCase {
            name: "call_close_inside_a_value",
            // The engines' regexes read decoded text, where the value
            // close and the call close spell out; here each marker id is
            // structure, so only the plain text between them stays content —
            // SGLang's stream keeps exactly that.
            reasoning: "R.".to_string(),
            content: format!(" text{VALUE_CLOSE}"),
            calls: vec![weather],
            agrees_with: &[SGLANG_STREAM],
        },
        OracleCase {
            name: "marker_look_alike_in_content",
            reasoning: "R.".to_string(),
            content: format!(
                "Use {} -ish and {} brackets freely.",
                &CALL_OPEN[..CALL_OPEN.len() - 1],
                &KEY_OPEN[1..]
            ),
            calls: vec![],
            agrees_with: ALL,
        },
    ];

    assert_eq!(expected.len(), cases.len(), "every case is claimed");
    for case in &expected {
        let recorded_case = by_name(case.name);
        let mut parsed = parse_oracle_case(&oracle, recorded_case);
        parsed.name = case.name;
        assert_eq!(parsed.reasoning, case.reasoning, "{}: reasoning", case.name);
        assert_eq!(parsed.content, case.content, "{}: content", case.name);
        assert_eq!(
            parsed.calls,
            case.calls,
            "{}: calls (recorded {} for vllm)",
            case.name,
            serde_json::to_string(&recorded(VLLM, recorded_case)).unwrap_or_default()
        );
        for engine in case.agrees_with {
            assert_agrees(case, engine, &recorded(engine, recorded_case));
        }
    }
}
