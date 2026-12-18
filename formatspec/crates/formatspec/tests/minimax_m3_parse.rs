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

//! The shipped MiniMax-M3 document, planned and parsed the way a host runs it.
//!
//! The model outputs are the ones vLLM's and SGLang's MiniMax-M3 parser tests
//! assert on, so a request answered by either engine and by this parser
//! surfaces the same calls. Pieces are built as a host builds them: the ids the
//! spec names arrive as [`Piece::Special`] and everything else, the namespace
//! token included, as its decoded text.

use formatspec::{
    ConstraintPolicy, FormatSpec, InitialReasoningState, PlanOptions, ReasoningIntent, ToolChoice,
    classify,
    events::{Event, Piece},
    marker_ids, parser_for, spec_from_json,
    specs::{MINIMAX_M3, MINIMAX_M4},
    testing::holding_schemas,
};
use serde_json::{Value, json};

mod common;
use common::{Turn, events::fold, read, shipped};

const NS: &str = "]<]minimax[>[";
const NS_ID: u32 = 200_058;

/// The spellings of the ids a host classifies as markers.
const MARKERS: [(&str, u32); 5] = [
    ("<tool_call>", 200_052),
    ("</tool_call>", 200_053),
    ("<mm:think>", 200_059),
    ("</mm:think>", 200_060),
    ("[e~[", 200_020),
];

/// vLLM's `create_order` tool plus the fixtures its single-call tests use.
fn tools() -> String {
    json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}
        }}},
        {"type": "function", "function": {"name": "convert", "parameters": {
            "type": "object",
            "properties": {
                "whole": {"type": "number"},
                "flag": {"type": "boolean"},
                "payload": {"type": "object"},
                "items": {"type": "array"},
                "empty": {"type": "string"}
            }
        }}},
        {"type": "function", "function": {"name": "create_order", "parameters": {
            "type": "object",
            "properties": {
                "user_id": {"type": "integer"},
                "urgent": {"type": "boolean"},
                "note": {"type": "string"},
                "shipping": {"type": "object", "properties": {
                    "city": {"type": "string"}, "zip": {"type": "integer"}
                }},
                "items": {"type": "array", "items": {"type": "object", "properties": {
                    "sku": {"type": "string"}, "qty": {"type": "integer"}
                }}},
                "metadata": {"type": "object", "additionalProperties": {"type": "string"}},
                "duplicate_demo": {"type": "object"}
            }
        }}}
    ])
    .to_string()
}

fn element(name: &str, body: &str) -> String {
    format!("{NS}<{name}>{body}{NS}</{name}>")
}

fn invoke(name: &str, body: &str) -> String {
    format!("{NS}<invoke name=\"{name}\">{body}{NS}</invoke>")
}

fn tool_block(invokes: &[String]) -> String {
    format!("{NS}<tool_call>\n{}\n{NS}</tool_call>", invokes.join("\n"))
}

/// vLLM's `build_order_call` (`tests/tool_parsers/test_minimax_m3_tool_parser.py`).
fn order_call() -> String {
    tool_block(&[invoke(
        "create_order",
        &[
            element("user_id", "42"),
            element("urgent", "true"),
            element("note", "Please leave at front desk."),
            element(
                "shipping",
                &(element("city", "Singapore") + &element("zip", "018956")),
            ),
            element(
                "items",
                &(element("item", &(element("sku", "book-001") + &element("qty", "2")))
                    + &element("item", &(element("sku", "pen-007") + &element("qty", "5")))),
            ),
            element(
                "metadata",
                &(element("source", "mobile") + &element("campaign", "may-launch")),
            ),
            element(
                "duplicate_demo",
                &(element("tag", "a") + &element("tag", "b")),
            ),
        ]
        .concat(),
    )])
}

fn order_arguments() -> Value {
    json!({
        "user_id": 42,
        "urgent": true,
        "note": "Please leave at front desk.",
        "shipping": {"city": "Singapore", "zip": 18956},
        "items": [{"sku": "book-001", "qty": 2}, {"sku": "pen-007", "qty": 5}],
        "metadata": {"source": "mobile", "campaign": "may-launch"},
        "duplicate_demo": {"tag": ["a", "b"]}
    })
}

/// Splits model output into the pieces a host hands the parser: each marker id
/// on its own, and the text between markers cut into `chunk`-char pieces (0
/// leaves it whole).
fn pieces(output: &str, chunk: usize) -> Vec<Piece> {
    let markers = marker_ids(&shipped());
    let mut out = Vec::new();
    let mut text = String::new();
    let flush = |text: &mut String, out: &mut Vec<Piece>| {
        let chars: Vec<char> = text.chars().collect();
        let size = if chunk == 0 {
            chars.len().max(1)
        } else {
            chunk
        };
        for part in chars.chunks(size) {
            out.push(classify(&markers, 0, part.iter().collect()));
        }
        text.clear();
    };
    let mut rest = output;
    'outer: while !rest.is_empty() {
        for (spelling, id) in MARKERS {
            if let Some(after) = rest.strip_prefix(spelling) {
                flush(&mut text, &mut out);
                out.push(classify(&markers, id, String::new()));
                rest = after;
                continue 'outer;
            }
        }
        let ch = rest.chars().next().expect("non-empty");
        text.push(ch);
        rest = &rest[ch.len_utf8()..];
    }
    flush(&mut text, &mut out);
    out
}

/// The pieces with each namespace spelling replaced by the namespace's id as
/// a [`Piece::Special`], as a host whose vocabulary marks that token `special`
/// hands them over.
fn namespace_as_special(pieces: &[Piece]) -> Vec<Piece> {
    pieces
        .iter()
        .flat_map(|piece| match piece {
            Piece::Text { text } => {
                let mut split = Vec::new();
                for (i, part) in text.split(NS).enumerate() {
                    if i > 0 {
                        split.push(Piece::Special {
                            id: formatspec_wire::TokenId(NS_ID),
                        });
                    }
                    if !part.is_empty() {
                        split.push(Piece::Text {
                            text: part.to_string(),
                        });
                    }
                }
                split
            }
            other => vec![other.clone()],
        })
        .collect()
}

/// The shipped document with the namespace token marked `special`, as a
/// checkpoint whose vocabulary does so would describe it.
fn namespace_special_spec() -> FormatSpec {
    namespace_special(MINIMAX_M3)
}

fn namespace_special(document: &str) -> FormatSpec {
    let marked = document.replacen(
        "\"id\": 200058,\n        \"special\": false",
        "\"id\": 200058,\n        \"special\": true",
        1,
    );
    assert_ne!(marked, document, "the namespace is marked special");
    spec_from_json(&marked).expect("valid")
}

/// The MiniMax-M4 document, which reads a section opener without its
/// namespace.
fn m4() -> FormatSpec {
    spec_from_json(MINIMAX_M4).expect("the shipped MiniMax-M4 spec is valid")
}

/// The fixture tools, reasoning off: the turn most tests read.
fn turn() -> Turn {
    Turn {
        tools_json: tools(),
        ..Turn::default()
    }
}

/// A turn that starts inside the reasoning channel.
fn thinking() -> Turn {
    Turn {
        intent: ReasoningIntent::On,
        state: Some(InitialReasoningState::Active),
        ..turn()
    }
}

/// A turn whose model decides whether to reason.
fn adaptive() -> Turn {
    Turn {
        intent: ReasoningIntent::Adaptive,
        state: Some(InitialReasoningState::ModelDecides),
        ..turn()
    }
}

fn parse_as(output: &str, chunk: usize, turn: &Turn) -> Vec<Event> {
    turn.run(&shipped(), &pieces(output, chunk))
}

fn parse_m4_as(output: &str, chunk: usize, turn: &Turn) -> Vec<Event> {
    turn.run(&m4(), &pieces(output, chunk))
}

fn parse(output: &str, chunk: usize) -> Vec<Event> {
    parse_as(output, chunk, &turn())
}

#[derive(Debug, Default, PartialEq)]
struct Surfaced {
    content: String,
    reasoning: String,
    calls: Vec<(String, Value, bool)>,
}

/// What a host renders from the events: coalesced text, and each call's name,
/// parsed arguments and whether it closed partial.
fn surfaced(events: &[Event]) -> Surfaced {
    let folded = fold(events);
    Surfaced {
        content: folded.content,
        reasoning: folded.reasoning,
        calls: folded
            .calls
            .into_iter()
            .map(|call| {
                let args = serde_json::from_str(&call.arguments).unwrap_or_else(|e| {
                    panic!(
                        "call {} args {:?} are not JSON: {e}",
                        call.name, call.arguments
                    )
                });
                (call.name, args, call.partial)
            })
            .collect(),
    }
}

fn one_call(name: &str, args: Value) -> Vec<(String, Value, bool)> {
    vec![(name.to_string(), args, false)]
}

#[test]
fn a_single_invoke_recovers_name_and_typed_arguments() {
    // vLLM `minimax_m3_parse_complete_extracts_single_tool_call`.
    let output = tool_block(&[invoke(
        "get_weather",
        &(element("city", "Seattle") + &element("days", "5")),
    )]);
    assert_eq!(
        surfaced(&parse(&output, 0)),
        Surfaced {
            calls: one_call("get_weather", json!({"city": "Seattle", "days": 5})),
            ..Default::default()
        }
    );
}

#[test]
fn several_invokes_in_one_wrapper_are_separate_calls_in_order() {
    // vLLM `minimax_m3_parse_complete_extracts_multiple_invokes` and the Python
    // suite's `test_non_streaming_multiple_tool_calls`.
    let output = tool_block(&[
        invoke("get_weather", &element("city", "Seattle")),
        invoke("get_weather", &element("city", "NYC")),
        invoke("create_order", &element("user_id", "1")),
        invoke("create_order", &element("user_id", "2")),
    ]);
    let got = surfaced(&parse(&output, 0));
    assert_eq!(
        got.calls,
        [
            ("get_weather".to_string(), json!({"city": "Seattle"}), false),
            ("get_weather".to_string(), json!({"city": "NYC"}), false),
            ("create_order".to_string(), json!({"user_id": 1}), false),
            ("create_order".to_string(), json!({"user_id": 2}), false),
        ]
    );
    assert_eq!(got.content, "");
}

#[test]
fn nested_arguments_follow_the_schema_and_prose_before_the_block_is_content() {
    // The Python suite's `test_non_streaming_nested_tool_call`.
    let output = format!("I will create it.\n{}", order_call());
    assert_eq!(
        surfaced(&parse(&output, 0)),
        Surfaced {
            content: "I will create it.\n".to_string(),
            calls: one_call("create_order", order_arguments()),
            ..Default::default()
        }
    );
}

#[test]
fn a_parameter_spelled_as_json_decodes_to_its_json_value() {
    // vLLM `minimax_m3_parse_complete_converts_schema_types`.
    let output = tool_block(&[invoke(
        "convert",
        &[
            element("whole", "5.0"),
            element("flag", "true"),
            element("payload", r#"{"nested":true}"#),
            element("items", "[1,2]"),
            element("empty", "42"),
        ]
        .concat(),
    )]);
    assert_eq!(
        surfaced(&parse(&output, 0)).calls,
        one_call(
            "convert",
            json!({
                "whole": 5.0,
                "flag": true,
                "payload": {"nested": true},
                "items": [1, 2],
                "empty": "42"
            })
        )
    );
}

/// Every chunking of the stream surfaces the same calls, including cuts inside
/// the namespace prefix and inside `<invoke name="…">` (vLLM's
/// `…_handles_marker_split_across_chunks` and the Python suite's
/// `test_streaming_nested_tool_call`, which cut at bytes 5 and 17).
#[test]
fn streaming_splits_anywhere_surface_the_same_calls() {
    let output = format!("I will create it.\n{}", order_call());
    let whole = surfaced(&parse(&output, 0));
    for chunk in 1..=(NS.len() + 3) {
        assert_eq!(surfaced(&parse(&output, chunk)), whole, "chunk {chunk}");
    }
    let two = tool_block(&[
        invoke("get_weather", &element("city", "Seattle")),
        invoke("get_weather", &element("city", "NYC")),
    ]);
    let whole = surfaced(&parse(&two, 0));
    assert_eq!(whole.calls.len(), 2);
    for chunk in [1, 3, 7] {
        assert_eq!(surfaced(&parse(&two, chunk)), whole, "chunk {chunk}");
    }
}

/// The MiniMax Provider Verifier's open-object case (14_11): `body` is a bare
/// `{"type": "object"}`, so nothing declares its members, and each reads as
/// the JSON its text spells, as MAX Serve reads it. The open object leaves in
/// one delta once it closes, so however the stream is cut no value is sent
/// and then revised (`<n>1` could still have become `12`).
#[test]
fn an_open_objects_members_read_as_the_json_they_spell_however_the_stream_is_cut() {
    let turn = Turn {
        tools_json: json!([{"type": "function", "function": {"name": "submit", "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "body": {"type": "object"}},
            "required": ["body"]
        }}}])
        .to_string(),
        ..Turn::default()
    };
    let body = [
        element("flag", "true"),
        element(
            "values",
            &(element("item", "1") + &element("item", "2.5") + &element("item", "x")),
        ),
        element("note", "null"),
        element("year", "2024"),
        element("label", "draft 2"),
    ]
    .concat();
    let output = tool_block(&[invoke(
        "submit",
        &(element("title", "2024") + &element("body", &body)),
    )]);
    let expected = one_call(
        "submit",
        json!({
            "title": "2024",
            "body": {
                "flag": true,
                "values": [1, 2.5, "x"],
                "note": null,
                "year": 2024,
                "label": "draft 2"
            }
        }),
    );
    // Planned under the default tool-call policy, and with the tool held
    // strict.
    let spec = shipped();
    for policy in [
        ConstraintPolicy::ForceStrictTrueAndBestEffort,
        ConstraintPolicy::DefaultStrictFalseAndBestEffort,
    ] {
        let seed = turn
            .plan_with(&spec, &PlanOptions::strict().with_tool_call_policy(policy))
            .seed;
        for chunk in 0..=(NS.len() + 3) {
            let events = read(&spec, &seed, &pieces(&output, chunk));
            let body_deltas = events
                .iter()
                .filter(|event| {
                    matches!(event, Event::ToolCallArgsDelta { text, .. } if text.contains("flag"))
                })
                .count();
            assert_eq!(body_deltas, 1, "{policy:?}, chunk {chunk}: {events:?}");
            assert_eq!(
                surfaced(&events).calls,
                expected,
                "{policy:?}, chunk {chunk}"
            );
        }
    }
}

/// A file-writing tool: two strings that stream, and members that cannot.
fn writer_turn() -> Turn {
    Turn {
        tools_json: json!([{"type": "function", "function": {"name": "write_file", "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "mode": {"type": "integer"},
                "meta": {"type": "object", "properties": {"owner": {"type": "string"}}},
                "tags": {"type": "array", "items": {"type": "string"}}
            }
        }}}])
        .to_string(),
        ..Turn::default()
    }
}

/// Text that JSON escapes, spread over many pieces.
fn long_text(len: usize) -> String {
    "line \"quoted\" \\ tab\t naïve 中文 </not-a-tag>\n"
        .chars()
        .cycle()
        .take(len)
        .collect()
}

/// The writer turn's seed, planned as msn's `--tool-call-policy` plans it (a
/// tool not marked strict reads leniently) and with the tool held strict
/// (judged).
fn writer_seeds() -> Vec<(&'static str, formatspec::ParserSeed)> {
    let spec = shipped();
    [
        ("judged", ConstraintPolicy::ForceStrictTrueAndBestEffort),
        ("lenient", ConstraintPolicy::DefaultStrictFalseAndBestEffort),
    ]
    .into_iter()
    .map(|(label, policy)| {
        let options = PlanOptions::strict().with_tool_call_policy(policy);
        (label, writer_turn().plan_with(&spec, &options).seed)
    })
    .collect()
}

fn args_deltas(events: &[Event]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCallArgsDelta { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

/// A string argument streams as it is generated, in pieces the size of what
/// arrived, rather than leaving whole when the invoke closes (the MiniMax
/// Provider Verifier's tool-call packet cases, 01_03 to 01_08).
#[test]
fn a_string_argument_streams_before_its_invoke_closes() {
    let content = long_text(4_000);
    let body = element("path", "notes/a.md") + &element("content", &content);
    let output = tool_block(&[invoke("write_file", &body)]);
    let expected = one_call(
        "write_file",
        json!({"path": "notes/a.md", "content": content}),
    );
    let spec = shipped();
    for (label, seed) in writer_seeds() {
        for chunk in [1, 3, 7, 64] {
            let events = read(&spec, &seed, &pieces(&output, chunk));
            assert_eq!(surfaced(&events).calls, expected, "{label}, chunk {chunk}");
            let deltas = args_deltas(&events);
            assert!(
                deltas.len() > 4_000 / 64,
                "{label}, chunk {chunk}: {} deltas",
                deltas.len()
            );
            // A delta carries what one piece added, escaped, plus at most a key.
            let longest = deltas.iter().map(|delta| delta.len()).max().unwrap_or(0);
            assert!(
                longest <= 2 * chunk + 32,
                "{label}, chunk {chunk}: a {longest}-byte delta"
            );
        }

        // Before the invoke closes, what streamed is already most of the call.
        let open = format!(
            "{NS}<tool_call>\n{NS}<invoke name=\"write_file\">{body}",
            body = element("path", "notes/a.md") + &format!("{NS}<content>{content}")
        );
        let mut parser = parser_for(&spec, &seed).expect("the section batch has a walker");
        let mut sent = String::new();
        for piece in pieces(&open, 7) {
            for event in parser.push(&piece) {
                if let Event::ToolCallArgsDelta { text, .. } = event {
                    sent.push_str(&text);
                }
            }
        }
        let escaped = serde_json::to_string(&content).unwrap();
        assert_eq!(
            sent,
            format!(
                r#"{{"path":"notes/a.md","content":{}"#,
                &escaped[..escaped.len() - 1]
            ),
            "{label}"
        );
    }
}

/// However a body is cut into pieces, the deltas it streams join into exactly
/// the arguments the whole body decodes to: nothing sent is ever revised.
#[test]
fn streamed_arguments_join_into_what_the_whole_body_decodes_to() {
    let text = long_text(300);
    let bodies = [
        // Typed members around a long string.
        element("mode", "644") + &element("content", &text) + &element("path", "a"),
        // An object goes out whole at its close; an array holds the rest.
        element("meta", &element("owner", "me"))
            + &element("content", &text)
            + &element("tags", &(element("item", "x") + &element("item", "y")))
            + &element("path", "b"),
        // A judged call keeps a repeated key's first value.
        element("content", "first") + &element("content", "second") + &element("path", "c"),
        // Text between members ends the body.
        element("path", "d") + "stray" + &element("content", &text),
        // A bare namespace inside a value ends it.
        element("content", &format!("before{NS}after")) + &element("path", "e"),
        // An undeclared member reads untyped, so it waits.
        element("content", &text) + &element("extra", "12") + &element("path", "f"),
        String::new(),
    ];
    let spec = shipped();
    for (label, seed) in writer_seeds() {
        for (at, body) in bodies.iter().enumerate() {
            // A lenient call reads a repeated key as an array of every repeat,
            // which the stream cannot predict; see the next test.
            if label == "lenient" && at == 2 {
                continue;
            }
            let complete = tool_block(&[invoke("write_file", body)]);
            // A stream cut inside its last value, as a generation hitting its
            // limit.
            let cut = format!("{NS}<tool_call>\n{NS}<invoke name=\"write_file\">{body}")
                .trim_end_matches(&format!("{NS}</path>"))
                .to_string();
            for output in [complete, cut] {
                let whole = surfaced(&read(&spec, &seed, &pieces(&output, 0)));
                for chunk in 1..=9 {
                    assert_eq!(
                        surfaced(&read(&spec, &seed, &pieces(&output, chunk))),
                        whole,
                        "{label}, chunk {chunk}: {output:?}"
                    );
                }
            }
        }
    }
}

/// A lenient call reads a repeated key as an array, but its first value
/// already streamed: the call keeps that value and every other member, and
/// closes partial.
#[test]
fn a_lenient_calls_repeated_key_keeps_what_streamed_and_closes_partial() {
    let body = element("content", "first") + &element("content", "second") + &element("path", "c");
    let output = tool_block(&[invoke("write_file", &body)]);
    let spec = shipped();
    let (_, seed) = writer_seeds().pop().expect("the lenient seed");
    assert_eq!(
        surfaced(&read(&spec, &seed, &pieces(&output, 0))).calls,
        one_call(
            "write_file",
            json!({"content": ["first", "second"], "path": "c"})
        ),
        "read whole, the body is the decoder's"
    );
    assert_eq!(
        surfaced(&read(&spec, &seed, &pieces(&output, 1))).calls,
        [(
            "write_file".to_string(),
            json!({"content": "first", "path": "c"}),
            true
        )]
    );
}

/// A child tag inside a string member is a body the stream could not
/// predict: the call keeps the text that streamed, still JSON, and closes
/// partial.
#[test]
fn a_child_tag_inside_a_streaming_string_closes_the_call_partial() {
    let body = element("content", &format!("text{}", element("b", "bold"))) + &element("path", "g");
    let output = tool_block(&[invoke("write_file", &body)]);
    let spec = shipped();
    for (label, seed) in writer_seeds() {
        assert_eq!(
            surfaced(&read(&spec, &seed, &pieces(&output, 1))).calls,
            [(
                "write_file".to_string(),
                json!({"content": "text", "path": "g"}),
                true
            )],
            "{label}"
        );
    }
}

/// A call is announced as soon as its head completes, before its arguments.
#[test]
fn the_name_streams_before_the_arguments_close() {
    let head = format!("{NS}<tool_call>\n{NS}<invoke name=\"get_weather\">{NS}<city>Sea");
    let events = parse(&head, 0);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::ToolCallName { name, .. } if name == "get_weather")),
        "{events:?}"
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::ToolCallEnd { partial: true, .. })),
        "a stream cut inside the invoke closes it partial: {events:?}"
    );
    // vLLM keeps only what the body read: here, the truncated string.
    assert_eq!(
        surfaced(&events).calls,
        [("get_weather".to_string(), json!({"city": "Sea"}), true)]
    );
}

#[test]
fn a_reply_without_a_call_is_all_content() {
    // vLLM `…_without_tool_call_keeps_content` / `…_emits_text_incrementally`.
    for chunk in [0, 1, 4] {
        assert_eq!(
            surfaced(&parse("Hello, world!", chunk)).content,
            "Hello, world!"
        );
    }
}

#[test]
fn text_after_the_block_is_not_content() {
    // vLLM `…_ignores_text_after_tool_block`.
    let output = format!(
        "{} ignored",
        tool_block(&[invoke("get_weather", &element("city", "Seattle"))])
    );
    let got = surfaced(&parse(&output, 5));
    assert_eq!(got.content, "");
    assert_eq!(got.calls.len(), 1);
}

#[test]
fn a_bare_block_open_with_nothing_after_it_surfaces_nothing() {
    // vLLM `…_finish_recovers_after_bare_tool_block_start`.
    assert_eq!(
        surfaced(&parse(&format!("{NS}<tool_call>"), 0)),
        Surfaced::default()
    );
}

#[test]
fn the_turn_terminator_after_the_block_is_dropped() {
    let output = format!(
        "{}[e~[",
        tool_block(&[invoke("get_weather", &element("city", "SF"))])
    );
    assert_eq!(
        surfaced(&parse(&output, 0)),
        Surfaced {
            calls: one_call("get_weather", json!({"city": "SF"})),
            ..Default::default()
        }
    );
}

/// `thinking_mode=enabled` prefills `<mm:think>`, so generation opens inside
/// the channel and its close is the first marker the model writes.
#[test]
fn enabled_reasoning_then_content_then_a_call() {
    let output = format!(
        "The user wants weather.</mm:think>Let me check.{}",
        tool_block(&[invoke("get_weather", &element("city", "SF"))])
    );
    for chunk in [0, 2, 9] {
        assert_eq!(
            surfaced(&parse_as(&output, chunk, &thinking())),
            Surfaced {
                content: "Let me check.".to_string(),
                reasoning: "The user wants weather.".to_string(),
                calls: one_call("get_weather", json!({"city": "SF"})),
            },
            "chunk {chunk}"
        );
    }
}

/// Adaptive leaves the choice to the model: an opened block is reasoning, and
/// a reply that skips thinking still writes the bare closer its history taught
/// it, which is dropped (vLLM `test_streaming_drops_leading_end_tag`).
#[test]
fn adaptive_reasoning_either_way() {
    let call = tool_block(&[invoke("get_weather", &element("city", "SF"))]);
    let thought = surfaced(&parse_as(
        &format!("<mm:think>plan</mm:think>{call}"),
        0,
        &adaptive(),
    ));
    assert_eq!(thought.reasoning, "plan");
    assert_eq!(thought.content, "");
    assert_eq!(
        thought.calls,
        one_call("get_weather", json!({"city": "SF"}))
    );

    let direct = surfaced(&parse_as("</mm:think>answer", 0, &adaptive()));
    assert_eq!(
        direct,
        Surfaced {
            content: "answer".to_string(),
            ..Default::default()
        }
    );
}

#[test]
fn a_disabled_turn_is_content_and_calls_only() {
    let output = format!(
        "Checking.{}",
        tool_block(&[invoke("get_weather", &element("city", "SF"))])
    );
    assert_eq!(
        surfaced(&parse(&output, 3)),
        Surfaced {
            content: "Checking.".to_string(),
            calls: one_call("get_weather", json!({"city": "SF"})),
            ..Default::default()
        }
    );
}

/// A value may spell a section marker, and a tokenizer with a single token for
/// it uses that token; inside an invoke it is text.
#[test]
fn a_section_marker_inside_a_value_is_text() {
    let output = tool_block(&[invoke(
        "create_order",
        &element("note", "wrap it in <tool_call></tool_call> tags"),
    )]);
    assert_eq!(
        surfaced(&parse(&output, 0)).calls,
        one_call(
            "create_order",
            json!({"note": "wrap it in <tool_call></tool_call> tags"})
        )
    );
}

/// No value contains the namespace, so a section close right after one is
/// structural even when the invoke never closed.
#[test]
fn a_section_close_ends_an_invoke_that_never_closed() {
    let output = format!(
        "{NS}<tool_call>\n{NS}<invoke name=\"get_weather\">{}{NS}</tool_call>",
        element("city", "SF")
    );
    assert_eq!(
        surfaced(&parse(&output, 0)).calls,
        [("get_weather".to_string(), json!({"city": "SF"}), true)]
    );
}

/// A host that classifies the namespace id as a marker hands it over as a
/// special; the walker reads it as the same spelling.
#[test]
fn the_namespace_as_a_special_parses_like_its_spelling() {
    let spec = shipped();
    let planned = turn().plan(&spec);
    let as_text = pieces(
        &tool_block(&[invoke("get_weather", &element("days", "3"))]),
        0,
    );
    let as_special = namespace_as_special(&as_text);
    let parse = |pieces: &[Piece]| surfaced(&read(&spec, &planned.seed, pieces));
    assert_eq!(parse(&as_special), parse(&as_text));
    assert_eq!(
        parse(&as_special).calls,
        one_call("get_weather", json!({"days": 3}))
    );
}

/// A dropped parameter close cannot swallow the calls after it: the invoke's
/// own close, which no open tag names, ends it partial with what it read
/// (dropped_parameter_close in the M3 parse oracle).
#[test]
fn a_dropped_parameter_close_ends_only_its_own_invoke() {
    let output = tool_block(&[
        format!("{NS}<invoke name=\"get_weather\">{NS}<city>Paris{NS}</invoke>"),
        invoke(
            "get_weather",
            &(element("city", "Rome") + &element("days", "3")),
        ),
    ]);
    let expected = [
        ("get_weather".to_string(), json!({"city": "Paris"}), true),
        (
            "get_weather".to_string(),
            json!({"city": "Rome", "days": 3}),
            false,
        ),
    ];
    for chunk in [0, 1, 3, 7] {
        assert_eq!(
            surfaced(&parse(&output, chunk)).calls,
            expected,
            "chunk {chunk}"
        );
    }
}

/// A new invoke head ends an invoke whose close was dropped, and the head
/// starts the next call rather than being read as a parameter.
#[test]
fn the_next_invoke_head_ends_an_invoke_that_never_closed() {
    let output = tool_block(&[
        format!(
            "{NS}<invoke name=\"get_weather\">{}",
            element("city", "Paris")
        ),
        invoke("get_weather", &element("city", "Rome")),
    ]);
    let expected = [
        ("get_weather".to_string(), json!({"city": "Paris"}), true),
        ("get_weather".to_string(), json!({"city": "Rome"}), false),
    ];
    for chunk in [0, 1, 4] {
        assert_eq!(
            surfaced(&parse(&output, chunk)).calls,
            expected,
            "chunk {chunk}"
        );
    }
}

/// A parameter named like the invoke's own tag nests by name, so its close
/// pops it rather than ending the call.
#[test]
fn a_parameter_named_invoke_does_not_end_the_call() {
    let output = tool_block(&[invoke(
        "create_order",
        &(element("metadata", &element("invoke", "x")) + &element("note", "after")),
    )]);
    for chunk in [0, 2] {
        assert_eq!(
            surfaced(&parse(&output, chunk)).calls,
            one_call(
                "create_order",
                json!({"metadata": {"invoke": "x"}, "note": "after"})
            ),
            "chunk {chunk}"
        );
    }
}

/// Call indices run on across a second section in the same turn; text
/// between invokes is no call and does not end the section.
#[test]
fn a_second_section_and_text_between_invokes_keep_every_call() {
    let first = format!(
        "{NS}<tool_call>\n{}\nnot a call\n{}\n{NS}</tool_call>",
        invoke("get_weather", &element("city", "Paris")),
        invoke("get_weather", &element("city", "Rome")),
    );
    let second = tool_block(&[invoke("create_order", &element("user_id", "7"))]);
    let output = format!("{first}\n{second}");
    for chunk in [0, 1, 5] {
        let events = parse(&output, chunk);
        let starts: Vec<u32> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallStart { index } => Some(index.0),
                _ => None,
            })
            .collect();
        assert_eq!(starts, [0, 1, 2], "chunk {chunk}");
        assert_eq!(
            surfaced(&events).calls,
            [
                ("get_weather".to_string(), json!({"city": "Paris"}), false),
                ("get_weather".to_string(), json!({"city": "Rome"}), false),
                ("create_order".to_string(), json!({"user_id": 7}), false),
            ],
            "chunk {chunk}"
        );
    }
}

/// Multi-byte text survives every cut the host can make, which falls between
/// characters: content, reasoning and a value all read the same as whole.
#[test]
fn multi_byte_text_reads_the_same_however_it_is_cut() {
    let output = format!(
        "Ünïcödé 👋🏽 思考</mm:think>Grüße 東京.{}",
        tool_block(&[invoke("create_order", &element("note", "Zürich → 東京 🚄"))])
    );
    let whole = surfaced(&parse_as(&output, 0, &thinking()));
    assert_eq!(whole.reasoning, "Ünïcödé 👋🏽 思考");
    assert_eq!(whole.content, "Grüße 東京.");
    assert_eq!(
        whole.calls,
        one_call("create_order", json!({"note": "Zürich → 東京 🚄"}))
    );
    for chunk in 1..=4 {
        assert_eq!(
            surfaced(&parse_as(&output, chunk, &thinking())),
            whole,
            "chunk {chunk}"
        );
    }
}

/// A member tag names its key verbatim, so a key outside the identifier
/// charset (CJK, a space, a parenthesis, a degree sign) reads back unchanged,
/// at the top level and nested, however the stream is cut (AGENT-921).
#[test]
fn a_non_ascii_member_key_reads_back_unchanged_however_it_is_cut() {
    let turn = Turn {
        tools_json: json!([{"type": "function", "function": {"name": "record",
            "parameters": {"type": "object"}}}])
        .to_string(),
        ..Turn::default()
    };
    let body = [
        element("備考", "締切は金曜"),
        element("Offset (°C)", "-2.5"),
        element("メール通知", "true"),
        element("設定", &(element("値", "42") + &element("温度 (°C)", "x"))),
    ]
    .concat();
    let output = tool_block(&[invoke("record", &body)]);
    let expected = one_call(
        "record",
        json!({
            "備考": "締切は金曜",
            "Offset (°C)": -2.5,
            "メール通知": true,
            "設定": {"値": 42, "温度 (°C)": "x"}
        }),
    );
    for chunk in 0..=4 {
        assert_eq!(
            surfaced(&parse_as(&output, chunk, &turn)).calls,
            expected,
            "chunk {chunk}"
        );
    }
}

/// The head's name is attribute-escaped, so an escaped `">` inside it does
/// not end the head, and the name reads back unescaped.
#[test]
fn an_escaped_quote_or_ampersand_in_a_name_reads_back() {
    let output = format!(
        "{NS}<tool_call>\n{NS}<invoke name=\"a&quot;&gt;b&amp;c\">{}{NS}</invoke>\n{NS}</tool_call>",
        element("city", "SF")
    );
    for chunk in [0, 1, 6] {
        assert_eq!(
            surfaced(&parse(&output, chunk)).calls,
            one_call("a\">b&c", json!({"city": "SF"})),
            "chunk {chunk}"
        );
    }
}

/// A head that runs past the bound without closing names no call, whether it
/// arrives whole or in pieces, and the invoke after it still reads.
#[test]
fn an_over_long_head_is_no_call_however_it_arrives() {
    let long = "x".repeat(600);
    let output = tool_block(&[
        invoke(&long, &element("city", "Paris")),
        invoke("get_weather", &element("city", "Rome")),
    ]);
    for chunk in [0, 1, 50] {
        assert_eq!(
            surfaced(&parse(&output, chunk)).calls,
            one_call("get_weather", json!({"city": "Rome"})),
            "chunk {chunk}"
        );
    }
}

/// A forced call with reasoning on: the channel closes first, then the call.
#[test]
fn a_forced_call_after_reasoning_parses() {
    let output = format!(
        "Need the weather.</mm:think>{}",
        tool_block(&[invoke("get_weather", &element("city", "SF"))])
    );
    for choice in [
        ToolChoice::Required,
        ToolChoice::Named("get_weather".into()),
    ] {
        for chunk in [0, 3] {
            assert_eq!(
                surfaced(&parse_as(
                    &output,
                    chunk,
                    &Turn {
                        tool_choice: choice.clone(),
                        ..thinking()
                    },
                )),
                Surfaced {
                    reasoning: "Need the weather.".to_string(),
                    calls: one_call("get_weather", json!({"city": "SF"})),
                    ..Default::default()
                },
                "{choice:?} chunk {chunk}"
            );
        }
    }
}

/// A section close with no section open is the text it spells: M3 marks the
/// token `special: false`, so a client of vLLM or SGLang sees it too.
#[test]
fn a_stray_section_close_in_content_is_text() {
    let output = format!(
        "Close with </tool_call>.{}",
        tool_block(&[invoke("get_weather", &element("city", "SF"))])
    );
    for chunk in [0, 3] {
        assert_eq!(
            surfaced(&parse(&output, chunk)),
            Surfaced {
                content: "Close with </tool_call>.".to_string(),
                calls: one_call("get_weather", json!({"city": "SF"})),
                ..Default::default()
            },
            "chunk {chunk}"
        );
    }
}

/// Without tools a call still reads, and its values read untyped, as an
/// undeclared tool's do: each the JSON its text spells, as MAX Serve reads
/// them, or else the text (no_tools_block_is_content in the M3 parse oracle).
#[test]
fn without_tools_a_call_reads_untyped() {
    let block = tool_block(&[invoke(
        "get_weather",
        &(element("city", "SF") + &element("days", "5")),
    )]);
    for chunk in [0, 4] {
        assert_eq!(
            surfaced(&parse_as(&block, chunk, &Turn::default())),
            Surfaced {
                calls: one_call("get_weather", json!({"city": "SF", "days": 5})),
                ..Default::default()
            },
            "chunk {chunk}"
        );
    }
}

/// Under `tool_choice: "none"` nothing is a call, and M3's `special: false`
/// markers are the text they spell. Inside the channel they are reasoning
/// text.
#[test]
fn under_tool_choice_none_the_markers_are_text_where_they_land() {
    let none = Turn {
        tool_choice: ToolChoice::None,
        ..Turn::default()
    };
    let block = tool_block(&[invoke("get_weather", &element("city", "SF"))]);
    for chunk in [0, 4] {
        let content = surfaced(&parse_as(&block, chunk, &none));
        assert_eq!(content.content, block, "chunk {chunk}");
        let reasoning = surfaced(&parse_as(
            &format!("Writing {block}.</mm:think>Done."),
            chunk,
            &Turn {
                intent: ReasoningIntent::On,
                state: Some(InitialReasoningState::Active),
                ..none.clone()
            },
        ));
        assert_eq!(
            reasoning,
            Surfaced {
                reasoning: format!("Writing {block}."),
                content: "Done.".to_string(),
                ..Default::default()
            },
            "chunk {chunk}"
        );
    }
}

/// Only the close a turn leads with closes a block the template taught; a
/// later one is the answer's text (mid_content_close in the M3 parse oracle).
#[test]
fn a_reasoning_close_inside_the_answer_is_text() {
    for (output, expected) in [
        (
            "<mm:think>R</mm:think>Use </mm:think> to close.",
            Surfaced {
                reasoning: "R".to_string(),
                content: "Use </mm:think> to close.".to_string(),
                ..Default::default()
            },
        ),
        (
            "</mm:think>Use </mm:think> to close.",
            Surfaced {
                content: "Use </mm:think> to close.".to_string(),
                ..Default::default()
            },
        ),
    ] {
        for chunk in [0, 2] {
            assert_eq!(
                surfaced(&parse_as(output, chunk, &adaptive())),
                expected,
                "{output} chunk {chunk}"
            );
        }
    }
}

/// What the namespace does inside the channel reads the same however the host
/// delivers it: as its spelling, as an id its vocabulary does not mark
/// `special`, and as the id of a vocabulary that does.
///
/// A call the model opens from inside the channel takes its namespace with it
/// (call_opens_inside_reasoning in the M3 parse oracle); a namespace that
/// leads nothing stays reasoning text. Reasoning that quotes the namespace
/// right before the section opener is the call's opening: the two ids in a row
/// are what a call starts with, so no reading can tell the quote from the
/// call. The channel ends there with what came before it, and the section that
/// opens holds no invoke, so the rest of it, through the stray close, is
/// dropped as text between invokes.
#[test]
fn the_namespace_inside_reasoning_reads_the_same_in_every_delivery() {
    let call = tool_block(&[invoke("get_weather", &element("city", "Paris"))]);
    let cases = [
        (
            format!("R{call}"),
            Surfaced {
                reasoning: "R".to_string(),
                calls: one_call("get_weather", json!({"city": "Paris"})),
                ..Default::default()
            },
        ),
        (
            format!("R {NS} and ]<]mini</mm:think>Done."),
            Surfaced {
                reasoning: format!("R {NS} and ]<]mini"),
                content: "Done.".to_string(),
                ..Default::default()
            },
        ),
        (
            format!("R {NS}<tool_call> quoted</mm:think>Done."),
            Surfaced {
                reasoning: "R ".to_string(),
                ..Default::default()
            },
        ),
    ];
    for (output, expected) in cases {
        for chunk in [0, 1, 5] {
            let text = pieces(&output, chunk);
            for (spec, fed, delivery) in [
                (shipped(), text.clone(), "text"),
                (shipped(), namespace_as_special(&text), "id, not special"),
                (
                    namespace_special_spec(),
                    namespace_as_special(&text),
                    "id, special",
                ),
            ] {
                assert_eq!(
                    surfaced(&thinking().run(&spec, &fed)),
                    expected,
                    "{output} chunk {chunk}, namespace as {delivery}"
                );
            }
        }
    }
}

/// A section that ends while an invoke's head is still being read has
/// announced no call, so it surfaces none.
#[test]
fn a_section_end_inside_an_invoke_head_surfaces_no_call() {
    for chunk in [0, 3] {
        let output = format!("{NS}<tool_call>\n{NS}<invoke name=\"get_wea{NS}</tool_call>");
        assert_eq!(
            surfaced(&parse(&output, chunk)),
            Surfaced::default(),
            "chunk {chunk}"
        );
    }
}

/// A missing `required` member at any depth surfaces the call with what it
/// read and marks it partial: the grammar enforces `required`, so only an
/// unconstrained or cut-off generation can lack one, and a host that acts on
/// the arguments learns they do not meet the schema.
#[test]
fn a_missing_nested_required_member_surfaces_the_call_partial() {
    let tools = json!([{"type": "function", "function": {"name": "ship", "parameters": {
        "type": "object",
        "properties": {"to": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "zip": {"type": "integer"}},
            "required": ["city"]
        }},
        "required": ["to"]
    }}}])
    .to_string();
    let read = |to: &str| {
        let turn = Turn {
            tools_json: tools.clone(),
            ..Turn::default()
        };
        surfaced(&parse_as(
            &tool_block(&[invoke("ship", &element("to", to))]),
            0,
            &turn,
        ))
        .calls
    };
    assert_eq!(
        read(&element("zip", "94105")),
        [("ship".to_string(), json!({"to": {"zip": 94105}}), true)]
    );
    assert_eq!(
        read(&element("city", "SF")),
        one_call("ship", json!({"to": {"city": "SF"}}))
    );
}

/// A section marker with no namespace in front opens no section by itself:
/// inside the channel it is reasoning text, and in content it is the text it
/// spells unless a namespaced invoke head follows it, as vLLM reads both (its
/// tool parser starts at the namespace).
#[test]
fn a_section_marker_without_its_namespace_is_text() {
    for chunk in [0, 3] {
        for (output, reasoning, content) in [
            (
                "I'd write </tool_call> here.</mm:think>Answer",
                "I'd write </tool_call> here.",
                "Answer",
            ),
            (
                "mention <tool_call> then more</mm:think>Answer",
                "mention <tool_call> then more",
                "Answer",
            ),
        ] {
            assert_eq!(
                surfaced(&parse_as(output, chunk, &thinking())),
                Surfaced {
                    reasoning: reasoning.to_string(),
                    content: content.to_string(),
                    ..Default::default()
                },
                "{output} chunk {chunk}"
            );
        }
        assert_eq!(
            surfaced(&parse("Use <tool_call> tags.", chunk)),
            Surfaced {
                content: "Use <tool_call> tags.".to_string(),
                ..Default::default()
            },
            "chunk {chunk}"
        );
    }
}

/// M4 can drop the namespace from the section's opener alone. A namespaced
/// invoke head right after the bare opener shows the section is open, so the
/// call reads, with or without declared tools.
#[test]
fn a_bare_section_opener_before_a_namespaced_invoke_opens_the_section() {
    let weather = invoke("get_weather", &element("city", "SF"));
    let declared = format!("Checking.<tool_call>\n{weather}\n{NS}</tool_call>");
    // The shape a no-tools turn writes when the history names the tool.
    let undeclared = format!(
        "<tool_call>\n{}\n{NS}</tool_call>",
        invoke("list_skills", "")
    );
    for chunk in [0, 1, 3] {
        assert_eq!(
            surfaced(&parse_m4_as(&declared, chunk, &turn())),
            Surfaced {
                content: "Checking.".to_string(),
                calls: one_call("get_weather", json!({"city": "SF"})),
                ..Default::default()
            },
            "declared, chunk {chunk}"
        );
        assert_eq!(
            surfaced(&parse_m4_as(&undeclared, chunk, &Turn::default())),
            Surfaced {
                calls: one_call("list_skills", json!({})),
                ..Default::default()
            },
            "undeclared, chunk {chunk}"
        );
        // The same, with the namespace delivered as its own special id.
        assert_eq!(
            surfaced(&Turn::default().run(
                &namespace_special(MINIMAX_M4),
                &namespace_as_special(&pieces(&undeclared, chunk)),
            )),
            Surfaced {
                calls: one_call("list_skills", json!({})),
                ..Default::default()
            },
            "undeclared, special namespace, chunk {chunk}"
        );
    }
}

/// M3's document does not read a bare opener, so the section it would open
/// stays the text it spells, with or without declared tools.
#[test]
fn m3_reads_a_bare_section_opener_as_text() {
    let output = format!(
        "<tool_call>\n{}\n{NS}</tool_call>",
        invoke("get_weather", &element("city", "SF"))
    );
    for (name, case) in [("no tools", Turn::default()), ("tools", turn())] {
        for chunk in [0, 1, 3] {
            assert_eq!(
                surfaced(&parse_as(&output, chunk, &case)),
                Surfaced {
                    content: output.clone(),
                    ..Default::default()
                },
                "{name} chunk {chunk}"
            );
        }
    }
}

/// Each shipped MiniMax document under a no-tools and a tools turn.
fn both_specs() -> Vec<(String, Turn, FormatSpec)> {
    let mut out = Vec::new();
    for (doc, spec) in [("m3", shipped()), ("m4", m4())] {
        for (name, case) in [("no tools", Turn::default()), ("tools", turn())] {
            out.push((format!("{doc} {name}"), case, spec.clone()));
        }
    }
    out
}

/// A bare opener that no namespaced invoke head follows is the text it
/// spells, together with what follows it: JSON in the opener, a turn that
/// ends behind it, a later marker, or too much whitespace before the head.
/// After a call, the released text takes the same path as other text that
/// follows a call, so only the call surfaces. M3 reads each the same way.
#[test]
fn a_bare_section_opener_without_a_namespaced_head_is_text() {
    let weather = invoke("get_weather", &element("city", "SF"));
    let call = tool_block(std::slice::from_ref(&weather));
    let far = format!("<tool_call>{}{weather}", " ".repeat(9));
    for (name, case, spec) in both_specs() {
        for chunk in [0, 1, 3] {
            for output in [
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}\n</tool_call>",
                "Wrap it in <tool_call>",
                "<tool_call></tool_call> is the pair.",
                "<tool_call>\n<invoke name=\"get_weather\"></invoke>",
                far.as_str(),
            ] {
                assert_eq!(
                    surfaced(&case.run(&spec, &pieces(output, chunk))),
                    Surfaced {
                        content: output.to_string(),
                        ..Default::default()
                    },
                    "{output:?} {name} chunk {chunk}"
                );
                assert_eq!(
                    surfaced(&case.run(&spec, &pieces(&format!("{call}\n{output}"), chunk))),
                    Surfaced {
                        calls: one_call("get_weather", json!({"city": "SF"})),
                        ..Default::default()
                    },
                    "after a call, {output:?} {name} chunk {chunk}"
                );
            }
        }
    }
}

/// A marker right after a bare opener releases it as text, and the marker
/// then reads as it would anywhere else in content, as M3 reads it.
#[test]
fn a_marker_after_a_bare_section_opener_releases_it() {
    let call = tool_block(&[invoke("get_weather", &element("city", "SF"))]);
    for (name, case, spec) in both_specs() {
        for chunk in [0, 1, 3] {
            assert_eq!(
                surfaced(&case.run(&spec, &pieces(&format!("<tool_call>\n{call}"), chunk))),
                Surfaced {
                    content: "<tool_call>\n".to_string(),
                    calls: one_call("get_weather", json!({"city": "SF"})),
                    ..Default::default()
                },
                "namespaced opener, {name} chunk {chunk}"
            );
            for output in ["<tool_call></mm:think>after", "<tool_call>[e~["] {
                let content = output.strip_suffix("[e~[").unwrap_or(output);
                assert_eq!(
                    surfaced(&case.run(&spec, &pieces(output, chunk))),
                    Surfaced {
                        content: content.to_string(),
                        ..Default::default()
                    },
                    "{output:?} {name} chunk {chunk}"
                );
            }
        }
    }
}

/// Whitespace before the leading close does not start the answer, so the
/// close is still the template's stray one; the whitespace stays content.
#[test]
fn whitespace_before_the_leading_close_leaves_it_droppable() {
    let close = shipped()
        .reasoning()
        .expect("M3 reasons")
        .close
        .spelling()
        .to_string();
    for turn in [adaptive(), turn()] {
        for chunk in [0, 1] {
            assert_eq!(
                surfaced(&parse_as(&format!("\n{close}4"), chunk, &turn)).content,
                "\n4",
                "{:?} chunk {chunk}",
                turn.intent
            );
        }
    }
}

/// Only the first of several leading closes is the template's stray one.
#[test]
fn only_one_leading_reasoning_close_is_dropped() {
    for turn in [adaptive(), turn()] {
        assert_eq!(
            surfaced(&parse_as("</mm:think></mm:think>4", 0, &turn)).content,
            "</mm:think>4",
            "{:?}",
            turn.intent
        );
    }
}

/// Malformed tags cannot hold a body open: a tag whose name spells the
/// namespace, one whose `>` never comes, and nesting past what is tracked
/// all leave the invoke's own close, and the next invoke, readable.
#[test]
fn malformed_tags_leave_the_invoke_close_readable() {
    let deep = format!("{NS}<a>").repeat(80) + &format!("{NS}</a>").repeat(80);
    let unterminated = format!("{NS}<{}", "x".repeat(600));
    for body in [
        format!("{}{NS}</city {NS}", element("city", "SF")),
        format!("{}{unterminated}", element("city", "SF")),
        format!("{}{deep}", element("city", "SF")),
    ] {
        let output = tool_block(&[
            format!("{NS}<invoke name=\"get_weather\">{body}{NS}</invoke>"),
            invoke("get_weather", &element("city", "Rome")),
        ]);
        for chunk in [0, 7] {
            let calls = surfaced(&parse(&output, chunk)).calls;
            assert_eq!(calls.len(), 2, "{body:.40} chunk {chunk}: {calls:?}");
            assert_eq!(calls[0].1["city"], "SF", "chunk {chunk}");
            assert_eq!(
                calls[1],
                one_call("get_weather", json!({"city": "Rome"}))[0]
            );
        }
    }
}

#[test]
fn all_382_tools_remain_planned_and_parse_with_their_schemas() {
    let tools: Vec<Value> = (0..382)
        .map(|index| {
            json!({"type": "function", "function": {
                "name": format!("tool_{index}"),
                "parameters": {"type": "object", "properties": {"value": {"type": "integer"}}}
            }})
        })
        .collect();
    let turn = Turn {
        tools_json: serde_json::to_string(&tools).unwrap(),
        ..Turn::default()
    };
    let spec = shipped();
    let planned = turn.plan_with(&spec, &holding_schemas(PlanOptions::relaxed()));
    assert!(planned.payload.is_some());
    assert!(planned.relaxed.is_empty());
    for index in 0..382 {
        let name = format!("tool_{index}");
        let output = tool_block(&[invoke(&name, &element("value", "42"))]);
        let parsed = fold(&read(&spec, &planned.seed, &pieces(&output, 7)));
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, name);
        assert_eq!(parsed.calls[0].arguments, r#"{"value":42}"#);
        assert!(!parsed.calls[0].partial);
    }
}

#[test]
fn reopened_arguments_keep_declared_kinds_for_converter_refusals() {
    for value_schema in [
        json!({"type":"string", "oneOf":[{"const":"a"},{"const":"b"}]}),
        json!({"oneOf":[{"type":"object"},{"type":"object"}]}),
        json!({"$ref":"#/$defs/__schema0"}),
    ] {
        let turn = Turn {
            tools_json: json!([{"type":"function", "function":{
                "name":"f", "parameters":{"type":"object", "properties":{
                    "v":value_schema, "n":{"type":"integer"}, "flag":{"type":"boolean"}
                }}
            }}])
            .to_string(),
            ..Turn::default()
        };
        let spec = shipped();
        let opened = turn.plan_with(
            &spec,
            &holding_schemas(PlanOptions::relaxed().with_open_tools()),
        );
        assert_eq!(opened.relaxed.len(), 1);
        assert_eq!(
            opened.relaxed[0].relaxation,
            formatspec::Relaxation::ArgumentsOpened(formatspec::OpenCause::EngineRetry)
        );
        let frame = tool_block(&[invoke(
            "f",
            &(element("n", "42") + &element("flag", "true")),
        )]);
        let parsed = fold(&read(&spec, &opened.seed, &pieces(&frame, 3)));
        assert_eq!(parsed.calls.len(), 1);
        assert!(!parsed.calls[0].partial);
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.calls[0].arguments).unwrap(),
            json!({"n":42,"flag":true})
        );
    }
}

#[test]
fn already_open_namespace_tools_are_not_reported_as_reopened() {
    let turn = Turn {
        tools_json: json!([{"type":"function", "function":{
            "name":"f", "parameters":{"type":"object"}
        }}])
        .to_string(),
        ..Turn::default()
    };
    let spec = shipped();
    let planned = turn.plan_with(&spec, &holding_schemas(PlanOptions::relaxed()));
    let opened = turn.plan_with(
        &spec,
        &holding_schemas(PlanOptions::relaxed().with_open_tools()),
    );
    assert_eq!(planned.payload, opened.payload);
    assert!(opened.relaxed.is_empty());
}
