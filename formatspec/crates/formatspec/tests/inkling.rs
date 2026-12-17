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

//! Parses fixed Inkling generations with the shipped spec. The markers that
//! the spec names are `Special` pieces, and all other input is decoded text.
//! `<|content_text|>` is a marker that opens a text message and routes to
//! nothing. The other content-type ids are not markers, so the detokenizer
//! drops them.
//!
//! Each generation is read whole, one character at a time, and with each text
//! piece cut at each position. All readings must agree.
//!
//! The forced grammars' size is pinned here too, since the grammar tests need
//! the real backend.

use std::collections::BTreeMap;

use formatspec::{
    ConstraintRequest, InitialReasoningState, PromptContext, PromptOrigin, ReasoningIntent,
    ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, spec_from_json,
    specs::INKLING,
    testing::plan_holding_schemas,
};
use formatspec_wire::TokenId;
use serde_json::Value;

const MESSAGE_MODEL: &str = "<|message_model|>";
const TEXT: &str = "<|content_text|>";
const THINKING: &str = "<|content_thinking|>";
const END_MESSAGE: &str = "<|end_message|>";
const INVOKE: &str = "<|content_invoke_tool_json|>";
const STOP: &str = "<|content_model_end_sampling|>";

const MARKERS: [(&str, u32); 6] = [
    (MESSAGE_MODEL, 200_001),
    (TEXT, 200_004),
    (STOP, 200_006),
    (THINKING, 200_008),
    (END_MESSAGE, 200_010),
    (INVOKE, 200_049),
];

const TOOLS: &str = r#"[
  {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}},
  {"type":"function","function":{"name":"add","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}}}}}
]"#;

/// One tool call: the bare name, the marker, the frame and the message end.
fn call(name: &str, args: &str) -> String {
    format!(r#"{name}{INVOKE}{{"name":"{name}","args":{args}}}{END_MESSAGE}"#)
}

fn pieces(text: &str) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some((spelling, id)) = MARKERS.iter().find(|(s, _)| rest.starts_with(s)) {
            out.push(Piece::Special { id: TokenId(*id) });
            rest = &rest[spelling.len()..];
            continue;
        }
        let end = MARKERS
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

/// Each reading of `pieces`: whole, one character per piece, and each text
/// piece cut in two at each character boundary.
fn readings(pieces: &[Piece]) -> Vec<Vec<Piece>> {
    let chars = |piece: &Piece| match piece {
        Piece::Text { text } => text
            .chars()
            .map(|c| Piece::Text {
                text: c.to_string(),
            })
            .collect(),
        other => vec![other.clone()],
    };
    let mut all = vec![pieces.to_vec(), pieces.iter().flat_map(chars).collect()];
    for (at, piece) in pieces.iter().enumerate() {
        let Piece::Text { text } = piece else {
            continue;
        };
        for (cut, _) in text.char_indices().skip(1) {
            let mut cut_pieces = pieces.to_vec();
            cut_pieces[at] = Piece::Text {
                text: text[..cut].to_string(),
            };
            cut_pieces.insert(
                at + 1,
                Piece::Text {
                    text: text[cut..].to_string(),
                },
            );
            all.push(cut_pieces);
        }
    }
    all
}

#[derive(Debug, PartialEq)]
struct Outcome {
    reasoning: String,
    content: String,
    /// `(name, arguments, partial)`, in call order.
    calls: Vec<(String, String, bool)>,
}

fn assemble(events: &[Event]) -> Outcome {
    let mut outcome = Outcome {
        reasoning: String::new(),
        content: String::new(),
        calls: Vec::new(),
    };
    // As in the orchestrator, a call is reported only once it ends.
    let mut open: (String, String, bool) = Default::default();
    for event in events {
        match event {
            Event::ReasoningDelta { text } => outcome.reasoning.push_str(text),
            Event::ContentDelta { text } => outcome.content.push_str(text),
            Event::ToolCallStart { .. } => open = Default::default(),
            Event::ToolCallName { name, .. } => open.0 = name.clone(),
            Event::ToolCallArgsDelta { text, .. } => open.1.push_str(text),
            Event::ToolCallEnd { partial, .. } => {
                open.2 = *partial;
                outcome.calls.push(std::mem::take(&mut open));
            }
            _ => {}
        }
    }
    outcome
}

fn seed(intent: ReasoningIntent, prompt_tail: &[u32]) -> formatspec::ParserSeed {
    seed_with(TOOLS, intent, prompt_tail)
}

fn seed_with(tools: &str, intent: ReasoningIntent, prompt_tail: &[u32]) -> formatspec::ParserSeed {
    let spec = spec_from_json(INKLING).expect("the shipped Inkling spec is valid");
    plan_holding_schemas(
        &spec,
        &ConstraintRequest {
            tools_json: tools,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: intent,
        },
        &PromptContext {
            token_ids: prompt_tail,
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request")
    .seed
}

/// Parses each reading of `text` with [`TOOLS`] declared, after a fresh
/// generation prompt and with no reasoning intent. Returns the result that all
/// readings agree on.
fn parse(text: &str) -> Outcome {
    parse_with(TOOLS, text)
}

fn parse_with(tools: &str, text: &str) -> Outcome {
    let spec = spec_from_json(INKLING).expect("the shipped Inkling spec is valid");
    let seed = seed_with(tools, ReasoningIntent::Unspecified, &[200_001]);
    let all = readings(&pieces(text));
    let outcomes: Vec<Outcome> = all
        .iter()
        .map(|reading| {
            let parser = parser_for(&spec, &seed).expect("the document builds a parser");
            assemble(&run(parser, reading))
        })
        .collect();
    for (reading, outcome) in all.iter().zip(&outcomes) {
        assert_eq!(outcome, &outcomes[0], "{text:?} read as {reading:?}");
    }
    outcomes.into_iter().next().expect("a reading")
}

fn one_call(name: &str, arguments: &str) -> Vec<(String, String, bool)> {
    vec![(name.to_string(), arguments.to_string(), false)]
}

#[test]
fn a_generation_prompt_ending_at_the_message_opener_begins_outside_reasoning() {
    for intent in [ReasoningIntent::Unspecified, ReasoningIntent::On] {
        let seed = seed(intent, &[200_010, 200_001]);
        assert_eq!(seed.initial_state, InitialReasoningState::Inactive);
    }
}

#[test]
fn a_prompt_tail_still_inside_a_thinking_message_resumes_reasoning() {
    let seed = seed(
        ReasoningIntent::Unspecified,
        &[200_010, 200_001, 200_008, 11],
    );
    assert_eq!(seed.initial_state, InitialReasoningState::Active);
}

#[test]
fn a_closed_thinking_message_in_the_prompt_leaves_reasoning_closed() {
    let seed = seed(
        ReasoningIntent::Unspecified,
        &[200_001, 200_008, 11, 200_010, 200_001],
    );
    assert_eq!(seed.initial_state, InitialReasoningState::Inactive);
}

#[test]
fn a_message_end_with_no_thinking_open_is_no_delimiter() {
    let got = parse(&format!("one{END_MESSAGE}{MESSAGE_MODEL}{TEXT}two"));
    assert_eq!(got.reasoning, "");
    assert_eq!(got.content, "onetwo");
}

#[test]
fn a_turn_can_think_call_think_and_answer() {
    let got = parse(&format!(
        "{THINKING}first{END_MESSAGE}{MESSAGE_MODEL}{}{MESSAGE_MODEL}{THINKING}second{END_MESSAGE}{MESSAGE_MODEL}{TEXT}done{END_MESSAGE}",
        call("get_weather", r#"{"city":"SF"}"#)
    ));
    assert_eq!(got.reasoning, "firstsecond");
    assert_eq!(got.content, "done");
    assert_eq!(got.calls, one_call("get_weather", r#"{"city":"SF"}"#));
}

/// Off-canonical: text directly before the name, with no message end. Only the
/// declared name belongs to the call, and the text keeps the rest.
#[test]
fn text_fused_to_the_bare_name_goes_with_it() {
    let got = parse(&format!(
        "{TEXT}Let me checkget_weather{}",
        call("get_weather", "{}")
            .split_once("get_weather")
            .unwrap()
            .1
    ));
    assert_eq!(got.content, "Let me check");
    assert_eq!(got.calls, one_call("get_weather", "{}"));
}

#[test]
fn text_that_only_looks_like_a_name_is_released_once_it_is_not_one() {
    assert_eq!(
        parse(&format!("{TEXT}please get more info")).content,
        "please get more info"
    );
    assert_eq!(parse(&format!("{TEXT}please get")).content, "please get");
}

/// The parser holds back any prefix of a declared name, so it holds back a
/// qualified name whole, including its dots.
#[test]
fn a_dotted_tool_name_is_withheld_whole() {
    let tools = r#"[{"type":"function","function":{"name":"functions.get_weather",
        "parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#;
    let called = call("functions.get_weather", r#"{"city":"SF"}"#);
    let got = parse_with(tools, &called);
    assert_eq!(got.content, "");
    assert_eq!(
        got.calls,
        one_call("functions.get_weather", r#"{"city":"SF"}"#)
    );

    let got = parse_with(
        tools,
        &format!("{TEXT}Checking.{END_MESSAGE}{MESSAGE_MODEL}{called}"),
    );
    assert_eq!(got.content, "Checking.");
    assert_eq!(got.calls.len(), 1);
}

/// Streaming, outside a call's header: text that is not a prefix of a declared
/// name is content at once. A long name-like run does not stop the stream or
/// grow the held text.
#[test]
fn only_a_prefix_of_a_declared_name_is_withheld() {
    let spec = spec_from_json(INKLING).expect("the shipped Inkling spec is valid");
    let seed = seed(ReasoningIntent::Unspecified, &[]);
    let content = |events: &[Event]| -> String {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ContentDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    };

    let mut parser = parser_for(&spec, &seed).expect("the document builds a parser");
    let run = "x".repeat(200);
    let events = parser.push(&Piece::Text { text: run.clone() });
    assert_eq!(content(&events), run, "no declared name starts with x");

    let mut parser = parser_for(&spec, &seed).expect("the document builds a parser");
    let mut events = Vec::new();
    for c in "aaaa".chars() {
        events.extend(parser.push(&Piece::Text {
            text: c.to_string(),
        }));
    }
    assert_eq!(
        content(&events),
        "aaa",
        "only the last `a` could still be `add`"
    );

    let mut parser = parser_for(&spec, &seed).expect("the document builds a parser");
    let events = parser.push(&Piece::Text {
        text: "get_weathe".to_string(),
    });
    assert_eq!(content(&events), "", "a name's prefix waits for the call");
    let events = parser.push(&Piece::Text {
        text: "d".to_string(),
    });
    assert_eq!(
        content(&events),
        "get_weathed",
        "and is content once it is not one"
    );
}

/// An answer: the text message opener, the answer, then `<|end_message|>`.
/// The opener and the end are not content.
#[test]
fn an_answer_is_framed_as_a_text_message() {
    let got = parse(&format!("{TEXT}The answer is 4.{END_MESSAGE}{STOP}"));
    assert_eq!(got.content, "The answer is 4.");
    assert_eq!(got.reasoning, "");

    let got = parse(&format!(
        "{THINKING}Add them.{END_MESSAGE}{MESSAGE_MODEL}{TEXT}2 + 2 = 4.{END_MESSAGE}"
    ));
    assert_eq!(got.reasoning, "Add them.");
    assert_eq!(got.content, "2 + 2 = 4.");

    let got = parse(&format!(
        "{TEXT}{{\"answer\":\"42\"}}{END_MESSAGE}{MESSAGE_MODEL}{}",
        call("add", r#"{"a":1}"#)
    ));
    assert_eq!(got.content, r#"{"answer":"42"}"#);
    assert_eq!(got.calls, one_call("add", r#"{"a":1}"#));
}

#[test]
fn braces_and_escapes_inside_a_string_do_not_end_the_arguments() {
    for args in [
        r#"{"p":"back\\slash","q":"he said \"}\" and left"}"#,
        r#"{"q":"trailing backslash \\"}"#,
        r#"{"q":"{{{"}"#,
    ] {
        let got = parse(&format!(
            "{}{}",
            call("get_weather", args),
            call("add", "{}")
        ));
        assert_eq!(got.calls.len(), 2, "{args}");
        assert_eq!(got.calls[0].1, args);
    }
}

#[test]
fn unicode_arguments_are_not_escaped() {
    let got = parse(&call("get_weather", r#"{"text":"café ü 你好"}"#));
    assert_eq!(
        got.calls,
        one_call("get_weather", r#"{"text":"café ü 你好"}"#)
    );
}

/// Off-canonical frames occur when enforcement is off or fails open. Each frame
/// gives the same result streamed or whole. `f` is not declared, and its echo
/// is still the call's header, not content.
#[test]
fn an_off_canonical_frame_still_names_its_call() {
    for (payload, args) in [
        (r#"{"name":"f", "args": {"a":1}}"#, r#"{"a":1}"#),
        (r#"{"name":"f","args":{"a":1},"extra":2}"#, r#"{"a":1}"#),
        (
            r#"{"name":"f","args":{"a":1,"name":"not-the-tool"}}"#,
            r#"{"a":1,"name":"not-the-tool"}"#,
        ),
        (r#"{"args":{"a":1},"name":"f"}"#, r#"{"a":1}"#),
        (r#"{"name":"f","args":5}"#, "5"),
        (r#"{"name":"f"}"#, "{}"),
    ] {
        let got = parse(&format!("f{INVOKE}{payload}{END_MESSAGE}"));
        assert_eq!(got.content, "", "{payload}");
        assert_eq!(got.calls, one_call("f", args), "{payload}");
    }
}

/// Text after a message opener is a call's header, whether or not it names a
/// declared tool, so it never reaches content, not even when the stream cuts
/// it off.
#[test]
fn an_unlisted_or_cut_off_header_is_not_content() {
    for header in ["search", "get_weather_v2", " get_weather "] {
        let name = header.trim();
        let got = parse(&format!(
            r#"{header}{INVOKE}{{"name":"{name}","args":{{}}}}{END_MESSAGE}"#
        ));
        assert_eq!(got.content, "", "{header:?}");
        assert_eq!(got.calls, one_call(name, "{}"), "{header:?}");
    }

    let got = parse(&format!(
        "{TEXT}Checking.{END_MESSAGE}{MESSAGE_MODEL}get_wea"
    ));
    assert_eq!(got.content, "Checking.");
    assert!(got.calls.is_empty());
}

#[test]
fn a_frame_with_no_name_is_no_call_and_leaves_the_next_one_intact() {
    for payload in [r#"{"args":{"a":1}}"#, "[1,2]"] {
        let got = parse(&format!(
            "f{INVOKE}{payload}{END_MESSAGE}{}",
            call("add", r#"{"a":1}"#)
        ));
        assert_eq!(got.calls, one_call("add", r#"{"a":1}"#), "{payload}");
    }
}

/// A closed but malformed frame is read as far as possible and reported as
/// partial, not as a complete call.
#[test]
fn a_malformed_frame_is_a_partial_call() {
    let got = parse(&format!(
        r#"f{INVOKE}{{"name":"f","args":{{,,}}}}{END_MESSAGE}{}"#,
        call("add", r#"{"a":1}"#)
    ));
    assert_eq!(got.calls.len(), 2);
    assert!(got.calls[0].2, "the malformed call is partial");
    assert_eq!(
        got.calls[1],
        ("add".to_string(), r#"{"a":1}"#.to_string(), false)
    );
}

#[test]
fn a_call_cut_off_mid_arguments_is_partial_and_a_cut_name_is_no_call() {
    let got = parse(&format!(
        r#"get_weather{INVOKE}{{"name":"get_weather","args":{{"city":"Par"#
    ));
    assert_eq!(
        got.calls,
        [(
            "get_weather".to_string(),
            r#"{"city":"Par"}"#.to_string(),
            true
        )]
    );

    let got = parse(&format!(r#"get_wea{INVOKE}{{"name":"get_wea"#));
    assert!(got.calls.is_empty());
}

fn collect_schemas(node: &Value, out: &mut BTreeMap<String, usize>) {
    match node {
        Value::Object(map) => {
            if map.get("type").and_then(Value::as_str) == Some("json_schema") {
                *out.entry(map["json_schema"].to_string()).or_default() += 1;
            }
            map.values().for_each(|value| collect_schemas(value, out));
        }
        Value::Array(items) => items.iter().for_each(|item| collect_schemas(item, out)),
        _ => {}
    }
}

/// A forced grammar folds a call apart from whatever message precedes it, so
/// each tool's schema appears once for the first call and once for the calls
/// after it, not once per combination of thinking and text before it. A
/// payload past the wire's size cap loses its argument constraints, so this
/// bounds how many tools fit.
#[test]
fn a_forced_grammar_holds_each_tool_schema_once_per_call_position() {
    let spec = spec_from_json(INKLING).expect("the shipped Inkling spec is valid");
    for (choice, copies) in [
        (ToolChoice::Required, vec![2, 2]),
        (ToolChoice::Named("get_weather".into()), vec![1]),
    ] {
        for prompt_tail in [&[200_001][..], &[200_001, 200_008, 11]] {
            let payload = plan_holding_schemas(
                &spec,
                &ConstraintRequest {
                    tools_json: TOOLS,
                    tool_choice: choice.clone(),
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
            .expect("the front door plans this request")
            .payload
            .expect("tools need a grammar");
            let wire: Value =
                serde_json::from_str(&payload.to_wire().expect("the payload serializes"))
                    .expect("the payload is JSON");
            let mut schemas = BTreeMap::new();
            collect_schemas(&wire, &mut schemas);
            assert_eq!(
                schemas.into_values().collect::<Vec<_>>(),
                copies,
                "{choice:?} after {prompt_tail:?}"
            );
        }
    }
}
