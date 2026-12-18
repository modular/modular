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

//! Parses fixed Ergo generations with the shipped spec. Every control token is
//! special, so a marker arrives as a `Special` piece and all other input is
//! decoded text.
//!
//! The chat template writes an assistant turn as `<ctrl1>REASONING<ctrl2>`,
//! then the content, then each call as
//! `<ctrl3>{"name":NAME,"arguments":ARGS}<ctrl4>`, and ends it with
//! `<ctrl100>`. The generation prompt ends with `<ctrl1>`, so the output starts
//! inside reasoning; `enable_thinking=false` appends `<ctrl2>` to the prompt.
//!
//! Each generation is read whole, one character at a time, and with each text
//! piece cut at each position. All readings must agree, which is what makes a
//! streamed response match a whole one.

use formatspec::{
    ConstraintRequest, InitialReasoningState, PromptContext, PromptOrigin, ReasoningIntent,
    ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, spec_from_json,
    specs::ERGO,
    testing::plan_holding_schemas,
};
use formatspec_wire::TokenId;

const THINK: &str = "<ctrl1>";
const END_THINK: &str = "<ctrl2>";
const CALL: &str = "<ctrl3>";
const END_CALL: &str = "<ctrl4>";
const END_TURN: &str = "<ctrl100>";
const EOS: &str = "<eos>";

const MARKERS: [(&str, u32); 6] = [
    (THINK, 8),
    (END_THINK, 9),
    (CALL, 10),
    (END_CALL, 11),
    (END_TURN, 248),
    (EOS, 1),
];

/// `\nAssistant<ctrl0><ctrl1>`, as token ids: the default generation prompt.
const THINKING_PROMPT: &[u32] = &[108, 18, 7, 8];
/// The generation prompt with `enable_thinking=false`.
const NO_THINKING_PROMPT: &[u32] = &[108, 18, 7, 8, 9];

const TOOLS: &str = r#"[
  {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}},
  {"type":"function","function":{"name":"search","parameters":{"type":"object","properties":{"query":{"type":"string"},"filters":{"type":"object"}}}}}
]"#;

/// One tool call as the chat template writes it.
fn call(name: &str, args: &str) -> String {
    format!(r#"{CALL}{{"name":"{name}","arguments":{args}}}{END_CALL}"#)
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
    let spec = spec_from_json(ERGO).expect("the shipped Ergo spec is valid");
    plan_holding_schemas(
        &spec,
        &ConstraintRequest {
            tools_json: TOOLS,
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

/// Parses each reading of `text` after `prompt_tail` with [`TOOLS`] declared
/// and returns the result that all readings agree on.
fn parse_after(prompt_tail: &[u32], text: &str) -> Outcome {
    let spec = spec_from_json(ERGO).expect("the shipped Ergo spec is valid");
    let seed = seed(ReasoningIntent::Unspecified, prompt_tail);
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

/// Parses `text` after the default generation prompt, which opens reasoning.
fn parse(text: &str) -> Outcome {
    parse_after(THINKING_PROMPT, text)
}

fn calls(list: &[(&str, &str)]) -> Vec<(String, String, bool)> {
    list.iter()
        .map(|(name, args)| (name.to_string(), args.to_string(), false))
        .collect()
}

#[test]
fn the_generation_prompt_opens_reasoning_and_enable_thinking_false_closes_it() {
    for intent in [ReasoningIntent::Unspecified, ReasoningIntent::On] {
        assert_eq!(
            seed(intent, THINKING_PROMPT).initial_state,
            InitialReasoningState::Active
        );
    }
    for intent in [ReasoningIntent::Unspecified, ReasoningIntent::Off] {
        assert_eq!(
            seed(intent, NO_THINKING_PROMPT).initial_state,
            InitialReasoningState::Inactive
        );
    }
}

/// A prompt whose history holds a closed reasoning block still ends with the
/// new turn's `<ctrl1>`, so the reply starts inside reasoning.
#[test]
fn a_closed_block_in_the_history_does_not_close_the_new_turn() {
    let tail = [8, 100, 9, 101, 248, 108, 18, 7, 8];
    assert_eq!(
        seed(ReasoningIntent::Unspecified, &tail).initial_state,
        InitialReasoningState::Active
    );
}

#[test]
fn reasoning_then_content() {
    let got = parse(&format!(
        "The user wants a sum.{END_THINK}2 + 2 = 4.{END_TURN}"
    ));
    assert_eq!(got.reasoning, "The user wants a sum.");
    assert_eq!(got.content, "2 + 2 = 4.");
    assert!(got.calls.is_empty());
}

#[test]
fn reasoning_then_one_call() {
    let got = parse(&format!(
        "Look it up.{END_THINK}{}{END_TURN}",
        call("get_weather", r#"{"city":"Paris","days":3}"#)
    ));
    assert_eq!(got.reasoning, "Look it up.");
    assert_eq!(got.content, "");
    assert_eq!(
        got.calls,
        calls(&[("get_weather", r#"{"city":"Paris","days":3}"#)])
    );
}

#[test]
fn content_before_a_call_stays_content() {
    let got = parse(&format!(
        "Look it up.{END_THINK}Checking the forecast.{}",
        call("get_weather", r#"{"city":"Paris"}"#)
    ));
    assert_eq!(got.content, "Checking the forecast.");
    assert_eq!(got.calls, calls(&[("get_weather", r#"{"city":"Paris"}"#)]));
}

#[test]
fn parallel_calls_keep_their_order() {
    let got = parse(&format!(
        "Two cities.{END_THINK}{}{}{}{END_TURN}",
        call("get_weather", r#"{"city":"Paris"}"#),
        call("get_weather", r#"{"city":"Tokyo"}"#),
        call("search", r#"{"query":"flights"}"#),
    ));
    assert_eq!(got.reasoning, "Two cities.");
    assert_eq!(got.content, "");
    assert_eq!(
        got.calls,
        calls(&[
            ("get_weather", r#"{"city":"Paris"}"#),
            ("get_weather", r#"{"city":"Tokyo"}"#),
            ("search", r#"{"query":"flights"}"#),
        ])
    );
}

/// The template writes arguments with `ensure_ascii=False`, so non-ASCII text
/// arrives unescaped, and keys stay in the order the model wrote them.
#[test]
fn unicode_and_nested_arguments_pass_through() {
    let args = r#"{"query":"« café » 你好\n","filters":{"x":[1,2.5,null,true],"y":{}}}"#;
    let got = parse(&format!("q{END_THINK}{}", call("search", args)));
    assert_eq!(got.calls, calls(&[("search", args)]));

    let unsorted = r#"{"query":"z","filters":{"z":1,"a":{"y":2,"b":[]}}}"#;
    let got = parse(&format!("q{END_THINK}{}", call("search", unsorted)));
    assert_eq!(got.calls, calls(&[("search", unsorted)]));
}

#[test]
fn braces_and_escapes_inside_a_string_do_not_end_the_arguments() {
    for args in [
        r#"{"query":"he said \"}\" and left"}"#,
        r#"{"query":"trailing backslash \\"}"#,
        r#"{"query":"{{{"}"#,
    ] {
        let got = parse(&format!(
            "q{END_THINK}{}{}",
            call("search", args),
            call("get_weather", "{}")
        ));
        assert_eq!(got.calls.len(), 2, "{args}");
        assert_eq!(got.calls[0].1, args);
    }
}

#[test]
fn thinking_off_reads_the_whole_reply_as_content_and_calls() {
    let got = parse_after(NO_THINKING_PROMPT, &format!("Hello.{END_TURN}"));
    assert_eq!(got.reasoning, "");
    assert_eq!(got.content, "Hello.");

    let got = parse_after(
        NO_THINKING_PROMPT,
        &format!("On it.{}", call("get_weather", r#"{"city":"Oslo"}"#)),
    );
    assert_eq!(got.reasoning, "");
    assert_eq!(got.content, "On it.");
    assert_eq!(got.calls, calls(&[("get_weather", r#"{"city":"Oslo"}"#)]));
}

/// A reply cut inside its reasoning is all reasoning.
#[test]
fn a_reply_cut_inside_reasoning_is_reasoning() {
    let got = parse("Still thinking about");
    assert_eq!(got.reasoning, "Still thinking about");
    assert_eq!(got.content, "");
}

#[test]
fn a_call_cut_inside_its_arguments_is_partial_and_a_cut_name_is_no_call() {
    let got = parse(&format!(
        r#"q{END_THINK}{}{CALL}{{"name":"get_weather","arguments":{{"city":"Par"#,
        call("search", r#"{"query":"a"}"#)
    ));
    assert_eq!(got.calls.len(), 2);
    assert_eq!(
        got.calls[0],
        ("search".into(), r#"{"query":"a"}"#.into(), false)
    );
    assert_eq!(got.calls[1].0, "get_weather");
    assert!(got.calls[1].2, "the cut call is partial");

    let got = parse(&format!(r#"q{END_THINK}{CALL}{{"name":"get_wea"#));
    assert!(got.calls.is_empty());
    assert_eq!(got.content, "");
}

/// A closed but malformed frame is reported as partial, and the next call is
/// unaffected.
#[test]
fn a_malformed_frame_is_a_partial_call() {
    let got = parse(&format!(
        r#"q{END_THINK}{CALL}{{"name":"search","arguments":{{,,}}}}{END_CALL}{}"#,
        call("get_weather", r#"{"city":"Rome"}"#)
    ));
    assert_eq!(got.calls.len(), 2);
    assert!(got.calls[0].2, "the malformed call is partial");
    assert_eq!(
        got.calls[1],
        ("get_weather".into(), r#"{"city":"Rome"}"#.into(), false)
    );
}

/// A call frame written inside open reasoning stays reasoning: the marker ids
/// are dropped and the frame's text stays in the thought, as vLLM's Python
/// parser (`vllm/parser/ergo.py`) reads it. vLLM's Rust parser also keeps the
/// frame in the reasoning, with the markers as text. Only `<ctrl2>` ends
/// reasoning.
#[test]
fn a_call_frame_inside_reasoning_is_not_a_call() {
    let got = parse(&format!(
        "Plan: {} then answer.{END_THINK}Done.",
        call("get_weather", r#"{"city":"Paris"}"#)
    ));
    assert!(got.calls.is_empty());
    assert_eq!(
        got.reasoning,
        r#"Plan: {"name":"get_weather","arguments":{"city":"Paris"}} then answer."#
    );
    assert_eq!(got.content, "Done.");
}

/// `<ctrl2>` with no reasoning open, and `<ctrl4>` with no call open, are
/// dropped.
#[test]
fn stray_closes_are_dropped() {
    let got = parse(&format!("r{END_THINK}one{END_THINK}two{END_CALL}three"));
    assert_eq!(got.reasoning, "r");
    assert_eq!(got.content, "onetwothree");
    assert!(got.calls.is_empty());

    let got = parse_after(NO_THINKING_PROMPT, &format!("{END_THINK}Hi."));
    assert_eq!(got.reasoning, "");
    assert_eq!(got.content, "Hi.");
}

/// `<ctrl1>` in the content opens a second reasoning block, as both vLLM
/// parsers read it.
#[test]
fn an_open_in_the_content_starts_a_second_block() {
    let got = parse(&format!(
        "first{END_THINK}A{THINK}second{END_THINK}B{}",
        call("get_weather", "{}")
    ));
    assert_eq!(got.reasoning, "firstsecond");
    assert_eq!(got.content, "AB");
    assert_eq!(got.calls, calls(&[("get_weather", "{}")]));
}

/// Text after a call is content, as both vLLM parsers read it.
#[test]
fn text_after_a_call_is_content() {
    let got = parse(&format!(
        "q{END_THINK}{}Done.{END_TURN}",
        call("get_weather", r#"{"city":"Paris"}"#)
    ));
    assert_eq!(got.reasoning, "q");
    assert_eq!(got.content, "Done.");
    assert_eq!(got.calls, calls(&[("get_weather", r#"{"city":"Paris"}"#)]));
}

/// After a thinking-off prompt, `<ctrl1>` in the content still opens a block:
/// the opener is delivered by id, and both vLLM parsers reopen there too.
#[test]
fn an_open_after_a_thinking_off_prompt_starts_a_block() {
    let got = parse_after(
        NO_THINKING_PROMPT,
        &format!("A{THINK}r{END_THINK}B{END_TURN}"),
    );
    assert_eq!(got.reasoning, "r");
    assert_eq!(got.content, "AB");
}

/// A turn end inside a call frame leaves the call open, and the call is
/// closed as partial when the reply finishes. vLLM's parsers differ here:
/// the Rust one raises an incomplete call and the Python one sends empty
/// arguments.
#[test]
fn a_turn_end_inside_a_call_leaves_it_partial() {
    let got = parse(&format!(
        r#"q{END_THINK}{CALL}{{"name":"search","arguments":{{}}}}{END_TURN}"#
    ));
    assert_eq!(got.content, "");
    assert_eq!(got.calls, vec![("search".into(), "{}".into(), true)]);
}
