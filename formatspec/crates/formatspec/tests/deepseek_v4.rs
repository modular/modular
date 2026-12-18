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

//! Round-trips and guard rows for DeepSeek-V4-Flash-0731's DSML surface,
//! ported from `deepseek_v41.rs` with the checkpoint's unspaced tags, plus
//! the checkpoint's official encoding vectors: every assistant turn they
//! render parses back to the message it was rendered from.
//!
//! Provenance: the vectors are `encoding/tests/test_{input,output}_N` of
//! `deepseek-ai/DeepSeek-V4-Flash-0731` at revision
//! `7872f01b1d1fe23eabc4c98b48bffcef5a386062`, copied unedited into
//! `testdata/deepseek_v4/`, byte-identical to the vendored copy under
//! `max/tests/integration/architectures/deepseekV4/testdata/`. The turns are
//! cut from the prompt the way the checkpoint's own `test_encoding_dsv4.py`
//! cuts them for `parse_message_from_completion_text`. The hand-rendered
//! rows below follow `encoding_dsv4.py`'s `tool_call_template`,
//! `tool_calls_template` and `encode_arguments_to_dsml`.

use std::time::Instant;

use formatspec::{
    ConstraintRequest, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice,
    events::{Event, Piece, testing},
    parser_for, plan_constraints, spec_from_json,
    specs::{DEEPSEEK_V4, DEEPSEEK_V41},
};
use formatspec_wire::TokenId;
use serde_json::Value;

/// The reasoning pair's ids, id-delivered by the document: their spellings
/// in a generation stand for their tokens.
const MIND: u32 = 128_821;
const MIND_CLOSE: u32 = 128_822;

/// The markers’ text spellings, written by escape so the file never
/// carries the bare tags: a host strips them from tool payloads, and the
/// ids are what the document delivers anyway.
const OPEN_TEXT: &str = "\u{3c}think\u{3e}";
const CLOSE_TEXT: &str = "\u{3c}/think\u{3e}";

/// Splits a generation the way a host feeds the parser: each id marker as
/// its token, the text between as one piece.
fn token_pieces(text: &str, streamed: bool) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut rest = text;
    loop {
        // Whichever marker comes first is the next boundary; a later open
        // before a close is an open, not part of the close's text.
        let open_at = rest.find(OPEN_TEXT).map(|at| (MIND, at, OPEN_TEXT.len()));
        let close_at = rest
            .find(CLOSE_TEXT)
            .map(|at| (MIND_CLOSE, at, CLOSE_TEXT.len()));
        let next = match (open_at, close_at) {
            (Some(open), Some(close)) => Some(if open.1 <= close.1 { open } else { close }),
            (open, close) => open.or(close),
        };
        let Some((id, at, len)) = next else {
            push_text(&mut out, rest, streamed);
            break;
        };
        let (before, after) = rest.split_at(at);
        if !before.is_empty() {
            push_text(&mut out, before, streamed);
        }
        out.push(Piece::Special { id: TokenId(id) });
        rest = &after[len..];
    }
    out
}

fn push_text(out: &mut Vec<Piece>, text: &str, streamed: bool) {
    if streamed {
        for c in text.chars() {
            out.push(Piece::Text {
                text: c.to_string(),
            });
        }
    } else {
        out.push(Piece::Text {
            text: text.to_string(),
        });
    }
}

/// The tools every call-bearing case offers, so the plan actually parses
/// tool calls: an empty `tools_json` plans `parses_tool_calls=false` and
/// the walker never engages.
const TOOLS: &str = r#"[
  {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}},
  {"type": "function", "function": {"name": "create_order", "parameters": {"type": "object", "properties": {"user_id": {"type": "integer"}, "urgent": {"type": "boolean"}, "items": {"type": "array", "items": {"type": "object", "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}}}}, "shipping": {"type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "integer"}}}}}}},
  {"type": "function", "function": {"name": "edit", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}}},
  {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"arguments": {"type": "string"}, "blob": {"type": "string"}}}}},
  {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}
]"#;

/// Parses a generation with the shipped document, both whole and one
/// character at a time, and requires the two readings to assemble the same
/// outcome. The events' granularity differs by design (a streamed read
/// emits one delta per character), so the comparison is on the assembled
/// result, not the event list.
fn parse(text: &str, intent: ReasoningIntent) -> Vec<Event> {
    let whole = parse_pieces(&token_pieces(text, false), intent);
    let streamed = parse_pieces(&token_pieces(text, true), intent);
    assert_eq!(
        outcome(&whole),
        outcome(&streamed),
        "whole and per-character readings assemble differently"
    );
    whole
}

fn parse_pieces(pieces: &[Piece], intent: ReasoningIntent) -> Vec<Event> {
    let spec = spec_from_json(DEEPSEEK_V4).expect("the shipped document is valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: TOOLS,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: intent,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request");
    let parser = parser_for(&spec, &constraints.seed).expect("the shipped document parses");
    testing::run(parser, pieces)
}

fn parse_at_every_split(text: &str) -> Vec<Event> {
    let events = parse(text, ReasoningIntent::Off);
    let expected = outcome(&events);
    for at in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
        let pieces = [
            Piece::Text {
                text: text[..at].to_string(),
            },
            Piece::Text {
                text: text[at..].to_string(),
            },
            Piece::Special { id: TokenId(1) },
        ];
        assert_eq!(
            outcome(&parse_pieces(&pieces, ReasoningIntent::Off)),
            expected,
            "splitting at byte {at} changed the outcome"
        );
    }
    events
}

/// Renders args the way the reference encoder does: a string value raw under
/// `string="true"`, every other type as spaced-separator JSON under
/// `string="false"`.
fn render_param(key: &str, value: &Value) -> String {
    match value {
        Value::String(s) => {
            format!("<｜DSML｜parameter name=\"{key}\" string=\"true\">{s}</｜DSML｜parameter>")
        }
        other => format!(
            "<｜DSML｜parameter name=\"{key}\" string=\"false\">{}</｜DSML｜parameter>",
            spaced_json(other),
        ),
    }
}

/// `json.dumps` defaults: `", "` between items and `": "` after keys, so the
/// nested bytes here are the reference encoder's own.
fn spaced_json(value: &Value) -> String {
    match value {
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| {
                    format!(
                        "{}: {}",
                        serde_json::to_string(k).expect("key renders"),
                        spaced_json(v)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(spaced_json).collect::<Vec<_>>().join(", ")
        ),
        scalar => serde_json::to_string(scalar).expect("scalar renders"),
    }
}

/// Renders one invoke; zero parameters keeps the reference `>\n\n</` shape.
fn render_invoke(name: &str, args: &Value) -> String {
    let params = args
        .as_object()
        .map(|map| {
            map.iter()
                .map(|(k, v)| render_param(k, v))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    if params.is_empty() {
        format!("<｜DSML｜invoke name=\"{name}\">\n\n</｜DSML｜invoke>")
    } else {
        format!("<｜DSML｜invoke name=\"{name}\">\n{params}\n</｜DSML｜invoke>")
    }
}

/// Renders a calls block holding `invokes`, byte-identical to
/// `encoding_dsv4.py`'s `tool_calls_template`: the `\n\n` belongs to the opener.
fn render_calls(invokes: &[String]) -> String {
    format!(
        "\n\n<｜DSML｜tool_calls>\n{}\n</｜DSML｜tool_calls>",
        invokes.join("\n")
    )
}

/// What a client sees once the events are assembled: reasoning, content,
/// and calls as `(name, arguments, partial)`.
fn outcome(events: &[Event]) -> (String, String, Vec<(String, Value, bool)>) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls: Vec<(String, Value, bool)> = Vec::new();
    let mut open: Option<(String, String)> = None;
    for e in events {
        match e {
            Event::ReasoningDelta { text } => reasoning.push_str(text),
            Event::ContentDelta { text } => content.push_str(text),
            Event::ToolCallStart { .. } => {
                open = Some((String::new(), String::new()));
            }
            Event::ToolCallName { name, .. } => {
                if let Some((n, _)) = open.as_mut() {
                    *n = name.clone();
                }
            }
            Event::ToolCallArgsDelta { text, .. } => {
                if let Some((_, a)) = open.as_mut() {
                    a.push_str(text);
                }
            }
            Event::ToolCallEnd { partial, .. } => {
                if let Some((name, args)) = open.take() {
                    let value = serde_json::from_str(&args)
                        .unwrap_or_else(|_| Value::Object(Default::default()));
                    calls.push((name, value, *partial));
                }
            }
            _ => {}
        }
    }
    (reasoning, content, calls)
}

fn weather(city: &str, days: i64) -> Value {
    serde_json::json!({"city": city, "days": days})
}

/// Round-trips a rendered calls block: parse it, re-render the parsed calls,
/// and require the same bytes back. The `\n\n` belongs to the opener, so
/// content never keeps it.
fn round_trip(name: &str, text: &str, expected_calls: &[(String, Value)]) {
    let events = parse(text, ReasoningIntent::Off);
    let (_, content, calls) = outcome(&events);
    assert_eq!(content, "", "{name}: content is empty for a calls block");
    for (name, _, partial) in &calls {
        assert!(!*partial, "{name}: a round-tripped call is complete");
    }
    let got: Vec<(String, Value)> = calls
        .iter()
        .map(|(n, a, _)| (n.clone(), a.clone()))
        .collect();
    assert_eq!(got.len(), expected_calls.len(), "{name}: call count");
    for (got, want) in got.iter().zip(expected_calls) {
        assert_eq!(&got.0, &want.0, "{name}: call name");
        assert_eq!(&got.1, &want.1, "{name}: call arguments");
    }
    // Re-render the parsed calls and require byte equality.
    let invokes: Vec<String> = expected_calls
        .iter()
        .map(|(n, a)| render_invoke(n, a))
        .collect();
    assert_eq!(
        text,
        render_calls(&invokes),
        "{name}: render(parse(text)) == text"
    );
}

#[test]
fn a_single_call_round_trips() {
    let invoke = render_invoke("get_weather", &weather("Paris", 3));
    round_trip(
        "single",
        &render_calls(&[invoke]),
        &[(
            "get_weather".to_string(),
            serde_json::json!({"city": "Paris", "days": 3}),
        )],
    );
}

#[test]
fn parallel_calls_round_trip() {
    let a = render_invoke("get_weather", &weather("Paris", 3));
    let b = render_invoke(
        "get_weather",
        &serde_json::json!({"city": "Rome", "units": "c"}),
    );
    round_trip(
        "parallel",
        &render_calls(&[a, b]),
        &[
            (
                "get_weather".to_string(),
                serde_json::json!({"city": "Paris", "days": 3}),
            ),
            (
                "get_weather".to_string(),
                serde_json::json!({"city": "Rome", "units": "c"}),
            ),
        ],
    );
}

#[test]
fn nested_values_round_trip() {
    let args = serde_json::json!({
        "user_id": 7,
        "urgent": true,
        "items": [{"sku": "a1", "qty": 2}],
        "shipping": {"city": "Rome", "zip": 100},
    });
    let invoke = render_invoke("create_order", &args);
    round_trip(
        "nested",
        &render_calls(&[invoke]),
        &[("create_order".to_string(), args)],
    );
}

/// `string="true"` values are raw and untrimmed, edge whitespace and
/// newlines included, and the round trip keeps them.
#[test]
fn string_values_keep_their_whitespace() {
    let args = serde_json::json!({"code": "  keep\nmy  spaces \n"});
    let invoke = render_invoke("edit", &args);
    round_trip(
        "whitespace",
        &render_calls(&[invoke]),
        &[("edit".to_string(), args)],
    );
}

/// A `string="true"` value may spell the closing tags inside itself; the
/// value runs to the first `</｜DSML｜parameter>` regardless.
#[test]
fn a_raw_value_may_quote_the_dsml_tags() {
    let tricky = "see </｜DSML｜invoke> and </｜DSML｜tool_calls> here";
    let text = format!(
        "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\
<｜DSML｜parameter name=\"code\" string=\"true\">{tricky}</｜DSML｜parameter>\
\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>"
    );
    let events = parse(&text, ReasoningIntent::Off);
    let (_, _, calls) = outcome(&events);
    assert_eq!(calls.len(), 1, "the quoted tags are data, not structure");
    assert_eq!(calls[0].1["code"], tricky);
}

/// An argument key literally named `arguments` is a parameter like any
/// other; the parser never unwraps it.
#[test]
fn an_arguments_key_is_never_unwrapped() {
    let args = serde_json::json!({"arguments": "raw text"});
    let invoke = render_invoke("f", &args);
    round_trip(
        "arguments-key",
        &render_calls(&[invoke]),
        &[("f".to_string(), args)],
    );
}

/// A tool with no parameters renders the reference's `>\n\n</` invoke — no
/// parameter elements at all — and parses back as a complete call whose
/// arguments object is empty.
#[test]
fn a_zero_parameter_invoke_round_trips() {
    let invoke = render_invoke("ping", &serde_json::json!({}));
    round_trip(
        "zero-param",
        &render_calls(&[invoke]),
        &[("ping".to_string(), serde_json::json!({}))],
    );
}

/// A stream cut inside the invoke's name announces no call at all; one cut
/// inside a parameter closes partial with the completed parameters only, and
/// never invents arguments.
#[test]
fn truncation_never_announces_a_ghost_call() {
    let cut_name = "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_wea";
    let (_, _, calls) = outcome(&parse(cut_name, ReasoningIntent::Off));
    assert!(calls.is_empty(), "a cut name announces nothing");

    let cut_value = concat!(
        "\n\n<｜DSML｜tool_calls>\n",
        "<｜DSML｜invoke name=\"get_weather\">\n",
        "<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>\n",
        "<｜DSML｜parameter name=\"city\" string=\"true\">Par"
    );
    let (_, _, calls) = outcome(&parse(cut_value, ReasoningIntent::Off));
    assert_eq!(calls.len(), 1);
    assert!(calls[0].2, "the open parameter makes the call partial");
    assert_eq!(
        calls[0].1,
        serde_json::json!({"days": 3}),
        "completed parameters survive, the cut one does not"
    );
}

/// A bare invoke with no calls block around it, and an orphan block close,
/// are content — never a call.
#[test]
fn unwrapped_invokes_and_orphan_closers_stay_content() {
    let text = "Use f.\n\n<｜DSML｜invoke name=\"f\">\n\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let (_, content, calls) = outcome(&parse(text, ReasoningIntent::Off));
    assert!(calls.is_empty(), "no wrapper, no call");
    assert_eq!(content, text, "the bytes are content verbatim");
}

/// The walker recovers a whole invoke at its close, so the concatenated
/// deltas equal the whole call's arguments.
#[test]
fn the_args_deltas_sum_to_the_whole_parse() {
    let invoke = render_invoke("get_weather", &weather("Paris", 3));
    let events = parse(&render_calls(&[invoke]), ReasoningIntent::Off);
    let deltas = testing::args_of(&events);
    assert_eq!(deltas, r#"{"city":"Paris","days":3}"#);
}

/// With `exit_on_call_markers: false` (the shipped setting): a calls block
/// the model quotes inside its thinking stays reasoning — never a call,
/// never content.
#[test]
fn a_calls_block_inside_reasoning_stays_reasoning() {
    let quoted = render_calls(&[render_invoke("get_weather", &weather("Paris", 3))]);
    let text = format!("{OPEN_TEXT}Check: {quoted} then done.{CLOSE_TEXT}Answer.");
    let (reasoning, content, calls) = outcome(&parse(&text, ReasoningIntent::On));
    assert!(
        calls.is_empty(),
        "DSML inside the channel is thought text, not a call"
    );
    assert!(
        reasoning.contains(&quoted),
        "the quoted block stays in the channel"
    );
    assert_eq!(content, "Answer.");
}

/// A `think` open marker the channel already closed on is the answer's
/// text, never a reopened channel, even delivered as its token id: the
/// reading routes everything after it as it is, so the calls the answer
/// carries stay calls and the prose stays content. A reopened channel
/// would swallow both behind the id.
#[test]
fn a_post_close_open_id_is_answer_text_not_a_reopened_channel() {
    let call = render_calls(&[render_invoke("get_weather", &weather("Paris", 3))]);
    let text = format!("{OPEN_TEXT}Think.{CLOSE_TEXT}Wrap it in {OPEN_TEXT} tags.\n\n{call}");
    let (reasoning, content, calls) = outcome(&parse(&text, ReasoningIntent::On));
    assert_eq!(reasoning, "Think.", "only the first block is reasoning");
    assert!(
        content.contains("Wrap it in "),
        "the prose after the stray open stays content: {content:?}"
    );
    assert_eq!(
        calls.len(),
        1,
        "the call the answer carries stays a call: {calls:?}"
    );
}

/// The twin of the `exit_on_call_markers: false` test: with `true` the same
/// generation does surface the call — the flag is live, not decorative.
/// Sabotage variant of the shipped document, proved here by inverting the
/// one field.
#[test]
fn the_exit_on_call_markers_flag_is_live() {
    let sabotaged = DEEPSEEK_V4.replace(
        "\"exit_on_call_markers\": false",
        "\"exit_on_call_markers\": true",
    );
    assert_ne!(
        sabotaged, DEEPSEEK_V4,
        "the sabotage must change the document"
    );
    let spec = spec_from_json(&sabotaged).expect("the inverted document is valid");
    let quoted = render_calls(&[render_invoke("get_weather", &weather("Paris", 3))]);
    let text = format!("{OPEN_TEXT}Check: {quoted} then done.{CLOSE_TEXT}Answer.");
    let pieces = token_pieces(&text, false);
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: TOOLS,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::On,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the inverted document plans");
    let parser = parser_for(&spec, &constraints.seed).expect("the inverted document parses");
    let events = testing::run(parser, &pieces);
    let (_, _, calls) = outcome(&events);
    assert_eq!(
        calls.len(),
        1,
        "the inverted flag lets the block close the channel"
    );
}

/// A one-megabyte `string="true"` value streamed one byte per piece stays
/// inside a time bound — the walker resumes its scan from the last settled
/// offset rather than rescanning from zero.
#[test]
fn a_megabyte_value_streams_within_a_time_bound() {
    let value = "a".repeat(1_048_576);
    let text = format!(
        "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\
<｜DSML｜parameter name=\"blob\" string=\"true\">{value}</｜DSML｜parameter>\
\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>"
    );
    let start = Instant::now();
    let events = parse(&text, ReasoningIntent::Off);
    let elapsed = start.elapsed();
    assert!(
        elapsed.as_secs() < 30,
        "1 MB took {elapsed:?} — quadratic rescan?"
    );
    let (_, _, calls) = outcome(&events);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].1["blob"].as_str().map(str::len), Some(1_048_576));
}

/// B1: the markers are id-delivered but non-special, so a close id the
/// model writes *after* its channel closed is the text it spells — a
/// stray close tag in an answer reaches the client as that tag's own
/// text, not as some substitute spelling and not as nothing. The gate
/// re-spells it; the inner walker drops ids, so the spelling must be
/// restored before the piece reaches it.
#[test]
fn a_post_close_marker_id_surfaces_as_its_text() {
    let spec = spec_from_json(DEEPSEEK_V4).expect("the shipped document is valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: TOOLS,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::On,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request");
    let parser = parser_for(&spec, &constraints.seed).expect("the shipped document parses");
    let pieces = vec![
        Piece::Special { id: TokenId(MIND) },
        Piece::Text {
            text: "thought".to_string(),
        },
        Piece::Special {
            id: TokenId(MIND_CLOSE),
        },
        Piece::Text {
            text: "A".to_string(),
        },
        Piece::Special {
            id: TokenId(MIND_CLOSE),
        },
        Piece::Text {
            text: "B".to_string(),
        },
    ];
    let events = testing::run(parser, &pieces);
    let (reasoning, content, calls) = outcome(&events);
    assert_eq!(reasoning, "thought");
    assert!(calls.is_empty());
    let expected = format!("A{CLOSE_TEXT}B");
    assert_eq!(
        content, expected,
        "the stray close id is the text it spells"
    );
}

/// A stream cut inside a parameter head, between the prefix and its
/// `string=` attribute, must not cost the parameters that did close. The
/// unfinished head stays out of the body, so the decoder reads the
/// completed element and the call ends partial with real arguments.
#[test]
fn a_cut_in_a_parameter_head_keeps_the_completed_parameters() {
    let spec = spec_from_json(DEEPSEEK_V4).expect("the shipped document is valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: TOOLS,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Off,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request");
    let parser = parser_for(&spec, &constraints.seed).expect("the shipped document parses");
    // One complete parameter, then the stream cut inside the second's head:
    // the invoke's own close never arrives.
    let done = render_param("city", &Value::String("Paris".to_string()));
    let text = format!(
        "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n{done}\
\n<｜DSML｜parameter name=\"second\" string=\"tru"
    );
    let events = testing::run(parser, &token_pieces(&text, true));
    let (_, _, calls) = outcome(&events);
    assert_eq!(calls.len(), 1, "the invoke stays one call");
    assert_eq!(calls[0].0, "get_weather");
    assert_eq!(
        calls[0].1["city"], "Paris",
        "the completed parameter survives"
    );
    assert!(calls[0].2, "the call ends partial");
}

/// A stream cut inside the invoke's own close must not cost the
/// parameters either. The unfinished close is frame text, never a
/// parameter head, so it must not reach the body as one — the decoder
/// would drop everything it had decoded if it mistook it.
#[test]
fn a_cut_in_the_invoke_close_keeps_the_arguments() {
    let spec = spec_from_json(DEEPSEEK_V4).expect("the shipped document is valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: TOOLS,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Off,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request");
    let parser = parser_for(&spec, &constraints.seed).expect("the shipped document parses");
    let args = serde_json::json!({"city": "Paris", "days": 3});
    // The invoke's close arrives only partially: the call never finishes.
    let body = render_invoke("get_weather", &args);
    let cut = &body[..body.len() - "</｜DSML｜invoke>".len()];
    let text = format!("\n\n<｜DSML｜tool_calls>\n{cut}</｜DSML｜inv");
    let events = testing::run(parser, &token_pieces(&text, true));
    let (_, _, calls) = outcome(&events);
    assert_eq!(calls.len(), 1, "the invoke stays one call");
    assert_eq!(calls[0].0, "get_weather");
    assert_eq!(calls[0].1, args, "both arguments decode");
    assert!(calls[0].2, "the call ends partial");
}

/// A parameter that never got its `string` attribute is malformed, and
/// the malformed one is the parameter itself — not the run of parameters
/// after it. The head search must stay inside the element, so the next
/// parameter decodes on its own (vLLM's reader swallows it: its head scan
/// runs on, finds the *next* parameter's `string="`, and frames both as
/// one unreadable value).
#[test]
fn a_parameter_missing_its_string_attribute_costs_only_itself() {
    let args = serde_json::json!({"b": "x"});
    let text = format!(
        "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\
\n<｜DSML｜parameter name=\"a\">value</｜DSML｜parameter>\
\n{}</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        render_param("b", &Value::String("x".to_string()))
    );
    let events = parse(&text, ReasoningIntent::Off);
    let (_, _, calls) = outcome(&events);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, "get_weather");
    assert_eq!(calls[0].1, args, "b survives a's malformed head");
    assert!(calls[0].2, "a is missing: the call is partial");
}

/// Prose the model starts writing inside a calls block — with no
/// further invoke and no block end — is the turn's content, not frame
/// text to drop at `finish`. The walker must surface it rather than
/// discarding its buffer, and hold back only what could still grow into
/// a marker, so a long tail neither grows the buffer without bound nor
/// costs a rescan per byte.
#[test]
fn prose_inside_an_unfinished_calls_block_is_content() {
    let text = format!(
        "\n\n<｜DSML｜tool_calls>\n{}\
\nThe answer is 42, but the block never closes and the prose runs on.",
        render_invoke("get_weather", &serde_json::json!({"city": "Paris"}))
    );
    let events = parse(&text, ReasoningIntent::Off);
    let (_, content, calls) = outcome(&events);
    assert_eq!(calls.len(), 1, "the completed call still surfaces");
    assert_eq!(
        content, "The answer is 42, but the block never closes and the prose runs on.",
        "the prose is content, not dropped frame text"
    );
}

#[test]
fn prose_whitespace_survives_every_split_and_a_following_frame() {
    let args = serde_json::json!({"city": "Paris"});
    let invoke = render_invoke("get_weather", &args);
    for prose in ["The answer is 42 \t\n  ", "A  B\tC\nD \r\n", "café λ \t"] {
        for (tail, call_count) in [
            (String::new(), 1),
            ("</｜DSML｜tool_calls>".to_string(), 1),
            (format!("{invoke}\n</｜DSML｜tool_calls>"), 2),
        ] {
            let text = format!("\n\n<｜DSML｜tool_calls>\n{invoke}\n{prose}{tail}");
            let (_, content, calls) = outcome(&parse_at_every_split(&text));
            assert_eq!(content, prose);
            assert_eq!(
                calls,
                vec![("get_weather".to_string(), args.clone(), false); call_count]
            );
        }
    }
}

#[test]
fn unfinished_frame_prefixes_in_prose_survive_eos() {
    let args = serde_json::json!({"city": "Paris"});
    let invoke = render_invoke("get_weather", &args);
    for suffix in [
        "<",
        "</",
        "<｜DSML｜inv",
        "<｜DSML｜invoke name=",
        "</｜DSML｜inv",
        "</｜DSML｜tool_cal",
    ] {
        let prose = format!("The answer is 42 \t{suffix}");
        let text = format!("\n\n<｜DSML｜tool_calls>\n{invoke}\n{prose}");
        let (_, content, calls) = outcome(&parse_at_every_split(&text));
        assert_eq!(content, prose);
        assert_eq!(calls, [("get_weather".to_string(), args.clone(), false)]);
    }
}

#[test]
fn a_calls_block_without_an_invoke_keeps_its_prose_at_eos() {
    let prose = "No callable function. \n</｜DSML｜tool_cal";
    let text = format!("\n\n<｜DSML｜tool_calls>\n \t{prose}");
    let (_, content, calls) = outcome(&parse_at_every_split(&text));
    assert_eq!(content, prose);
    assert!(calls.is_empty());
}

#[test]
fn prose_between_parameters_preserves_whitespace_and_completed_arguments() {
    let args = serde_json::json!({"city": "Paris", "days": 3});
    let city = render_param("city", &args["city"]);
    let days = render_param("days", &args["days"]);
    for close in ["", "</｜DSML｜invoke>\n</｜DSML｜tool_calls>"] {
        let text = format!(
            "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n{city}\nFirst note \t\n{days}\nSecond note \t{close}"
        );
        let (_, content, calls) = outcome(&parse_at_every_split(&text));
        assert_eq!(content, "First note \t\nSecond note \t");
        assert_eq!(
            calls,
            [("get_weather".to_string(), args.clone(), close.is_empty())]
        );
    }
}

#[test]
fn a_long_whitespace_seam_stays_bounded_before_prose() {
    let text = format!("\n\n<｜DSML｜tool_calls>{}Done \t", " \n\t".repeat(100_000));
    let start = Instant::now();
    let (_, content, calls) = outcome(&parse(&text, ReasoningIntent::Off));
    let elapsed = start.elapsed();
    assert!(elapsed.as_secs() < 30, "a long seam took {elapsed:?}");
    assert_eq!(content, "Done \t");
    assert!(calls.is_empty());
}

/// The same tail, but long: a megabyte of prose inside an unfinished
/// block streams within a time bound. An unbounded buffer rescanned from
/// zero per piece is quadratic; a settled-bytes drain is not.
#[test]
fn a_megabyte_of_prose_in_an_unfinished_block_streams_within_a_time_bound() {
    let prose = "The model keeps talking. ".repeat(43_000);
    let text = format!(
        "\n\n<｜DSML｜tool_calls>\n{}\
\n{prose}",
        render_invoke("get_weather", &serde_json::json!({"city": "Paris"}))
    );
    let start = Instant::now();
    let events = parse(&text, ReasoningIntent::Off);
    let elapsed = start.elapsed();
    assert!(
        elapsed.as_secs() < 30,
        "1 MB took {elapsed:?} — quadratic rescan?"
    );
    let (_, content, calls) = outcome(&events);
    assert_eq!(calls.len(), 1);
    assert_eq!(content, prose, "the whole tail is content");
}

const VECTORS: [(&str, &str); 3] = [
    (
        include_str!("../testdata/deepseek_v4/test_input_1.json"),
        include_str!("../testdata/deepseek_v4/test_output_1.txt"),
    ),
    (
        include_str!("../testdata/deepseek_v4/test_input_2.json"),
        include_str!("../testdata/deepseek_v4/test_output_2.txt"),
    ),
    (
        include_str!("../testdata/deepseek_v4/test_input_3.json"),
        include_str!("../testdata/deepseek_v4/test_output_3.txt"),
    ),
];

/// A vector's assistant messages, whether its messages sit under `messages`
/// or are the document itself.
fn assistant_messages(input: &str) -> Vec<Value> {
    let input: Value = serde_json::from_str(input).expect("a vector is JSON");
    let messages = input.get("messages").unwrap_or(&input);
    messages
        .as_array()
        .expect("a message list")
        .iter()
        .filter(|message| message["role"] == "assistant")
        .cloned()
        .collect()
}

/// Each assistant turn of a rendered prompt, without its terminator: the
/// turn after a thinking prompt (`<think>` prefilled, so the generation
/// starts inside the channel) or after a chat prompt (`</think>` prefilled).
fn assistant_turns(output: &str) -> Vec<(ReasoningIntent, &str)> {
    output
        .split("<｜Assistant｜>")
        .skip(1)
        .map(|turn| {
            let turn = &turn[..turn.find("<｜end▁of▁sentence｜>").unwrap_or(turn.len())];
            match turn.strip_prefix(OPEN_TEXT) {
                Some(rest) => (ReasoningIntent::On, rest),
                None => (
                    ReasoningIntent::Off,
                    turn.strip_prefix(CLOSE_TEXT).expect("a chat turn"),
                ),
            }
        })
        .collect()
}

/// Feeds a turn the way the engine does after a prefilled prompt: the
/// reasoning starts open, so the opener is not in the generation.
fn parse_turn(text: &str, intent: ReasoningIntent) -> Vec<Event> {
    let pieces = |streamed| {
        let mut pieces = token_pieces(text, streamed);
        pieces.push(Piece::Special { id: TokenId(1) });
        pieces
    };
    let whole = parse_pieces(&pieces(false), intent);
    assert_eq!(
        outcome(&whole),
        outcome(&parse_pieces(&pieces(true), intent)),
        "whole and per-character readings assemble differently"
    );
    whole
}

#[test]
fn every_official_assistant_turn_parses_back_to_its_message() {
    let mut turns = 0;
    let mut calls = 0;
    for (input, output) in VECTORS {
        let messages = assistant_messages(input);
        let rendered = assistant_turns(output);
        assert_eq!(
            rendered.len(),
            messages.len(),
            "one rendered turn per message"
        );
        for ((intent, text), message) in rendered.into_iter().zip(&messages) {
            let (reasoning, content, parsed) = outcome(&parse_turn(text, intent));
            // A chat turn's reasoning was dropped from the prompt, so the
            // generation carries none.
            let want_reasoning = match intent {
                ReasoningIntent::On => message["reasoning_content"].as_str().unwrap_or_default(),
                _ => "",
            };
            assert_eq!(reasoning, want_reasoning, "{text:?}");
            assert_eq!(
                content,
                message["content"].as_str().unwrap_or_default(),
                "{text:?}"
            );
            let want: Vec<(String, Value, bool)> = message["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|call| {
                    let arguments = call["function"]["arguments"].as_str().expect("JSON text");
                    (
                        call["function"]["name"]
                            .as_str()
                            .expect("a name")
                            .to_string(),
                        serde_json::from_str(arguments).expect("the arguments are JSON"),
                        false,
                    )
                })
                .collect();
            assert_eq!(parsed, want, "{text:?}");
            turns += 1;
            calls += want.len();
        }
    }
    assert_eq!(
        (turns, calls),
        (6, 2),
        "vectors 1-3 render six turns, two with a call"
    );
}

/// The two DSML spellings never read each other's calls: V4.1's spaced
/// block is content here, and the 0731 block is content under V4.1.
#[test]
fn the_v41_and_v4_blocks_are_content_under_each_others_document() {
    let v4 = render_calls(&[render_invoke("get_weather", &weather("Paris", 3))]);
    let v41 = v4
        .replace("｜DSML｜tool_calls", "｜DSML｜ calls")
        .replace("｜DSML｜invoke", "｜DSML｜ invoke")
        .replace("｜DSML｜parameter", "｜DSML｜ parameter");
    let (_, content, calls) = outcome(&parse(&v41, ReasoningIntent::Off));
    assert!(calls.is_empty());
    assert_eq!(content, v41);

    let spec = spec_from_json(DEEPSEEK_V41).expect("the shipped V4.1 document is valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: TOOLS,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Off,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request");
    let parser = parser_for(&spec, &constraints.seed).expect("the V4.1 document parses");
    let (_, content, calls) = outcome(&testing::run(parser, &token_pieces(&v4, false)));
    assert!(calls.is_empty());
    assert_eq!(content, v4);
}
