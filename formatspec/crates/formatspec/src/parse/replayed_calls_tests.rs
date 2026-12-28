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

//! The calls a model replays after it closes its reasoning a second time
//! (AGENT-923), on every shipped spec whose surface the rule applies to.
//!
//! Asked to repeat calls from its history, a reasoning model can quote the
//! turn it is about to write inside its reasoning, the close included. That
//! close ends the reasoning, the quote is served as the calls, and the model
//! then writes the close again and makes the same calls a second time. Each
//! surface below writes that response in its own markup and reads it whole and
//! one character at a time, the way a host commits it: every marker the
//! document delivers by id arrives as its token, everything else as text. Each
//! reading is compared with the same parser built without the rule.

use formatspec_wire::TokenId;
use serde_json::{Value, json};

use super::parser_without_replay;
use crate::{
    ConstraintRequest, FormatSpec, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice,
    events::{Event, Piece, testing::run},
    marker_ids, parser_for, plan_constraints, spec_from_json, specs,
};

const TOOLS: &str = r#"[
  {"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
    "properties":{"city":{"type":"string"},"units":{"type":"string","enum":["c","f"]}},
    "required":["city"]}}},
  {"type":"function","function":{"name":"get_time","parameters":{"type":"object",
    "properties":{"zone":{"type":"string"}},"required":["zone"]}}},
  {"type":"function","function":{"name":"note","parameters":{"type":"object",
    "properties":{"text":{"type":"string"}},"required":["text"]}}}
]"#;

/// Around text that a host commits as plain tokens even where it spells a
/// marker: a value that quotes the reasoning close is the model's text, not
/// the close's token.
const RAW: char = '\u{e000}';

/// One call: its name and its string arguments, in order.
type Call<'a> = (&'a str, &'a [(&'a str, &'a str)]);

/// How one shipped spec writes a turn.
struct Surface {
    key: &'static str,
    intent: ReasoningIntent,
    /// What the model writes before its reasoning text.
    lead: &'static str,
    /// The reasoning close, and what the template writes after it.
    close: &'static str,
    after_close: &'static str,
    /// The calls of one turn, as the template renders them.
    block: fn(&[Call<'_>]) -> String,
    /// What ends the turn.
    tail: &'static str,
}

fn function_tag(calls: &[Call<'_>], ws: &str) -> String {
    let mut out = String::new();
    for (name, args) in calls {
        out.push_str(&format!("<tool_call>{ws}<function={name}>{ws}"));
        for (key, value) in *args {
            out.push_str(&format!("<parameter={key}>{ws}{value}{ws}</parameter>{ws}"));
        }
        out.push_str(&format!("</function>{ws}</tool_call>{ws}"));
    }
    out
}

fn dsml(calls: &[Call<'_>], tag: &str, space: &str) -> String {
    let invokes: Vec<String> = calls
        .iter()
        .map(|(name, args)| {
            let params: Vec<String> = args
                .iter()
                .map(|(key, value)| {
                    format!(
                        "<｜DSML｜{space}parameter name=\"{key}\" string=\"true\">{value}</｜DSML｜{space}parameter>"
                    )
                })
                .collect();
            format!(
                "<｜DSML｜{space}invoke name=\"{name}\">\n{}\n</｜DSML｜{space}invoke>",
                params.join("\n")
            )
        })
        .collect();
    format!(
        "\n\n<｜DSML｜{space}{tag}>\n{}\n</｜DSML｜{space}{tag}>",
        invokes.join("\n")
    )
}

fn glm(calls: &[Call<'_>], suffix: &str) -> String {
    let mut out = String::new();
    for (name, args) in calls {
        out.push_str(&format!("<tool_call{suffix}>{name}"));
        for (key, value) in *args {
            out.push_str(&format!(
                "<arg_key{suffix}>{key}</arg_key{suffix}><arg_value{suffix}>{value}</arg_value{suffix}>"
            ));
        }
        out.push_str(&format!("</tool_call{suffix}>"));
    }
    out
}

fn minimax_m3(calls: &[Call<'_>]) -> String {
    const NS: &str = "]<]minimax[>[";
    let mut out = format!("{NS}<tool_call>\n");
    for (name, args) in calls {
        out.push_str(&format!("{NS}<invoke name=\"{name}\">"));
        for (key, value) in *args {
            out.push_str(&format!("{NS}<{key}>{value}{NS}</{key}>"));
        }
        out.push_str(&format!("{NS}</invoke>\n"));
    }
    out.push_str(&format!("{NS}</tool_call>"));
    out
}

fn gemma4(calls: &[Call<'_>]) -> String {
    let mut out = String::new();
    for (name, args) in calls {
        let pairs: Vec<String> = args
            .iter()
            .map(|(key, value)| format!("{key}:<|\"|>{value}<|\"|>"))
            .collect();
        out.push_str(&format!(
            "<|tool_call>call:{name}{{{}}}<tool_call|>",
            pairs.join(",")
        ));
    }
    out
}

fn mistral_large4(calls: &[Call<'_>]) -> String {
    let mut out = String::new();
    for (name, args) in calls {
        let object: serde_json::Map<String, Value> = args
            .iter()
            .map(|(key, value)| ((*key).to_string(), json!(value)))
            .collect();
        out.push_str(&format!(
            "[TOOL_CALLS]{name}[ARGS]{}",
            Value::Object(object)
        ));
    }
    out
}

fn ergo(calls: &[Call<'_>]) -> String {
    let mut out = String::new();
    for (name, args) in calls {
        let arguments: serde_json::Map<String, Value> = args
            .iter()
            .map(|(key, value)| ((*key).to_string(), json!(value)))
            .collect();
        out.push_str(&format!(
            "<ctrl3>{}<ctrl4>",
            json!({"name": name, "arguments": arguments})
        ));
    }
    out
}

const SURFACES: &[Surface] = &[
    Surface {
        key: "qwen3_5",
        intent: ReasoningIntent::On,
        lead: "",
        close: "</think>",
        after_close: "\n\n",
        block: |calls| function_tag(calls, "\n"),
        tail: "",
    },
    Surface {
        key: "nemotron_3_5",
        intent: ReasoningIntent::On,
        lead: "",
        close: "</think>",
        after_close: "\n",
        block: |calls| function_tag(calls, "\n"),
        tail: "",
    },
    Surface {
        key: "lfm3",
        intent: ReasoningIntent::On,
        lead: "",
        close: "</think>",
        after_close: "",
        block: |calls| function_tag(calls, "\n"),
        tail: "",
    },
    Surface {
        key: "mimo_v2",
        intent: ReasoningIntent::On,
        lead: "<think>",
        close: "</think>",
        after_close: "",
        block: |calls| function_tag(calls, ""),
        tail: "",
    },
    Surface {
        key: "deepseek_v41",
        intent: ReasoningIntent::On,
        lead: "",
        close: "</think>",
        after_close: "",
        block: |calls| dsml(calls, "calls", " "),
        tail: "",
    },
    Surface {
        key: "deepseek_v4",
        intent: ReasoningIntent::On,
        lead: "",
        close: "</think>",
        after_close: "",
        block: |calls| dsml(calls, "tool_calls", ""),
        tail: "",
    },
    Surface {
        key: "glm5_3",
        intent: ReasoningIntent::On,
        lead: "",
        close: "</think>",
        after_close: "",
        block: |calls| glm(calls, ""),
        tail: "",
    },
    Surface {
        key: "laguna",
        intent: ReasoningIntent::On,
        lead: "",
        close: "</think>",
        after_close: "",
        block: |calls| glm(calls, ""),
        tail: "",
    },
    Surface {
        key: "hy_v4",
        intent: ReasoningIntent::On,
        lead: "",
        close: "</think:opensource>",
        after_close: "",
        block: |calls| {
            format!(
                "<tool_calls:opensource>{}</tool_calls:opensource>",
                glm(calls, ":opensource")
            )
        },
        tail: "",
    },
    Surface {
        key: "minimax_m3",
        intent: ReasoningIntent::On,
        lead: "",
        close: "</mm:think>",
        after_close: "",
        block: minimax_m3,
        tail: "",
    },
    Surface {
        key: "minimax_m4",
        intent: ReasoningIntent::On,
        lead: "",
        close: "</mm:think>",
        after_close: "",
        block: minimax_m3,
        tail: "",
    },
    Surface {
        key: "gemma4",
        intent: ReasoningIntent::On,
        lead: "thought\n",
        close: "<channel|>",
        after_close: "",
        block: gemma4,
        tail: "",
    },
    Surface {
        key: "mistral_large4",
        intent: ReasoningIntent::On,
        lead: "[THINK]",
        close: "[/THINK]",
        after_close: "",
        block: mistral_large4,
        tail: "</s>",
    },
    Surface {
        key: "ergo",
        intent: ReasoningIntent::On,
        lead: "",
        close: "<ctrl2>",
        after_close: "",
        block: ergo,
        tail: "<ctrl100>",
    },
];

fn document(key: &str) -> &'static str {
    specs::ALL
        .iter()
        .find_map(|(k, document)| (*k == key).then_some(*document))
        .unwrap_or_else(|| panic!("{key} is a shipped spec"))
}

fn spec_of(key: &str) -> FormatSpec {
    spec_from_json(document(key)).expect("a shipped spec is valid")
}

/// The marker ids the host classifies, longest spelling first, read from the
/// document the way `shipped_spec_goldens` reads them.
fn id_markers(key: &str, spec: &FormatSpec) -> Vec<(String, u32)> {
    fn walk(value: &Value, out: &mut Vec<(String, u32)>) {
        match value {
            Value::Object(map) => {
                if let (Some(id), Some(text)) = (
                    map.get("id").and_then(Value::as_u64),
                    map.get("text").and_then(Value::as_str),
                ) {
                    out.push((text.to_string(), u32::try_from(id).expect("u32 id")));
                }
                map.values().for_each(|v| walk(v, out));
            }
            Value::Array(list) => list.iter().for_each(|v| walk(v, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk(
        &serde_json::from_str(document(key)).expect("a shipped spec is JSON"),
        &mut out,
    );
    let classified = marker_ids(spec);
    out.retain(|(_, id)| classified.contains(id));
    out.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.cmp(b)));
    out.dedup();
    out
}

/// The pieces a host commits for `text`: each id marker as its token, the text
/// between as one piece or one piece per character. Text between two [`RAW`]s
/// is plain text whatever it spells.
fn pieces(text: &str, markers: &[(String, u32)], streamed: bool) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut run = String::new();
    let flush = |run: &mut String, out: &mut Vec<Piece>| {
        if !run.is_empty() {
            out.push(Piece::Text {
                text: std::mem::take(run),
            });
        }
    };
    let mut raw = false;
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if c == RAW {
            raw = !raw;
            rest = &rest[c.len_utf8()..];
            continue;
        }
        if !raw
            && let Some((spelling, id)) = markers.iter().find(|(s, _)| rest.starts_with(s.as_str()))
        {
            flush(&mut run, &mut out);
            out.push(Piece::Special { id: TokenId(*id) });
            rest = &rest[spelling.len()..];
            continue;
        }
        run.push(c);
        if streamed {
            flush(&mut run, &mut out);
        }
        rest = &rest[c.len_utf8()..];
    }
    flush(&mut run, &mut out);
    out
}

/// What a client assembles from the events: the reasoning, the content, and
/// every call as its index, name, arguments (as JSON when they parse) and
/// whether it closed partial.
#[derive(Debug, PartialEq)]
struct Read {
    reasoning: String,
    content: String,
    calls: Vec<(u32, String, Value, bool)>,
}

fn assemble(events: &[Event]) -> Read {
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut calls: Vec<(u32, String, String, bool)> = Vec::new();
    for event in events {
        match event {
            Event::ReasoningDelta { text } => reasoning.push_str(text),
            Event::ContentDelta { text } => content.push_str(text),
            Event::ToolCallStart { index } => {
                calls.push((index.0, String::new(), String::new(), true));
            }
            Event::ToolCallName { index, name } => {
                let call = calls.last_mut().expect("a name follows its start");
                assert_eq!(call.0, index.0);
                call.1.push_str(name);
            }
            Event::ToolCallArgsDelta { index, text } => {
                let call = calls.last_mut().expect("args follow their start");
                assert_eq!(call.0, index.0);
                call.2.push_str(text);
            }
            Event::ToolCallEnd { index, partial } => {
                let call = calls.last_mut().expect("an end follows its start");
                assert_eq!(call.0, index.0);
                call.3 = *partial;
            }
            _ => {}
        }
    }
    Read {
        reasoning,
        content,
        calls: calls
            .into_iter()
            .map(|(index, name, args, partial)| {
                let args = serde_json::from_str(&args).unwrap_or(Value::String(args));
                (index, name, args, partial)
            })
            .collect(),
    }
}

/// Reads `text` for an `auto` request over [`TOOLS`], with the rule
/// (`rule`) or without it, whole and one character at a time. Both readings
/// must assemble to the same message; that message is returned.
fn read_with(surface: &Surface, text: &str, rule: bool) -> Read {
    read_ways(surface, TOOLS, text, rule, false)
}

/// Reads `text` for an `auto` request over `tools`, with the rule (`rule`) or
/// without it, whole and one character at a time, and, with `every_split`,
/// also cut in two at every character of every text piece. Every reading must
/// assemble to the same message; that message is returned.
fn read_ways(surface: &Surface, tools: &str, text: &str, rule: bool, every_split: bool) -> Read {
    let spec = spec_of(surface.key);
    let planned = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: tools,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: surface.intent,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .unwrap_or_else(|error| panic!("{}: the request plans: {error:?}", surface.key));
    let markers = id_markers(surface.key, &spec);
    let read = |streamed| {
        let parser = if rule {
            parser_for(&spec, &planned.seed)
        } else {
            parser_without_replay(&spec, &planned.seed)
        }
        .expect("a shipped spec has a parser");
        assemble(&run(parser, &pieces(text, &markers, streamed)))
    };
    let whole = read(false);
    assert_eq!(
        read(true),
        whole,
        "{}: streamed one character at a time, the message differs\n{text:?}",
        surface.key
    );
    if every_split {
        let parts = pieces(text, &markers, false);
        for (at, piece) in parts.iter().enumerate() {
            let Piece::Text { text: piece_text } = piece else {
                continue;
            };
            for (cut, _) in piece_text.char_indices().skip(1) {
                let mut split = parts[..at].to_vec();
                split.push(Piece::Text {
                    text: piece_text[..cut].to_string(),
                });
                split.push(Piece::Text {
                    text: piece_text[cut..].to_string(),
                });
                split.extend_from_slice(&parts[at + 1..]);
                let parser = if rule {
                    parser_for(&spec, &planned.seed)
                } else {
                    parser_without_replay(&spec, &planned.seed)
                }
                .expect("a shipped spec has a parser");
                assert_eq!(
                    assemble(&run(parser, &split)),
                    whole,
                    "{}: cut at {:?}|{:?}, the message differs\n{text:?}",
                    surface.key,
                    &piece_text[..cut],
                    &piece_text[cut..],
                );
            }
        }
    }
    whole
}

fn read(surface: &Surface, text: &str) -> Read {
    read_with(surface, text, true)
}

fn without_rule(surface: &Surface, text: &str) -> Read {
    read_with(surface, text, false)
}

fn weather<'a>() -> Call<'a> {
    ("get_weather", &[("city", "Paris"), ("units", "c")])
}

fn time<'a>() -> Call<'a> {
    ("get_time", &[("zone", "Europe/Paris")])
}

fn tokyo<'a>() -> Call<'a> {
    ("get_weather", &[("city", "Tokyo")])
}

fn expected(calls: &[Call<'_>]) -> Vec<(u32, String, Value, bool)> {
    calls
        .iter()
        .zip(0..)
        .map(|((name, args), index)| {
            let object: serde_json::Map<String, Value> = args
                .iter()
                .map(|(key, value)| ((*key).to_string(), json!(value.replace(RAW, ""))))
                .collect();
            (index, (*name).to_string(), Value::Object(object), false)
        })
        .collect()
}

/// The reasoning's tail between the quoted calls and the second close.
const TAIL: &str = "...Thus final answer.";

/// What the model writes after the second close, before its calls again.
const AGAIN: &str = "Here they are again.";

/// The response: reasoning that quotes the calls and closes, the quoted calls,
/// the reasoning's tail, a second close, `lead_in` and `again`.
fn replay_with(surface: &Surface, first: &[Call<'_>], lead_in: &str, again: &[Call<'_>]) -> String {
    let (lead, close, after, tail) = (
        surface.lead,
        surface.close,
        surface.after_close,
        surface.tail,
    );
    format!(
        "{lead}The user wants the same calls. The previous output used:\n\n{close}{after}{}\
         {TAIL}{close}{after}{lead_in}{}{tail}",
        (surface.block)(first),
        (surface.block)(again),
    )
}

fn replay(surface: &Surface, first: &[Call<'_>], again: &[Call<'_>]) -> String {
    replay_with(surface, first, "", again)
}

/// A response that closes its reasoning once.
fn single_close(surface: &Surface, calls: &[Call<'_>]) -> String {
    format!(
        "{}Make the calls.{}{}{}{}",
        surface.lead,
        surface.close,
        surface.after_close,
        (surface.block)(calls),
        surface.tail
    )
}

/// The surfaces whose walker emits content after a call; every other one
/// drops it whether or not the rule applies.
fn emits_content_after_a_call(key: &str) -> bool {
    matches!(key, "glm5_3" | "laguna" | "gemma4" | "ergo")
}

#[test]
fn every_surface_here_has_the_rule() {
    for (key, document) in specs::ALL {
        let spec = spec_from_json(document).expect("a shipped spec is valid");
        assert_eq!(
            spec.drops_replayed_calls(),
            SURFACES.iter().any(|s| s.key == *key),
            "{key}: a spec with the rule is tested here, and one tested here has it"
        );
    }
}

/// The replay after a second close yields the calls once, at their first
/// indices, and the close reaches the client nowhere.
#[test]
fn a_replay_after_a_second_close_yields_one_set_of_calls() {
    for surface in SURFACES {
        let text = replay(surface, &[weather(), time()], &[weather(), time()]);
        let got = read(surface, &text);
        assert_eq!(
            got.calls,
            expected(&[weather(), time()]),
            "{}: {got:?}",
            surface.key
        );
        assert!(
            !got.content.contains(surface.close) && !got.reasoning.contains(surface.close),
            "{}: {got:?}",
            surface.key
        );
        // Without the rule the same response makes every call twice, so the
        // response does reach the rule on this surface.
        assert_eq!(
            without_rule(surface, &text).calls.len(),
            4,
            "{}",
            surface.key
        );
    }
}

/// After a second close, a call the response did not make yet is kept and
/// takes the next index.
#[test]
fn a_different_call_after_a_second_close_is_kept() {
    for surface in SURFACES {
        let text = replay(surface, &[weather(), time()], &[weather(), tokyo()]);
        let got = read(surface, &text);
        assert_eq!(
            got.calls,
            expected(&[weather(), time(), tokyo()]),
            "{}: {got:?}",
            surface.key
        );
    }
}

/// Content from the second close on is the replay's framing and is dropped:
/// the close and what the model writes before its calls again. The
/// reasoning's tail before the close streamed before the close marked it, so
/// a walker that emits content after a call emits it as it did without the
/// rule; every other walker drops content after a call anyway.
#[test]
fn content_from_a_second_close_on_is_dropped() {
    for surface in SURFACES {
        let text = replay_with(surface, &[weather(), time()], AGAIN, &[weather(), time()]);
        let got = read(surface, &text);
        assert_eq!(
            got.calls,
            expected(&[weather(), time()]),
            "{}: {got:?}",
            surface.key
        );
        let expected_content = if emits_content_after_a_call(surface.key) {
            TAIL
        } else {
            ""
        };
        assert_eq!(got.content, expected_content, "{}: {got:?}", surface.key);
        if emits_content_after_a_call(surface.key) {
            // Without the rule the close and the lead-in were content too.
            let before = without_rule(surface, &text).content;
            assert!(before.contains(AGAIN), "{}: {before:?}", surface.key);
        }
    }
}

/// Mistral Large 4 closes no call with a marker of its own, so the stray
/// `[/THINK]` falls inside the last quoted call, and the reasoning's tail
/// before it was read into that call's arguments. The close ends the call and
/// cuts its arguments after their JSON; the tail and the text up to the next
/// call reach the client nowhere.
#[test]
fn mistral_s_close_ends_the_call_in_flight_and_cuts_its_arguments() {
    let surface = SURFACES
        .iter()
        .find(|s| s.key == "mistral_large4")
        .expect("Mistral is a surface");
    let text = replay_with(surface, &[weather(), time()], AGAIN, &[weather(), time()]);
    let got = read(surface, &text);
    assert_eq!(got.calls, expected(&[weather(), time()]), "{got:?}");
    assert_eq!(got.content, "", "{got:?}");
    // Without the rule the tail is read into the call it follows, which
    // closes partial.
    let before = without_rule(surface, &text);
    assert!(before.calls[1].3, "{before:?}");
    // A response that closes once is read as before: its last call runs to
    // the end of the turn.
    let once = single_close(surface, &[weather(), time()]);
    assert_eq!(read(surface, &once), without_rule(surface, &once));
}

/// A response that closes its reasoning once reads exactly as it does without
/// the rule, identical calls included.
#[test]
fn a_response_without_a_second_close_is_unchanged() {
    for surface in SURFACES {
        for calls in [
            vec![weather(), time()],
            vec![weather(), weather()],
            vec![weather(), time(), weather()],
        ] {
            let text = single_close(surface, &calls);
            let got = read(surface, &text);
            assert_eq!(got, without_rule(surface, &text), "{}", surface.key);
            assert_eq!(got.calls, expected(&calls), "{}: {got:?}", surface.key);
        }
    }
}

/// A value that spells the reasoning close is the value's text: the calls
/// after it are all kept, and the response reads as it does without the rule.
#[test]
fn a_close_inside_a_value_does_not_start_a_replay() {
    for surface in SURFACES {
        let quoted = format!("ends with {RAW}{}{RAW} here", surface.close);
        let args = [("text", quoted.as_str())];
        let calls = [weather(), ("note", &args[..]), weather()];
        let text = single_close(surface, &calls);
        let got = read(surface, &text);
        assert_eq!(got, without_rule(surface, &text), "{}", surface.key);
        assert_eq!(got.calls, expected(&calls), "{}: {got:?}", surface.key);
    }
}

/// A response that closes its reasoning a second time but makes no calls
/// reads as it does without the rule: the rule watches only content after a
/// call, and content before the first call has streamed by the time a second
/// close could show it was the reasoning's.
#[test]
fn a_second_close_without_calls_is_left_alone() {
    for surface in SURFACES {
        let text = format!(
            "{}Quote:{}{}The answer.{}{}It is 4.{}",
            surface.lead,
            surface.close,
            surface.after_close,
            surface.close,
            surface.after_close,
            surface.tail
        );
        assert_eq!(
            read(surface, &text),
            without_rule(surface, &text),
            "{}",
            surface.key
        );
    }
}

/// A second close the model spells as plain text, not as the close's token,
/// still starts the rule, and reads the same whole as one character at a time
/// (`read` asserts that): the text before it reaches the client exactly as it
/// does when the close is a token, and nothing of the close leaks. Mistral is
/// left out: no marker closes its calls, so the text falls inside a call's
/// body, which is never watched.
#[test]
fn a_second_close_spelled_as_text_reads_the_same_whole_and_streamed() {
    for surface in SURFACES.iter().filter(|s| s.key != "mistral_large4") {
        let (lead, close, after) = (surface.lead, surface.close, surface.after_close);
        let text = format!(
            "{lead}The user wants the same calls. The previous output used:\n\n{close}{after}{}\
             {TAIL}{RAW}{close}{RAW}{after}{AGAIN}{}{}",
            (surface.block)(&[weather(), time()]),
            (surface.block)(&[weather(), time()]),
            surface.tail,
        );
        let got = read(surface, &text);
        assert_eq!(
            got.calls,
            expected(&[weather(), time()]),
            "{}: {got:?}",
            surface.key
        );
        let expected_content = if emits_content_after_a_call(surface.key) {
            TAIL
        } else {
            ""
        };
        assert_eq!(got.content, expected_content, "{}: {got:?}", surface.key);
    }
}

/// A close between two parameters of a call is text inside that call's body,
/// where the rule never watches: the call is read whole, as it is without the
/// rule, and the call after it keeps its own index.
#[test]
fn a_close_between_a_call_s_parameters_does_not_start_a_replay() {
    for surface in SURFACES
        .iter()
        .filter(|s| matches!(s.key, "deepseek_v4" | "deepseek_v41"))
    {
        let mut text = single_close(surface, &[weather(), weather(), time()]);
        // Between the second invoke's two parameters.
        let seam = "parameter>\n<";
        let second = text
            .match_indices(seam)
            .nth(1)
            .map(|(at, _)| at + "parameter>\n".len())
            .expect("the second invoke has two parameters");
        text.insert_str(second, &format!("{}\n", surface.close));
        let got = read(surface, &text);
        assert_eq!(got, without_rule(surface, &text), "{}", surface.key);
        assert_eq!(
            got.calls,
            expected(&[weather(), weather(), time()]),
            "{}: {got:?}",
            surface.key
        );
    }
}

/// MiniMax-M3 can close its reasoning a second time between two invokes of
/// one section; the text between invokes is no call, but the close in it
/// still starts the rule.
#[test]
fn a_second_close_between_invokes_of_one_section_starts_a_replay() {
    let surface = SURFACES
        .iter()
        .find(|s| s.key == "minimax_m3")
        .expect("MiniMax-M3 is a surface");
    let block = minimax_m3(&[weather(), time()]);
    let (head, rest) = block.split_at(block.find("</tool_call>").expect("a section end") - 13);
    let again = minimax_m3(&[weather(), time()]);
    let invokes = again
        .split_once("<tool_call>\n")
        .and_then(|(_, rest)| rest.rsplit_once("]<]minimax[>[</tool_call>"))
        .map(|(invokes, _)| invokes)
        .expect("the section holds invokes");
    let text = format!(
        "The user wants the same calls.{close}{head}{TAIL}{close}\n{invokes}{rest}",
        close = surface.close
    );
    let got = read(surface, &text);
    assert_eq!(got.calls, expected(&[weather(), time()]), "{got:?}");
    assert_eq!(without_rule(surface, &text).calls.len(), 4, "{text:?}");
}

/// A close the model writes again right after the real one, with only
/// whitespace between, is the stray close of a quote that ended the reasoning
/// (AGENT-923): it, the whitespace before it and the close's suffix after it
/// are dropped, whole, streamed and cut anywhere, before the calls and before
/// an answer alike. Without the rule it is the answer's text.
#[test]
fn a_close_right_after_the_close_is_dropped() {
    for surface in SURFACES {
        let close = surface.close;
        for between in ["", "\n", "\n\n", " "] {
            for (answer, calls) in [
                (
                    (surface.block)(&[weather(), time()]),
                    vec![weather(), time()],
                ),
                ("It is 4.".to_string(), vec![]),
            ] {
                let text = format!(
                    "{}The previous output used:\n\n```\n{close}{}{between}{close}{}{answer}{}",
                    surface.lead, surface.after_close, surface.after_close, surface.tail
                );
                let got = read_ways(surface, TOOLS, &text, true, true);
                assert_eq!(got.calls, expected(&calls), "{}: {got:?}", surface.key);
                let want = if calls.is_empty() {
                    answer.as_str()
                } else {
                    ""
                };
                assert_eq!(got.content, want, "{}: {text:?}", surface.key);
                assert!(!got.reasoning.contains(close), "{}: {got:?}", surface.key);
                // Without the rule the close is the answer's text, wherever
                // the walker reads it as text: Gemma 4's is a special token
                // that reaches no client anyway.
                if surface.key == "nemotron_3_5" {
                    let before = without_rule(surface, &text);
                    assert!(before.content.contains(close), "{before:?}");
                }
            }
        }
    }
}

/// Text between the two closes is the answer's, and has reached the client by
/// the time the second close could show it was the reasoning's: the close
/// after it stays the text it is, as it does without the rule. So does
/// whitespace after the close before a call, and the close of a response that
/// closes once.
#[test]
fn a_close_after_answer_text_is_left_alone() {
    let nemotron = SURFACES
        .iter()
        .find(|s| s.key == "nemotron_3_5")
        .expect("Nemotron is a surface");
    for surface in SURFACES {
        let close = surface.close;
        let after = surface.after_close;
        let block = (surface.block)(&[weather()]);
        for text in [
            format!(
                "{}Quote.{close}{after}Hmm.{close}{after}{block}{}",
                surface.lead, surface.tail
            ),
            format!(
                "{}Quote.{close}{after}\n\n{block}{}",
                surface.lead, surface.tail
            ),
            format!(
                "{}Quote.{close}{after}  It is 4.{}",
                surface.lead, surface.tail
            ),
        ] {
            let got = read_ways(surface, TOOLS, &text, true, true);
            assert_eq!(
                got,
                without_rule(surface, &text),
                "{}: {text:?}",
                surface.key
            );
        }
    }
    let text = format!(
        "Quote.</think>\nHmm.</think>\n{}",
        function_tag(&[weather()], "\n")
    );
    assert_eq!(read(nemotron, &text).content, "Hmm.</think>\n");
}

/// The Nemotron 3.5 responses that left the stray close in the content on
/// round 4's llm-fuzz run (AGENT-923), as the client read them: the
/// reasoning, the content, the calls, and the tools of the request.
const NEMOTRON_DOUBLE_CLOSE: &str = include_str!("../../testdata/nemotron_double_close.json");

/// The calls as Nemotron's template writes them.
fn nemotron_calls(calls: &[Value]) -> String {
    let mut out = String::new();
    for call in calls {
        let name = call[0].as_str().expect("a name");
        out.push_str(&format!("<tool_call>\n<function={name}>\n"));
        for (key, value) in call[1].as_object().expect("arguments") {
            let value = value
                .as_str()
                .map_or_else(|| value.to_string(), str::to_string);
            out.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
        }
        out.push_str("</function>\n</tool_call>\n");
    }
    out
}

/// Two of round 4's responses closed the reasoning and wrote the close again
/// before their calls: the content was that close alone. The close and the
/// whitespace around it are dropped now, whole, streamed and cut anywhere.
/// The third reasoned on in the answer after an early close, and wrote the
/// close after that text: the text is the answer's as far as the reader can
/// tell, so it and the close after it stay content.
#[test]
fn round_4_s_stray_closes_read_as_the_model_meant() {
    let surface = SURFACES
        .iter()
        .find(|s| s.key == "nemotron_3_5")
        .expect("Nemotron is a surface");
    let cases: Vec<Value> = serde_json::from_str(NEMOTRON_DOUBLE_CLOSE).expect("JSON");
    assert_eq!(cases.len(), 3);
    for case in &cases {
        let name = case["name"].as_str().expect("a name");
        let tools = case["tools"].to_string();
        let reasoning = case["reasoning"].as_str().expect("reasoning");
        let content = case["content"].as_str().expect("content");
        let calls = nemotron_calls(case["calls"].as_array().expect("calls"));
        let want_calls: Vec<(u32, String, Value, bool)> = case["calls"]
            .as_array()
            .expect("calls")
            .iter()
            .zip(0..)
            .map(|(call, index)| {
                (
                    index,
                    call[0].as_str().expect("a name").to_string(),
                    call[1].clone(),
                    false,
                )
            })
            .collect();
        let stray = content == "</think>\n";
        let betweens: &[&str] = if stray { &["\n", "", "\n\n"] } else { &["\n"] };
        for between in betweens {
            let answer = if stray { "" } else { content };
            let text = format!(
                "{reasoning}</think>{between}{answer}{}{calls}",
                if stray { content } else { "" }
            );
            let got = read_ways(surface, &tools, &text, true, true);
            assert_eq!(got.reasoning, reasoning, "{name}");
            assert_eq!(got.calls, want_calls, "{name}");
            let before = read_ways(surface, &tools, &text, false, false);
            if stray {
                assert_eq!(got.content, "", "{name} {between:?}");
                assert!(before.content.contains("</think>"), "{name}: {before:?}");
            } else {
                assert_eq!(got.content, content, "{name}");
                assert_eq!(got, before, "{name}");
            }
        }
    }
}

/// The shapes the round 5 probe read: a replay after the calls, and a close
/// written again before them, with and without whitespace between.
#[test]
fn nemotron_probe_shapes_read_without_a_stray_close() {
    let surface = SURFACES
        .iter()
        .find(|s| s.key == "nemotron_3_5")
        .expect("Nemotron is a surface");
    let calls = [weather(), time()];
    let block = function_tag(&calls, "\n");
    let lead = "The user wants the same calls. Usually we do:\n\n```\n";
    for (text, content) in [
        (
            format!("{lead}</think>\n{block}```\n\nThus final answer.</think>\n{block}"),
            "",
        ),
        (format!("{lead}</think>\n</think>\n{block}"), ""),
        (format!("{lead}</think></think>\n{block}"), ""),
        (format!("{lead}</think>\n{block}</think>{block}"), ""),
        (
            format!("{lead}</think>\n\n{block}```\n</think>\n\n{block}"),
            "\n",
        ),
        (format!("{lead}</think>\n </think> \n</think>\n{block}"), ""),
    ] {
        let got = read_ways(surface, TOOLS, &text, true, true);
        assert_eq!(got.calls, expected(&calls), "{text:?}");
        assert_eq!(got.content, content, "{text:?}");
    }
}
