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

//! Parses canned MiniMax-M3 generations with the shipped document and holds
//! each result against vLLM's and SGLang's MiniMax-M3 parsers.
//!
//! `testdata/minimax_m3_parse_oracle.json` records each generation's token ids
//! and decoded pieces, and what both engines make of it, whole and streamed
//! piece by piece. [`EXPECTED`] states what FormatSpec produces and which of
//! the four recorded results produce the same thing, so an agreement or a
//! divergence this file claims is checked rather than asserted. MAX Serve's
//! own MiniMax-M3 parser is not in the fixture, so where FormatSpec follows it
//! against both engines the claim states MAX's reading rather than checking
//! it: a leaf no schema types reads as the JSON its text spells
//! (`_convert_value` in `max_private/minimax_m3/tool_parser.py`, after
//! MiniMax's mm-sglang `m3_text.py`), where vLLM and SGLang keep the text. The
//! generations live in `testdata/minimax_m3_parse_cases.py`; regenerate the
//! fixture with `gen_minimax_m3_parse_oracle_pieces.py`, then
//! `vllm_minimax_m3_parse_oracle.rs` and `gen_minimax_m3_parse_oracle_sglang.py`.

use formatspec::{
    ReasoningIntent, classify,
    events::{Event, Piece},
    marker_ids,
};
use serde_json::Value;

mod common;
use common::{Turn, events::fold, shipped};

const ORACLE: &str = include_str!("../testdata/minimax_m3_parse_oracle.json");

#[derive(Debug, Clone, PartialEq)]
struct Call {
    name: String,
    arguments: Value,
}

#[derive(Debug, Clone, PartialEq)]
struct Outcome {
    reasoning: String,
    content: String,
    calls: Vec<Call>,
}

impl Outcome {
    fn recorded(result: &Value) -> Option<Self> {
        if result.get("error").is_some() {
            return None;
        }
        Some(Self {
            reasoning: result["reasoning"].as_str().expect("reasoning").to_string(),
            content: result["content"].as_str().expect("content").to_string(),
            calls: result["calls"]
                .as_array()
                .expect("calls")
                .iter()
                .map(|call| Call {
                    name: call["name"].as_str().expect("name").to_string(),
                    arguments: call["arguments"].clone(),
                })
                .collect(),
        })
    }
}

fn oracle() -> Value {
    serde_json::from_str(ORACLE).expect("the oracle fixture is JSON")
}

/// `]~b]ai\n`: the template's generation prompt, which its thinking-mode
/// prefill (the fixture's `prompt_tail_ids`) follows.
const GENERATION_PROMPT: [u32; 3] = [200_019, 1361, 10];

/// The intent the orchestrator plans for a case's `thinking_mode`; a request
/// that sets none leaves the spec's default to decide.
fn intent_of(case: &Value) -> ReasoningIntent {
    match case["thinking_mode"].as_str() {
        Some("enabled") => ReasoningIntent::On,
        Some("disabled") => ReasoningIntent::Off,
        Some("adaptive") => ReasoningIntent::Adaptive,
        Some(other) => panic!("unknown thinking_mode {other}"),
        None => ReasoningIntent::Unspecified,
    }
}

/// The prompt's last tokens as the certified template renders them for a
/// case's `thinking_mode`, so the plan resolves the starting state the way
/// serving does.
fn prompt_tail(oracle: &Value, case: &Value) -> Vec<u32> {
    let mode = case["thinking_mode"].as_str().unwrap_or("None");
    let prefill = oracle["prompt_tail_ids"]
        .get(mode)
        .unwrap_or_else(|| panic!("{mode}: no recorded prompt tail"));
    assert!(
        prefill.is_null() || prefill.is_u64(),
        "{mode}: a prompt tail is one id or none"
    );
    GENERATION_PROMPT
        .into_iter()
        .chain(
            prefill
                .as_u64()
                .map(|id| u32::try_from(id).expect("u32 id")),
        )
        .collect()
}

/// The recorded tokens as a host hands them over: each token's id with its
/// decoded piece.
fn recorded_pieces(case: &Value) -> Vec<Piece> {
    let markers = marker_ids(&shipped());
    let ids = case["token_ids"].as_array().expect("token ids");
    let pieces = case["pieces"].as_array().expect("pieces");
    assert_eq!(ids.len(), pieces.len());
    ids.iter()
        .zip(pieces)
        .map(|(id, text)| {
            classify(
                &markers,
                u32::try_from(id.as_u64().expect("id")).expect("u32 id"),
                text.as_str().expect("piece").to_string(),
            )
        })
        .collect()
}

/// Each run of text pieces joined into one, as a parser handed the whole
/// response would see it; the marker ids stay where they were.
fn joined(pieces: &[Piece]) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::new();
    for piece in pieces {
        match (out.last_mut(), piece) {
            (Some(Piece::Text { text }), Piece::Text { text: more }) => text.push_str(more),
            _ => out.push(piece.clone()),
        }
    }
    out
}

/// Plans the request, then feeds the recorded tokens the way a host does,
/// piece by piece. Returns what a client reads, and whether each call closed
/// partial.
fn parse(oracle: &Value, case: &Value) -> (Outcome, Vec<bool>) {
    parse_pieces(oracle, case, &recorded_pieces(case))
}

fn parse_pieces(oracle: &Value, case: &Value, pieces: &[Piece]) -> (Outcome, Vec<bool>) {
    let turn = Turn {
        tools_json: case["tools"]
            .as_str()
            .map_or_else(|| "[]".to_string(), |set| oracle["tools"][set].to_string()),
        intent: intent_of(case),
        state: None,
        prompt_tail: prompt_tail(oracle, case),
        ..Turn::default()
    };
    assemble(&turn.run(&shipped(), pieces))
}

/// What a client reads from the events; a call whose arguments are not JSON
/// reads as `{"__unparsed__": <text>}`.
fn assemble(events: &[Event]) -> (Outcome, Vec<bool>) {
    let folded = fold(events);
    let partial = folded.calls.iter().map(|call| call.partial).collect();
    let calls = folded
        .calls
        .into_iter()
        .map(|call| Call {
            name: call.name,
            arguments: serde_json::from_str(&call.arguments)
                .unwrap_or_else(|_| serde_json::json!({ "__unparsed__": call.arguments })),
        })
        .collect();
    let outcome = Outcome {
        reasoning: folded.reasoning,
        content: folded.content,
        calls,
    };
    (outcome, partial)
}

const VLLM: &str = "vllm";
const VLLM_STREAM: &str = "vllm_stream";
const SGLANG: &str = "sglang";
const SGLANG_STREAM: &str = "sglang_stream";
const ENGINES: [&str; 4] = [VLLM, VLLM_STREAM, SGLANG, SGLANG_STREAM];
const ALL: &[&str] = &ENGINES;
const VLLM_BOTH: &[&str] = &[VLLM, VLLM_STREAM];

/// Which recorded results FormatSpec's reading matches. A case no engine
/// matches states FormatSpec's reading itself, as fixture-shaped JSON:
/// [`Claim::LikeMax`] where it is MAX Serve's typing of a leaf no schema
/// types, which the fixture does not record, and [`Claim::Alone`] otherwise.
enum Claim {
    Agrees(&'static [&'static str]),
    Alone(&'static str),
    LikeMax(&'static str),
}

const EXPECTED: &[(&str, Claim)] = &[
    ("enabled_reasoning_then_content", Claim::Agrees(ALL)),
    ("enabled_reasoning_never_closed", Claim::Agrees(ALL)),
    ("disabled_content", Claim::Agrees(ALL)),
    ("adaptive_block_then_content", Claim::Agrees(ALL)),
    // The stray closer a template teaches an unthinking turn to lead with.
    ("adaptive_leading_close", Claim::Agrees(ALL)),
    ("adaptive_plain_content", Claim::Agrees(ALL)),
    ("unset_block_then_content", Claim::Agrees(ALL)),
    ("adaptive_multiline_block", Claim::Agrees(ALL)),
    // Only a leading close is structural; M3 marks the token
    // `special: false`, so a later one is the answer's text.
    ("mid_content_close", Claim::Agrees(ALL)),
    // A non-special open id the channel already closed on is the answer
    // text, never a reopened channel, so the reading follows SGLang here;
    // vLLM reopens reasoning on it.
    (
        "think_marker_in_answer",
        Claim::Agrees(&[SGLANG, SGLANG_STREAM]),
    ),
    ("enabled_single_call", Claim::Agrees(ALL)),
    ("disabled_single_call", Claim::Agrees(ALL)),
    ("adaptive_leading_close_call", Claim::Agrees(ALL)),
    ("adaptive_block_then_call", Claim::Agrees(ALL)),
    ("parallel_invokes", Claim::Agrees(ALL)),
    // A dropped parameter close: Paris's `</invoke>`, which no open tag
    // names, ends Paris with the city it read, and Rome follows. vLLM
    // errors; SGLang's whole reader keeps both calls but Paris with no
    // arguments, its streamed one folds Rome into Paris's city.
    (
        "dropped_parameter_close",
        Claim::Alone(
            r#"{"reasoning":"R","content":"","calls":[{"name":"get_weather","arguments":{"city":"Paris"}},{"name":"get_weather","arguments":{"city":"Rome","days":3}}]}"#,
        ),
    ),
    ("nested_order", Claim::Agrees(ALL)),
    ("content_before_call", Claim::Agrees(ALL)),
    // The template writes nothing after the section but `[e~[`, so text
    // there is dropped, as vLLM does; SGLang surfaces it as content.
    ("text_after_block", Claim::Agrees(VLLM_BOTH)),
    ("terminator_after_block", Claim::Agrees(VLLM_BOTH)),
    ("typed_scalars", Claim::Agrees(ALL)),
    // A container spelled as JSON reads as JSON, as in vLLM; SGLang keeps
    // the text whole and loses it streamed.
    ("json_spelled_values", Claim::Agrees(VLLM_BOTH)),
    ("item_array_of_strings", Claim::Agrees(ALL)),
    ("leading_zero_integer", Claim::Agrees(ALL)),
    ("null_spelled_in_string", Claim::Agrees(ALL)),
    // `null` reads as the null before the string arm, as vLLM and SGLang's
    // whole reader read it (AGENT-920); SGLang's streamed reader keeps the
    // text.
    (
        "null_in_nullable",
        Claim::Agrees(&[VLLM, VLLM_STREAM, SGLANG]),
    ),
    // SGLang's whole reader strips the trailing whitespace only.
    (
        "string_with_edge_whitespace",
        Claim::Agrees(&[VLLM, VLLM_STREAM, SGLANG_STREAM]),
    ),
    ("html_entity_in_string", Claim::Agrees(ALL)),
    ("markup_in_string", Claim::Agrees(ALL)),
    // `unit` is undeclared, so `5` reads as the number, as MAX Serve reads
    // it; every engine here keeps the string.
    (
        "undeclared_parameter",
        Claim::LikeMax(
            r#"{"reasoning":"","content":"","calls":[{"name":"get_weather","arguments":{"city":"X","unit":5}}]}"#,
        ),
    ),
    // Calls are not filtered by name here, in vLLM or in MAX Serve; SGLang's
    // whole reader drops an undeclared one. With no schema, `1` reads as the
    // number, as MAX Serve reads it, where vLLM and SGLang's streamed reader
    // keep the string.
    (
        "undeclared_function",
        Claim::LikeMax(
            r#"{"reasoning":"","content":"","calls":[{"name":"lookup","arguments":{"x":1}}]}"#,
        ),
    ),
    ("zero_argument_invoke", Claim::Agrees(ALL)),
    // Every engine keeps the text; it fails the declared integer, so the
    // call closes partial.
    ("bad_integer", Claim::Agrees(ALL)),
    // A truncated value closes partial with what was read; vLLM errors and
    // SGLang either keeps the text or emits unparseable arguments.
    (
        "truncated_mid_value",
        Claim::Alone(
            r#"{"reasoning":"","content":"","calls":[{"name":"get_weather","arguments":{"city":"Par"}}]}"#,
        ),
    ),
    ("truncated_mid_name", Claim::Agrees(&[SGLANG_STREAM])),
    (
        "truncated_after_invoke",
        Claim::Agrees(&[VLLM, VLLM_STREAM, SGLANG_STREAM]),
    ),
    // The section token leaves the channel and takes its namespace with it,
    // so the call is read; both engines keep the whole section as reasoning
    // text.
    (
        "call_opens_inside_reasoning",
        Claim::Alone(
            r#"{"reasoning":"R","content":"","calls":[{"name":"get_weather","arguments":{"city":"Paris"}}]}"#,
        ),
    ),
    ("bare_namespace_in_content", Claim::Agrees(ALL)),
    // Without tools the block is still a call, as MAX Serve reads M3's; both
    // engines keep its `special: false` section ids as the text they spell.
    (
        "no_tools_block_is_content",
        Claim::Alone(
            r#"{"reasoning":"","content":"","calls":[{"name":"get_weather","arguments":{"city":"Paris"}}]}"#,
        ),
    ),
    // A namespace held back as a possible section opening is content once the
    // stream ends; SGLang's streamed reader drops it even after flushing.
    (
        "content_ends_on_namespace",
        Claim::Agrees(&[VLLM, VLLM_STREAM, SGLANG]),
    ),
];

/// The cases with a call that closes partial, and each call's flag in order;
/// every other call closes complete. The engines record no such flag, so it
/// is stated here.
const PARTIAL: &[(&str, &[bool])] = &[
    // Paris's parameter never closed; Rome's call is whole.
    ("dropped_parameter_close", &[true, false]),
    // `get_weather` requires `city`.
    ("zero_argument_invoke", &[true]),
    // `days` is an integer, and `five` reads as none.
    ("bad_integer", &[true]),
    ("truncated_mid_value", &[true]),
];

#[test]
fn every_recorded_case_is_claimed() {
    let oracle = oracle();
    let recorded: Vec<&str> = oracle["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|c| c["name"].as_str().expect("name"))
        .collect();
    let claimed: Vec<&str> = EXPECTED.iter().map(|(name, _)| *name).collect();
    assert_eq!(recorded, claimed);
    for (name, _) in PARTIAL {
        assert!(recorded.contains(name), "{name} is not a recorded case");
    }
}

#[test]
fn each_reading_agrees_exactly_with_the_engines_it_claims() {
    let oracle = oracle();
    for (case, (name, claim)) in oracle["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .zip(EXPECTED)
    {
        assert_eq!(case["name"], *name);
        let (ours, partial) = parse(&oracle, case);
        let expected = PARTIAL
            .iter()
            .find(|(case, _)| case == name)
            .map_or_else(|| vec![false; partial.len()], |(_, flags)| flags.to_vec());
        assert_eq!(partial, expected, "{name}: which calls close partial");
        let agreeing: Vec<&str> = ENGINES
            .into_iter()
            .filter(|engine| Outcome::recorded(&case[*engine]).as_ref() == Some(&ours))
            .collect();
        match claim {
            Claim::Agrees(engines) => assert_eq!(agreeing, *engines, "{name}: {ours:?}"),
            Claim::Alone(expected) | Claim::LikeMax(expected) => {
                let expected: Value = serde_json::from_str(expected).expect("claim is JSON");
                assert_eq!(Some(ours.clone()), Outcome::recorded(&expected), "{name}");
                assert!(agreeing.is_empty(), "{name} now agrees with {agreeing:?}");
            }
        }
    }
}

/// The cases only FormatSpec reads this way have no engine to vouch for them,
/// so they are held to its own whole-response reading: the recorded tokens
/// read one at a time give the same calls, text and partial flags as the same
/// response in one piece per run.
#[test]
fn the_cases_no_engine_shares_read_the_same_streamed_and_whole() {
    let oracle = oracle();
    let mut checked = 0;
    for (case, (name, claim)) in oracle["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .zip(EXPECTED)
    {
        if !matches!(claim, Claim::Alone(_) | Claim::LikeMax(_)) {
            continue;
        }
        let pieces = recorded_pieces(case);
        let whole = joined(&pieces);
        assert!(whole.len() < pieces.len(), "{name}: nothing to join");
        assert_eq!(
            parse_pieces(&oracle, case, &pieces),
            parse_pieces(&oracle, case, &whole),
            "{name}"
        );
        checked += 1;
    }
    assert_eq!(
        checked, 6,
        "dropped_parameter_close, undeclared_parameter, undeclared_function, \
         truncated_mid_value, call_opens_inside_reasoning and no_tools_block_is_content"
    );
}

/// The generations a template turn renders are held to it by the pieces
/// script; every one of them parses the same in all four readers.
#[test]
fn the_template_rendered_cases_agree_everywhere() {
    let oracle = oracle();
    for case in oracle["cases"].as_array().expect("cases") {
        if case.get("template_turn").is_none() {
            continue;
        }
        let (ours, partial) = parse(&oracle, case);
        assert!(
            partial.iter().all(|partial| !partial),
            "{}: a template-rendered call closes complete",
            case["name"]
        );
        for engine in ENGINES {
            assert_eq!(
                Outcome::recorded(&case[engine]).as_ref(),
                Some(&ours),
                "{}",
                case["name"]
            );
        }
    }
}
