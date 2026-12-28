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

//! Parses canned MiMo-V2 generations with the shipped document and holds each
//! result against vLLM's and SGLang's MiMo parsers.
//!
//! `testdata/mimo_v2_parse_oracle.json` records what both engines make of every
//! generation, whole and streamed token by token, and the token pieces
//! themselves. [`EXPECTED`] states what FormatSpec produces and which of the four
//! recorded results produce the same thing, so an agreement or a divergence this
//! file claims is checked rather than asserted. The generations live in
//! `testdata/mimo_v2_parse_cases.py`; regenerate the fixture with
//! `testdata/gen_mimo_v2_parse_oracle_vllm.py`, then `..._sglang.py`.

use std::collections::BTreeSet;

use formatspec::{
    ConstraintRequest, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, plan_constraints, spec_from_json,
    specs::MIMO_V2,
};
use serde_json::Value;

const ORACLE: &str = include_str!("../testdata/mimo_v2_parse_oracle.json");

/// The recorded results a case can agree with, by fixture key.
const VLLM: &str = "vllm";
const VLLM_STREAM: &str = "vllm_stream";
const SGLANG: &str = "sglang";
const SGLANG_STREAM: &str = "sglang_stream";
const ENGINES: [&str; 4] = [VLLM, VLLM_STREAM, SGLANG, SGLANG_STREAM];
const ALL: &[&str] = &ENGINES;
const VLLM_BOTH: &[&str] = &[VLLM, VLLM_STREAM];
const SGLANG_BOTH: &[&str] = &[SGLANG, SGLANG_STREAM];
const NONE: &[&str] = &[];

struct Expected {
    name: &'static str,
    reasoning: &'static str,
    content: &'static str,
    /// `(name, arguments as JSON, partial)`.
    calls: &'static [(&'static str, &'static str, bool)],
    agrees_with: &'static [&'static str],
}

const PARIS: (&str, &str, bool) = ("get_weather", r#"{"city":"Paris"}"#, false);
const ROME: (&str, &str, bool) = ("get_weather", r#"{"city":"Rome"}"#, false);
const PARIS_CALL_TEXT: &str =
    "<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>";

const fn case(
    name: &'static str,
    reasoning: &'static str,
    content: &'static str,
    calls: &'static [(&'static str, &'static str, bool)],
    agrees_with: &'static [&'static str],
) -> Expected {
    Expected {
        name,
        reasoning,
        content,
        calls,
        agrees_with,
    }
}

const EXPECTED: &[Expected] = &[
    case(
        "reasoning_then_content",
        "The user wants 2 + 2.",
        "2 + 2 = 4.",
        &[],
        ALL,
    ),
    // Nothing after `</think>` belongs to the channel: the template writes none.
    case(
        "multiline_reasoning",
        "\nStep one.\nStep two.\n",
        "\n\nThe answer is 4.",
        &[],
        ALL,
    ),
    case("empty_reasoning", "", "Hello!", &[], ALL),
    // The model opens its own block, so text before any `<think>` is the
    // answer. vLLM starts every thinking turn inside the block.
    case(
        "no_reasoning_markers",
        "",
        "The answer is 4.",
        &[],
        SGLANG_BOTH,
    ),
    // SGLang forces reasoning when the request turns it on explicitly; the
    // template renders that request identically, so FormatSpec does not.
    case(
        "no_reasoning_markers_thinking_on",
        "",
        "The answer is 4.",
        &[],
        NONE,
    ),
    case(
        "close_without_open",
        "",
        "I should add them.</think>4",
        &[],
        SGLANG_BOTH,
    ),
    case("thinking_off", "", "4", &[], ALL),
    // With thinking off the template closes the block itself, so a block the
    // model writes anyway is content. vLLM drops the close; SGLang still splits.
    case(
        "thinking_off_stray_block",
        "",
        "<think>x</think>4",
        &[],
        NONE,
    ),
    case(
        "think_marker_in_the_answer",
        "R",
        "Wrap it in <think> tags.",
        &[],
        ALL,
    ),
    // Until a block has opened, the first `<think>` anywhere opens one, though
    // the template writes it only at the head of a turn. SGLang's stream splits
    // the answer there too; vLLM starts the turn inside the block, and SGLang's
    // whole parse reads a turn holding `<think>` anywhere as all reasoning.
    case(
        "think_marker_in_an_answer_without_a_block",
        " tag to open a block.",
        "Use the ",
        &[],
        &[SGLANG_STREAM],
    ),
    case("single_call", "Need the weather.", "", &[PARIS], ALL),
    case("call_without_reasoning", "", "", &[PARIS], ALL),
    case("content_before_call", "R", "Let me check.", &[PARIS], ALL),
    // Prose after a call is not part of the turn; vLLM's stream keeps it.
    case(
        "content_after_call",
        "R",
        "",
        &[PARIS],
        &[VLLM, SGLANG, SGLANG_STREAM],
    ),
    case(
        "typed_arguments",
        "R",
        "",
        &[(
            "search",
            r#"{"query":"rust","limit":5,"filters":{"lang":"en","tags":["a","b"]},"exact":true}"#,
            false,
        )],
        ALL,
    ),
    case("parallel_calls", "R", "", &[PARIS, ROME], ALL),
    case(
        "parallel_mixed_calls",
        "R",
        "",
        &[PARIS, ("search", r#"{"query":"rust"}"#, false)],
        ALL,
    ),
    case("call_opens_inside_reasoning", "R", "", &[PARIS], ALL),
    // A call cut short keeps what it recovered and says so. vLLM reports empty
    // arguments whole and unparsable JSON streamed; SGLang drops the call.
    case(
        "truncated_mid_value",
        "R",
        "",
        &[("get_weather", r#"{"city":"Par"}"#, true)],
        NONE,
    ),
    // A frame that never named a function is not a call; vLLM reports one.
    case("truncated_mid_name", "R", "", &[], SGLANG_BOTH),
    // SGLang reads a call only from a whole `<function=...>...</function>`, so
    // it drops one whose function never closes.
    case(
        "missing_function_close",
        "",
        "",
        &[("get_weather", r#"{"city":"Paris"}"#, true)],
        VLLM_BOTH,
    ),
    // SGLang's non-greedy frame regex swallows the second call into the first.
    case(
        "missing_call_close_before_the_next_call",
        "",
        "",
        &[("get_weather", r#"{"city":"Paris"}"#, true), ROME],
        VLLM_BOTH,
    ),
    // SGLang's whole parse keeps only the text before the first frame, so it
    // drops `Done.`; its stream passes on what follows a frame with no call.
    case(
        "frame_without_function",
        "",
        "Done.",
        &[],
        &[VLLM, VLLM_STREAM, SGLANG_STREAM],
    ),
    // SGLang returns a call to an undeclared function as content.
    case(
        "undeclared_function",
        "",
        "",
        &[("lookup", r#"{"x":"1"}"#, false)],
        VLLM_BOTH,
    ),
    // The template writes a string raw: nothing was escaped, so nothing is
    // unescaped. SGLang unescapes HTML and reads `null` as JSON null.
    case(
        "html_entity_in_a_string",
        "",
        "",
        &[("search", r#"{"query":"fish &amp; chips"}"#, false)],
        VLLM_BOTH,
    ),
    case(
        "null_spelled_in_a_string",
        "",
        "",
        &[("search", r#"{"query":"null"}"#, false)],
        VLLM_BOTH,
    ),
    // The template writes a value raw, so every byte between the tags is the
    // value's. vLLM strips one newline off each end.
    case(
        "value_with_edge_newlines",
        "",
        "",
        &[("search", r#"{"query":"\nline one\nline two\n"}"#, false)],
        SGLANG_BOTH,
    ),
    case(
        "value_with_edge_spaces",
        "",
        "",
        &[("search", r#"{"query":" padded "}"#, false)],
        ALL,
    ),
    // A value ends at its own `</parameter>`; both engines end it at the
    // first `</function>`.
    case(
        "value_containing_function_close",
        "",
        "",
        &[("search", r#"{"query":"x = \"</function>\""}"#, false)],
        NONE,
    ),
    case(
        "value_containing_call_open",
        "",
        "",
        &[("search", r#"{"query":"see <tool_call> docs"}"#, false)],
        ALL,
    ),
    // A request without tools parses no calls; vLLM drops the call text.
    case(
        "call_text_without_tools",
        "R",
        PARIS_CALL_TEXT,
        &[],
        SGLANG_BOTH,
    ),
    // The chat template's own renders of an assistant turn: see
    // `a_turn_the_template_rendered_parses_back_to_that_turn`.
    case(
        "indented_code_edit",
        "Widen the product before it overflows.",
        "",
        &[(
            "edit_file",
            r#"{"path":"src/rect.rs",
                "old_string":"    fn area(&self) -> u32 {\n        self.w * self.h\n    }\n",
                "new_string":"    fn area(&self) -> u64 {\n        u64::from(self.w) * u64::from(self.h)\n    }\n"}"#,
            false,
        )],
        SGLANG_BOTH,
    ),
    case(
        "file_content_ending_in_a_newline",
        "",
        "",
        &[(
            "write_file",
            r#"{"path":"hello.py","content":"def main():\n    print(\"hi\")\n"}"#,
            false,
        )],
        SGLANG_BOTH,
    ),
    case(
        "value_with_edge_spaces_on_both_sides",
        "",
        "",
        &[(
            "write_file",
            r#"{"path":"notes.txt","content":"  two spaces each side  "}"#,
            false,
        )],
        ALL,
    ),
    case(
        "value_with_edge_tabs",
        "",
        "",
        &[(
            "write_file",
            r#"{"path":"Makefile","content":"\tcc -o app main.c\t"}"#,
            false,
        )],
        ALL,
    ),
    case(
        "value_with_edge_carriage_returns",
        "",
        "",
        &[(
            "write_file",
            r#"{"path":"run.bat","content":"\r\necho hi\r\n"}"#,
            false,
        )],
        SGLANG_BOTH,
    ),
    case(
        "value_of_only_whitespace",
        "",
        "",
        &[(
            "write_file",
            r#"{"path":"blank.txt","content":" \t\n \r\n"}"#,
            false,
        )],
        SGLANG_BOTH,
    ),
    case(
        "value_of_one_space",
        "",
        "",
        &[(
            "edit_file",
            r#"{"path":"a.txt","old_string":"x","new_string":" "}"#,
            false,
        )],
        ALL,
    ),
    case(
        "value_of_one_newline",
        "",
        "",
        &[(
            "edit_file",
            r#"{"path":"a.txt","old_string":"\n\n","new_string":"\n"}"#,
            false,
        )],
        SGLANG_BOTH,
    ),
    case(
        "empty_value",
        "",
        "",
        &[("write_file", r#"{"path":"empty.txt","content":""}"#, false)],
        ALL,
    ),
    case(
        "several_empty_values",
        "",
        "",
        &[(
            "edit_file",
            r#"{"path":"a.txt","old_string":"","new_string":""}"#,
            false,
        )],
        ALL,
    ),
];

/// The cases whose generation is the chat template's render of an assistant
/// turn the fixture records as `template_turn`.
const TEMPLATE_TURNS: &[&str] = &[
    "indented_code_edit",
    "file_content_ending_in_a_newline",
    "value_with_edge_spaces_on_both_sides",
    "value_with_edge_tabs",
    "value_with_edge_carriage_returns",
    "value_of_only_whitespace",
    "value_of_one_space",
    "value_of_one_newline",
    "empty_value",
    "several_empty_values",
];

#[derive(Debug, Clone, PartialEq)]
struct Call {
    name: String,
    arguments: Value,
    partial: bool,
}

#[derive(Debug, Clone, PartialEq)]
struct Outcome {
    reasoning: String,
    content: String,
    calls: Vec<Call>,
}

impl Outcome {
    fn expected(e: &Expected) -> Self {
        Self {
            reasoning: e.reasoning.to_string(),
            content: e.content.to_string(),
            calls: e
                .calls
                .iter()
                .map(|(name, arguments, partial)| Call {
                    name: (*name).to_string(),
                    arguments: serde_json::from_str(arguments)
                        .expect("expected arguments are JSON"),
                    partial: *partial,
                })
                .collect(),
        }
    }

    /// An engine result, which carries no `partial` bit to compare.
    fn recorded(result: &Value) -> Self {
        Self {
            reasoning: result["reasoning"].as_str().expect("reasoning").to_string(),
            content: result["content"].as_str().expect("content").to_string(),
            calls: result["calls"]
                .as_array()
                .expect("calls")
                .iter()
                .map(|call| Call {
                    name: call["name"].as_str().expect("name").to_string(),
                    arguments: call["arguments"].clone(),
                    partial: false,
                })
                .collect(),
        }
    }

    fn without_partial(mut self) -> Self {
        for call in &mut self.calls {
            call.partial = false;
        }
        self
    }
}

fn oracle() -> Value {
    serde_json::from_str(ORACLE).expect("the oracle fixture is JSON")
}

fn recorded_case<'a>(oracle: &'a Value, name: &str) -> &'a Value {
    oracle["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("the oracle records no case {name:?}"))
}

fn intent(case: &Value) -> ReasoningIntent {
    match case["enable_thinking"].as_bool() {
        Some(true) => ReasoningIntent::On,
        Some(false) => ReasoningIntent::Off,
        None => ReasoningIntent::Unspecified,
    }
}

/// Plans the request the orchestrator would, then parses `pieces` with the seed
/// the plan hands back.
fn parse(oracle: &Value, case: &Value, pieces: &[String]) -> Outcome {
    parse_after(
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
        oracle,
        case,
        pieces,
    )
}

/// [`parse`], for a request whose prompt is `prompt`.
fn parse_after(
    prompt: &PromptContext<'_>,
    oracle: &Value,
    case: &Value,
    pieces: &[String],
) -> Outcome {
    let spec = spec_from_json(MIMO_V2).expect("the shipped MiMo-V2 spec is valid");
    let tools = case["tools"]
        .as_str()
        .map_or_else(|| "[]".to_string(), |set| oracle["tools"][set].to_string());
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: &tools,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: intent(case),
        },
        prompt,
    )
    .expect("the front door plans this request");
    let parser =
        parser_for(&spec, &constraints.seed).expect("the shipped document builds a parser");
    let pieces: Vec<Piece> = pieces
        .iter()
        .map(|text| Piece::Text { text: text.clone() })
        .collect();
    assemble(&run(parser, &pieces))
}

fn assemble(events: &[Event]) -> Outcome {
    let mut outcome = Outcome {
        reasoning: String::new(),
        content: String::new(),
        calls: Vec::new(),
    };
    let mut arguments: Vec<String> = Vec::new();
    for event in events {
        match event {
            Event::ReasoningDelta { text } => outcome.reasoning.push_str(text),
            Event::ContentDelta { text } => outcome.content.push_str(text),
            Event::ToolCallStart { index } => {
                assert_eq!(index.0 as usize, outcome.calls.len(), "calls open in order");
                outcome.calls.push(Call {
                    name: String::new(),
                    arguments: Value::Null,
                    partial: false,
                });
                arguments.push(String::new());
            }
            Event::ToolCallName { index, name } => {
                outcome.calls[index.0 as usize].name.clone_from(name);
            }
            Event::ToolCallArgsDelta { index, text } => arguments[index.0 as usize].push_str(text),
            Event::ToolCallEnd { index, partial } => {
                let i = index.0 as usize;
                outcome.calls[i].arguments = serde_json::from_str(&arguments[i])
                    .expect("a closed call's arguments are JSON");
                outcome.calls[i].partial = *partial;
            }
            _ => {}
        }
    }
    outcome
}

fn whole(case: &Value) -> Vec<String> {
    vec![case["output"].as_str().expect("output").to_string()]
}

fn token_pieces(case: &Value) -> Vec<String> {
    case["pieces"]
        .as_array()
        .expect("pieces")
        .iter()
        .map(|p| p.as_str().expect("piece").to_string())
        .collect()
}

#[test]
fn every_recorded_generation_has_a_stated_outcome() {
    let oracle = oracle();
    let recorded: BTreeSet<&str> = oracle["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|c| c["name"].as_str().expect("name"))
        .collect();
    let stated: BTreeSet<&str> = EXPECTED.iter().map(|e| e.name).collect();
    assert_eq!(stated.len(), EXPECTED.len(), "a case is stated twice");
    assert_eq!(recorded, stated);
}

#[test]
fn each_generation_parses_to_its_stated_outcome() {
    let oracle = oracle();
    for expected in EXPECTED {
        let case = recorded_case(&oracle, expected.name);
        assert_eq!(
            parse(&oracle, case, &whole(case)),
            Outcome::expected(expected),
            "{}",
            expected.name
        );
    }
}

/// The token stream the orchestrator feeds splits every structural literal but
/// `<think>`, `</think>`, `<tool_call>` and `</tool_call>`, which are single
/// tokens: `<function=get_weather>` arrives as `<`, `function`, `=get`, ...
#[test]
fn the_token_stream_parses_to_the_same_outcome() {
    let oracle = oracle();
    for expected in EXPECTED {
        let case = recorded_case(&oracle, expected.name);
        assert_eq!(
            parse(&oracle, case, &token_pieces(case)),
            Outcome::expected(expected),
            "{}",
            expected.name
        );
    }
}

/// A chunk boundary can fall anywhere, including inside a marker, so every
/// two-way split and a one-character stream must parse like the whole.
#[test]
fn every_chunk_boundary_parses_to_the_same_outcome() {
    let oracle = oracle();
    for expected in EXPECTED {
        let case = recorded_case(&oracle, expected.name);
        let text = case["output"].as_str().expect("output");
        let want = Outcome::expected(expected);
        for (at, _) in text.char_indices().skip(1) {
            let halves = vec![text[..at].to_string(), text[at..].to_string()];
            assert_eq!(
                parse(&oracle, case, &halves),
                want,
                "{} split at byte {at}",
                expected.name
            );
        }
        let chars: Vec<String> = text.chars().map(String::from).collect();
        assert_eq!(
            parse(&oracle, case, &chars),
            want,
            "{} one character at a time",
            expected.name
        );
    }
}

/// Render a tool call through the chat template, parse it back, and get the
/// same call: every value byte for byte, whole, token by token, and split at
/// every character. `gen_mimo_v2_parse_oracle_vllm.py` records a
/// `template_turn` only when `apply_chat_template` renders exactly the case's
/// generation for it.
#[test]
fn a_turn_the_template_rendered_parses_back_to_that_turn() {
    let oracle = oracle();
    let rendered: Vec<&Value> = oracle["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .filter(|c| c.get("template_turn").is_some())
        .collect();
    let names: BTreeSet<&str> = rendered
        .iter()
        .map(|c| c["name"].as_str().expect("name"))
        .collect();
    assert_eq!(names, TEMPLATE_TURNS.iter().copied().collect());

    for case in rendered {
        let name = case["name"].as_str().expect("name");
        let turn = &case["template_turn"];
        let want = Outcome::recorded(&serde_json::json!({
            "reasoning": turn["reasoning_content"],
            "content": "",
            "calls": turn["tool_calls"],
        }));
        let text = case["output"].as_str().expect("output");
        let mut streams = vec![
            ("whole".to_string(), whole(case)),
            ("token by token".to_string(), token_pieces(case)),
            (
                "one character at a time".to_string(),
                text.chars().map(String::from).collect(),
            ),
        ];
        streams.extend(text.char_indices().skip(1).map(|(at, _)| {
            (
                format!("split at byte {at}"),
                vec![text[..at].to_string(), text[at..].to_string()],
            )
        }));
        for (how, pieces) in streams {
            assert_eq!(parse(&oracle, case, &pieces), want, "{name} {how}");
        }
    }
}

/// A client whose `prompt_tokens` end by prefilling `<think>` (151667) has
/// opened the block, so the model's generation starts inside it: `single_call`
/// without its own opener is the same turn, and parses to the same reasoning
/// and call, token by token and at every split. Without the prefill it is a
/// turn that never opened the block.
#[test]
fn a_prefilled_opener_in_client_prompt_tokens_reads_on_as_reasoning() {
    let oracle = oracle();
    let case = recorded_case(&oracle, "single_call");
    let pieces = token_pieces(case);
    assert_eq!(pieces[0], "<think>", "the prefill stands in for this piece");
    let generation = &pieces[1..];
    let text = generation.concat();
    let want = Outcome::expected(
        EXPECTED
            .iter()
            .find(|e| e.name == "single_call")
            .expect("stated"),
    );

    let prompt = |token_ids| PromptContext {
        token_ids,
        origin: PromptOrigin::Pretokenized,
        explicit_initial_state: None,
    };
    let prefilled = prompt(&[151_644, 77_091, 198, 151_667]);
    let mut streams = vec![generation.to_vec(), vec![text.clone()]];
    streams.extend(
        text.char_indices()
            .skip(1)
            .map(|(at, _)| vec![text[..at].to_string(), text[at..].to_string()]),
    );
    for pieces in &streams {
        assert_eq!(
            parse_after(&prefilled, &oracle, case, pieces),
            want,
            "{pieces:?}"
        );
    }

    let not_prefilled = parse_after(&prompt(&[151_644, 77_091, 198]), &oracle, case, generation);
    assert_eq!(not_prefilled.reasoning, "");
    assert_eq!(not_prefilled.content, "Need the weather.</think>");
}

/// An agreement is stated for exactly the recorded results that match, so a
/// competitor change in either direction fails here.
#[test]
fn each_stated_agreement_holds_against_the_recorded_engines() {
    let oracle = oracle();
    for expected in EXPECTED {
        let case = recorded_case(&oracle, expected.name);
        let ours = Outcome::expected(expected).without_partial();
        for engine in ENGINES {
            let theirs = Outcome::recorded(&case[engine]);
            assert_eq!(
                ours == theirs,
                expected.agrees_with.contains(&engine),
                "{} against {engine}: ours {ours:?}, theirs {theirs:?}",
                expected.name
            );
        }
    }
}
