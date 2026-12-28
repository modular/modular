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

//! Parses canned Muse Glimmer generations with the shipped document, the way
//! the orchestrator feeds the parser: channel-marker token ids as `Special`
//! pieces, everything else as decoded text.
//!
//! Every case is transcribed from the checkpoint's own parser pair run over
//! the same text (`architectures/muse_glimmer/reasoning.py` for the reasoning
//! split, `tool_parser.py` for the calls; the oracle run's script and raw
//! output are recorded beside this task). Each case is read twice — whole,
//! and one character at a time — and the two readings must agree, the same
//! invariant the goldens suite holds for its own corpus.

use formatspec::{
    ConstraintRequest, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, plan_constraints, spec_from_json,
    specs::MUSE,
};
use formatspec_wire::TokenId;

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";

/// The marker spellings the document delivers as token ids, the four the
/// fixture's vocabulary marks `special`.
const ID_MARKERS: [(&str, u32); 4] = [
    (MESSAGE, 200_023),
    (EOM, 200_007),
    (EOT, 200_008),
    (START, 200_022),
];

/// The pieces a generation's text becomes: an id-delivered marker's spelling
/// is the token the engine commits, everything else is decoded text.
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
const CONVERT: &str = r#"[{"type":"function","function":{"name":"convert","parameters":{"type":"object","properties":{"whole":{"type":"number"},"flag":{"type":"boolean"},"count":{"type":"integer"},"nothing":{"type":"null"}}}}}]"#;
const ORDER: &str = r#"[{"type":"function","function":{"name":"create_order","parameters":{"type":"object","properties":{"items":{"type":"array"},"shipping":{"type":"object"},"user_id":{"type":"integer"}},"required":["user_id"]}}}]"#;
const ECHO: &str = r#"[{"type":"function","function":{"name":"echo","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}}]"#;

#[derive(Default, Debug, PartialEq)]
struct Outcome {
    reasoning: String,
    content: String,
    /// `(name, arguments, partial)`, in call order.
    calls: Vec<(String, String, bool)>,
}

/// Plans the request the orchestrator would and parses `text`'s pieces with
/// the seed the plan hands back, both whole and streamed.
fn parse(tools: &str, starts_reasoning: bool, text: &str) -> Outcome {
    let spec = spec_from_json(MUSE).expect("the shipped Muse spec is valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: tools,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            // The document's default is adaptive, so an unspecified intent
            // resolves to the header state — MAX's `will_reason_after_prompt`
            // seeding. `Off` pins the answer-only turn.
            reasoning_intent: if starts_reasoning {
                ReasoningIntent::Unspecified
            } else {
                ReasoningIntent::Off
            },
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request");
    // MAX's reasoning parser seeds the first delta by `will_reason_after_prompt`: a prompt ending
    // `<|start|>assistant` means the model writes the recipient itself —
    // the header state. FormatSpec's ModelDecides is that state; Inactive is
    // the reasoning-off turn that starts in the answer.
    assert_eq!(
        constraints.seed.initial_state,
        if starts_reasoning {
            formatspec::InitialReasoningState::ModelDecides
        } else {
            formatspec::InitialReasoningState::Inactive
        },
    );
    let parser = parser_for(&spec, &constraints.seed).expect("the document builds a parser");
    let whole = assemble(&run(parser, &pieces(text)));

    let streamed_parser = parser_for(&spec, &constraints.seed).expect("a second parser builds");
    let streamed_pieces: Vec<Piece> = pieces(text)
        .into_iter()
        .flat_map(|piece| match piece {
            Piece::Text { text } => text
                .chars()
                .map(|c| Piece::Text {
                    text: c.to_string(),
                })
                .collect(),
            other => vec![other],
        })
        .collect();
    let streamed = assemble(&run(streamed_parser, &streamed_pieces));
    assert_eq!(
        streamed, whole,
        "streamed one character at a time, the reading differs"
    );
    whole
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
                outcome.calls.push((String::new(), String::new(), false));
                arguments.push(String::new());
            }
            Event::ToolCallName { index, name } => {
                outcome.calls[index.0 as usize].0 = name.clone();
            }
            Event::ToolCallArgsDelta { index, text } => arguments[index.0 as usize].push_str(text),
            Event::ToolCallEnd { index, partial } => {
                let i = index.0 as usize;
                outcome.calls[i].1 = std::mem::take(&mut arguments[i]);
                outcome.calls[i].2 = *partial;
            }
            _ => {}
        }
    }
    outcome
}

/// `to=self` reasoning, then the answer closed by the turn terminator.
#[test]
fn reasoning_then_answer() {
    let text = concat!(
        "to=self<|message|>",
        "The user wants the capital of France. That is Paris.<|eom|>",
        "to=user<|message|>",
        "The capital of France is Paris.<|eot|>",
    );
    let outcome = parse(WEATHER, true, text);
    assert_eq!(
        outcome.reasoning,
        "The user wants the capital of France. That is Paris."
    );
    assert_eq!(outcome.content, "The capital of France is Paris.");
    assert!(outcome.calls.is_empty());
}

/// The answer with no reasoning before it.
#[test]
fn answer_without_reasoning() {
    let text = concat!(
        "to=user<|message|>",
        "The capital of France is Paris.<|eot|>",
    );
    let outcome = parse(WEATHER, false, text);
    assert_eq!(outcome.reasoning, "");
    assert_eq!(outcome.content, "The capital of France is Paris.");
    assert!(outcome.calls.is_empty());
}

/// Reasoning then one call; the tool channel's body carries the call and
/// nothing leaks into content.
#[test]
fn one_call_after_reasoning() {
    let text = concat!(
        "to=self<|message|>I need the weather.<|eom|>",
        "to=weather.get_weather<|message|>",
    );
    let body = concat!(
        "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
        "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eom|>",
    );
    let outcome = parse(WEATHER, true, &format!("{text}{body}"));
    assert_eq!(outcome.reasoning, "I need the weather.");
    assert_eq!(outcome.content, "");
    assert_eq!(
        outcome.calls,
        vec![("get_weather".into(), "{\"city\": \"Paris\"}".into(), false)]
    );
}

/// Two calls inside one section: the second invoke is a new call with its own
/// arguments, and the bytes between them are dropped.
#[test]
fn two_calls_after_reasoning() {
    let text = concat!(
        "to=self<|message|>Two cities.<|eom|>",
        "to=weather.get_weather<|message|>",
        "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
        "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
        "</atem:invoke>\n",
        "<atem:invoke name=\"get_weather\">\n",
        "<atem:parameter name=\"city\">Rome</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eom|>",
    );
    let outcome = parse(WEATHER, true, text);
    assert_eq!(outcome.reasoning, "Two cities.");
    assert_eq!(outcome.content, "");
    assert_eq!(
        outcome.calls,
        vec![
            ("get_weather".into(), "{\"city\": \"Paris\"}".into(), false),
            ("get_weather".into(), "{\"city\": \"Rome\"}".into(), false),
        ]
    );
}

/// Scalar values: JSON numbers, booleans and nulls decode to JSON; a value
/// that does not parse stays raw. `json.dumps` spacing both ways.
#[test]
fn scalar_parameters() {
    let text = concat!(
        "to=self<|message|>Converting.<|eom|>",
        "to=convert<|message|>",
        "<atem:function_calls>\n<atem:invoke name=\"convert\">\n",
        "<atem:parameter name=\"whole\">5.0</atem:parameter>\n",
        "<atem:parameter name=\"flag\">true</atem:parameter>\n",
        "<atem:parameter name=\"count\">42</atem:parameter>\n",
        "<atem:parameter name=\"nothing\">null</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eom|>",
    );
    let outcome = parse(CONVERT, true, text);
    assert_eq!(
        outcome.calls,
        vec![(
            "convert".into(),
            "{\"whole\": 5.0, \"flag\": true, \"count\": 42, \"nothing\": null}".into(),
            false,
        )]
    );
}

/// A list value: the model writes JSON, the reader decodes it and re-renders
/// with the template's spacing.
#[test]
fn list_parameters() {
    let text = concat!(
        "to=self<|message|>Ordering.<|eom|>",
        "to=create_order<|message|>",
        "<atem:function_calls>\n<atem:invoke name=\"create_order\">\n",
        "<atem:parameter name=\"items\">[{\"sku\": \"a1\", \"qty\": 2}, {\"sku\": \"b2\", \"qty\": 5}]</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eom|>",
    );
    let outcome = parse(ORDER, true, text);
    assert_eq!(
        outcome.calls,
        vec![(
            "create_order".into(),
            "{\"items\": [{\"sku\": \"a1\", \"qty\": 2}, {\"sku\": \"b2\", \"qty\": 5}]}".into(),
            false,
        )]
    );
}

/// An object value beside a scalar: each parameter keeps the order the body
/// wrote them in.
#[test]
fn object_parameters() {
    let text = concat!(
        "to=self<|message|>Shipping.<|eom|>",
        "to=create_order<|message|>",
        "<atem:function_calls>\n<atem:invoke name=\"create_order\">\n",
        "<atem:parameter name=\"shipping\">{\"city\": \"Paris\", \"zip\": 75001}</atem:parameter>\n",
        "<atem:parameter name=\"user_id\">7</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eom|>",
    );
    let outcome = parse(ORDER, true, text);
    assert_eq!(
        outcome.calls,
        vec![(
            "create_order".into(),
            "{\"shipping\": {\"city\": \"Paris\", \"zip\": 75001}, \"user_id\": 7}".into(),
            false,
        )]
    );
}

/// A call with no reasoning channel before it.
#[test]
fn call_without_reasoning() {
    let text = concat!(
        "to=weather.get_weather<|message|>",
        "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
        "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eot|>",
    );
    let outcome = parse(WEATHER, false, text);
    assert_eq!(outcome.reasoning, "");
    assert_eq!(outcome.content, "");
    assert_eq!(
        outcome.calls,
        vec![("get_weather".into(), "{\"city\": \"Paris\"}".into(), false)]
    );
}

/// A string value with significant spaces stays byte for byte.
#[test]
fn padded_string_parameter() {
    let text = concat!(
        "to=self<|message|>Note.<|eom|>",
        "to=echo<|message|>",
        "<atem:function_calls>\n<atem:invoke name=\"echo\">\n",
        "<atem:parameter name=\"text\">  padded value  </atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eom|>",
    );
    let outcome = parse(ECHO, true, text);
    assert_eq!(
        outcome.calls,
        vec![(
            "echo".into(),
            "{\"text\": \"  padded value  \"}".into(),
            false
        )]
    );
}

/// A generation cut inside a parameter: the call still reports, partial, with
/// whatever the reader recovered.
#[test]
fn truncated_call() {
    let text = concat!(
        "to=weather.get_weather<|message|>",
        "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
        "<atem:parameter name=\"city\">Par",
    );
    let outcome = parse(WEATHER, false, text);
    assert_eq!(outcome.content, "");
    let [(name, arguments, partial)] = outcome.calls.as_slice() else {
        panic!("the truncated call still reports: {:?}", outcome.calls);
    };
    assert_eq!(name, "get_weather");
    assert!(*partial, "a call that never closed is partial");
    assert!(
        arguments == "{}" || arguments.is_empty(),
        "an unclosed parameter contributes nothing: {arguments}"
    );
}

/// A bare header mid-body — the model leaves reasoning without `<|eom|>` —
/// is caught by the holdback and still opens the tool channel.
#[test]
fn bare_header_mid_body() {
    let text = concat!(
        "to=self<|message|>I need the weather. to=weather.get_weather<|message|>",
        "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
        "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eom|>",
    );
    let outcome = parse(WEATHER, true, text);
    assert_eq!(outcome.reasoning, "I need the weather.");
    assert_eq!(outcome.content, "");
    assert_eq!(
        outcome.calls,
        vec![("get_weather".into(), "{\"city\": \"Paris\"}".into(), false)]
    );
}

/// Reasoning closed by `<|eom|>` then answer text with no `to=user` header:
/// the boundary id ends the channel, and the bare text that follows is the
/// answer, which is the reading MAX's own reasoning parser produces for a model
/// that skips the header.
#[test]
fn reasoning_then_bare_answer() {
    let text = concat!(
        "to=self<|message|>",
        "The user wants the capital of France. That is Paris.<|eom|>",
        "The capital of France is Paris.<|eot|>",
    );
    let outcome = parse(WEATHER, true, text);
    assert_eq!(
        outcome.reasoning,
        "The user wants the capital of France. That is Paris."
    );
    assert_eq!(outcome.content, "The capital of France is Paris.");
    assert!(outcome.calls.is_empty());
}

/// The message-start id re-emitted mid-generation resets the turn to the
/// header state; the role word that follows never leaks as content.
#[test]
fn message_start_resets_to_the_header() {
    let text = concat!(
        "to=self<|message|>Thinking.<|eom|><|start|>assistant to=user<|message|>",
        "The capital of France is Paris.<|eot|>",
    );
    let outcome = parse(WEATHER, true, text);
    assert_eq!(outcome.reasoning, "Thinking.");
    assert_eq!(outcome.content, "The capital of France is Paris.");
    assert!(outcome.calls.is_empty());
}

/// A message-start header names its recipient after the role word, so a
/// second `assistant to=self` message is reasoning again.
#[test]
fn message_start_header_names_the_recipient_after_the_role() {
    let text = concat!(
        " to=self<|message|>First thought.<|eom|>",
        "<|start|>assistant to=self<|message|>Second thought.<|eom|>",
        "<|start|>assistant to=user<|message|>Paris.<|eot|>",
    );
    let outcome = parse(WEATHER, true, text);
    assert_eq!(outcome.reasoning, "First thought.Second thought.");
    assert_eq!(outcome.content, "Paris.");
    assert!(outcome.calls.is_empty());
}

/// Content before the tool region of the same channel flows as content, the
/// way the checkpoint's tool parser passes text before its section marker.
#[test]
fn text_before_the_section_is_content() {
    let text = concat!(
        "to=weather.get_weather<|message|>",
        "Checking. ",
        "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
        "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eom|>",
    );
    let outcome = parse(WEATHER, false, text);
    assert_eq!(outcome.content, "Checking. ");
    assert_eq!(
        outcome.calls,
        vec![("get_weather".into(), "{\"city\": \"Paris\"}".into(), false)]
    );
}

/// Multibyte UTF-8 through every state that holds bytes back: a walker that
/// scans its bare-header candidate at raw byte offsets slices `&str` inside
/// a code point and panics, which on a live stream kills the serving worker
/// mid-generation (sampled output emits CJK/Cyrillic/Devanagari within the
/// first few tokens). `é`, `中` and `😀` cover the 2-, 3- and 4-byte lengths.
/// Each case runs through `parse`, which reads it whole and one character at
/// a time and requires both readings to agree.
#[test]
fn multibyte_code_points_through_every_holdback_state() {
    // The answer body: the bare-header holdback over a multibyte tail.
    let outcome = parse(
        WEATHER,
        false,
        "to=user<|message|>Answer: é 中 😀 root<|eot|>",
    );
    assert_eq!(outcome.reasoning, "");
    assert_eq!(outcome.content, "Answer: é 中 😀 root");
    assert!(outcome.calls.is_empty());

    // The reasoning body: the same holdback inside `to=self`.
    let outcome = parse(
        WEATHER,
        true,
        concat!(
            "to=self<|message|>Thinking: é 中 😀<|eom|>",
            "to=user<|message|>Answer.<|eot|>",
        ),
    );
    assert_eq!(outcome.reasoning, "Thinking: é 中 😀");
    assert_eq!(outcome.content, "Answer.");

    // The tool channel's body before its section: the holdback runs there
    // too, and the multibyte text must still flow as content.
    let outcome = parse(
        WEATHER,
        false,
        concat!(
            "to=weather.get_weather<|message|>",
            "Checking. é 中 😀<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>",
        ),
    );
    assert_eq!(outcome.content, "Checking. é 中 😀");
    assert_eq!(
        outcome.calls,
        vec![("get_weather".into(), "{\"city\": \"Paris\"}".into(), false)]
    );

    // A header the model grows multibyte before the begin id resolves it:
    // the held bytes route the channel the name names.
    let outcome = parse(WEATHER, true, "to=é根<|message|>中文 body<|eot|>");
    assert_eq!(outcome.reasoning, "");
    assert_eq!(outcome.content, "中文 body");
    assert!(outcome.calls.is_empty());

    // An invoke body carrying multibyte parameter values: the reader must
    // recover them verbatim, escaped the way the template renders JSON.
    let outcome = parse(
        WEATHER,
        false,
        concat!(
            "to=weather.get_weather<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">中文😀</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>",
        ),
    );
    assert_eq!(outcome.content, "");
    assert_eq!(
        outcome.calls,
        vec![(
            "get_weather".into(),
            "{\"city\": \"\\u4e2d\\u6587\\ud83d\\ude00\"}".into(),
            false
        )]
    );
}

/// One full multibyte turn — reasoning with a bare header grown mid-body,
/// the answer, then a tool call — pins what the walker must output on this
/// text: the holdback holds (the bare header never leaks into reasoning),
/// and `parse`'s own whole-versus-split equality carries the streaming
/// half. Its character-at-a-time split is one byte at a time for the ASCII
/// stretches and is the finest split a piece stream can express: a `Text`
/// piece is a `String`, so a code point is the smallest unit it can carry.
#[test]
fn multibyte_turn_whole_and_split_readings_agree() {
    let whole = parse(WEATHER, true, MULTIBYTE_TURN);
    assert_eq!(whole.reasoning, "根 中 😀 é");
    assert_eq!(whole.content, "The é 中 😀 answer.");
    assert_eq!(
        whole.calls,
        vec![(
            "get_weather".into(),
            "{\"city\": \"\\u4e2d\\u6587\\ud83d\\ude00\"}".into(),
            false
        )]
    );
}

/// Every prefix of the same turn, cut at every code-point boundary: a
/// stream can stop anywhere — a max-tokens cut stops at arbitrary bytes —
/// and no cut may panic or leave a call open. The sweep drives the
/// holdback with every candidate tail the full turn grows through, the
/// multibyte ones included, and the invoke reader with every truncation
/// of the call body.
#[test]
fn multibyte_turn_cut_at_every_boundary_never_panics() {
    let spec = spec_from_json(MUSE).expect("the shipped Muse spec is valid");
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
    .expect("the front door plans this request");
    for cut in MULTIBYTE_TURN
        .char_indices()
        .map(|(at, _)| at)
        .chain(std::iter::once(MULTIBYTE_TURN.len()))
    {
        let parser = parser_for(&spec, &constraints.seed).expect("the document builds a parser");
        let events = run(parser, &pieces(&MULTIBYTE_TURN[..cut]));
        let open = events
            .iter()
            .filter(|e| matches!(e, Event::ToolCallStart { .. }))
            .count()
            - events
                .iter()
                .filter(|e| matches!(e, Event::ToolCallEnd { .. }))
                .count();
        assert_eq!(open, 0, "cut {cut}: a call the walker opened must close");
    }
}

const MULTIBYTE_TURN: &str = concat!(
    "to=self<|message|>根 中 😀 é to=user<|message|>",
    "The é 中 😀 answer.<|eom|>",
    " to=weather.get_weather<|message|>",
    "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
    "<atem:parameter name=\"city\">中文😀</atem:parameter>\n",
    "</atem:invoke>\n</atem:function_calls><|eot|>",
);

/// The placebo: the same document with the channel-close id moved onto the
/// turn terminator fails at least one of the readings above, which is what
/// says those readings are pinned to the close marker and not to
/// coincidence. A spec whose `<|eom|>` role is inert would pass every case
/// here unchanged — and this test would fail.
///
/// Under the placebo the `<|eom|>` that closes reasoning is an ordinary id
/// with no structural role, so the reasoning channel never ends: the answer
/// that follows is still reasoning, and the reasoning-then-answer case reads
/// differently. The calls' tool region also never closes on `<|eom|>`, so a
/// call's section tail leaks onward instead of being dropped at the channel
/// close.
#[test]
fn placebo_channel_close_moved_to_the_terminator_fails_a_case() {
    let mut document: serde_json::Value =
        serde_json::from_str(MUSE).expect("the shipped Muse spec is JSON");
    document["call"]["end"]["id"] = serde_json::json!(200_008);
    let placebo = document.to_string();
    let spec = spec_from_json(&placebo).expect("the placebo document is valid");

    // The case whose reading the close id alone decides: the reasoning
    // channel ends at `<|eom|>` and the bare answer text follows, with no
    // header whose begin id could end the channel in its place.
    let reasoning_then_bare_answer = concat!(
        "to=self<|message|>",
        "The user wants the capital of France. That is Paris.<|eom|>",
        "The capital of France is Paris.<|eot|>",
    );
    let one_call = concat!(
        "to=self<|message|>I need the weather.<|eom|>",
        "to=weather.get_weather<|message|>",
        "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
        "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eom|>",
    );
    // The readings the shipped document produces for the same cases, from the
    // tests above: reasoning ends at `<|eom|>` and the answer follows.
    let real = spec_from_json(MUSE).expect("the shipped Muse spec is valid");
    fn read_with(spec: &formatspec::FormatSpec, text: &str) -> Outcome {
        let constraints = plan_constraints(
            spec,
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
        .expect("the document plans");
        let parser = parser_for(spec, &constraints.seed).expect("the document parses");
        assemble(&run(parser, &pieces(text)))
    }
    let mut any_diverged = false;
    for text in [reasoning_then_bare_answer, one_call] {
        if read_with(&spec, text) != read_with(&real, text) {
            any_diverged = true;
        }
    }
    assert!(
        any_diverged,
        "the placebo must change at least one reading; the close id is load-bearing"
    );
}

/// One generation Mach produced on the released checkpoint at temperature 0,
/// a piece per generated token: the four frame markers by spelling, every
/// other token as its decoded text. The expected split is the checkpoint's own
/// parser pair run over the same token ids.
struct Generation {
    tokens: &'static [&'static str],
    reasoning: &'static str,
    content: &'static str,
    calls: &'static [(&'static str, &'static str)],
}

/// Plans the request the orchestrator would, checks the grammar the plan
/// hands the engine, and reads each generation whole and one token at a time.
///
/// Every choice waits for `<|eom|>`, the runtime's thinking-region end, with no
/// trigger id, and closes each parameter on `</atem:parameter>`.
fn check_real(tools: &str, tool_choice: ToolChoice, generations: &[&Generation]) {
    let spec = spec_from_json(MUSE).expect("the shipped Muse spec is valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: tools,
            tool_choice,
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
    let payload = constraints.payload.as_ref().expect("tools need a grammar");
    assert_eq!(payload.gate().suspend_until, vec![TokenId(200_007)]);
    assert!(payload.gate().trigger.is_empty());
    let grammar = serde_json::to_string(payload).expect("the payload serializes");
    assert!(grammar.contains("\"</atem:parameter>\""), "{grammar}");
    assert!(!grammar.contains("<atem:</atem:"), "{grammar}");
    for generation in generations {
        let read = |pieces: Vec<Piece>| {
            let parser =
                parser_for(&spec, &constraints.seed).expect("the document builds a parser");
            assemble(&run(parser, &pieces))
        };
        let whole = read(pieces(&generation.tokens.concat()));
        let streamed = read(
            generation
                .tokens
                .iter()
                .flat_map(|token| pieces(token))
                .collect(),
        );
        let expected = Outcome {
            reasoning: generation.reasoning.to_string(),
            content: generation.content.to_string(),
            calls: generation
                .calls
                .iter()
                .map(|(name, arguments)| (name.to_string(), arguments.to_string(), false))
                .collect(),
        };
        assert_eq!(whole, expected, "read whole");
        assert_eq!(streamed, expected, "read one token at a time");
    }
}

const NEW_TOOLS_AUTO: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "<|message|>",
        "What",
        " is",
        " the",
        " weather",
        " in",
        " Paris",
        "?",
        " Use",
        " the",
        " tool",
        ".\n\n",
        "We",
        " need",
        " to",
        " use",
        " tool",
        " get",
        "_weather",
        " with",
        " city",
        " Paris",
        ".",
        " Probably",
        " city",
        " parameter",
        " =",
        " \"",
        "Paris",
        "\".",
        " Use",
        " tool",
        ".\n\n",
        "We",
        " must",
        " follow",
        " guidelines",
        ":",
        " call",
        " function",
        ".",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=get",
        "_weather",
        "<|message|>",
        "<",
        "atem",
        ":function",
        "_calls",
        ">\n",
        "<",
        "atem",
        ":",
        "invoke",
        " name",
        "=\"",
        "get",
        "_weather",
        "\">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "city",
        "\">",
        "Paris",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "</",
        "atem",
        ":",
        "invoke",
        ">\n",
        "</",
        "atem",
        ":function",
        "_calls",
        ">",
        "<|eot|>",
    ],
    reasoning: "What is the weather in Paris? Use the tool.\n\nWe need to use tool get_weather with city Paris. Probably city parameter = \"Paris\". Use tool.\n\nWe must follow guidelines: call function.",
    content: "",
    calls: &[("get_weather", "{\"city\": \"Paris\"}")],
};

const OLD_TOOLS_AUTO: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "=self",
        " reasoning",
        ":\n",
        "What",
        " is",
        " the",
        " weather",
        " in",
        " Paris",
        "?",
        " Use",
        " the",
        " tool",
        ".\n\n",
        "We",
        " need",
        " to",
        " use",
        " tool",
        " get",
        "_weather",
        " with",
        " city",
        " Paris",
        ".",
        " Probably",
        " city",
        " parameter",
        " is",
        " \"",
        "Paris",
        "\".",
        " Use",
        " tool",
        ".\n\n",
        "We",
        " must",
        " follow",
        " guidelines",
        ":",
        " call",
        " function",
        ".",
        " No",
        " extra",
        " text",
        "?",
        " Probably",
        " we",
        " can",
        " call",
        " function",
        " directly",
        ".",
        " The",
        " instruction",
        " says",
        " use",
        " the",
        " tool",
        ".",
        " So",
        " call",
        " get",
        "_weather",
        ".\n\n",
        "We",
        " need",
        " to",
        " output",
        " function",
        " call",
        ".\n\n",
        "Probably",
        " city",
        " =",
        " \"",
        "Paris",
        "\".",
        " Might",
        " need",
        " city",
        " name",
        " exactly",
        ".",
        " Use",
        " \"",
        "Paris",
        "\".\n\n",
        "Let's",
        " call",
        ".",
        " No",
        " other",
        " info",
        ".\n\n",
        "After",
        " getting",
        " weather",
        ",",
        " we",
        " need",
        " to",
        " respond",
        " with",
        " weather",
        ".",
        " So",
        " first",
        " call",
        " tool",
        ".\n\n",
        "We",
        " should",
        " do",
        " one",
        " function",
        " call",
        " at",
        " a",
        " time",
        ".\n\n",
        "Proceed",
        ".",
        "<|eot|>",
    ],
    reasoning: "",
    content: "",
    calls: &[],
};

const NEW_TOOLS_REQUIRED: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "<|message|>",
        "What",
        " is",
        " the",
        " weather",
        " in",
        " Paris",
        "?",
        " Need",
        " weather",
        ".",
        " Use",
        " get",
        "_weather",
        " tool",
        ".",
        " City",
        " Paris",
        ".",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=get",
        "_weather",
        "<|message|>",
        "<",
        "atem",
        ":function",
        "_calls",
        ">\n",
        "<",
        "atem",
        ":",
        "invoke",
        " name",
        "=\"",
        "get",
        "_weather",
        "\">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "city",
        "\">",
        "Paris",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "</",
        "atem",
        ":",
        "invoke",
        ">",
        "</",
        "atem",
        ":function",
        "_calls",
        ">",
        "<|eot|>",
    ],
    reasoning: "What is the weather in Paris? Need weather. Use get_weather tool. City Paris.",
    content: "",
    calls: &[("get_weather", "{\"city\": \"Paris\"}")],
};

const OLD_TOOLS_REQUIRED: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "<|message|>",
        "What",
        " is",
        " the",
        " weather",
        " in",
        " Paris",
        "?",
        " Need",
        " weather",
        ".",
        " Use",
        " get",
        "_weather",
        " tool",
        ".",
        " City",
        " Paris",
        ".",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=get",
        "_weather",
        "<|message|>",
        "<",
        "atem",
        ":function",
        "_calls",
        ">\n",
        "<",
        "atem",
        ":",
        "invoke",
        " name",
        "=\"",
        "get",
        "_weather",
        "\">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "city",
        "\">",
        "Paris",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "</",
        "atem",
        ":",
        "invoke",
        ">\n",
        "</",
        "atem",
        ":function",
        "_calls",
        ">",
        " Need",
        " weather",
        " in",
        " Paris",
        ".",
        " Probably",
        " Paris",
        ",",
        " France",
        ".",
        " Could",
        " be",
        " Paris",
        " Texas",
        "?",
        " Default",
        " Paris",
        ".",
        " Use",
        " city",
        " Paris",
        ".\n\n",
        "We",
        " need",
        " to",
        " call",
        " tool",
        ".",
        " Then",
        " respond",
        ".\n\n",
        "Let's",
        " call",
        ".",
        " No",
        " other",
        " info",
        ".",
        " Probably",
        " need",
        " city",
        " name",
        ".",
        " Use",
        " \"",
        "Paris",
        "\".",
        " Might",
        " need",
        " \"",
        "Paris",
        ",",
        " France",
        "\".",
        " The",
        " tool",
        " expects",
        " city",
        " string",
        ".",
        " Let's",
        " try",
        " Paris",
        ".\n\n",
        "We",
        " should",
        " follow",
        " guidelines",
        ":",
        " call",
        " tool",
        ".",
        " Then",
        " provide",
        " answer",
        ".\n\n",
        "No",
        " extra",
        " constraints",
        ".\n\n",
        "Proceed",
        ".",
        " Could",
        " also",
        " ask",
        " clarification",
        " but",
        " likely",
        " Paris",
        " France",
        ".\n\n",
        "Let's",
        " call",
        " get",
        "_weather",
        " with",
        " city",
        " Paris",
        ".",
        " Poss",
        "ibly",
        " need",
        " city",
        " parameter",
        ".",
        " Use",
        " \"",
        "Paris",
        "\".\n\n",
        "Ok",
        ".",
        " After",
        " get",
        " result",
        ",",
        " respond",
        " with",
        " weather",
        ".\n\n",
        "We",
        " don't",
        " have",
        " result",
        " yet",
        ".",
        " Assume",
        " tool",
        " returns",
        ".\n\n",
        "We",
        " need",
        " to",
        " output",
        " final",
        " answer",
        " after",
        " tool",
        " call",
        ".\n\n",
        "Let's",
        " do",
        " call",
        ".",
        " Then",
        " wait",
        ".\n\n",
        "Since",
        " we",
        " can't",
        " actually",
        " call",
        "?",
        " We",
        " must",
        " simulate",
        ".",
        " In",
        " this",
        " environment",
        ",",
        " we",
        " can",
        " call",
        " tool",
        ".",
        " Let's",
        " assume",
        " it",
        " returns",
        " something",
        ".\n\n",
        "We",
        " need",
        " to",
        " produce",
        " final",
        " answer",
        ".",
        " Might",
        " need",
        " to",
        " call",
        " first",
        ".\n\n",
        "I'll",
        " call",
        " get",
        "_weather",
        ".",
        " Then",
    ],
    reasoning: "What is the weather in Paris? Need weather. Use get_weather tool. City Paris.",
    content: "",
    calls: &[("get_weather", "{\"city\": \"Paris\"}")],
};

const NEW_TOOL_RESULT_TURN: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "<|message|>",
        "Now",
        " answer",
        " me",
        " in",
        " one",
        " short",
        " sentence",
        ".\n\n",
        "We",
        " need",
        " to",
        " answer",
        " in",
        " one",
        " short",
        " sentence",
        ".",
        " Use",
        " tool",
        " output",
        ":",
        " ",
        "18",
        "C",
        ",",
        " light",
        " rain",
        ".\n\n",
        "We",
        " should",
        " answer",
        ":",
        " The",
        " weather",
        " in",
        " Paris",
        " is",
        " ",
        "18",
        "C",
        " with",
        " light",
        " rain",
        ".",
        " Or",
        " similar",
        ".\n\n",
        "One",
        " short",
        " sentence",
        ".",
        " Probably",
        " comply",
        ".\n\n",
        "No",
        " extra",
        " info",
        ".",
        " Should",
        " we",
        " cite",
        "?",
        " Probably",
        " just",
        " answer",
        ".\n\n",
        "User",
        " asked",
        ":",
        " What",
        " is",
        " the",
        " weather",
        " in",
        " Paris",
        "?",
        " Use",
        " the",
        " tool",
        ".",
        " We",
        " used",
        " tool",
        ".",
        " Now",
        " answer",
        " me",
        " in",
        " one",
        " short",
        " sentence",
        ".\n\n",
        "Provide",
        " one",
        " short",
        " sentence",
        ".\n\n",
        "Poss",
        "ibly",
        ":",
        " It's",
        " ",
        "18",
        "°C",
        " and",
        " lightly",
        " raining",
        " in",
        " Paris",
        ".\n\n",
        "Make",
        " sure",
        " one",
        " sentence",
        ".\n\n",
        "We",
        " should",
        " not",
        " add",
        " extra",
        " sentences",
        ".\n\n",
        "Output",
        ":",
        " The",
        " weather",
        " in",
        " Paris",
        " is",
        " ",
        "18",
        "°C",
        " with",
        " light",
        " rain",
        ".\n\n",
        "That's",
        " one",
        " sentence",
        ".\n\n",
        "Ensure",
        " compliance",
        ".\n\n",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=user",
        "<|message|>",
        "The",
        " weather",
        " in",
        " Paris",
        " is",
        " ",
        "18",
        "°C",
        " with",
        " light",
        " rain",
        ".",
        "<|eot|>",
    ],
    reasoning: "Now answer me in one short sentence.\n\nWe need to answer in one short sentence. Use tool output: 18C, light rain.\n\nWe should answer: The weather in Paris is 18C with light rain. Or similar.\n\nOne short sentence. Probably comply.\n\nNo extra info. Should we cite? Probably just answer.\n\nUser asked: What is the weather in Paris? Use the tool. We used tool. Now answer me in one short sentence.\n\nProvide one short sentence.\n\nPossibly: It's 18°C and lightly raining in Paris.\n\nMake sure one sentence.\n\nWe should not add extra sentences.\n\nOutput: The weather in Paris is 18°C with light rain.\n\nThat's one sentence.\n\nEnsure compliance.\n\n",
    content: "The weather in Paris is 18°C with light rain.",
    calls: &[],
};

const NEW_P0_REQUIRED: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "<|message|>",
        "What",
        " is",
        " the",
        " weather",
        " in",
        " Paris",
        " right",
        " now",
        "?\n\n",
        "We",
        " need",
        " weather",
        " in",
        " Paris",
        " right",
        " now",
        ".",
        " Use",
        " get",
        "_weather",
        ".",
        " city",
        " =",
        " Paris",
        ".",
        " unit",
        "?",
        " Not",
        " specified",
        ".",
        " Could",
        " default",
        " to",
        " celsius",
        "?",
        " Might",
        " ask",
        "?",
        " Probably",
        " provide",
        " both",
        "?",
        " Could",
        " choose",
        " celsius",
        ".",
        " Might",
        " need",
        " unit",
        " parameter",
        ".",
        " Optional",
        "?",
        " Required",
        " city",
        ".",
        " unit",
        " enum",
        " celsius",
        " fahrenheit",
        ".",
        " Not",
        " required",
        ".",
        " Could",
        " omit",
        "?",
        " Schema",
        " says",
        " required",
        " [\"",
        "city",
        "\"].",
        " unit",
        " optional",
        ".",
        " Could",
        " provide",
        " default",
        " celsius",
        ".",
        " Let's",
        " call",
        " get",
        "_weather",
        " with",
        " city",
        " Paris",
        ",",
        " unit",
        " celsius",
        ".\n\n",
        "We",
        " should",
        " follow",
        " guidelines",
        ":",
        " one",
        " function",
        " at",
        " a",
        " time",
        ".",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=get",
        "_weather",
        "<|message|>",
        "<",
        "atem",
        ":function",
        "_calls",
        ">\n",
        "<",
        "atem",
        ":",
        "invoke",
        " name",
        "=\"",
        "get",
        "_weather",
        "\">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "city",
        "\">",
        "Paris",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "unit",
        "\">",
        "c",
        "elsius",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "</",
        "atem",
        ":",
        "invoke",
        ">",
        "</",
        "atem",
        ":function",
        "_calls",
        ">",
        "<|eot|>",
    ],
    reasoning: "What is the weather in Paris right now?\n\nWe need weather in Paris right now. Use get_weather. city = Paris. unit? Not specified. Could default to celsius? Might ask? Probably provide both? Could choose celsius. Might need unit parameter. Optional? Required city. unit enum celsius fahrenheit. Not required. Could omit? Schema says required [\"city\"]. unit optional. Could provide default celsius. Let's call get_weather with city Paris, unit celsius.\n\nWe should follow guidelines: one function at a time.",
    content: "",
    calls: &[(
        "get_weather",
        "{\"city\": \"Paris\", \"unit\": \"celsius\"}",
    )],
};

const NEW_P0_NAMED_CURRENCY: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "<|message|>",
        "What",
        " is",
        " the",
        " weather",
        " in",
        " Paris",
        " right",
        " now",
        "?\n\n",
        "We",
        " need",
        " weather",
        " in",
        " Paris",
        " right",
        " now",
        ".",
        " Use",
        " get",
        "_weather",
        ".",
        " city",
        " =",
        " Paris",
        ".",
        " unit",
        "?",
        " Not",
        " specified",
        ".",
        " Could",
        " default",
        " to",
        " celsius",
        "?",
        " Might",
        " ask",
        "?",
        " Probably",
        " provide",
        " both",
        "?",
        " Could",
        " choose",
        " celsius",
        ".",
        " Might",
        " need",
        " unit",
        " parameter",
        ".",
        " Optional",
        "?",
        " Required",
        " city",
        ".",
        " unit",
        " enum",
        " celsius",
        " fahrenheit",
        ".",
        " Not",
        " required",
        ".",
        " Could",
        " omit",
        "?",
        " Schema",
        " says",
        " required",
        " [\"",
        "city",
        "\"].",
        " unit",
        " optional",
        ".",
        " Could",
        " provide",
        " default",
        " celsius",
        ".",
        " Let's",
        " call",
        " get",
        "_weather",
        " with",
        " city",
        " Paris",
        ",",
        " unit",
        " celsius",
        ".\n\n",
        "We",
        " should",
        " follow",
        " guidelines",
        ":",
        " one",
        " function",
        " at",
        " a",
        " time",
        ".",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=",
        "convert",
        "_currency",
        "<|message|>",
        "<",
        "atem",
        ":function",
        "_calls",
        ">\n",
        "<",
        "atem",
        ":",
        "invoke",
        " name",
        "=\"",
        "convert",
        "_currency",
        "\">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "amount",
        "\">",
        "0",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "from",
        "_currency",
        "\">",
        "USD",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "to",
        "_currency",
        "\">",
        "EUR",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "</",
        "atem",
        ":",
        "invoke",
        ">",
        "</",
        "atem",
        ":function",
        "_calls",
        ">",
        "<|eot|>",
    ],
    reasoning: "What is the weather in Paris right now?\n\nWe need weather in Paris right now. Use get_weather. city = Paris. unit? Not specified. Could default to celsius? Might ask? Probably provide both? Could choose celsius. Might need unit parameter. Optional? Required city. unit enum celsius fahrenheit. Not required. Could omit? Schema says required [\"city\"]. unit optional. Could provide default celsius. Let's call get_weather with city Paris, unit celsius.\n\nWe should follow guidelines: one function at a time.",
    content: "",
    calls: &[(
        "convert_currency",
        "{\"amount\": 0, \"from_currency\": \"USD\", \"to_currency\": \"EUR\"}",
    )],
};

const NEW_P0_NAMED_FLIGHTS: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "<|message|>",
        "What",
        " is",
        " the",
        " weather",
        " in",
        " Paris",
        " right",
        " now",
        "?\n\n",
        "We",
        " need",
        " weather",
        " in",
        " Paris",
        " right",
        " now",
        ".",
        " Use",
        " get",
        "_weather",
        ".",
        " city",
        " =",
        " Paris",
        ".",
        " unit",
        "?",
        " Not",
        " specified",
        ".",
        " Could",
        " default",
        " to",
        " celsius",
        "?",
        " Might",
        " ask",
        "?",
        " Probably",
        " provide",
        " both",
        "?",
        " Could",
        " choose",
        " celsius",
        ".",
        " Might",
        " need",
        " unit",
        " parameter",
        ".",
        " Optional",
        "?",
        " Required",
        " city",
        ".",
        " unit",
        " enum",
        " celsius",
        " fahrenheit",
        ".",
        " Not",
        " required",
        ".",
        " Could",
        " omit",
        "?",
        " Schema",
        " says",
        " required",
        " [\"",
        "city",
        "\"].",
        " unit",
        " optional",
        ".",
        " Could",
        " provide",
        " default",
        " celsius",
        ".",
        " Let's",
        " call",
        " get",
        "_weather",
        " with",
        " city",
        " Paris",
        ",",
        " unit",
        " celsius",
        ".\n\n",
        "We",
        " should",
        " follow",
        " guidelines",
        ":",
        " one",
        " function",
        " at",
        " a",
        " time",
        ".",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=",
        "search",
        "_fl",
        "ights",
        "<|message|>",
        "<",
        "atem",
        ":function",
        "_calls",
        ">\n",
        "<",
        "atem",
        ":",
        "invoke",
        " name",
        "=\"",
        "search",
        "_fl",
        "ights",
        "\">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "origin",
        "\"></",
        "atem",
        ":",
        "parameter",
        ">\n",
        "</",
        "atem",
        ":",
        "invoke",
        ">",
        "</",
        "atem",
        ":function",
        "_calls",
        ">",
        "<|eot|>",
    ],
    reasoning: "What is the weather in Paris right now?\n\nWe need weather in Paris right now. Use get_weather. city = Paris. unit? Not specified. Could default to celsius? Might ask? Probably provide both? Could choose celsius. Might need unit parameter. Optional? Required city. unit enum celsius fahrenheit. Not required. Could omit? Schema says required [\"city\"]. unit optional. Could provide default celsius. Let's call get_weather with city Paris, unit celsius.\n\nWe should follow guidelines: one function at a time.",
    content: "",
    calls: &[("search_flights", "{\"origin\": \"\"}")],
};

const NEW_P1_REQUIRED: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "<|message|>",
        "How",
        " much",
        " is",
        " ",
        "250",
        " US",
        " dollars",
        " in",
        " euros",
        "?\n\n",
        "We",
        " need",
        " convert",
        " currency",
        ".",
        " Use",
        " convert",
        "_currency",
        " tool",
        ".",
        " amount",
        " ",
        "250",
        ",",
        " from",
        "_currency",
        " USD",
        ",",
        " to",
        "_currency",
        " EUR",
        "?",
        " Probably",
        " EUR",
        ".",
        " ISO",
        " ",
        "421",
        "7",
        ":",
        " USD",
        ",",
        " EUR",
        ".\n\n",
        "We",
        " need",
        " call",
        " convert",
        "_currency",
        ".\n\n",
        "No",
        " other",
        " info",
        ".",
        " Just",
        " do",
        " conversion",
        ".\n\n",
        "We",
        " should",
        " follow",
        " guidelines",
        ":",
        " one",
        " function",
        " at",
        " a",
        " time",
        ".",
        " So",
        " call",
        " convert",
        "_currency",
        ".\n\n",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=",
        "convert",
        "_currency",
        "<|message|>",
        "<",
        "atem",
        ":function",
        "_calls",
        ">\n",
        "<",
        "atem",
        ":",
        "invoke",
        " name",
        "=\"",
        "convert",
        "_currency",
        "\">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "amount",
        "\">",
        "250",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "from",
        "_currency",
        "\">",
        "USD",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "to",
        "_currency",
        "\">",
        "EUR",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "</",
        "atem",
        ":",
        "invoke",
        ">",
        "</",
        "atem",
        ":function",
        "_calls",
        ">",
        "<|eot|>",
    ],
    reasoning: "How much is 250 US dollars in euros?\n\nWe need convert currency. Use convert_currency tool. amount 250, from_currency USD, to_currency EUR? Probably EUR. ISO 4217: USD, EUR.\n\nWe need call convert_currency.\n\nNo other info. Just do conversion.\n\nWe should follow guidelines: one function at a time. So call convert_currency.\n\n",
    content: "",
    calls: &[(
        "convert_currency",
        "{\"amount\": 250, \"from_currency\": \"USD\", \"to_currency\": \"EUR\"}",
    )],
};

const NEW_P1_NAMED_WEATHER: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "<|message|>",
        "How",
        " much",
        " is",
        " ",
        "250",
        " US",
        " dollars",
        " in",
        " euros",
        "?\n\n",
        "We",
        " need",
        " convert",
        " currency",
        ".",
        " Use",
        " convert",
        "_currency",
        " tool",
        ".",
        " amount",
        " ",
        "250",
        ",",
        " from",
        "_currency",
        " USD",
        ",",
        " to",
        "_currency",
        " EUR",
        "?",
        " Probably",
        " EUR",
        ".",
        " ISO",
        " ",
        "421",
        "7",
        ":",
        " USD",
        ",",
        " EUR",
        ".\n\n",
        "We",
        " need",
        " call",
        " convert",
        "_currency",
        ".\n\n",
        "No",
        " other",
        " info",
        ".",
        " Just",
        " do",
        " conversion",
        ".\n\n",
        "We",
        " should",
        " follow",
        " guidelines",
        ":",
        " one",
        " function",
        " at",
        " a",
        " time",
        ".",
        " So",
        " call",
        " convert",
        "_currency",
        ".\n\n",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=",
        "ge",
        "t",
        "_weather",
        "<|message|>",
        "<",
        "atem",
        ":function",
        "_calls",
        ">\n",
        "<",
        "atem",
        ":",
        "invoke",
        " name",
        "=\"",
        "get",
        "_weather",
        "\">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "city",
        "\"></",
        "atem",
        ":",
        "parameter",
        ">\n",
        "</",
        "atem",
        ":",
        "invoke",
        ">",
        "</",
        "atem",
        ":function",
        "_calls",
        ">",
        "<|eot|>",
    ],
    reasoning: "How much is 250 US dollars in euros?\n\nWe need convert currency. Use convert_currency tool. amount 250, from_currency USD, to_currency EUR? Probably EUR. ISO 4217: USD, EUR.\n\nWe need call convert_currency.\n\nNo other info. Just do conversion.\n\nWe should follow guidelines: one function at a time. So call convert_currency.\n\n",
    content: "",
    calls: &[("get_weather", "{\"city\": \"\"}")],
};

const NEW_P1_NAMED_FLIGHTS: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "<|message|>",
        "How",
        " much",
        " is",
        " ",
        "250",
        " US",
        " dollars",
        " in",
        " euros",
        "?\n\n",
        "We",
        " need",
        " convert",
        " currency",
        ".",
        " Use",
        " convert",
        "_currency",
        " tool",
        ".",
        " amount",
        " ",
        "250",
        ",",
        " from",
        "_currency",
        " USD",
        ",",
        " to",
        "_currency",
        " EUR",
        "?",
        " Probably",
        " EUR",
        ".",
        " ISO",
        " ",
        "421",
        "7",
        ":",
        " USD",
        ",",
        " EUR",
        ".\n\n",
        "We",
        " need",
        " call",
        " convert",
        "_currency",
        ".\n\n",
        "No",
        " other",
        " info",
        ".",
        " Just",
        " do",
        " conversion",
        ".\n\n",
        "We",
        " should",
        " follow",
        " guidelines",
        ":",
        " one",
        " function",
        " at",
        " a",
        " time",
        ".",
        " So",
        " call",
        " convert",
        "_currency",
        ".\n\n",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=",
        "search",
        "_fl",
        "ights",
        "<|message|>",
        "<",
        "atem",
        ":function",
        "_calls",
        ">\n",
        "<",
        "atem",
        ":",
        "invoke",
        " name",
        "=\"",
        "search",
        "_fl",
        "ights",
        "\">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "origin",
        "\"></",
        "atem",
        ":",
        "parameter",
        ">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "destination",
        "\"></",
        "atem",
        ":",
        "parameter",
        ">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "date",
        "\"></",
        "atem",
        ":",
        "parameter",
        ">\n",
        "</",
        "atem",
        ":",
        "invoke",
        ">",
        "</",
        "atem",
        ":function",
        "_calls",
        ">",
        "<|eot|>",
    ],
    reasoning: "How much is 250 US dollars in euros?\n\nWe need convert currency. Use convert_currency tool. amount 250, from_currency USD, to_currency EUR? Probably EUR. ISO 4217: USD, EUR.\n\nWe need call convert_currency.\n\nNo other info. Just do conversion.\n\nWe should follow guidelines: one function at a time. So call convert_currency.\n\n",
    content: "",
    calls: &[(
        "search_flights",
        "{\"origin\": \"\", \"destination\": \"\", \"date\": \"\"}",
    )],
};

const NEW_P2_REQUIRED: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "<|message|>",
        "Find",
        " me",
        " a",
        " flight",
        " from",
        " S",
        "FO",
        " to",
        " JFK",
        " on",
        " ",
        "202",
        "6",
        "-",
        "11",
        "-",
        "03",
        " for",
        " two",
        " people",
        ".\n\n",
        "We",
        " need",
        " search",
        "_fl",
        "ights",
        ".",
        " Parameters",
        ":",
        " origin",
        ",",
        " destination",
        ",",
        " date",
        ",",
        " passengers",
        ".",
        " origin",
        " S",
        "FO",
        ",",
        " destination",
        " JFK",
        ",",
        " date",
        " ",
        "202",
        "6",
        "-",
        "11",
        "-",
        "03",
        ",",
        " passengers",
        " ",
        "2",
        ".\n\n",
        "We",
        " can",
        " call",
        " search",
        "_fl",
        "ights",
        ".",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=",
        "search",
        "_fl",
        "ights",
        "<|message|>",
        "<",
        "atem",
        ":function",
        "_calls",
        ">\n",
        "<",
        "atem",
        ":",
        "invoke",
        " name",
        "=\"",
        "search",
        "_fl",
        "ights",
        "\">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "origin",
        "\">",
        "S",
        "FO",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "destination",
        "\">",
        "J",
        "FK",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "date",
        "\">",
        "202",
        "6",
        "-",
        "11",
        "-",
        "03",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "pass",
        "engers",
        "\">",
        "2",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "</",
        "atem",
        ":",
        "invoke",
        ">",
        "</",
        "atem",
        ":function",
        "_calls",
        ">",
        "<|eot|>",
    ],
    reasoning: "Find me a flight from SFO to JFK on 2026-11-03 for two people.\n\nWe need search_flights. Parameters: origin, destination, date, passengers. origin SFO, destination JFK, date 2026-11-03, passengers 2.\n\nWe can call search_flights.",
    content: "",
    calls: &[(
        "search_flights",
        "{\"origin\": \"SFO\", \"destination\": \"JFK\", \"date\": \"2026-11-03\", \"passengers\": 2}",
    )],
};

const NEW_P2_NAMED_WEATHER: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "<|message|>",
        "Find",
        " me",
        " a",
        " flight",
        " from",
        " S",
        "FO",
        " to",
        " JFK",
        " on",
        " ",
        "202",
        "6",
        "-",
        "11",
        "-",
        "03",
        " for",
        " two",
        " people",
        ".\n\n",
        "We",
        " need",
        " search",
        "_fl",
        "ights",
        ".",
        " Parameters",
        ":",
        " origin",
        ",",
        " destination",
        ",",
        " date",
        ",",
        " passengers",
        ".",
        " origin",
        " S",
        "FO",
        ",",
        " destination",
        " JFK",
        ",",
        " date",
        " ",
        "202",
        "6",
        "-",
        "11",
        "-",
        "03",
        ",",
        " passengers",
        " ",
        "2",
        ".\n\n",
        "We",
        " can",
        " call",
        " search",
        "_fl",
        "ights",
        ".",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=",
        "ge",
        "t",
        "_weather",
        "<|message|>",
        "<",
        "atem",
        ":function",
        "_calls",
        ">\n",
        "<",
        "atem",
        ":",
        "invoke",
        " name",
        "=\"",
        "get",
        "_weather",
        "\">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "city",
        "\">",
        "S",
        "FO",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "</",
        "atem",
        ":",
        "invoke",
        ">",
        "</",
        "atem",
        ":function",
        "_calls",
        ">",
        "<|eot|>",
    ],
    reasoning: "Find me a flight from SFO to JFK on 2026-11-03 for two people.\n\nWe need search_flights. Parameters: origin, destination, date, passengers. origin SFO, destination JFK, date 2026-11-03, passengers 2.\n\nWe can call search_flights.",
    content: "",
    calls: &[("get_weather", "{\"city\": \"SFO\"}")],
};

const NEW_P2_NAMED_CURRENCY: Generation = Generation {
    tokens: &[
        " to",
        "=self",
        "<|message|>",
        "Find",
        " me",
        " a",
        " flight",
        " from",
        " S",
        "FO",
        " to",
        " JFK",
        " on",
        " ",
        "202",
        "6",
        "-",
        "11",
        "-",
        "03",
        " for",
        " two",
        " people",
        ".\n\n",
        "We",
        " need",
        " search",
        "_fl",
        "ights",
        ".",
        " Parameters",
        ":",
        " origin",
        ",",
        " destination",
        ",",
        " date",
        ",",
        " passengers",
        ".",
        " origin",
        " S",
        "FO",
        ",",
        " destination",
        " JFK",
        ",",
        " date",
        " ",
        "202",
        "6",
        "-",
        "11",
        "-",
        "03",
        ",",
        " passengers",
        " ",
        "2",
        ".\n\n",
        "We",
        " can",
        " call",
        " search",
        "_fl",
        "ights",
        ".",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=",
        "convert",
        "_currency",
        "<|message|>",
        "<",
        "atem",
        ":function",
        "_calls",
        ">\n",
        "<",
        "atem",
        ":",
        "invoke",
        " name",
        "=\"",
        "convert",
        "_currency",
        "\">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "amount",
        "\">",
        "0",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "from",
        "_currency",
        "\">",
        "USD",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "<",
        "atem",
        ":",
        "parameter",
        " name",
        "=\"",
        "to",
        "_currency",
        "\">",
        "USD",
        "</",
        "atem",
        ":",
        "parameter",
        ">\n",
        "</",
        "atem",
        ":",
        "invoke",
        ">",
        "</",
        "atem",
        ":function",
        "_calls",
        ">",
        "<|eot|>",
    ],
    reasoning: "Find me a flight from SFO to JFK on 2026-11-03 for two people.\n\nWe need search_flights. Parameters: origin, destination, date, passengers. origin SFO, destination JFK, date 2026-11-03, passengers 2.\n\nWe can call search_flights.",
    content: "",
    calls: &[(
        "convert_currency",
        "{\"amount\": 0, \"from_currency\": \"USD\", \"to_currency\": \"USD\"}",
    )],
};

const REAL_TOOLS_0: &str = r#"[{"type":"function","function":{"name":"get_weather","description":"Weather in one city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#;
const REAL_TOOLS_1: &str = r#"[{"type":"function","function":{"name":"get_weather","description":"Current weather in one city.","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"],"additionalProperties":false}}},{"type":"function","function":{"name":"convert_currency","description":"Convert an amount between two ISO 4217 currencies.","parameters":{"type":"object","properties":{"amount":{"type":"number"},"from_currency":{"type":"string"},"to_currency":{"type":"string"}},"required":["amount","from_currency","to_currency"],"additionalProperties":false}}},{"type":"function","function":{"name":"search_flights","description":"Search flights between two airports on a date.","parameters":{"type":"object","properties":{"origin":{"type":"string"},"destination":{"type":"string"},"date":{"type":"string"},"passengers":{"type":"integer","minimum":1}},"required":["origin","destination","date"],"additionalProperties":false}}}]"#;

#[test]
fn real_tools_auto() {
    check_real(
        REAL_TOOLS_0,
        ToolChoice::Auto,
        &[&NEW_TOOLS_AUTO, &OLD_TOOLS_AUTO],
    );
}

#[test]
fn real_tools_required() {
    check_real(
        REAL_TOOLS_0,
        ToolChoice::Required,
        &[&NEW_TOOLS_REQUIRED, &OLD_TOOLS_REQUIRED],
    );
}

#[test]
fn real_tools_named() {
    check_real(
        REAL_TOOLS_0,
        ToolChoice::Named("get_weather".into()),
        &[&NEW_TOOLS_REQUIRED, &OLD_TOOLS_REQUIRED],
    );
}

#[test]
fn real_tool_result_turn() {
    check_real(REAL_TOOLS_0, ToolChoice::Auto, &[&NEW_TOOL_RESULT_TURN]);
}

#[test]
fn real_p0_required() {
    check_real(REAL_TOOLS_1, ToolChoice::Required, &[&NEW_P0_REQUIRED]);
}

#[test]
fn real_p0_named_weather() {
    check_real(
        REAL_TOOLS_1,
        ToolChoice::Named("get_weather".into()),
        &[&NEW_P0_REQUIRED],
    );
}

#[test]
fn real_p0_named_currency() {
    check_real(
        REAL_TOOLS_1,
        ToolChoice::Named("convert_currency".into()),
        &[&NEW_P0_NAMED_CURRENCY],
    );
}

#[test]
fn real_p0_named_flights() {
    check_real(
        REAL_TOOLS_1,
        ToolChoice::Named("search_flights".into()),
        &[&NEW_P0_NAMED_FLIGHTS],
    );
}

#[test]
fn real_p1_required() {
    check_real(REAL_TOOLS_1, ToolChoice::Required, &[&NEW_P1_REQUIRED]);
}

#[test]
fn real_p1_named_weather() {
    check_real(
        REAL_TOOLS_1,
        ToolChoice::Named("get_weather".into()),
        &[&NEW_P1_NAMED_WEATHER],
    );
}

#[test]
fn real_p1_named_currency() {
    check_real(
        REAL_TOOLS_1,
        ToolChoice::Named("convert_currency".into()),
        &[&NEW_P1_REQUIRED],
    );
}

#[test]
fn real_p1_named_flights() {
    check_real(
        REAL_TOOLS_1,
        ToolChoice::Named("search_flights".into()),
        &[&NEW_P1_NAMED_FLIGHTS],
    );
}

#[test]
fn real_p2_required() {
    check_real(REAL_TOOLS_1, ToolChoice::Required, &[&NEW_P2_REQUIRED]);
}

#[test]
fn real_p2_named_weather() {
    check_real(
        REAL_TOOLS_1,
        ToolChoice::Named("get_weather".into()),
        &[&NEW_P2_NAMED_WEATHER],
    );
}

#[test]
fn real_p2_named_currency() {
    check_real(
        REAL_TOOLS_1,
        ToolChoice::Named("convert_currency".into()),
        &[&NEW_P2_NAMED_CURRENCY],
    );
}

#[test]
fn real_p2_named_flights() {
    check_real(
        REAL_TOOLS_1,
        ToolChoice::Named("search_flights".into()),
        &[&NEW_P2_REQUIRED],
    );
}

/// Argument values held to the tool's schema: the template writes a string
/// bare and every other type as JSON, so the same text can be either, and only
/// the schema tells which. The shapes are the llm-fuzz `tc_schema_enforcement`
/// cases a schema-free reading failed.
mod schema_values {
    use serde_json::{Value, json};

    use super::*;

    fn plan(tools: &str, tool_choice: ToolChoice) -> formatspec::Constraints {
        let spec = spec_from_json(MUSE).expect("the shipped Muse spec is valid");
        plan_constraints(
            &spec,
            &ConstraintRequest {
                tools_json: tools,
                tool_choice,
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
        .expect("the front door plans this request")
    }

    /// The one call's arguments when the model writes `parameters` in
    /// `name`'s invoke, under `tool_choice`.
    fn arguments(
        tools: &str,
        tool_choice: ToolChoice,
        name: &str,
        parameters: &[(&str, &str)],
    ) -> Value {
        let spec = spec_from_json(MUSE).expect("the shipped Muse spec is valid");
        let constraints = plan(tools, tool_choice);
        let body: String = parameters
            .iter()
            .map(|(key, value)| {
                format!("<atem:parameter name=\"{key}\">{value}</atem:parameter>\n")
            })
            .collect();
        let text = format!(
            "to=self<|message|>Calling.<|eom|><|start|>assistant to={name}<|message|>\
             <atem:function_calls>\n<atem:invoke name=\"{name}\">\n{body}\
             </atem:invoke>\n</atem:function_calls><|eom|>"
        );
        let parser = parser_for(&spec, &constraints.seed).expect("the document builds a parser");
        let outcome = assemble(&run(parser, &pieces(&text)));
        let [(called, arguments, false)] = outcome.calls.as_slice() else {
            panic!("one whole call: {outcome:?}");
        };
        assert_eq!(called, name);
        serde_json::from_str(arguments).expect("JSON arguments")
    }

    fn tool(name: &str, parameters: &Value) -> String {
        json!([{"type": "function", "function": {
            "name": name, "strict": true, "parameters": parameters,
        }}])
        .to_string()
    }

    const CHOICES: [fn() -> ToolChoice; 2] = [|| ToolChoice::Auto, || ToolChoice::Required];

    #[test]
    fn a_string_const_written_as_a_number_stays_a_string() {
        let tools = tool(
            "create_spec",
            &json!({"type": "object", "properties": {
                "version": {"const": "2.0"}, "name": {"type": "string"},
            }, "required": ["version", "name"], "additionalProperties": false}),
        );
        for choice in CHOICES {
            assert_eq!(
                arguments(
                    &tools,
                    choice(),
                    "create_spec",
                    &[("version", "2.0"), ("name", "my-api")]
                ),
                json!({"version": "2.0", "name": "my-api"})
            );
        }
    }

    #[test]
    fn string_fields_written_as_numbers_stay_strings() {
        let fields = [
            ("name", "Jane Smith"),
            ("email", "jane@acme.com"),
            ("phone", "555-1234"),
            ("address", "100 Main St"),
            ("city", "Springfield"),
            ("state", "IL"),
            ("zip_code", "62701"),
            ("country", "US"),
            ("company", "Acme Corp"),
            ("title", "Senior Engineer"),
            ("department", "Engineering"),
            ("team", "Platform"),
            ("manager", "Bob Jones"),
            ("start_date", "2025-01-15"),
            ("office", "HQ"),
            ("floor", "3"),
            ("desk", "D42"),
            ("badge_id", "B-9876"),
            ("role", "engineer"),
            ("level", "senior"),
        ];
        let names: Vec<&str> = fields.iter().map(|(name, _)| *name).collect();
        let tools = tool(
            "register_employee",
            &json!({"type": "object",
                "properties": names.iter().map(|n| (n.to_string(), json!({"type": "string"})))
                    .collect::<serde_json::Map<_, _>>(),
                "required": names, "additionalProperties": false}),
        );
        let expected: serde_json::Map<String, Value> = fields
            .iter()
            .map(|(name, value)| (name.to_string(), json!(value)))
            .collect();
        for choice in CHOICES {
            assert_eq!(
                arguments(&tools, choice(), "register_employee", &fields),
                Value::Object(expected.clone())
            );
        }
    }

    /// Every other type still decodes JSON-first, and a union keeps a value
    /// whose JSON reading no branch takes as its text.
    #[test]
    fn other_types_decode_as_json() {
        let tools = tool(
            "lookup",
            &json!({"type": "object", "properties": {
                "id": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                "count": {"type": "integer"},
                "tags": {"type": ["array", "null"], "items": {"type": "string"}},
                "quoted": {"type": "string"},
            }}),
        );
        assert_eq!(
            arguments(
                &tools,
                ToolChoice::Required,
                "lookup",
                &[
                    ("id", "3.14159"),
                    ("count", "42"),
                    ("tags", "[\"a\", \"b\"]"),
                    ("quoted", "\"x\""),
                ]
            ),
            json!({"id": "3.14159", "count": 42, "tags": ["a", "b"], "quoted": "\"x\""})
        );
        assert_eq!(
            arguments(&tools, ToolChoice::Required, "lookup", &[("id", "7")]),
            json!({"id": 7})
        );
    }

    /// The parameter tags the forced grammar folds for one invoke.
    fn parameter_tags(tools: &str) -> Vec<Value> {
        let constraints = plan(tools, ToolChoice::Required);
        let payload = constraints.payload.expect("a forced choice has a grammar");
        let wire: Value = serde_json::to_value(&payload).expect("the payload serializes");
        let mut tags = Vec::new();
        fn walk(node: &Value, tags: &mut Vec<Value>) {
            match node {
                Value::Object(map) => {
                    if map.get("type") == Some(&json!("tag"))
                        && map["begin"]
                            .as_str()
                            .is_some_and(|begin| begin.starts_with("<atem:parameter"))
                    {
                        tags.push(node.clone());
                    }
                    map.values().for_each(|value| walk(value, tags));
                }
                Value::Array(items) => items.iter().for_each(|item| walk(item, tags)),
                _ => {}
            }
        }
        walk(&wire, &mut tags);
        // The message form and the bare section each carry the invoke.
        tags.truncate(tags.len() / 2);
        tags
    }

    /// A forced grammar folds each value schema: a string bare, a string
    /// `const` or `enum` spelled, every other type a `json_schema` node with
    /// the root's `$defs`, and an open object's extra names exclude the
    /// declared ones.
    #[test]
    fn the_forced_grammar_folds_each_value_schema() {
        let tools = tool(
            "create_task",
            &json!({"type": "object", "properties": {
                "name": {"type": "string"},
                "priority": {"anyOf": [
                    {"type": "string", "enum": ["low", "high"]}, {"type": "integer"},
                ]},
                "owner": {"$ref": "#/$defs/User"},
            }, "required": ["name"], "$defs": {"User": {"type": "object"}}}),
        );
        let tags = parameter_tags(&tools);
        let contents: Vec<&Value> = tags.iter().map(|tag| &tag["content"]).collect();
        assert_eq!(
            contents[0],
            &json!({"type": "any_text", "excludes": ["</atem:parameter>"]})
        );
        assert_eq!(contents[1]["type"], "or");
        assert_eq!(
            contents[1]["elements"][0],
            json!({"type": "or", "elements": [
                {"type": "const_string", "value": "low"},
                {"type": "const_string", "value": "high"},
            ]})
        );
        assert_eq!(contents[1]["elements"][1]["json_schema"]["type"], "integer");
        assert_eq!(
            contents[2]["json_schema"],
            json!({"type": "object", "$defs": {"User": {"type": "object"}}})
        );
        let extra = &contents[3]["elements"][0]["pattern"];
        assert!(
            extra
                .as_str()
                .is_some_and(|p| p.starts_with(r#"[^"<>nop]"#)),
            "{extra}"
        );
    }

    /// A string type whose `const` or `enum` spells no string has no bare
    /// branch: the value is its JSON part alone, or, with none, unsatisfiable
    /// and reported.
    #[test]
    fn a_string_type_with_no_string_literal_has_no_bare_branch() {
        let tools = tool(
            "set_code",
            &json!({"type": "object", "properties": {
                "code": {"type": ["string", "integer"], "enum": [1, 2, 3]},
                "none": {"type": ["string", "null"], "enum": [null]},
            }, "required": ["code", "none"], "additionalProperties": false}),
        );
        let contents: Vec<Value> = parameter_tags(&tools)
            .into_iter()
            .map(|tag| tag["content"].clone())
            .collect();
        assert_eq!(
            contents[0]["json_schema"],
            json!({"type": "integer", "enum": [1, 2, 3]})
        );
        assert_eq!(
            contents[1]["json_schema"],
            json!({"type": "null", "enum": [null]})
        );
        for never in [
            json!({"type": "string", "enum": []}),
            json!({"type": "string", "enum": [5]}),
            json!({"type": "string", "const": 5}),
        ] {
            let tools = tool(
                "f",
                &json!({"type": "object", "properties": {"v": never}, "required": ["v"]}),
            );
            let dropped: Vec<_> = plan(&tools, ToolChoice::Required)
                .dropped
                .iter()
                .map(|dropped| (dropped.parameter.clone(), dropped.keyword))
                .collect();
            assert_eq!(dropped, [("v".to_string(), "false")], "{never}");
        }
    }

    /// What the fold cannot spell is reported, so a strict tool is refused
    /// rather than served unenforced.
    #[test]
    fn what_the_fold_cannot_spell_is_dropped() {
        let tools = tool(
            "book",
            &json!({"type": "object", "properties": {
                "day": {"type": "string", "format": "date"},
                "code": {"type": "string", "pattern": "^[A-Z]{3}$"},
                "nights": {"type": "integer", "minimum": 1},
            }, "minProperties": 1}),
        );
        for choice in CHOICES {
            let dropped: Vec<_> = plan(&tools, choice())
                .dropped
                .iter()
                .map(|dropped| (dropped.parameter.clone(), dropped.keyword))
                .collect();
            assert_eq!(
                dropped,
                [
                    (String::new(), "minProperties"),
                    ("day".to_string(), "format"),
                    ("code".to_string(), "pattern"),
                ]
            );
        }
    }
}

/// Muse Spark answers the channel walker used to drop, from the reference
/// engines' parser tests.
mod muse_spark {
    use super::*;

    const CALC: &str = r#"[{"type":"function","function":{"name":"calc","parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}}]"#;

    #[test]
    fn answers_the_walker_used_to_drop() {
        // (completion, reasoning, content, calls)
        type Case<'a> = (
            &'a str,
            &'a str,
            &'a str,
            &'a [(&'a str, serde_json::Value)],
        );
        let cases: &[Case] = &[
            // vllm_6cc692b5/tests/tool_use/test_muse.py:206
            ("Just a direct answer.", "", "Just a direct answer.", &[]),
            // vllm_6cc692b5/rust/src/parser/src/unified/muse.rs:951
            (
                concat!(
                    " to=self<|message|>plan<|start|>assistant to=calc<|message|>",
                    "<atem:function_calls>\n<atem:invoke name=\"calc\">\n",
                    "<atem:parameter name=\"x\">1</atem:parameter>\n",
                    "</atem:invoke>\n</atem:function_calls>",
                    "<|start|>assistant to=user<|message|>done<|eot|>",
                ),
                "plan",
                "done",
                &[("calc", serde_json::json!({"x": 1}))],
            ),
            // sglang_a55ab7d5/test/registered/unit/function_call/test_muse_glimmer_detector.py:397
            (
                " to=self<|message|>r<|eom|><|start|>assistant to=user<|message|>answer<|st",
                "r",
                "answer<|st",
                &[],
            ),
            // A `to=` that names no recipient is body text, and a body the
            // stream ends in is visible: vllm_6cc692b5/rust/src/parser/src/unified/muse.rs:309, :231
            (" to=user<|message|>see to=cal", "", "see to=cal", &[]),
        ];
        for (completion, reasoning, content, calls) in cases {
            let outcome = parse(CALC, true, completion);
            assert_eq!(
                (outcome.reasoning.as_str(), outcome.content.as_str()),
                (*reasoning, *content),
                "{completion:?}"
            );
            let read: Vec<(&str, serde_json::Value)> = outcome
                .calls
                .iter()
                .filter(|(_, _, partial)| !partial)
                .map(|(name, arguments, _)| {
                    (
                        name.as_str(),
                        serde_json::from_str(arguments).expect("JSON arguments"),
                    )
                })
                .collect();
            assert_eq!(read, calls.to_vec(), "{completion:?}");
        }
    }

    /// A bare answer the stream or the turn ends on while it could still grow
    /// into `assistant to=` is the answer, less a leading role word.
    #[test]
    fn a_short_answer_at_stream_end_is_kept() {
        for (completion, content) in [
            ("a", "a"),
            ("to", "to"),
            ("assistant to", "to"),
            ("a<|eot|>", "a"),
            ("assistant\nHello", "Hello"),
        ] {
            let outcome = parse(CALC, true, completion);
            assert_eq!(outcome.content, content, "{completion:?}");
            assert_eq!(outcome.reasoning, "", "{completion:?}");
        }
    }

    /// Header text that reached `to=`, or holds only the role word, is
    /// framing when the stream or the turn ends.
    #[test]
    fn header_text_that_reached_to_stays_framing() {
        for completion in [
            "to=",
            "assistant",
            " to=get_wea",
            "assistant to=user",
            "to=<|eot|>",
            "assistant<|eot|>",
        ] {
            let outcome = parse(CALC, true, completion);
            assert_eq!(
                (outcome.reasoning.as_str(), outcome.content.as_str()),
                ("", ""),
                "{completion:?}"
            );
        }
    }

    /// A `<|message|>` inside an unclosed invoke is structure: the invoke body
    /// never becomes answer text.
    #[test]
    fn a_message_id_inside_an_invoke_is_no_content() {
        let invoke = concat!(
            "<|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Paris<|message|>",
        );
        for tail in [
            "",
            "</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
        ] {
            let outcome = parse(WEATHER, true, &format!("{invoke}{tail}"));
            assert_eq!(outcome.content, "", "{tail:?}");
        }
    }

    /// A Spark reading the `muse` document gives differently from the
    /// reference, transcribed from the reference engines' tests (`source`).
    /// Each stays here until the walker's reading moves, so a change that
    /// fixes or worsens one is seen.
    struct KnownDifference {
        id: &'static str,
        source: &'static str,
        why: &'static str,
        completion: &'static str,
        reference: (&'static str, &'static str),
        muse: (&'static str, &'static str),
    }

    #[test]
    fn spark_known_differences_still_differ() {
        for known in SPARK_KNOWN_DIFFERENCES {
            let outcome = parse(TIME_AND_CALC, true, known.completion);
            let read = (outcome.reasoning.as_str(), outcome.content.as_str());
            assert_ne!(
                read, known.reference,
                "{} ({}) now reads as the reference",
                known.id, known.source
            );
            assert_eq!(read, known.muse, "{}: {}", known.id, known.why);
        }
    }

    const TIME_AND_CALC: &str = r#"[{"type":"function","function":{"name":"time.now","parameters":{"type":"object","properties":{}}}},{"type":"function","function":{"name":"calc","parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}}]"#;

    /// (reasoning, content) pairs: the reference's, then the `muse` document's.
    const SPARK_KNOWN_DIFFERENCES: &[KnownDifference] = &[
        KnownDifference {
            id: "recipient_less_message_is_reasoning",
            source: "vllm_6cc692b5/tests/tool_use/test_muse.py:294",
            why: "routing: a recipient-less <|message|> opens reasoning in vLLM's parser",
            completion: "<|message|>Thinking.<|eom|><|start|>assistant to=user<|message|>Answer.<|eot|>",
            reference: ("Thinking.", "Answer."),
            muse: ("", "Thinking.Answer."),
        },
        KnownDifference {
            id: "developer_channel_dropped",
            source: "vllm_6cc692b5/tests/tool_use/test_muse.py:303",
            why: "routing: vLLM's parser drops to=developer bodies",
            completion: " to=developer<|message|>internal note<|eom|><|start|>assistant to=user<|message|>Answer.<|eot|>",
            reference: ("", "Answer."),
            muse: ("", "internal noteAnswer."),
        },
        KnownDifference {
            id: "missing_eom_before_tool_header",
            source: "vllm_6cc692b5/tests/tool_use/test_muse.py:314",
            why: "the space before a bare mid-body header is framing, as MAX's Glimmer parser reads it",
            completion: " to=self<|message|>Need the time. to=time.now<|message|><atem:function_calls>\n<atem:invoke name=\"time.now\">\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=user<|message|>It is noon.<|eot|>",
            reference: ("Need the time. ", "It is noon."),
            muse: ("Need the time.", "It is noon."),
        },
        KnownDifference {
            id: "output_after_turn_end_ignored",
            source: "vllm_6cc692b5/rust/src/parser/src/unified/muse.rs:818",
            why: "routing: vLLM's parser ignores text after <|eot|> (an EOS id, so generation stops there)",
            completion: " to=user<|message|>answer<|eot|>junk<|eom|>more",
            reference: ("", "answer"),
            muse: ("", "answerjunkmore"),
        },
        KnownDifference {
            id: "recipient_less_segment_inside_answer",
            source: "vllm_6cc692b5/rust/src/parser/src/unified/muse.rs:981",
            why: "routing: a recipient-less <|message|> opens reasoning in vLLM's parser",
            completion: "<|message|>thinking<|eom|><|start|>assistant to=user<|message|>answer<|message|>more<|eot|>",
            reference: ("thinkingmore", "answer"),
            muse: ("", "thinkinganswermore"),
        },
        // The three below end the stream in the header: `finish` keeps text
        // that reached `to=` as framing.
        KnownDifference {
            id: "prose_opening_with_to_equals_0",
            source: "sglang_a55ab7d5/test/registered/unit/function_call/test_muse_glimmer_detector.py:218",
            why: "text after a header that opens `to=` and goes wrong stays framing, as MAX's Glimmer parser reads it",
            completion: "to=x is the syntax.",
            reference: ("", "to=x is the syntax."),
            muse: ("", ""),
        },
        KnownDifference {
            id: "prose_opening_with_to_equals_1",
            source: "sglang_a55ab7d5/test/registered/unit/function_call/test_muse_glimmer_detector.py:218",
            why: "text after a header that opens `to=` and goes wrong stays framing, as MAX's Glimmer parser reads it",
            completion: "to= is an assignment",
            reference: ("", "to= is an assignment"),
            muse: ("", ""),
        },
        KnownDifference {
            id: "prose_opening_with_to_equals_2",
            source: "sglang_a55ab7d5/test/registered/unit/function_call/test_muse_glimmer_detector.py:218",
            why: "text after a header that opens `to=` and goes wrong stays framing, as MAX's Glimmer parser reads it",
            completion: "to=a<b is false",
            reference: ("", "to=a<b is false"),
            muse: ("", ""),
        },
        KnownDifference {
            id: "role_word_in_a_truncated_header",
            source: "vllm_6cc692b5/rust/src/parser/src/unified/muse.rs:231",
            why: "a role word in header prose is framing, as open_channel drops it; vLLM's finish returns the whole buffer",
            completion: "assistant to",
            reference: ("", "assistant to"),
            muse: ("", "to"),
        },
    ];

    /// Whitespace between a call and the turn's end is no answer: MAX's Muse
    /// Spark tool parser reports content only when it is more than whitespace
    /// (`content.strip() or None`).
    #[test]
    fn whitespace_after_a_call_is_no_content() {
        let call = concat!(
            "<|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eom|>",
        );
        for tail in ["\n <|eot|>", "\n "] {
            let outcome = parse(WEATHER, true, &format!("{call}{tail}"));
            assert_eq!(outcome.content, "", "{tail:?}");
            assert_eq!(outcome.calls.len(), 1);
        }
        let outcome = parse(
            WEATHER,
            true,
            &format!("{call}\n<|start|>assistant to=user<|message|>Sunny.<|eot|>"),
        );
        assert_eq!(outcome.content, "Sunny.");
        // Whitespace inside an answer after a call is the answer's, whether the
        // holdback releases it on its own or not (`parse` also streams it one
        // character at a time and requires the same reading).
        let outcome = parse(
            WEATHER,
            true,
            &format!(
                "{call}<|start|>assistant to=user<|message|>a <b. Working <|eom|>Done.<|eot|>"
            ),
        );
        assert_eq!(outcome.content, "a <b. Working Done.");
    }
}
