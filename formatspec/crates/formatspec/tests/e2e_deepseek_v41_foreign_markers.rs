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

//! The shipped DeepSeek-V4.1 grammar, compiled by the real backend and driven
//! byte by byte: another model's tool-call envelope is refused wherever the
//! turn writes free text around a calls block, and the calls block itself,
//! plain text, and a call value that quotes such an envelope are still taken.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintRequest, Constraints, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice,
    plan_constraints, spec_from_json, specs::DEEPSEEK_V41,
};
use formatspec_engine::{GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;

const VOCAB_SIZE: usize = 128_900;
const EOS: u32 = 1;

/// The markers the document names, in the order it names them: a change to the
/// list is a deliberate edit to this test.
const FOREIGN_MARKERS: [&str; 15] = [
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
    "<invoke name=",
    "</invoke>",
    "<parameter name=",
    "<parameter=",
    "</parameter>",
    "<minimax:tool_call>",
    "</minimax:tool_call>",
    "<atem:function_calls>",
    "</atem:function_calls>",
    "<function_calls>",
    "</function_calls>",
];

const TOOLS: &str = r#"[
  {"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
    "required": ["city"]}}},
  {"type": "function", "function": {"name": "ping", "parameters": {
    "type": "object", "properties": {}}}}
]"#;

/// Byte `b` is token `b`, the loosest tokenization a mask has to be right for;
/// token 1 is the turn terminator the document names.
fn vocab() -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = vec![Vec::new(); VOCAB_SIZE];
    for byte in 0u16..256 {
        encoded[usize::from(byte)] = vec![byte as u8];
    }
    let eos = "<｜end▁of▁sentence｜>".as_bytes().to_vec();
    encoded[EOS as usize] = eos.clone();
    VocabInfo {
        vocab_size: VocabSize(u32::try_from(VOCAB_SIZE).expect("small vocab")),
        encoded_vocab: encoded,
        eos_token_ids: vec![TokenId(EOS)],
        specials: vec![(TokenId(EOS), eos)],
    }
}

fn plan(tool_choice: ToolChoice) -> Constraints {
    let spec = spec_from_json(DEEPSEEK_V41).expect("the shipped DeepSeek-V4.1 spec is valid");
    plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: TOOLS,
            tool_choice,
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
    .expect("the front door plans this request")
}

fn session(tool_choice: ToolChoice) -> MatcherSession {
    let constraints = plan(tool_choice);
    let payload = constraints.payload.as_ref().expect("tools need a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .expect("the fold's grammar is admitted")
}

fn allows(session: &mut MatcherSession, byte: u8) -> bool {
    session.fill();
    session.error().is_none() && session.mask().is_allowed(TokenId(u32::from(byte)))
}

/// How many leading bytes of `text` the grammar takes, consuming them.
fn consumed(session: &mut MatcherSession, text: &str) -> usize {
    for (taken, byte) in text.bytes().enumerate() {
        if !allows(session, byte) {
            return taken;
        }
        assert_eq!(session.try_consume_tokens(&[TokenId(u32::from(byte))]), 1);
    }
    text.len()
}

/// Whether the grammar takes all of `text`.
fn takes(tool_choice: ToolChoice, text: &str) -> bool {
    consumed(&mut session(tool_choice), text) == text.len()
}

/// The reference encoder's bytes: `">\n` after each invoke name, a newline
/// after every parameter, and a newline between invokes.
const WEATHER_CALL: &str = concat!(
    "\n\n<｜DSML｜ calls>\n",
    "<｜DSML｜ invoke name=\"get_weather\">\n",
    "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n",
    "</｜DSML｜ invoke>\n",
    "</｜DSML｜ calls>",
);

const PARALLEL_CALLS: &str = concat!(
    "\n\n<｜DSML｜ calls>\n",
    "<｜DSML｜ invoke name=\"get_weather\">\n",
    "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n",
    "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n",
    "</｜DSML｜ invoke>\n",
    "<｜DSML｜ invoke name=\"ping\">\n\n</｜DSML｜ invoke>\n",
    "</｜DSML｜ calls>",
);

/// A JSON call written as content, then the DSML closers.
const FOREIGN_TURN: &str = concat!(
    "I'll create the file now.\n\n",
    "<tool_call>{\"name\":\"write\",\"arguments\":{\"filePath\":\"/tmp/notes.md\",",
    "\"content\":\"# Notes\"}}</tool_call>",
    "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
);

#[test]
fn the_reference_encoders_calls_block_is_taken_byte_for_byte() {
    assert!(takes(ToolChoice::Auto, WEATHER_CALL));
    assert!(takes(ToolChoice::Auto, PARALLEL_CALLS));
    assert!(takes(ToolChoice::Required, PARALLEL_CALLS));
}

#[test]
fn the_document_names_the_foreign_markers_the_grammar_refuses() {
    let spec = spec_from_json(DEEPSEEK_V41).expect("valid");
    assert_eq!(spec.content_in_tool_turn_excludes(), FOREIGN_MARKERS);
}

#[test]
fn an_auto_turn_refuses_each_foreign_marker_at_its_last_byte() {
    for marker in FOREIGN_MARKERS {
        for prefix in ["", "Checking.\n"] {
            let text = format!("{prefix}{marker}");
            let taken = consumed(&mut session(ToolChoice::Auto), &text);
            assert_eq!(taken, text.len() - 1, "{text:?} must stop at its last byte");
        }
    }
}

#[test]
fn a_required_turn_has_no_free_text_for_a_foreign_marker_to_hide_in() {
    for marker in FOREIGN_MARKERS {
        assert_eq!(consumed(&mut session(ToolChoice::Required), marker), 0);
    }
}

#[test]
fn a_foreign_envelope_turn_is_refused_at_its_opener() {
    let opener = "<tool_call>";
    let refused_at = FOREIGN_TURN.find(opener).expect("has the opener") + opener.len() - 1;
    let taken = consumed(&mut session(ToolChoice::Auto), FOREIGN_TURN);
    assert_eq!(taken, refused_at);
}

#[test]
fn plain_text_and_dsml_calls_are_still_taken() {
    assert!(takes(ToolChoice::Auto, "I'll check the weather."));
    assert!(takes(
        ToolChoice::Auto,
        "Use <tool_calls> sparingly; the tool_call field is optional."
    ));
    assert!(takes(ToolChoice::Auto, &format!("Checking.{WEATHER_CALL}")));
    assert!(takes(ToolChoice::Required, WEATHER_CALL));
}

/// The markers spell each opener up to its delimiter, so ordinary XML whose
/// tag merely starts with the same letters is still content.
#[test]
fn xml_tags_sharing_a_markers_letters_are_still_taken() {
    for text in [
        "<parameters>true</parameters>",
        "<parameterMap id=\"m\"/>",
        "<invoker>shell</invoker>",
        "<function_name>main</function_name>",
    ] {
        assert!(takes(ToolChoice::Auto, text), "{text:?}");
    }
}

#[test]
fn a_call_value_may_quote_a_foreign_envelope() {
    // Only the free text around the block is held out: a value is the model
    // writing a file or a command, which can legitimately mention one.
    let quoting = WEATHER_CALL.replace(
        "Paris",
        "<tool_call>{\"a\":1}</tool_call><invoke name=\"x\">",
    );
    assert!(takes(ToolChoice::Auto, &quoting));
    assert!(takes(ToolChoice::Required, &quoting));
}
