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

//! The shipped DeepSeek-V4-Flash-0731 grammar, compiled by the real backend
//! and driven byte by byte against the checkpoint's own calls blocks: the
//! official encoding vectors' tool-call turns are taken under `auto`,
//! `required` and a named choice, and V4.1's spaced tags and other models'
//! envelopes are refused.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintRequest, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice, plan_constraints,
    spec_from_json, specs::DEEPSEEK_V4,
};
use formatspec_engine::{GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::Value;

const VOCAB_SIZE: usize = 129_280;
const EOS: u32 = 1;

/// `encoding/tests/` of `deepseek-ai/DeepSeek-V4-Flash-0731` at revision
/// `7872f01b1d1fe23eabc4c98b48bffcef5a386062`, copied unedited into
/// `testdata/deepseek_v4/`, byte-identical to the vendored copy under
/// `max/tests/integration/architectures/deepseekV4/testdata/`.
const VECTORS: [(&str, &str); 2] = [
    (
        include_str!("../testdata/deepseek_v4/test_input_1.json"),
        include_str!("../testdata/deepseek_v4/test_output_1.txt"),
    ),
    (
        include_str!("../testdata/deepseek_v4/test_input_3.json"),
        include_str!("../testdata/deepseek_v4/test_output_3.txt"),
    ),
];

const BLOCK_OPEN: &str = "\n\n<｜DSML｜tool_calls>";
const BLOCK_CLOSE: &str = "</｜DSML｜tool_calls>";

/// The tools a vector offers: on the top-level `tools` key, or on the message
/// that carries them.
fn vector_tools(input: &str) -> String {
    let input: Value = serde_json::from_str(input).expect("a vector is JSON");
    let tools = input.get("tools").cloned().unwrap_or_else(|| {
        input
            .as_array()
            .into_iter()
            .flatten()
            .find_map(|message| message.get("tools").cloned())
            .expect("the vector offers tools")
    });
    tools.to_string()
}

/// Every calls block an assistant turn of the vector's prompt renders, from
/// its opener through its close: the bytes the model writes after `</think>`.
/// The system prompt's format example is not a turn and is skipped.
fn vector_blocks(output: &str) -> Vec<&str> {
    output
        .split("<｜Assistant｜>")
        .skip(1)
        .filter_map(|turn| {
            let turn = &turn[..turn.find("<｜end▁of▁sentence｜>").unwrap_or(turn.len())];
            let at = turn.find(BLOCK_OPEN)?;
            let close = turn[at..].find(BLOCK_CLOSE).expect("the block closes");
            Some(&turn[at..at + close + BLOCK_CLOSE.len()])
        })
        .collect()
}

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

fn session(tools: &str, tool_choice: ToolChoice) -> MatcherSession {
    let spec = spec_from_json(DEEPSEEK_V4).expect("the shipped DeepSeek-V4 spec is valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: tools,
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
    .expect("the front door plans this request");
    let payload = constraints.payload.as_ref().expect("tools need a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .expect("the fold's grammar is admitted")
}

/// How many leading bytes of `text` the grammar takes, consuming them.
fn consumed(session: &mut MatcherSession, text: &str) -> usize {
    for (taken, byte) in text.bytes().enumerate() {
        session.fill();
        if session.error().is_some() || !session.mask().is_allowed(TokenId(u32::from(byte))) {
            return taken;
        }
        assert_eq!(session.try_consume_tokens(&[TokenId(u32::from(byte))]), 1);
    }
    text.len()
}

/// Whether the grammar takes all of `text` and then the turn terminator.
fn completes(tools: &str, tool_choice: ToolChoice, text: &str) -> Result<(), String> {
    let mut session = session(tools, tool_choice);
    let taken = consumed(&mut session, text);
    if taken != text.len() {
        return Err(format!("refused at byte {taken}: {:?}", &text[taken..]));
    }
    session.fill();
    if !session.mask().is_allowed(TokenId(EOS)) {
        return Err("the turn cannot end after the block".to_string());
    }
    Ok(())
}

/// The first invoke's tool name in a block.
fn first_tool(block: &str) -> &str {
    let prefix = "<｜DSML｜invoke name=\"";
    let at = block.find(prefix).expect("an invoke") + prefix.len();
    let len = block[at..].find('"').expect("a closed name");
    &block[at..at + len]
}

#[test]
fn every_official_calls_block_is_taken_byte_for_byte() {
    let mut blocks = 0;
    for (input, output) in VECTORS {
        let tools = vector_tools(input);
        for block in vector_blocks(output) {
            let named = ToolChoice::Named(first_tool(block).to_string());
            for choice in [ToolChoice::Auto, ToolChoice::Required, named] {
                let label = format!("{choice:?}");
                completes(&tools, choice, block).unwrap_or_else(|e| panic!("{label}: {e}"));
            }
            blocks += 1;
        }
    }
    assert_eq!(blocks, 2, "vectors 1 and 3 each render one calls block");
}

#[test]
fn a_named_choice_refuses_another_tool() {
    let (input, output) = VECTORS[0];
    let block = vector_blocks(output)[0];
    assert_eq!(first_tool(block), "get_weather");
    let refused = completes(
        &vector_tools(input),
        ToolChoice::Named("search".to_string()),
        block,
    );
    assert!(
        refused.is_err(),
        "a named `search` turn took a get_weather call"
    );
}

#[test]
fn v41_spaced_tags_are_refused() {
    let (input, output) = VECTORS[0];
    let tools = vector_tools(input);
    let block = vector_blocks(output)[0];
    let spaced_params = block
        .replace("<｜DSML｜parameter", "<｜DSML｜ parameter")
        .replace("</｜DSML｜parameter", "</｜DSML｜ parameter");
    assert!(completes(&tools, ToolChoice::Required, &spaced_params).is_err());
    let spaced_block = block
        .replace("<｜DSML｜tool_calls>", "<｜DSML｜ calls>")
        .replace("</｜DSML｜tool_calls>", "</｜DSML｜ calls>");
    assert!(completes(&tools, ToolChoice::Required, &spaced_block).is_err());
}

/// The `string` attribute is typed by the schema, as the encoder writes it: a
/// string parameter spelled as JSON is refused.
#[test]
fn a_string_parameter_cannot_claim_json() {
    let (input, output) = VECTORS[0];
    let block = vector_blocks(output)[0];
    let mistyped = block.replace(
        "name=\"location\" string=\"true\">Beijing",
        "name=\"location\" string=\"false\">\"Beijing\"",
    );
    assert_ne!(mistyped, block);
    assert!(completes(&vector_tools(input), ToolChoice::Required, &mistyped).is_err());
}

#[test]
fn an_auto_turn_takes_prose_and_refuses_a_foreign_envelope() {
    let tools = vector_tools(VECTORS[0].0);
    assert!(completes(&tools, ToolChoice::Auto, "It is sunny in Beijing.").is_ok());
    let foreign = "I'll check.\n\n<tool_call>{\"name\":\"get_weather\"}</tool_call>";
    let refused_at = foreign.find("<tool_call>").expect("opener") + "<tool_call>".len() - 1;
    assert_eq!(
        consumed(&mut session(&tools, ToolChoice::Auto), foreign),
        refused_at
    );
}
