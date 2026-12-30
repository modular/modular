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

//! Mistral Large 4's tool-call grammar against the real engine: the shape the
//! model actually writes, `[TOOL_CALLS]a[ARGS]{..}[TOOL_CALLS]b[ARGS]{..}</s>`,
//! driven token by token through the grammar the fold emits for `auto` and for
//! `required`.
//!
//! The checkpoint's call end marker, `</s>`, is also its turn terminator, so no
//! marker closes a call mid-turn: the next `[TOOL_CALLS]` delimits the call in
//! flight and the run shares one trailing `</s>`. A fold that kept a per-call
//! end marker would stop the engine after the first call, which this test
//! catches because the second `[TOOL_CALLS]` would be masked.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintRequest, Constraints, ReasoningIntent, ToolChoice, plan_constraints, spec_from_json,
    specs::MISTRAL_LARGE4, testing::certified_prompt,
};
use formatspec_engine::{GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;

/// The marker ids the checkpoint fixes: the call frame, its separator, the turn
/// terminator (also the call end), and the reasoning pair.
const CALL_BEGIN: u32 = 9;
const CALL_SEP: u32 = 32;
const CALL_END: u32 = 2;
const THINK_OPEN: u32 = 34;
const THINK_CLOSE: u32 = 35;

/// Byte `b` is the token at `BYTE_BASE + b`, so the marker ids sit clear of it.
const BYTE_BASE: u32 = 256;
const VOCAB: VocabSize = VocabSize(512);

fn vocab() -> VocabInfo {
    let markers = [
        (CALL_END, "</s>"),
        (CALL_BEGIN, "[TOOL_CALLS]"),
        (CALL_SEP, "[ARGS]"),
        (THINK_OPEN, "[THINK]"),
        (THINK_CLOSE, "[/THINK]"),
    ];
    // Unreachable filler still needs bytes: an empty token reads as a second stop.
    let mut encoded: Vec<Vec<u8>> = (0..BYTE_BASE)
        .map(|id| format!("<unused{id}>").into_bytes())
        .collect();
    for (id, text) in markers {
        encoded[id as usize] = text.as_bytes().to_vec();
    }
    encoded.extend((0u16..256).map(|byte| vec![byte as u8]));
    VocabInfo {
        encoded_vocab: encoded,
        vocab_size: VOCAB,
        eos_token_ids: vec![TokenId(CALL_END)],
        specials: Vec::new(),
    }
}

/// The tool the corpus calls, with the two parameters the template writes in
/// key order.
const TOOL: &str = r#"[{"type":"function","function":{"name":"get_weather",
    "parameters":{"type":"object","properties":{
        "city":{"type":"string"},"units":{"type":"string","enum":["c","f"]}},
    "required":["city"]}}}]"#;

fn plan(choice: ToolChoice, parallel: bool) -> Constraints {
    let spec = spec_from_json(MISTRAL_LARGE4).expect("the shipped document is a valid spec");
    plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: TOOL,
            tool_choice: choice,
            response_schema: None,
            parallel_tool_calls: parallel,
            reasoning_intent: ReasoningIntent::Off,
        },
        &certified_prompt(),
    )
    .expect("the shipped document plans this request")
}

fn session(constraints: &Constraints) -> MatcherSession {
    let payload = constraints
        .payload
        .as_ref()
        .expect("a tools request carries a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .expect("the fold's grammar is admitted")
}

/// The tokens a byte-per-token vocabulary emits for one generation, with the
/// marker spellings standing for their ids.
fn tokens(text: &str) -> Vec<TokenId> {
    let markers = [
        ("[TOOL_CALLS]", TokenId(CALL_BEGIN)),
        ("[ARGS]", TokenId(CALL_SEP)),
        ("[THINK]", TokenId(THINK_OPEN)),
        ("[/THINK]", TokenId(THINK_CLOSE)),
        ("</s>", TokenId(CALL_END)),
    ];
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if let Some((spelling, token)) = markers.iter().find(|(s, _)| rest.starts_with(*s)) {
            out.push(*token);
            rest = &rest[spelling.len()..];
            continue;
        }
        out.push(TokenId(BYTE_BASE + u32::from(c as u8)));
        rest = &rest[c.len_utf8()..];
    }
    out
}

/// Feeds `tokens`, requiring each in turn: asserting per step names the token
/// the grammar refused rather than a dead grammar further along.
fn drive(constraints: &Constraints, text: &str) -> MatcherSession {
    let tokens = tokens(text);
    let mut session = session(constraints);
    for (step, &token) in tokens.iter().enumerate() {
        session.fill();
        assert!(
            session.error().is_none(),
            "step {step} ({token}): {:?}",
            session.error()
        );
        assert!(
            session.mask().is_allowed(token),
            "step {step}: the grammar forbids token {token}"
        );
        assert_eq!(session.try_consume_tokens(&[token]), 1, "step {step}");
    }
    session
}

/// The template's parallel shape: two calls, each delimited by its own
/// `[TOOL_CALLS]`, and one `</s>` for the turn.
const PARALLEL: &str = concat!(
    r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}"#,
    r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Rome", "units": "c"}</s>"#
);

/// One `get_weather` call, without the turn's terminator.
const FIRST_CALL: &str = r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}"#;

/// The corpus string the parser reads back as two calls must also be what the
/// grammar can generate, or `parallel_tool_calls` under the tool grammar is
/// capped at one call and `auto` behaves like `auto_serial`.
#[test]
fn the_auto_grammar_takes_the_parallel_calls_the_parser_reads() {
    drive(&plan(ToolChoice::Auto, true), PARALLEL);
}

#[test]
fn the_required_grammar_takes_the_parallel_calls_the_parser_reads() {
    drive(&plan(ToolChoice::Required, true), PARALLEL);
}

#[test]
fn a_single_call_ends_the_turn_at_the_terminator() {
    let single = concat!(
        r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "units": "c"}"#,
        "</s>"
    );
    drive(&plan(ToolChoice::Auto, true), single);
    drive(&plan(ToolChoice::Required, true), single);
}

/// A turn with content before the calls, as the template renders an assistant
/// message that says something and then calls.
#[test]
fn content_before_the_run_is_still_admitted() {
    drive(
        &plan(ToolChoice::Auto, true),
        &format!("Checking.{PARALLEL}"),
    );
}

/// The control: the same grammar built for a serial request must refuse the
/// second call's begin where the parallel one admits it, so the test above is a
/// measurement of `parallel_tool_calls` and not of a grammar that takes any run.
#[test]
fn a_serial_request_admits_no_second_call() {
    let mut session = drive(&plan(ToolChoice::Auto, false), FIRST_CALL);
    session.fill();
    assert!(
        !session.mask().is_allowed(TokenId(CALL_BEGIN)),
        "a serial request stops after one call"
    );
}
