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

//! Exercises the text envelope with whole-token structural markers.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintRequest, Constraints, InitialReasoningState, PromptContext, PromptOrigin,
    ReasoningIntent, ToolChoice, spec_from_json, specs::QWEN3_5, testing::plan_holding_schemas,
};
use formatspec_engine::{GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;

const STOP: TokenId = TokenId(0);
const BYTE_BASE: u32 = 1;

const TOOL_CALL: TokenId = TokenId(257);
const TOOL_CALL_END: TokenId = TokenId(258);
const THINK: TokenId = TokenId(259);
const THINK_END: TokenId = TokenId(260);
const BLANK_LINE: TokenId = TokenId(261);
const IM_END: TokenId = TokenId(262);
const CLOSE_ANGLE: TokenId = TokenId(263);
const THINK_WORD: TokenId = TokenId(264);

const MARKERS: [(TokenId, &str); 8] = [
    (TOOL_CALL, "<tool_call>"),
    (TOOL_CALL_END, "</tool_call>"),
    (THINK, "<think>"),
    (THINK_END, "</think>"),
    (BLANK_LINE, "\n\n"),
    (IM_END, "<|im_end|>"),
    (CLOSE_ANGLE, "</"),
    (THINK_WORD, "think"),
];

/// Qwen 3.8's own tokens for `{"name": "Paris", "country": "France"}` (ids
/// 4754, 591, 763, 328, 57590, 487, 10818, 47358, 8934), and the tokens it
/// spells JSON with when that space is forbidden (3147, 2129, 15096, 77769).
const OPEN_KEY: TokenId = TokenId(265);
const NAME: TokenId = TokenId(266);
const COLON: TokenId = TokenId(267);
const SPACE_QUOTE: TokenId = TokenId(268);
const PARIS: TokenId = TokenId(269);
const QUOTE_COMMA: TokenId = TokenId(270);
const COUNTRY: TokenId = TokenId(271);
const FRANCE: TokenId = TokenId(272);
const QUOTE_CLOSE: TokenId = TokenId(273);
const COLON_QUOTE: TokenId = TokenId(274);

const JSON_PIECES: [(TokenId, &str); 13] = [
    (OPEN_KEY, "{\""),
    (NAME, "name"),
    (COLON, "\":"),
    (SPACE_QUOTE, " \""),
    (PARIS, "Paris"),
    (QUOTE_COMMA, "\","),
    (COUNTRY, "country"),
    (FRANCE, "France"),
    (QUOTE_CLOSE, "\"}"),
    (COLON_QUOTE, "\":\""),
    (TokenId(275), "\",\""),
    (TokenId(276), " \",\""),
    (TokenId(277), " \"}"),
];

fn vocab() -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = vec![Vec::new()];
    encoded.extend((0u16..256).map(|byte| vec![byte as u8]));
    for (id, text) in MARKERS.into_iter().chain(JSON_PIECES) {
        assert_eq!(id.index(), encoded.len(), "fixture rows are contiguous");
        encoded.push(text.as_bytes().to_vec());
    }
    VocabInfo {
        vocab_size: VocabSize(u32::try_from(encoded.len()).expect("a small fixture")),
        encoded_vocab: encoded,
        eos_token_ids: vec![STOP],
        specials: Vec::new(),
    }
}

fn byte(b: u8) -> TokenId {
    TokenId(BYTE_BASE + u32::from(b))
}

fn bytes_of(text: &str) -> Vec<TokenId> {
    text.bytes().map(byte).collect()
}

fn one_call(name: &str, argument: (&str, &str)) -> Vec<TokenId> {
    let (key, value) = argument;
    let mut tokens = vec![TOOL_CALL];
    tokens.extend(bytes_of(&format!(
        "\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n"
    )));
    tokens.push(TOOL_CALL_END);
    tokens
}

const WEATHER: &str = r#"[{"type":"function","function":{"name":"get_weather",
    "parameters":{"type":"object","properties":{"location":{"type":"string"}},
    "required":["location"]}}}]"#;

const STRICT_WEATHER: &str = r#"[{"type":"function","function":{"name":"get_weather","strict":true,
    "parameters":{"type":"object","properties":{"location":{"type":"string"}},
    "required":["location"]}}}]"#;

const ANSWER_SCHEMA: &str =
    r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}"#;

const CAPITAL_SCHEMA: &str = r#"{"type":"object","properties":{"name":{"type":"string"},
    "country":{"type":"string"}},"required":["name","country"],"additionalProperties":false}"#;

fn plan(
    tool_choice: ToolChoice,
    response_schema: Option<&str>,
    intent: ReasoningIntent,
    initial_state: InitialReasoningState,
    parallel: bool,
) -> Constraints {
    plan_with(
        WEATHER,
        tool_choice,
        response_schema,
        intent,
        initial_state,
        parallel,
    )
}

fn plan_with(
    tools_json: &str,
    tool_choice: ToolChoice,
    response_schema: Option<&str>,
    intent: ReasoningIntent,
    initial_state: InitialReasoningState,
    parallel: bool,
) -> Constraints {
    let spec = spec_from_json(QWEN3_5).expect("the shipped Qwen 3.5 spec is valid");
    plan_holding_schemas(
        &spec,
        &ConstraintRequest {
            tools_json,
            tool_choice,
            response_schema,
            parallel_tool_calls: parallel,
            reasoning_intent: intent,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::Pretokenized,
            explicit_initial_state: Some(initial_state),
        },
    )
    .expect("the front door plans this request")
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

fn drive(session: &mut MatcherSession, tokens: &[TokenId]) {
    for (step, &token) in tokens.iter().enumerate() {
        session.fill();
        assert!(
            session.error().is_none(),
            "step {step}: {:?}",
            session.error()
        );
        assert!(
            session.mask().is_allowed(token),
            "step {step}: the grammar forbids token {token}"
        );
        assert_eq!(session.try_consume_tokens(&[token]), 1, "step {step}");
    }
}

fn is_satisfied(session: &mut MatcherSession) -> bool {
    session.fill();
    session.mask().is_allowed(STOP)
}

fn allows(session: &mut MatcherSession, token: TokenId) -> bool {
    session.fill();
    session.mask().is_allowed(token)
}

#[test]
fn a_call_drives_when_each_marker_costs_one_token() {
    let constraints = plan(
        ToolChoice::Required,
        None,
        ReasoningIntent::Off,
        InitialReasoningState::Inactive,
        false,
    );
    let mut session = session(&constraints);
    drive(
        &mut session,
        &one_call("get_weather", ("location", "Paris")),
    );
    assert!(is_satisfied(&mut session));
}

#[test]
fn parallel_tool_calls_decides_whether_the_joiner_is_reachable() {
    for parallel in [false, true] {
        let constraints = plan_with(
            STRICT_WEATHER,
            ToolChoice::Auto,
            Some(ANSWER_SCHEMA),
            ReasoningIntent::Off,
            InitialReasoningState::Inactive,
            parallel,
        );
        let mut session = session(&constraints);
        drive(
            &mut session,
            &one_call("get_weather", ("location", "Paris")),
        );
        assert!(
            is_satisfied(&mut session),
            "parallel={parallel}: one call is a complete turn either way"
        );
        assert!(
            !allows(&mut session, byte(b'z')),
            "the parallel seam must not reopen a free-text region"
        );
        assert_eq!(
            allows(&mut session, byte(b'\n')),
            parallel,
            "parallel={parallel}: the joiner is reachable only when a second call is"
        );
        if parallel {
            drive(&mut session, &[byte(b'\n')]);
            drive(&mut session, &one_call("get_weather", ("location", "Rome")));
            assert!(is_satisfied(&mut session));
        }
    }
}

#[test]
fn a_schema_request_still_constrains_its_first_token() {
    let constraints = plan_with(
        STRICT_WEATHER,
        ToolChoice::Auto,
        Some(ANSWER_SCHEMA),
        ReasoningIntent::Off,
        InitialReasoningState::Inactive,
        true,
    );
    let mut session = session(&constraints);
    assert!(allows(&mut session, TOOL_CALL), "the tool-call branch");
    assert!(allows(&mut session, byte(b'{')), "the schema branch");
    assert!(
        !allows(&mut session, byte(b'L')),
        "prose belongs to neither branch"
    );
}

#[test]
fn an_active_reasoning_turn_masks_the_envelope_until_the_close_suffix_lands() {
    let constraints = plan(
        ToolChoice::Required,
        None,
        ReasoningIntent::On,
        InitialReasoningState::Active,
        false,
    );
    let mut session = session(&constraints);
    drive(&mut session, &bytes_of("weighing it up"));
    drive(&mut session, &[THINK_END]);
    assert!(
        !allows(&mut session, TOOL_CALL),
        "the close alone is not the exit; the template writes a blank line after it"
    );

    drive(&mut session, &[BLANK_LINE]);
    assert!(allows(&mut session, TOOL_CALL));

    drive(
        &mut session,
        &one_call("get_weather", ("location", "Paris")),
    );
    assert!(is_satisfied(&mut session));
}

#[test]
fn ordinary_reasoning_text_cannot_end_the_turn() {
    let constraints = plan(
        ToolChoice::Required,
        None,
        ReasoningIntent::On,
        InitialReasoningState::Active,
        false,
    );
    let mut session = session(&constraints);
    drive(&mut session, &bytes_of("weighing it up"));
    assert!(!is_satisfied(&mut session));
}

#[test]
fn a_region_exit_marker_is_refused_inside_the_block_in_either_spelling() {
    let constraints = plan(
        ToolChoice::Required,
        None,
        ReasoningIntent::On,
        InitialReasoningState::Active,
        false,
    );
    for (whole, text) in [
        (TOOL_CALL, "<tool_call>"),
        (TOOL_CALL_END, "</tool_call>"),
        (IM_END, "<|im_end|>"),
    ] {
        let mut session = session(&constraints);
        drive(&mut session, &bytes_of("weighing it up"));
        assert!(!allows(&mut session, whole), "{text:?} as one token");

        let (head, last) = text.split_at(text.len() - 1);
        drive(&mut session, &bytes_of(head));
        assert!(
            !allows(&mut session, byte(last.as_bytes()[0])),
            "{text:?} spelled byte by byte"
        );
    }
}

#[test]
fn the_reasoning_open_stays_writable_as_a_whole_token() {
    let constraints = plan(
        ToolChoice::Required,
        None,
        ReasoningIntent::On,
        InitialReasoningState::Active,
        false,
    );
    let mut session = session(&constraints);
    drive(&mut session, &bytes_of("as if I had written "));
    assert!(allows(&mut session, THINK));
}

#[test]
fn both_spellings_of_the_reasoning_close_leave_the_block() {
    let spellings: [&[TokenId]; 2] = [&[THINK_END], &[CLOSE_ANGLE, THINK_WORD, byte(b'>')]];
    for spelling in spellings {
        let constraints = plan(
            ToolChoice::Required,
            None,
            ReasoningIntent::On,
            InitialReasoningState::Active,
            false,
        );
        let mut session = session(&constraints);
        drive(&mut session, &bytes_of("weighing it up"));
        drive(&mut session, spelling);
        drive(&mut session, &[BLANK_LINE]);
        drive(
            &mut session,
            &one_call("get_weather", ("location", "Paris")),
        );
        assert!(is_satisfied(&mut session), "{spelling:?}");
    }
}

#[test]
fn the_parameter_seam_refuses_a_blank_line_token() {
    let constraints = plan(
        ToolChoice::Required,
        None,
        ReasoningIntent::Off,
        InitialReasoningState::Inactive,
        false,
    );
    let mut session = session(&constraints);
    drive(&mut session, &[TOOL_CALL]);
    drive(
        &mut session,
        &bytes_of("\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n"),
    );
    assert!(allows(&mut session, byte(b'<')), "the seam is complete");
    assert!(
        !allows(&mut session, BLANK_LINE),
        "one newline is the whole seam, so a blank line overruns it"
    );
}

#[test]
fn the_turn_terminator_follows_a_completed_call() {
    let constraints = plan(
        ToolChoice::Required,
        None,
        ReasoningIntent::Off,
        InitialReasoningState::Inactive,
        false,
    );
    let mut session = session(&constraints);
    assert!(
        !allows(&mut session, IM_END),
        "a forced call cannot be skipped by ending the turn"
    );
    drive(
        &mut session,
        &one_call("get_weather", ("location", "Paris")),
    );
    drive(&mut session, &[IM_END]);
    assert!(is_satisfied(&mut session));
}

fn capital_session() -> MatcherSession {
    let constraints = plan_with(
        "[]",
        ToolChoice::None,
        Some(CAPITAL_SCHEMA),
        ReasoningIntent::Off,
        InitialReasoningState::Inactive,
        false,
    );
    session(&constraints)
}

/// Qwen writes JSON as its template's `tojson` does, `json.dumps` separators
/// included, so a `response_format` grammar must take `": "` and `", "`.
#[test]
fn a_response_format_takes_qwens_own_spaced_json() {
    let mut session = capital_session();
    drive(
        &mut session,
        &[
            OPEN_KEY,
            NAME,
            COLON,
            SPACE_QUOTE,
            PARIS,
            QUOTE_COMMA,
            SPACE_QUOTE,
            COUNTRY,
            COLON,
            SPACE_QUOTE,
            FRANCE,
            QUOTE_CLOSE,
        ],
    );
    assert!(is_satisfied(&mut session));
}

/// With the space after `:` forbidden, Qwen's next-best token was `",`,
/// which opens a string value instead, and every value came back as `, `.
/// The grammar cannot tell that string from a real one once the space is
/// written, so the fix is taking the space, not refusing the string.
#[test]
fn the_space_after_a_colon_no_longer_forces_a_junk_string() {
    let mut session = capital_session();
    drive(&mut session, &[OPEN_KEY, NAME, COLON]);
    assert!(allows(&mut session, SPACE_QUOTE));
}

/// Qwen pretty-prints a free-form answer, so the line break and indent after
/// `{` must be admitted or the first key comes back as `".a"` or `""`.
#[test]
fn a_response_format_takes_a_pretty_printed_object() {
    let mut session = capital_session();
    drive(&mut session, &bytes_of("{\n  "));
    assert!(allows(&mut session, byte(b'"')));
}

/// The template spells a non-string argument with `tojson`, so a nested
/// value takes the spaced separators it was trained on, and only those.
#[test]
fn a_nested_argument_is_spelled_as_the_template_writes_it() {
    let tools = r#"[{"type":"function","function":{"name":"book","parameters":{"type":"object",
        "properties":{"stay":{"type":"object","properties":{"city":{"type":"string"},
        "nights":{"type":"integer"}},"required":["city","nights"],"additionalProperties":false}},
        "required":["stay"]}}}]"#;
    let constraints = plan_with(
        tools,
        ToolChoice::Required,
        None,
        ReasoningIntent::Off,
        InitialReasoningState::Inactive,
        false,
    );
    let mut spaced = session(&constraints);
    drive(
        &mut spaced,
        &one_call("book", ("stay", r#"{"city": "Paris", "nights": 3}"#)),
    );
    assert!(is_satisfied(&mut spaced));

    let mut compact = session(&constraints);
    drive(&mut compact, &[TOOL_CALL]);
    drive(
        &mut compact,
        &bytes_of("\n<function=book>\n<parameter=stay>\n{\"city\":"),
    );
    assert!(!allows(&mut compact, byte(b'"')));
}
