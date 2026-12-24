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

//! The shipped MiniMax-M3 grammar, compiled by the real backend over a
//! vocabulary with the checkpoint's own marker ids, and driven token by token.
//!
//! The model writes every structural tag behind the single namespace token and
//! opens and closes the section with single tokens, so each call below is
//! spelled that way; everything else is one token per byte, which is the
//! loosest tokenization a mask has to be right for.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintPolicy, Constraints, FormatSpec, InitialReasoningState, PlanOptions, PromptContext,
    PromptOrigin, ReasoningIntent, ResolvedRequest, ToolChoice, ToolChoiceMode, ToolSchema,
    events::Piece, grammar_for, resolve_reasoning, spec_from_json, specs::MINIMAX_M3,
    testing::holding_schemas,
};
use formatspec_engine::{
    CompileRejectReason, GrammarAdmissionError, GrammarBackend, GrammarPayload, GrammarRuntime,
    MatcherSession, TokenId, VocabInfo, VocabSize,
};
use formatspec_xgrammar::XgrammarBackend;

mod common;
use common::{Turn, events::fold, read, shipped};

const EOS: TokenId = TokenId(200_020);
const TOOL_CALL: TokenId = TokenId(200_052);
const TOOL_CALL_END: TokenId = TokenId(200_053);
const NS: TokenId = TokenId(200_058);
const THINK: TokenId = TokenId(200_059);
const THINK_END: TokenId = TokenId(200_060);

const NS_TEXT: &str = "]<]minimax[>[";

/// The checkpoint's added tokens that the tokenizer marks `special`; the
/// markers above are `special: false`, so their bytes are ordinary text.
const SPECIAL_ADDED: [(u32, &str); 3] = [(200_019, "]~b]"), (200_020, "[e~["), (200_034, "]~!b[")];
const PLAIN_ADDED: [(u32, &str); 5] = [
    (200_052, "<tool_call>"),
    (200_053, "</tool_call>"),
    (200_058, NS_TEXT),
    (200_059, "<mm:think>"),
    (200_060, "</mm:think>"),
];

/// Byte `b` is token `b`; the rows between the bytes and the added tokens are
/// empty, like the three padding rows past the tokenizer's last id.
fn vocab() -> VocabInfo {
    vocab_with(NS_TEXT)
}

/// [`vocab`] with the namespace token spelling `namespace`.
fn vocab_with(namespace: &str) -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = vec![Vec::new(); 200_064];
    for byte in 0u16..256 {
        encoded[usize::from(byte)] = vec![byte as u8];
    }
    for (id, text) in SPECIAL_ADDED.into_iter().chain(PLAIN_ADDED) {
        encoded[id as usize] = text.as_bytes().to_vec();
    }
    encoded[NS.0 as usize] = namespace.as_bytes().to_vec();
    VocabInfo {
        vocab_size: VocabSize(200_064),
        encoded_vocab: encoded,
        eos_token_ids: vec![EOS],
        specials: SPECIAL_ADDED
            .iter()
            .map(|&(id, text)| (TokenId(id), text.as_bytes().to_vec()))
            .collect(),
    }
}

fn byte(b: u8) -> TokenId {
    TokenId(u32::from(b))
}

/// The tokens the model writes for `text`: the namespace and the section
/// markers as their single tokens, everything else byte by byte.
fn tokens_of(text: &str) -> Vec<TokenId> {
    let whole = [
        (NS_TEXT, NS),
        ("<tool_call>", TOOL_CALL),
        ("</tool_call>", TOOL_CALL_END),
        ("[e~[", EOS),
    ];
    let mut out = Vec::new();
    let mut rest = text;
    'outer: while !rest.is_empty() {
        for (spelling, id) in whole {
            if let Some(after) = rest.strip_prefix(spelling) {
                out.push(id);
                rest = after;
                continue 'outer;
            }
        }
        out.push(byte(rest.as_bytes()[0]));
        rest = &rest[1..];
    }
    out
}

fn split_namespace_tokens(tokens: &[TokenId]) -> Vec<TokenId> {
    tokens
        .iter()
        .flat_map(|&token| {
            if token == NS {
                NS_TEXT.bytes().map(byte).collect::<Vec<_>>()
            } else {
                vec![token]
            }
        })
        .collect()
}

/// The pieces a host hands the parser for `tokens`: the three section ids as
/// specials, every other token as the byte it is.
fn pieces_of(tokens: &[TokenId]) -> Vec<Piece> {
    tokens
        .iter()
        .map(|&token| match token {
            NS | TOOL_CALL | TOOL_CALL_END => Piece::Special { id: token },
            _ => Piece::Text {
                text: char::from(token.0 as u8).to_string(),
            },
        })
        .collect()
}

fn element(name: &str, body: &str) -> String {
    format!("{NS_TEXT}<{name}>{body}{NS_TEXT}</{name}>")
}

fn invoke(name: &str, body: &str) -> String {
    format!("{NS_TEXT}<invoke name=\"{name}\">{body}{NS_TEXT}</invoke>\n")
}

/// A whole section, exactly as the chat template renders a call in history.
fn section(invokes: &[String]) -> String {
    format!(
        "{NS_TEXT}<tool_call>\n{}{NS_TEXT}</tool_call>",
        invokes.concat()
    )
}

const WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather",
    "parameters":{"type":"object","properties":{"city":{"type":"string"},
    "days":{"type":"integer"}},"required":["city"]}}}"#;

const ENUM_CITY: &str = r#"{"type":"function","function":{"name":"get_city",
    "parameters":{"type":"object","properties":{"city":{"type":"string",
    "enum":["Paris","Tokyo"]}},"required":["city"]}}}"#;

const STRICT_ENUM_CITY: &str = r#"{"type":"function","function":{"name":"get_city","strict":true,
    "parameters":{"type":"object","properties":{"city":{"type":"string",
    "enum":["Paris","Tokyo"]}},"required":["city"]}}}"#;

const ORDER: &str = r#"{"type":"function","function":{"name":"create_order",
    "parameters":{"type":"object","properties":{
        "user_id":{"type":"integer"},
        "urgent":{"type":"boolean"},
        "shipping":{"type":"object","properties":{"city":{"type":"string"},"zip":{"type":"integer"}}},
        "items":{"type":"array","items":{"type":"object","properties":{
            "sku":{"type":"string"},"qty":{"type":"integer"}}}}},
    "required":["user_id"]}}}"#;

fn tools_json(tools: &[&str]) -> String {
    format!("[{}]", tools.join(","))
}

fn plan(turn: Turn) -> Constraints {
    turn.plan(&shipped())
}

/// A turn whose model decides whether to reason, calling any of `tools`.
fn adaptive(tools: &[&str]) -> Turn {
    Turn {
        tools_json: tools_json(tools),
        intent: ReasoningIntent::Adaptive,
        state: Some(InitialReasoningState::ModelDecides),
        ..Turn::default()
    }
}

fn auto(tools: &[&str], parallel: bool) -> Constraints {
    plan(Turn {
        parallel,
        ..adaptive(tools)
    })
}

/// Opens a reasoning block and writes `thought` into it.
fn enter_reasoning(session: &mut MatcherSession, thought: &str) {
    drive(session, &[THINK]);
    drive(session, &tokens_of(thought));
}

fn session(constraints: &Constraints) -> MatcherSession {
    session_with(&vocab(), constraints)
}

fn session_with(vocab: &VocabInfo, constraints: &Constraints) -> MatcherSession {
    let payload = constraints
        .payload
        .as_ref()
        .expect("a tools request carries a grammar");
    let backend = XgrammarBackend::try_new(vocab).expect("the vocab builds a backend");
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

fn allows(session: &mut MatcherSession, token: TokenId) -> bool {
    session.fill();
    session.mask().is_allowed(token)
}

/// `[e~[` is both the spec's turn terminator and the model's stop token, so a
/// complete turn is one that admits it and then accepts it cleanly.
fn ends_turn(session: &mut MatcherSession) -> bool {
    let admitted = allows(session, EOS);
    if admitted {
        drive(session, &[EOS]);
    }
    admitted && session.error().is_none()
}

fn weather(city: &str) -> String {
    invoke(
        "get_weather",
        &(element("city", city) + &element("days", "5")),
    )
}

#[test]
fn the_plain_namespace_is_enforced_by_its_text_trigger() {
    let constraints = auto(&[WEATHER], true);
    let gate = constraints.payload.as_ref().expect("a grammar").gate();
    assert!(gate.trigger.is_empty());
    assert!(gate.suspend_until.is_empty());
}

/// A namespace the vocabulary marks `special` is removed from ordinary text
/// matching, so only a token node can name it: the grammar keeps the token
/// trigger and frames the section and each invoke head with the token, not
/// with its spelling.
///
/// The invoke's argument tags still spell the namespace as a byte literal in
/// the xgrammar `minimax_m3_xml` style, so a special namespace stops
/// matching at the first argument tag; the shipped checkpoint does not mark
/// its namespace special, so no in-tree spec reaches that.
#[test]
fn a_special_namespace_keeps_its_token_trigger_and_frame() {
    let marked = MINIMAX_M3.replacen(
        "\"id\": 200058,\n        \"special\": false",
        "\"id\": 200058,\n        \"special\": true",
        1,
    );
    assert_ne!(marked, MINIMAX_M3, "the namespace is marked special");
    let spec = spec_from_json(&marked).expect("valid");
    let constraints = adaptive(&[WEATHER]).plan(&spec);
    let payload = constraints.payload.as_ref().expect("a grammar");
    assert_eq!(payload.gate().trigger, vec![NS]);

    let mut vocab = vocab();
    vocab.specials.push((NS, NS_TEXT.as_bytes().to_vec()));
    let backend = XgrammarBackend::try_new(&vocab).expect("the vocab builds a backend");
    let mut matcher = GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .expect("the fold's grammar is admitted");
    drive(&mut matcher, &tokens_of("Let me check that for you. "));
    drive(
        &mut matcher,
        &tokens_of(&format!(
            "{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"get_weather\">"
        )),
    );
}

#[test]
fn free_text_can_precede_a_text_triggered_call() {
    let constraints = auto(&[WEATHER], true);
    let mut matcher = session(&constraints);
    drive(&mut matcher, &tokens_of("Let me check that for you. "));
    drive(&mut matcher, &tokens_of(&section(&[weather("Paris")])));
    assert!(ends_turn(&mut matcher));
}

#[test]
fn partial_namespace_prefixes_can_transition_into_a_call() {
    let constraints = auto(&[WEATHER], true);
    for split in 1..NS_TEXT.len() {
        let mut matcher = session(&constraints);
        let prefix = &NS_TEXT.as_bytes()[..split];
        drive(
            &mut matcher,
            &prefix.iter().copied().map(byte).collect::<Vec<_>>(),
        );
        let remainder = std::str::from_utf8(&NS_TEXT.as_bytes()[split..]).unwrap();
        let call = section(&[weather("Paris")]);
        drive(
            &mut matcher,
            &tokens_of(&format!(
                "{remainder}{}",
                call.strip_prefix(NS_TEXT).unwrap()
            )),
        );
        assert!(ends_turn(&mut matcher), "namespace split at byte {split}");
    }
}

#[test]
fn split_plain_namespace_cannot_bypass_enum_grammar() {
    let constraints = auto(&[ENUM_CITY], false);
    let text = section(&[invoke("get_city", &element("city", "London"))]);
    let tokens = split_namespace_tokens(&tokens_of(&text));
    assert!(!tokens.contains(&NS));

    let mut matcher = session(&constraints);
    let mut accepted = true;
    for &token in &tokens {
        matcher.fill();
        if matcher.error().is_some() || !matcher.mask().is_allowed(token) {
            accepted = false;
            break;
        }
        accepted &= matcher.try_consume_tokens(&[token]) == 1;
        if !accepted {
            break;
        }
    }
    if accepted {
        accepted = ends_turn(&mut matcher);
    }

    let parsed = fold(&read(&shipped(), &constraints.seed, &pieces_of(&tokens)));
    assert!(!accepted, "an invalid enum value passed the tool grammar");
    assert_eq!(parsed.calls.len(), 1);
    assert!(
        parsed.calls[0].partial,
        "the parser marks the schema-invalid call partial"
    );
}

#[test]
fn split_plain_namespace_cannot_bypass_bounded_frame_grammar() {
    let constraints = auto(&[WEATHER], false);
    let text = format!(
        "{NS_TEXT}<tool_call>\n\n{}{NS_TEXT}</tool_call>",
        weather("London")
    );
    let tokens = split_namespace_tokens(&tokens_of(&text));
    assert!(!tokens.contains(&NS));

    let mut matcher = session(&constraints);
    let mut accepted = true;
    for &token in &tokens {
        matcher.fill();
        if matcher.error().is_some() || !matcher.mask().is_allowed(token) {
            accepted = false;
            break;
        }
        accepted &= matcher.try_consume_tokens(&[token]) == 1;
        if !accepted {
            break;
        }
    }
    if accepted {
        accepted = ends_turn(&mut matcher);
    }

    let parsed = fold(&read(&shipped(), &constraints.seed, &pieces_of(&tokens)));
    assert!(
        !accepted,
        "a split namespace let the parser's complete but overlong frame bypass grammar: {parsed:#?}"
    );
    assert_eq!(parsed.calls.len(), 1, "fixture is a full tool frame");
    assert!(!parsed.calls[0].partial, "the parser completed the call");
}

#[test]
fn a_valid_call_with_split_plain_namespaces_completes() {
    let constraints = auto(&[WEATHER], false);
    let text = section(&[weather("Paris")]);
    let tokens = split_namespace_tokens(&tokens_of(&text));
    assert!(!tokens.contains(&NS));

    let mut matcher = session(&constraints);
    drive(&mut matcher, &tokens);
    assert!(ends_turn(&mut matcher));
}

#[test]
fn a_rendered_call_drives_to_the_end_of_the_turn() {
    let mut session = session(&auto(&[WEATHER], true));
    drive(
        &mut session,
        &tokens_of(&section(&[weather("San Francisco")])),
    );
    assert!(ends_turn(&mut session), "the turn is complete");
}

#[test]
fn several_invokes_share_one_section_only_when_parallel_calls_are_on() {
    for parallel in [true, false] {
        let mut session = session(&auto(&[WEATHER], parallel));
        drive(&mut session, &tokens_of(&format!("{NS_TEXT}<tool_call>\n")));
        drive(&mut session, &tokens_of(&weather("SF")));
        drive(&mut session, &[NS]);
        assert!(allows(&mut session, TOOL_CALL_END), "the section can close");
        assert_eq!(
            allows(&mut session, byte(b'<')),
            parallel,
            "parallel={parallel}: a second invoke"
        );
    }
}

#[test]
fn the_section_opens_with_its_own_token_after_the_namespace() {
    let mut session = session(&auto(&[WEATHER], true));
    drive(&mut session, &[NS]);
    assert!(allows(&mut session, TOOL_CALL));
    assert!(!allows(&mut session, byte(b'x')));
}

#[test]
fn the_invoke_name_is_one_of_the_declared_tools() {
    let mut session = session(&auto(&[WEATHER, ORDER], true));
    drive(
        &mut session,
        &tokens_of(&format!("{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"")),
    );
    assert!(allows(&mut session, byte(b'g')));
    assert!(allows(&mut session, byte(b'c')));
    assert!(!allows(&mut session, byte(b'x')), "no undeclared tool");
}

#[test]
fn a_required_parameter_cannot_be_skipped() {
    let mut session = session(&auto(&[WEATHER], true));
    drive(
        &mut session,
        &tokens_of(&format!(
            "{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"get_weather\">{NS_TEXT}<"
        )),
    );
    assert!(allows(&mut session, byte(b'c')), "`city` opens");
    assert!(
        !allows(&mut session, byte(b'/')),
        "the invoke cannot close without `city`"
    );
}

#[test]
fn a_string_value_runs_to_the_namespace_and_an_integer_is_digits() {
    let mut session = session(&auto(&[WEATHER], true));
    drive(
        &mut session,
        &tokens_of(&format!(
            "{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"get_weather\">{NS_TEXT}<city>New York"
        )),
    );
    assert!(allows(&mut session, byte(b'!')), "a string admits any text");
    assert!(allows(&mut session, NS), "and ends at the namespace");
    drive(
        &mut session,
        &tokens_of(&format!("{NS_TEXT}</city>{NS_TEXT}<days>")),
    );
    assert!(allows(&mut session, byte(b'7')));
    assert!(!allows(&mut session, byte(b'x')), "an integer is digits");
}

/// The namespace cannot hide inside a value, in either spelling: once its
/// bytes are complete the value is over and only the close tag may follow.
/// That is what lets the parser read the first namespace after a value as its
/// close.
#[test]
fn a_string_value_cannot_contain_the_namespace() {
    let prefix =
        format!("{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"get_weather\">{NS_TEXT}<city>a");
    let spellings: [Vec<TokenId>; 2] = [vec![NS], NS_TEXT.bytes().map(byte).collect()];
    for spelling in spellings {
        let mut session = session(&auto(&[WEATHER], true));
        drive(&mut session, &tokens_of(&prefix));
        drive(&mut session, &spelling);
        assert!(allows(&mut session, byte(b'<')), "the close tag opens");
        assert!(
            !allows(&mut session, byte(b'x')),
            "value text cannot resume"
        );
    }
}

/// A `special: false` marker is text inside a value, so the parser has to read
/// its id as literal text there (`a_section_marker_inside_a_value_is_text`).
#[test]
fn a_section_marker_token_is_admissible_inside_a_string_value() {
    let mut session = session(&auto(&[WEATHER], true));
    drive(
        &mut session,
        &tokens_of(&format!(
            "{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"get_weather\">{NS_TEXT}<city>"
        )),
    );
    assert!(allows(&mut session, TOOL_CALL));
}

/// The nested arguments the chat template's `to_xml` renders for a call in
/// history are exactly what the grammar admits for that schema.
#[test]
fn nested_objects_and_item_arrays_drive_as_the_template_renders_them() {
    let body = [
        element("user_id", "42"),
        element("urgent", "true"),
        element(
            "shipping",
            &(element("city", "Singapore") + &element("zip", "18956")),
        ),
        element(
            "items",
            &(element("item", &(element("sku", "book-001") + &element("qty", "2")))
                + &element("item", &(element("sku", "pen-007") + &element("qty", "5")))),
        ),
    ]
    .concat();
    let mut session = session(&auto(&[ORDER], true));
    drive(
        &mut session,
        &tokens_of(&section(&[invoke("create_order", &body)])),
    );
    assert!(ends_turn(&mut session));
}

#[test]
fn a_boolean_is_true_or_false() {
    let mut session = session(&auto(&[ORDER], true));
    drive(
        &mut session,
        &tokens_of(&format!(
            "{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"create_order\">{}{NS_TEXT}<urgent>",
            element("user_id", "1")
        )),
    );
    assert!(allows(&mut session, byte(b't')));
    assert!(allows(&mut session, byte(b'f')));
    assert!(!allows(&mut session, byte(b'y')));
}

/// `thinking_mode=enabled` opens generation inside the channel. Plain-ID
/// reasoning boundaries are enforced by the grammar from the first token.
#[test]
fn a_forced_call_after_enabled_reasoning_starts_after_the_reasoning_close() {
    let constraints = plan(Turn {
        tool_choice: ToolChoice::Required,
        intent: ReasoningIntent::On,
        state: Some(InitialReasoningState::Active),
        parallel: false,
        ..adaptive(&[WEATHER])
    });
    let gate = constraints.payload.as_ref().expect("a grammar").gate();
    assert!(gate.suspend_until.is_empty());
    assert!(gate.trigger.is_empty());

    let mut session = session(&constraints);
    assert!(
        allows(&mut session, byte(b'x')),
        "reasoning text is allowed"
    );
    assert!(!allows(&mut session, EOS), "reasoning cannot end the turn");
    drive(&mut session, &tokens_of("thinking"));
    drive(&mut session, &[THINK_END]);
    assert!(!allows(&mut session, EOS), "a call is still required");
    drive(&mut session, &tokens_of(&section(&[weather("SF")])));
    assert!(
        !allows(&mut session, NS),
        "a named single call admits no second section"
    );
    assert!(ends_turn(&mut session));
}

#[test]
fn active_m3_reasoning_constrains_after_token_or_byte_close_and_allows_early_call_exit() {
    let constraints = plan(Turn {
        tool_choice: ToolChoice::Required,
        intent: ReasoningIntent::On,
        state: Some(InitialReasoningState::Active),
        parallel: false,
        ..adaptive(&[ENUM_CITY])
    });
    let payload = constraints.payload.as_ref().expect("a grammar");
    assert!(payload.gate().suspend_until.is_empty());
    assert!(payload.gate().trigger.is_empty());

    let prefix =
        format!("{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"get_city\">{NS_TEXT}<city>");
    let suffix = format!("Paris{NS_TEXT}</city>{NS_TEXT}</invoke>\n{NS_TEXT}</tool_call>");
    for close in [vec![THINK_END], tokens_of("</mm:think>")] {
        let mut matcher = session(&constraints);
        drive(&mut matcher, &tokens_of("considering city"));
        drive(&mut matcher, &close);
        assert!(!allows(&mut matcher, EOS), "the call is still required");
        drive(&mut matcher, &split_namespace_tokens(&tokens_of(&prefix)));
        assert!(
            !allows(&mut matcher, byte(b'L')),
            "London is outside the enum"
        );
        assert!(allows(&mut matcher, byte(b'P')), "Paris is in the enum");
        drive(&mut matcher, &split_namespace_tokens(&tokens_of(&suffix)));
        assert!(ends_turn(&mut matcher));
    }

    let early_call = section(&[invoke("get_city", &element("city", "Paris"))]);
    let early_tokens = split_namespace_tokens(&tokens_of(&early_call));
    let mut matcher = session(&constraints);
    drive(&mut matcher, &tokens_of("considering city"));
    drive(&mut matcher, &early_tokens);
    assert!(
        ends_turn(&mut matcher),
        "the parser's close-free tool exit is valid"
    );

    let pieces = pieces_of(&[tokens_of("considering city"), early_tokens.clone()].concat());
    let parsed = fold(&read(&shipped(), &constraints.seed, &pieces));
    assert_eq!(parsed.calls.len(), 1);
    assert!(!parsed.calls[0].partial);

    let mut no_call = session(&constraints);
    drive(&mut no_call, &tokens_of("considering city"));
    assert!(
        !allows(&mut no_call, EOS),
        "reasoning alone cannot satisfy required"
    );

    let optional = plan(Turn {
        intent: ReasoningIntent::On,
        state: Some(InitialReasoningState::Active),
        parallel: false,
        ..adaptive(&[ENUM_CITY])
    });
    assert!(
        optional
            .payload
            .as_ref()
            .expect("a grammar")
            .gate()
            .suspend_until
            .is_empty()
    );
    let mut optional_no_call = session(&optional);
    drive(&mut optional_no_call, &tokens_of("considering city"));
    assert!(
        ends_turn(&mut optional_no_call),
        "auto may end without a call"
    );
}

#[test]
fn active_auto_reasoning_can_exit_without_spec_terminators() {
    const RESPONSE_SCHEMA: &str = r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}"#;

    let mut document: serde_json::Value = serde_json::from_str(MINIMAX_M3).unwrap();
    document["terminators"] = serde_json::json!([]);
    let spec = spec_from_json(&document.to_string()).expect("M3 without turn terminators");
    let active = || Turn {
        intent: ReasoningIntent::On,
        state: Some(InitialReasoningState::Active),
        parallel: false,
        ..adaptive(&[WEATHER])
    };

    let optional = active().plan(&spec);
    let mut no_call = session(&optional);
    drive(&mut no_call, &tokens_of("considering the weather"));
    assert!(
        ends_turn(&mut no_call),
        "auto reasoning can end without a tool call or declared terminator"
    );

    let required = Turn {
        tool_choice: ToolChoice::Required,
        ..active()
    }
    .plan(&spec);
    let mut required_no_call = session(&required);
    drive(&mut required_no_call, &tokens_of("considering the weather"));
    assert!(
        !allows(&mut required_no_call, EOS),
        "required choice still needs a call"
    );

    let schema = Turn {
        response_schema: Some(RESPONSE_SCHEMA.to_owned()),
        ..active()
    }
    .plan(&spec);
    let mut schema_no_answer = session(&schema);
    drive(&mut schema_no_answer, &tokens_of("considering the weather"));
    assert!(
        !allows(&mut schema_no_answer, EOS),
        "a response schema still needs a valid answer"
    );
}

#[test]
fn active_auto_with_schema_keeps_schema_or_strict_call_mandatory() {
    const RESPONSE_SCHEMA: &str = r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}"#;
    let constraints = plan(Turn {
        tools_json: tools_json(&[STRICT_ENUM_CITY]),
        tool_choice: ToolChoice::Auto,
        response_schema: Some(RESPONSE_SCHEMA.to_owned()),
        intent: ReasoningIntent::On,
        state: Some(InitialReasoningState::Active),
        parallel: false,
        ..Turn::default()
    });
    let payload = constraints.payload.as_ref().expect("a grammar");
    assert!(payload.gate().suspend_until.is_empty());
    assert!(payload.gate().trigger.is_empty());

    for close in [vec![THINK_END], tokens_of("</mm:think>")] {
        let mut schema_answer = session(&constraints);
        drive(&mut schema_answer, &tokens_of("thinking"));
        assert!(
            !allows(&mut schema_answer, EOS),
            "schema or strict call is required"
        );
        drive(&mut schema_answer, &close);
        assert!(
            allows(&mut schema_answer, byte(b'{')),
            "the schema answer remains available"
        );
        drive(&mut schema_answer, &tokens_of(r#"{"answer":"ok"}"#));
        assert!(ends_turn(&mut schema_answer));
    }

    let call = section(&[invoke("get_city", &element("city", "Paris"))]);
    let mut early_call = session(&constraints);
    drive(&mut early_call, &tokens_of("thinking"));
    drive(&mut early_call, &split_namespace_tokens(&tokens_of(&call)));
    assert!(
        ends_turn(&mut early_call),
        "a valid strict call can exit reasoning early"
    );

    let mut no_call = session(&constraints);
    drive(&mut no_call, &tokens_of("thinking"));
    assert!(
        !allows(&mut no_call, EOS),
        "reasoning cannot bypass both required outputs"
    );
}

/// `get_weather` named out of both tools, so `create_order` is declared to the
/// parser and refused by the mask.
fn named_weather(intent: ReasoningIntent) -> Constraints {
    plan(Turn {
        tool_choice: ToolChoice::Named("get_weather".to_owned()),
        intent,
        ..adaptive(&[WEATHER, ORDER])
    })
}

fn order() -> String {
    invoke(
        "create_order",
        &[
            element("user_id", "42"),
            element("urgent", "true"),
            element(
                "shipping",
                &(element("city", "SF") + &element("zip", "94107")),
            ),
            element(
                "items",
                &element("item", &(element("sku", "book") + &element("qty", "2"))),
            ),
        ]
        .concat(),
    )
}

#[test]
fn named_choice_keeps_declared_namespace_arguments_typed() {
    let constraints = named_weather(ReasoningIntent::Adaptive);
    // Hosts serialize the seed before constructing the response parser.
    let seed = serde_json::from_str(&serde_json::to_string(&constraints.seed).unwrap()).unwrap();
    for (name, call, expected) in [
        (
            "get_weather",
            weather("SF"),
            serde_json::json!({"city": "SF", "days": 5}),
        ),
        (
            "create_order",
            order(),
            serde_json::json!({
                "user_id": 42, "urgent": true,
                "shipping": {"city": "SF", "zip": 94107},
                "items": [{"sku": "book", "qty": 2}]
            }),
        ),
    ] {
        let pieces = pieces_of(&tokens_of(&section(&[call])));
        let folded = fold(&read(&shipped(), &seed, &pieces));
        let [call] = &folded.calls[..] else {
            panic!("{name}: one call, got {:?}", folded.calls);
        };
        assert_eq!(call.name, name);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&call.arguments).unwrap(),
            expected
        );
        assert!(!call.partial);
    }
}

#[test]
fn named_choice_masks_the_unselected_call_and_admits_the_selected_one() {
    let constraints = named_weather(ReasoningIntent::Adaptive);
    let mut rejected = session(&constraints);
    let mut masked = false;
    for token in tokens_of(&section(&[order()])) {
        if !allows(&mut rejected, token) {
            masked = true;
            break;
        }
        assert_eq!(rejected.try_consume_tokens(&[token]), 1);
    }
    assert!(masked, "the complete unselected call must be masked");
    let mut selected = session(&constraints);
    drive(&mut selected, &tokens_of(&section(&[weather("SF")])));
    assert!(ends_turn(&mut selected));
}

/// A named choice keeps the complete inventory for the parser, while the mask
/// admits only the selected function after either adaptive reasoning branch.
#[test]
fn adaptive_named_choice_is_mandatory_with_or_without_reasoning() {
    for intent in [ReasoningIntent::Adaptive, ReasoningIntent::Unspecified] {
        let constraints = named_weather(intent);
        assert!(
            constraints
                .payload
                .as_ref()
                .expect("a grammar")
                .gate()
                .is_immediate()
        );
        for thinks in [false, true] {
            let mut session = session(&constraints);
            assert!(allows(&mut session, THINK));
            assert!(allows(&mut session, NS));
            assert!(!allows(&mut session, EOS));
            assert!(!allows(&mut session, byte(b'x')));
            if thinks {
                enter_reasoning(&mut session, "weather first");
                // The namespace can be quoted in reasoning; the complete
                // namespace plus section opener must not escape the channel.
                let mut probe = self::session(&constraints);
                drive(&mut probe, &[THINK, NS]);
                assert!(!allows(&mut probe, TOOL_CALL));
                drive(&mut session, &[THINK_END]);
                assert!(!allows(&mut session, THINK), "at most one reasoning block");
                assert!(
                    !allows(&mut session, EOS),
                    "reasoning cannot replace the call"
                );
                assert!(
                    !allows(&mut session, byte(b'x')),
                    "no prose gap before the call"
                );
            }
            drive(
                &mut session,
                &tokens_of(&format!("{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"")),
            );
            assert!(
                !allows(&mut session, byte(b'c')),
                "the other offered tool is masked"
            );
            drive(
                &mut session,
                &tokens_of(&format!(
                    "get_weather\">{}{NS_TEXT}</invoke>\n",
                    element("city", "SF")
                )),
            );
            drive(&mut session, &[NS]);
            assert!(
                !allows(&mut session, byte(b'<')),
                "a named choice has exactly one invoke"
            );
            drive(&mut session, &[TOOL_CALL_END]);
            assert!(!allows(&mut session, NS), "no second section");
            assert!(ends_turn(&mut session));
        }
    }
}

#[test]
fn adaptive_response_schema_is_mandatory_with_or_without_reasoning() {
    const SCHEMA: &str = r#"{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false}"#;
    for (intent, auto_tools) in [
        (ReasoningIntent::Adaptive, false),
        (ReasoningIntent::Adaptive, true),
        (ReasoningIntent::Unspecified, false),
        (ReasoningIntent::Unspecified, true),
    ] {
        let constraints = plan(Turn {
            tools_json: tools_json(if auto_tools { &[WEATHER] } else { &[] }),
            tool_choice: if auto_tools {
                ToolChoice::Auto
            } else {
                ToolChoice::None
            },
            response_schema: Some(SCHEMA.to_owned()),
            intent,
            state: None,
            ..Turn::default()
        });
        for thinks in [false, true] {
            let mut session = session(&constraints);
            assert!(allows(&mut session, THINK));
            assert!(!allows(&mut session, EOS));
            // Tools under `auto` keep a call open beside the schema.
            assert_eq!(allows(&mut session, NS), auto_tools);
            if thinks {
                enter_reasoning(&mut session, "choose a number");
                drive(&mut session, &[THINK_END]);
                assert!(!allows(&mut session, EOS));
                assert!(!allows(&mut session, THINK));
                assert!(!allows(&mut session, byte(b'x')));
            }
            drive(&mut session, &tokens_of(r#"{"n":"#));
            assert!(
                !allows(&mut session, byte(b'"')),
                "the declared integer stays typed"
            );
            drive(&mut session, &tokens_of("1}"));
            assert!(ends_turn(&mut session));
        }
    }
}

/// With thinking disabled the prompt already closed the channel, so the call
/// grammar applies from the first token and an opener is just free text.
#[test]
fn a_disabled_turn_triggers_on_the_namespace_like_adaptive() {
    let constraints = plan(Turn {
        tools_json: tools_json(&[WEATHER]),
        ..Turn::default()
    });
    let gate = constraints.payload.as_ref().expect("a grammar").gate();
    assert!(gate.trigger.is_empty());
    let mut session = session(&constraints);
    drive(&mut session, &tokens_of(&section(&[weather("SF")])));
    assert!(ends_turn(&mut session));
}

/// Adaptive reasoning is free text ahead of the call phase: the model may open
/// and close a block, then call.
#[test]
fn adaptive_reasoning_then_a_call() {
    let mut session = session(&auto(&[WEATHER], true));
    enter_reasoning(&mut session, "weather first");
    drive(&mut session, &[THINK_END]);
    drive(&mut session, &tokens_of(&section(&[weather("SF")])));
    assert!(ends_turn(&mut session));
}

#[test]
fn a_mixed_container_union_round_trips_through_the_matcher_and_parser() {
    let tool = r#"{"type":"function","function":{"name":"f","parameters":{
        "type":"object","properties":{"v":{"anyOf":[
            {"type":"array","items":{"type":"boolean"}},
            {"type":"object","properties":{"item":{"type":"integer"}},
             "required":["item"],"additionalProperties":false}
        ]}},"required":["v"]}}}"#;
    let constraints = auto(&[tool], false);
    for (text, expected) in [
        ("3", serde_json::json!({"v": {"item": 3}})),
        ("true", serde_json::json!({"v": [true]})),
    ] {
        let tokens = tokens_of(&section(&[invoke(
            "f",
            &element("v", &element("item", text)),
        )]));
        let mut matcher = session(&constraints);
        drive(&mut matcher, &tokens);
        assert!(ends_turn(&mut matcher));
        let parsed = fold(&read(&shipped(), &constraints.seed, &pieces_of(&tokens)));
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
            expected
        );
        assert!(!parsed.calls[0].partial);
    }
}

/// MiniMax-M3's template leaves a `null` argument out, so a required member
/// that admits `null` may be omitted, and it reads back as `null`. A pinned
/// container literal keeps its `null` member required: the reader fills an
/// omitted member only from a declared `required`, and a `const` has none, so
/// `<mode></mode>` would read `{}` and fail the client's `const` (AGENT-920).
#[test]
fn an_omitted_null_reads_back_and_a_pinned_literal_keeps_its_null_member() {
    let tool = r#"{"type":"function","function":{"name":"f","parameters":{
        "type":"object","properties":{
            "mode":{"const":{"a":null}},
            "n":{"type":["string","null"]}},
        "required":["mode","n"]}}}"#;
    let constraints = auto(&[tool], false);
    let tokens = tokens_of(&section(&[invoke(
        "f",
        &element("mode", &element("a", "null")),
    )]));
    let mut matcher = session(&constraints);
    drive(&mut matcher, &tokens);
    assert!(ends_turn(&mut matcher));
    let parsed = fold(&read(&shipped(), &constraints.seed, &pieces_of(&tokens)));
    assert_eq!(parsed.calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
        serde_json::json!({"mode": {"a": null}, "n": null})
    );

    let mut matcher = session(&constraints);
    drive(
        &mut matcher,
        &tokens_of(&format!(
            "{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"f\">{NS_TEXT}<mode>{NS_TEXT}<"
        )),
    );
    assert!(allows(&mut matcher, byte(b'a')), "`a` opens");
    assert!(
        !allows(&mut matcher, byte(b'/')),
        "the literal cannot close without its null member"
    );
}

/// Every schema shape a tool commonly declares compiles in the namespace style.
/// With `any_whitespace` off, the backend's brace-less rendering of an optional
/// member leaves an empty EBNF element and every one of these but the open
/// object failed to compile.
#[test]
fn every_common_schema_shape_compiles() {
    let shapes = [
        r#"{"s":{"type":"object","properties":{"c":{"type":"string"},"z":{"type":"integer"}}}}"#,
        r#"{"a":{"type":"array","items":{"type":"integer"}}}"#,
        r#"{"a":{"type":"array","items":{"type":"object","properties":{"k":{"type":"string"},"q":{"type":"integer"}}}}}"#,
        r#"{"a":{"type":"array"}}"#,
        r#"{"m":{"type":"object","additionalProperties":{"type":"integer"}}}"#,
        r#"{"u":{"type":"string","enum":["c","f"]}}"#,
        r#"{"u":{"type":["string","null"]}}"#,
        r#"{"u":{"anyOf":[{"type":"integer"},{"type":"string"}]}}"#,
        r#"{"u":{"type":"number"}}"#,
        r#"{"u":{"type":"boolean"}}"#,
        r#"{"u":{"type":"string","maxLength":5}}"#,
        r#"{"u":{"type":"string","pattern":"^[a-z]+$"}}"#,
        r#"{}"#,
    ];
    for properties in shapes {
        let tool = format!(
            r#"{{"type":"function","function":{{"name":"f","parameters":{{"type":"object","properties":{properties}}}}}}}"#
        );
        session(&auto(&[&tool], true));
    }
}

/// The whitespace the backend needs for an optional member is bounded, so a
/// value can gain at most one blank on either side.
#[test]
fn value_whitespace_is_bounded_to_one() {
    let mut session = session(&auto(&[WEATHER], true));
    drive(
        &mut session,
        &tokens_of(&format!(
            "{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"get_weather\">{}{NS_TEXT}<days> ",
            element("city", "SF")
        )),
    );
    assert!(allows(&mut session, byte(b'5')));
    assert!(
        !allows(&mut session, byte(b' ')),
        "a second blank overruns the bound"
    );
}

/// Every value is bare text, a nested one too, so the backend enforces a
/// length bound exactly at any depth, and the planner keeps it.
#[test]
fn a_length_bound_holds_at_every_depth() {
    let open = |inner: &str| format!("{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"f\">{inner}");
    for (properties, head) in [
        (
            r#"{"u":{"type":"string","maxLength":3}}"#,
            format!("{NS_TEXT}<u>"),
        ),
        (
            r#"{"s":{"type":"object","properties":{"c":{"type":"string","maxLength":3}}}}"#,
            format!("{NS_TEXT}<s>{NS_TEXT}<c>"),
        ),
        (
            r#"{"a":{"type":"array","items":{"type":"string","maxLength":3}}}"#,
            format!("{NS_TEXT}<a>{NS_TEXT}<item>"),
        ),
    ] {
        let tool = format!(
            r#"{{"type":"function","function":{{"name":"f","parameters":{{"type":"object","properties":{properties}}}}}}}"#
        );
        let constraints = auto(&[&tool], true);
        assert!(constraints.dropped.is_empty(), "{:?}", constraints.dropped);
        let mut session = session(&constraints);
        drive(&mut session, &tokens_of(&open(&format!("{head}abc"))));
        assert!(allows(&mut session, NS), "{properties}");
        assert!(
            !allows(&mut session, byte(b'd')),
            "{properties}: overruns the bound"
        );
    }
}

/// A `namespace_xml` value keeps a `pattern` or `format` that cannot spell
/// the namespace, anchored or not, and the backend enforces it on the bare
/// text, and neither lets the value spell the namespace that ends it.
#[test]
fn a_kept_pattern_or_format_is_enforced_and_cannot_spell_the_namespace() {
    for (schema, valid, bad_first) in [
        (r#"{"type":"string","pattern":"^[a-z]+"}"#, "abc", b'A'),
        (r#"{"type":"string","pattern":"[0-9]{2}"}"#, "42", b'x'),
        (r#"{"type":"string","format":"date"}"#, "2024-01-02", b'x'),
    ] {
        let tool = format!(
            r#"{{"type":"function","function":{{"name":"f","parameters":{{"type":"object","properties":{{"u":{schema}}}}}}}}}"#
        );
        let constraints = auto(&[&tool], true);
        assert!(
            constraints.dropped.is_empty(),
            "{schema}: {:?}",
            constraints.dropped
        );
        let open = format!("{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"f\">{NS_TEXT}<u>");

        let mut first = session(&constraints);
        drive(&mut first, &tokens_of(&open));
        assert!(
            !allows(&mut first, byte(bad_first)),
            "{schema}: the value's first byte is held to it"
        );

        for spelling in [vec![NS], NS_TEXT.bytes().map(byte).collect()] {
            let mut session = session(&constraints);
            drive(&mut session, &tokens_of(&format!("{open}{valid}")));
            drive(&mut session, &spelling);
            assert!(
                allows(&mut session, byte(b'<')),
                "{schema}: the close opens"
            );
            assert!(
                !allows(&mut session, byte(b'a')),
                "{schema}: value text cannot resume past the namespace"
            );
        }
    }
}

/// A pattern that could spell the namespace is dropped and reported: kept,
/// it would let a value run on past the namespace bytes, which the parser
/// reads as the value's end.
#[test]
fn a_pattern_that_can_spell_the_namespace_is_dropped() {
    let tool = r#"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
        "properties":{"city":{"type":"string","pattern":"^.*$"}},"required":["city"]}}}"#;
    let constraints = auto(&[tool], true);
    let dropped: Vec<_> = constraints.dropped.iter().map(|d| d.keyword).collect();
    assert_eq!(dropped, ["pattern"]);
    let mut value = session(&constraints);
    drive(
        &mut value,
        &tokens_of(&format!(
            "{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"get_weather\">{NS_TEXT}<city>a"
        )),
    );
    drive(&mut value, &NS_TEXT.bytes().map(byte).collect::<Vec<_>>());
    assert!(!allows(&mut value, byte(b'x')), "value text cannot resume");
}

/// A `oneOf` of closed objects, which the converter cannot prove disjoint,
/// is served exactly: one branch's members, never `{}` or a mix. Spelled
/// `anyOf`, the same branches admit `{}`.
#[test]
fn a_closed_object_one_of_argument_is_exclusive() {
    let tool = |union: &str| {
        format!(
            r#"{{"type":"function","function":{{"name":"pick","parameters":{{"type":"object",
            "properties":{{"by":{{"{union}":[
                {{"type":"object","additionalProperties":false,"properties":{{"id":{{"type":"integer"}}}}}},
                {{"type":"object","additionalProperties":false,"properties":{{"name":{{"type":"string"}}}}}}]}}}},
            "required":["by"]}}}}}}"#
        )
    };
    let exclusive = auto(&[&tool("oneOf")], true);
    for member in [element("id", "7"), element("name", "x")] {
        let mut call = session(&exclusive);
        drive(
            &mut call,
            &tokens_of(&section(&[invoke("pick", &element("by", &member))])),
        );
        assert!(ends_turn(&mut call), "{member}");
    }
    let open = format!("{NS_TEXT}<tool_call>\n{NS_TEXT}<invoke name=\"pick\">{NS_TEXT}<by>");
    let empty_close = format!("{open}{NS_TEXT}<");
    let mut empty = session(&exclusive);
    drive(&mut empty, &tokens_of(&empty_close));
    assert!(
        !allows(&mut empty, byte(b'/')),
        "the empty object is refused"
    );
    let mixed_prefix = format!("{open}{}{NS_TEXT}<", element("id", "7"));
    let mut mixed = session(&exclusive);
    drive(&mut mixed, &tokens_of(&mixed_prefix));
    assert!(
        !allows(&mut mixed, byte(b'n')),
        "a second branch's member is refused"
    );

    let mut inclusive = session(&auto(&[&tool("anyOf")], true));
    drive(&mut inclusive, &tokens_of(&empty_close));
    assert!(
        allows(&mut inclusive, byte(b'/')),
        "anyOf admits the empty object"
    );
}

/// The longest bound the backend builds on a value is the planner's budget
/// (`MAX_TAGGED_BOUND` in `plan/unenforceable.rs`): declared past the
/// planner, the backend builds 84 and refuses 85; planned, 85 is dropped and
/// both requests compile.
#[test]
fn the_planner_keeps_exactly_the_bounds_the_backend_builds() {
    let spec = spec_from_json(MINIMAX_M3).expect("the shipped MiniMax-M3 spec is valid");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    for (bound, kept) in [(84, true), (85, false)] {
        let parameters = serde_json::json!({"type": "object",
            "properties": {"u": {"type": "string", "maxLength": bound}}});
        let declared = ResolvedRequest {
            tool_choice: ToolChoiceMode::Auto,
            reasoning: resolve_reasoning(
                &spec,
                ReasoningIntent::Off,
                &PromptContext {
                    token_ids: &[],
                    origin: PromptOrigin::Pretokenized,
                    explicit_initial_state: Some(InitialReasoningState::Inactive),
                },
            )
            .expect("the reasoning resolves"),
            allow_multiple: true,
            parse_tool_calls: true,
            unconstrained_calls: false,
            tools: vec![ToolSchema {
                name: "f".to_string(),
                parameters: Some(parameters.clone()),
            }],
            response_schema: None,
        };
        let payload = grammar_for(&spec, &declared).expect("the fold succeeds");
        assert_eq!(
            backend.compile(&payload).is_ok(),
            kept,
            "{bound} as declared"
        );

        let tool = serde_json::json!({"type": "function",
            "function": {"name": "f", "parameters": parameters}})
        .to_string();
        let constraints = auto(&[&tool], true);
        assert_eq!(constraints.dropped.is_empty(), kept, "{bound}");
        session(&constraints);
    }
}

#[test]
fn text_reasoning_rejects_complete_namespace_call_exits() {
    let mut document: serde_json::Value = serde_json::from_str(MINIMAX_M3).unwrap();
    document["reasoning"]["open"] = serde_json::json!({"text":"<mm:think>"});
    document["reasoning"]["close"] = serde_json::json!({"text":"</mm:think>"});
    let spec = spec_from_json(&document.to_string()).expect("text reasoning over an id envelope");
    let constraints = Turn {
        tool_choice: ToolChoice::Named("get_weather".into()),
        state: None,
        ..adaptive(&[WEATHER, ORDER])
    }
    .plan(&spec);
    let mut probe = session(&constraints);
    drive(&mut probe, &tokens_of("<mm:think>private"));
    drive(&mut probe, &[NS]);
    assert!(
        !allows(&mut probe, TOOL_CALL),
        "the complete parser exit must be masked"
    );
    for thought in ["", "private"] {
        let mut valid = session(&constraints);
        drive(
            &mut valid,
            &tokens_of(&format!("<mm:think>{thought}</mm:think>")),
        );
        assert!(
            !allows(&mut valid, EOS),
            "reasoning still requires the selected call"
        );
        drive(
            &mut valid,
            &tokens_of(&section(&[invoke("get_weather", &element("city", "SF"))])),
        );
        assert!(ends_turn(&mut valid));
    }
}

#[test]
fn adaptive_required_choice_enforces_parallel_policy_after_either_reasoning_branch() {
    for (parallel, thinks) in [(false, false), (false, true), (true, false), (true, true)] {
        let constraints = plan(Turn {
            tool_choice: ToolChoice::Required,
            parallel,
            ..adaptive(&[WEATHER, ORDER])
        });
        let mut session = session(&constraints);
        assert!(!allows(&mut session, EOS));
        assert!(!allows(&mut session, byte(b'x')));
        if thinks {
            enter_reasoning(&mut session, "choose weather");
            drive(&mut session, &[THINK_END]);
            assert!(!allows(&mut session, EOS));
            assert!(!allows(&mut session, byte(b'x')));
        }
        drive(
            &mut session,
            &tokens_of(&format!("{NS_TEXT}<tool_call>\n{}", weather("SF"))),
        );
        drive(&mut session, &[NS]);
        assert_eq!(allows(&mut session, byte(b'<')), parallel);
        if parallel {
            drive(
                &mut session,
                &tokens_of(&format!(
                    "<invoke name=\"get_weather\">{}{NS_TEXT}</invoke>\n{NS_TEXT}",
                    element("city", "Paris")
                )),
            );
        }
        drive(&mut session, &[TOOL_CALL_END]);
        assert!(!allows(&mut session, NS));
        assert!(ends_turn(&mut session));
    }
}

fn json_map_tokens(text: &str) -> Vec<TokenId> {
    let mut rest = text.as_bytes();
    let mut tokens = Vec::new();
    while !rest.is_empty() {
        if let Some((spelling, id)) = [
            (NS_TEXT.as_bytes(), NS),
            (b"<tool_call>".as_slice(), TOOL_CALL),
            (b"</tool_call>".as_slice(), TOOL_CALL_END),
        ]
        .into_iter()
        .find(|(spelling, _)| rest.starts_with(spelling))
        {
            tokens.push(id);
            rest = &rest[spelling.len()..];
        } else {
            tokens.push(byte(rest[0]));
            rest = &rest[1..];
        }
    }
    tokens
}

fn json_map_pieces(tokens: &[TokenId]) -> Vec<Piece> {
    let mut pieces = Vec::new();
    let mut bytes = Vec::new();
    for &token in tokens {
        if matches!(token, NS | TOOL_CALL | TOOL_CALL_END) {
            if !bytes.is_empty() {
                pieces.push(Piece::Text {
                    text: String::from_utf8(std::mem::take(&mut bytes)).unwrap(),
                });
            }
            pieces.push(Piece::Special { id: token });
        } else {
            bytes.push(token.0 as u8);
        }
    }
    if !bytes.is_empty() {
        pieces.push(Piece::Text {
            text: String::from_utf8(bytes).unwrap(),
        });
    }
    pieces
}

fn json_map_is_rejected(constraints: &Constraints, tokens: &[TokenId]) -> bool {
    let mut matcher = session(constraints);
    for &token in tokens {
        if !allows(&mut matcher, token) {
            return true;
        }
        assert_eq!(matcher.try_consume_tokens(&[token]), 1);
    }
    !ends_turn(&mut matcher)
}

fn json_map_matcher_accepts(constraints: &Constraints, text: &str) -> bool {
    let mut matcher = session(constraints);
    for token in json_map_tokens(text) {
        if !allows(&mut matcher, token) || matcher.try_consume_tokens(&[token]) != 1 {
            return false;
        }
    }
    ends_turn(&mut matcher)
}

fn json_map_tokens_with_split_leaf(text: &str, leaf: &str) -> Vec<TokenId> {
    let start = text
        .find(leaf)
        .expect("the rendered text contains the leaf");
    let end = start + leaf.len();
    let mut tokens = json_map_tokens(&text[..start]);
    tokens.extend(json_map_tokens(leaf).into_iter().flat_map(|token| {
        if token == NS {
            NS_TEXT.bytes().map(byte).collect::<Vec<_>>()
        } else {
            vec![token]
        }
    }));
    tokens.extend(json_map_tokens(&text[end..]));
    tokens
}

const JSON_MAP_TOOL: &str = r#"{"type":"function","function":{"name":"f","parameters":{
    "type":"object","properties":{
        "summary":{"type":"string"},
        "details":{"type":"array","items":{"type":"object",
            "additionalProperties":{"type":"array","items":{"type":"string"}}}}
    },"required":["summary","details"],"additionalProperties":false}}}"#;

#[test]
fn nested_variable_maps_use_json_leaves_and_preserve_arbitrary_keys() {
    let constraints = auto(&[JSON_MAP_TOOL], false);
    let leaf = r#"{"component":["TypeError"],"item":["a","b"],"":["empty"],"space / key":["value"],"π":["café 🧭"],"marker":["before \u005d\u003c\u005dminimax\u005b\u003e\u005b after"],"\u005d\u003c\u005dminimax\u005b\u003e\u005b":["key"]}"#;
    let text = section(&[invoke(
        "f",
        &(element("summary", "bare") + &element("details", &element("item", leaf))),
    )]);
    let tokens = json_map_tokens(&text);
    let mut matcher = session(&constraints);
    drive(&mut matcher, &tokens);
    assert!(ends_turn(&mut matcher));
    let parsed = fold(&read(
        &shipped(),
        &constraints.seed,
        &json_map_pieces(&tokens),
    ));
    assert_eq!(parsed.calls.len(), 1);
    assert!(!parsed.calls[0].partial);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
        serde_json::json!({"summary":"bare", "details":[serde_json::from_str::<serde_json::Value>(leaf).unwrap()]})
    );
}

#[test]
fn json_map_pattern_properties_match_decoded_closing_brackets() {
    let parameters = serde_json::json!({
        "type": "object",
        "properties": {
            "m": {
                "type": "object",
                "properties": {},
                "patternProperties": {
                    "^x$": {"type": "string", "pattern": "^a]$"}
                }
            }
        },
        "required": ["m"],
        "additionalProperties": false
    });
    let tool = serde_json::json!({
        "type": "function",
        "function": {"name": "f", "parameters": parameters}
    })
    .to_string();
    let constraints = auto(&[tool.as_str()], false);
    assert!(constraints.dropped.is_empty(), "{:?}", constraints.dropped);

    let valid_leaf = r#"{"x":"a\u005d"}"#;
    let valid_tokens = json_map_tokens(&section(&[invoke("f", &element("m", valid_leaf))]));
    let mut matcher = session(&constraints);
    drive(&mut matcher, &valid_tokens);
    assert!(ends_turn(&mut matcher));

    let parsed = fold(&read(
        &shipped(),
        &constraints.seed,
        &json_map_pieces(&valid_tokens),
    ));
    assert_eq!(parsed.calls.len(), 1);
    assert!(!parsed.calls[0].partial);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
        serde_json::json!({"m":{"x":"a]"}})
    );

    let invalid_leaf = r#"{"x":"b\u005d"}"#;
    assert!(json_map_is_rejected(
        &constraints,
        &json_map_tokens(&section(&[invoke("f", &element("m", invalid_leaf))]))
    ));
}

#[test]
fn json_map_required_patterns_and_required_only_native_admission_controls() {
    fn admission(constraints: &Constraints) -> Result<(), GrammarAdmissionError> {
        let payload = constraints.payload.as_ref().expect("a grammar");
        let backend =
            Arc::new(XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend"));
        GrammarRuntime::new(backend).admit(payload).map(|_| ())
    }

    let pattern_parameters = serde_json::json!({
        "type": "object",
        "properties": {
            "m": {
                "type": "object",
                "properties": {},
                "required": ["k"],
                "patternProperties": {
                    "^x$": {"type": "string", "pattern": "^a]$"}
                }
            }
        },
        "required": ["m"],
        "additionalProperties": false
    });
    let pattern_tool = serde_json::json!({
        "type": "function",
        "function": {"name": "f", "parameters": pattern_parameters}
    })
    .to_string();
    let pattern_constraints = auto(&[pattern_tool.as_str()], false);
    assert!(pattern_constraints.dropped.is_empty());
    match admission(&pattern_constraints) {
        Err(GrammarAdmissionError::Reject(CompileRejectReason::Uncompilable(reason))) => {
            assert!(
                reason.contains("declared or required properties combined with patternProperties"),
                "unexpected native refusal: {reason}"
            );
            assert!(
                !reason.contains(".cc:"),
                "compiler log location kept: {reason}"
            );
        }
        other => panic!("expected a typed native refusal, got {other:?}"),
    }

    for additional_properties in [true, false] {
        let parameters = serde_json::json!({
            "type": "object",
            "properties": {
                "m": {
                    "type": "object",
                    "properties": {},
                    "required": ["k"],
                    "additionalProperties": additional_properties
                }
            },
            "required": ["m"],
            "additionalProperties": false
        });
        let tool = serde_json::json!({
            "type": "function",
            "function": {"name": "f", "parameters": parameters}
        })
        .to_string();
        let constraints = auto(&[tool.as_str()], false);
        assert!(constraints.dropped.is_empty());
        let result = admission(&constraints);
        if additional_properties {
            assert!(
                result.is_ok(),
                "required-only open object was refused: {result:?}"
            );
        } else {
            match result {
                Err(GrammarAdmissionError::Reject(CompileRejectReason::Uncompilable(reason))) => {
                    assert!(reason.contains("required key 'k' is absent from properties"));
                }
                other => panic!("expected required-only closed object refusal, got {other:?}"),
            }
        }
    }
}

#[test]
fn json_leaf_map_references_and_container_bounds_are_enforced() {
    let tool = r##"{"type":"function","function":{"name":"f","parameters":{
        "$defs":{"values":{"type":"array","items":{"type":"integer","minimum":2,"maximum":4},"minItems":1,"maxItems":2}},
        "type":"object","properties":{"m":{"type":"object","minProperties":1,"maxProperties":2,
            "additionalProperties":{"$ref":"#/$defs/values"}}},"required":["m"],"additionalProperties":false}}}"##;
    let constraints = auto(&[tool], false);
    for leaf in [r#"{"item":[2,4]}"#, r#"{"key with spaces":[3],"π":[2]}"#] {
        let tokens = json_map_tokens(&section(&[invoke("f", &element("m", leaf))]));
        let mut matcher = session(&constraints);
        drive(&mut matcher, &tokens);
        assert!(ends_turn(&mut matcher));
    }
    for leaf in [
        "{}",
        r#"{"x":[]}"#,
        r#"{"x":[1]}"#,
        r#"{"x":[5]}"#,
        r#"{"x":["3"]}"#,
        r#"{"x":[2,3,4]}"#,
        r#"{"x":[2],"y":[3],"z":[4]}"#,
    ] {
        assert!(
            json_map_is_rejected(
                &constraints,
                &json_map_tokens(&section(&[invoke("f", &element("m", leaf))]))
            ),
            "invalid JSON map was admitted: {leaf}"
        );
    }
}

#[test]
fn json_leaf_maps_reject_variable_xml_closing_tags() {
    let constraints = auto(&[JSON_MAP_TOOL], false);
    let mismatched =
        element("component", &element("item", "TypeError")).replace("</component>", "</item>");
    let text = section(&[invoke(
        "f",
        &(element("summary", "bare") + &element("details", &element("item", &mismatched))),
    )]);
    assert!(json_map_is_rejected(&constraints, &json_map_tokens(&text)));
}

#[test]
fn json_leaf_keys_and_strings_reject_the_raw_namespace_in_every_tokenization() {
    let constraints = auto(&[JSON_MAP_TOOL], false);
    let mut outcomes = Vec::new();
    for (case, leaf) in [
        ("value", format!(r#"{{"item":["before {NS_TEXT} after"]}}"#)),
        ("key", format!(r#"{{"before {NS_TEXT} after":["value"]}}"#)),
    ] {
        let text = section(&[invoke(
            "f",
            &(element("summary", "bare") + &element("details", &element("item", &leaf))),
        )]);
        let atomic = json_map_tokens(&text);
        let embedded_split = json_map_tokens_with_split_leaf(&text, &leaf);
        for (tokenization, tokens) in [("atomic", atomic), ("embedded-split", embedded_split)] {
            outcomes.push((
                case,
                tokenization,
                json_map_is_rejected(&constraints, &tokens),
            ));
        }
    }
    assert!(
        outcomes.iter().all(|(_, _, rejected)| *rejected),
        "raw namespace rejection outcomes: {outcomes:?}"
    );
}

#[test]
fn whole_frame_split_triggers_and_completes_a_parsed_call() {
    let constraints = auto(&[JSON_MAP_TOOL], false);
    let valid_leaf = r#"{"item":["value"]}"#;
    let valid_text = section(&[invoke(
        "f",
        &(element("summary", "bare") + &element("details", &element("item", valid_leaf))),
    )]);
    let valid_tokens = split_namespace_tokens(&json_map_tokens(&valid_text));
    let payload = constraints.payload.as_ref().expect("a grammar");
    assert!(
        payload.gate().trigger.is_empty(),
        "outer trigger is textual"
    );
    let GrammarPayload::Xgrammar { tag, .. } = payload;
    let grammar: serde_json::Value = serde_json::from_str(tag.as_json()).unwrap();
    fn find_text_trigger(value: &serde_json::Value) -> Option<&serde_json::Value> {
        match value {
            serde_json::Value::Object(object) => {
                if object.get("type").and_then(serde_json::Value::as_str) == Some("triggered_tags")
                {
                    Some(value)
                } else {
                    object.values().find_map(find_text_trigger)
                }
            }
            serde_json::Value::Array(values) => values.iter().find_map(find_text_trigger),
            _ => None,
        }
    }
    let envelope = find_text_trigger(&grammar["format"]).expect("a text-triggered envelope");
    assert_eq!(envelope["triggers"], serde_json::json!([NS_TEXT]));
    assert!(!valid_tokens.contains(&NS));

    let mut matcher = session(&constraints);
    drive(&mut matcher, &valid_tokens);
    assert!(ends_turn(&mut matcher));

    let parsed = fold(&read(
        &shipped(),
        &constraints.seed,
        &json_map_pieces(&valid_tokens),
    ));
    assert_eq!(parsed.calls.len(), 1);
    assert!(!parsed.calls[0].partial);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
        serde_json::json!({"summary":"bare", "details":[{"item":["value"]}]})
    );

    let raw_leaf = format!(r#"{{"item":["before {NS_TEXT} after"]}}"#);
    let raw_text = section(&[invoke(
        "f",
        &(element("summary", "bare") + &element("details", &element("item", &raw_leaf))),
    )]);
    assert!(json_map_is_rejected(
        &constraints,
        &split_namespace_tokens(&json_map_tokens(&raw_text))
    ));
}

#[test]
fn required_and_named_choices_cannot_complete_without_a_call() {
    for tool_choice in [ToolChoice::Required, ToolChoice::Named("f".to_owned())] {
        let constraints = plan(Turn {
            tool_choice,
            ..adaptive(&[JSON_MAP_TOOL])
        });
        let gate = constraints.payload.as_ref().expect("a grammar").gate();
        assert!(gate.trigger.is_empty());
        let mut matcher = session(&constraints);
        assert!(
            !ends_turn(&mut matcher),
            "required and named choices cannot complete without the required call"
        );
    }
}

#[test]
fn json_leaf_maps_recurse_without_an_xml_depth_limit() {
    let tool = r##"{"type":"function","function":{"name":"f","parameters":{
        "$defs":{"entry":{"anyOf":[{"type":"string"},{"type":"object","additionalProperties":{"$ref":"#/$defs/entry"}}]}},
        "type":"object","properties":{"m":{"type":"object","additionalProperties":{"$ref":"#/$defs/entry"}}},
        "required":["m"],"additionalProperties":false}}}"##;
    let constraints = auto(&[tool], false);
    for depth in [1, 4, 16] {
        let mut value = serde_json::json!("leaf");
        for _ in 0..depth {
            value = serde_json::json!({"item": value});
        }
        let text = section(&[invoke("f", &element("m", &value.to_string()))]);
        let tokens = json_map_tokens(&text);
        let mut matcher = session(&constraints);
        drive(&mut matcher, &tokens);
        assert!(ends_turn(&mut matcher));
        let parsed = fold(&read(
            &shipped(),
            &constraints.seed,
            &json_map_pieces(&tokens),
        ));
        assert_eq!(parsed.calls.len(), 1);
        assert!(!parsed.calls[0].partial);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
            serde_json::json!({"m":value})
        );
    }
}

#[test]
fn an_unconstrained_object_map_does_not_reuse_the_xml_object_cache() {
    let tool = r#"{"type":"function","function":{"name":"f","parameters":{
        "type":"object","properties":{"m":{"type":"object"}},"required":["m"],"additionalProperties":false}}}"#;
    let constraints = auto(&[tool], false);
    let leaf = r#"{"item":["quoted",{"space key":true}],"component":{"nested":[1,null]},"marker":["before \u005d\u003c\u005dminimax\u005b\u003e\u005b after"],"\u005dkey":["value"]}"#;
    let tokens = json_map_tokens(&section(&[invoke("f", &element("m", leaf))]));
    let mut matcher = session(&constraints);
    drive(&mut matcher, &tokens);
    assert!(ends_turn(&mut matcher));
    let parsed = fold(&read(
        &shipped(),
        &constraints.seed,
        &json_map_pieces(&tokens),
    ));
    assert_eq!(parsed.calls.len(), 1);
    assert!(!parsed.calls[0].partial);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
        serde_json::json!({"m":serde_json::from_str::<serde_json::Value>(leaf).unwrap()})
    );
}

#[test]
fn json_leaf_escaped_brackets_preserve_fixed_keys_literals_and_decoded_lengths() {
    let tool = r##"{"type":"function","function":{"name":"f","parameters":{
        "type":"object","properties":{"m":{"type":"object","additionalProperties":{
            "type":"object","properties":{
                "fixed]":{"type":"string","minLength":1,"maxLength":1},
                "const":{"const":"literal]"},
                "enum":{"enum":["enum]","other]"]},
                "nested":{"type":"array","items":{"type":"string","minLength":1,"maxLength":1}}
            },"required":["fixed]","const","enum","nested"],"additionalProperties":false
        }}},"required":["m"],"additionalProperties":false}}}"##;
    let constraints = auto(&[tool], false);
    let leaf = r#"{"entry":{"fixed\u005d":"\u005d","const":"literal\u005d","enum":"enum\u005d","nested":["\u005d"]}}"#;
    let text = section(&[invoke("f", &element("m", leaf))]);
    let tokens = json_map_tokens(&text);
    let mut matcher = session(&constraints);
    drive(&mut matcher, &tokens);
    assert!(ends_turn(&mut matcher));
    let parsed = fold(&read(
        &shipped(),
        &constraints.seed,
        &json_map_pieces(&tokens),
    ));
    assert_eq!(parsed.calls.len(), 1);
    assert!(!parsed.calls[0].partial);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
        serde_json::json!({"m":{"entry":{"fixed]":"]","const":"literal]","enum":"enum]","nested":["]"]}}})
    );

    let raw_key = leaf.replace(r#"fixed\u005d"#, "fixed]");
    assert!(json_map_is_rejected(
        &constraints,
        &json_map_tokens(&section(&[invoke("f", &element("m", &raw_key))]))
    ));
    let overlong = leaf.replace(r#""\u005d""#, r#""\u005dX""#);
    assert!(json_map_is_rejected(
        &constraints,
        &json_map_tokens(&section(&[invoke("f", &element("m", &overlong))]))
    ));
}

#[test]
fn json_leaf_regex_escapes_decoded_closing_brackets_only_in_the_json_map() {
    let cases = [
        (r"^]$", r#""\u005d""#, r#""x""#),
        (r"^[\]]$", r#""\u005d""#, r#""x""#),
        (r"^[\x5d-\x5f]$", r#""\u005d""#, r#""x""#),
        (r"^[^a]{2}$", r#""\u005d\u005d""#, r#""aa""#),
        (r"^.{2}$", r#""\u005d\u005d""#, r#""\u005d""#),
        (r"^[\]]{2}$", r#""\u005d\u005d""#, r#""\u005d""#),
    ];
    for (pattern, encoded_value, invalid_encoded_value) in cases {
        let parameters = serde_json::json!({
            "type":"object",
            "properties":{"m":{"type":"object","additionalProperties":{
                "type":"string","pattern":pattern
            }}},
            "required":["m"],"additionalProperties":false
        });
        let tool =
            serde_json::json!({"type":"function","function":{"name":"f","parameters":parameters}})
                .to_string();
        let constraints = auto(&[tool.as_str()], false);
        assert!(
            constraints.dropped.is_empty(),
            "JSON-map pattern was reported as unenforceable: {pattern}: {:?}",
            constraints.dropped
        );
        let leaf = format!(r#"{{"item":{encoded_value}}}"#);
        let text = section(&[invoke("f", &element("m", &leaf))]);
        let tokens = json_map_tokens(&text);
        let mut matcher = session(&constraints);
        drive(&mut matcher, &tokens);
        assert!(
            ends_turn(&mut matcher),
            "encoded bracket rejected for {pattern}"
        );
        let parsed = fold(&read(
            &shipped(),
            &constraints.seed,
            &json_map_pieces(&tokens),
        ));
        assert_eq!(parsed.calls.len(), 1);
        assert!(!parsed.calls[0].partial);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
            serde_json::json!({"m":{"item":serde_json::from_str::<serde_json::Value>(encoded_value).unwrap()}})
        );

        let raw_leaf = leaf.replace(r"\u005d", "]");
        assert!(
            json_map_is_rejected(
                &constraints,
                &json_map_tokens(&section(&[invoke("f", &element("m", &raw_leaf))]))
            ),
            "raw bracket admitted for {pattern}"
        );
        let invalid_leaf = format!(r#"{{"item":{invalid_encoded_value}}}"#);
        assert!(
            json_map_is_rejected(
                &constraints,
                &json_map_tokens(&section(&[invoke("f", &element("m", &invalid_leaf))]))
            ),
            "out-of-language decoded value admitted for {pattern}"
        );
    }

    let pattern_key_parameters = serde_json::json!({
        "type":"object",
        "properties":{"m":{"type":"object","patternProperties":{
            r"^[\x5d]$":{"type":"string","pattern":r"^[\]]$"}
        },"additionalProperties":false}},
        "required":["m"],"additionalProperties":false
    });
    let pattern_key_tool = serde_json::json!({"type":"function","function":{"name":"f","parameters":pattern_key_parameters}}).to_string();
    let pattern_key_constraints = auto(&[pattern_key_tool.as_str()], false);
    assert!(pattern_key_constraints.dropped.is_empty());
    let leaf = r#"{"\u005d":"\u005d"}"#;
    let text = section(&[invoke("f", &element("m", leaf))]);
    let mut matcher = session(&pattern_key_constraints);
    drive(&mut matcher, &json_map_tokens(&text));
    assert!(
        ends_turn(&mut matcher),
        "escaped patternProperties key/value rejected"
    );
    let raw_leaf = leaf.replace(r"\u005d", "]");
    assert!(json_map_is_rejected(
        &pattern_key_constraints,
        &json_map_tokens(&section(&[invoke("f", &element("m", &raw_leaf))]))
    ));
    assert!(json_map_is_rejected(
        &pattern_key_constraints,
        &json_map_tokens(&section(&[invoke("f", &element("m", r#"{"x":"\u005d"}"#))]))
    ));
    assert!(json_map_is_rejected(
        &pattern_key_constraints,
        &json_map_tokens(&section(&[invoke("f", &element("m", r#"{"\u005d":"x"}"#))]))
    ));

    let property_names_parameters = serde_json::json!({
        "type":"object",
        "properties":{"m":{"type":"object","propertyNames":{"pattern":r"^[\]]$"},
            "additionalProperties":true}},
        "required":["m"],"additionalProperties":false
    });
    let property_names_tool = serde_json::json!({"type":"function","function":{"name":"f","parameters":property_names_parameters}}).to_string();
    let property_names_constraints = auto(&[property_names_tool.as_str()], false);
    assert!(property_names_constraints.dropped.is_empty());
    let leaf = r#"{"\u005d":true}"#;
    let text = section(&[invoke("f", &element("m", leaf))]);
    let mut matcher = session(&property_names_constraints);
    drive(&mut matcher, &json_map_tokens(&text));
    assert!(
        ends_turn(&mut matcher),
        "escaped propertyNames key rejected"
    );
    let raw_leaf = leaf.replace(r"\u005d", "]");
    assert!(json_map_is_rejected(
        &property_names_constraints,
        &json_map_tokens(&section(&[invoke("f", &element("m", &raw_leaf))]))
    ));
    assert!(json_map_is_rejected(
        &property_names_constraints,
        &json_map_tokens(&section(&[invoke("f", &element("m", r#"{"x":true}"#))]))
    ));

    let format_parameters = serde_json::json!({
        "type":"object",
        "properties":{"m":{"type":"object","additionalProperties":{"type":"string","format":"uri-reference"}}},
        "required":["m"],"additionalProperties":false
    });
    let format_tool = serde_json::json!({"type":"function","function":{"name":"f","parameters":format_parameters}}).to_string();
    let format_constraints = auto(&[format_tool.as_str()], false);
    assert!(format_constraints.dropped.is_empty());
    let leaf = r#"{"item":"http://[::1\u005d/"}"#;
    let text = section(&[invoke("f", &element("m", leaf))]);
    let mut matcher = session(&format_constraints);
    drive(&mut matcher, &json_map_tokens(&text));
    assert!(
        ends_turn(&mut matcher),
        "encoded bracket in a format string rejected"
    );
    let raw_leaf = leaf.replace(r"\u005d", "]");
    assert!(json_map_is_rejected(
        &format_constraints,
        &json_map_tokens(&section(&[invoke("f", &element("m", &raw_leaf))]))
    ));
    let invalid_uri_leaf = r#"{"item":"http://[:::]\u005d/"}"#;
    assert!(json_map_is_rejected(
        &format_constraints,
        &json_map_tokens(&section(&[invoke("f", &element("m", invalid_uri_leaf))]))
    ));

    // The generic JSON-schema path has no forced-escape alphabet, so raw JSON
    // remains an accepted spelling there.
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    let mut generic = backend
        .compile_json_schema(r#"{"type":"string","pattern":"^]$"}"#)
        .expect("generic JSON schema compiles");
    for token in [byte(b'"'), byte(b']'), byte(b'"')] {
        assert!(
            generic
                .accept_token(token)
                .expect("generic matcher decides")
                .is_advanced(),
            "generic JSON regex unexpectedly rejected raw ]"
        );
    }

    let mut generic_uri = backend
        .compile_json_schema(r#"{"type":"string","format":"uri-reference"}"#)
        .expect("generic uri-reference schema compiles");
    for token in tokens_of(r#""http://[::1]/""#) {
        assert!(
            generic_uri
                .accept_token(token)
                .expect("generic uri-reference matcher decides")
                .is_advanced(),
            "generic JSON format rejected a valid IPv6 URI reference"
        );
    }
    let mut invalid_generic_uri = backend
        .compile_json_schema(r#"{"type":"string","format":"uri-reference"}"#)
        .expect("generic uri-reference schema compiles");
    let mut rejected = false;
    for token in tokens_of(r#""http://[:::]/""#) {
        if !invalid_generic_uri
            .accept_token(token)
            .expect("generic uri-reference matcher decides")
            .is_advanced()
        {
            rejected = true;
            break;
        }
    }
    assert!(
        rejected,
        "generic JSON format accepted malformed IPv6 authority"
    );
}

#[test]
fn json_leaf_length_bounds_count_decoded_escapes_and_unicode_scalars() {
    let constraints_for = |minimum, maximum| {
        let parameters = serde_json::json!({
            "type":"object",
            "properties":{"m":{"type":"object","additionalProperties":{
                "type":"string","minLength":minimum,"maxLength":maximum
            }}},
            "required":["m"],"additionalProperties":false
        });
        let tool = serde_json::json!({
            "type":"function","function":{"name":"f","parameters":parameters}
        })
        .to_string();
        auto(&[tool.as_str()], false)
    };

    let max_two = constraints_for(0, 2);
    assert!(max_two.dropped.is_empty());
    for value in [r#""XY""#, r#""\u005dX""#, r#""\u005d\n""#] {
        let text = section(&[invoke(
            "f",
            &element("m", &format!(r#"{{"item":{value}}}"#)),
        )]);
        let mut matcher = session(&max_two);
        drive(&mut matcher, &json_map_tokens(&text));
        assert!(
            ends_turn(&mut matcher),
            "two decoded characters rejected: {value}"
        );
    }
    let three = r#"{"item":"\u005d\nX"}"#;
    assert!(json_map_is_rejected(
        &max_two,
        &json_map_tokens(&section(&[invoke("f", &element("m", three))]))
    ));

    let max_one = constraints_for(0, 1);
    for value in [r#""😀""#, r#""\uD83D\uDE00""#] {
        let text = section(&[invoke(
            "f",
            &element("m", &format!(r#"{{"item":{value}}}"#)),
        )]);
        let mut matcher = session(&max_one);
        drive(&mut matcher, &json_map_tokens(&text));
        assert!(
            ends_turn(&mut matcher),
            "one decoded scalar rejected: {value}"
        );
    }
    let two_scalars = r#"{"item":"\uD83D\uDE00x"}"#;
    assert!(json_map_is_rejected(
        &max_one,
        &json_map_tokens(&section(&[invoke("f", &element("m", two_scalars))]))
    ));

    let min_two = constraints_for(2, 2);
    for value in [r#""\u005dX""#, r#""\uD83D\uDE00x""#] {
        let text = section(&[invoke(
            "f",
            &element("m", &format!(r#"{{"item":{value}}}"#)),
        )]);
        let mut matcher = session(&min_two);
        drive(&mut matcher, &json_map_tokens(&text));
        assert!(
            ends_turn(&mut matcher),
            "two decoded scalars rejected: {value}"
        );
    }
    let one_astral_scalar = r#"{"item":"\uD83D\uDE00"}"#;
    assert!(json_map_is_rejected(
        &min_two,
        &json_map_tokens(&section(&[invoke("f", &element("m", one_astral_scalar))]))
    ));
}

fn numeric_tool(name: &str, constraint: &str) -> String {
    format!(
        r#"{{"type":"function","function":{{"name":"{name}","parameters":{{"type":"object","properties":{{"n":{constraint}}},"required":["n"],"additionalProperties":false}}}}}}"#
    )
}

#[test]
fn numeric_literals_use_shortest_round_trip_decimals() {
    for literal in ["0.1", "9223372036854775807", "9007199254740993"] {
        let tool = numeric_tool("f", &format!(r#"{{"const":{literal}}}"#));
        let constraints = auto(&[&tool], false);
        let text = section(&[invoke("f", &element("n", literal))]);
        assert!(json_map_matcher_accepts(&constraints, &text), "{literal}");
        let parsed = fold(&read(
            &shipped(),
            &constraints.seed,
            &json_map_pieces(&json_map_tokens(&text)),
        ));
        assert_eq!(parsed.calls.len(), 1);
        assert!(!parsed.calls[0].partial);
        assert_eq!(parsed.calls[0].arguments, format!(r#"{{"n":{literal}}}"#));
        let invalid = if literal == "0.1" {
            "0.10000000000000001"
        } else {
            "42"
        };
        assert!(!json_map_matcher_accepts(
            &constraints,
            &section(&[invoke("f", &element("n", invalid))])
        ));
    }
    let tool = numeric_tool("f", r#"{"enum":[0.1,0.2,0.3]}"#);
    let constraints = auto(&[&tool], false);
    for literal in ["0.1", "0.2", "0.3"] {
        assert!(json_map_matcher_accepts(
            &constraints,
            &section(&[invoke("f", &element("n", literal))])
        ));
    }
    for literal in [
        "0.4",
        "0.10000000000000001",
        "0.20000000000000001",
        "0.29999999999999999",
    ] {
        assert!(!json_map_matcher_accepts(
            &constraints,
            &section(&[invoke("f", &element("n", literal))])
        ));
    }
}

#[test]
fn numeric_const_values_have_distinct_cache_keys() {
    let first = numeric_tool("first", r#"{"const":0.1}"#);
    let second = numeric_tool("second", r#"{"const":0.2}"#);
    let constraints = auto(&[&first, &second], true);
    let text = section(&[
        invoke("first", &element("n", "0.1")),
        invoke("second", &element("n", "0.2")),
    ]);
    assert!(json_map_matcher_accepts(&constraints, &text));
    for (name, invalid) in [("first", "0.2"), ("second", "0.1")] {
        assert!(!json_map_matcher_accepts(
            &constraints,
            &section(&[invoke(name, &element("n", invalid))])
        ));
    }
}

#[test]
fn numeric_literals_in_json_leaves_use_the_shared_renderer() {
    for constraint in [r#"{"const":0.1}"#, r#"{"enum":[0.1,0.2,0.3]}"#] {
        let value: serde_json::Value = serde_json::from_str(constraint).unwrap();
        let tool = serde_json::json!({"type":"function","function":{"name":"f","parameters":{
            "type":"object","properties":{"m":{"type":"object","additionalProperties":value}},
            "required":["m"],"additionalProperties":false
        }}})
        .to_string();
        let constraints = auto(&[&tool], false);
        for literal in if constraint.contains("enum") {
            vec!["0.1", "0.2", "0.3"]
        } else {
            vec!["0.1"]
        } {
            let leaf = format!(r#"{{"k":{literal}}}"#);
            let text = section(&[invoke("f", &element("m", &leaf))]);
            assert!(json_map_matcher_accepts(&constraints, &text));
        }
        for literal in ["0.10000000000000001", "0.4"] {
            let leaf = format!(r#"{{"k":{literal}}}"#);
            assert!(!json_map_matcher_accepts(
                &constraints,
                &section(&[invoke("f", &element("m", &leaf))])
            ));
        }
    }
}

fn object_tool(parameter: serde_json::Value) -> String {
    serde_json::json!({"type":"function","function":{"name":"f","parameters":{
        "type":"object","properties":{"m":parameter},"required":["m"]
    }}})
    .to_string()
}

fn assert_m3_reconstruction(constraints: &Constraints, text: &str, expected: serde_json::Value) {
    assert!(json_map_matcher_accepts(constraints, text), "{text}");
    let parsed = fold(&read(
        &shipped(),
        &constraints.seed,
        &json_map_pieces(&json_map_tokens(text)),
    ));
    assert_eq!(parsed.calls.len(), 1);
    assert!(!parsed.calls[0].partial, "{text}");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
        expected
    );
}

#[test]
fn xml_pairing_declared_objects_never_admit_unpaired_extras() {
    for additional in [
        None,
        Some(serde_json::json!(true)),
        Some(serde_json::json!(false)),
    ] {
        let mut schema = serde_json::json!({"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]});
        if let Some(additional) = additional {
            schema["additionalProperties"] = additional;
        }
        let tool = object_tool(schema);
        let constraints = auto(&[&tool], false);
        let body = element("m", &element("n", "42"));
        assert_m3_reconstruction(
            &constraints,
            &section(&[invoke("f", &body)]),
            serde_json::json!({"m":{"n":42}}),
        );
        let malformed = element(
            "m",
            &(element("n", "42") + &format!("{NS_TEXT}<foo>true{NS_TEXT}</bar>")),
        );
        assert!(json_map_is_rejected(
            &constraints,
            &json_map_tokens(&section(&[invoke("f", &malformed)]))
        ));
    }
}

#[test]
fn xml_pairing_required_extras_use_a_typed_json_leaf() {
    for field in ["additionalProperties", "unevaluatedProperties"] {
        for allowance in [
            serde_json::json!(true),
            serde_json::json!({"type":"boolean"}),
        ] {
            let mut schema = serde_json::json!({"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"minProperties":2});
            schema[field] = allowance;
            let tool = object_tool(schema);
            let constraints = auto(&[&tool], false);
            assert_m3_reconstruction(
                &constraints,
                &section(&[invoke("f", &element("m", r#"{"n":42,"foo":true}"#))]),
                serde_json::json!({"m":{"n":42,"foo":true}}),
            );
            let malformed = element(
                "m",
                &(element("n", "42") + &format!("{NS_TEXT}<foo>true{NS_TEXT}</bar>")),
            );
            assert!(json_map_is_rejected(
                &constraints,
                &json_map_tokens(&section(&[invoke("f", &malformed)]))
            ));
        }
    }
    let tool = object_tool(
        serde_json::json!({"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"minProperties":2}),
    );
    let constraints = auto(&[&tool], false);
    assert_m3_reconstruction(
        &constraints,
        &section(&[invoke("f", &element("m", r#"{"n":42,"foo":true}"#))]),
        serde_json::json!({"m":{"n":42,"foo":true}}),
    );
}

#[test]
fn xml_pairing_untyped_values_do_not_admit_variable_member_tags() {
    for schema in [serde_json::json!({}), serde_json::json!({"type":"array"})] {
        let tool = object_tool(schema.clone());
        let constraints = auto(&[&tool], false);
        let malformed = if schema.get("type").is_some() {
            element(
                "m",
                &element("item", &format!("{NS_TEXT}<foo>42{NS_TEXT}</bar>")),
            )
        } else {
            element("m", &format!("{NS_TEXT}<foo>42{NS_TEXT}</bar>"))
        };
        assert!(json_map_is_rejected(
            &constraints,
            &json_map_tokens(&section(&[invoke("f", &malformed)]))
        ));
        let (body, expected) = if schema.get("type").is_some() {
            (
                element("m", &element("item", "42")),
                serde_json::json!({"m":[42]}),
            )
        } else {
            (element("m", "42"), serde_json::json!({"m":42}))
        };
        assert_m3_reconstruction(&constraints, &section(&[invoke("f", &body)]), expected);
    }
}

/// M3 with its namespace spelled `namespace`.
fn with_namespace(namespace: &str) -> FormatSpec {
    let mut document: serde_json::Value = serde_json::from_str(MINIMAX_M3).unwrap();
    document["call"]["name_layout"]["ns"]["text"] = serde_json::json!(namespace);
    spec_from_json(&document.to_string()).expect("M3 with another namespace")
}

/// A forced call to `f` whose member `m` takes `schema`, under M3 with its
/// namespace spelled `namespace`.
struct OtherNamespace {
    spec: FormatSpec,
    constraints: Constraints,
    vocab: VocabInfo,
}

impl OtherNamespace {
    fn new(namespace: &str, schema: serde_json::Value) -> Self {
        let spec = with_namespace(namespace);
        let constraints = Turn {
            parallel: false,
            ..adaptive(&[&object_tool(schema)])
        }
        .plan(&spec);
        Self {
            spec,
            constraints,
            vocab: vocab_with(namespace),
        }
    }

    /// The call with `leaf` as `m`, the namespace as its one token.
    fn tokens(leaf: &str) -> Vec<TokenId> {
        let text = section(&[invoke("f", &element("m", leaf))]);
        let mut tokens = Vec::new();
        for (index, part) in text.split(NS_TEXT).enumerate() {
            if index != 0 {
                tokens.push(NS);
            }
            tokens.extend(json_map_tokens(part));
        }
        tokens
    }

    fn accepts(&self, leaf: &str) -> bool {
        let mut matcher = session_with(&self.vocab, &self.constraints);
        for token in Self::tokens(leaf) {
            if !allows(&mut matcher, token) || matcher.try_consume_tokens(&[token]) != 1 {
                return false;
            }
        }
        ends_turn(&mut matcher)
    }

    /// The `m` the parser reads back from the call with `leaf` as `m`.
    fn reads(&self, leaf: &str) -> serde_json::Value {
        let parsed = fold(&read(
            &self.spec,
            &self.constraints.seed,
            &json_map_pieces(&Self::tokens(leaf)),
        ));
        assert_eq!(parsed.calls.len(), 1);
        assert!(!parsed.calls[0].partial);
        serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap()["m"].take()
    }
}

/// A JSON leaf escapes the first codepoint of the namespace it is closed by,
/// whatever that is, and keeps every other character raw.
#[test]
fn json_leaves_escape_the_namespace_that_closes_them() {
    let call = OtherNamespace::new(
        "|<|minimax|>|",
        serde_json::json!({"type":"object", "additionalProperties":{"type":"string"}}),
    );
    for raw in [r#"{"k":"a|b"}"#, r#"{"a|b":"v"}"#] {
        assert!(!call.accepts(raw), "{raw}");
    }
    for (leaf, expected) in [
        (r#"{"k":"a]b"}"#, serde_json::json!({"k":"a]b"})),
        (r#"{"k":"a\u007cb"}"#, serde_json::json!({"k":"a|b"})),
        (r#"{"a\u007cb":"v"}"#, serde_json::json!({"a|b":"v"})),
    ] {
        assert!(call.accepts(leaf), "{leaf}");
        assert_eq!(call.reads(leaf), expected);
    }
}

/// A namespace that opens past the BMP is escaped as a surrogate pair, the
/// only `\u` spelling JSON has for it, wherever a regex admits it.
#[test]
fn an_astral_namespace_is_escaped_as_a_surrogate_pair() {
    let call = OtherNamespace::new(
        "😀<minimax>",
        serde_json::json!({"type":"object", "properties":{
            "exact":{"type":"string","pattern":"^😀$"},
            "other":{"type":"string","pattern":"^[^a]$"},
            "any":{"type":"string","pattern":"^.$"}
        }, "additionalProperties":{"type":"string"}}),
    );
    for field in ["exact", "other", "any"] {
        let pair = format!(r#"{{"{field}":"\ud83d\ude00"}}"#);
        assert!(call.accepts(&pair), "{pair}");
        assert_eq!(call.reads(&pair), serde_json::json!({field: "😀"}));
        for wrong in [r#"\u1f600"#, "😀"] {
            let leaf = format!(r#"{{"{field}":"{wrong}"}}"#);
            assert!(!call.accepts(&leaf), "{leaf}");
        }
    }
}

/// A namespace that JSON's own syntax could spell leaves a leaf no end, so the
/// compiler refuses the grammar rather than build one.
#[test]
fn a_namespace_json_syntax_can_spell_refuses_json_leaves() {
    let namespace = "]]<minimax>";
    let tool = object_tool(serde_json::json!({"type":"object",
        "additionalProperties":{"type":"string"}}));
    let constraints = Turn {
        parallel: false,
        ..adaptive(&[&tool])
    }
    .plan(&with_namespace(namespace));
    let backend = XgrammarBackend::try_new(&vocab_with(namespace)).unwrap();
    match GrammarRuntime::new(Arc::new(backend)).admit(constraints.payload.as_ref().unwrap()) {
        Err(GrammarAdmissionError::Reject(CompileRejectReason::Uncompilable(reason))) => {
            assert!(reason.contains("JSON leaf"), "unexpected refusal: {reason}");
        }
        other => panic!("expected a typed refusal, got {:?}", other.map(|_| ())),
    }
}

/// Every object shape the planner can meet below a call, built as the compiler
/// builds it: a JSON leaf exactly when its keys are variable, else member tags.
#[test]
fn json_leaf_decisions_reach_the_compiler_for_every_object_shape() {
    let mut shapes = Vec::new();
    for kind in [
        None,
        Some(serde_json::json!("object")),
        Some(serde_json::json!(["object", "null"])),
    ] {
        for properties in [
            None,
            Some(serde_json::json!({})),
            Some(serde_json::json!({"n":{"type":"integer"}})),
        ] {
            let keyed: [(&str, Option<serde_json::Value>); 9] = [
                ("additionalProperties", None),
                ("additionalProperties", Some(serde_json::json!(true))),
                ("additionalProperties", Some(serde_json::json!(false))),
                (
                    "additionalProperties",
                    Some(serde_json::json!({"type":"integer"})),
                ),
                ("unevaluatedProperties", Some(serde_json::json!(true))),
                ("unevaluatedProperties", Some(serde_json::json!(false))),
                (
                    "unevaluatedProperties",
                    Some(serde_json::json!({"type":"integer"})),
                ),
                (
                    "patternProperties",
                    Some(serde_json::json!({"^x":{"type":"integer"}})),
                ),
                (
                    "propertyNames",
                    Some(serde_json::json!({"pattern":"^[a-z]+$"})),
                ),
            ];
            for (field, value) in keyed {
                let mut shape = serde_json::json!({});
                if let Some(kind) = &kind {
                    shape["type"] = kind.clone();
                }
                if let Some(properties) = &properties {
                    shape["properties"] = properties.clone();
                }
                if let Some(value) = value {
                    shape[field] = value;
                }
                shapes.push(shape);
            }
        }
    }
    for shape in shapes {
        let object = shape.as_object().unwrap();
        if !object.contains_key("type") && object.is_empty() {
            // An empty schema is any value, which the compiler spells as text.
            continue;
        }
        let closed = |field: &str| object.get(field) == Some(&serde_json::json!(false));
        let schema = |field: &str| object.get(field).is_some_and(serde_json::Value::is_object);
        let declared = object
            .get("properties")
            .is_some_and(|properties| properties != &serde_json::json!({}));
        // A call that is not strict admits extras wherever additionalProperties is
        // absent, as the compiler parses it, even beside unevaluatedProperties false.
        let extras_allowed = !closed("additionalProperties");
        let leaf = schema("additionalProperties")
            || (!object.contains_key("additionalProperties") && schema("unevaluatedProperties"))
            || object.contains_key("patternProperties")
            || object.contains_key("propertyNames")
            || (!declared && extras_allowed);
        let constraints = auto(&[&object_tool(shape.clone())], false);
        if declared
            && (object.contains_key("patternProperties") || object.contains_key("propertyNames"))
        {
            let backend = XgrammarBackend::try_new(&vocab()).unwrap();
            assert!(
                GrammarRuntime::new(Arc::new(backend))
                    .admit(constraints.payload.as_ref().unwrap())
                    .is_err(),
                "{shape} constrains undeclared names beside declared ones, which the compiler refuses"
            );
            continue;
        }
        let call = |value: &str| section(&[invoke("f", &element("m", value))]);
        assert_eq!(
            json_map_matcher_accepts(&constraints, &call("{}")),
            leaf,
            "{shape} as a JSON leaf"
        );
        assert_eq!(
            json_map_matcher_accepts(&constraints, &call("")),
            !leaf,
            "{shape} as member tags"
        );
    }
    // A merged allOf keeps the outer schema's marker, and an untyped outer schema
    // with no object keyword of its own is not one the compiler builds as a leaf.
    let shape =
        serde_json::json!({"allOf":[{"type":"object","properties":{"n":{"type":"integer"}}}]});
    let constraints = auto(&[&object_tool(shape)], false);
    let call = |value: &str| section(&[invoke("f", &element("m", value))]);
    assert!(!json_map_matcher_accepts(&constraints, &call(r#"{"n":1}"#)));
    assert!(json_map_matcher_accepts(
        &constraints,
        &call(&element("n", "1"))
    ));
}

/// A composed object is a JSON leaf exactly when the object the compiler
/// builds from it, an `allOf` merged or a union branch folded with its base,
/// has variable keys.
#[test]
fn composed_objects_are_json_leaves_by_the_object_they_compose() {
    let call = |value: &str| section(&[invoke("f", &element("m", value))]);
    for variable in [
        serde_json::json!({"allOf":[{"type":"object",
            "additionalProperties":{"type":"integer"},"minProperties":1}]}),
        serde_json::json!({"type":"object","additionalProperties":{"type":"integer"},
            "minProperties":1,"anyOf":[{"description":"a"},{"description":"b"}]}),
        serde_json::json!({"anyOf":[{"type":"boolean"},{"allOf":[{"type":"object"},
            {"additionalProperties":{"type":"integer"},"minProperties":1}]}]}),
    ] {
        let constraints = auto(&[&object_tool(variable.clone())], false);
        assert_m3_reconstruction(
            &constraints,
            &call(r#"{"x":1}"#),
            serde_json::json!({"m":{"x":1}}),
        );
        assert!(
            json_map_is_rejected(&constraints, &json_map_tokens(&call(r#"{"x":"a"}"#))),
            "{variable}"
        );
    }
    for declared in [
        serde_json::json!({"allOf":[{"type":"object","properties":{"n":{"type":"integer"}}},
            {"required":["n"]}]}),
        serde_json::json!({"type":"object","properties":{"n":{"type":"integer"},
            "o":{"type":"integer"}},"anyOf":[{"required":["n"]},{"required":["o"]}]}),
    ] {
        let constraints = auto(&[&object_tool(declared.clone())], false);
        assert_m3_reconstruction(
            &constraints,
            &call(&element("n", "1")),
            serde_json::json!({"m":{"n":1}}),
        );
        assert!(
            !json_map_matcher_accepts(&constraints, &call(r#"{"n":1}"#)),
            "{declared}"
        );
    }
}

/// A `false` property forbids its key, so it is not a key the object can
/// pair in XML toward its `minProperties`.
#[test]
fn forbidden_properties_do_not_count_as_declared_keys() {
    let call = |value: &str| section(&[invoke("f", &element("m", value))]);
    let shapes = [
        serde_json::json!({"type":"object","properties":{"n":{"type":"integer"},"gone":false},
            "minProperties":2}),
        serde_json::json!({"type":"object","properties":{"gone":false}}),
    ];
    for shape in shapes {
        let constraints = auto(&[&object_tool(shape.clone())], false);
        assert_m3_reconstruction(
            &constraints,
            &call(r#"{"n":1,"x":2}"#),
            serde_json::json!({"m":{"n":1,"x":2}}),
        );
        assert!(
            json_map_is_rejected(&constraints, &json_map_tokens(&call(r#"{"gone":1,"n":1}"#))),
            "{shape}"
        );
    }
}

/// The compiler merges `allOf` nested to any depth the planner accepts, and
/// bounds only `$ref` members, so the leaf is decided on the object the
/// innermost layer declares.
#[test]
fn an_all_of_is_merged_through_every_nested_layer() {
    let call = |value: &str| section(&[invoke("f", &element("m", value))]);
    let mut nested = serde_json::json!({"type":"object",
        "additionalProperties":{"type":"integer"},"minProperties":1});
    for _ in 0..40 {
        nested = serde_json::json!({"allOf":[nested]});
    }
    let constraints = auto(&[&object_tool(nested)], false);
    assert_m3_reconstruction(
        &constraints,
        &call(r#"{"x":1}"#),
        serde_json::json!({"m":{"x":1}}),
    );
    assert!(json_map_is_rejected(
        &constraints,
        &json_map_tokens(&call(r#"{"x":"a"}"#))
    ));
}

/// A property one `allOf` member forbids stays forbidden whatever another
/// declares for it, as the compiler merges them, so it is no key toward
/// `minProperties`.
#[test]
fn a_property_one_member_forbids_stays_forbidden() {
    let call = |value: &str| section(&[invoke("f", &element("m", value))]);
    let forbidden = serde_json::json!({"type":"object","properties":{"gone":false}});
    let declared = serde_json::json!({"properties":{"gone":{"type":"integer"}}});
    for members in [[forbidden.clone(), declared.clone()], [declared, forbidden]] {
        let shape = serde_json::json!({"allOf":members,"minProperties":1});
        let constraints = auto(&[&object_tool(shape.clone())], false);
        assert_m3_reconstruction(
            &constraints,
            &call(r#"{"x":1}"#),
            serde_json::json!({"m":{"x":1}}),
        );
        assert!(
            json_map_is_rejected(&constraints, &json_map_tokens(&call(r#"{"gone":1}"#))),
            "{shape}"
        );
    }
}

/// A property two `allOf` members declare differently is built as the
/// conjunction of its declarations, so it is a JSON leaf exactly when that
/// conjunction has variable keys, at any depth.
#[test]
fn a_property_two_members_declare_is_decided_on_their_conjunction() {
    let call = |value: &str| section(&[invoke("f", &element("m", value))]);
    let conjoined = |declarations: &[serde_json::Value]| {
        let members: Vec<serde_json::Value> = declarations
            .iter()
            .map(|declaration| serde_json::json!({"properties":{"c":declaration}}))
            .collect();
        object_tool(serde_json::json!({"type":"object","allOf":members,"required":["c"]}))
    };
    let declares_x = serde_json::json!({"type":"object","properties":{"x":{"type":"integer"}}});
    let needs_two = serde_json::json!({"minProperties":2});
    for declarations in [
        vec![declares_x.clone(), needs_two.clone()],
        vec![
            serde_json::json!({"type":"object"}),
            serde_json::json!({"properties":{"x":{"type":"integer"}}}),
            needs_two.clone(),
        ],
    ] {
        let constraints = auto(&[&conjoined(&declarations)], false);
        assert_m3_reconstruction(
            &constraints,
            &call(&element("c", r#"{"x":1,"z":2}"#)),
            serde_json::json!({"m":{"c":{"x":1,"z":2}}}),
        );
        assert!(
            json_map_is_rejected(
                &constraints,
                &json_map_tokens(&call(&element("c", r#"{"x":"a","z":2}"#)))
            ),
            "{declarations:?}"
        );
    }

    let grandchild = |declaration: serde_json::Value| serde_json::json!({"type":"object","properties":{"g":declaration}});
    let constraints = auto(
        &[&conjoined(&[
            grandchild(declares_x.clone()),
            grandchild(needs_two),
        ])],
        false,
    );
    assert_m3_reconstruction(
        &constraints,
        &call(&element("c", &element("g", r#"{"x":1,"z":2}"#))),
        serde_json::json!({"m":{"c":{"g":{"x":1,"z":2}}}}),
    );

    // An open object alone takes variable keys, but conjoined with one that
    // declares `x` and requires nothing more, its keys are tags.
    let constraints = auto(
        &[&conjoined(&[
            serde_json::json!({"type":"object"}),
            declares_x,
        ])],
        false,
    );
    assert_m3_reconstruction(
        &constraints,
        &call(&element("c", &element("x", "1"))),
        serde_json::json!({"m":{"c":{"x":1}}}),
    );
    assert!(!json_map_matcher_accepts(
        &constraints,
        &call(&element("c", r#"{"x":1}"#))
    ));
}

/// A reference is built once per depth class: as the call's XML root, and
/// below it, where a variable-key target is a JSON leaf, so a recursive root
/// keeps its nested extras.
#[test]
fn a_recursive_root_reference_is_a_json_leaf_below_the_root() {
    let node = serde_json::json!({"type":"object","properties":{
        "name":{"type":"string"},"child":{"$ref":"#/$defs/node"}},
        "additionalProperties":{"type":"integer"}});
    let root = serde_json::json!({"type":"object","properties":{
        "name":{"type":"string"},"child":{"$ref":"#"}},
        "additionalProperties":{"type":"integer"}});
    let by_def = serde_json::json!({"$ref":"#/$defs/node","$defs":{"node":node}});
    for parameters in [by_def, root] {
        let tool =
            serde_json::json!({"type":"function","function":{"name":"f","parameters":parameters}})
                .to_string();
        let constraints = auto(&[tool.as_str()], false);
        let call = |child: &str| section(&[invoke("f", &element("child", child))]);
        let leaf = r#"{"name":"a","child":{"y":2},"x":1}"#;
        assert_m3_reconstruction(
            &constraints,
            &call(leaf),
            serde_json::json!({"child":serde_json::from_str::<serde_json::Value>(leaf).unwrap()}),
        );
        assert!(
            json_map_is_rejected(&constraints, &json_map_tokens(&call(r#"{"x":"a"}"#))),
            "{parameters}"
        );
    }
}

#[test]
fn percent_encoded_ref_types_a_quoted_xml_member() {
    let tool = r##"{"type":"function","function":{"name":"emit","strict":true,
        "parameters":{"properties":{"foo\"bar":{"$ref":"#/definitions/foo%22bar"}},
        "definitions":{"foo\"bar":{"type":"number"}}}}}"##;
    let constraints = plan(Turn {
        tools_json: tools_json(&[tool]),
        tool_choice: ToolChoice::Required,
        ..Turn::default()
    });
    for number in ["123", "3.14"] {
        let text = section(&[invoke("emit", &element("foo\"bar", number))]);
        assert!(json_map_matcher_accepts(&constraints, &text));
        let parsed = fold(&read(
            &shipped(),
            &constraints.seed,
            &json_map_pieces(&json_map_tokens(&text)),
        ));
        assert_eq!(parsed.calls.len(), 1);
        assert!(!parsed.calls[0].partial);
        let arguments: serde_json::Value =
            serde_json::from_str(&parsed.calls[0].arguments).unwrap();
        assert_eq!(
            arguments["foo\"bar"],
            serde_json::from_str::<serde_json::Value>(number).unwrap(),
            "an XML number must keep the type of its URI-fragment reference"
        );
    }
}

#[test]
fn a_bare_xml_string_const_cannot_gain_framing_whitespace() {
    let tool = r#"{"type":"function","function":{"name":"emit","strict":true,
        "parameters":{"type":"object","properties":{"value":{"const":"ä",
        "$comment":"U+00E4"}},"required":["value"],"additionalProperties":false}}}"#;
    let constraints = plan(Turn {
        tools_json: tools_json(&[tool]),
        tool_choice: ToolChoice::Required,
        ..Turn::default()
    });
    let valid = section(&[invoke("emit", &element("value", "ä"))]);
    assert!(json_map_matcher_accepts(&constraints, &valid));
    let parsed = fold(&read(
        &shipped(),
        &constraints.seed,
        &json_map_pieces(&json_map_tokens(&valid)),
    ));
    assert_eq!(parsed.calls.len(), 1);
    assert!(!parsed.calls[0].partial);
    assert_eq!(parsed.calls[0].arguments, r#"{"value":"ä"}"#);

    for invalid in [" ä ", " ä", "ä ", "\tä\n", "a\u{0308}"] {
        let text = section(&[invoke("emit", &element("value", invalid))]);
        assert!(
            json_map_is_rejected(&constraints, &json_map_tokens(&text)),
            "the grammar admitted a changed const: {invalid:?}"
        );
    }
}

#[test]
fn xml_string_enums_and_unions_cannot_gain_framing_whitespace() {
    for value_schema in [
        serde_json::json!({"enum":["ä","b"]}),
        serde_json::json!({"anyOf":[{"const":"ä"},{"type":"integer"}]}),
    ] {
        let tool = serde_json::json!({"type":"function","function":{
            "name":"emit","strict":true,"parameters":{"type":"object",
            "properties":{"value":value_schema},"required":["value"],
            "additionalProperties":false}}})
        .to_string();
        let constraints = plan(Turn {
            tools_json: tools_json(&[&tool]),
            tool_choice: ToolChoice::Required,
            ..Turn::default()
        });
        let call = |value: &str| section(&[invoke("emit", &element("value", value))]);
        assert!(json_map_matcher_accepts(&constraints, &call("ä")));
        for padded in [" ä", "ä ", "\tä\n"] {
            assert!(
                json_map_is_rejected(&constraints, &json_map_tokens(&call(padded))),
                "{value_schema} admitted {padded:?}"
            );
        }
    }
}

#[test]
fn a_ref_array_only_requires_two_items_when_min_items_is_declared() {
    let parameters = serde_json::json!({
        "type":"object",
        "properties":{"team":{"type":"object","properties":{
            "name":{"type":"string"},
            "members":{"type":"array","items":{"$ref":"#/$defs/Person"}}
        },"required":["name","members"]}},
        "$defs":{"Person":{"type":"object","properties":{
            "name":{"type":"string"},"age":{"type":"integer"}
        },"required":["name","age"]}},
        "required":["team"],"additionalProperties":false
    });
    let person =
        |name: &str, age: &str| element("item", &(element("name", name) + &element("age", age)));
    let call = |members: &str| {
        section(&[invoke(
            "create_team",
            &element(
                "team",
                &(element("name", "Backend") + &element("members", members)),
            ),
        )])
    };
    for bounded in [false, true] {
        let mut schema = parameters.clone();
        if bounded {
            schema["properties"]["team"]["properties"]["members"]["minItems"] =
                serde_json::json!(2);
        }
        let tool = serde_json::json!({
            "type":"function",
            "function":{"name":"create_team","strict":true,"parameters":schema}
        })
        .to_string();
        let constraints = plan(Turn {
            tools_json: tools_json(&[&tool]),
            tool_choice: ToolChoice::Required,
            ..Turn::default()
        });
        let one = call(&person("Alice", "30"));
        assert_eq!(json_map_matcher_accepts(&constraints, &one), !bounded);
        if !bounded {
            let parsed = fold(&read(
                &shipped(),
                &constraints.seed,
                &json_map_pieces(&json_map_tokens(&one)),
            ));
            assert_eq!(parsed.calls.len(), 1);
            assert!(!parsed.calls[0].partial);
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
                serde_json::json!({"team":{"name":"Backend","members":[{
                    "name":"Alice","age":30
                }]}})
            );
        }
        let two = call(&(person("Alice", "30") + &person("Bob", "25")));
        assert!(json_map_matcher_accepts(&constraints, &two));
        let wrong_type = call(&(person("Alice", "30") + &person("Bob", "twenty-five")));
        assert!(json_map_is_rejected(
            &constraints,
            &json_map_tokens(&wrong_type)
        ));
    }
}

#[test]
fn overlapping_position_one_of_is_a_typed_admission_rejection() {
    let tool = serde_json::json!({
        "type":"function",
        "function":{"name":"place_item","parameters":{
            "type":"object","properties":{
                "item":{"type":"string"},
                "position":{"oneOf":[
                    {"const":"end"},
                    {"type":"object","properties":{"after":{"type":"string"}},
                     "required":["after"]},
                    {"type":"object","properties":{"index":{"type":"integer","minimum":0}},
                     "required":["index"]}
                ]}
            },"required":["item","position"]
        }}
    })
    .to_string();
    let constraints = plan(Turn {
        tools_json: tools_json(&[&tool]),
        tool_choice: ToolChoice::Required,
        ..Turn::default()
    });
    let backend = Arc::new(XgrammarBackend::try_new(&vocab()).unwrap());
    let admitted = GrammarRuntime::new(backend)
        .admit(constraints.payload.as_ref().unwrap())
        .map(|_| ());
    match admitted {
        Err(GrammarAdmissionError::Reject(CompileRejectReason::Uncompilable(reason))) => {
            assert!(
                reason.contains("oneOf with overlapping or non-provably-disjoint branches"),
                "unexpected refusal: {reason}"
            );
        }
        other => panic!("expected a typed native refusal, got {other:?}"),
    }
}

#[test]
fn percent_and_pointer_escapes_preserve_xml_integer_types() {
    let tool = r##"{"type":"function","function":{"name":"emit","strict":true,
        "parameters":{"definitions":{"tilde~field":{"type":"integer"},
        "slash/field":{"type":"integer"},"percent%field":{"type":"integer"}},
        "properties":{"tilde":{"$ref":"#/definitions/tilde~0field"},
        "slash":{"$ref":"#/definitions/slash~1field"},
        "percent":{"$ref":"#/definitions/percent%25field"}}}}}"##;
    let constraints = plan(Turn {
        tools_json: tools_json(&[tool]),
        tool_choice: ToolChoice::Required,
        ..Turn::default()
    });
    let text = section(&[invoke(
        "emit",
        &(element("tilde", "42") + &element("slash", "99") + &element("percent", "7")),
    )]);
    assert!(json_map_matcher_accepts(&constraints, &text));
    let parsed = fold(&read(
        &shipped(),
        &constraints.seed,
        &json_map_pieces(&json_map_tokens(&text)),
    ));
    assert_eq!(parsed.calls.len(), 1);
    assert!(!parsed.calls[0].partial);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
        serde_json::json!({"tilde":42,"slash":99,"percent":7})
    );
}

fn generic_json_accepts(schema: &str, text: &str) -> bool {
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    let mut matcher = backend
        .compile_json_schema(schema)
        .expect("generic JSON schema compiles");
    for token in text.bytes().map(byte).chain([EOS]) {
        if !matcher
            .accept_token(token)
            .expect("matcher decides")
            .is_advanced()
        {
            return false;
        }
    }
    true
}

fn response_json_accepts(schema: &str, text: &str) -> bool {
    let constraints = plan(Turn {
        response_schema: Some(schema.to_owned()),
        ..Turn::default()
    });
    json_map_matcher_accepts(&constraints, text)
}

#[test]
fn escaped_json_property_names_keep_their_declared_number_type() {
    for key in [
        "foo\nbar",
        "foo\tbar",
        "foo\rbar",
        "foo\u{000c}bar",
        "foo\"bar",
        "foo\\bar",
    ] {
        let schema = serde_json::json!({"properties":{key:{"type":"number"}}}).to_string();
        let spelling = serde_json::to_string(key).unwrap();
        assert!(response_json_accepts(
            &schema,
            &format!("{{{spelling}:42}}")
        ));
        for invalid in [r#""not a number""#, "null", "true", "{}"] {
            assert!(
                !response_json_accepts(&schema, &format!("{{{spelling}:{invalid}}}")),
                "escaped property {key:?} lost its number schema for {invalid}"
            );
        }
    }
    let schema = r#"{"properties":{"foo":{"type":"number"}}}"#;
    assert!(response_json_accepts(schema, r#"{"\u0066oo":42}"#));
    assert!(!response_json_accepts(
        schema,
        r#"{"\u0066oo":"not a number"}"#
    ));
}

#[test]
fn every_spelling_of_a_declared_name_keeps_its_type() {
    for (key, spellings) in [
        ("a/b", [r"a/b", r"a\/b", r"a\u002fb", r"a\u002Fb"]),
        (
            "🧭",
            ["🧭", r"\ud83e\udded", r"\uD83E\uDDED", r"\uD83e\udDeD"],
        ),
    ] {
        let schema = serde_json::json!({"properties":{key:{"type":"number"}}}).to_string();
        for spelling in spellings {
            assert!(
                response_json_accepts(&schema, &format!(r#"{{"{spelling}":42}}"#)),
                "{spelling} lost its declared property"
            );
            assert!(
                !response_json_accepts(&schema, &format!(r#"{{"{spelling}":"x"}}"#)),
                "{spelling} escaped into additionalProperties"
            );
        }
    }
}

#[test]
fn a_json_leaf_keeps_declared_names_out_of_its_additional_keys() {
    let tool = object_tool(serde_json::json!({"type":"object",
        "properties":{"a]":{"type":"integer"}},
        "additionalProperties":{"type":"string"}}));
    let constraints = auto(&[&tool], false);
    let call = |leaf: &str| section(&[invoke("f", &element("m", leaf))]);
    assert_m3_reconstruction(
        &constraints,
        &call(r#"{"a\u005d":1,"b":"x"}"#),
        serde_json::json!({"m":{"a]":1,"b":"x"}}),
    );
    for leaf in [
        r#"{"a\u005d":"x"}"#,
        r#"{"a\u005D":"x"}"#,
        r#"{"\u0061\u005d":"x"}"#,
        r#"{"a]":1}"#,
    ] {
        assert!(
            json_map_is_rejected(&constraints, &json_map_tokens(&call(leaf))),
            "{leaf}"
        );
    }
}

/// `x-modular-` keywords are the planner's metadata for the compiler, so a
/// client's own never reaches it, on a call or a `response_format`, while a
/// property that only has such a name is still a property.
#[test]
fn client_reserved_keywords_never_reach_the_compiler() {
    let call = |value: &str| section(&[invoke("f", &element("m", value))]);
    for marker in [serde_json::json!("annotation"), serde_json::json!(true)] {
        let declared = serde_json::json!({"type":"object","properties":{"n":{"type":"integer"}},
            "additionalProperties":false,"x-modular-json-leaf":marker});
        let constraints = auto(&[&object_tool(declared)], false);
        assert_m3_reconstruction(
            &constraints,
            &call(&element("n", "1")),
            serde_json::json!({"m":{"n":1}}),
        );
        assert!(!json_map_matcher_accepts(&constraints, &call(r#"{"n":1}"#)));
    }
    let schema = r#"{"type":"object","x-modular-json-leaf":"annotation","properties":{
        "x-modular-json-leaf":{"type":"integer"}},"additionalProperties":false}"#;
    assert!(response_json_accepts(
        schema,
        r#"{"x-modular-json-leaf":1}"#
    ));
    assert!(!response_json_accepts(
        schema,
        r#"{"x-modular-json-leaf":"a"}"#
    ));
}

#[test]
fn the_compiler_refuses_a_json_leaf_marker_that_is_not_a_boolean() {
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    let refusal = backend
        .compile_json_schema(r#"{"type":"object","x-modular-json-leaf":"annotation"}"#)
        .err()
        .expect("a non-boolean marker is refused");
    assert!(
        refusal
            .to_string()
            .contains("x-modular-json-leaf must be a boolean"),
        "{refusal}"
    );
}

#[test]
fn date_format_obeys_gregorian_leap_years() {
    let schema = r#"{"type":"string","format":"date"}"#;
    for valid in [
        "2024-02-29",
        "2000-02-29",
        "2400-02-29",
        "2025-02-28",
        "2025-04-30",
        "2025-01-31",
    ] {
        assert!(generic_json_accepts(
            schema,
            &serde_json::to_string(valid).unwrap()
        ));
    }
    for invalid in [
        "2025-02-29",
        "3900-02-29",
        "1900-02-29",
        "2100-02-29",
        "2025-04-31",
        "2025-00-01",
        "2025-01-00",
    ] {
        assert!(
            !generic_json_accepts(schema, &serde_json::to_string(invalid).unwrap()),
            "date grammar admitted {invalid}"
        );
    }
}

#[test]
fn date_time_format_obeys_gregorian_leap_years() {
    let schema = r#"{"type":"string","format":"date-time"}"#;
    for valid in ["2024-02-29T12:00:00Z", "2000-02-29T00:00:00+01:00"] {
        assert!(generic_json_accepts(
            schema,
            &serde_json::to_string(valid).unwrap()
        ));
    }
    for invalid in ["2025-02-29T12:00:00Z", "1900-02-29T00:00:00Z"] {
        assert!(
            !generic_json_accepts(schema, &serde_json::to_string(invalid).unwrap()),
            "date-time grammar admitted {invalid}"
        );
    }
}

#[test]
fn ipv4_format_requires_canonical_decimal_octets() {
    let schema = r#"{"type":"string","format":"ipv4"}"#;
    for valid in ["0.0.0.0", "1.2.3.4", "10.100.199.255", "255.255.255.255"] {
        assert!(generic_json_accepts(
            schema,
            &serde_json::to_string(valid).unwrap()
        ));
    }
    for invalid in [
        "01.2.3.4",
        "001.2.3.4",
        "00.0.0.0",
        "256.2.3.4",
        "1.2.3",
        "1.2.3.4.5",
    ] {
        assert!(
            !generic_json_accepts(schema, &serde_json::to_string(invalid).unwrap()),
            "IPv4 grammar admitted {invalid}"
        );
    }
}

#[test]
fn ipv6_format_embeds_canonical_ipv4_octets() {
    let schema = r#"{"type":"string","format":"ipv6"}"#;
    for valid in ["::ffff:1.2.3.4", "::10.0.0.255", "64:ff9b::192.0.2.1"] {
        assert!(generic_json_accepts(
            schema,
            &serde_json::to_string(valid).unwrap()
        ));
    }
    for invalid in ["::ffff:01.2.3.4", "::10.0.0.256", "64:ff9b::192.0.2.001"] {
        assert!(
            !generic_json_accepts(schema, &serde_json::to_string(invalid).unwrap()),
            "IPv6 grammar admitted {invalid}"
        );
    }
}

#[test]
fn xml_pattern_and_format_strings_cannot_gain_padding() {
    for constraint in [
        serde_json::json!({"format":"ipv4"}),
        serde_json::json!({"format":"date"}),
        serde_json::json!({"pattern":r"^\w$"}),
        serde_json::json!({"pattern":r"^\d+$"}),
    ] {
        let mut value_schema = constraint;
        value_schema["type"] = serde_json::json!("string");
        let tool = serde_json::json!({"type":"function","function":{
            "name":"emit","strict":true,"parameters":{"type":"object",
            "properties":{"value":value_schema},"required":["value"],
            "additionalProperties":false}}})
        .to_string();
        let constraints = plan(Turn {
            tools_json: tools_json(&[&tool]),
            tool_choice: ToolChoice::Required,
            ..Turn::default()
        });
        let valid = match value_schema
            .get("format")
            .and_then(serde_json::Value::as_str)
        {
            Some("ipv4") => "1.2.3.4",
            Some("date") => "7777-01-01",
            _ => "7",
        };
        let text = section(&[invoke("emit", &element("value", valid))]);
        assert!(json_map_matcher_accepts(&constraints, &text));
        let parsed = fold(&read(
            &shipped(),
            &constraints.seed,
            &json_map_pieces(&json_map_tokens(&text)),
        ));
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
            serde_json::json!({"value":valid})
        );
        for padded in [
            format!(" {valid}"),
            format!("\t{valid}"),
            format!("{valid} "),
            format!("{valid}\n"),
        ] {
            let text = section(&[invoke("emit", &element("value", &padded))]);
            assert!(
                json_map_is_rejected(&constraints, &json_map_tokens(&text)),
                "XML string grammar admitted {padded:?} for {value_schema}"
            );
        }
    }
}

#[test]
fn ecmascript_word_and_digit_classes_are_ascii() {
    for (pattern, valid, invalid) in [
        (r"^\w$", "a", "é"),
        (r"^\W$", "é", "a"),
        (r"^\d$", "7", "٧"),
        (r"^\D$", "٧", "7"),
    ] {
        let schema = serde_json::json!({"type":"string","pattern":pattern}).to_string();
        assert!(generic_json_accepts(
            &schema,
            &serde_json::to_string(valid).unwrap()
        ));
        assert!(!generic_json_accepts(
            &schema,
            &serde_json::to_string(invalid).unwrap()
        ));
    }
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    assert!(
        backend
            .compile_json_schema(r#"{"type":"string","pattern":"\\bword\\b"}"#)
            .is_err()
    );
    assert!(generic_json_accepts(
        r#"{"type":"string","pattern":"^[\\b]$"}"#,
        r#""\b""#
    ));
}

#[test]
fn ecmascript_space_class_includes_unicode_whitespace() {
    for whitespace in [
        "\u{1680}", "\u{2000}", "\u{200a}", "\u{2028}", "\u{2029}", "\u{202f}", "\u{205f}",
        "\u{3000}", "\u{feff}",
    ] {
        let spelling = serde_json::to_string(whitespace).unwrap();
        assert!(
            generic_json_accepts(r#"{"type":"string","pattern":"^\\s$"}"#, &spelling),
            "ECMAScript whitespace {whitespace:?} was excluded from \\s"
        );
        assert!(
            !generic_json_accepts(r#"{"type":"string","pattern":"^\\S$"}"#, &spelling),
            "ECMAScript whitespace {whitespace:?} was admitted by \\S"
        );
    }
}

#[test]
fn ecmascript_space_escapes_inside_a_class_match_unicode_whitespace() {
    for whitespace in ["\u{1680}", "\u{2007}", "\u{2028}", "\u{3000}", "\u{feff}"] {
        let spelling = serde_json::to_string(whitespace).unwrap();
        assert!(
            generic_json_accepts(r#"{"type":"string","pattern":"^[\\sx]$"}"#, &spelling),
            "[\\s] excluded {whitespace:?}"
        );
        assert!(
            !generic_json_accepts(r#"{"type":"string","pattern":"^[\\Sx]$"}"#, &spelling),
            "[\\S] admitted {whitespace:?}"
        );
    }
    assert!(generic_json_accepts(
        r#"{"type":"string","pattern":"^[\\S]$"}"#,
        &serde_json::to_string("\u{2027}").unwrap()
    ));
}

#[test]
fn a_recursive_ref_allows_a_single_terminal_node() {
    let tool = r##"{"type":"function","function":{"name":"build_list","strict":true,
        "parameters":{"type":"object","properties":{"list":{"$ref":"#/$defs/node"}},
        "$defs":{"node":{"type":"object","properties":{"value":{"type":"string"},
        "next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}},
        "required":["value","next"]}},"required":["list"],"additionalProperties":false}}}"##;
    let constraints = auto(&[tool], false);
    let text = section(&[invoke(
        "build_list",
        &element(
            "list",
            &(element("value", "gamma") + &element("next", "null")),
        ),
    )]);
    assert!(json_map_matcher_accepts(&constraints, &text));
    let parsed = fold(&read(
        &shipped(),
        &constraints.seed,
        &json_map_pieces(&json_map_tokens(&text)),
    ));
    assert_eq!(parsed.calls.len(), 1);
    assert!(!parsed.calls[0].partial);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
        serde_json::json!({"list":{"value":"gamma","next":null}})
    );
    let invalid = section(&[invoke(
        "build_list",
        &element(
            "list",
            &(element("value", "gamma") + &element("next", "42")),
        ),
    )]);
    assert!(json_map_is_rejected(
        &constraints,
        &json_map_tokens(&invalid)
    ));
}

/// A property whose `oneOf` the converter cannot prove disjoint: the open
/// object branches overlap each other and the `const`'s sibling kinds.
const PLACE_ITEM: &str = r#"{"type":"function","function":{"name":"place_item",
    "parameters":{"type":"object","properties":{"position":{"oneOf":[
        {"const":"end"},
        {"type":"object","properties":{"after":{"type":"string"}},"required":["after"]},
        {"type":"object","properties":{"index":{"type":"integer","minimum":0}},
         "required":["index"]}]}},"required":["position"]}}}"#;

fn admit(constraints: &Constraints) -> Result<MatcherSession, String> {
    let payload = constraints
        .payload
        .as_ref()
        .expect("a tools request carries a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .map_err(|error| error.to_string())
}

/// The strict plan carries the schema as declared, so the real converter
/// refuses the grammar: the 400 a client saw before relaxed planning ran on
/// this surface.
#[test]
fn a_strict_plan_of_an_unprovable_one_of_is_refused_by_the_compiler() {
    let strict = adaptive(&[PLACE_ITEM]).plan(&shipped());
    assert!(strict.dropped.is_empty(), "{:?}", strict.dropped);
    let error = admit(&strict)
        .err()
        .expect("the compiler refuses the oneOf");
    assert!(error.contains("non-provably-disjoint"), "{error}");
}

/// The relaxed plan renames the `oneOf` to the `anyOf` the compiler accepts,
/// reports the widening, and the grammar still reads each branch's value.
#[test]
fn a_relaxed_plan_renames_the_unprovable_one_of_and_the_grammar_compiles() {
    let relaxed =
        adaptive(&[PLACE_ITEM]).plan_with(&shipped(), &holding_schemas(PlanOptions::relaxed()));
    let [rename] = relaxed.dropped.as_slice() else {
        panic!("expected the one rename: {:?}", relaxed.dropped);
    };
    assert_eq!(rename.keyword, "oneOf");
    assert_eq!(rename.tool, "place_item");
    assert_eq!(rename.parameter, "position");
    let wire = relaxed
        .payload
        .as_ref()
        .and_then(|payload| payload.to_wire().ok())
        .expect("the payload serializes");
    assert!(wire.contains("anyOf") && !wire.contains("oneOf"), "{wire}");

    let bodies = [
        element("position", "end"),
        element("position", &element("after", "x")),
        element("position", &element("index", "3")),
    ];
    for body in bodies {
        let mut session = admit(&relaxed).expect("the renamed grammar compiles");
        drive(
            &mut session,
            &tokens_of(&section(&[invoke("place_item", &body)])),
        );
        assert!(ends_turn(&mut session), "{body}");
    }
}

/// A string `enum` beside a `pattern` and a length bound. The converter's
/// dispatch takes the `enum` and refuses to drop the siblings, so the strict
/// plan is refused; "sluggish" is the value the bound rules out.
const SET_MODE: &str = r#"{"type":"function","function":{"name":"set_mode",
    "parameters":{"type":"object","properties":{"mode":{"type":"string",
    "enum":["fast","slow","sluggish"],"pattern":"^[a-z]+$","maxLength":4}},
    "required":["mode"]}}}"#;

fn set_mode(mode: &str) -> String {
    section(&[invoke("set_mode", &element("mode", mode))])
}

#[test]
fn a_strict_plan_of_an_enum_beside_a_pattern_is_refused_by_the_compiler() {
    let strict = adaptive(&[SET_MODE]).plan(&shipped());
    let error = admit(&strict)
        .err()
        .expect("the compiler refuses the enum beside its siblings");
    assert!(
        error.contains("\"enum\" takes dispatch priority over sibling"),
        "{error}"
    );
}

/// The relaxed plan folds the siblings into the `enum`: the bound, which the
/// validator decides, drops "sluggish"; the `pattern`, which it cannot, is
/// reported as no longer enforced, the way permissive xgrammar drops it.
#[test]
fn a_relaxed_plan_folds_an_enum_beside_a_pattern_and_the_grammar_compiles() {
    let relaxed =
        adaptive(&[SET_MODE]).plan_with(&shipped(), &holding_schemas(PlanOptions::relaxed()));
    let [fold_report] = relaxed.dropped.as_slice() else {
        panic!("expected the one fold: {:?}", relaxed.dropped);
    };
    assert_eq!(fold_report.keyword, "enum");
    assert_eq!(fold_report.tool, "set_mode");
    assert_eq!(fold_report.parameter, "mode");
    let wire = relaxed
        .payload
        .as_ref()
        .and_then(|payload| payload.to_wire().ok())
        .expect("the payload serializes");
    assert!(
        wire.contains(r#""mode":{"enum":["fast","slow"],"type":"string"}"#),
        "{wire}"
    );
    admit(&relaxed).expect("the folded grammar compiles");

    for mode in ["fast", "slow"] {
        let text = set_mode(mode);
        assert!(json_map_matcher_accepts(&relaxed, &text), "{mode}");
        let parsed = fold(&read(
            &shipped(),
            &relaxed.seed,
            &json_map_pieces(&json_map_tokens(&text)),
        ));
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
            serde_json::json!({ "mode": mode })
        );
    }
    for mode in ["sluggish", "other", "FAST"] {
        assert!(
            !json_map_matcher_accepts(&relaxed, &set_mode(mode)),
            "{mode}"
        );
    }
}

/// A sibling the validator decides for every kept value folds exactly, so the
/// fold reports nothing: no constraint went unenforced.
#[test]
fn an_enum_beside_only_decidable_siblings_folds_unreported() {
    let tool = SET_MODE.replace(r#""pattern":"^[a-z]+$","#, "");
    let relaxed =
        adaptive(&[&tool]).plan_with(&shipped(), &holding_schemas(PlanOptions::relaxed()));
    assert!(relaxed.dropped.is_empty(), "{:?}", relaxed.dropped);
    assert!(json_map_matcher_accepts(&relaxed, &set_mode("fast")));
    assert!(!json_map_matcher_accepts(&relaxed, &set_mode("sluggish")));
}

/// A root `oneOf` whose branches repeat the root's `type`: the converter
/// cannot prove `required` branches disjoint, and the renamed `anyOf` would
/// still be refused for the key both sides set. The relaxed plan renames it
/// at the root, which this syntax compiles, without the repeated `type`.
const LOOKUP: &str = r#"{"type":"function","function":{"name":"lookup",
    "parameters":{"type":"object","properties":{"id":{"type":"string"},
    "email":{"type":"string"}},"oneOf":[{"type":"object","required":["id"]},
    {"type":"object","required":["email"]}]}}}"#;

#[test]
fn a_root_one_of_repeating_the_base_type_is_renamed_and_compiles() {
    let strict = adaptive(&[LOOKUP]).plan(&shipped());
    let error = admit(&strict)
        .err()
        .expect("the compiler refuses the oneOf");
    assert!(error.contains("non-provably-disjoint"), "{error}");

    let relaxed =
        adaptive(&[LOOKUP]).plan_with(&shipped(), &holding_schemas(PlanOptions::relaxed()));
    let [rename] = relaxed.dropped.as_slice() else {
        panic!("expected the one rename: {:?}", relaxed.dropped);
    };
    assert_eq!(rename.keyword, "oneOf");
    assert_eq!(rename.tool, "lookup");
    assert_eq!(rename.parameter, "");
    admit(&relaxed).expect("the renamed grammar compiles");

    let call = |body: &str| section(&[invoke("lookup", body)]);
    for body in [
        element("id", "7"),
        element("email", "a@b"),
        // At-least-one admits both, the widening the rename reports.
        element("id", "7") + &element("email", "a@b"),
    ] {
        assert!(json_map_matcher_accepts(&relaxed, &call(&body)), "{body}");
    }
    assert!(!json_map_matcher_accepts(&relaxed, &call("")));
    let text = call(&element("email", "a@b"));
    let parsed = fold(&read(
        &shipped(),
        &relaxed.seed,
        &json_map_pieces(&json_map_tokens(&text)),
    ));
    assert_eq!(parsed.calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
        serde_json::json!({"email": "a@b"})
    );
}

/// [`WEATHER`] and [`ORDER`] planned as the orchestrator plans them, under
/// `policy`, with one call per turn.
fn under_policy(policy: ConstraintPolicy) -> Constraints {
    Turn {
        parallel: false,
        ..adaptive(&[WEATHER, ORDER])
    }
    .plan_with(
        &shipped(),
        &PlanOptions::relaxed().with_tool_call_policy(policy),
    )
}

/// A non-strict tool's call is held to its envelope alone, the way MAX Serve
/// folds a non-strict MiniMax-M3 tool: a declared name, then any members,
/// typed or not as the schema says, nested at will. The members' tags are not
/// paired, so a mismatched close is admitted too and reads as a partial call.
#[test]
fn a_non_strict_tool_under_a_policy_takes_any_arguments() {
    let envelope = under_policy(ConstraintPolicy::DefaultStrictFalseAndBestEffort);
    admit(&envelope).expect("the envelope compiles");
    let declared = under_policy(ConstraintPolicy::ForceStrictTrueAndBestEffort);
    for (body, arguments) in [
        (element("days", "soon"), serde_json::json!({"days": "soon"})),
        (
            element("note", "x") + &element("nested", &element("k", "v")),
            serde_json::json!({"note": "x", "nested": {"k": "v"}}),
        ),
        (
            element("list", &(element("item", "1") + &element("item", "2"))),
            serde_json::json!({"list": [1, 2]}),
        ),
        (String::new(), serde_json::json!({})),
    ] {
        let text = section(&[invoke("get_weather", &body)]);
        assert!(json_map_matcher_accepts(&envelope, &text), "{body}");
        assert!(!json_map_matcher_accepts(&declared, &text), "{body}");
        let parsed = fold(&read(
            &shipped(),
            &envelope.seed,
            &json_map_pieces(&json_map_tokens(&text)),
        ));
        assert_eq!(parsed.calls.len(), 1, "{body}");
        assert!(!parsed.calls[0].partial, "a whole call reads whole: {body}");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
            arguments,
            "{body}"
        );
    }
    assert!(
        !json_map_matcher_accepts(&envelope, &section(&[invoke("get_time", "")])),
        "the name is still a declared one"
    );

    let text = section(&[invoke(
        "get_weather",
        &(element("city", "Paris") + &element("days", "5") + &element("note", "x")),
    )]);
    let parsed = fold(&read(
        &shipped(),
        &envelope.seed,
        &json_map_pieces(&json_map_tokens(&text)),
    ));
    assert_eq!(parsed.calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
        serde_json::json!({"city": "Paris", "days": 5, "note": "x"}),
        "a declared member still reads by its declared type"
    );

    let mismatched = section(&[invoke(
        "get_weather",
        &format!("{NS_TEXT}<city>Paris{NS_TEXT}</town>"),
    )]);
    assert!(json_map_matcher_accepts(&envelope, &mismatched));
    let parsed = fold(&read(
        &shipped(),
        &envelope.seed,
        &json_map_pieces(&json_map_tokens(&mismatched)),
    ));
    assert_eq!(parsed.calls.len(), 1);
    assert!(parsed.calls[0].partial);
}

/// A non-strict tool's member tags take any key the template can write, so
/// a key outside the identifier charset reads back unchanged instead of the
/// model rewriting it into one the grammar spells (`備考` as `remarks`,
/// AGENT-921), at the top level and nested, a "/" past the first character
/// included (`km/h`). An angle bracket, a leading "/" (a closing tag), a
/// control character or a leading space still cannot open a key.
#[test]
fn a_non_strict_tool_takes_any_key_the_template_writes() {
    let envelope = under_policy(ConstraintPolicy::DefaultStrictFalseAndBestEffort);
    for (body, arguments) in [
        (
            element("備考", "締切は金曜"),
            serde_json::json!({"備考": "締切は金曜"}),
        ),
        (
            element("Offset (°C)", "-2"),
            serde_json::json!({"Offset (°C)": -2}),
        ),
        (element("km/h", "fast"), serde_json::json!({"km/h": "fast"})),
        (
            element("メール通知", "true"),
            serde_json::json!({"メール通知": true}),
        ),
        (
            element("設定", &(element("値", "42") + &element("温度 (°C)", "x"))),
            serde_json::json!({"設定": {"値": 42, "温度 (°C)": "x"}}),
        ),
        (
            element("city", "Paris") + &element("emoji 🙂", "y"),
            serde_json::json!({"city": "Paris", "emoji 🙂": "y"}),
        ),
    ] {
        let text = section(&[invoke("get_weather", &body)]);
        assert!(json_map_matcher_accepts(&envelope, &text), "{body}");
        let parsed = fold(&read(
            &shipped(),
            &envelope.seed,
            &json_map_pieces(&json_map_tokens(&text)),
        ));
        assert_eq!(parsed.calls.len(), 1, "{body}");
        assert!(!parsed.calls[0].partial, "{body}");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
            arguments,
            "{body}"
        );
    }
    for key in ["/b", " lead", "a\tb", "a<b"] {
        let text = section(&[invoke("get_weather", &element(key, "x"))]);
        assert!(!json_map_matcher_accepts(&envelope, &text), "{key:?}");
    }
}

/// A tool whose schema MAX holds keeps every top-level key that schema
/// admits, listed or not, ASCII or not, and each reads back unchanged. The
/// strict fold pairs member tags, and pairing once dropped every undeclared
/// top-level key, so the model named the keys in its reasoning and then wrote
/// an empty call (AGENT-920). A key the schema closes off stays refused.
#[test]
fn a_held_tool_takes_the_undeclared_top_level_keys_its_schema_admits() {
    let tool = |parameters: &str| {
        format!(
            r#"{{"type":"function","function":{{"name":"update_record","parameters":{parameters}}}}}"#
        )
    };
    let strings = tool(r#"{"type":"object","additionalProperties":{"type":"string"}}"#);
    let numbers = tool(r#"{"type":"object","additionalProperties":{"type":"number"}}"#);
    let open = tool(r#"{"type":"object"}"#);
    let beside = tool(
        r#"{"type":"object","properties":{"id":{"type":"string"}},"required":["id"],
        "additionalProperties":{"type":"string"}}"#,
    );
    let closed = tool(
        r#"{"type":"object","properties":{"id":{"type":"string"}},"required":["id"],
        "additionalProperties":false}"#,
    );
    let weather = WEATHER.to_string();
    let held = |tool: &str| {
        Turn {
            parallel: false,
            ..adaptive(&[tool])
        }
        .plan_with(&shipped(), &holding_schemas(PlanOptions::relaxed()))
    };
    for (tool, body, arguments) in [
        (
            &strings,
            element("備考", "要確認") + &element("担当者", "山田"),
            serde_json::json!({"備考": "要確認", "担当者": "山田"}),
        ),
        (
            &strings,
            element("remarks", "x"),
            serde_json::json!({"remarks": "x"}),
        ),
        (
            &strings,
            element("Unit price (€)", "12.50") + &element("Lead time, days", "3"),
            serde_json::json!({"Unit price (€)": "12.50", "Lead time, days": "3"}),
        ),
        (
            &strings,
            element("km/h", "80"),
            serde_json::json!({"km/h": "80"}),
        ),
        (
            &numbers,
            element("Offset (°C)", "-2.5") + &element("温度 (°C)", "21.5"),
            serde_json::json!({"Offset (°C)": -2.5, "温度 (°C)": 21.5}),
        ),
        (
            &open,
            element("値", "42") + &element("Offset (°C)", "1.5") + &element("メール通知", "true"),
            serde_json::json!({"値": 42, "Offset (°C)": 1.5, "メール通知": true}),
        ),
        (
            &beside,
            element("id", "A-17") + &element("備考", "要確認"),
            serde_json::json!({"id": "A-17", "備考": "要確認"}),
        ),
        (
            &beside,
            element("id", "A-17") + &element("note", "x"),
            serde_json::json!({"id": "A-17", "note": "x"}),
        ),
        (
            &weather,
            element("city", "Paris") + &element("備考", "x"),
            serde_json::json!({"city": "Paris", "備考": "x"}),
        ),
    ] {
        let constraints = held(tool);
        let name = if tool.contains("get_weather") {
            "get_weather"
        } else {
            "update_record"
        };
        let text = section(&[invoke(name, &body)]);
        assert!(json_map_matcher_accepts(&constraints, &text), "{body}");
        let parsed = fold(&read(
            &shipped(),
            &constraints.seed,
            &json_map_pieces(&json_map_tokens(&text)),
        ));
        assert_eq!(parsed.calls.len(), 1, "{body}");
        assert!(!parsed.calls[0].partial, "{body}");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
            arguments,
            "{body}"
        );
    }
    for (tool, body) in [
        (&closed, element("id", "A-17") + &element("note", "x")),
        (&beside, element("id", "A-17") + &element("id", "B")),
        (&numbers, element("Offset (°C)", "warm")),
        (&strings, element("/b", "x")),
    ] {
        let text = section(&[invoke("update_record", &body)]);
        assert!(!json_map_matcher_accepts(&held(tool), &text), "{body}");
    }
}

/// A strict tool under the same policy keeps its schema.
#[test]
fn a_strict_tool_under_a_policy_keeps_its_schema() {
    let forced = under_policy(ConstraintPolicy::ForceStrictTrueAndBestEffort);
    let text = section(&[invoke("get_weather", &element("days", "soon"))]);
    assert!(!json_map_matcher_accepts(&forced, &text));
    assert!(json_map_matcher_accepts(
        &forced,
        &section(&[weather("Paris")])
    ));
}

/// `auto` beside a `response_format` under a policy admits a whole call or the
/// JSON, and no free text. A non-strict tool's call is held to its envelope;
/// under `force_unconstrained` a call is any text within the call markers, even
/// to a tool the request does not declare.
#[test]
fn auto_beside_a_schema_under_a_policy_admits_a_call_or_the_json() {
    const ANSWER: &str =
        r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}"#;
    let plan = |policy| {
        Turn {
            response_schema: Some(ANSWER.to_owned()),
            parallel: false,
            ..adaptive(&[WEATHER])
        }
        .plan_with(
            &shipped(),
            &PlanOptions::relaxed().with_tool_call_policy(policy),
        )
    };
    let enveloped = plan(ConstraintPolicy::DefaultStrictFalseAndBestEffort);
    let free = plan(ConstraintPolicy::ForceUnconstrained);
    let json = r#"{"answer":"sunny"}"#;
    let call = section(&[invoke("get_weather", &element("note", "x"))]);
    let undeclared = section(&[invoke("lookup", &element("query", "x"))]);
    for constraints in [&enveloped, &free] {
        assert!(json_map_matcher_accepts(constraints, json));
        assert!(json_map_matcher_accepts(constraints, &call));
        assert!(!json_map_matcher_accepts(constraints, "It is sunny."));
        assert!(!json_map_matcher_accepts(constraints, r#"{"note":"x"}"#));
    }
    assert!(!json_map_matcher_accepts(&enveloped, &undeclared));
    assert!(json_map_matcher_accepts(&free, &undeclared));
}

#[test]
fn hundreds_of_tools_compile_and_admit_the_last_tool() {
    let tools: Vec<String> = (0..382)
        .map(|index| WEATHER.replace("get_weather", &format!("get_weather_{index}")))
        .collect();
    let refs: Vec<&str> = tools.iter().map(String::as_str).collect();
    let constraints = auto(&refs, true);
    let mut matcher = session(&constraints);
    let output = tokens_of(&section(&[invoke(
        "get_weather_381",
        &element("city", "Paris"),
    )]));
    drive(&mut matcher, &output);
    let parsed = fold(&read(&shipped(), &constraints.seed, &pieces_of(&output)));
    assert_eq!(parsed.calls.len(), 1);
    assert_eq!(parsed.calls[0].name, "get_weather_381");
    assert_eq!(parsed.calls[0].arguments, r#"{"city":"Paris"}"#);
}

#[test]
#[ignore = "cold grammar compilation timing; run with --ignored --nocapture"]
fn many_tools_compile_cost() {
    let mut vocabulary = vocab();
    if let Ok(path) = std::env::var("MINIMAX_BENCH_VOCAB_JSON") {
        let bytes = std::fs::read(path).expect("serialized token byte arrays");
        let (tokens, specials): (Vec<Vec<u8>>, Vec<u32>) =
            serde_json::from_slice(&bytes).expect("[token byte arrays, special token ids]");
        vocabulary.specials = specials
            .into_iter()
            .map(|id| (TokenId(id), tokens[id as usize].clone()))
            .collect();
        vocabulary.encoded_vocab = tokens;
        assert_eq!(
            vocabulary.encoded_vocab.len(),
            vocabulary.vocab_size.0 as usize
        );
    }
    for count in [256, 382, 400, 500, 512] {
        let tools: Vec<String> = (0..count)
            .map(|index| {
                let (schema, name) = match index % 3 {
                    0 => (WEATHER, "get_weather"),
                    1 => (ENUM_CITY, "get_city"),
                    _ => (ORDER, "create_order"),
                };
                schema.replace(name, &format!("{name}_{index}"))
            })
            .collect();
        let refs: Vec<&str> = tools.iter().map(String::as_str).collect();
        let start = std::time::Instant::now();
        let constraints = auto(&refs, true);
        let planning = start.elapsed();
        let backend = XgrammarBackend::try_new(&vocabulary).expect("backend");
        let mut runtime = GrammarRuntime::new(Arc::new(backend));
        let start = std::time::Instant::now();
        let result = runtime.admit(constraints.payload.as_ref().unwrap());
        let GrammarPayload::Xgrammar { tag, .. } = constraints.payload.as_ref().unwrap();
        eprintln!(
            "tools={count} bytes={} plan={planning:?} compile={:?}",
            tag.as_json().len(),
            start.elapsed()
        );
        result.expect("many tools compile");
    }
}

#[test]
fn converter_refusals_can_reopen_minimax_arguments() {
    let schemas = [
        (
            serde_json::json!({"type":"object", "properties":{"v":{"type":"string",
            "oneOf":[{"const":"a"},{"const":"b"}]}}}),
            "oneOf combines \"const\" with \"type\" from another side",
        ),
        (
            serde_json::json!({"type":"object", "properties":{"v":{"oneOf":[
            {"type":"object"},{"type":"object"}]}}}),
            "unsupported schema keyword: oneOf with overlapping or non-provably-disjoint branches",
        ),
        (
            serde_json::json!({"type":"object", "properties":{"v":{"$ref":"#/$defs/__schema0"}}}),
            "Cannot find field $defs in #/$defs/__schema0",
        ),
    ];
    for (schema, message) in schemas {
        let tool =
            serde_json::json!({"type":"function","function":{"name":"f","parameters":schema}})
                .to_string();
        let turn = adaptive(&[&tool]);
        let strict = turn.plan(&shipped());
        let error = admit(&strict).err().expect("strict grammar is refused");
        assert!(error.contains(message), "{schema}: {error}");
        let relaxed = turn.plan_with(&shipped(), &holding_schemas(PlanOptions::relaxed()));
        if message.contains("non-provably-disjoint") {
            admit(&relaxed).expect("the existing oneOf rewrite compiles");
            assert!(relaxed.dropped.iter().any(|drop| drop.keyword == "oneOf"));
        } else if message.contains("from another side") {
            // Every `const` meets the base `type`, so the union base fold
            // writes the type into each branch exactly and reports nothing.
            admit(&relaxed).expect("the union base fold compiles");
            assert!(relaxed.dropped.is_empty(), "{:?}", relaxed.dropped);
        } else {
            assert!(admit(&relaxed).err().unwrap().contains(message));
        }
        let opened = turn.plan_with(
            &shipped(),
            &holding_schemas(PlanOptions::relaxed().with_open_tools()),
        );
        assert_eq!(opened.relaxed.len(), 1, "{schema}");
        assert_eq!(
            opened.relaxed[0].relaxation,
            formatspec::Relaxation::ArgumentsOpened(formatspec::OpenCause::EngineRetry)
        );
        admit(&opened).expect("opened arguments compile");
        let value = if message.contains("non-provably-disjoint") {
            "{}"
        } else {
            "a"
        };
        let text = section(&[invoke("f", &element("v", value))]);
        assert!(json_map_matcher_accepts(&opened, &text));
        let parsed = fold(&read(
            &shipped(),
            &opened.seed,
            &json_map_pieces(&json_map_tokens(&text)),
        ));
        assert_eq!(parsed.calls.len(), 1);
        assert!(!parsed.calls[0].partial);
    }
}

#[test]
fn local_defs_survive_the_structural_tag_fold() {
    let tool = serde_json::json!({"type":"function", "function":{"name":"f", "parameters":{
        "type":"object", "properties":{"v":{"$ref":"#/$defs/__schema0"}},
        "$defs":{"__schema0":{"type":"integer"}}, "required":["v"]
    }}})
    .to_string();
    let turn = adaptive(&[&tool]);
    for options in [
        holding_schemas(PlanOptions::strict()),
        holding_schemas(PlanOptions::relaxed()),
    ] {
        let constraints = turn.plan_with(&shipped(), &options);
        assert!(constraints.relaxed.is_empty());
        assert!(constraints.dropped.is_empty());
        let text = section(&[invoke("f", &element("v", "42"))]);
        assert!(json_map_matcher_accepts(&constraints, &text));
        let parsed = fold(&read(
            &shipped(),
            &constraints.seed,
            &json_map_pieces(&json_map_tokens(&text)),
        ));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&parsed.calls[0].arguments).unwrap(),
            serde_json::json!({"v":42})
        );
    }
}

#[test]
fn opening_minimax_tools_does_not_relax_response_format() {
    let turn = Turn {
        response_schema: Some(
            serde_json::json!({"oneOf":[{"type":"object"},{"type":"object"}]}).to_string(),
        ),
        ..Turn::default()
    };
    // A rejecting response-format policy leaves the refused `oneOf` in place,
    // which the tool re-plan must not open either.
    let rejecting = ConstraintPolicy::ForceStrictTrueAndRejectUnsupported;
    let strict = turn.plan_with(&shipped(), &PlanOptions::strict());
    let opened = turn.plan_with(
        &shipped(),
        &PlanOptions::relaxed()
            .with_open_tools()
            .with_response_format_policy(rejecting),
    );
    assert_eq!(strict.payload, opened.payload);
    assert!(opened.relaxed.is_empty());
    assert!(
        admit(&opened)
            .err()
            .unwrap()
            .contains("non-provably-disjoint")
    );
    let with_tools = Turn {
        tools_json: tools_json(&[WEATHER]),
        ..turn
    };
    let opened = with_tools.plan_with(
        &shipped(),
        &PlanOptions::relaxed()
            .with_open_tools()
            .with_tool_call_policy(ConstraintPolicy::DefaultStrictTrueAndBestEffort)
            .with_response_format_policy(rejecting),
    );
    assert_eq!(opened.relaxed.len(), 1);
    assert!(
        admit(&opened)
            .err()
            .unwrap()
            .contains("non-provably-disjoint")
    );
}

/// `tools` planned as the orchestrator plans them before any engine refusal,
/// one call per turn, under `choice`.
fn relaxed_under(tools: &[&str], choice: ToolChoice) -> Constraints {
    Turn {
        tools_json: tools_json(tools),
        tool_choice: choice,
        parallel: false,
        ..Turn::default()
    }
    .plan_with(&shipped(), &holding_schemas(PlanOptions::relaxed()))
}

/// A root that needs undeclared keys compiles, so the engine never refuses it
/// into the opened re-plan, which declares none; and its grammar holds the
/// count: with one declared property, `minProperties: 3` takes two extras. An
/// extra's close cannot be paired with its open, so a mismatched one is
/// admitted too and reads as a partial call, as MAX Serve's grammar admits it.
#[test]
fn a_root_min_properties_past_the_declared_ones_requires_that_many_extras() {
    const FLEXIBLE: &str = r#"{"type":"function","function":{"name":"flexible_input",
        "parameters":{"type":"object","properties":{"name":{"type":"string"}},
        "required":["name"],"minProperties":3}}}"#;
    for choice in [ToolChoice::Auto, ToolChoice::Required] {
        let constraints = relaxed_under(&[FLEXIBLE], choice.clone());
        admit(&constraints).expect("the compiler builds a root that needs extras");
        let call = |body: String| section(&[invoke("flexible_input", &body)]);
        let name = element("name", "Alice");
        for short in [
            name.clone(),
            name.clone() + &element("age", "30"),
            name.clone() + &element("age", "30") + &element("name", "Bob"),
        ] {
            assert!(
                json_map_is_rejected(&constraints, &json_map_tokens(&call(short.clone()))),
                "{choice:?}: {short}"
            );
        }
        assert_m3_reconstruction(
            &constraints,
            &call(name.clone() + &element("age", "30") + &element("email", "alice@example.com")),
            serde_json::json!({"name":"Alice","age":30,"email":"alice@example.com"}),
        );
        let mismatched =
            call(name + &element("age", "30") + &format!("{NS_TEXT}<email>x{NS_TEXT}</mail>"));
        assert!(json_map_matcher_accepts(&constraints, &mismatched));
        let parsed = fold(&read(
            &shipped(),
            &constraints.seed,
            &json_map_pieces(&json_map_tokens(&mismatched)),
        ));
        assert_eq!(parsed.calls.len(), 1);
        assert!(parsed.calls[0].partial, "{choice:?}");
    }
}

/// An `enum` value that is an object is written as the member tags any object
/// value is, so the grammar admits it beside the string alternative and
/// nothing else.
#[test]
fn an_enum_object_alternative_is_written_as_member_tags() {
    const APPLY_CONFIG: &str = r#"{"type":"function","function":{"name":"apply_config",
        "parameters":{"type":"object","properties":{"name":{"type":"string"},
        "config":{"enum":["default",{"mode":"advanced","level":3}]}},
        "required":["name","config"],"additionalProperties":false}}}"#;
    for choice in [ToolChoice::Auto, ToolChoice::Required] {
        let constraints = relaxed_under(&[APPLY_CONFIG], choice.clone());
        admit(&constraints).expect("the compiler builds an object enum value");
        let call = |config: &str| {
            section(&[invoke(
                "apply_config",
                &(element("name", "router") + &element("config", config)),
            )])
        };
        assert_m3_reconstruction(
            &constraints,
            &call(&(element("mode", "advanced") + &element("level", "3"))),
            serde_json::json!({"name":"router","config":{"mode":"advanced","level":3}}),
        );
        assert_m3_reconstruction(
            &constraints,
            &call("default"),
            serde_json::json!({"name":"router","config":"default"}),
        );
        for other in [
            element("mode", "advanced") + &element("level", "4"),
            element("mode", "advanced"),
            element("mode", "advanced") + &element("level", "3") + &element("x", "1"),
            "advanced".to_string(),
        ] {
            assert!(
                json_map_is_rejected(&constraints, &json_map_tokens(&call(&other))),
                "{choice:?}: {other}"
            );
        }
    }
}

/// An `enum` value that is an array is written as `item` tags.
#[test]
fn an_enum_array_alternative_is_written_as_item_tags() {
    const PICK: &str = r#"{"type":"function","function":{"name":"pick",
        "parameters":{"type":"object","properties":{
        "v":{"enum":["none",[1,{"k":"x"}]]}},
        "required":["v"],"additionalProperties":false}}}"#;
    let constraints = relaxed_under(&[PICK], ToolChoice::Required);
    admit(&constraints).expect("the compiler builds an array enum value");
    let call = |v: &str| section(&[invoke("pick", &element("v", v))]);
    assert_m3_reconstruction(
        &constraints,
        &call(&(element("item", "1") + &element("item", &element("k", "x")))),
        serde_json::json!({"v":[1,{"k":"x"}]}),
    );
    assert!(json_map_is_rejected(
        &constraints,
        &json_map_tokens(&call(&element("item", "1")))
    ));
}
