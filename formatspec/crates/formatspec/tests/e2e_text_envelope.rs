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

//! Drive the Qwen text envelope against the real backend, using the template's bytes.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintRequest, Constraints, InitialReasoningState, PromptContext, PromptOrigin,
    ReasoningIntent, ToolChoice, plan_constraints, spec_from_json,
    specs::{NEMOTRON_3_5, QWEN3_5},
};
use formatspec_engine::{GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;

/// Id 0 is the stop; every other id is one byte. A text-delivered spec names no
/// token, so nothing here needs a multi-byte entry.
const STOP: TokenId = TokenId(0);
const BYTE_BASE: u32 = 1;

fn vocab() -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = vec![Vec::new()];
    encoded.extend((0u16..256).map(|byte| vec![byte as u8]));
    VocabInfo {
        encoded_vocab: encoded,
        vocab_size: VocabSize(257),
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

const WEATHER: &str = r#"[{"type":"function","function":{
    "name":"get_weather",
    "parameters":{"type":"object","properties":{"location":{"type":"string"}},
    "required":["location"]}}}]"#;

const STRICT_WEATHER: &str = r#"[{"type":"function","function":{
    "name":"get_weather","strict":true,
    "parameters":{"type":"object","properties":{"location":{"type":"string"}},
    "required":["location"]}}}]"#;

const TWO_TOOLS: &str = r#"[
    {"type":"function","function":{"name":"get_weather",
     "parameters":{"type":"object","properties":{"location":{"type":"string"}},
     "required":["location"]}}},
    {"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}
]"#;

fn plan(
    tools: &str,
    tool_choice: ToolChoice,
    intent: ReasoningIntent,
    initial_state: InitialReasoningState,
    parallel: bool,
) -> Constraints {
    let spec = spec_from_json(QWEN3_5).expect("the shipped Qwen 3.5 spec is valid");
    plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: tools,
            tool_choice,
            response_schema: None,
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

fn forced_envelope(tools: &str) -> Constraints {
    plan(
        tools,
        ToolChoice::Required,
        ReasoningIntent::Off,
        InitialReasoningState::Inactive,
        false,
    )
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

/// Feeds `tokens`, requiring each in turn, and hands the session back so a caller
/// can ask what it would refuse next. Asserting per step names the token that
/// diverged rather than a dead grammar further along.
fn drive(constraints: &Constraints, text: &str) -> MatcherSession {
    let mut session = session(constraints);
    for (step, &token) in bytes_of(text).iter().enumerate() {
        session.fill();
        assert!(
            session.error().is_none(),
            "step {step}: {:?}",
            session.error()
        );
        assert!(
            session.mask().is_allowed(token),
            "step {step} of {text:?}: the grammar forbids byte {:?}",
            text.as_bytes()[step] as char
        );
        assert_eq!(session.try_consume_tokens(&[token]), 1, "step {step}");
    }
    session
}

/// Whether the grammar is satisfied by everything driven so far. xgrammar admits
/// the stop token exactly in an accepting state, so this is the question "may the
/// turn end here", which is the only way to tell a permitted prefix from a
/// required one.
fn is_satisfied(session: &mut MatcherSession) -> bool {
    session.fill();
    session.mask().is_allowed(STOP)
}

const ONE_CALL: &str = "<tool_call>\n<function=get_weather>\n\
                        <parameter=location>\nParis\n</parameter>\n\
                        </function>\n</tool_call>";

#[test]
fn a_forced_call_drives_the_chat_templates_own_bytes() {
    let mut session = drive(&forced_envelope(WEATHER), ONE_CALL);
    assert!(
        is_satisfied(&mut session),
        "the template's own call must satisfy the grammar"
    );
}

#[test]
fn a_forced_call_with_no_arguments_drives_the_templates_single_newline() {
    let mut session = drive(
        &forced_envelope(TWO_TOOLS),
        "<tool_call>\n<function=ping>\n</function>\n</tool_call>",
    );
    assert!(is_satisfied(&mut session));
}

#[test]
fn a_forced_call_reaches_either_offered_tool() {
    for name in [
        "get_weather>\n<parameter=location>\nParis\n</parameter>\n",
        "ping>\n",
    ] {
        let call = format!("<tool_call>\n<function={name}</function>\n</tool_call>");
        let mut session = drive(&forced_envelope(TWO_TOOLS), &call);
        assert!(is_satisfied(&mut session), "{call:?}");
    }
}

#[test]
fn a_forced_call_refuses_an_unoffered_function_name() {
    let mut session = drive(&forced_envelope(WEATHER), "<tool_call>\n<function=get_");
    session.fill();
    assert!(
        !session.mask().is_allowed(byte(b't')),
        "only `get_weather` is on offer, so `get_t...` must be refused"
    );
}

#[test]
fn an_auto_call_waits_through_prose_and_then_constrains_the_call() {
    let constraints = plan(
        WEATHER,
        ToolChoice::Auto,
        ReasoningIntent::Off,
        InitialReasoningState::Inactive,
        false,
    );
    let mut session = drive(
        &constraints,
        &format!("Let me look that up for you.\n{ONE_CALL}"),
    );
    assert!(is_satisfied(&mut session));
}

#[test]
fn two_auto_calls_join_with_the_templates_newline() {
    let constraints = plan(
        TWO_TOOLS,
        ToolChoice::Auto,
        ReasoningIntent::Off,
        InitialReasoningState::Inactive,
        true,
    );
    let second = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
    let mut session = drive(&constraints, &format!("{ONE_CALL}\n{second}"));
    assert!(is_satisfied(&mut session));
}

#[test]
fn an_active_reasoning_turn_cannot_finish_a_call_without_writing_the_close() {
    let constraints = plan(
        WEATHER,
        ToolChoice::Required,
        ReasoningIntent::On,
        InitialReasoningState::Active,
        false,
    );

    // Ordinary reasoning text is admitted, but the turn cannot end on it.
    let mut without_close = drive(&constraints, "weighing it up");
    assert!(
        !is_satisfied(&mut without_close),
        "the reasoning block is still open, so the turn cannot end here"
    );

    // The call itself is not ordinary reasoning text: the parser's region ends at
    // `<tool_call>`, so admitting it here would let the parser read a call the
    // grammar never constrained. See `tests/reasoning_region_desync.rs`.
    let mut opener = drive(&constraints, "weighing it up\n<tool_call");
    opener.fill();
    assert!(
        !opener.mask().is_allowed(byte(b'>')),
        "the call marker cannot be completed while the block is open"
    );

    let mut with_close = drive(
        &constraints,
        &format!("weighing it up\n</think>\n\n{ONE_CALL}"),
    );
    assert!(
        is_satisfied(&mut with_close),
        "reasoning, the close, the template's blank line, then the call"
    );
}

#[test]
fn an_active_reasoning_turn_requires_the_close_suffix_the_template_writes() {
    let constraints = plan(
        WEATHER,
        ToolChoice::Required,
        ReasoningIntent::On,
        InitialReasoningState::Active,
        false,
    );
    let mut session = drive(&constraints, "weighing it up\n</think>\n");
    session.fill();
    assert!(
        session.mask().is_allowed(byte(b'\n')),
        "the close suffix is `\\n\\n`, so a second newline must still be reachable"
    );
    assert!(
        !session.mask().is_allowed(byte(b'<')),
        "the call cannot start before the close suffix is complete"
    );
}

#[test]
fn an_inactive_turn_with_thinking_on_may_write_a_block_or_skip_it() {
    let constraints = plan(
        WEATHER,
        ToolChoice::Required,
        ReasoningIntent::On,
        InitialReasoningState::Inactive,
        false,
    );

    let mut skipped = drive(&constraints, ONE_CALL);
    assert!(
        is_satisfied(&mut skipped),
        "with the block already closed, the call alone is a complete turn"
    );

    let mut written = drive(
        &constraints,
        &format!("<think>\nweighing it up\n</think>\n\n{ONE_CALL}"),
    );
    assert!(
        is_satisfied(&mut written),
        "the model may still open a block of its own"
    );
}

#[test]
fn a_thinking_off_turn_carries_no_prologue() {
    let mut driven = drive(&forced_envelope(WEATHER), ONE_CALL);
    assert!(is_satisfied(&mut driven));

    let no_prologue = plan(
        WEATHER,
        ToolChoice::Required,
        ReasoningIntent::Off,
        InitialReasoningState::Inactive,
        false,
    );
    let mut opened = session(&no_prologue);
    opened.fill();
    assert!(
        !opened.mask().is_allowed(byte(b'w')),
        "with no prologue the forced call is constrained from the first byte"
    );
}

#[test]
fn tools_with_a_response_format_constrain_qwen_from_the_first_byte() {
    let spec = spec_from_json(QWEN3_5).expect("valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: STRICT_WEATHER,
            tool_choice: ToolChoice::Auto,
            response_schema: Some(r#"{"type":"object"}"#),
            parallel_tool_calls: false,
            reasoning_intent: ReasoningIntent::Off,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::Pretokenized,
            explicit_initial_state: Some(InitialReasoningState::Inactive),
        },
    )
    .expect("the front door plans both branches");

    let mut matcher = session(&constraints);
    matcher.fill();
    assert!(matcher.mask().is_allowed(byte(b'<')));
    assert!(matcher.mask().is_allowed(byte(b'{')));
    assert!(!matcher.mask().is_allowed(byte(b'z')));
    assert_eq!(matcher.try_consume_tokens(&[byte(b'{')]), 1);
    matcher.fill();
    assert!(!matcher.mask().is_allowed(byte(b'z')));
    assert!(matcher.mask().is_allowed(byte(b'"')));
}

#[test]
fn an_active_reasoning_turn_with_a_response_format_still_leaves_the_block() {
    let spec = spec_from_json(QWEN3_5).expect("valid");
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: "[]",
            tool_choice: ToolChoice::None,
            response_schema: Some(r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}"#),
            parallel_tool_calls: false,
            reasoning_intent: ReasoningIntent::On,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::Pretokenized,
            explicit_initial_state: Some(InitialReasoningState::Active),
        },
    )
    .expect("the front door plans a schema request");

    let mut session = drive(
        &constraints,
        "weighing it up\n</think>\n\n{\"answer\": \"42\"}",
    );
    assert!(is_satisfied(&mut session));
}

#[test]
fn a_text_envelope_leaves_the_gate_empty() {
    for choice in [ToolChoice::Auto, ToolChoice::Required] {
        let constraints = plan(
            WEATHER,
            choice,
            ReasoningIntent::On,
            InitialReasoningState::Active,
            false,
        );
        let gate = constraints.payload.as_ref().expect("a grammar").gate();
        assert!(
            gate.suspend_until.is_empty() && gate.trigger.is_empty(),
            "a text-delivered marker has no id to gate on"
        );
    }
}

/// One forced call to `f` whose parameter `v` has `schema`, written as the
/// template writes it.
fn one_parameter_call(schema: &str, value: &str) -> (Constraints, String) {
    let tools = format!(
        r#"[{{"type":"function","function":{{"name":"f","parameters":{{"type":"object",
        "properties":{{"v":{schema}}},"required":["v"]}}}}}}]"#
    );
    let call = format!(
        "<tool_call>\n<function=f>\n<parameter=v>\n{value}\n</parameter>\n</function>\n</tool_call>"
    );
    (forced_envelope(&tools), call)
}

#[test]
fn a_value_two_arms_could_claim_drives_every_arm() {
    for (schema, value) in [
        (r#"{"type":["string","null"]}"#, "null"),
        (r#"{"type":["string","null"]}"#, "/etc/hostname"),
        (r#"{"anyOf":[{"type":"string"},{"type":"null"}]}"#, "null"),
        (r#"{"type":["string","number"]}"#, "4172"),
        (r#"{"type":["string","number"]}"#, "wt-4172"),
    ] {
        let (constraints, call) = one_parameter_call(schema, value);
        let mut session = drive(&constraints, &call);
        assert!(is_satisfied(&mut session), "{schema} {value:?}");
    }
}

/// Plans tools beside a `response_format`, which constrains Qwen from the first
/// byte, so the call frames use the immediate opening.
fn beside_a_response_format(
    parallel: bool,
    intent: ReasoningIntent,
    state: InitialReasoningState,
) -> Constraints {
    let spec = spec_from_json(QWEN3_5).expect("valid");
    plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: STRICT_WEATHER,
            tool_choice: ToolChoice::Auto,
            response_schema: Some(r#"{"type":"object"}"#),
            parallel_tool_calls: parallel,
            reasoning_intent: intent,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::Pretokenized,
            explicit_initial_state: Some(state),
        },
    )
    .expect("the front door plans both branches")
}

/// The template ends every call with a newline. That newline must leave the turn
/// free to end: a grammar that reads it as "another call must follow" has the
/// model repeat the same call until `max_tokens`.
#[test]
fn a_call_beside_a_response_format_may_end_after_the_templates_trailing_newline() {
    let cases = [
        (ReasoningIntent::Off, InitialReasoningState::Inactive, ""),
        (
            ReasoningIntent::On,
            InitialReasoningState::Active,
            "weighing it up\n</think>\n\n",
        ),
    ];
    for (intent, state, prefix) in cases {
        let constraints = beside_a_response_format(true, intent, state);
        let mut session = drive(&constraints, &format!("{prefix}{ONE_CALL}\n"));
        assert!(
            is_satisfied(&mut session),
            "a call and its trailing newline must be able to end the turn ({intent:?})"
        );
    }
}

#[test]
fn sibling_calls_beside_a_response_format_end_after_the_templates_trailing_newline() {
    let constraints =
        beside_a_response_format(true, ReasoningIntent::Off, InitialReasoningState::Inactive);
    let second = "<tool_call>\n<function=get_weather>\n\
                  <parameter=location>\nRome\n</parameter>\n\
                  </function>\n</tool_call>";
    let mut session = drive(&constraints, &format!("{ONE_CALL}\n{second}"));
    assert!(
        is_satisfied(&mut session),
        "the second call may end the turn"
    );
    session = drive(&constraints, &format!("{ONE_CALL}\n{second}\n"));
    assert!(
        is_satisfied(&mut session),
        "the second call and its trailing newline may end the turn"
    );
}

#[test]
fn one_call_beside_a_response_format_without_parallel_calls_ends_on_the_end_tag() {
    let constraints =
        beside_a_response_format(false, ReasoningIntent::Off, InitialReasoningState::Inactive);
    let mut session = drive(&constraints, ONE_CALL);
    assert!(is_satisfied(&mut session), "the end tag may end the turn");
    session.fill();
    assert!(
        !session.mask().is_allowed(byte(b'\n')),
        "a single call has no trailing newline: the turn ends on `</tool_call>`"
    );
}

/// Nemotron's template writes `</think>` straight before an answer and
/// `</think>\n` before a call, so its document marks the newline optional: an
/// active reasoning turn may leave the block either way, into a call, prose, or
/// a response format's JSON (MXSERV-884).
#[test]
fn a_nemotron_reasoning_turn_may_leave_the_block_with_or_without_the_newline() {
    let spec = spec_from_json(NEMOTRON_3_5).expect("the shipped Nemotron spec is valid");
    let plan_nemotron = |response_schema: Option<&str>| {
        plan_constraints(
            &spec,
            &ConstraintRequest {
                tools_json: WEATHER,
                tool_choice: ToolChoice::Auto,
                response_schema,
                parallel_tool_calls: false,
                reasoning_intent: ReasoningIntent::On,
            },
            &PromptContext {
                token_ids: &[],
                origin: PromptOrigin::Pretokenized,
                explicit_initial_state: Some(InitialReasoningState::Active),
            },
        )
        .expect("the front door plans this request")
    };
    let tools = plan_nemotron(None);
    let call = ONE_CALL;
    for turn in [
        format!("weighing it up</think>\n{call}"),
        format!("weighing it up</think>\n\n\n{call}"),
        format!("weighing it up</think>{call}"),
        "weighing it up</think>The answer is 4.".to_string(),
    ] {
        let mut session = drive(&tools, &turn);
        assert!(is_satisfied(&mut session), "{turn:?} may end here");
    }
    let mut session = drive(&tools, "weighing it up</think>");
    session.fill();
    for b in *b"\n<T" {
        assert!(
            session.mask().is_allowed(byte(b)),
            "{:?} may follow the close",
            b as char
        );
    }

    let schema = r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}"#;
    let json = plan_nemotron(Some(schema));
    let mut session = drive(&json, r#"weighing it up</think>{"a": 1}"#);
    assert!(
        is_satisfied(&mut session),
        "a response format follows the close directly"
    );
}

/// Nemotron's template renders a call's history with `| string`, so the
/// model reads `None` and `False` where the call held `null` and `false`, and
/// writes them back (AGENT-920). A value that admits a null or a boolean but
/// no string admits those words too, rather than forcing a `None` the model
/// began into a digit; any other word stays refused.
#[test]
fn a_nemotron_value_admits_the_python_literals_its_history_renders() {
    let spec = spec_from_json(NEMOTRON_3_5).expect("the shipped Nemotron spec is valid");
    let tools = r#"[{"type":"function","function":{"name":"set_x","strict":true,
        "parameters":{"type":"object","properties":{
            "n":{"type":["integer","null"]},
            "b":{"type":"boolean"},
            "s":{"type":["string","null"]},
            "e":{"enum":["on",null]}},
        "required":["n","b","s","e"],"additionalProperties":false}}}]"#;
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: tools,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: false,
            reasoning_intent: ReasoningIntent::On,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::Pretokenized,
            explicit_initial_state: Some(InitialReasoningState::Active),
        },
    )
    .expect("the front door plans this request");
    let turn = |n: &str, b: &str, s: &str, e: &str| {
        format!(
            "ok</think>\n<tool_call>\n<function=set_x>\n\
             <parameter=n>\n{n}\n</parameter>\n\
             <parameter=b>\n{b}\n</parameter>\n\
             <parameter=s>\n{s}\n</parameter>\n\
             <parameter=e>\n{e}\n</parameter>\n\
             </function>\n</tool_call>"
        )
    };
    // `e`'s only string is `on`, so its `None` is admitted beside it.
    for (n, b, s, e) in [
        ("None", "False", "None", "None"),
        ("None", "True", "text", "on"),
        ("null", "false", "null", "null"),
        ("7", "true", "None", "None"),
    ] {
        let mut session = drive(&constraints, &turn(n, b, s, e));
        assert!(is_satisfied(&mut session), "{n} {b} {s} {e} may end here");
    }
    let mut session = drive(
        &constraints,
        "ok</think>\n<tool_call>\n<function=set_x>\n<parameter=n>\n",
    );
    session.fill();
    assert!(session.mask().is_allowed(byte(b'N')), "None may start");
    assert!(
        !session.mask().is_allowed(byte(b'x')),
        "another word may not"
    );
}

/// An open object's undeclared value admits any JSON value and any string,
/// so the `True` and `None` a `| string` history renders are admitted there
/// as they are for a declared value with no type.
#[test]
fn an_open_objects_undeclared_value_admits_the_python_literals() {
    let constraints = forced_envelope(
        r#"[{"type":"function","function":{"name":"ping","strict":true,
            "parameters":{"type":"object"}}}]"#,
    );
    for value in ["True", "None", "42", "text"] {
        let call = format!(
            "<tool_call>\n<function=ping>\n<parameter=Offset (°C)>\n{value}\n</parameter>\n\
             </function>\n</tool_call>"
        );
        let mut session = drive(&constraints, &call);
        assert!(is_satisfied(&mut session), "{call:?}");
    }
}
