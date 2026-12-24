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

//! Compiles the shipped Inkling grammars with the real backend and feeds them
//! one token at a time. The vocabulary is single bytes plus the `special`
//! markers, so the model can write a marker only where the grammar names its id.
//!
//! The cases follow the chat template's turn:
//!
//! - `<|message_model|>` opens each message. The generation prompt supplies the
//!   first one.
//! - A call message is
//!   `NAME<|content_invoke_tool_json|>{"name":NAME,"args":ARGS}<|end_message|>`.
//! - Assistant text is a message before the calls.

#![cfg(feature = "xgrammar-e2e")]

use std::{collections::BTreeSet, sync::Arc};

use formatspec::{
    ConstraintRequest, Constraints, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice,
    spec_from_json, specs::INKLING, testing::plan_holding_schemas,
};
use formatspec_engine::{GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::{Value, json};

const MESSAGE_MODEL: (u32, &str) = (200_001, "<|message_model|>");
const TEXT: (u32, &str) = (200_004, "<|content_text|>");
const STOP: (u32, &str) = (200_006, "<|content_model_end_sampling|>");
const THINKING: (u32, &str) = (200_008, "<|content_thinking|>");
const END_MESSAGE: (u32, &str) = (200_010, "<|end_message|>");
const INVOKE: (u32, &str) = (200_049, "<|content_invoke_tool_json|>");
const MARKERS: [(u32, &str); 6] = [MESSAGE_MODEL, TEXT, STOP, THINKING, END_MESSAGE, INVOKE];
const VOCAB: u32 = 200_064;

fn vocab() -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = vec![Vec::new(); VOCAB as usize];
    for byte in 0u16..256 {
        encoded[usize::from(byte)] = vec![byte as u8];
    }
    for (id, text) in MARKERS {
        encoded[id as usize] = text.as_bytes().to_vec();
    }
    VocabInfo {
        vocab_size: VocabSize(VOCAB),
        encoded_vocab: encoded,
        eos_token_ids: vec![TokenId(STOP.0)],
        specials: MARKERS
            .iter()
            .map(|&(id, text)| (TokenId(id), text.as_bytes().to_vec()))
            .collect(),
    }
}

fn tool(name: &str, parameters: &Value) -> Value {
    json!({"type": "function", "function": {"name": name, "parameters": parameters}})
}

fn object(properties: &Value, required: &[&str]) -> Value {
    json!({"type": "object", "properties": properties, "required": required})
}

fn unit_enum() -> Value {
    object(
        &json!({"unit": {"type": "string", "enum": ["c", "f"]}}),
        &["unit"],
    )
}

/// The request settings other than tool choice: reasoning intent,
/// `response_format` schema and the end of the generation prompt.
struct Request<'a> {
    reasoning: ReasoningIntent,
    schema: Option<&'a str>,
    prompt: &'a [u32],
}

impl Default for Request<'_> {
    fn default() -> Self {
        Request {
            reasoning: ReasoningIntent::Unspecified,
            schema: None,
            prompt: &[],
        }
    }
}

fn plan(tools: &[Value], tool_choice: ToolChoice, request: &Request<'_>) -> Constraints {
    let spec = spec_from_json(INKLING).expect("the shipped Inkling spec is valid");
    plan_holding_schemas(
        &spec,
        &ConstraintRequest {
            tools_json: &Value::Array(tools.to_vec()).to_string(),
            tool_choice,
            response_schema: request.schema,
            parallel_tool_calls: true,
            reasoning_intent: request.reasoning,
        },
        &PromptContext {
            token_ids: request.prompt,
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request")
}

/// A matcher session and the generation fed to it so far.
struct Turn(MatcherSession);

impl Turn {
    fn new(tools: &[Value], tool_choice: ToolChoice) -> Self {
        Self::planned(tools, tool_choice, &Request::default())
    }

    fn planned(tools: &[Value], tool_choice: ToolChoice, request: &Request<'_>) -> Self {
        let constraints = plan(tools, tool_choice, request);
        let payload = constraints
            .payload
            .as_ref()
            .expect("tools or a schema need a grammar");
        let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
        Turn(
            GrammarRuntime::new(Arc::new(backend))
                .admit(payload)
                .expect("the fold's grammar is admitted"),
        )
    }

    fn allowed(&mut self) -> BTreeSet<u32> {
        self.0.fill();
        (0..VOCAB)
            .filter(|&id| self.0.mask().is_allowed(TokenId(id)))
            .collect()
    }

    fn allows(&mut self, id: u32) -> bool {
        self.0.fill();
        self.0.error().is_none() && self.0.mask().is_allowed(TokenId(id))
    }

    /// Feeds `text`: each marker spelling as its token, and each other byte as
    /// one token. Returns false at the first token that the grammar masks.
    fn feed(&mut self, text: &str) -> bool {
        let mut rest = text;
        while let Some(first) = rest.bytes().next() {
            let (id, len) = MARKERS
                .iter()
                .find(|(_, spelling)| rest.starts_with(spelling))
                .map_or((u32::from(first), 1), |&(id, spelling)| {
                    (id, spelling.len())
                });
            if !self.allows(id) {
                return false;
            }
            assert_eq!(self.0.try_consume_tokens(&[TokenId(id)]), 1);
            rest = &rest[len..];
        }
        true
    }
}

fn opened(name: &str) -> String {
    format!(r#"{name}{}{{"name":"{name}","args":"#, INVOKE.1)
}

fn call(name: &str, args: &str) -> String {
    format!("{}{args}}}{}", opened(name), END_MESSAGE.1)
}

/// A closed thinking message and the opener of the next message.
fn thought() -> String {
    format!(
        "{}weighing it{}{}",
        THINKING.1, END_MESSAGE.1, MESSAGE_MODEL.1
    )
}

const ANSWER_SCHEMA: &str =
    r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}"#;

/// A closed text message and the opener of the next message.
fn remark() -> String {
    format!(
        "{}I will check.{}{}",
        TEXT.1, END_MESSAGE.1, MESSAGE_MODEL.1
    )
}

/// A `response_format` answer as the body of a text message.
fn answer() -> String {
    format!(r#"{}{{"answer":"42"}}{}"#, TEXT.1, END_MESSAGE.1)
}

#[test]
fn an_auto_turn_is_free_until_the_call_marker_then_tight() {
    let mut turn = Turn::new(&[tool("get_weather", &unit_enum())], ToolChoice::Auto);
    assert!(turn.allowed().len() > 200);
    assert!(turn.feed(INVOKE.1));
    assert_eq!(turn.allowed(), BTreeSet::from([u32::from(b'{')]));
}

/// Enforcement stays on, so the grammar must accept what comes after a call:
/// the next message opener and the turn's stop.
#[test]
fn an_auto_turn_is_free_again_after_a_call() {
    let mut turn = Turn::new(&[tool("get_weather", &unit_enum())], ToolChoice::Auto);
    assert!(turn.feed(&call("get_weather", r#"{"unit":"c"}"#)));
    assert!(turn.allows(MESSAGE_MODEL.0));
    assert!(turn.allows(STOP.0));
    assert!(turn.feed(MESSAGE_MODEL.1));
    assert!(turn.feed(&call("get_weather", r#"{"unit":"f"}"#)));
}

#[test]
fn the_payload_name_selects_the_arguments_schema() {
    let tools = [
        tool("a", &object(&json!({"x": {"type": "integer"}}), &["x"])),
        tool("b", &object(&json!({"y": {"type": "string"}}), &["y"])),
    ];
    let mut right = Turn::new(&tools, ToolChoice::Auto);
    assert!(right.feed(&call("a", r#"{"x":1}"#)));

    let mut crossed = Turn::new(&tools, ToolChoice::Auto);
    assert!(crossed.feed(&opened("a")));
    assert!(!crossed.feed(r#"{"y""#));

    let mut undeclared = Turn::new(&tools, ToolChoice::Auto);
    assert!(undeclared.feed(&format!(r#"x{}{{"name":""#, INVOKE.1)));
    assert!(!undeclared.feed("wrong"));
}

#[test]
fn a_closed_payload_admits_only_the_message_end() {
    let mut turn = Turn::new(&[tool("get_weather", &unit_enum())], ToolChoice::Auto);
    assert!(turn.feed(&format!("{}{}", opened("get_weather"), r#"{"unit":"c"}}"#)));
    assert_eq!(turn.allowed(), BTreeSet::from([END_MESSAGE.0]));
}

/// The spec is `compact`, so the arguments accept no whitespace between
/// tokens. A free-form object accepts more than one compact pair.
#[test]
fn argument_whitespace_is_forbidden_as_the_template_writes_it() {
    let mut turn = Turn::new(&[tool("get_weather", &unit_enum())], ToolChoice::Auto);
    assert!(turn.feed(&format!("{}{}", opened("get_weather"), r#"{"unit":"#)));
    assert!(!turn.allows(u32::from(b' ')));
    assert!(!turn.allows(u32::from(b'\n')));

    let free = [tool(
        "configure",
        &object(&json!({"limits": {"type": "object"}}), &["limits"]),
    )];
    let mut turn = Turn::new(&free, ToolChoice::Auto);
    assert!(turn.feed(&format!(
        "{}{}",
        opened("configure"),
        r#"{"limits":{"cpu":2,"memory":4}}"#
    )));
    let mut turn = Turn::new(&free, ToolChoice::Auto);
    assert!(turn.feed(&format!(
        "{}{}",
        opened("configure"),
        r#"{"limits":{"cpu":2"#
    )));
    assert!(!turn.allows(u32::from(b' ')));
    assert!(!turn.allows(u32::from(b'\n')));
}

#[test]
fn a_required_turn_pins_the_bare_name_to_a_declared_tool() {
    let mut turn = Turn::new(&[tool("get_weather", &unit_enum())], ToolChoice::Required);
    assert!(turn.feed("get_weath"));
    assert!(!turn.allows(u32::from(b'z')));
}

#[test]
fn a_required_turn_cannot_end_without_a_call() {
    let mut turn = Turn::new(&[tool("get_weather", &unit_enum())], ToolChoice::Required);
    assert!(!turn.allows(STOP.0));
}

/// The order is thinking, then text, then calls. The prompt supplies the first
/// opener, so a turn with no thinking and no text starts with the name.
#[test]
fn a_required_turn_admits_its_thinking_and_text_messages_before_the_call() {
    let tools = [tool("get_weather", &unit_enum())];
    let calls = call("get_weather", r#"{"unit":"c"}"#);
    for prefix in [
        String::new(),
        thought(),
        remark(),
        format!("{}{}", thought(), remark()),
    ] {
        let mut turn = Turn::new(&tools, ToolChoice::Required);
        assert!(
            turn.feed(&format!("{prefix}{calls}")),
            "rejected {prefix:?}"
        );
    }

    let mut thinking = Turn::new(&tools, ToolChoice::Required);
    assert!(thinking.feed(&format!("{}weighing it{}", THINKING.1, END_MESSAGE.1)));
    assert!(!thinking.allows(STOP.0), "talking is not calling");

    let mut talking = Turn::new(&tools, ToolChoice::Required);
    assert!(talking.feed(&remark()));
    assert!(
        !talking.allows(TEXT.0),
        "a second text message would hold off the call"
    );
}

/// A message after another message starts with the opener. The first message
/// of the turn does not, because the prompt supplies its opener.
#[test]
fn a_forced_turn_opens_a_message_only_after_a_message() {
    let tools = [tool("get_weather", &unit_enum())];
    let closed_thought = format!("{}weighing it{}", THINKING.1, END_MESSAGE.1);
    let closed_remark = format!("{}I will check.{}", TEXT.1, END_MESSAGE.1);
    for choice in [
        ToolChoice::Required,
        ToolChoice::Named("get_weather".into()),
    ] {
        let mut turn = Turn::new(&tools, choice.clone());
        assert!(!turn.allows(MESSAGE_MODEL.0), "{choice:?}: turn start");

        for closed in [&closed_thought, &closed_remark] {
            let mut turn = Turn::new(&tools, choice.clone());
            assert!(turn.feed(closed), "{choice:?}");
            assert!(turn.allows(MESSAGE_MODEL.0), "{choice:?} after {closed:?}");
            assert!(!turn.allows(u32::from(b'g')), "{choice:?} after {closed:?}");
            assert!(!turn.allows(TEXT.0), "{choice:?} after {closed:?}");
        }
    }

    let request = Request {
        schema: Some(ANSWER_SCHEMA),
        ..Request::default()
    };
    let mut turn = Turn::planned(&[], ToolChoice::Auto, &request);
    assert!(!turn.allows(MESSAGE_MODEL.0), "answer at turn start");
    assert!(turn.feed(&closed_thought));
    assert!(!turn.allows(TEXT.0), "answer after a thought");
    assert!(turn.allows(MESSAGE_MODEL.0), "answer after a thought");

    let open = Request {
        prompt: &[MESSAGE_MODEL.0, THINKING.0, 11],
        ..Request::default()
    };
    let mut turn = Turn::planned(&tools, ToolChoice::Required, &open);
    assert!(turn.feed(&format!("still weighing{}", END_MESSAGE.1)));
    assert!(!turn.allows(u32::from(b'g')), "after the prompted thought");
    assert!(turn.allows(MESSAGE_MODEL.0), "after the prompted thought");
}

/// A full assistant turn with a thinking message, a text message and two
/// calls, from the token after the prompt's opener.
#[test]
fn a_required_turn_admits_the_template_rendered_turn() {
    let mut turn = Turn::new(&[tool("get_weather", &unit_enum())], ToolChoice::Required);
    assert!(turn.feed(&format!(
        "{}{}{}{}{}{}",
        thought(),
        remark(),
        call("get_weather", r#"{"unit":"c"}"#),
        MESSAGE_MODEL.1,
        call("get_weather", r#"{"unit":"f"}"#),
        STOP.1,
    )));
}

#[test]
fn a_thinking_message_body_cannot_reach_the_call() {
    let mut turn = Turn::new(&[tool("get_weather", &unit_enum())], ToolChoice::Required);
    assert!(turn.feed(&format!("{}weighing", THINKING.1)));
    let markers: BTreeSet<u32> = turn
        .allowed()
        .into_iter()
        .filter(|id| MARKERS.iter().any(|(marker, _)| marker == id))
        .collect();
    assert_eq!(markers, BTreeSet::from([END_MESSAGE.0]));
}

#[test]
fn a_required_run_of_calls_opens_each_later_one_with_a_message() {
    let mut turn = Turn::new(&[tool("get_weather", &unit_enum())], ToolChoice::Required);
    assert!(turn.feed(&call("get_weather", r#"{"unit":"c"}"#)));
    assert!(turn.allows(MESSAGE_MODEL.0));
    assert!(!turn.allows(INVOKE.0));
    assert!(!turn.allows(u32::from(b'g')));
    assert!(turn.feed(&format!(
        "{}{}",
        MESSAGE_MODEL.1,
        call("get_weather", r#"{"unit":"f"}"#)
    )));
}

#[test]
fn a_named_choice_admits_exactly_one_call_to_that_tool() {
    let tools = [
        tool("a", &object(&json!({"x": {"type": "integer"}}), &["x"])),
        tool("b", &object(&json!({"y": {"type": "string"}}), &["y"])),
    ];
    let mut turn = Turn::new(&tools, ToolChoice::Named("a".to_string()));
    assert!(turn.feed(&call("a", r#"{"x":1}"#)));
    assert!(!turn.allows(MESSAGE_MODEL.0));

    let mut other = Turn::new(&tools, ToolChoice::Named("a".to_string()));
    assert!(!other.feed("b"));
}

/// With reasoning off, there is no thinking message. The forced call starts
/// with the bare name, not with the call marker.
#[test]
fn a_forced_call_with_reasoning_off_opens_on_the_bare_name() {
    let tools = [tool("get_weather", &unit_enum())];
    let off = Request {
        reasoning: ReasoningIntent::Off,
        ..Request::default()
    };
    for choice in [
        ToolChoice::Required,
        ToolChoice::Named("get_weather".into()),
    ] {
        let mut turn = Turn::planned(&tools, choice.clone(), &off);
        assert!(turn.allows(u32::from(b'g')), "{choice:?}");
        assert!(!turn.allows(INVOKE.0), "{choice:?}");
        assert!(!turn.allows(THINKING.0), "{choice:?}: reasoning is off");
        assert!(
            turn.feed(&call("get_weather", r#"{"unit":"c"}"#)),
            "{choice:?}"
        );
        assert!(turn.allows(STOP.0), "{choice:?}");

        let mut turn = Turn::planned(&tools, choice.clone(), &off);
        assert!(!turn.feed("hello"), "{choice:?}: talking is not calling");
    }
}

/// A prompt that ends inside a thinking message does not suspend until the
/// close, because the close id also ends a call. The grammar includes the rest
/// of the message, and the forced call starts with the next message.
#[test]
fn a_forced_call_after_a_prompted_thinking_message_opens_with_a_message() {
    let tools = [tool("get_weather", &unit_enum())];
    let request = Request {
        prompt: &[MESSAGE_MODEL.0, THINKING.0, 11],
        ..Request::default()
    };
    for choice in [
        ToolChoice::Required,
        ToolChoice::Named("get_weather".into()),
    ] {
        let constraints = plan(&tools, choice.clone(), &request);
        let Some(formatspec_wire::GrammarPayload::Xgrammar { gate, .. }) = &constraints.payload
        else {
            panic!("tools need a grammar");
        };
        assert!(gate.suspend_until.is_empty(), "{choice:?}");

        let mut turn = Turn::planned(&tools, choice.clone(), &request);
        assert!(turn.feed("still weighing"), "{choice:?}");
        assert!(
            !turn.allows(INVOKE.0),
            "{choice:?}: no call from the thought"
        );
        assert!(
            turn.feed(&format!(
                "{}{}{}",
                END_MESSAGE.1,
                MESSAGE_MODEL.1,
                call("get_weather", r#"{"unit":"c"}"#)
            )),
            "{choice:?}"
        );
        assert!(
            turn.allows(STOP.0),
            "{choice:?}: one call answers the choice"
        );
    }
}

/// A `response_format` answer is the body of a text message, after an
/// optional thinking message. Bare JSON is refused.
#[test]
fn a_schema_answer_is_a_text_message() {
    for reasoning in [ReasoningIntent::Unspecified, ReasoningIntent::On] {
        let request = Request {
            reasoning,
            schema: Some(ANSWER_SCHEMA),
            ..Request::default()
        };
        let mut turn = Turn::planned(&[], ToolChoice::Auto, &request);
        assert!(!turn.allows(u32::from(b'{')), "{reasoning:?}");
        assert!(turn.feed(&answer()), "{reasoning:?}");
        assert!(turn.allows(STOP.0), "{reasoning:?}");

        let mut turn = Turn::planned(&[], ToolChoice::Auto, &request);
        assert!(
            turn.feed(&format!("{}{}", thought(), answer())),
            "{reasoning:?}"
        );
        assert!(turn.allows(STOP.0), "{reasoning:?}");

        let mut turn = Turn::planned(&[], ToolChoice::Auto, &request);
        assert!(turn.feed(&format!(r#"{}{{"answer":"#, TEXT.1)));
        assert!(
            !turn.allows(u32::from(b'4')),
            "{reasoning:?}: the body is held to the schema"
        );
    }

    let off = Request {
        reasoning: ReasoningIntent::Off,
        schema: Some(ANSWER_SCHEMA),
        ..Request::default()
    };
    let mut turn = Turn::planned(&[], ToolChoice::Auto, &off);
    assert!(!turn.allows(THINKING.0));
    assert!(turn.feed(&answer()));
    assert!(turn.allows(STOP.0));
}

/// With tools and a `response_format`, the turn is the framed answer or a
/// forced call. A thinking message can come before either. No free text can
/// come before the call, because that text would bypass the schema.
#[test]
fn a_schema_answer_beside_tools_keeps_both_branches() {
    let mut strict = tool("get_weather", &unit_enum());
    strict["function"]["strict"] = json!(true);
    let tools = [strict];
    let request = Request {
        schema: Some(ANSWER_SCHEMA),
        ..Request::default()
    };
    for prefix in [String::new(), thought()] {
        let mut turn = Turn::planned(&tools, ToolChoice::Auto, &request);
        assert!(!turn.allows(u32::from(b'{')), "{prefix:?}");
        assert!(turn.feed(&format!("{prefix}{}", answer())), "{prefix:?}");
        assert!(turn.allows(STOP.0), "{prefix:?}");

        let mut turn = Turn::planned(&tools, ToolChoice::Auto, &request);
        assert!(
            turn.feed(&format!(
                "{prefix}{}",
                call("get_weather", r#"{"unit":"c"}"#)
            )),
            "{prefix:?}"
        );
        assert!(turn.allows(STOP.0), "{prefix:?}");

        let mut turn = Turn::planned(&tools, ToolChoice::Auto, &request);
        assert!(turn.feed(&format!("{prefix}{}", TEXT.1)), "{prefix:?}");
        assert!(!turn.allows(u32::from(b'I')), "{prefix:?}");
    }
}
