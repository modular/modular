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

//! The shipped specs whose forced grammar takes in a reasoning the prompt left
//! open, under each forced request, against the real grammar engine: the
//! grammar holds from the first token, the reasoning close is its only exit,
//! and what follows is the forced call or answer and nothing else.
//! `laguna_grammar.rs` drives the same path on the checkpoint's own ids.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintRequest, Constraints, InitialReasoningState, PromptContext, PromptOrigin,
    ReasoningIntent, ToolChoice, plan_constraints, spec_from_json,
    specs::{DEEPSEEK_V4, DEEPSEEK_V41, GEMMA4, GLM5_3, HY_V4, LAGUNA},
};
use formatspec_engine::{GrammarRuntime, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::{Value, json};

const BYTE_BASE: u32 = 256;

const PARAMETERS: &str = r#"{"type":"object","properties":{"value":{"type":"integer"}},
    "required":["value"],"additionalProperties":false}"#;

struct Model {
    name: &'static str,
    spec: &'static str,
    /// Spellings the vocabulary carries as single tokens beyond the spec's own,
    /// in `glm_xml_marker_ids` order where the spec names their ids.
    extra_tokens: &'static [&'static str],
    /// A call to `emit` with `value` 1, as written after the reasoning close.
    call: &'static str,
}

const GLM_CALL: &str =
    "<tool_call>emit<arg_key>value</arg_key><arg_value>1</arg_value></tool_call>";

const MODELS: &[Model] = &[
    Model {
        name: "laguna",
        spec: LAGUNA,
        extra_tokens: &[],
        call: GLM_CALL,
    },
    Model {
        name: "glm5_3",
        spec: GLM5_3,
        extra_tokens: &["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"],
        call: GLM_CALL,
    },
    Model {
        name: "gemma4",
        spec: GEMMA4,
        extra_tokens: &[],
        call: "<|tool_call>call:emit{value:1}<tool_call|>",
    },
    Model {
        name: "deepseek_v4",
        spec: DEEPSEEK_V4,
        extra_tokens: &[],
        call: "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"emit\">\n\
               <｜DSML｜parameter name=\"value\" string=\"false\">1</｜DSML｜parameter>\n\
               </｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    },
    Model {
        name: "deepseek_v41",
        spec: DEEPSEEK_V41,
        extra_tokens: &[],
        call: "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"emit\">\n\
               <｜DSML｜ parameter name=\"value\" string=\"false\">1</｜DSML｜ parameter>\n\
               </｜DSML｜ invoke>\n</｜DSML｜ calls>",
    },
    Model {
        name: "hy_v4",
        spec: HY_V4,
        extra_tokens: &[
            "<arg_key:opensource>",
            "</arg_key:opensource>",
            "<arg_value:opensource>",
            "</arg_value:opensource>",
        ],
        call: "<tool_calls:opensource><tool_call:opensource>emit\
               <arg_key:opensource>value</arg_key:opensource>\
               <arg_value:opensource>1</arg_value:opensource>\
               </tool_call:opensource></tool_calls:opensource>",
    },
];

#[derive(Clone, Copy, Debug)]
enum Forced {
    Required,
    Named,
    ResponseSchema,
}

/// A spec with its marker ids moved below [`BYTE_BASE`], and the vocabulary
/// that spells them there with one token per byte above it.
struct Remapped {
    spec: Value,
    markers: Vec<(u32, String)>,
    reasoning_close: u32,
    call_open: Option<u32>,
    terminators: Vec<u32>,
}

fn remap(model: &Model) -> Remapped {
    fn walk(value: &mut Value, markers: &mut Vec<(u32, String)>) {
        match value {
            Value::Object(object) => {
                if let (Some(Value::Number(_)), Some(Value::String(text))) =
                    (object.get("id"), object.get("text"))
                {
                    let id = intern(markers, text);
                    object.insert("id".to_string(), json!(id));
                }
                object.values_mut().for_each(|v| walk(v, markers));
            }
            Value::Array(items) => items.iter_mut().for_each(|v| walk(v, markers)),
            _ => {}
        }
    }
    let mut spec: Value = serde_json::from_str(model.spec).expect("a shipped spec is JSON");
    let mut markers = Vec::new();
    walk(&mut spec, &mut markers);
    let extra: Vec<u32> = model
        .extra_tokens
        .iter()
        .map(|text| intern(&mut markers, text))
        .collect();
    if spec.get("glm_xml_marker_ids").is_some() {
        spec["glm_xml_marker_ids"] = json!(extra);
    }
    let id = |value: &Value| value["id"].as_u64().map(|id| u32::try_from(id).unwrap());
    Remapped {
        reasoning_close: id(&spec["reasoning"]["close"]).expect("the close is a token"),
        call_open: id(&spec["call"]["begin"]),
        terminators: spec["terminators"]
            .as_array()
            .expect("the spec names its terminators")
            .iter()
            .map(|t| id(t).expect("a terminator is a token"))
            .collect(),
        spec,
        markers,
    }
}

fn intern(markers: &mut Vec<(u32, String)>, text: &str) -> u32 {
    if let Some((id, _)) = markers.iter().find(|(_, t)| t == text) {
        return *id;
    }
    let id = u32::try_from(markers.len()).unwrap() + 1;
    assert!(id < BYTE_BASE);
    markers.push((id, text.to_string()));
    id
}

impl Remapped {
    fn vocab(&self) -> VocabInfo {
        let mut encoded: Vec<Vec<u8>> = (0..BYTE_BASE)
            .map(|id| format!("<unused{id}>").into_bytes())
            .collect();
        for (id, text) in &self.markers {
            encoded[*id as usize] = text.as_bytes().to_vec();
        }
        encoded.extend((0u16..256).map(|byte| vec![byte as u8]));
        VocabInfo {
            encoded_vocab: encoded,
            vocab_size: VocabSize(BYTE_BASE + 256),
            eos_token_ids: self.terminators.iter().copied().map(TokenId).collect(),
            specials: Vec::new(),
        }
    }

    /// Spells `text` with a marker token wherever one matches, else by bytes.
    fn tokens(&self, text: &str) -> Vec<TokenId> {
        let mut out = Vec::new();
        let mut rest = text.as_bytes();
        while let Some(&first) = rest.first() {
            let marker = self
                .markers
                .iter()
                .filter(|(_, m)| rest.starts_with(m.as_bytes()))
                .max_by_key(|(_, m)| m.len());
            if let Some((id, m)) = marker {
                out.push(TokenId(*id));
                rest = &rest[m.len()..];
            } else {
                out.push(TokenId(BYTE_BASE + u32::from(first)));
                rest = &rest[1..];
            }
        }
        out
    }

    fn plan(&self, forced: Forced) -> Constraints {
        let spec = spec_from_json(&self.spec.to_string()).expect("the remapped spec is valid");
        let tools = json!([{"type": "function", "function": {
            "name": "emit",
            "parameters": serde_json::from_str::<Value>(PARAMETERS).unwrap(),
            "strict": true,
        }}])
        .to_string();
        let (tools_json, tool_choice, response_schema) = match forced {
            Forced::Required => (tools.as_str(), ToolChoice::Required, None),
            Forced::Named => (tools.as_str(), ToolChoice::Named("emit".into()), None),
            Forced::ResponseSchema => ("[]", ToolChoice::Auto, Some(PARAMETERS)),
        };
        plan_constraints(
            &spec,
            &ConstraintRequest {
                tools_json,
                tool_choice,
                response_schema,
                parallel_tool_calls: true,
                reasoning_intent: ReasoningIntent::On,
            },
            &PromptContext {
                token_ids: &[],
                origin: PromptOrigin::CertifiedTemplate,
                explicit_initial_state: None,
            },
        )
        .expect("the front door plans this request")
    }
}

/// Feeds `tokens` through the plan's grammar, each one checked against the
/// mask first, then reports whether `next` is allowed.
fn allowed_after(
    vocab: &VocabInfo,
    constraints: &Constraints,
    tokens: &[TokenId],
    next: TokenId,
) -> bool {
    let backend = XgrammarBackend::try_new(vocab).expect("the vocab builds a backend");
    let payload = constraints
        .payload
        .as_ref()
        .expect("a forced request carries a grammar");
    let mut session = GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .expect("the fold's grammar is admitted");
    for &token in tokens {
        session.fill();
        assert!(
            session.mask().is_allowed(token),
            "the grammar forbids {token:?} in {tokens:?}"
        );
        assert_eq!(session.try_consume_tokens(&[token]), 1);
    }
    session.fill();
    session.mask().is_allowed(next)
}

#[test]
fn a_forced_request_cannot_leave_the_grammar_through_open_reasoning() {
    for model in MODELS {
        let remapped = remap(model);
        let vocab = remapped.vocab();
        for forced in [Forced::Required, Forced::Named, Forced::ResponseSchema] {
            let case = format!("{} {forced:?}", model.name);
            let constraints = remapped.plan(forced);
            assert_eq!(
                constraints.seed.initial_state,
                InitialReasoningState::Active,
                "{case}: the turn resumes inside reasoning"
            );
            let gate = constraints.payload.as_ref().expect("a grammar").gate();
            assert!(gate.is_immediate(), "{case}: no gate, got {gate:?}");

            let thought = remapped.tokens("I will call emit.");
            // Without tools a call opener in the reasoning is only text.
            let call_open = remapped
                .call_open
                .filter(|_| !matches!(forced, Forced::ResponseSchema));
            let exits = remapped.terminators.iter().chain(&call_open);
            for &exit in exits {
                assert!(
                    !allowed_after(&vocab, &constraints, &thought, TokenId(exit)),
                    "{case}: token {exit} leaves the reasoning before its close"
                );
            }

            let mut answer = thought;
            answer.push(TokenId(remapped.reasoning_close));
            answer.extend(remapped.tokens(match forced {
                Forced::ResponseSchema => r#"{"value":1}"#,
                Forced::Required | Forced::Named => model.call,
            }));
            let byte_x = TokenId(BYTE_BASE + u32::from(b'x'));
            assert!(
                !allowed_after(&vocab, &constraints, &answer, byte_x),
                "{case}: no text after the forced answer"
            );
            assert!(
                allowed_after(
                    &vocab,
                    &constraints,
                    &answer,
                    TokenId(remapped.terminators[0])
                ),
                "{case}: the turn may end"
            );
            if let (Forced::Named, Some(open)) = (forced, remapped.call_open) {
                assert!(
                    !allowed_after(&vocab, &constraints, &answer, TokenId(open)),
                    "{case}: a named call is made once"
                );
            }
        }
    }
}
