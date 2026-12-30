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
//! The chat-template parity gate for Mistral Large 4, against two references:
//!
//! * Python transformers 5.2.0 renders the vendored checkpoint template for
//!   the text conversations (system prompt, multi-turn, aggregation, model
//!   settings, reasoning, refusals) -- byte-identical prompt text, and ids
//!   that re-encode that text exactly.
//! * mistral_common 1.12.0 InstructTokenizerV15 over the checkpoint
//!   tekken.json for the tool-call and tool-result conversations -- identical
//!   token ids, which is what the reference engines serve.
//!
//! Regenerate with testdata/oracle/gen_mistral_large4_chat_goldens.py.

use serde::Deserialize;
use serde_json::{Map, Value};

use super::vendored;
use crate::{
    ChatTokenizer,
    cache::Config,
    dispatch::Family,
    raw::{RawContent, RawMessage, RawToolCall},
};

// Rendered by Python transformers 5.2.0 / jinja2 3.1.6 (text cases) and by
// mistral-common 1.12.0 InstructTokenizerV15 (tool cases), independently of
// minijinja and of this crate.
const GOLDENS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/mistral_large4_chat_renders.json"
));

#[derive(Deserialize)]
struct Case {
    name: String,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    add_generation_prompt: bool,
    kwargs: Map<String, Value>,
    rendered: Option<String>,
    mc_ids: Option<Vec<u32>>,
}

fn cases() -> Vec<Case> {
    serde_json::from_str(GOLDENS).expect("valid chat goldens")
}

/// The message dicts deserialize into the owned `Message` the pyo3 entry
/// points accept, whose `FunctionCallInput` decodes tool-call arguments the
/// way ingress does: a JSON string to its value, a mapping as-is, null and
/// empty to `{}`.
fn owned_messages(values: &[Value]) -> Vec<super::Message> {
    serde_json::from_value(Value::Array(values.to_vec())).expect("messages deserialize")
}

/// Every case, once uncached and once with the whole-prompt cache warm, so a
/// hit serves what a miss rendered.
#[test]
fn chat_cases_match_both_references_with_and_without_cache() {
    let mut encoders = [
        vendored(Config::default()),
        vendored(Config {
            enable_cache: false,
            ..Config::default()
        }),
    ];
    let core = tokenizer_core::families::mistral_large4::mistral_large4();

    let mut rendered_cases = 0usize;
    let mut mc_cases = 0usize;
    let mut refusals = 0usize;
    for case in cases() {
        let messages = owned_messages(&case.messages);
        let tools = case.tools.as_deref().filter(|t| !t.is_empty());
        let kwargs = (!case.kwargs.is_empty()).then_some(&case.kwargs);
        for encoder in &mut encoders {
            let encoded =
                encoder.encode_messages(&messages, tools, case.add_generation_prompt, kwargs);
            if let Some(expected) = &case.rendered {
                let ids = encoded.expect("the reference rendered this case");
                let text = core.decode_result(&ids, false).into_string();
                assert_eq!(
                    text, *expected,
                    "{}: rendered prompt diverged from Python jinja",
                    case.name
                );
                assert_eq!(
                    ids,
                    core.encode(expected, None),
                    "{}: ids are not the ids of the rendered prompt",
                    case.name
                );
            } else if let Some(expected) = &case.mc_ids {
                let ids = encoded.expect("mistral_common rendered this case");
                assert_eq!(
                    ids, *expected,
                    "{}: ids diverged from mistral_common InstructTokenizerV15",
                    case.name
                );
            } else {
                assert!(
                    encoded.is_err(),
                    "{}: the reference refused this case, so the fast path must too: {:?}",
                    case.name,
                    encoded.unwrap()
                );
            }
        }
        if case.rendered.is_some() {
            rendered_cases += 1;
        } else if case.mc_ids.is_some() {
            mc_cases += 1;
        } else {
            refusals += 1;
        }
    }
    assert!(
        rendered_cases + mc_cases + refusals >= 20
            && rendered_cases >= 10
            && mc_cases >= 5
            && refusals >= 5,
        "expected the full goldens set, got {rendered_cases} rendered, {mc_cases} tool, {refusals} refusals"
    );
}

/// The borrowed wire path, where OpenAI sends tool-call arguments as a JSON
/// string: the same conversation the golden above pins, through
/// `encode_chat` with string arguments, must land on the same mistral_common
/// ids.
#[test]
fn the_wire_path_with_string_arguments_matches_mistral_common() {
    let expected: Vec<u32> = cases()
        .into_iter()
        .find(|c| c.name == "call_string_arguments")
        .and_then(|c| c.mc_ids)
        .expect("the string-arguments golden");
    let mut encoder = vendored(Config::default());
    let call = RawToolCall {
        id: Some("c0"),
        name: Some("lookup"),
        args: Some(r#"{"q":"compact string"}"#),
    };
    let messages = [
        RawMessage {
            role: "user",
            content: Some(RawContent::Text("question")),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        },
        RawMessage {
            role: "assistant",
            content: Some(RawContent::Text("")),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![call],
        },
        RawMessage {
            role: "tool",
            content: Some(RawContent::Text("found")),
            name: None,
            reasoning_content: None,
            tool_call_id: Some("c0"),
            tool_calls: Vec::new(),
        },
    ];
    let tool = serde_json::from_value::<Value>(serde_json::json!({
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look things up.",
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
        },
    }))
    .expect("tool json");
    let ids = encoder
        .encode_chat(&messages, Some(&[tool]), true, None)
        .expect("the wire path renders");
    assert_eq!(ids, expected);
}

/// The dispatcher routes both Large 4 repos to this framing, and nothing else
/// Mistral ships lands here.
#[test]
fn the_framing_is_what_dispatch_routes_to() {
    for model in [
        "mistralai/Mistral-Large-4-1T-A52B",
        "mistralai/Mistral-Large-4-1T-A52B-NVFP4",
    ] {
        assert_eq!(Family::detect(model), Family::MistralLarge4, "{model}");
    }
    for model in [
        "mistralai/Mistral-Small-4-119B-2603",
        "mistralai/Mistral-Large-3-675B-Instruct-2512",
        "mistralai/Mistral-7B-Instruct-v0.2",
        "mistralai/Mistral-Nemo-Instruct-2407",
    ] {
        assert_eq!(Family::detect(model), Family::Universal, "{model}");
    }
}

/// Universal resolves the NVFP4 release, which ships weights only, from the
/// base repo. Only that repo id is redirected: a same-named requant in another
/// org keeps its own repo, where its own tokenizer files are.
#[test]
fn the_nvfp4_release_resolves_its_artifacts_from_the_base_repo() {
    let base = "mistralai/Mistral-Large-4-1T-A52B";
    let nvfp4 = "mistralai/Mistral-Large-4-1T-A52B-NVFP4";
    assert_eq!(
        tokenizer_core::families::checkpoints::artifact_repo(nvfp4),
        base
    );
    assert_eq!(
        tokenizer_core::families::checkpoints::artifact_repo(base),
        base
    );
    let requant = "acme/Mistral-Large-4-1T-A52B-NVFP4";
    assert_eq!(
        tokenizer_core::families::checkpoints::artifact_repo(requant),
        requant
    );
}
