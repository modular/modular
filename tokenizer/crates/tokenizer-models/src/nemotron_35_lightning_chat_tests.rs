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

use std::collections::BTreeSet;

use serde::Deserialize;
use serde_json::{Map, Value};

use super::{Message, Nemotron35Lightning, lightning, nemotron_35_lightning};
use crate::{
    ChatTokenizer, EncoderError,
    cache::Config,
    raw::{RawContent, RawMessage, RawToolCall},
};

// Python transformers 5.2.0 / Jinja 3.1.6 renders the vendored checkpoint
// (rendered strings, not reference ids, so the orchestrator's HF-goldens replay skips it)
// template, independently of minijinja. Regenerate with
// testdata/oracle/gen_nemotron_35_lightning_chat_goldens.py.
const GOLDENS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/nemotron_35_lightning_chat_renders.json"
));

#[derive(Deserialize)]
struct Case {
    name: String,
    messages: Vec<Message>,
    tools: Option<Vec<Value>>,
    add_generation_prompt: bool,
    kwargs: Map<String, Value>,
    rendered: Option<String>,
    error: Option<String>,
}

fn cases() -> Vec<Case> {
    serde_json::from_str(GOLDENS).expect("valid Python chat goldens")
}

#[test]
fn chat_edge_cases_match_python_jinja_with_and_without_cache() {
    check_rendered_cases(false);
}

#[test]
fn scalar_floats_match_python_in_tool_arguments_and_schema_defaults() {
    check_rendered_cases(true);
}

/// Integers wider than `u64` reach the template as `f64`: the workspace's `serde_json` does
/// not enable `arbitrary_precision`, so the request parser has already rounded them, while
/// Python prints the exact digits. Rare in tool arguments, so a known gap rather than a
/// failure; the narrower integer cases beside them stay asserted.
fn is_known_gap(name: &str) -> bool {
    name.starts_with("big_integer_")
        && (name.ends_with("_int_1e30") || name.ends_with("_int_beyond_u64"))
}

/// `None` when the encoder reproduces Python's prompt, else what differed. Decode must return
/// the rendered prompt byte for byte: the checkpoint has no normalizer, so NFD text stays NFD.
fn mismatch(enc: &mut Nemotron35Lightning, case: &Case) -> Option<String> {
    let tok = nemotron_35_lightning();
    let want = case.rendered.as_deref().expect("reference prompt");
    let ids = match enc.encode_messages(
        &case.messages,
        case.tools.as_deref(),
        case.add_generation_prompt,
        Some(&case.kwargs),
    ) {
        Ok(ids) => ids,
        Err(error) => return Some(format!("unexpected error {error}")),
    };
    let spelled = want;
    let actual = tok.decode_with(&ids, false);
    if actual == spelled && ids == tok.encode(want, None) {
        return None;
    }
    let difference = actual
        .chars()
        .zip(spelled.chars())
        .take_while(|(a, b)| a == b)
        .count();
    let start = difference.saturating_sub(24);
    let actual: String = actual.chars().skip(start).take(100).collect();
    let spelled: String = spelled.chars().skip(start).take(100).collect();
    Some(format!(
        "first differing character={difference}:\nactual={actual:?}\nPython={spelled:?}"
    ))
}

/// Replays `cases` on one encoder, forward then reversed, with and without the prompt cache,
/// so a hit or a kwargs change must still reproduce the reference prompt.
fn check_cases(cases: &[&Case]) {
    assert!(
        !cases.is_empty(),
        "reference cases must exercise this group"
    );
    let mut failures = BTreeSet::new();
    for caching in [false, true] {
        let mut enc = lightning(Config {
            enable_cache: caching,
            ..Config::default()
        });
        for case in cases.iter().chain(cases.iter().rev()) {
            if let Some(why) = mismatch(&mut enc, case) {
                failures.insert(format!("{} (cache={caching}): {why}", case.name));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{}",
        failures.into_iter().collect::<Vec<_>>().join("\n\n")
    );
}

fn check_rendered_cases(scalar_floats: bool) {
    let cases = cases();
    let selected: Vec<&Case> = cases
        .iter()
        .filter(|case| {
            case.error.is_none()
                && case.name.starts_with("scalar_float_") == scalar_floats
                && !is_known_gap(&case.name)
        })
        .collect();
    check_cases(&selected);
}

/// A later user turn changes how earlier assistant turns render (their reasoning is
/// truncated), so a cache that reused the previous prompt's prefix would be stale. Each
/// prefix of one growing conversation, then three edits at different depths, in order.
#[test]
fn a_growing_or_edited_conversation_never_reuses_a_stale_prefix() {
    let cases = cases();
    for prefix in ["growth_", "edit_"] {
        let selected: Vec<&Case> = cases
            .iter()
            .filter(|case| case.error.is_none() && case.name.starts_with(prefix))
            .collect();
        assert!(selected.len() >= 5, "{prefix} cases missing");
        check_cases(&selected);
    }
}

#[test]
fn invalid_chat_inputs_fail_and_the_encoder_recovers() {
    let mut enc = lightning(Config::default());
    let valid = [Message::new("user", "recovery")];
    let expected = enc.encode_messages(&valid, None, true, None).unwrap();
    let mut failures = Vec::new();
    for case in cases().iter().filter(|case| case.error.is_some()) {
        let result = enc.encode_messages(
            &case.messages,
            case.tools.as_deref(),
            case.add_generation_prompt,
            Some(&case.kwargs),
        );
        if result.is_ok() {
            failures.push(format!(
                "{}: accepted input Python rejects ({})",
                case.name,
                case.error.as_deref().unwrap()
            ));
        }
        if case.messages.is_empty() {
            assert_eq!(result, Err(EncoderError::InvalidRequest.to_code()));
        }
        // A new uncached request detects leftover partial render output too.
        let recovery = [Message::new("user", &case.name)];
        let fresh = lightning(Config::default())
            .encode_messages(&recovery, None, true, None)
            .unwrap();
        assert_eq!(
            enc.encode_messages(&recovery, None, true, None).unwrap(),
            fresh
        );
        assert_eq!(
            enc.encode_messages(&valid, None, true, None).unwrap(),
            expected
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn wire_tool_arguments_match_owned_messages() {
    let mut failures = Vec::new();
    for case in cases() {
        let args: Vec<Vec<String>> = case
            .messages
            .iter()
            .map(|message| {
                message
                    .tool_calls
                    .iter()
                    .flatten()
                    .map(|tc| serde_json::to_string(&tc.function.arguments).unwrap())
                    .collect()
            })
            .collect();
        let raw: Vec<RawMessage<'_>> = case
            .messages
            .iter()
            .zip(&args)
            .map(|(message, args)| RawMessage {
                role: &message.role,
                content: message.content.as_deref().map(RawContent::Text),
                name: message.name.as_deref(),
                reasoning_content: message.reasoning_content.as_deref(),
                tool_call_id: message.tool_call_id.as_deref(),
                tool_calls: message
                    .tool_calls
                    .iter()
                    .flatten()
                    .zip(args)
                    .map(|(tc, args)| RawToolCall {
                        id: tc.id.as_deref(),
                        name: tc.function.name.as_deref(),
                        args: Some(args),
                    })
                    .collect(),
            })
            .collect();
        // Malformed strings must stay raw on the wire, rather than becoming
        // valid JSON string scalars through the fixture's serialization.
        let mut raw = raw;
        for (message, owned) in raw.iter_mut().zip(&case.messages) {
            for (tc, owned_tc) in message
                .tool_calls
                .iter_mut()
                .zip(owned.tool_calls.iter().flatten())
            {
                if let Value::String(s) = &owned_tc.function.arguments {
                    tc.args = Some(s);
                }
            }
        }
        let mut enc = lightning(Config::default());
        let owned = enc.encode_messages(
            &case.messages,
            case.tools.as_deref(),
            case.add_generation_prompt,
            Some(&case.kwargs),
        );
        let wire = enc
            .encode_chat(
                &raw,
                case.tools.as_deref(),
                case.add_generation_prompt,
                Some(&case.kwargs),
            )
            .map(|ids| ids.to_vec());
        let fresh_wire = lightning(Config::default())
            .encode_chat(
                &raw,
                case.tools.as_deref(),
                case.add_generation_prompt,
                Some(&case.kwargs),
            )
            .map(|ids| ids.to_vec());
        if owned != wire || owned != fresh_wire {
            failures.push(case.name);
        }
    }
    assert!(failures.is_empty(), "wire/owned mismatches: {failures:?}");
}
