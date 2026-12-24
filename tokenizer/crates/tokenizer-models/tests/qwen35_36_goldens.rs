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
//! Qwen 3.5 and Qwen 3.6 goldens, replayed through the Qwen 3.5+ fast path.
//!
//! Both repos ship a byte-identical `tokenizer.json`; only `chat_template.jinja`
//! differs, on two lines. Hence one file for both.
//!
//! Regenerate with `testdata/oracle/gen_qwen35_36_edge_goldens.py`.

use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizer_core::families::qwen35::QWEN35 as QWEN35_SPEC;
use tokenizer_models::{
    cache::Config,
    dispatch::{BuildMode, Family, FamilyTokenizer, for_model},
    incremental::{IncrementalDecoder, StreamDecode},
    qwen35::{Flavor, Message},
    template::TemplateEncoder,
    testing,
};

const QWEN35: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/qwen35_edge_goldens.json"
));
const QWEN36: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/qwen36_edge_goldens.json"
));

fn goldens() -> [JsonValue; 2] {
    [QWEN35, QWEN36].map(|s| serde_json::from_str(s).expect("valid goldens json"))
}

struct Native {
    chat: TemplateEncoder,
    text: FamilyTokenizer,
}

impl Native {
    fn new(repo: &str) -> Self {
        Self {
            chat: testing::template_encoder(
                &QWEN35_SPEC,
                Flavor::detect(repo).label(),
                Config::default(),
            ),
            text: for_model(repo, Config::default(), BuildMode::RequireOptimized)
                .unwrap_or_else(|e| panic!("{repo} must reach the Qwen 3.5+ fast path: {e}")),
        }
    }

    fn encode(&mut self, c: &JsonValue) -> Result<Vec<u32>, i32> {
        match c["kind"].as_str().expect("golden kind") {
            "text" => self.text.encode_text(c["text"].as_str().expect("text")),
            "chat" => {
                let messages: Vec<Message> = serde_json::from_value(c["messages"].clone())
                    .unwrap_or_else(|e| panic!("golden {:?} messages: {e}", c["name"]));
                let tools: Option<Vec<JsonValue>> = if c["tools"].is_null() {
                    None
                } else {
                    serde_json::from_value(c["tools"].clone()).expect("tools")
                };
                let kwargs: JsonMap<String, JsonValue> =
                    serde_json::from_value(c["kwargs"].clone()).unwrap_or_default();
                let kwargs = (!kwargs.is_empty()).then_some(kwargs);
                let agp = c["add_generation_prompt"].as_bool().unwrap_or(true);
                self.chat
                    .encode_messages(&messages, tools.as_deref(), agp, kwargs.as_ref())
            }
            k => panic!("unknown golden kind {k:?}"),
        }
    }
}

fn expected_ids(c: &JsonValue) -> Vec<u32> {
    c["ref_ids"]
        .as_array()
        .unwrap_or_else(|| panic!("golden {:?} has neither ref_ids nor ref_error", c["name"]))
        .iter()
        .map(|v| v.as_u64().expect("id") as u32)
        .collect()
}

fn comparable(g: &JsonValue) -> Vec<&JsonValue> {
    g["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .filter(|c| !c["ref_error"].is_string())
        .collect()
}

fn name_of(c: &JsonValue) -> &str {
    c["name"].as_str().expect("name")
}

const QWEN35_STRING_FILTER_CASES: [&str; 2] = [
    "chat_tool_call_bool_arguments",
    "chat_tool_call_null_argument",
];

#[test]
fn qwen35_36_encode_matches_the_reference() {
    for g in goldens() {
        let repo = g["repo"].as_str().expect("repo");
        let mut enc = Native::new(repo);
        let cases = comparable(&g);
        assert!(cases.len() >= 70, "expected the full {repo} case set");
        for c in &cases {
            let name = name_of(c);
            let got = enc
                .encode(c)
                .unwrap_or_else(|e| panic!("{repo} golden {name:?} failed to encode: {e}"));
            assert_eq!(
                got,
                expected_ids(c),
                "{repo} golden {name:?} diverged from the reference"
            );
        }
        eprintln!(
            "{repo}: encode {}/{} goldens matched",
            cases.len(),
            cases.len()
        );
    }
}

/// 3.5 renders scalar tool-call arguments with `| string` = CPython `str()`: `True`,
/// `False`, `None`. minijinja spells those lowercase, so 3.5 installs `python::python_str`.
#[test]
fn qwen35_spells_bools_and_null_the_python_way() {
    const REPO: &str = "Qwen/Qwen3.5-9B";
    let [g35, _] = goldens();
    let mut enc = Native::new(REPO);
    for name in QWEN35_STRING_FILTER_CASES {
        let c = g35["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .find(|c| name_of(c) == name)
            .unwrap_or_else(|| panic!("{name:?} left the corpus"));
        let ours = enc.encode(c).unwrap_or_else(|e| panic!("{name:?}: {e}"));
        assert_eq!(
            ours,
            expected_ids(c),
            "{name:?}: 3.5 no longer spells a scalar tool argument CPython's way"
        );
    }
}

/// The `invalid_utf8_*` cases each span two vocabulary rows that are invalid UTF-8
/// alone, so a decoder validating per row drops the character.
#[test]
fn qwen35_36_decode_matches_the_reference() {
    for g in goldens() {
        let repo = g["repo"].as_str().expect("repo");
        let tok = for_model(repo, Config::default(), BuildMode::RequireOptimized)
            .expect("qwen fast path");
        let cases = comparable(&g);
        for c in &cases {
            let name = name_of(c);
            let ids = expected_ids(c);
            assert_eq!(
                StreamDecode::decode_result(&tok, &ids, false).into_string(),
                c["ref_decode"].as_str().expect("ref_decode"),
                "{repo} {name:?} decode diverged (specials kept)"
            );
            assert_eq!(
                StreamDecode::decode_result(&tok, &ids, true).into_string(),
                c["ref_decode_skip_special"]
                    .as_str()
                    .expect("ref_decode_skip_special"),
                "{repo} {name:?} decode diverged (specials skipped)"
            );
            for skip_special in [false, true] {
                let whole = StreamDecode::decode_result(&tok, &ids, skip_special).into_string();
                let mut dec = IncrementalDecoder::new(&[], skip_special);
                let mut out = String::new();
                for &id in &ids {
                    out.push_str(&dec.step(&tok, id));
                }
                out.push_str(&dec.finish(&tok));
                assert_eq!(
                    out, whole,
                    "{repo} {name:?} streaming decode diverged \
                     (skip_special_tokens={skip_special})"
                );
            }
        }
        eprintln!("{repo}: decode {} goldens matched", cases.len());
    }
}

#[test]
fn qwen35_36_inputs_the_template_refuses_are_refused_here_too() {
    for g in goldens() {
        let repo = g["repo"].as_str().expect("repo");
        let mut enc = Native::new(repo);
        let refused: Vec<&JsonValue> = g["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .filter(|c| {
                c["ref_error"].is_string() && !c["expect_local_render"].as_bool().unwrap_or(false)
            })
            .collect();
        assert!(
            refused.len() >= 3,
            "the refused shapes are the point of the `err_*` goldens; found {}",
            refused.len()
        );
        for c in refused {
            let name = name_of(c);
            let err = enc.encode(c).expect_err(&format!(
                "{repo} golden {name:?} must be refused; the reference raised {}",
                c["ref_error"]
            ));
            // 5 is `EncoderError::InvalidRequest`, so the orchestrator answers 400.
            assert_eq!(err, 5, "{repo} golden {name:?} refused with the wrong code");
        }
    }
}

/// The reference refuses a system turn after the conversation has started; we render it
/// where the caller put it. See `tokenizer_models::qwen35::relax_system_position` for why,
/// and `hf_differential`'s `check_chat` for the sweep that holds the reference to refusing.
#[test]
fn qwen35_36_a_non_leading_system_turn_renders_where_the_reference_refuses() {
    for g in goldens() {
        let repo = g["repo"].as_str().expect("repo");
        let mut enc = Native::new(repo);
        let relaxed: Vec<&JsonValue> = g["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .filter(|c| c["expect_local_render"].as_bool().unwrap_or(false))
            .collect();
        assert_eq!(relaxed.len(), 1, "{repo}: the one relaxed shape");
        for c in relaxed {
            let name = name_of(c);
            assert!(
                c["ref_error"]
                    .as_str()
                    .is_some_and(|e| e.contains("System message must be at the beginning")),
                "{repo} {name:?} must record the reference's refusal"
            );
            enc.encode(c).unwrap_or_else(|e| {
                panic!("{repo} {name:?}: a non-leading system turn must render: {e}")
            });
        }
    }
}

#[test]
fn qwen35_and_36_differ_only_on_the_two_template_lines() {
    const DIVERGING: [&str; 3] = [
        "chat_reasoning_content_preserved",
        "chat_tool_call_bool_arguments",
        "chat_tool_call_null_argument",
    ];
    let [g35, g36] = goldens();
    let (c35, c36) = (
        g35["cases"].as_array().expect("cases"),
        g36["cases"].as_array().expect("cases"),
    );
    assert_eq!(c35.len(), c36.len(), "the two corpora are the same cases");
    let mut differing = Vec::new();
    for (a, b) in c35.iter().zip(c36) {
        assert_eq!(name_of(a), name_of(b), "case order differs");
        if a["ref_ids"] != b["ref_ids"] || a["ref_error"] != b["ref_error"] {
            differing.push(name_of(a));
        }
    }
    assert_eq!(differing, DIVERGING);
    for name in QWEN35_STRING_FILTER_CASES {
        assert!(DIVERGING.contains(&name), "{name} left the diverging set");
    }
}

/// The seven audio/TTS tokens at 248070-248076 are declared only in
/// `tokenizer_config.json`, which `AutoTokenizer` unions in. See `docs/qwen-parity.md`.
#[test]
fn qwen35_36_decoder_only_added_tokens_reach_the_union_table() {
    for g in goldens() {
        let repo = g["repo"].as_str().expect("repo");
        let gap: Vec<&JsonValue> = g["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .filter(|c| c["native_gap"].is_string())
            .collect();
        assert_eq!(gap.len(), 7, "{repo}: the audio/TTS block is seven tokens");
        let mut enc = Native::new(repo);
        for c in gap {
            let name = name_of(c);
            let got = enc
                .encode(c)
                .unwrap_or_else(|e| panic!("{repo} {name:?}: {e}"));
            let want = expected_ids(c);
            assert_eq!(
                want.len(),
                1,
                "{repo} {name:?} is one added token to AutoTokenizer"
            );
            assert_eq!(got, want, "{repo} {name:?} did not reach the union table");
        }
    }
}

#[test]
fn qwen35_36_route_to_the_qwen35_fast_path() {
    for name in ["Qwen/Qwen3.5-9B", "Qwen/Qwen3.6-27B", "qwen3.5-9b"] {
        assert_eq!(Family::detect(name), Family::Qwen35, "{name}");
    }
    for g in goldens() {
        let repo = g["repo"].as_str().expect("repo");
        let tok = for_model(repo, Config::default(), BuildMode::Auto).expect("for_model");
        assert_eq!(tok.family_name(), "qwen3.5");
    }
}
