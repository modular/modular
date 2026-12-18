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
//! Qwen 3.8-Flash-Next goldens, replayed through the Qwen 3.5+ fast path.
//!
//! `Qwen/Qwen3.8-Flash-Next` ships a tokenizer bundle byte-identical to
//! `Qwen/Qwen3.8-27B`'s; only `config.json`'s `model_type` differs (`qwen4_exp` against
//! `qwen3_5`). That makes this file's job narrow and specific: prove the `model_type`
//! change does not move tokenization, and cover the seams the 27B corpus does not reach
//! — the four vision markers, list-form vision turns against the marker span the
//! orchestrator splices in their place, the `thinking` kwarg the published eval configs
//! pass, and the byte-level alphabet's upper half.
//!
//! Coverage split, because no single layer carries it:
//!
//! - The offline half (`qwen38_flash_reference_tests` in `src/universal.rs`) runs in
//!   Bazel presubmit and pins which side of the declared-class conflict we serve, with
//!   no vocab and no network.
//! - This file replays the reference ids against the fast path; only the tests that
//!   compare checkpoints need a warm HF cache, and they skip without one.
//! - `testdata/models.json` enrols both repos in the live HF parity workflow.
//!
//! Regenerate the goldens with `testdata/oracle/gen_qwen38_flash_edge_goldens.py`;
//! `max/mach/docs/qwen38_flash/tokenizer.md` records the measured agreement rates.

use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizer_core::families::qwen35::QWEN35 as QWEN35_SPEC;
use tokenizer_models::{
    cache::Config,
    dispatch::{BuildMode, Family, FamilyTokenizer, for_model},
    incremental::{IncrementalDecoder, StreamDecode},
    qwen35::Flavor,
    template::TemplateEncoder,
    testing,
    universal::{Message, Universal, cached_file},
};

const GOLDENS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/qwen38_flash_edge_goldens.json"
));

fn goldens() -> JsonValue {
    serde_json::from_str(GOLDENS).expect("valid goldens json")
}

/// Whether `repo`'s tokenizer artifacts are all cached. `HF_HUB_OFFLINE` is not usable
/// here: it points hf-hub at `HF_HOME` rather than at whichever cache holds the snapshot.
fn has_cached_artifacts(repo: &str) -> bool {
    for f in ["tokenizer.json", "tokenizer_config.json"] {
        if cached_file(repo, f).is_none() {
            eprintln!("skipping: {repo} has no cached {f}");
            return false;
        }
    }
    if !has_cached_chat_template(repo) {
        eprintln!("skipping: {repo} has no cached chat template");
        return false;
    }
    true
}

/// Whether the repo's chat template is on disk under either spelling `Universal` accepts:
/// inline in tokenizer_config.json, or a standalone `chat_template.jinja`. Both Flash-Next
/// repos ship both, but gating on the other two files alone would reach the Hub on a
/// partial cache and then fail every chat case rather than skipping as this promises.
fn has_cached_chat_template(repo: &str) -> bool {
    let inline = cached_file(repo, "tokenizer_config.json")
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str::<JsonValue>(&s).ok())
        .is_some_and(|cfg| match &cfg["chat_template"] {
            JsonValue::String(t) => !t.is_empty(),
            JsonValue::Array(t) => !t.is_empty(),
            _ => false,
        });
    inline || cached_file(repo, "chat_template.jinja").is_some()
}

fn cached_encoder(repo: &str) -> Option<Universal> {
    has_cached_artifacts(repo).then(|| {
        Universal::new(repo, Config::default())
            .unwrap_or_else(|e| panic!("Universal::new({repo}): {e}"))
    })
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
                let messages: Vec<tokenizer_models::qwen35::Message> =
                    serde_json::from_value(c["messages"].clone())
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

fn encode_case(enc: &mut Universal, c: &JsonValue) -> Result<Vec<u32>, i32> {
    match c["kind"].as_str().expect("golden kind") {
        "text" => enc
            .encode_text(c["text"].as_str().expect("text"))
            .map_err(|_| -1),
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
            enc.encode_messages(&messages, tools.as_deref(), agp, kwargs.as_ref())
        }
        k => panic!("unknown golden kind {k:?}"),
    }
}

fn expected_ids(c: &JsonValue) -> Vec<u32> {
    ids_of(&c["ref_ids"], c)
}

fn ids_of(v: &JsonValue, c: &JsonValue) -> Vec<u32> {
    v.as_array()
        .unwrap_or_else(|| panic!("golden {:?} has no id list", c["name"]))
        .iter()
        .map(|v| v.as_u64().expect("id") as u32)
        .collect()
}

/// Cases both sides tokenize: the reference rendered them, and they are not one of the
/// deliberate asymmetries the reference alone refuses.
fn comparable(g: &JsonValue) -> Vec<&JsonValue> {
    g["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .filter(|c| !c["ref_error"].is_string())
        .collect()
}

/// Encode agreement. Every case the reference tokenized, tokenized identically here.
/// A normalizer, pre-tokenizer, added-token or template regression moves at least one.
#[test]
fn qwen38_flash_encode_matches_the_reference() {
    let g = goldens();
    let repo = g["repo"].as_str().expect("repo");
    let mut enc = Native::new(repo);
    let cases = comparable(&g);
    assert!(cases.len() >= 280, "expected the full Flash-Next case set");
    for c in &cases {
        let name = c["name"].as_str().expect("name");
        let got = enc
            .encode(c)
            .unwrap_or_else(|e| panic!("Flash-Next golden {name:?} failed to encode: {e}"));
        assert_eq!(
            got,
            expected_ids(c),
            "Flash-Next golden {name:?} diverged from the reference"
        );
    }
    eprintln!("{repo}: encode {}/{}", cases.len(), cases.len());
}

/// Decode agreement, on the reference's own ids: whole-sequence with specials kept,
/// whole-sequence with them skipped, and the streaming decoder the orchestrator drives.
/// The streaming leg is where a multi-byte character split across two byte-level tokens
/// shows up, so it is the invalid-UTF-8-boundary test.
#[test]
fn qwen38_flash_decode_matches_the_reference() {
    let g = goldens();
    let repo = g["repo"].as_str().expect("repo");
    let tok = for_model(repo, Config::default(), BuildMode::Auto).expect("for_model");
    let cases = comparable(&g);
    for c in &cases {
        let name = c["name"].as_str().expect("name");
        let ids = expected_ids(c);
        assert_eq!(
            StreamDecode::decode_result(&tok, &ids, false).into_string(),
            c["ref_decode"].as_str().expect("ref_decode"),
            "Flash-Next {name:?} decode diverged (specials kept)"
        );
        assert_eq!(
            StreamDecode::decode_result(&tok, &ids, true).into_string(),
            c["ref_decode_skip_special"]
                .as_str()
                .expect("ref_decode_skip_special"),
            "Flash-Next {name:?} decode diverged (specials skipped)"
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
                "Flash-Next {name:?} streaming decode diverged \
                 (skip_special_tokens={skip_special})"
            );
        }
    }
    eprintln!("{repo}: decode {}/{}", cases.len(), cases.len());
}

/// Round-trip agreement: our decode of *our* ids equals the reference's decode of *its*
/// ids. Not an identity check — the NFC normalizer means decomposed input does not come
/// back decomposed — but a check that both implementations land on the same text.
#[test]
fn qwen38_flash_round_trips_to_the_reference_text() {
    let g = goldens();
    let repo = g["repo"].as_str().expect("repo");
    let mut enc = Native::new(repo);
    let tok = for_model(repo, Config::default(), BuildMode::Auto).expect("for_model");
    let cases = comparable(&g);
    for c in &cases {
        let name = c["name"].as_str().expect("name");
        let ids = enc.encode(c).unwrap_or_else(|e| panic!("{name:?}: {e}"));
        assert_eq!(
            StreamDecode::decode_result(&tok, &ids, false).into_string(),
            c["ref_decode"].as_str().expect("ref_decode"),
            "Flash-Next {name:?} round-trip diverged (specials kept)"
        );
        assert_eq!(
            StreamDecode::decode_result(&tok, &ids, true).into_string(),
            c["ref_decode_skip_special"]
                .as_str()
                .expect("ref_decode_skip_special"),
            "Flash-Next {name:?} round-trip diverged (specials skipped)"
        );
    }
    eprintln!("{repo}: round-trip {}/{}", cases.len(), cases.len());
}

/// The other half of parity: a request the template aborts on must not encode here
/// either. Rendering something plausible instead sends the model a prompt no reference
/// implementation would have produced.
#[test]
fn qwen38_flash_inputs_the_template_refuses_are_refused_here_too() {
    let g = goldens();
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
        refused.len() >= 4,
        "the refused shapes are the point of the `err_*` goldens; found {}",
        refused.len()
    );
    for c in refused {
        let name = c["name"].as_str().expect("name");
        let err = enc.encode(c).expect_err(&format!(
            "Flash-Next golden {name:?} must be refused; the reference raised {}",
            c["ref_error"]
        ));
        // 5 is `EncoderError::InvalidRequest`: the caller's fault, so the orchestrator
        // answers 400 rather than 500.
        assert_eq!(
            err, 5,
            "Flash-Next golden {name:?} refused with the wrong code"
        );
    }
}

/// A golden the reference refused with `refusal` and we are expected to render anyway.
/// The corpus has two such asymmetries, a system attachment and a system position, each
/// pinned by its own test so neither drifts into a surprise.
fn refused_with(case: &JsonValue, refusal: &str) -> bool {
    case["expect_local_render"].as_bool().unwrap_or(false)
        && case["ref_error"]
            .as_str()
            .is_some_and(|e| e.contains(refusal))
}

/// The reference refuses an image or video in a *system* message. Our typed `Message`
/// carries a string, so the marker span the orchestrator splices reaches the template as
/// ordinary text and renders. Nothing in `//tokenizer` can close that: the encoder never
/// learns the text was an attachment. The orchestrator must reject vision markers in a
/// system message, and this test exists so the day someone teaches the encoder about
/// list-form content, the gap is found rather than inherited.
#[test]
fn qwen38_flash_multimodal_system_turn_renders_where_the_reference_refuses() {
    let g = goldens();
    let repo = g["repo"].as_str().expect("repo");
    let mut enc = Native::new(repo);
    let asymmetric: Vec<&JsonValue> = g["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .filter(|c| refused_with(c, "cannot contain"))
        .collect();
    assert_eq!(asymmetric.len(), 2, "one image case and one video case");
    for c in asymmetric {
        let name = c["name"].as_str().expect("name");
        enc.encode(c).unwrap_or_else(|e| {
            panic!("{name:?}: the spliced marker span is plain text and must render: {e}")
        });
    }
}

/// The reference refuses a system turn after the conversation has started; we render it
/// where the caller put it. See `tokenizer_models::qwen35::relax_system_position`.
#[test]
fn qwen38_flash_a_non_leading_system_turn_renders_where_the_reference_refuses() {
    let g = goldens();
    let repo = g["repo"].as_str().expect("repo");
    let mut enc = Native::new(repo);
    let relaxed: Vec<&JsonValue> = g["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .filter(|c| refused_with(c, "System message must be at the beginning"))
        .collect();
    assert_eq!(relaxed.len(), 1, "the one relaxed shape");
    for c in relaxed {
        let name = c["name"].as_str().expect("name");
        enc.encode(c)
            .unwrap_or_else(|e| panic!("{name:?}: a non-leading system turn must render: {e}"));
    }
}

/// The gate against a silent flip of the declared-class conflict.
///
/// `ref_ids_alt` holds the same case's ids under the other transformers release — the one
/// whose `AutoTokenizer` rebuilds the pre-tokenizer from the declared `Qwen2Tokenizer`
/// and splits every combining mark off. We must land on `ref_ids`, the shipped Qwen 3.5
/// spelling, and must *not* land on `ref_ids_alt`. Reversing that costs roughly twice the
/// tokens on a Devanagari conjunct and degrades multilingual quality without failing
/// anything, so it has to fail here.
#[test]
fn qwen38_flash_serves_the_shipped_regex_not_the_declared_class() {
    let g = goldens();
    let repo = g["repo"].as_str().expect("repo");
    let mut enc = Native::new(repo);
    let divergent: Vec<&JsonValue> = g["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .filter(|c| c["ref_ids_alt"].is_array())
        .collect();
    assert!(
        divergent.len() >= 20,
        "the two readings of this checkpoint differ on the combining-mark cases; found {}",
        divergent.len()
    );
    for c in divergent {
        let name = c["name"].as_str().expect("name");
        let got = enc.encode(c).unwrap_or_else(|e| panic!("{name:?}: {e}"));
        assert_eq!(got, expected_ids(c), "{name:?} left the shipped reading");
        assert_ne!(
            got,
            ids_of(&c["ref_ids_alt"], c),
            "{name:?} took the declared-class reading; see max/mach/docs/qwen38_flash/tokenizer.md"
        );
    }
}

/// The served quant and the base repo ship byte-identical tokenizer files, so both load
/// paths must land on the same ids. Nothing may be pinned to only one of them.
#[test]
fn qwen38_flash_quant_agrees_with_the_base_repo() {
    let g = goldens();
    let quant = g["quant_repo"].as_str().expect("quant_repo");
    let Some(mut base) = cached_encoder(g["repo"].as_str().expect("repo")) else {
        return;
    };
    let Some(mut quant_enc) = cached_encoder(quant) else {
        return;
    };
    for c in comparable(&g) {
        let name = c["name"].as_str().expect("name");
        assert_eq!(
            encode_case(&mut quant_enc, c).unwrap_or_else(|e| panic!("{quant} {name:?}: {e}")),
            encode_case(&mut base, c).unwrap_or_else(|e| panic!("base {name:?}: {e}")),
            "{quant} diverged from the base repo on {name:?}"
        );
    }
}

/// The claim this fixture exists to hold: Flash-Next's `model_type` is `qwen4_exp` where
/// the 27B's is `qwen3_5`, and the tokenizer bundles are otherwise byte-identical, so the
/// two checkpoints must tokenize identically. A future change that reads `config.json` to
/// decide anything about tokenization breaks this first.
#[test]
fn qwen38_flash_agrees_with_the_byte_identical_27b_bundle() {
    let g = goldens();
    let sibling = g["sibling_repo"].as_str().expect("sibling_repo");
    let Some(mut flash) = cached_encoder(g["repo"].as_str().expect("repo")) else {
        return;
    };
    let Some(mut older) = cached_encoder(sibling) else {
        return;
    };
    for c in comparable(&g) {
        let name = c["name"].as_str().expect("name");
        assert_eq!(
            encode_case(&mut flash, c).unwrap_or_else(|e| panic!("flash {name:?}: {e}")),
            encode_case(&mut older, c).unwrap_or_else(|e| panic!("{sibling} {name:?}: {e}")),
            "the qwen4_exp model_type moved tokenization relative to {sibling} on {name:?}"
        );
    }
}

#[test]
fn qwen38_flash_routes_to_the_qwen35_fast_path() {
    for name in [
        "Qwen/Qwen3.8-Flash-Next",
        "RadixArk/Qwen3.8-Flash-Next-NVFP4",
        "qwen3.8-flash-next",
        "Qwen3.8-Flash-Next-NVFP4",
    ] {
        assert_eq!(Family::detect(name), Family::Qwen35, "{name}");
    }
    let repo = goldens()["repo"].as_str().expect("repo").to_string();
    let tok = for_model(&repo, Config::default(), BuildMode::Auto).expect("for_model");
    assert_eq!(tok.family_name(), "qwen3.5");
}

/// The byte table grammar enforcement masks over must be the tokenizer's own bytes:
/// concatenating the rows of every golden's ids must reproduce the whole-sequence decode.
/// A row that misread the byte-level alphabet, or a special carrying the wrong content,
/// moves at least one case.
///
/// Like every other test in this file this skips rather than fails on a cold cache, so a
/// green run is a manual check, not a standing gate. Run with `--nocapture` and read the
/// skip lines before trusting it.
#[test]
fn qwen38_flash_byte_level_vocabulary_carries_the_tokenizer_s_own_bytes() {
    let g = goldens();
    let base = g["repo"].as_str().expect("repo");
    let quant = g["quant_repo"].as_str().expect("quant_repo");
    let Some((repo, path)) = [base, quant].iter().find_map(|r| {
        has_cached_artifacts(r)
            .then(|| cached_file(r, "tokenizer.json").map(|p| (*r, p)))
            .flatten()
    }) else {
        eprintln!(
            "skipping: no Flash-Next repo has a cached tokenizer.json (a manual check, \
             not a CI gate — see tokenizer/docs/benchmarks-and-verification.md)"
        );
        return;
    };
    let json = std::fs::read_to_string(path).expect("cached tokenizer.json reads");
    let vocab =
        tokenizer_models::byte_level::vocabulary_from_tokenizer_json(&json).expect("byte-level");

    // Every addressable id has a row. The 243 lm_head rows past this bound are the
    // sampler's problem, not the vocabulary's.
    assert_eq!(vocab.len() as u64, g["addressable_ids"].as_u64().unwrap());
    let added = &g["added_tokens"];
    let im_end = added["<|im_end|>"].as_u64().unwrap() as u32;
    let endoftext = added["<|endoftext|>"].as_u64().unwrap() as u32;
    let tool_call = added["<tool_call>"].as_u64().unwrap() as u32;
    assert!(vocab.special_ids().contains(&im_end));
    assert!(vocab.special_ids().contains(&endoftext));
    // The four vision markers are special: a byte-level grammar must not match them as
    // content, or a constrained decode could emit an image placeholder as text.
    for marker in [
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ] {
        let id = added[marker].as_u64().unwrap() as u32;
        assert!(
            vocab.special_ids().contains(&id),
            "{marker} must be special"
        );
    }
    // <tool_call> is a plain added token and stays matchable content.
    assert!(!vocab.special_ids().contains(&tool_call));

    let rows: Vec<&[u8]> = vocab.rows().collect();
    let tok = for_model(repo, Config::default(), BuildMode::Auto).expect("for_model");
    for c in comparable(&g) {
        let ids = expected_ids(c);
        let whole = StreamDecode::decode_result(&tok, &ids, false).into_string();
        let concat: Vec<u8> = ids
            .iter()
            .flat_map(|&id| rows[id as usize].iter().copied())
            .collect();
        assert_eq!(
            concat,
            whole.as_bytes(),
            "vocabulary rows diverged from the tokenizer's decode on {:?}",
            c["name"]
        );
    }
}
