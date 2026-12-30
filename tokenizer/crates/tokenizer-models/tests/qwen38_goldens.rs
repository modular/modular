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
//! Qwen 3.8 goldens: the half that needs the checkpoint.
//!
//! The repo's 11 MB `tokenizer.json` is too large to commit, so the goldens carry only
//! the reference token ids. Replayed against the `Family::Qwen35` fast path, and against
//! a real `Universal` when the checkpoint is cached.
//!
//! Coverage split, because neither half alone is enough:
//!
//! - The offline half (`qwen38_pre_tokenizer_tests` in `src/universal.rs`) runs in Bazel
//!   presubmit and pins the class-driven pre-tokenizer override with no vocab.
//! - This file runs under `cargo test` with a warm HF cache.
//! - `testdata/models.json` enrolls both Qwen 3.8 repos in the live HF parity workflow,
//!   which re-derives everything from `transformers` weekly.
//!
//! Regenerate the goldens with `testdata/oracle/gen_qwen38_edge_goldens.py`.

use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizer_core::families::qwen35::QWEN35 as QWEN35_SPEC;
use tokenizer_models::{
    cache::Config,
    dispatch::{BuildMode, Family, FamilyTokenizer, for_model},
    incremental::{IncrementalDecoder, StreamDecode},
    qwen35::Flavor,
    template::TemplateEncoder,
    testing,
    universal::{Universal, cached_file},
};

const GOLDENS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/qwen38_edge_goldens.json"
));

fn goldens() -> JsonValue {
    serde_json::from_str(GOLDENS).expect("valid goldens json")
}

/// Whether `repo`'s tokenizer artifacts are all cached: `tokenizer.json`,
/// `tokenizer_config.json`, and a chat template. `HF_HUB_OFFLINE` is not usable here: it
/// points hf-hub at `HF_HOME` rather than at whichever cache holds the snapshot.
///
/// The chat template counts as an artifact. The NVFP4 quant ships its as a standalone
/// `chat_template.jinja` that `Universal::new` resolves separately, so gating on the other
/// two files alone would reach the Hub on a partial cache, and then fail every chat case
/// (or panic, for a caller that skips `Universal::new` and calls `for_model` directly)
/// for want of a template rather than skipping as this promises.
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

/// The golden's repo, or `None` when its tokenizer artifacts are not cached.
fn cached_encoder(repo: &str) -> Option<Universal> {
    has_cached_artifacts(repo).then(|| {
        Universal::new(repo, Config::default())
            .unwrap_or_else(|e| panic!("Universal::new({repo}): {e}"))
    })
}

/// Whether the repo's chat template is already on disk, under either of the two spellings
/// `Universal` accepts: inline in tokenizer_config.json, or standalone.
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

fn chat_inputs<M: serde::de::DeserializeOwned>(
    c: &JsonValue,
) -> (
    Vec<M>,
    Option<Vec<JsonValue>>,
    JsonMap<String, JsonValue>,
    bool,
) {
    let messages: Vec<M> = serde_json::from_value(c["messages"].clone())
        .unwrap_or_else(|e| panic!("golden {:?} messages: {e}", c["name"]));
    let tools: Option<Vec<JsonValue>> = if c["tools"].is_null() {
        None
    } else {
        serde_json::from_value(c["tools"].clone()).expect("tools")
    };
    let kwargs: JsonMap<String, JsonValue> =
        serde_json::from_value(c["kwargs"].clone()).unwrap_or_default();
    let agp = c["add_generation_prompt"].as_bool().unwrap_or(true);
    (messages, tools, kwargs, agp)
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
                let (messages, tools, kwargs, agp) = chat_inputs(c);
                let kwargs = (!kwargs.is_empty()).then_some(kwargs);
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
            let (messages, tools, kwargs, agp) = chat_inputs(c);
            let kwargs = (!kwargs.is_empty()).then_some(kwargs);
            enc.encode_messages(&messages, tools.as_deref(), agp, kwargs.as_ref())
        }
        k => panic!("unknown golden kind {k:?}"),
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

/// The whole point of the file: every case the reference tokenized, tokenized identically
/// here. A normalizer, pre-tokenizer or special-token regression moves at least one.
#[test]
fn qwen38_goldens_match_the_reference() {
    let g = goldens();
    let repo = g["repo"].as_str().expect("repo");
    let mut enc = Native::new(repo);
    let cases = g["cases"].as_array().expect("cases");
    assert!(cases.len() >= 170, "expected the full Qwen 3.8 case set");

    let mut compared = 0usize;
    for c in cases {
        if c["ref_error"].is_string() {
            continue; // Asserted by `qwen38_inputs_the_template_refuses_are_refused_here_too`.
        }
        let name = c["name"].as_str().expect("name");
        let got = enc
            .encode(c)
            .unwrap_or_else(|e| panic!("Qwen 3.8 golden {name:?} failed to encode: {e}"));
        assert_eq!(
            got,
            expected_ids(c),
            "Qwen 3.8 golden {name:?} diverged from the reference"
        );
        compared += 1;
    }
    eprintln!("{repo}: {compared} goldens matched");
}

/// The other half of parity: a request the template aborts on must not encode here
/// either. Rendering something plausible instead sends the model a prompt no reference
/// implementation would have produced.
#[test]
fn qwen38_inputs_the_template_refuses_are_refused_here_too() {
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
            "Qwen 3.8 golden {name:?} must be refused; the reference raised {}",
            c["ref_error"]
        ));
        // 5 is `EncoderError::InvalidRequest`: the caller's fault, so the orchestrator
        // answers 400 rather than 500.
        assert_eq!(
            err, 5,
            "Qwen 3.8 golden {name:?} refused with the wrong code"
        );
    }
}

/// The reference refuses a system turn after the conversation has started; we render it
/// where the caller put it. See `tokenizer_models::qwen35::relax_system_position` for why,
/// and `hf_differential`'s `check_chat` for the sweep that holds the reference to refusing.
#[test]
fn qwen38_a_non_leading_system_turn_renders_where_the_reference_refuses() {
    let g = goldens();
    let repo = g["repo"].as_str().expect("repo");
    let mut enc = Native::new(repo);
    let relaxed: Vec<&JsonValue> = g["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .filter(|c| c["expect_local_render"].as_bool().unwrap_or(false))
        .collect();
    assert_eq!(relaxed.len(), 1, "the one relaxed shape");
    for c in relaxed {
        let name = c["name"].as_str().expect("name");
        assert!(
            c["ref_error"]
                .as_str()
                .is_some_and(|e| e.contains("System message must be at the beginning")),
            "{name:?} must record the reference's refusal"
        );
        enc.encode(c)
            .unwrap_or_else(|e| panic!("{name:?}: a non-leading system turn must render: {e}"));
    }
}

/// The quant we serve ships the same tokenizer.json but a tokenizer_config.json with no
/// `added_tokens_decoder` and the template in a separate `chat_template.jinja`. Both load
/// paths must land on the same ids.
#[test]
fn qwen38_nvfp4_quant_agrees_with_the_base_repo() {
    const QUANT: &str = "RadixArk/Qwen3.8-27B-NVFP4";
    let g = goldens();
    let Some(mut base) = cached_encoder(g["repo"].as_str().expect("repo")) else {
        return;
    };
    let Some(mut quant) = cached_encoder(QUANT) else {
        return;
    };
    for c in g["cases"].as_array().expect("cases") {
        if c["ref_error"].is_string() {
            continue;
        }
        let name = c["name"].as_str().expect("name");
        assert_eq!(
            encode_case(&mut quant, c).unwrap_or_else(|e| panic!("{QUANT} {name:?}: {e}")),
            encode_case(&mut base, c).unwrap_or_else(|e| panic!("base {name:?}: {e}")),
            "{QUANT} diverged from the base repo on {name:?}"
        );
    }
}

#[test]
fn qwen38_routes_to_the_qwen35_fast_path() {
    for name in [
        "Qwen/Qwen3.8-27B",
        "RadixArk/Qwen3.8-27B-NVFP4",
        "qwen3.8-27b",
    ] {
        assert_eq!(Family::detect(name), Family::Qwen35, "{name}");
    }
    let repo = goldens()["repo"].as_str().expect("repo").to_string();
    let tok = for_model(&repo, Config::default(), BuildMode::Auto).expect("for_model");
    assert_eq!(tok.family_name(), "qwen3.5");
}

/// The byte table grammar enforcement masks over must be the tokenizer's own bytes:
/// concatenating the rows of every golden's ids must reproduce the whole-sequence decode
/// (specials kept). A row that misread the byte-level alphabet, or a special carrying the
/// wrong content, moves at least one of the ~170 cases.
///
/// Like every other test in this file, this skips rather than fails on a cold cache (see the
/// module doc), so a green run here is not a standing regression gate — only a manual check
/// against a locally cached checkpoint. Run with `--nocapture` and read the skip line before
/// trusting it; `tokenizer/docs/benchmarks-and-verification.md` has the command to warm one.
#[test]
fn qwen38_byte_level_vocabulary_carries_the_tokenizer_s_own_bytes() {
    let g = goldens();
    // The base repo and the served quant ship the same tokenizer.json (held to
    // by `qwen38_nvfp4_quant_agrees_with_the_base_repo`), so either cache works.
    let base = g["repo"].as_str().expect("repo");
    let Some((repo, path)) = [base, "RadixArk/Qwen3.8-27B-NVFP4"].iter().find_map(|r| {
        has_cached_artifacts(r)
            .then(|| cached_file(r, "tokenizer.json").map(|p| (*r, p)))
            .flatten()
    }) else {
        eprintln!(
            "skipping: no Qwen 3.8 repo has a cached tokenizer.json (this is a manual \
             check, not a CI gate — see tokenizer/docs/benchmarks-and-verification.md)"
        );
        return;
    };
    let json = std::fs::read_to_string(path).expect("cached tokenizer.json reads");
    let vocab =
        tokenizer_models::byte_level::vocabulary_from_tokenizer_json(&json).expect("byte-level");

    // Every addressable id has a row; the 243 lm_head padding rows past this
    // bound are the sampler's problem, not the vocabulary's.
    assert_eq!(vocab.len() as u64, g["addressable_ids"].as_u64().unwrap());
    // The chat stop tokens are special (beyond a byte-level grammar's reach);
    // <tool_call> is a plain added token and stays matchable content.
    let added = &g["added_tokens"];
    let im_end = added["<|im_end|>"].as_u64().unwrap() as u32;
    let endoftext = added["<|endoftext|>"].as_u64().unwrap() as u32;
    let tool_call = added["<tool_call>"].as_u64().unwrap() as u32;
    assert!(vocab.special_ids().contains(&im_end));
    assert!(vocab.special_ids().contains(&endoftext));
    assert!(!vocab.special_ids().contains(&tool_call));

    let rows: Vec<&[u8]> = vocab.rows().collect();
    let tok = for_model(repo, Config::default(), BuildMode::Auto).expect("for_model");
    for c in g["cases"].as_array().expect("cases") {
        if c["ref_error"].is_string() {
            continue;
        }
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

/// Detokenization is the return leg of the same contract: the streaming decoder the
/// orchestrator drives must rebuild exactly what the whole-sequence decode gives, across
/// the marks, emoji and control markers the goldens carry.
#[test]
fn qwen38_incremental_decode_matches_whole() {
    let g = goldens();
    let repo = g["repo"].as_str().expect("repo");
    let tok = for_model(repo, Config::default(), BuildMode::Auto).expect("for_model");
    for c in g["cases"].as_array().expect("cases") {
        if c["ref_error"].is_string() {
            continue;
        }
        let ids = expected_ids(c);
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
                "incremental decode diverged on {:?} (skip_special_tokens={skip_special})",
                c["name"]
            );
        }
    }
}
