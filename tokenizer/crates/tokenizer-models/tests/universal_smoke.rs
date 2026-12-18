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
//! Universal-encoder smoke tests over the full render-then-encode pipeline, against real
//! HuggingFace artifacts.
//!
//! Nothing here runs in presubmit: Bazel builds only this crate's in-crate `#[test]`s, and
//! the golden-parity workflow drives the differential and native live parity.

use std::env;

use serde_json::json;
use tokenizer_models::{
    cache::Config,
    dispatch::{BuildMode, for_model},
    incremental::{IncrementalDecoder, StreamDecode},
    universal::{Message, Universal, cached_file},
};

const GEMMA4_NVFP4: &str = "nvidia/Gemma-4-26B-A4B-NVFP4";
const GEMMA4_BOS: u32 = 2;

/// Through the real `Universal::new`. `HF_HUB_OFFLINE` is not usable: it points hf-hub at
/// `HF_HOME` rather than at whichever cache holds the snapshot.
fn cached_encoder(repo: &str) -> Option<Universal> {
    for f in [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ] {
        if cached_file(repo, f).is_none() {
            eprintln!("skipping: {repo} has no cached {f}");
            return None;
        }
    }
    Some(
        Universal::new(repo, Config::default())
            .unwrap_or_else(|e| panic!("Universal::new({repo}): {e}")),
    )
}

#[test]
fn gemma4_with_kwargs_renders_and_tokenizes() {
    let Some(mut enc) = cached_encoder(GEMMA4_NVFP4) else {
        return;
    };

    let messages = vec![
        Message::new(
            "system",
            "Evaluate if the NPC response violates any restrictions. Return exactly {\"ViolationsIndices\": []} if safe.",
        ),
        Message::new(
            "user",
            "<RECENT_CONVERSATION>\n</RECENT_CONVERSATION>\n<MOST_RECENT_PLAYER_MESSAGE>\n\"Player\" said: \"Hey CipherMaw, you got any work?\"\n</MOST_RECENT_PLAYER_MESSAGE>",
        ),
    ];
    let kwargs = json!({
        "reasoning_effort": "low",
        "response_prefix": "{\"ViolationsIndices\":",
    });
    let kwargs_map = kwargs.as_object().unwrap();

    let tokens = enc
        .encode_messages_ref(&messages, None, true, Some(kwargs_map))
        .expect("encode failed");
    assert!(!tokens.is_empty(), "encoded prompt must be non-empty");
    assert_eq!(tokens[0], GEMMA4_BOS);
    assert!(tokens.len() > 20, "only {} tokens", tokens.len());
}

#[test]
fn gemma4_simple_two_turn() {
    let Some(mut enc) = cached_encoder(GEMMA4_NVFP4) else {
        return;
    };

    let messages = vec![
        Message::new("system", "You are helpful."),
        Message::new("user", "What is 2+2?"),
    ];
    let tokens = enc
        .encode_messages_ref(&messages, None, true, None)
        .expect("encode failed");
    assert!(!tokens.is_empty());
    assert_eq!(tokens[0], GEMMA4_BOS);
}

#[test]
fn deterministic_across_calls() {
    let Some(mut enc) = cached_encoder(GEMMA4_NVFP4) else {
        return;
    };

    let messages = vec![Message::new("user", "hi")];
    let a: Vec<u32> = enc
        .encode_messages_ref(&messages, None, true, None)
        .unwrap()
        .to_vec();
    let b: Vec<u32> = enc
        .encode_messages_ref(&messages, None, true, None)
        .unwrap()
        .to_vec();
    assert_eq!(a, b, "encoder must be deterministic");
}

#[test]
fn tool_calls_key_access_succeeds_when_no_tool_calls() {
    let Some(mut enc) = cached_encoder(GEMMA4_NVFP4) else {
        return;
    };

    // Gemma's template probes `message['tool_calls']` every turn, so an assistant turn
    // without one hits the missing-key path.
    let messages = vec![
        Message::new("user", "Hey"),
        Message::new("assistant", "Hi"),
        Message::new("user", "What's the weather?"),
    ];
    let tokens = enc
        .encode_messages_ref(&messages, None, true, None)
        .expect("must not crash");
    assert!(!tokens.is_empty());
}

/// Off by default so the suite stays offline.
#[test]
fn network_path_actually_downloads() {
    if env::var("MAMMOTH_UNIVERSAL_NETWORK_TESTS").ok().as_deref() != Some("1") {
        eprintln!("skipping: set MAMMOTH_UNIVERSAL_NETWORK_TESTS=1 to enable");
        return;
    }
    let mut enc = Universal::new("HuggingFaceTB/SmolLM2-360M-Instruct", Config::default())
        .expect("network download failed");
    let messages = vec![Message::new("user", "hello")];
    let tokens = enc
        .encode_messages_ref(&messages, None, true, None)
        .expect("encode failed");
    assert!(!tokens.is_empty());
    eprintln!("SmolLM2 tokens: {tokens:?}");
}

/// Metaspace and `clean_up_tokenization_spaces` re-normalization must stay prefix-stable
/// under the windowed detokenizer.
#[test]
fn universal_incremental_decode_matches_whole() {
    // SentencePiece/metaspace first: the worst case for prefix-stable decode.
    let candidates = [
        "mistralai/Mistral-7B-Instruct-v0.2",
        "Qwen/Qwen2.5-7B-Instruct",
        "HuggingFaceTB/SmolLM2-135M-Instruct",
    ];
    let model_id = candidates.iter().copied().find(|id| {
        cached_file(id, "tokenizer.json").is_some()
            && cached_file(id, "tokenizer_config.json").is_some()
    });
    let Some(model_id) = model_id else {
        eprintln!("skipping: no candidate Universal model in HF cache");
        return;
    };

    eprintln!("universal incremental-decode test using {model_id}");
    let tok = for_model(model_id, Config::default(), BuildMode::Auto)
        .unwrap_or_else(|e| panic!("for_model({model_id}) failed: {e}"));

    // Double spaces, space-before-punctuation, multi-byte runes: the three triggers.
    let ids = tok
        .encode_text("Hello  world . 你好  café —  résumé\tfin")
        .expect("encode_text");

    let whole = StreamDecode::decode_result(&tok, &ids, true).into_string();
    let mut dec = IncrementalDecoder::new(&[], true);
    let mut out = String::new();
    for &id in &ids {
        out.push_str(&dec.step(&tok, id));
    }
    out.push_str(&dec.finish(&tok));

    assert_eq!(
        out, whole,
        "universal incremental decode must match whole ({model_id})"
    );
}

/// GLM-5.3's template keeps an earlier turn's reasoning unless `clear_thinking`
/// is set; through the real encoder a request that leaves it unset keeps it.
#[test]
fn glm_5_3_keeps_earlier_reasoning_by_default() {
    let Some(mut enc) = cached_encoder("zai-org/GLM-5.3") else {
        return;
    };
    let mut answer = Message::new("assistant", "A1");
    answer.reasoning_content = Some("R1".to_string());
    let messages = vec![
        Message::new("user", "Q1"),
        answer,
        Message::new("user", "Q2"),
    ];
    let mut prompt = |kwargs: serde_json::Value| {
        let kwargs = kwargs.as_object().cloned();
        let ids = enc
            .encode_messages(&messages, None, true, kwargs.as_ref())
            .expect("encodes");
        enc.decode_result(&ids, false).into_string()
    };
    let kept = prompt(json!({}));
    assert!(kept.contains("<think>R1</think>A1"), "{kept:?}");
    let cleared = prompt(json!({ "clear_thinking": true }));
    assert!(cleared.contains("<think></think>A1"), "{cleared:?}");
    assert!(!cleared.contains("R1"), "{cleared:?}");
}
