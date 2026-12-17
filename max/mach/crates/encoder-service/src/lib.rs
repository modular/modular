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
//! `encoder-service` — the composition root for the multimodal encoder.
//!
//! It binds one model per deployment: the model name resolves to its tokenizer
//! (our fast `tokenizer-models`, which applies the model's chat template) and,
//! for a registered model, its [`multimodal`] vision config. This is the
//! transport-free core of the encode step; a CLI (`main.rs`) drives it today and
//! an HTTP/gRPC transport wraps the same functions later.

use encoder_request::{ChatCompletionRequest, Message};
use multimodal::{Profile, VisionConfig, profile};
use tokenizer_models::{
    ChatTokenizer,
    cache::Config,
    dispatch::{BuildMode, for_model},
    raw::{RawContent, RawMessage},
};

mod encode;
#[cfg(feature = "serve")]
pub mod serve;
pub use encode::{EncodeError, MediaTokens, encode_media};

/// Encodes a single user `prompt` for `model` using the model's own chat
/// template and tokenizer (via `tokenizer-models`). `BuildMode::Auto` takes the
/// fast BPE path for a hand-optimized family (gemma4, deepseek, kimi) and falls
/// back to the `universal` `HuggingFace` path otherwise.
///
/// # Errors
///
/// Returns the failure reason if the tokenizer cannot be built (e.g. a
/// `universal` model whose files are unavailable) or if encoding fails.
pub fn encode_prompt(model: &str, prompt: &str) -> Result<Vec<u32>, String> {
    let mut tokenizer = for_model(model, Config::default(), BuildMode::Auto)?;
    let messages = [RawMessage {
        role: "user",
        content: Some(RawContent::Text(prompt)),
        name: None,
        reasoning_content: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }];
    tokenizer
        .encode_chat(&messages, None, true, None)
        .map(<[u32]>::to_vec)
        .map_err(|status| format!("encode_chat failed with status {status}"))
}

/// Encodes a whole parsed chat `request` (all messages, in prompt order) for
/// `model`, applying that model's chat template. Each message contributes its
/// text; `Parts` content is joined (media splicing lands with the pipeline).
///
/// # Errors
///
/// Returns the failure reason if the tokenizer cannot be built or encoding fails.
pub fn encode_request(
    model: &str,
    request: &ChatCompletionRequest<'_>,
) -> Result<Vec<u32>, String> {
    let mut tokenizer = for_model(model, Config::default(), BuildMode::Auto)?;
    // `RawMessage` borrows: role borrows straight from the request (zero-copy),
    // and each message's text is materialized once (`Parts` content is joined).
    let texts: Vec<String> = request.messages.iter().map(Message::text).collect();
    let messages: Vec<RawMessage<'_>> = request
        .messages
        .iter()
        .zip(&texts)
        .map(|(m, text)| RawMessage {
            role: m.role.as_ref(),
            content: Some(RawContent::Text(text)),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        })
        .collect();
    tokenizer
        .encode_chat(&messages, None, true, None)
        .map(<[u32]>::to_vec)
        .map_err(|status| format!("encode_chat failed with status {status}"))
}

/// The registered vision config for `model`, or `None` if the model is not in
/// the [`multimodal`] registry. Resolves the model's [`Profile`] and returns its
/// vision config; a real deployment resolves the profile once at startup rather
/// than per call.
#[must_use]
pub fn vision_config(model: &str) -> Option<VisionConfig> {
    profile(model).map(Profile::vision)
}

/// The effective per-image byte cap for `model`: the model's own cap tightened
/// by `override_cap` (`0` = no override; `0` on both sides = unbounded), or
/// `None` if `model` is not registered. The HTTP binary binds its `http(s)`
/// fetcher to this so an `http(s)` fetch enforces the same per-model cap an
/// inline/`data:` payload gets (`encoder_fetch::resolve` applies no cap to
/// `http(s)` itself), and it doubles as a fail-fast model check at startup.
#[must_use]
pub fn effective_image_cap(model: &str, override_cap: u64) -> Option<u64> {
    profile(model).map(|p| encode::effective_cap(p.max_image_bytes(), override_cap))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma4_encodes_a_prompt_offline() {
        // gemma4 takes the test tables and the vendored chat template, so this needs no
        // network or checkpoint files.
        let tokens = encode_prompt("gemma-4", "hello world").expect("gemma4 encodes offline");
        assert!(!tokens.is_empty());
    }

    #[test]
    fn gemma4_encodes_a_full_request() {
        use encoder_request::{Content, Message};
        let request = ChatCompletionRequest {
            model: "gemma4".into(),
            messages: vec![Message {
                role: "user".into(),
                content: Content::Text("hello world".into()),
            }],
        };
        let tokens = encode_request("gemma-4", &request).expect("gemma4 encodes a request");
        assert!(!tokens.is_empty());
    }

    #[test]
    fn both_target_models_have_a_vision_config() {
        assert!(vision_config("gemma4").is_some());
        assert!(vision_config("minimax-m3").is_some());
        assert!(vision_config("not-a-model").is_none());
    }
}
