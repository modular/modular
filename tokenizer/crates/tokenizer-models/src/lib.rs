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
//! Per-family chat tokenizers for the models Mammoth serves.
//!
//! Each family implements [`ChatTokenizer`] and is selected by model name
//! through [`dispatch::for_model`] into the [`dispatch::FamilyTokenizer`] enum.
//! The fast paths read their family's tables from a file and render the
//! checkpoint's own chat template, which the library knows only by its
//! SHA-256: it ships no vendor's vocabulary or template.

pub mod cache;
pub mod chat_message;
mod control_tokens;
pub mod deepseek_v3;
pub mod deepseek_v4;
pub mod deepseek_v41;
pub mod dispatch;
pub(crate) mod engine;
pub mod engram;
pub mod gemma4;
pub mod glm5;
mod glm5_tool_results;
pub mod hy4;
mod kimi_common;
pub mod kimi_k2;
pub mod kimi_k25;
pub mod kimi_k3;
mod kimi_tool_ts;
pub mod llama3;
pub mod mimo_v2;
pub mod mistral_large4;
pub mod muse_spark;
pub mod nemotron_35_lightning;
mod per_message;
/// Public only so `tests/python_repr.rs` can sweep it against a real CPython.
#[doc(hidden)]
pub mod python;
pub mod qwen35;
pub mod raw;
pub(crate) mod reasoning_check;
#[cfg(test)]
mod reasoning_specs;
#[cfg(test)]
mod reasoning_wiring;
mod strftime;
pub mod template;
mod template_json;
#[doc(hidden)]
pub mod testing;
pub mod universal;
mod whole_prompt;

use std::cell::Cell;

use raw::RawMessage;
/// Generic vocabulary reader for byte-level and byte-fallback BPE
/// `tokenizer.json` files, for a consumer holding the model's files rather than
/// a family's tables.
pub use tokenizer_core::byte_level;
/// Streaming incremental detokenization, which `dispatch::FamilyTokenizer`
/// implements so callers can drive one over any family.
pub use tokenizer_core::incremental;

/// The chat-encoding contract every family in this crate implements, and what
/// family dispatch uses. Distinct from the low-level byte-level BPE
/// [`tokenizer_core::Tokenizer`].
///
/// `encode_chat` borrows the result from the encoder's internal buffer, so
/// callers must consume it before the next mutating call on the same encoder.
/// Errors use code 3 for encode/decode failures and 5 for invalid requests.
pub trait ChatTokenizer: Send {
    fn encode_chat(
        &mut self,
        raw: &[RawMessage<'_>],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> Result<&[u32], i32>;

    fn decode_raw(&self, tokens: &[u32]) -> Result<Vec<u8>, i32>;
}

/// Split by who is at fault: an encode or decode failure is ours, while a chat
/// template calling `raise_exception` is the request's, so the orchestrator can
/// answer 400 instead of 500.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EncoderError {
    EncodeFailed,
    DecodeFailed,
    InvalidRequest,
}

impl EncoderError {
    /// Which side a chat-template render failure belongs to. `raise_exception`
    /// is registered to produce `InvalidOperation`, so that kind is the
    /// request's fault; every other kind is a regression in ours, which a 400
    /// would hide behind a client error.
    ///
    /// A rejection also records the template's message for
    /// [`take_request_rejection`], since the error code cannot carry it.
    pub(crate) fn from_render(err: &minijinja::Error) -> Self {
        if err.kind() == minijinja::ErrorKind::InvalidOperation {
            REQUEST_REJECTION.set(err.detail().map(str::to_owned));
            EncoderError::InvalidRequest
        } else {
            EncoderError::EncodeFailed
        }
    }

    /// Refuses a request from a hand-written renderer and records `reason`
    /// for [`take_request_rejection`], as [`Self::from_render`] does for a
    /// template's own `raise_exception`.
    pub(crate) fn reject(reason: impl std::fmt::Display) -> i32 {
        REQUEST_REJECTION.set(Some(reason.to_string()));
        EncoderError::InvalidRequest.to_code()
    }

    /// Error codes consumed by native request adapters.
    pub(crate) const fn to_code(self) -> i32 {
        match self {
            EncoderError::EncodeFailed | EncoderError::DecodeFailed => 3,
            EncoderError::InvalidRequest => 5,
        }
    }
}

thread_local! {
    static REQUEST_REJECTION: Cell<Option<String>> = const { Cell::new(None) };
}

/// Takes the message of the last request rejection on this thread, from a chat
/// template or a hand-written renderer, so a caller holding code 5 from an
/// encode it just ran can tell the client why.
pub fn take_request_rejection() -> Option<String> {
    REQUEST_REJECTION.take()
}

#[cfg(test)]
pub(crate) use tokenizer_core::gemma4_tokenizer;

#[cfg(test)]
mod tests {
    use super::EncoderError;

    #[test]
    fn encoder_error_codes_are_pinned() {
        assert_eq!(EncoderError::EncodeFailed.to_code(), 3);
        assert_eq!(EncoderError::DecodeFailed.to_code(), 3);
        assert_eq!(EncoderError::InvalidRequest.to_code(), 5);
    }
}
