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
//! The chat encoders talk to the BPE algorithm underneath through two
//! trait-object-safe primitives:
//!
//!   * [`TextEncode`] — `text -> tokens`, the append-into primitive a framing
//!     drives while interleaving structural framing (role names, separators).
//!   * [`TextDecode`] — `tokens -> text`, used by the whole-sequence and
//!     streaming detokenizers.
//!
//! Splitting encode from decode lets the decode-only HuggingFace engine
//! ([`HfEngine`]) implement just [`TextDecode`]. Universal renders and encodes
//! inside its framing (its encode is fallible), so it never encodes through the
//! seam, and the type system proves that rather than a runtime `unreachable!`.
//!
//! Two engines back the five chat families:
//!
//!   * [`tokenizer_core::Tokenizer`] (backtracking or applicative BPE, depending on
//!     the family) — Kimi K2, Kimi K2.5, DeepSeek, Gemma 4 (encode + decode).
//!   * [`HfEngine`] over the HuggingFace `tokenizers::Tokenizer` — Universal
//!     (decode only).
//!
//! The forwarding impls are zero-cost: each method calls the engine's existing
//! inherent method, so tokens stay byte-identical to the pre-seam call sites.
//! `encode_text_into` takes a concrete `&str` rather than the generic
//! [`Normalizable`](tokenizer_core::Normalizable) bound on
//! [`Tokenizer::encode_text_only_into`] so the trait stays object-safe; the
//! `&str` call site monomorphizes with no runtime cost.

use tokenizer_core::{DecodeResult, Tokenizer};

/// The `text -> tokens` primitive a chat-encoder framing drives.
///
/// `encode_text_into` appends to `out` (rather than returning a `Vec`) to keep
/// the zero-extra-allocation framing the per-message fast paths rely on. `Sync`
/// because the per-message shell shares the engine by `&` across rayon workers.
pub trait TextEncode: Sync {
    /// Append the content-only BPE encoding of `text` to `out` (no chat framing
    /// and no added BOS/EOS; the engine's own special-token rules still apply).
    fn encode_text_into(&self, text: &str, out: &mut Vec<u32>);

    /// Append `text` as a chat message's content: a registered special token's
    /// string becomes its id, as HF's tokenizer matches added tokens anywhere in
    /// a rendered prompt. Structural text a framing spells itself goes through
    /// [`encode_text_into`](Self::encode_text_into) instead.
    fn encode_content_into(&self, text: &str, out: &mut Vec<u32>);
}

/// The `tokens -> text` primitive the whole-sequence and streaming
/// detokenizers drive.
pub trait TextDecode {
    /// Decode for the streaming detokenizer, distinguishing a complete decode
    /// from one that ends mid-UTF-8-sequence (emit on `Complete`, hold back on
    /// `Partial`).
    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult;

    /// Whole-sequence decode to raw UTF-8 bytes. Only [`HfEngine`] returns `None`;
    /// the byte-level engines decode invalid bytes lossily.
    fn decode_raw(&self, tokens: &[u32], skip_special_tokens: bool) -> Option<Vec<u8>>;
}

impl TextEncode for Tokenizer {
    #[inline]
    fn encode_text_into(&self, text: &str, out: &mut Vec<u32>) {
        self.encode_text_only_into::<&str>(text, out);
    }

    #[inline]
    fn encode_content_into(&self, text: &str, out: &mut Vec<u32>) {
        self.encode_into::<&str>(text, None, out);
    }
}

impl TextDecode for Tokenizer {
    #[inline]
    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        Tokenizer::decode_result(self, tokens, skip_special_tokens)
    }

    #[inline]
    fn decode_raw(&self, tokens: &[u32], skip_special_tokens: bool) -> Option<Vec<u8>> {
        Some(self.decode_with(tokens, skip_special_tokens).into_bytes())
    }
}

/// Decode-only engine over the HuggingFace `tokenizers::Tokenizer` (Universal's
/// engine). Universal's encode is fallible and allocating, so it stays inside
/// the framing's render path; implementing only [`TextDecode`] makes "Universal
/// never encodes through the seam" a compile-time fact.
pub struct HfEngine<'a>(pub &'a tokenizers::Tokenizer);

impl TextDecode for HfEngine<'_> {
    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        // HF already byte-decodes; a trailing U+FFFD marks a multi-byte rune
        // split across token boundaries, held back as Partial rather than
        // emitted mid-stream.
        match self.0.decode(tokens, skip_special_tokens) {
            Ok(s) if s.ends_with('\u{FFFD}') => DecodeResult::Partial(s),
            Ok(s) => DecodeResult::Complete(s),
            // A hard decode error is rare; emit nothing rather than fail the
            // stream (the offending id contributes no visible text).
            Err(_) => DecodeResult::Complete(String::new()),
        }
    }

    fn decode_raw(&self, tokens: &[u32], skip_special_tokens: bool) -> Option<Vec<u8>> {
        self.0
            .decode(tokens, skip_special_tokens)
            .map(String::into_bytes)
            .ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_encode_text_into_matches_inherent() {
        let tok = tokenizer_core::kimi_k2();
        let text = "Hello 你好 world\n<tool_call>function";
        let mut via_trait = Vec::new();
        TextEncode::encode_text_into(tok, text, &mut via_trait);
        let mut direct = Vec::new();
        tok.encode_text_only_into::<&str>(text, &mut direct);
        assert_eq!(via_trait, direct);
    }

    #[test]
    fn tokenizer_decode_matches_inherent() {
        let tok = tokenizer_core::kimi_k2();
        let ids = tok.encode("Hello 你好 world", None);
        assert_eq!(
            TextDecode::decode_raw(tok, &ids, true),
            Some(tok.decode_with(&ids, true).into_bytes()),
        );
        assert_eq!(
            TextDecode::decode_result(tok, &ids, true),
            Tokenizer::decode_result(tok, &ids, true),
        );
    }

    #[test]
    fn applicative_encode_text_into_matches_inherent() {
        let tok = tokenizer_core::gemma4_tokenizer();
        // A space exercises the metaspace path the applicative engine applies.
        let text = "Hello world this is a test";
        let mut via_trait = Vec::new();
        TextEncode::encode_text_into(tok, text, &mut via_trait);
        assert_eq!(via_trait, tok.encode(text, None));
    }

    #[test]
    fn applicative_decode_matches_inherent() {
        let tok = tokenizer_core::gemma4_tokenizer();
        let ids = tok.encode("Hello world", None);
        assert_eq!(
            TextDecode::decode_raw(tok, &ids, true),
            Some(tok.decode_with(&ids, true).into_bytes()),
        );
        assert_eq!(
            TextDecode::decode_result(tok, &ids, true),
            Tokenizer::decode_result(tok, &ids, true),
        );
    }
}
