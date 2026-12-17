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
//! Stateful incremental detokenization for streaming generation.
//!
//! In a tokens-only ("disconnected") serving path the orchestrator turns each
//! generated token id into user-visible text in real time. Re-decoding the
//! whole sequence on every token is O(n²) over a generation; this decoder
//! keeps a small rolling window (`prefix_offset`/`read_offset`) and decodes
//! only the unemitted tail, emitting new text once it forms complete UTF-8.
//! It holds back a multi-byte rune split across token boundaries (no spurious
//! U+FFFD mid-stream). This is the same scheme NVIDIA Dynamo and vLLM's Rust
//! frontend use; the seed offset matches TGI/vLLM as well.
//!
//! The decoder state ([`IncrementalDecoder`]) is independent of the tokenizer:
//! the backing tokenizer is passed to [`step`](IncrementalDecoder::step) /
//! [`finish`](IncrementalDecoder::finish) on each call. This keeps the state a
//! plain owned struct and lets one shared tokenizer
//! drive many concurrent per-stream decoders. Callers MUST pass the same
//! tokenizer for the life of a given decoder.

use crate::DecodeResult;

/// Number of preceding tokens to seed the rolling window with so the first
/// generated token decodes with correct leading-space / BPE-merge context.
/// Mirrors TGI/vLLM/Dynamo's `INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET`.
const INITIAL_OFFSET: usize = 5;

/// A tokenizer that can classify a decoded id slice as complete or partial.
/// Implemented by [`crate::Tokenizer`]; the orchestrator implements it for its
/// family-dispatch enum to drive streaming decode over any backend (BPE fast
/// paths + the HuggingFace Universal fallback).
pub trait StreamDecode {
    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult;
}

impl StreamDecode for crate::Tokenizer {
    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        crate::Tokenizer::decode_result(self, tokens, skip_special_tokens)
    }
}

impl<T: StreamDecode + ?Sized> StreamDecode for &T {
    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        (**self).decode_result(tokens, skip_special_tokens)
    }
}

/// Largest byte index `<= index` that is a char boundary of `s`. Guards the
/// suffix slice against a non-monotonic re-decode (a later token can
/// re-normalize earlier text and move the boundary mid-rune; cf. vLLM
/// issue #17448). `str::floor_char_boundary` is still unstable, so this is
/// a small local equivalent.
fn floor_char_boundary(s: &str, index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    let mut i = index;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Streaming-detokenizer state that emits newly-decodable text one token at a
/// time in amortized O(1) per token. Construct with
/// [`IncrementalDecoder::new`] (seeding the prompt tokens for context), feed
/// generated tokens via [`step`](Self::step), and call [`finish`](Self::finish)
/// at end of stream to flush any held-back tail. The backing tokenizer is
/// supplied per call and must be the same one across a decoder's lifetime.
#[derive(Debug, Clone)]
pub struct IncrementalDecoder {
    skip_special_tokens: bool,
    all_token_ids: Vec<u32>,
    prefix_offset: usize,
    read_offset: usize,
}

impl IncrementalDecoder {
    /// Create a decoder seeded with the prompt token ids (so the first
    /// generated token's leading space / BPE merge resolves correctly).
    pub fn new(prompt_token_ids: &[u32], skip_special_tokens: bool) -> Self {
        let n = prompt_token_ids.len();
        Self {
            skip_special_tokens,
            all_token_ids: prompt_token_ids.to_vec(),
            prefix_offset: n.saturating_sub(INITIAL_OFFSET),
            read_offset: n,
        }
    }

    /// Feed one generated token id; returns the text that became fully
    /// decodable as a result. Returns an empty string when the token only
    /// extends an incomplete multi-byte sequence (held back until complete)
    /// or otherwise yields no new text yet.
    pub fn step<D: StreamDecode + ?Sized>(&mut self, decoder: &D, token_id: u32) -> String {
        self.all_token_ids.push(token_id);
        self.advance(decoder, false)
    }

    /// Flush any text still buffered at end of stream, including a trailing
    /// incomplete sequence (rendered lossily so nothing is dropped). Returns
    /// an empty string when everything has already been emitted.
    pub fn finish<D: StreamDecode + ?Sized>(&mut self, decoder: &D) -> String {
        self.advance(decoder, true)
    }

    /// All token ids observed so far (prompt + generated).
    pub fn token_ids(&self) -> &[u32] {
        &self.all_token_ids
    }

    fn advance<D: StreamDecode + ?Sized>(&mut self, decoder: &D, flush: bool) -> String {
        // Baseline: decode of the already-emitted window. Because we only
        // advance `read_offset` on a successful (complete) emit, this window
        // decodes cleanly during streaming. (Known limitation: if the seed
        // PROMPT itself ends mid-rune — a dangling lead byte as its last token,
        // which a real chat prompt never does, since it ends on framing tokens
        // — the first generated rune that completes it can be dropped. A
        // byte-level offset rewrite would remove that edge; not worth the risk
        // for an unreachable case on the production streaming path.)
        let prefix_len = decoder
            .decode_result(
                &self.all_token_ids[self.prefix_offset..self.read_offset],
                self.skip_special_tokens,
            )
            .text()
            .len();
        // Candidate: decode of the window extended to the newest token.
        let new = decoder.decode_result(
            &self.all_token_ids[self.prefix_offset..],
            self.skip_special_tokens,
        );
        // Mid-stream, hold back an incomplete trailing rune. On flush, emit
        // whatever remains (lossily) so the tail is never lost.
        if (!flush && new.is_partial()) || new.text().len() <= prefix_len {
            return String::new();
        }
        let cut = floor_char_boundary(new.text(), prefix_len);
        let emitted = new.text()[cut..].to_string();
        self.prefix_offset = self.read_offset;
        self.read_offset = self.all_token_ids.len();
        emitted
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap as StdHashMap;

    use super::*;

    /// Minimal `StreamDecode` stub: looks up each id's raw bytes and reuses
    /// the production byte-to-`DecodeResult` classification, so these tests
    /// exercise the same partial/complete boundary logic a real tokenizer
    /// does without needing one.
    struct ByteTok {
        rows: StdHashMap<u32, Vec<u8>>,
        metaspace: bool,
    }

    impl StreamDecode for ByteTok {
        fn decode_result(&self, tokens: &[u32], _skip_special_tokens: bool) -> DecodeResult {
            let mut bytes = Vec::new();
            for &t in tokens {
                if let Some(row) = self.rows.get(&t) {
                    bytes.extend_from_slice(row);
                }
            }
            crate::decode_result_from_bytes(bytes, self.metaspace)
        }
    }

    fn byte_tok(entries: &[(Vec<u8>, u32)], metaspace: bool) -> ByteTok {
        ByteTok {
            rows: entries.iter().map(|(b, id)| (*id, b.clone())).collect(),
            metaspace,
        }
    }

    fn drive(tok: &ByteTok, prompt: &[u32], r#gen: &[u32]) -> String {
        let mut dec = IncrementalDecoder::new(prompt, false);
        let mut out = String::new();
        for &t in r#gen {
            out.push_str(&dec.step(tok, t));
        }
        out.push_str(&dec.finish(tok));
        out
    }

    #[test]
    fn streams_ascii_one_token_at_a_time() {
        let tok = byte_tok(
            &[
                (b"h".to_vec(), 1),
                (b"e".to_vec(), 2),
                (b"l".to_vec(), 3),
                (b"o".to_vec(), 4),
            ],
            false,
        );
        assert_eq!(drive(&tok, &[], &[1, 2, 3, 3, 4]), "hello");
    }

    #[test]
    fn holds_partial_multibyte_until_complete() {
        // 你 = E4 BD A0 across three single-byte tokens: nothing emits until
        // the rune is complete, then "你" emits in one go.
        let tok = byte_tok(&[(vec![0xE4], 1), (vec![0xBD], 2), (vec![0xA0], 3)], false);
        let mut dec = IncrementalDecoder::new(&[], false);
        assert_eq!(dec.step(&tok, 1), "");
        assert_eq!(dec.step(&tok, 2), "");
        assert_eq!(dec.step(&tok, 3), "你");
        assert_eq!(dec.finish(&tok), "");
    }

    #[test]
    fn interleaves_ascii_and_multibyte() {
        // "a你b": the rune spanning tokens must not corrupt the surrounding
        // ASCII, and the full stream reconstructs exactly.
        let tok = byte_tok(
            &[
                (b"a".to_vec(), 10),
                (b"b".to_vec(), 11),
                (vec![0xE4], 1),
                (vec![0xBD], 2),
                (vec![0xA0], 3),
            ],
            false,
        );
        assert_eq!(drive(&tok, &[], &[10, 1, 2, 3, 11]), "a你b");
    }

    #[test]
    fn does_not_re_emit_prompt_context() {
        // Seeding the prompt token must not echo prompt text; only generated
        // tokens are emitted.
        let tok = byte_tok(&[(b"h".to_vec(), 1), (b"i".to_vec(), 2)], false);
        let mut dec = IncrementalDecoder::new(&[1], false);
        assert_eq!(dec.step(&tok, 2), "i");
        assert_eq!(dec.finish(&tok), "");
    }

    #[test]
    fn finish_flushes_incomplete_trailing_sequence_lossily() {
        // Stream ends mid-rune: step holds back, finish emits the lossy tail
        // so nothing is silently dropped.
        let tok = byte_tok(&[(vec![0xE4], 1)], false);
        let mut dec = IncrementalDecoder::new(&[], false);
        assert_eq!(dec.step(&tok, 1), "");
        assert_eq!(dec.finish(&tok), "\u{FFFD}");
    }

    #[test]
    fn metaspace_space_emits_as_space_once_complete() {
        // ▁ = E2 96 81 under metaspace becomes a space, and only after the
        // full marker arrives.
        let tok = byte_tok(&[(vec![0xE2], 1), (vec![0x96], 2), (vec![0x81], 3)], true);
        let mut dec = IncrementalDecoder::new(&[], false);
        assert_eq!(dec.step(&tok, 1), "");
        assert_eq!(dec.step(&tok, 2), "");
        assert_eq!(dec.step(&tok, 3), " ");
    }
}
