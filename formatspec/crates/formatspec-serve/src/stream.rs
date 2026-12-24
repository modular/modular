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
//! One generation stream's incremental detokenizer.

use std::{fmt, sync::Arc};

use tokenizer_core::{
    DecodeResult,
    incremental::{IncrementalDecoder, StreamDecode as _},
};
use tokenizer_models::dispatch::FamilyTokenizer;

/// Whether a stream's text drops the framing tokens. Go passes `true` at its
/// only call site (`chattokenizer.Adapter.NewStreamDecoder`), and not for
/// looks: an output parser classifies framing tokens by id and needs their
/// text empty.
///
/// The load-bearing half is the tokens a spec does *not* name. A parser
/// ignores the text of its own markers either way, so `false` would read the
/// same for those — but a special outside the spec's marker set
/// (`<|endoftext|>`, a pad, a family special) would leak its literal spelling
/// into content. Not a parameter, because no caller wants the other value.
const SKIP_SPECIAL_TOKENS: bool = true;

/// How many trailing tokens [`StreamDecoder::finish`] looks through for one
/// that starts the last character: a character is at most four bytes, and
/// the rest is room for skipped specials among them.
const TAIL_RUN_TOKENS: usize = 8;

/// One generation stream's incremental detokenizer.
///
/// Finishing consumes the stream because flushing advances its window past
/// the emitted tail; subsequent decoding would silently lose context.
pub struct StreamDecoder {
    /// Held for the life of the stream: [`IncrementalDecoder`] re-decodes a
    /// rolling window on every step and must see the same tokenizer each
    /// time.
    tokenizer: Arc<FamilyTokenizer>,
    state: IncrementalDecoder,
}

impl StreamDecoder {
    /// A decoder over `tokenizer` for one stream, seeded with the prompt.
    ///
    /// The prompt ids set the rolling window's starting offsets, so the first
    /// generated token resolves its leading space and its BPE merges against
    /// what came before it rather than against nothing; they are context, and
    /// are never emitted.
    ///
    /// One per request, dropped at end of stream. The state is per stream and
    /// mutable, and the tokenizer it decodes against is shared and read-only,
    /// so there is nothing here to pool.
    #[must_use]
    pub fn new(tokenizer: Arc<FamilyTokenizer>, prompt_tokens: &[u32]) -> Self {
        StreamDecoder {
            state: IncrementalDecoder::new(prompt_tokens, SKIP_SPECIAL_TOKENS),
            tokenizer,
        }
    }

    /// Feeds one generated token id, returning the text that became fully
    /// decodable because of it.
    ///
    /// Empty when the token only extends an incomplete multi-byte sequence,
    /// which the decoder holds back until a later token completes it, and
    /// empty for a framing token, whose text this seam drops (see
    /// `SKIP_SPECIAL_TOKENS`).
    pub fn step(&mut self, token_id: u32) -> String {
        self.state.step(self.tokenizer.as_ref(), token_id)
    }

    /// How many ids the prompt has. Like [`prompt_tail`](Self::prompt_tail),
    /// meaningful before the first [`step`](Self::step).
    #[must_use]
    pub fn prompt_len(&self) -> usize {
        self.state.token_ids().len()
    }

    /// The text of the prompt's last `tokens` ids, decoded as the output is:
    /// what an output parser whose delimiters are text alone reads to learn
    /// which message the prompt left open. Meaningful before the first
    /// [`step`](Self::step), while every id this decoder holds is the
    /// prompt's.
    #[must_use]
    pub fn prompt_tail(&self, tokens: usize) -> String {
        let ids = self.state.token_ids();
        let tail = ids
            .get(ids.len().saturating_sub(tokens)..)
            .unwrap_or_default();
        self.tokenizer
            .decode_result(tail, SKIP_SPECIAL_TOKENS)
            .text()
            .to_owned()
    }

    /// Flushes whatever is still held back at end of stream.
    ///
    /// A character the last token left incomplete is dropped: nothing can
    /// complete it, and rendering its bytes would end the response in U+FFFD.
    /// Complete text held back with it is still flushed, and on the native
    /// families a U+FFFD the generation wrote is text like any other. A
    /// Universal byte-fallback decoder renders a cut character as one U+FFFD
    /// per byte, so all but the last of them remain.
    ///
    /// Consumes the decoder: there is nothing meaningful to feed a stream
    /// whose tail is already out. A caller that holds one in a struct field
    /// keeps it as an `Option` and takes it here.
    pub fn finish(mut self) -> String {
        let mut tail = self.state.finish(self.tokenizer.as_ref());
        // A flush renders a window that decoded partial, which ends in the
        // U+FFFD its last invalid bytes became. Those bytes are a cut-off
        // character only if the generation itself ends mid-character; a
        // U+FFFD the model wrote can end a partial window too.
        if tail.ends_with(char::REPLACEMENT_CHARACTER) && self.ends_mid_character() {
            tail.pop();
        }
        tail
    }

    /// Whether the generation's bytes end partway through a character.
    ///
    /// A run of tokens that starts on a character boundary decodes complete
    /// exactly when it ends on one, so the stream ends mid-character when no
    /// run of its last few tokens decodes to complete text. A run that
    /// decodes to nothing, a skipped special, decides nothing.
    fn ends_mid_character(&self) -> bool {
        let ids = self.state.token_ids();
        !(1..=ids.len().min(TAIL_RUN_TOKENS)).any(|count| {
            ids.get(ids.len() - count..).is_some_and(|run| {
                match self.tokenizer.decode_result(run, SKIP_SPECIAL_TOKENS) {
                    DecodeResult::Complete(text) => !text.is_empty(),
                    DecodeResult::Partial(_) => false,
                }
            })
        })
    }
}

impl fmt::Debug for StreamDecoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamDecoder")
            .field("family", &self.tokenizer.family_name())
            .finish_non_exhaustive()
    }
}
