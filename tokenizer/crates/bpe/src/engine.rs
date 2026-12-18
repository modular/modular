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
//! What a tokenizer needs from the thing that turns bytes into ids.
//!
//! The contract is deliberately not a BPE contract. It names a vocabulary, a
//! piece, a workspace and an output buffer, and says nothing about merges,
//! ranks or split tables -- so a Unigram (Viterbi over a lattice) or WordPiece
//! (longest-match-first) engine can implement it with nothing else in the
//! stack changing. The piece cache, the segmenters, the special-token scan and
//! parallel encode are all written against this trait, and a new engine
//! inherits them.
//!
//! Callers hold a closed enum that implements this by delegation rather than a
//! `dyn Engine`: the per-piece call is a handful of nanoseconds, so it must
//! inline.

use crate::{row_spans::RowSpans, token_table::TokenTable, workspace::Workspace};

/// Turns bytes into token ids, for one vocabulary.
pub trait Engine {
    /// The rows this engine emits ids into.
    fn vocab(&self) -> &TokenTable;

    /// Encode one piece a segmenter produced, appending its ids to `out`.
    ///
    /// `piece` is whatever the segmenter cut, already normalized. The
    /// workspace carries the scratch this needs; nothing is kept between
    /// calls except through it.
    fn encode_piece(&self, piece: &[u8], ws: &mut Workspace, out: &mut Vec<u32>);

    /// The one id a whole pre-token encodes to before any merge runs, for an
    /// engine that looks the word up first, as HF's `ignore_merges` does.
    ///
    /// Apart from [`encode_piece`](Self::encode_piece) because only a whole
    /// pre-token takes it: a piece cut out of a longer one merges as the longer
    /// one would have, so a row its merges never reach must not appear there.
    fn whole_piece(&self, piece: &[u8]) -> Option<u32> {
        let _ = piece;
        None
    }

    /// Encode one whole pre-token: [`whole_piece`](Self::whole_piece), else
    /// [`encode_piece`](Self::encode_piece).
    #[inline]
    fn encode_pretoken(&self, piece: &[u8], ws: &mut Workspace, out: &mut Vec<u32>) {
        match self.whole_piece(piece) {
            Some(id) => out.push(id),
            None => self.encode_piece(piece, ws, out),
        }
    }

    /// Encode text no segmenter cut, appending its ids to `out`.
    ///
    /// Separate from [`encode_piece`](Self::encode_piece) because an engine
    /// may treat a whole segment differently from a pre-token -- and because
    /// a piece cache in front of the segmenter must not be asked to memoize a
    /// whole document.
    fn encode_text(&self, text: &str, ws: &mut Workspace, out: &mut Vec<u32>);

    /// How many ids [`encode_piece`](Self::encode_piece) would produce.
    fn count_piece(&self, piece: &[u8], ws: &mut Workspace) -> usize;

    /// [`count_piece`](Self::count_piece), abandoning the piece once the count
    /// would exceed `limit`. An engine with no cheaper way to know may simply
    /// count.
    fn count_piece_till_limit(
        &self,
        piece: &[u8],
        limit: usize,
        ws: &mut Workspace,
    ) -> Option<usize>;

    /// How many ids [`encode_pretoken`](Self::encode_pretoken) would produce.
    #[inline]
    fn count_pretoken(&self, piece: &[u8], ws: &mut Workspace) -> usize {
        match self.whole_piece(piece) {
            Some(_) => 1,
            None => self.count_piece(piece, ws),
        }
    }

    /// [`count_pretoken`](Self::count_pretoken), abandoning the piece once the
    /// count would exceed `limit`.
    #[inline]
    fn count_pretoken_till_limit(
        &self,
        piece: &[u8],
        limit: usize,
        ws: &mut Workspace,
    ) -> Option<usize> {
        match self.whole_piece(piece) {
            Some(_) => (limit >= 1).then_some(1),
            None => self.count_piece_till_limit(piece, limit, ws),
        }
    }

    /// Append what `id` decodes to.
    ///
    /// The default is the row itself, which is right for every engine whose
    /// rows are literal bytes; one whose vocabulary spells some bytes
    /// indirectly (SentencePiece's `<0xHH>`) overrides it.
    fn decode_token_into(&self, id: u32, out: &mut Vec<u8>) {
        out.extend_from_slice(self.vocab().row(id));
    }

    /// The rows a cut inside a piece must not fall across, when this engine
    /// can answer the question at all.
    ///
    /// `None` is the honest answer for an engine whose symbols are not
    /// spelled in the piece's own alphabet, and the default, so an engine
    /// added later opts in rather than inheriting a claim about itself. See
    /// [`crate::row_spans`] for what the answer proves and for the two
    /// conditions under which it is available.
    fn row_spans(&self) -> Option<RowSpans<'_>> {
        None
    }

    /// Identity of this engine's vocabulary, for a cache that must not serve
    /// another one's ids. The rows alone by default; an engine whose output
    /// also depends on data beside them (a merge order, a lattice's scores)
    /// folds that in too.
    fn vocab_fingerprint(&self) -> u64 {
        self.vocab().digest()
    }

    /// Rows in the vocabulary, holes included.
    fn num_tokens(&self) -> usize {
        self.vocab().len()
    }

    /// The bytes of `id`, empty when the vocabulary has no such row.
    #[inline]
    fn token_bytes(&self, id: u32) -> &[u8] {
        self.vocab().row(id)
    }
}
