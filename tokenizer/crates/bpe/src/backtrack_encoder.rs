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
use crate::{bitfield::BitField, byte_pair_encoding::BytePairEncoding};

/// This can be thought of as a lazy variation of the dynamic programming approach.
/// It only computes those states which have to be visited in order to compute the tokenization
/// for a given input text.
/// It keeps track of visited states in a bitfield and only remembers the tokenization
/// of the currently processed dynamic programming state.
///
/// The biggest downside of this approach is that the search for the longest leftmost match
/// has to be reset at every (backtracking) step which is still a net win in practice compared to other approaches.
///
/// Both buffers are borrowed from the caller's [`Workspace`](crate::Workspace)
/// rather than owned: one pass over a four-byte pre-token cannot pay for an
/// allocation, and moving them in and out of a scratch struct was the older
/// way of saying the same thing.
pub(crate) struct BacktrackEncoder<'a> {
    bpe: &'a BytePairEncoding,
    text: &'a [u8],
    tokens: &'a mut Vec<u32>,
    /// One bit per byte position: whether a token may end there.
    marks: &'a mut BitField,
    next_token: Option<u32>,
    pos: usize,
}

impl<'a> BacktrackEncoder<'a> {
    pub(crate) fn new(
        bpe: &'a BytePairEncoding,
        text: &'a [u8],
        tokens: &'a mut Vec<u32>,
        marks: &'a mut BitField,
    ) -> Self {
        tokens.clear();
        marks.reset(text.len() + 1);
        Self {
            bpe,
            text,
            tokens,
            marks,
            next_token: bpe.next_match(text),
            pos: 0,
        }
    }

    pub(crate) fn step(&mut self) -> Option<u32> {
        let mut token = self.next_token?;
        let last = self.tokens.last().copied();

        loop {
            let token_len = self.bpe.token_len(token);
            let end_pos = self.pos + token_len;

            if self.marks.is_set(end_pos)
                && last
                    .map(|last_token| self.bpe.is_valid_token_pair(last_token, token))
                    .unwrap_or(true)
            {
                self.tokens.push(token);
                self.pos = end_pos;
                // In principle, we could in some cases reuse the leftmost longest match iterator.
                // Especially when it has to look ahead, this could save scanning the input multiple times.
                // But on average this seems to be slower due to the overhead of storing the iterator as part of the struct.
                self.next_token = self.bpe.next_match(&self.text[end_pos..]);
                break;
            } else if let Some(shorter) = self.bpe.next_prefix(token) {
                token = shorter;
            } else {
                // Clearing the bitfield when we pop tokens saves a little bit of work...
                self.marks.clear(self.pos);
                self.tokens.pop();
                self.pos -= last.map(|t| self.bpe.token_len(t)).unwrap_or(0);
                self.next_token = last;
                break;
            }
        }

        self.next_token
    }

    pub(crate) fn count(&self) -> usize {
        self.tokens.len()
    }

    pub(crate) fn tokens(&self) -> &[u32] {
        self.tokens
    }
}
