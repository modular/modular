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

//! The packed allow-mask a backend fills and the engine kernel that applies it.

use formatspec_wire::{TokenId, VocabSize};

/// A single sequence's packed allow-mask: `ceil(vocab/32)` words, bit `t & 31`
/// of word `t >> 5` set iff token `t` is allowed. This is the layout xgrammar
/// emits, so a backend fills it with a word-for-word copy, and the same packed
/// bytes cross to the on-device sampler without per-token expansion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenMask {
    vocab_size: VocabSize,
    words: Vec<u32>,
}

impl TokenMask {
    #[must_use]
    pub fn new_disallow_all(vocab_size: VocabSize) -> Self {
        Self {
            vocab_size,
            words: vec![0; vocab_size.mask_words()],
        }
    }

    #[must_use]
    pub fn vocab_size(&self) -> VocabSize {
        self.vocab_size
    }

    pub fn clear_to_disallow_all(&mut self) {
        self.words.iter_mut().for_each(|w| *w = 0);
    }

    pub fn set_allow_all(&mut self) {
        self.words.iter_mut().for_each(|w| *w = u32::MAX);
    }

    pub fn set_allowed(&mut self, token: TokenId) {
        if token.get() < self.vocab_size.get() {
            self.words[token.index() >> 5] |= 1 << (token.get() & 31);
        }
    }

    #[must_use]
    pub fn is_allowed(&self, token: TokenId) -> bool {
        token.get() < self.vocab_size.get()
            && (self.words[token.index() >> 5] >> (token.get() & 31)) & 1 == 1
    }

    /// Whether any token is allowed. A filled mask with none is a dead grammar
    /// state: sampling from it would pick a token the grammar forbids.
    #[must_use]
    pub fn any_allowed(&self) -> bool {
        self.words.iter().any(|word| *word != 0)
    }

    #[must_use]
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn words_mut(&mut self) -> &mut [u32] {
        &mut self.words
    }
}

/// The fixed engine apply kernel (CPU reference): set disallowed tokens to
/// `-inf` before sampling. A free function, not a backend method: every backend
/// only fills a [`TokenMask`], and the engine owns apply so the mask stays
/// graph-resident and backend-independent. The GPU sampler is the device
/// equivalent (`ops.where(bitmask, logits, -inf)`).
pub fn apply_mask_inplace_f32(logits: &mut [f32], mask: &TokenMask) {
    for (t, l) in logits.iter_mut().enumerate() {
        if !mask.is_allowed(TokenId(t as u32)) {
            *l = f32::NEG_INFINITY;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_pack_and_apply() {
        let mut m = TokenMask::new_disallow_all(VocabSize(40));
        m.set_allowed(TokenId(0));
        m.set_allowed(TokenId(33));
        assert!(m.is_allowed(TokenId(0)) && m.is_allowed(TokenId(33)));
        assert!(!m.is_allowed(TokenId(1)) && !m.is_allowed(TokenId(32)));
        assert_eq!(m.words().len(), 2); // ceil(40/32)

        let mut logits = vec![1.0f32; 40];
        apply_mask_inplace_f32(&mut logits, &m);
        assert_eq!(logits[0], 1.0);
        assert_eq!(logits[33], 1.0);
        assert_eq!(logits[1], f32::NEG_INFINITY);
    }
}
