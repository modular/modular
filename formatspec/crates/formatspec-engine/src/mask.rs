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
        let n = self.vocab_size.as_usize();
        let (full, rem) = (n / 32, n % 32);
        self.words[..full].iter().any(|w| *w != 0)
            || (rem != 0 && self.words[full] & ((1u32 << rem) - 1) != 0)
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

    #[test]
    fn any_allowed_ignores_bits_past_vocab_size() {
        // 33 tokens: word 1 bit 0 is token 32, bit 1 is past the vocabulary.
        let mut mask = TokenMask::new_disallow_all(VocabSize(33));
        mask.words_mut()[1] = 1 << 1;
        assert!(!mask.any_allowed());
        assert!((0..33).all(|token| !mask.is_allowed(TokenId(token))));

        mask.words_mut()[1] = 1;
        assert!(mask.any_allowed());
        assert!(mask.is_allowed(TokenId(32)));

        mask.words_mut()[0] = 1;
        mask.words_mut()[1] = 1 << 1;
        assert!(mask.any_allowed());

        assert!(!TokenMask::new_disallow_all(VocabSize(0)).any_allowed());
        assert!(!TokenMask::new_disallow_all(VocabSize(32)).any_allowed());
        let mut full = TokenMask::new_disallow_all(VocabSize(33));
        full.set_allow_all();
        assert!(full.any_allowed());

        // One word, vocabulary 31: bit 31 is past the vocabulary.
        let mut partial = TokenMask::new_disallow_all(VocabSize(31));
        partial.words_mut()[0] = 1 << 31;
        assert!(!partial.any_allowed());
        partial.words_mut()[0] = 1 << 30;
        assert!(partial.any_allowed());
        assert!(partial.is_allowed(TokenId(30)));
    }
}
