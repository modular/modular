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

//! Cross-process types shared by FormatSpec hosts and engines.

use std::fmt;

use serde::{Deserialize, Serialize};

mod render;
pub mod structural_tag;

pub use render::{
    BARE_KEY_LITERAL_FORBIDDEN, BARE_KEY_PATTERN_FORBIDDEN, BARE_KEY_TERMINAL, JsonWhitespace,
};
pub use structural_tag::{
    DecodeError, EncodeError, Gate, GrammarPayload, MAX_PAYLOAD_BYTES, SCHEMA_KEY, StructuralTag,
    canonical_json,
};

/// A vocabulary token ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TokenId(pub u32);

impl TokenId {
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for TokenId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// The number of token IDs in a vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VocabSize(pub u32);

impl VocabSize {
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    /// Returns the number of packed words required for one bit per token.
    #[must_use]
    pub const fn mask_words(self) -> usize {
        (self.0 as usize).div_ceil(32)
    }
}

/// A zero-based tool-call ordinal within one response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CallIndex(pub u32);

impl fmt::Display for CallIndex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// The vocabulary data required to construct a grammar backend.
#[derive(Debug, Clone)]
pub struct VocabInfo {
    /// The decoded byte representation of each token, indexed by token ID.
    pub encoded_vocab: Vec<Vec<u8>>,
    /// The number of entries in `encoded_vocab`.
    pub vocab_size: VocabSize,
    /// The end-of-sequence and stop token IDs.
    pub eos_token_ids: Vec<TokenId>,
    /// Special token IDs and their literal byte representations.
    pub specials: Vec<(TokenId, Vec<u8>)>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mask_covers_every_token_and_no_more() {
        assert_eq!(VocabSize(0).mask_words(), 0);
        assert_eq!(VocabSize(32).mask_words(), 1);
        assert_eq!(VocabSize(33).mask_words(), 2);
    }

    #[test]
    fn ids_display_as_bare_numbers() {
        assert_eq!(TokenId(7).to_string(), "7");
        assert_eq!(CallIndex(2).to_string(), "2");
    }
}
