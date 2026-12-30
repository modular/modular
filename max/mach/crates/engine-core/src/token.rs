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
//! Token ids, and the one crossing from what a sampler produced to the plain
//! `i64`s the engine appends and streams.

use std::fmt;

use smallvec::SmallVec;

/// Shared by request ingress and [`streamable_ids`].
#[must_use]
pub fn in_vocab(tok: i64, vocab_size: usize) -> bool {
    usize::try_from(tok).is_ok_and(|t| t < vocab_size)
}

/// A token id the sampler chose, or the absence of one.
///
/// Token 0 is a real vocabulary entry, so a row that produced nothing must not
/// report an id. [`get`](Self::get) is the only way to one, so callers cannot
/// skip that case. `repr(transparent)`: 8 bytes, like the id it replaces.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct SampledToken(i64);

impl SampledToken {
    /// [`unusable`](Self::unusable) if `id` is negative, which is how device
    /// tensors and the speculative machinery spell "no choice". The only route
    /// from a raw `i64`.
    #[must_use]
    pub const fn new(id: i64) -> Self {
        if id < 0 { Self::unusable() } else { Self(id) }
    }

    #[must_use]
    pub fn from_index(idx: usize) -> Self {
        i64::try_from(idx).map_or_else(|_| Self::unusable(), Self::new)
    }

    /// The row produced nothing the model can be said to have chosen.
    #[must_use]
    pub const fn unusable() -> Self {
        Self(-1)
    }

    #[must_use]
    pub const fn get(self) -> Option<i64> {
        if self.0 < 0 { None } else { Some(self.0) }
    }
}

impl fmt::Debug for SampledToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.get() {
            Some(id) => write!(f, "{id}"),
            None => f.write_str("unusable"),
        }
    }
}

/// Always a defect upstream of the sampler, never a client error. `Display` is
/// the operator-facing text `troubleshooting.md` documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unstreamable {
    NoToken,
    OutOfVocab { id: i64, vocab_size: usize },
}

impl fmt::Display for Unstreamable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoToken => f.write_str("sampler reported no usable token for this row"),
            Self::OutOfVocab { id, vocab_size } => {
                write!(f, "sampled token {id} outside vocabulary 0..{vocab_size}")
            }
        }
    }
}

/// The single crossing to plain `i64`, every value checked once. Lives beside
/// [`SampledToken`] so no caller can invent a second one.
pub fn streamable_ids(
    tokens: &[SampledToken],
    vocab_size: usize,
) -> Result<SmallVec<[i64; 4]>, Unstreamable> {
    tokens
        .iter()
        .map(|tok| match tok.get() {
            None => Err(Unstreamable::NoToken),
            Some(id) if !in_vocab(id, vocab_size) => {
                Err(Unstreamable::OutOfVocab { id, vocab_size })
            }
            Some(id) => Ok(id),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use smallvec::smallvec;

    use super::*;

    /// The confusion this type exists to prevent.
    #[test]
    fn token_zero_is_not_the_absent_case() {
        assert_eq!(SampledToken::new(0).get(), Some(0));
        assert_ne!(SampledToken::new(0), SampledToken::unusable());
        assert_eq!(SampledToken::unusable().get(), None);
    }

    #[test]
    fn any_negative_id_reads_as_absent() {
        assert_eq!(SampledToken::new(-7).get(), None);
        assert_eq!(SampledToken::new(i64::MIN).get(), None);
        assert_eq!(SampledToken::new(128_000).get(), Some(128_000));
    }

    #[test]
    fn a_row_position_becomes_that_token() {
        assert_eq!(SampledToken::from_index(0).get(), Some(0));
        assert_eq!(SampledToken::from_index(262_143).get(), Some(262_143));
        assert_eq!(SampledToken::from_index(usize::MAX).get(), None);
    }

    #[test]
    fn debug_names_the_absent_case() {
        assert_eq!(format!("{:?}", SampledToken::new(42)), "42");
        assert_eq!(format!("{:?}", SampledToken::unusable()), "unusable");
    }

    #[test]
    fn costs_the_same_as_a_raw_id() {
        assert_eq!(
            std::mem::size_of::<SampledToken>(),
            std::mem::size_of::<i64>()
        );
    }

    #[test]
    fn every_token_of_a_usable_row_crosses() {
        let row = [SampledToken::new(0), SampledToken::new(99)];
        assert_eq!(streamable_ids(&row, 100), Ok(smallvec![0, 99]));
    }

    /// Streaming the good prefix would leave context and stream disagreeing.
    #[test]
    fn one_unusable_token_fails_the_row() {
        let row = [SampledToken::new(5), SampledToken::unusable()];
        assert_eq!(streamable_ids(&row, 100), Err(Unstreamable::NoToken));
    }

    #[test]
    fn an_id_past_the_vocabulary_names_itself() {
        assert_eq!(
            streamable_ids(&[SampledToken::new(100)], 100),
            Err(Unstreamable::OutOfVocab {
                id: 100,
                vocab_size: 100,
            })
        );
        assert_eq!(
            streamable_ids(&[SampledToken::new(99)], 100),
            Ok(smallvec![99])
        );
    }

    #[test]
    fn each_cause_reads_distinctly() {
        assert_eq!(
            Unstreamable::NoToken.to_string(),
            "sampler reported no usable token for this row"
        );
        assert_eq!(
            Unstreamable::OutOfVocab {
                id: 7,
                vocab_size: 4,
            }
            .to_string(),
            "sampled token 7 outside vocabulary 0..4"
        );
    }

    #[test]
    fn a_vocabulary_holds_zero_through_size_minus_one() {
        assert!(in_vocab(0, 1));
        assert!(!in_vocab(1, 1));
        assert!(!in_vocab(-1, 1));
        assert!(!in_vocab(0, 0));
    }
}
