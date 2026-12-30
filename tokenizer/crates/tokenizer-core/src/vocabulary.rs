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
//! Every token's true bytes as one flat table, for a byte-level consumer.

use std::fmt::Display;

use bpe::TokenTable;

/// Every token's true bytes, flattened, plus which ids are special. A token's
/// surface is not its bytes; byte fallback and the marker are resolved here.
pub struct Vocabulary {
    bytes: Vec<u8>,
    lens: Vec<u32>,
    special_ids: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VocabularyError {
    /// The row lengths do not tile `bytes`, so no row boundary can be trusted.
    LengthMismatch { declared: usize, actual: usize },
    /// A special id repeats or falls behind; `specials()` needs them ascending.
    SpecialIdsNotAscending { at: usize, id: u32 },
    /// A special id names a token the table does not describe.
    SpecialIdOutOfRange { id: u32, len: usize },
}

impl Display for VocabularyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LengthMismatch { declared, actual } => write!(
                f,
                "row lengths sum to {declared} but the byte table holds {actual}"
            ),
            Self::SpecialIdsNotAscending { at, id } => {
                write!(f, "special id {id} at index {at} does not ascend")
            }
            Self::SpecialIdOutOfRange { id, len } => {
                write!(f, "special id {id} is past the last of {len} tokens")
            }
        }
    }
}

impl std::error::Error for VocabularyError {}

impl Vocabulary {
    /// Build a table, checking the invariants `rows` and `specials` then rely on.
    ///
    /// # Errors
    /// Rows that do not tile `bytes`, or special ids out of range or out of order.
    pub fn new(
        bytes: Vec<u8>,
        lens: Vec<u32>,
        special_ids: Vec<u32>,
    ) -> Result<Self, VocabularyError> {
        let declared: usize = lens.iter().map(|&len| len as usize).sum();
        if declared != bytes.len() {
            return Err(VocabularyError::LengthMismatch {
                declared,
                actual: bytes.len(),
            });
        }
        let mut previous: Option<u32> = None;
        for (at, &id) in special_ids.iter().enumerate() {
            if previous.is_some_and(|last| id <= last) {
                return Err(VocabularyError::SpecialIdsNotAscending { at, id });
            }
            if id as usize >= lens.len() {
                return Err(VocabularyError::SpecialIdOutOfRange {
                    id,
                    len: lens.len(),
                });
            }
            previous = Some(id);
        }
        Ok(Self {
            bytes,
            lens,
            special_ids,
        })
    }

    /// Start from an engine's rows, copied whole. No id is special yet.
    #[must_use]
    pub fn from_table(table: &TokenTable) -> Self {
        let (bytes, starts) = table.raw();
        Self {
            bytes: bytes.to_vec(),
            lens: starts.windows(2).map(|w| w[1] - w[0]).collect(),
            special_ids: Vec::new(),
        }
    }

    /// Append the next id's row, in order: that is what keeps `special_ids` ascending.
    pub fn push_row(&mut self, bytes: &[u8], special: bool) {
        if special {
            self.special_ids
                .push(u32::try_from(self.lens.len()).expect("a vocabulary is far under 4G rows"));
        }
        self.bytes.extend_from_slice(bytes);
        self.lens
            .push(u32::try_from(bytes.len()).expect("a token is far shorter than 4 GiB"));
    }

    /// Number of tokens the table describes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lens.len()
    }

    /// Every token's bytes in id order; cut it with [`rows`](Self::rows).
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    #[must_use]
    pub fn lens(&self) -> &[u32] {
        &self.lens
    }

    /// The ids no byte-level grammar may match, ascending.
    #[must_use]
    pub fn special_ids(&self) -> &[u32] {
        &self.special_ids
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lens.is_empty()
    }

    /// Every token's bytes, in id order, cut by the table rather than the caller.
    pub fn rows(&self) -> impl Iterator<Item = &[u8]> {
        let mut at = 0;
        self.lens.iter().map(move |&len| {
            let end = at + len as usize;
            let row = &self.bytes[at..end];
            at = end;
            row
        })
    }

    /// Each special id with its bytes, in one pass over both.
    pub fn specials(&self) -> impl Iterator<Item = (u32, &[u8])> {
        let mut ids = self.special_ids.iter().copied().peekable();
        self.rows().enumerate().filter_map(move |(id, row)| {
            let id = u32::try_from(id).ok()?;
            (ids.next_if_eq(&id).is_some()).then_some((id, row))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vocabulary_cuts_its_own_rows_and_pairs_its_specials() {
        let vocab = Vocabulary::new(b"abcdefg".to_vec(), vec![2, 1, 4], vec![0, 2])
            .expect("the parts describe one vocabulary");

        assert_eq!(vocab.len(), 3);
        assert!(!vocab.is_empty());
        assert_eq!(
            vocab.rows().collect::<Vec<_>>(),
            vec![&b"ab"[..], &b"c"[..], &b"defg"[..]]
        );
        assert_eq!(
            vocab.specials().collect::<Vec<_>>(),
            vec![(0, &b"ab"[..]), (2, &b"defg"[..])]
        );
    }

    #[test]
    fn a_vocabulary_rejects_parts_that_disagree() {
        let rejects = |bytes: &[u8], lens: Vec<u32>, special_ids: Vec<u32>| {
            Vocabulary::new(bytes.to_vec(), lens, special_ids)
                .err()
                .expect("these parts disagree")
        };

        assert_eq!(
            rejects(b"abcdefg", vec![2, 1], vec![]),
            VocabularyError::LengthMismatch {
                declared: 3,
                actual: 7
            }
        );
        assert_eq!(
            rejects(b"abc", vec![1, 1, 1], vec![2, 1]),
            VocabularyError::SpecialIdsNotAscending { at: 1, id: 1 }
        );
        assert_eq!(
            rejects(b"abc", vec![1, 1, 1], vec![0, 0]),
            VocabularyError::SpecialIdsNotAscending { at: 1, id: 0 }
        );
        assert_eq!(
            rejects(b"abc", vec![1, 1, 1], vec![3]),
            VocabularyError::SpecialIdOutOfRange { id: 3, len: 3 }
        );
    }
}
