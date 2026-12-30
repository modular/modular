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
//! The reverse of a [`TokenTable`]: bytes -> id, a flat array of ids with
//! linear probing. Every hit is verified against the row it names, using the
//! table's own bytes, so a collision costs a probe, not a wrong id.

use crate::{
    blob::{BlobError, Section, Store},
    hash::piece_hash,
    token_table::TokenTable,
};

/// `u32::MAX` is no id (they stop at the row count), so it marks a free slot.
const EMPTY: u32 = u32::MAX;

/// Row-hash seed. Fixed rather than searched: probing resolves collisions, so
/// it only has to spread, and a constant keeps a serialized index reproducible.
const SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Byte string -> token id, verified against the table it indexes.
#[derive(Clone)]
pub struct TokenIndex {
    slots: Store<u32>,
    /// `slots.len() - 1`; the length is a power of two so this masks.
    mask: usize,
    len: usize,
}

impl TokenIndex {
    /// Index the rows `ids` names, which must be rows of `table`. Only those:
    /// leaving an id out here is the one definition of "not encodable".
    #[must_use]
    pub fn build(table: &TokenTable, ids: impl IntoIterator<Item = u32>) -> Self {
        let ids: Vec<u32> = ids.into_iter().collect();
        // Load factor <= 0.5, for the same reason as `PairTable`.
        let capacity = ids.len().saturating_mul(2).next_power_of_two().max(2);
        let mask = capacity - 1;
        let mut slots = vec![EMPTY; capacity];
        let mut len = 0;
        for id in ids {
            let row = table.row(id);
            if row.is_empty() {
                continue;
            }
            let start = piece_hash(row, SEED) as usize & mask;
            let mut at = start;
            // Two ids spelling the same bytes cannot both be found; the first
            // wins, which for a rank-ordered vocabulary is the lower id.
            let mut taken = false;
            while slots[at] != EMPTY {
                if table.row(slots[at]) == row {
                    taken = true;
                    break;
                }
                at = (at + 1) & mask;
            }
            if taken {
                continue;
            }
            slots[at] = id;
            len += 1;
        }
        Self {
            slots: Store::leak(slots),
            mask,
            len,
        }
    }

    /// Borrow a blob's slots; [`BlobError::NotPowerOfTwo`] if they cannot mask.
    pub fn from_blob(slots: &'static [u32], len: usize) -> Result<Self, BlobError> {
        if !slots.len().is_power_of_two() {
            return Err(BlobError::NotPowerOfTwo(Section::IndexSlots));
        }
        Ok(Self {
            slots: Store::from_static(slots),
            mask: slots.len() - 1,
            len,
        })
    }

    pub(crate) fn raw(&self) -> (&[u32], usize) {
        (&self.slots, self.len)
    }

    #[inline]
    #[must_use]
    pub fn get(&self, table: &TokenTable, bytes: &[u8]) -> Option<u32> {
        let mut at = self.slot(bytes);
        loop {
            let id = self.slots[at];
            if id == EMPTY {
                return None;
            }
            if table.row(id) == bytes {
                return Some(id);
            }
            at = (at + 1) & self.mask;
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn slot(&self, bytes: &[u8]) -> usize {
        piece_hash(bytes, SEED) as usize & self.mask
    }
}

impl std::fmt::Debug for TokenIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenIndex")
            .field("len", &self.len)
            .field("capacity", &self.slots.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> TokenTable {
        TokenTable::from_rows([b"a".as_slice(), b"b", b"ab", b"abc"])
    }

    #[test]
    fn a_row_is_found_by_its_bytes() {
        let table = table();
        let index = TokenIndex::build(&table, 0..table.len() as u32);
        assert_eq!(index.get(&table, b"a"), Some(0));
        assert_eq!(index.get(&table, b"ab"), Some(2));
        assert_eq!(index.get(&table, b"abc"), Some(3));
        assert_eq!(index.get(&table, b"c"), None);
        assert_eq!(index.get(&table, b""), None);
        assert_eq!(index.len(), 4);
    }

    /// A row left out is undiscoverable by bytes, still decodable by id.
    #[test]
    fn an_unindexed_row_is_not_found() {
        let table = table();
        let index = TokenIndex::build(&table, [0u32, 1, 2]);
        assert_eq!(index.get(&table, b"abc"), None);
        assert_eq!(table.row(3), b"abc");
    }

    #[test]
    fn a_hole_is_never_indexed() {
        let table = TokenTable::from_indexed(3, [(0u32, b"a".as_slice()), (2, b"c")]);
        let index = TokenIndex::build(&table, 0..3);
        assert_eq!(index.len(), 2);
        assert_eq!(index.get(&table, b""), None);
    }

    #[test]
    fn a_large_vocabulary_resolves_every_row() {
        let rows: Vec<Vec<u8>> = (0..50_000u32)
            .map(|i| format!("row{i}").into_bytes())
            .collect();
        let table = TokenTable::from_rows(&rows);
        let index = TokenIndex::build(&table, 0..rows.len() as u32);
        assert_eq!(index.len(), rows.len());
        for (id, row) in rows.iter().enumerate() {
            assert_eq!(index.get(&table, row), Some(id as u32), "row {id}");
        }
        assert_eq!(index.get(&table, b"row50000"), None);
    }
}
