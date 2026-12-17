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
//! The rows of a vocabulary: id -> bytes, flat. A row lookup is two loads and
//! a slice, and the consumer-facing `Vocabulary` views the same bytes the
//! encoder emits ids from. A zero-length row is the hole marker: a
//! rank-priority vocabulary need not be dense, and none has an empty token.

use crate::{
    blob::Store,
    hash::{fold, piece_hash},
};

/// Every token's bytes, concatenated in id order, with one start per id.
#[derive(Clone)]
pub struct TokenTable {
    bytes: Store<u8>,
    /// `starts[id]..starts[id + 1]` is row `id`, so this is one longer than
    /// the number of ids.
    starts: Store<u32>,
    digest: u64,
}

impl TokenTable {
    /// Build from rows in id order. A zero-length row is a hole.
    #[must_use]
    pub fn from_rows<R: AsRef<[u8]>>(rows: impl IntoIterator<Item = R>) -> Self {
        let mut bytes = Vec::new();
        let mut starts = vec![0u32];
        for row in rows {
            bytes.extend_from_slice(row.as_ref());
            starts.push(u32::try_from(bytes.len()).expect("a vocabulary is far under 4 GiB"));
        }
        Self::finish(bytes, starts)
    }

    /// Build from `(id, bytes)` pairs in any order over `0..len`; unmentioned
    /// ids become holes. The shape a `tokenizer.json` vocabulary arrives in.
    #[must_use]
    pub fn from_indexed<R: AsRef<[u8]>>(
        len: usize,
        pairs: impl IntoIterator<Item = (u32, R)>,
    ) -> Self {
        let mut rows: Vec<Option<R>> = (0..len).map(|_| None).collect();
        for (id, row) in pairs {
            let slot = id as usize;
            if slot < rows.len() {
                rows[slot] = Some(row);
            }
        }
        let mut bytes = Vec::new();
        let mut starts = vec![0u32];
        for row in &rows {
            if let Some(row) = row {
                bytes.extend_from_slice(row.as_ref());
            }
            starts.push(u32::try_from(bytes.len()).expect("a vocabulary is far under 4 GiB"));
        }
        Self::finish(bytes, starts)
    }

    fn finish(bytes: Vec<u8>, starts: Vec<u32>) -> Self {
        let mut table = Self {
            bytes: Store::leak(bytes),
            starts: Store::leak(starts),
            digest: 0,
        };
        table.digest = table.compute_digest();
        table
    }

    /// Borrow rows a blob already holds in this layout. The digest is carried,
    /// not re-folded: that would put a pass over the whole vocabulary back
    /// into process start. `TOKENIZER_VERIFY_BLOB` checks it.
    #[must_use]
    pub fn from_blob(bytes: &'static [u8], starts: &'static [u32], digest: u64) -> Self {
        debug_assert!(!starts.is_empty(), "a table carries at least its leading 0");
        Self {
            bytes: Store::from_static(bytes),
            starts: Store::from_static(starts),
            digest,
        }
    }

    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.starts.len() - 1
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Row `id`, or an empty slice when `id` is a hole or out of range. Not
    /// `get_unchecked`: ids arrive from model output, and the bounds check is
    /// two compares against a value already in cache.
    #[must_use]
    #[inline]
    pub fn row(&self, id: u32) -> &[u8] {
        let i = id as usize;
        match (self.starts.get(i), self.starts.get(i + 1)) {
            (Some(&start), Some(&end)) => &self.bytes[start as usize..end as usize],
            _ => &[],
        }
    }

    #[must_use]
    #[inline]
    pub fn row_len(&self, id: u32) -> usize {
        self.row(id).len()
    }

    #[must_use]
    #[inline]
    pub fn is_hole(&self, id: u32) -> bool {
        self.row(id).is_empty()
    }

    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[u8]> {
        self.starts
            .windows(2)
            .map(|w| &self.bytes[w[0] as usize..w[1] as usize])
    }

    /// All rows back to back and the boundaries that cut them, so a
    /// byte-level consumer builds its view without re-walking the table.
    #[must_use]
    pub fn raw(&self) -> (&[u8], &[u32]) {
        (&self.bytes, &self.starts)
    }

    /// Identity of these rows, over every row's content and position: what
    /// keeps a cache keyed on bytes from serving another vocabulary's ids.
    #[must_use]
    #[inline]
    pub fn digest(&self) -> u64 {
        self.digest
    }

    fn compute_digest(&self) -> u64 {
        let mut acc = fold(self.len() as u64, self.bytes.len() as u64);
        for (id, row) in self.rows().enumerate() {
            if !row.is_empty() {
                acc = fold(acc, piece_hash(row, id as u64));
            }
        }
        acc
    }
}

impl std::fmt::Debug for TokenTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenTable")
            .field("rows", &self.len())
            .field("bytes", &self.bytes.len())
            .field("digest", &format_args!("{:#018x}", self.digest))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_cut_where_they_were_appended() {
        let table = TokenTable::from_rows([b"ab".as_slice(), b"", b"cde"]);
        assert_eq!(table.len(), 3);
        assert_eq!(table.row(0), b"ab");
        assert_eq!(table.row(1), b"");
        assert_eq!(table.row(2), b"cde");
        assert!(table.is_hole(1));
        assert_eq!(table.row_len(2), 3);
        assert_eq!(table.rows().collect::<Vec<_>>().len(), 3);
    }

    /// An id a model emitted but no row describes must not read as one.
    #[test]
    fn an_id_past_the_table_is_empty() {
        let table = TokenTable::from_rows([b"a".as_slice()]);
        assert_eq!(table.row(1), b"");
        assert_eq!(table.row(u32::MAX), b"");
    }

    #[test]
    fn indexed_construction_fills_the_gaps() {
        let table = TokenTable::from_indexed(4, [(2u32, b"c".as_slice()), (0, b"a")]);
        assert_eq!(table.len(), 4);
        assert_eq!(
            table.rows().collect::<Vec<_>>(),
            vec![b"a".as_slice(), b"", b"c", b""]
        );
    }

    #[test]
    fn the_digest_sees_content_and_position() {
        let base = TokenTable::from_rows([b"ab".as_slice(), b"cd"]);
        let swapped = TokenTable::from_rows([b"cd".as_slice(), b"ab"]);
        let changed = TokenTable::from_rows([b"ab".as_slice(), b"ce"]);
        let shorter = TokenTable::from_rows([b"ab".as_slice()]);
        let holed = TokenTable::from_indexed(3, [(0u32, b"ab".as_slice()), (2, b"cd")]);

        assert_eq!(
            base.digest(),
            TokenTable::from_rows([b"ab".as_slice(), b"cd"]).digest()
        );
        for other in [&swapped, &changed, &shorter, &holed] {
            assert_ne!(base.digest(), other.digest());
        }
    }
}
