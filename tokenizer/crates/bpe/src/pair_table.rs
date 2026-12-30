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
//! A map from a pair of token ids to what a family's merge list says about it.
//!
//! The key is one word, the hash one folded multiply, probing linear, and the
//! load factor is held at or below one half, so a lookup usually ends on the
//! first probe. What matters is the miss: a merge table outsizes any cache
//! (Qwen's 247,587 merges fill 8 MB, Gemma's 514,906 fill 33, against a 2.7 MB
//! L2 share), and most of what a merge loop asks is "no". So a miss reads only
//! the tag array, 1/16th the size; an entry is read when its tag matches, 1 in
//! 128 for a real miss. A first cut without tags lost to the `HashMap`.

use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use crate::{
    blob::{BlobError, Section, Store},
    hash::mix,
};

/// `(u32::MAX, u32::MAX)` marks a free entry; no vocabulary has that pair,
/// since ids stop at the row count.
const EMPTY: u64 = u64::MAX;

/// One slot's entry. `#[repr(C)]` so a blob can borrow `[Entry<V>]` in place;
/// key and value stay together so a hit reads one cache line, at the price of
/// trailing padding when `V` is narrow (see [`PairTable::entry_bytes`]).
#[repr(C)]
#[derive(Clone, Copy, FromBytes, Immutable, KnownLayout)]
struct Entry<V: Copy> {
    key: u64,
    value: V,
}

/// An empty slot's tag; an occupied one has the high bit set.
const FREE: u8 = 0;

/// An open-addressed map keyed on a pair of token ids.
#[derive(Clone)]
pub struct PairTable<V: Copy + 'static> {
    /// One byte per slot: [`FREE`], or seven bits of the slot's hash.
    tags: Store<u8>,
    entries: Store<Entry<V>>,
    /// `entries.len() - 1`; the length is a power of two so this masks.
    mask: usize,
    len: usize,
}

/// Seven bits from the top of the hash, which the slot index does not use, so
/// the tag rejects what the index cannot. High bit set, so never [`FREE`].
#[inline(always)]
const fn tag_of(hash: u64) -> u8 {
    ((hash >> 57) as u8) | 0x80
}

#[inline(always)]
const fn pack(left: u32, right: u32) -> u64 {
    (left as u64) << 32 | right as u64
}

impl<V: Copy + Default + 'static> PairTable<V> {
    /// Build from `(left, right, value)` triples. A repeated pair keeps its
    /// first value: in a rank-ordered merge list the earlier rule wins.
    #[must_use]
    pub fn build(entries: impl IntoIterator<Item = (u32, u32, V)>) -> Self {
        let entries: Vec<(u32, u32, V)> = entries.into_iter().collect();
        // Load factor <= 0.5, where an average probe reads 1.5 slots and more
        // memory stops buying any.
        let capacity = entries.len().saturating_mul(2).next_power_of_two().max(2);
        let mask = capacity - 1;
        let mut tags = vec![FREE; capacity];
        let mut slots = vec![
            Entry {
                key: EMPTY,
                value: V::default()
            };
            capacity
        ];
        let mut len = 0;
        for (left, right, value) in entries {
            let key = pack(left, right);
            debug_assert_ne!(key, EMPTY, "(u32::MAX, u32::MAX) is the free marker");
            let hash = mix(key);
            let mut at = hash as usize & mask;
            let mut seen = false;
            while tags[at] != FREE {
                if slots[at].key == key {
                    seen = true;
                    break;
                }
                at = (at + 1) & mask;
            }
            if seen {
                continue;
            }
            tags[at] = tag_of(hash);
            slots[at] = Entry { key, value };
            len += 1;
        }
        Self {
            tags: Store::leak(tags),
            entries: Store::leak(slots),
            mask,
            len,
        }
    }
}

impl<V: Copy + FromBytes + Immutable + KnownLayout + 'static> PairTable<V> {
    /// Borrow the tags and entries a blob holds. Errors when the sections
    /// disagree on capacity, it cannot mask, or entries do not divide evenly.
    pub fn from_blob(
        tags: &'static [u8],
        entries: &'static [u8],
        len: usize,
    ) -> Result<Self, BlobError> {
        let entries = <[Entry<V>]>::ref_from_bytes(entries).map_err(|_| BlobError::BadLength {
            section: Section::PairEntries,
            len: entries.len() as u64,
        })?;
        if tags.len() != entries.len() {
            return Err(BlobError::BadLength {
                section: Section::PairTags,
                len: tags.len() as u64,
            });
        }
        if !tags.len().is_power_of_two() {
            return Err(BlobError::NotPowerOfTwo(Section::PairEntries));
        }
        Ok(Self {
            tags: Store::from_static(tags),
            entries: Store::from_static(entries),
            mask: tags.len() - 1,
            len,
        })
    }
}

impl<V: Copy + IntoBytes + Immutable + 'static> PairTable<V> {
    /// Each slot's key then value, padding zeroed. Written field by field
    /// because a type with padding has no byte image to hand out wholesale.
    pub(crate) fn entry_bytes(&self) -> Vec<u8> {
        let stride = size_of::<Entry<V>>();
        let value_at = std::mem::offset_of!(Entry<V>, value);
        let mut out = vec![0u8; self.entries.len() * stride];
        for (slot, entry) in self.entries.iter().enumerate() {
            let base = slot * stride;
            out[base..base + 8].copy_from_slice(&entry.key.to_le_bytes());
            out[base + value_at..base + value_at + size_of::<V>()]
                .copy_from_slice(entry.value.as_bytes());
        }
        out
    }
}

impl<V: Copy + 'static> PairTable<V> {
    pub(crate) fn tags(&self) -> (&[u8], usize) {
        (&self.tags, self.len)
    }

    /// What the table says about this pair, if anything.
    #[inline(always)]
    #[must_use]
    pub fn get(&self, left: u32, right: u32) -> Option<V> {
        let key = pack(left, right);
        let hash = mix(key);
        let tag = tag_of(hash);
        let mut at = hash as usize & self.mask;
        loop {
            let stored = self.tags[at];
            if stored == FREE {
                return None;
            }
            if stored == tag {
                let entry = self.entries[at];
                if entry.key == key {
                    return Some(entry.value);
                }
            }
            at = (at + 1) & self.mask;
        }
    }

    #[inline]
    #[must_use]
    pub fn contains(&self, left: u32, right: u32) -> bool {
        self.get(left, right).is_some()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn entries(&self) -> impl Iterator<Item = (u32, u32, V)> {
        self.tags
            .iter()
            .zip(self.entries.iter())
            .filter(|(tag, _)| **tag != FREE)
            .map(|(_, entry)| ((entry.key >> 32) as u32, entry.key as u32, entry.value))
    }
}

impl<V: Copy + 'static> std::fmt::Debug for PairTable<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PairTable")
            .field("len", &self.len)
            .field("capacity", &self.entries.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pair_reads_back_its_value() {
        let table = PairTable::build([(1u32, 2u32, 7u32), (0, 0, 9), (5, 5, 11)]);
        assert_eq!(table.get(1, 2), Some(7));
        // (0, 0) is a real pair, not a free slot.
        assert_eq!(table.get(0, 0), Some(9));
        assert_eq!(table.get(5, 5), Some(11));
        assert_eq!(table.get(2, 1), None);
        assert_eq!(table.len(), 3);
        assert!(!table.is_empty());
    }

    #[test]
    fn an_empty_table_answers_nothing() {
        let table: PairTable<u32> = PairTable::build([]);
        assert!(table.is_empty());
        assert_eq!(table.get(0, 0), None);
    }

    #[test]
    fn a_repeated_pair_keeps_the_first_value() {
        let table = PairTable::build([(3u32, 4u32, 1u32), (3, 4, 2)]);
        assert_eq!(table.get(3, 4), Some(1));
        assert_eq!(table.len(), 1);
    }

    #[test]
    fn every_entry_is_found_at_scale() {
        let entries: Vec<(u32, u32, u32)> = (0..10_000u32).map(|i| (i, i ^ 0x5555, i)).collect();
        let table = PairTable::build(entries.clone());
        assert_eq!(table.len(), entries.len());
        assert!(table.entries.len() >= entries.len() * 2);
        for (left, right, value) in entries {
            assert_eq!(table.get(left, right), Some(value), "{left}+{right}");
        }
        for i in 0..10_000u32 {
            assert_eq!(table.get(i, i ^ 0x4444), None);
        }
        assert_eq!(table.entries().count(), 10_000);
    }

    /// `Entry<u32>` carries four padding bytes, and a wrong stride misreads
    /// every entry after the first.
    #[test]
    fn a_padded_entry_survives_the_blob_image() {
        let pairs: Vec<(u32, u32, u32)> = (0..1_000u32).map(|i| (i, i ^ 0x33, i * 7)).collect();
        let table = PairTable::build(pairs.clone());
        let (tags, len) = table.tags();
        let entries = table.entry_bytes();
        assert_eq!(entries.len(), tags.len() * size_of::<Entry<u32>>());

        // `from_blob` borrows for `'static`, so a test leaks its kilobytes.
        let tags: &'static [u8] = Box::leak(tags.to_vec().into_boxed_slice());
        let entries: &'static [u8] = Box::leak(entries.into_boxed_slice());
        let back: PairTable<u32> =
            PairTable::from_blob(tags, entries, len).expect("the image is well formed");

        assert_eq!(back.len(), table.len());
        for (left, right, value) in pairs {
            assert_eq!(back.get(left, right), Some(value), "{left}+{right}");
            assert_eq!(back.get(left, right ^ 1), table.get(left, right ^ 1));
        }
    }
}
