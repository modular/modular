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
//! A memo in front of the merge loop: piece bytes -> the ids they encode to.
//!
//! Pre-tokens are Zipf-distributed: a 700 KB agentic corpus holds 2,108
//! distinct pieces, and its 1,024 most common cover 94-98% of occurrences. A
//! slot is an inline record, a set is one cache line of slots, and the set
//! count comes from the per-core L2 share. A hit is exact, not probable: a
//! [`Key`] losslessly packs a piece of at most 16 bytes, so equal key words
//! and equal length mean equal bytes, and each slot carries the [`Vocab`] tag
//! it was written for. Pieces past either bound bypass the cache, 0.1% of them.

use std::sync::{Mutex, OnceLock};

use crate::{Host, hash::Key};

/// The vocabulary a cached entry belongs to. `seed` goes into the hash, so two
/// vocabularies land in different sets; `tag` is stored and compared on a hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vocab {
    seed: u64,
    tag: u16,
}

/// Fingerprints seen in this process; an entry's index is its tag.
static TAGS: OnceLock<Mutex<Vec<u64>>> = OnceLock::new();

impl Vocab {
    /// The tag for `fingerprint`, assigned on first sight. Takes a
    /// process-wide lock, so callers memoize it rather than call it per piece.
    #[must_use]
    pub fn of(fingerprint: u64) -> Self {
        let tags = TAGS.get_or_init(|| Mutex::new(Vec::new()));
        let mut tags = tags.lock().expect("the tag registry only ever pushes");
        let index = match tags.iter().position(|seen| *seen == fingerprint) {
            Some(index) => index,
            None => {
                tags.push(fingerprint);
                tags.len() - 1
            }
        };
        // Truncating would let two vocabularies share a tag, the one thing a
        // tag prevents. A process never holds 65,536 of them.
        let tag = u16::try_from(index).expect("a process holds far fewer than 65,536 vocabularies");
        Self {
            seed: fingerprint,
            tag,
        }
    }

    /// The fingerprint this tag stands for.
    #[must_use]
    pub fn fingerprint(self) -> u64 {
        self.seed
    }
}

/// One cache entry. `#[repr(C)]` so the size is the field sum: 32 bytes at
/// `KEY = 2, IDS = 3`, 128 at `KEY = 8, IDS = 15`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Slot<const KEY: usize, const IDS: usize> {
    key: [u64; KEY],
    /// Piece length, id count and vocabulary tag; see [`identity`]. Zero marks
    /// a free slot: a cached piece has at least one byte and one id.
    meta: u32,
    ids: [u32; IDS],
}

/// Seven bits covers the widest key (64 bytes). Length is part of a slot's
/// identity, so a smaller field would let two lengths share a slot.
const LEN_BITS: u32 = 7;
const LEN_MASK: u32 = (1 << LEN_BITS) - 1;
const COUNT_SHIFT: u32 = LEN_BITS;
const COUNT_BITS: u32 = 4;
const COUNT_MASK: u32 = ((1 << COUNT_BITS) - 1) << COUNT_SHIFT;
const TAG_SHIFT: u32 = 16;

/// The part of `meta` that identifies rather than describes: piece length and
/// vocabulary tag. Compared alongside the key words, which fix the bytes.
#[inline(always)]
const fn identity(len: usize, vocab: Vocab) -> u32 {
    debug_assert!(
        len <= LEN_MASK as usize,
        "a key longer than the length field"
    );
    (len as u32 & LEN_MASK) | ((vocab.tag as u32) << TAG_SHIFT)
}

/// Divisor of one core's L2 share the cache may occupy. An eighth of a 2.7 MB
/// share is 8,192 32-byte slots, the knee of the A/B curve (MiB/s, Kimi/Qwen):
/// 4,096 1094/1067, 8,192 1177/1149, 16,384 1222/1191 for twice the memory.
pub const NARROW_SHARE: usize = 8;

/// The wide tier's divisor: eight times smaller, since it only answers for
/// pieces the narrow tier has no key for. [`MIN_SLOTS`] usually binds first.
pub const WIDE_SHARE: usize = 64;

/// Never fewer slots, however little cache the host reports: 1,024 pieces
/// cover 94-98% of the agentic corpus, so the Zipf head still fits.
const MIN_SLOTS: usize = 1024;

/// Never more: one doubling past the knee, where 512 KB per thread starts to
/// crowd the machine for a 4% gain.
const MAX_SLOTS: usize = 16_384;

/// A set-associative memo from piece bytes to token ids. `KEY` words bound the
/// piece length and `IDS` the id count; a piece past either is the caller's.
pub struct PieceCache<const KEY: usize, const IDS: usize> {
    /// `sets * ways` slots; a set is `ways` consecutive slots.
    slots: Box<[Slot<KEY, IDS>]>,
    ways: usize,
    /// `sets - 1`; the set count is a power of two so this masks.
    set_mask: usize,
}

impl<const KEY: usize, const IDS: usize> PieceCache<KEY, IDS> {
    /// A cache sized for `host`, spending one `share`th of a core's L2.
    #[must_use]
    pub fn new(host: &Host, share: usize) -> Self {
        let slot = size_of::<Slot<KEY, IDS>>();
        let ways = (host.cache_line_bytes / slot).max(1);
        let budget = (host.l2_bytes_per_core / share.max(1) / slot)
            .clamp(MIN_SLOTS, MAX_SLOTS)
            .max(ways);
        // Sets round down to a power of two, so the mask is exact and the
        // budget is an upper bound.
        let sets = 1 << (budget / ways).max(1).ilog2();
        Self::with_geometry(sets, ways)
    }

    /// An explicit geometry, for the A/B. `sets` rounds up to a power of two.
    #[must_use]
    pub fn with_geometry(sets: usize, ways: usize) -> Self {
        let sets = sets.max(1).next_power_of_two();
        let ways = ways.max(1);
        Self {
            slots: vec![Slot::EMPTY; sets * ways].into_boxed_slice(),
            ways,
            set_mask: sets - 1,
        }
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub fn ways(&self) -> usize {
        self.ways
    }

    /// The ids `key` last encoded to under `vocab`. `hash` is [`Key::hash`]
    /// under `vocab`'s seed, passed in because the insert reuses it.
    #[inline]
    #[must_use]
    pub fn get(&self, hash: u64, key: &Key<KEY>, vocab: Vocab) -> Option<&[u32]> {
        if key.is_empty() {
            return None;
        }
        let want = identity(key.len(), vocab);
        let set = self.set(hash);
        for slot in &self.slots[set..set + self.ways] {
            if slot.key == *key.words() && slot.meta & !COUNT_MASK == want {
                let count = ((slot.meta & COUNT_MASK) >> COUNT_SHIFT) as usize;
                return Some(&slot.ids[..count]);
            }
        }
        None
    }

    /// Remember that `key` encodes to `ids` under `vocab`. More ids than a
    /// slot holds are dropped, never stored truncated.
    #[inline]
    pub fn insert(&mut self, hash: u64, key: &Key<KEY>, vocab: Vocab, ids: &[u32]) {
        if key.is_empty() || ids.is_empty() || ids.len() > IDS {
            return;
        }
        let meta = identity(key.len(), vocab) | ((ids.len() as u32) << COUNT_SHIFT);
        let set = self.set(hash);
        let ways = self.ways;
        // Prefer a free way, else evict the one the hash's high bits name:
        // random replacement is within noise of LRU at these associativities.
        let mut victim = set + (hash >> 32) as usize % ways;
        for at in set..set + ways {
            if self.slots[at].meta == 0 {
                victim = at;
                break;
            }
        }
        let slot = &mut self.slots[victim];
        slot.key = *key.words();
        slot.meta = meta;
        slot.ids[..ids.len()].copy_from_slice(ids);
    }

    /// Forget everything.
    pub fn clear(&mut self) {
        self.slots.fill(Slot::EMPTY);
    }

    #[inline(always)]
    fn set(&self, hash: u64) -> usize {
        (hash as usize & self.set_mask) * self.ways
    }
}

impl<const KEY: usize, const IDS: usize> Slot<KEY, IDS> {
    const EMPTY: Self = Self {
        key: [0; KEY],
        meta: 0,
        ids: [0; IDS],
    };
}

impl<const KEY: usize, const IDS: usize> std::fmt::Debug for PieceCache<KEY, IDS> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PieceCache")
            .field("slots", &self.slots.len())
            .field("ways", &self.ways)
            .field("slot_bytes", &size_of::<Slot<KEY, IDS>>())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put<const K: usize, const IDS: usize>(
        cache: &mut PieceCache<K, IDS>,
        vocab: Vocab,
        piece: &[u8],
        ids: &[u32],
    ) {
        let key = Key::<K>::of(piece).expect("short");
        cache.insert(key.hash(vocab.seed), &key, vocab, ids);
    }

    fn got<const K: usize, const IDS: usize>(
        cache: &PieceCache<K, IDS>,
        vocab: Vocab,
        piece: &[u8],
    ) -> Option<Vec<u32>> {
        let key = Key::<K>::of(piece).expect("short");
        cache
            .get(key.hash(vocab.seed), &key, vocab)
            .map(<[u32]>::to_vec)
    }

    #[test]
    fn a_stored_piece_reads_back() {
        let vocab = Vocab::of(0xAAAA);
        let mut cache = PieceCache::<2, 3>::with_geometry(64, 4);
        put(&mut cache, vocab, b" the", &[1, 2]);
        assert_eq!(got(&cache, vocab, b" the"), Some(vec![1, 2]));
        assert_eq!(got(&cache, vocab, b" they"), None);
    }

    /// One and two of the narrowest cache line, or "a set is a line" fails.
    #[test]
    fn the_slot_geometries_are_the_ones_the_sets_are_built_from() {
        assert_eq!(size_of::<Slot<2, 3>>(), 32);
        assert_eq!(size_of::<Slot<8, 15>>(), 128);
    }

    #[test]
    fn the_wide_geometry_holds_a_piece_the_narrow_one_cannot() {
        let vocab = Vocab::of(0x9999);
        let long = b"internationalization".as_slice();
        assert!(long.len() > Key::<2>::MAX_LEN && long.len() <= Key::<8>::MAX_LEN);
        let mut cache = PieceCache::<8, 15>::with_geometry(64, 1);
        put(&mut cache, vocab, long, &[1, 2, 3, 4, 5]);
        assert_eq!(got(&cache, vocab, long), Some(vec![1, 2, 3, 4, 5]));
        assert_eq!(got(&cache, vocab, b"internationalizatio"), None);
    }

    #[test]
    fn a_piece_with_more_ids_than_fit_is_not_stored() {
        let vocab = Vocab::of(0xBBBB);
        let mut cache = PieceCache::<2, 3>::with_geometry(16, 2);
        put(&mut cache, vocab, b"abc", &[1, 2, 3, 4]);
        assert_eq!(got(&cache, vocab, b"abc"), None);
        put(&mut cache, vocab, b"abc", &[1, 2, 3]);
        assert_eq!(got(&cache, vocab, b"abc"), Some(vec![1, 2, 3]));
    }

    #[test]
    fn a_second_vocabulary_is_never_served_the_first_s_ids() {
        let one = Vocab::of(0x1111);
        let two = Vocab::of(0x2222);
        assert_ne!(one, two);
        let mut cache = PieceCache::<2, 3>::with_geometry(64, 4);
        put(&mut cache, one, b"hello", &[7]);
        assert_eq!(got(&cache, two, b"hello"), None);
        put(&mut cache, two, b"hello", &[9]);
        assert_eq!(got(&cache, one, b"hello"), Some(vec![7]));
        assert_eq!(got(&cache, two, b"hello"), Some(vec![9]));
    }

    #[test]
    fn a_fingerprint_keeps_its_tag() {
        let first = Vocab::of(0xFEED_FACE);
        let again = Vocab::of(0xFEED_FACE);
        assert_eq!(first, again);
        assert_eq!(first.fingerprint(), 0xFEED_FACE);
    }

    #[test]
    fn length_is_part_of_the_identity() {
        let vocab = Vocab::of(0xCCCC);
        let mut cache = PieceCache::<2, 3>::with_geometry(64, 4);
        put(&mut cache, vocab, b"a", &[1]);
        put(&mut cache, vocab, b"aa", &[2]);
        assert_eq!(got(&cache, vocab, b"a"), Some(vec![1]));
        assert_eq!(got(&cache, vocab, b"aa"), Some(vec![2]));
    }

    #[test]
    fn eviction_never_mixes_two_pieces_up() {
        let vocab = Vocab::of(0xDDDD);
        let mut cache = PieceCache::<2, 3>::with_geometry(4, 2);
        let pieces: Vec<Vec<u8>> = (0..200u32)
            .map(|i| format!("piece{i}").into_bytes())
            .collect();
        for (i, piece) in pieces.iter().enumerate() {
            put(&mut cache, vocab, piece, &[i as u32, i as u32 + 1]);
        }
        let mut hits = 0;
        for (i, piece) in pieces.iter().enumerate() {
            if let Some(ids) = got(&cache, vocab, piece) {
                assert_eq!(ids, vec![i as u32, i as u32 + 1], "{piece:?}");
                hits += 1;
            }
        }
        assert!(hits > 0, "a cache that never hits is not being tested");
        assert!(hits <= 8, "only eight slots exist");
    }

    #[test]
    fn the_geometry_follows_the_host() {
        let host = Host::get();
        let cache = PieceCache::<2, 3>::new(host, NARROW_SHARE);
        assert_eq!(
            cache.ways(),
            (host.cache_line_bytes / size_of::<Slot<2, 3>>()).max(1),
            "a set must be one cache line"
        );
        assert!((MIN_SLOTS..=MAX_SLOTS).contains(&cache.capacity()));
        assert!(cache.capacity().is_power_of_two());
        assert!(
            cache.capacity() * size_of::<Slot<2, 3>>() <= host.l2_bytes_per_core,
            "a thread must not price its neighbours out of L2"
        );
    }

    #[test]
    fn clearing_forgets_everything() {
        let vocab = Vocab::of(0xEEEE);
        let mut cache = PieceCache::<2, 3>::with_geometry(16, 2);
        put(&mut cache, vocab, b"x", &[1]);
        cache.clear();
        assert_eq!(got(&cache, vocab, b"x"), None);
    }
}
