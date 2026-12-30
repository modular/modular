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
//! Hashing for the things a tokenizer hashes: short byte strings, and pairs of
//! token ids.
//!
//! A pre-token averages 4.1-4.7 bytes and is 16 bytes or shorter 99.9% of the
//! time, so [`Key`] packs one into words and a folded 128-bit product mixes
//! them, against FNV's per-byte chain at 15-18% of encode self time. The fold
//! is wyhash's mixing step, preferred to `foldhash` because it measures 10%
//! faster on the same piece stream (13.47 us against 14.84).

/// 2^64 / phi, rounded odd: Knuth's multiplicative-hashing constant.
const K1: u64 = 0x9E37_79B9_7F4A_7C15;
/// xxHash's second prime, so the two operands are perturbed differently.
const K2: u64 = 0xC2B2_AE3D_27D4_EB4F;

/// Mix two words by folding their 128-bit product: full avalanche.
#[inline(always)]
#[must_use]
pub fn fold(a: u64, b: u64) -> u64 {
    let product = u128::from(a ^ K1) * u128::from(b ^ K2);
    (product as u64) ^ ((product >> 64) as u64)
}

/// Finalize a single word that has bits but no avalanche: an id, a seed.
#[inline(always)]
#[must_use]
pub fn mix(x: u64) -> u64 {
    fold(x, x.rotate_left(32))
}

/// A short piece packed into `W` words, losslessly.
///
/// The packing is injective within a length -- front and back windows overlap
/// rather than mask -- so equal words and equal length mean the same bytes
/// exactly, and a slot holding both verifies a hit with no byte comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key<const W: usize> {
    words: [u64; W],
    len: u8,
}

impl<const W: usize> Key<W> {
    pub const MAX_LEN: usize = W * 8;

    /// Pack `piece`, or `None` when it is longer than [`Self::MAX_LEN`].
    #[inline(always)]
    #[must_use]
    pub fn of(piece: &[u8]) -> Option<Self> {
        let n = piece.len();
        if n > Self::MAX_LEN {
            return None;
        }
        let mut words = [0u64; W];
        if n <= 8 {
            // A masked load would overrun; these read only bytes that exist.
            words[0] = match n {
                0 => 0,
                1..=3 => {
                    u64::from(piece[0]) << 16
                        | u64::from(piece[n >> 1]) << 8
                        | u64::from(piece[n - 1])
                }
                4..=7 => u64::from(word4(&piece[..4])) << 32 | u64::from(word4(&piece[n - 4..])),
                _ => word8(piece),
            };
        } else {
            // Leading bytes first, trailing second; on a short piece they
            // overlap, which covers the middle.
            let half = W / 2;
            let span = n.min(half * 8);
            fill(&mut words[..half], &piece[..span]);
            fill(&mut words[half..], &piece[n - span..]);
        }
        Some(Self {
            words,
            len: n as u8,
        })
    }

    /// The hash under `seed`, which separates vocabularies sharing a cache.
    #[inline(always)]
    #[must_use]
    pub fn hash(&self, seed: u64) -> u64 {
        // Length joins the mix: `"a"` and `"aa"` pack to the same word.
        let mut acc = fold(self.words[0] ^ seed, u64::from(self.len));
        for word in &self.words[1..] {
            acc = fold(acc, *word);
        }
        acc
    }

    /// Comparing these and [`len`](Self::len) is an exact identity test.
    #[inline(always)]
    #[must_use]
    pub fn words(&self) -> &[u64; W] {
        &self.words
    }

    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Fill `words` from `bytes`, zero-padding the last one. `bytes` must fit.
#[inline(always)]
fn fill(words: &mut [u64], bytes: &[u8]) {
    debug_assert!(bytes.len() <= words.len() * 8);
    let (chunks, rest) = bytes.as_chunks::<8>();
    for (word, chunk) in words.iter_mut().zip(chunks) {
        *word = u64::from_le_bytes(*chunk);
    }
    if !rest.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rest.len()].copy_from_slice(rest);
        words[bytes.len() / 8] = u64::from_le_bytes(tail);
    }
}

/// Hash any byte string: [`Key`] when short, else a fold over words. The long
/// arm is for vocabulary rows, not for a hot loop.
#[inline]
#[must_use]
pub fn piece_hash(bytes: &[u8], seed: u64) -> u64 {
    match Key::<2>::of(bytes) {
        Some(key) => key.hash(seed),
        None => {
            let mut acc = fold(seed, bytes.len() as u64);
            let (chunks, rest) = bytes.as_chunks::<8>();
            for chunk in chunks {
                acc = fold(acc, u64::from_le_bytes(*chunk));
            }
            if !rest.is_empty() {
                let mut tail = [0u8; 8];
                tail[..rest.len()].copy_from_slice(rest);
                acc = fold(acc, u64::from_le_bytes(tail));
            }
            acc
        }
    }
}

#[inline(always)]
fn word4(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().expect("a four-byte window"))
}

#[inline(always)]
fn word8(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().expect("an eight-byte window"))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn packing_a_short_piece_is_lossless() {
        let mut seen: HashMap<(u64, u64, usize), Vec<u8>> = HashMap::new();
        let mut state = 0x243f_6a88_85a3_08d3u64;
        for len in 0..=Key::<2>::MAX_LEN {
            for _ in 0..4_000 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let piece: Vec<u8> = (0..len)
                    .map(|i| (state >> (i % 8 * 8)) as u8 ^ i as u8)
                    .collect();
                let key = Key::<2>::of(&piece).expect("within MAX_LEN");
                let [a, b] = *key.words();
                if let Some(other) = seen.insert((a, b, key.len()), piece.clone()) {
                    assert_eq!(other, piece, "two pieces pack to one key");
                }
            }
        }
    }

    #[test]
    fn a_piece_past_the_bound_has_no_key() {
        assert!(Key::<2>::of(&[0u8; Key::<2>::MAX_LEN]).is_some());
        assert!(Key::<2>::of(&[0u8; Key::<2>::MAX_LEN + 1]).is_none());
    }

    #[test]
    fn the_seed_moves_the_hash() {
        let key = Key::<2>::of(b" the").expect("short");
        assert_ne!(key.hash(0), key.hash(1));
        assert_eq!(key.hash(7), key.hash(7));
    }

    #[test]
    fn long_pieces_hash_by_content_and_length() {
        let long = b"the quick brown fox jumps over the lazy dog".as_slice();
        assert_eq!(piece_hash(long, 3), piece_hash(long, 3));
        assert_ne!(piece_hash(long, 3), piece_hash(&long[..long.len() - 1], 3));
        assert_ne!(piece_hash(long, 3), piece_hash(long, 4));
    }

    #[test]
    fn the_low_bits_spread_over_a_corpus_of_pieces() {
        let words = [
            "the", " the", "a", " of", "ing", " and", "tion", " to", "s", " in",
        ];
        let mut buckets = [0usize; 8];
        for (i, w) in words.iter().enumerate() {
            for suffix in 0..64u8 {
                let mut piece = w.as_bytes().to_vec();
                piece.push(b'a' + suffix % 26);
                piece.push(b'0' + (i as u8 + suffix) % 10);
                let h = Key::<2>::of(&piece).expect("short").hash(0x1234);
                buckets[(h & 7) as usize] += 1;
            }
        }
        let total: usize = buckets.iter().sum();
        for count in buckets {
            assert!(
                count * 4 > total / 8,
                "bucket {count} of {total} is far below its share: {buckets:?}"
            );
        }
    }
}
