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

//! `block-hash` — bit-exact aHash block hashing, as a dependency-light leaf
//! crate.
//!
//! A port of mammoth's `internal/blockhash`, which is itself a port of Mojo's
//! stdlib `_ahash.mojo` chosen so that block hashes match MAX byte for byte.
//! Block hashes are an external contract: they key the shared prefix index the
//! orchestrator replicas exchange over NATS and, at any block size
//! [`matches_max`] accepts (a multiple of four tokens, the default 128
//! included, or at most four), they line up with the block hashes MAX's paged
//! KV cache computes for the same prompt. At other block sizes they
//! deliberately do not — see [`AHasher::update_with_image`]
//! for what Go's loop bound costs there. A one-bit divergence does not fail
//! loudly, it silently destroys cache-affinity routing, so every constant,
//! cast, and loop bound here mirrors the Go source and is pinned by
//! `testdata/blockhash_golden.json`.
//!
//! Every implementation of this algorithm (Mojo, Go, and Rust on two sides of
//! a gRPC boundary) is a chance for the contract to break silently, so the
//! Rust copy lives here rather than inside either consumer:
//! `orchestrator-core` re-exports it as its `blockhash` module for
//! prefix-aware routing, and `page-hash` builds mach's KV page hash on it so
//! an engine keys its pages the way the router looks them up. The only
//! dependency is `core`, so neither side pays for the other.
//!
//! The scheme: tokens are serialized as little-endian `int32`, cut into
//! fixed-size blocks (trailing partial block dropped), each block hashed with
//! aHash under an all-zero key, and the per-block hashes chained with
//! `curr = hash_uint64_pair(prev, token_hash)` so a block hash identifies the
//! whole prefix up to and including that block.
//!
//! Nothing here allocates, blocks, or locks: [`hash_blocks`] returns a lazy
//! iterator that hashes each block straight out of the caller's token slice.

use core::num::NonZeroUsize;

/// Stable identifier for this block-hashing scheme.
///
/// Block hashes only mean the same thing across processes that share this ID,
/// so shared routing state keys on it (together with the block size). Any
/// change to the algorithm, the serialization, or the chaining must bump the
/// version suffix, or replicas on the old and new schemes silently corrupt one
/// another's cohorts.
pub const AHASH_ID: &str = "ahash-v1";

/// Block size MAX's paged KV cache uses by default, in tokens.
pub const DEFAULT_BLOCK_SIZE: NonZeroUsize = match NonZeroUsize::new(128) {
    Some(size) => size,
    // Unreachable; written as a `match` because `Option::unwrap` is a denied
    // panic path even in a const initializer.
    None => NonZeroUsize::MIN,
};

/// Whether block hashes at `block_size` match the ones MAX computes.
///
/// Go's bound and Mojo's diverge only inside the `length > 16` branch of
/// [`AHasher::update_with_image`], so a block of at most four `int32` tokens
/// takes the shared small-input path and always agrees. Above that they agree
/// on a whole number of 16-byte groups.
///
/// Where they diverge, `block_size % 4` tokens of every block are never fed to
/// the hasher, so two prompts differing only there collide. The dropped tokens
/// sit at the seam between the forward loop and the tail, not at the head: at
/// block size 9 it is token 4. The `block_size_5` and `block_size_9` golden
/// cases pin the Go-identical values that are deliberately not MAX-identical.
#[must_use]
pub fn matches_max(block_size: usize) -> bool {
    block_size != 0 && (block_size <= 4 || block_size.is_multiple_of(4))
}

/// `MULTIPLE` from Mojo's `_ahash.mojo` (the PCG multiplier).
const MULTIPLE: u64 = 6_364_136_223_846_793_005;

/// `ROT` from Mojo's `_ahash.mojo`.
const ROT: u32 = 23;

/// Pi constants folded into the key at initialization.
const PI_KEY: [u64; 4] = [
    0x243F_6A88_85A3_08D3,
    0x1319_8A2E_0370_7344,
    0xA409_3822_299F_31D0,
    0x082E_FA98_EC4E_6C89,
];

/// A little-endian byte image the hasher consumes.
///
/// The hashing algorithm is written once, against this trait, so the byte path
/// ([`hash_bytes`]) and the token path ([`hash_blocks`]) cannot drift apart:
/// the token image is the `int32` serialization of a block of tokens, read
/// without ever materializing those bytes.
trait ByteImage {
    /// Length of the image in bytes.
    fn len(&self) -> usize;
    /// Byte at `offset`.
    fn byte_at(&self, offset: usize) -> u8;
    /// Little-endian `u16` at `offset`.
    fn u16_at(&self, offset: usize) -> u16;
    /// Little-endian `u32` at `offset`.
    fn u32_at(&self, offset: usize) -> u32;
    /// Little-endian `u64` at `offset`.
    fn u64_at(&self, offset: usize) -> u64;
}

impl ByteImage for [u8] {
    fn len(&self) -> usize {
        <[u8]>::len(self)
    }

    fn byte_at(&self, offset: usize) -> u8 {
        self.get(offset).copied().unwrap_or(0)
    }

    fn u16_at(&self, offset: usize) -> u16 {
        let mut bytes = [0u8; 2];
        if let Some(source) = self.get(offset..offset + 2) {
            bytes.copy_from_slice(source);
        }
        u16::from_le_bytes(bytes)
    }

    fn u32_at(&self, offset: usize) -> u32 {
        let mut bytes = [0u8; 4];
        if let Some(source) = self.get(offset..offset + 4) {
            bytes.copy_from_slice(source);
        }
        u32::from_le_bytes(bytes)
    }

    fn u64_at(&self, offset: usize) -> u64 {
        let mut bytes = [0u8; 8];
        if let Some(source) = self.get(offset..offset + 8) {
            bytes.copy_from_slice(source);
        }
        u64::from_le_bytes(bytes)
    }
}

/// The little-endian `int32` serialization of one block of tokens, read in
/// place: `TokenImage` never builds the byte buffer the Go implementation
/// writes per block, it derives each word from the token slice directly.
#[derive(Clone, Copy)]
struct TokenImage<'a> {
    tokens: &'a [i64],
    overrides: &'a [TokenHashOverride],
    /// Absolute index of the block's first token in `tokens`.
    start: usize,
    /// Block length in tokens.
    block_size: usize,
}

impl TokenImage<'_> {
    /// The `index`-th token of this block, as its little-endian `u32` image,
    /// with any override for that absolute position substituted in.
    ///
    /// The `int32` truncation lives here, mirroring Go's `uint32(int32(token))`
    /// at the same point in its loop, so no caller has to narrow its token
    /// slice just to hash it.
    ///
    /// The override scan is skipped entirely when there are none, so the
    /// clean-stream hot path costs one branch; with overrides it is linear in
    /// their count, which is the number of images in the request.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the narrowing IS the serialization: tokens go in as int32, so \
                  a checked conversion would change the hash"
    )]
    fn word(&self, index: usize) -> u32 {
        let position = self.start + index;
        let raw = self.tokens.get(position).copied().unwrap_or(0);
        let value = if self.overrides.is_empty() {
            raw
        } else {
            self.overrides
                .iter()
                .rev()
                .find(|entry| entry.position == position)
                .map_or(raw, |entry| entry.value)
        };
        (value as i32).cast_unsigned()
    }
}

impl ByteImage for TokenImage<'_> {
    fn len(&self) -> usize {
        self.block_size * 4
    }

    fn byte_at(&self, offset: usize) -> u8 {
        let shift = (offset % 4) * 8;
        ((self.word(offset / 4) >> shift) & 0xFF) as u8
    }

    fn u16_at(&self, offset: usize) -> u16 {
        u16::from(self.byte_at(offset)) | (u16::from(self.byte_at(offset + 1)) << 8)
    }

    fn u32_at(&self, offset: usize) -> u32 {
        if offset.is_multiple_of(4) {
            return self.word(offset / 4);
        }
        u32::from(self.u16_at(offset)) | (u32::from(self.u16_at(offset + 2)) << 16)
    }

    fn u64_at(&self, offset: usize) -> u64 {
        // Every `u64` read the algorithm makes on a token image sits at a
        // multiple of four bytes -- block lengths are `block_size * 4` and the
        // offsets are 0, multiples of 16, `len - 16`, and `len - 8` -- so this
        // is always the aligned two-token case in practice.
        if offset.is_multiple_of(4) {
            let index = offset / 4;
            return u64::from(self.word(index)) | (u64::from(self.word(index + 1)) << 32);
        }
        u64::from(self.u32_at(offset)) | (u64::from(self.u32_at(offset + 4)) << 32)
    }
}

/// The aHash state: Mojo's `AHasher`, keyed and stepped identically.
#[derive(Clone, Copy, Debug)]
pub struct AHasher {
    buffer: u64,
    pad: u64,
    extra_keys: [u64; 2],
}

impl AHasher {
    /// Creates a hasher from a 256-bit key, mixed with the pi constants by XOR.
    ///
    /// Block hashing always uses the all-zero key, which reproduces MAX's
    /// unseeded `ahash64`.
    #[must_use]
    pub const fn new(key: [u64; 4]) -> Self {
        Self {
            buffer: key[0] ^ PI_KEY[0],
            pad: key[1] ^ PI_KEY[1],
            extra_keys: [key[2] ^ PI_KEY[2], key[3] ^ PI_KEY[3]],
        }
    }

    /// Consumes `data` to update the internal buffer.
    pub fn update_with_bytes(&mut self, data: &[u8]) {
        self.update_with_image(data);
    }

    /// Computes the hash of everything fed in so far.
    #[must_use]
    pub fn finish(&self) -> u64 {
        let rotation = (self.buffer & 63) as u32;
        folded_multiply(self.buffer, self.pad).rotate_left(rotation)
    }

    /// Updates the buffer with 16 bytes of data.
    fn large_update(&mut self, new_data: [u64; 2]) {
        let xored = [
            new_data[0] ^ self.extra_keys[0],
            new_data[1] ^ self.extra_keys[1],
        ];
        let combined = folded_multiply(xored[0], xored[1]);
        self.buffer = (self.buffer.wrapping_add(self.pad) ^ combined).rotate_left(ROT);
    }

    /// The one copy of `_update_with_bytes`, shared by both images.
    fn update_with_image<I: ByteImage + ?Sized>(&mut self, image: &I) {
        let length = image.len();
        self.buffer = self
            .buffer
            .wrapping_add(length as u64)
            .wrapping_mul(MULTIPLE);

        if length <= 8 {
            self.large_update(read_small(image));
            return;
        }
        if length <= 16 {
            self.large_update([image.u64_at(0), image.u64_at(length - 8)]);
            return;
        }

        // Tail first, then forward 16-byte blocks that stop short of it.
        //
        // The bound is the Go implementation's `offset+16 <= length-16`, not
        // Mojo's `length - offset > 16`. The two agree exactly when `length` is
        // a multiple of 16 -- which is every block whose size is a multiple of
        // four tokens, including the default 128 -- and diverge otherwise.
        //
        // The divergence is not a rounding difference: at a block size of
        // 4n+r (n >= 1, r >= 1), the `r` tokens between the last forward block
        // and the tail are never fed to the hasher at all, so any two prompts
        // differing only there collide. A block size of 5 hashes tokens 1..5 of
        // each block and ignores token 0. Those sizes therefore do *not* match
        // MAX, and the golden cases `block_size_5` and `block_size_9` pin the
        // Go-identical result rather than a MAX-identical one. Go is the parity
        // contract for this port, so Go's bound is what ships; see the PR for
        // DISTINF-259.
        self.large_update([image.u64_at(length - 16), image.u64_at(length - 8)]);
        let mut offset = 0usize;
        while offset + 16 <= length - 16 {
            self.large_update([image.u64_at(offset), image.u64_at(offset + 8)]);
            offset += 16;
        }
    }
}

/// Extends both values to 128 bits, multiplies, and XORs the halves.
#[allow(
    clippy::cast_possible_truncation,
    reason = "folding a 128-bit product means XORing its halves; each cast \
              takes one half on purpose"
)]
const fn folded_multiply(lhs: u64, rhs: u64) -> u64 {
    let wide = (lhs as u128) * (rhs as u128);
    ((wide >> 64) as u64) ^ (wide as u64)
}

/// Produces a `[u64; 2]` from an image of eight bytes or fewer.
fn read_small<I: ByteImage + ?Sized>(image: &I) -> [u64; 2] {
    let length = image.len();
    if length >= 4 {
        return [
            u64::from(image.u32_at(0)),
            u64::from(image.u32_at(length - 4)),
        ];
    }
    if length >= 2 {
        return [
            u64::from(image.u16_at(0)),
            u64::from(image.byte_at(length - 1)),
        ];
    }
    if length == 1 {
        let first = u64::from(image.byte_at(0));
        return [first, first];
    }
    [0, 0]
}

/// Hashes a byte slice with aHash under the all-zero key.
#[must_use]
pub fn hash_bytes(data: &[u8]) -> u64 {
    let mut hasher = AHasher::new([0; 4]);
    hasher.update_with_bytes(data);
    hasher.finish()
}

/// Hashes two `u64` values directly, without serializing them to bytes.
///
/// This is the prefix-chaining primitive: a single `large_update` on a fresh
/// hasher, with no length mixed in, matching what MAX's `SIMD[uint64, 2]`
/// hash does. It is deliberately *not* the same as hashing the 16 bytes.
#[must_use]
pub fn hash_uint64_pair(a: u64, b: u64) -> u64 {
    let mut hasher = AHasher::new([0; 4]);
    hasher.large_update([a, b]);
    hasher.finish()
}

/// A token value substituted at one position while hashing, mirroring MAX's
/// `TokenHashOverride`.
///
/// This lets a multimodal routing hash fold an image's content key into the
/// block hash at the image's start position while the token stream itself
/// stays clean, so the same slice can be forwarded verbatim as the worker's
/// prefill tokens. The result is identical to baking the value into the token
/// stream and hashing that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TokenHashOverride {
    /// Zero-based token position. Positions at or past `tokens.len()`, and
    /// positions inside a dropped trailing partial block, have no effect.
    pub position: usize,
    /// Value hashed at `position` in place of the original token, wrapped to
    /// `int32` like any other token. The encoder's `content_key` is an `int64`,
    /// so it is the wrap that makes this fit.
    pub value: i64,
}

impl TokenHashOverride {
    /// Creates an override of `position` with `value`.
    #[must_use]
    pub const fn new(position: usize, value: i64) -> Self {
        Self { position, value }
    }
}

/// Lazy iterator over the chained hashes of each complete block.
///
/// Yields one hash per complete block, in order; a trailing partial block is
/// dropped. Hashing happens in [`Iterator::next`], so nothing is computed for
/// blocks the caller never asks for.
#[derive(Clone, Debug)]
pub struct BlockHashes<'a> {
    tokens: &'a [i64],
    overrides: &'a [TokenHashOverride],
    block_size: usize,
    num_blocks: usize,
    next_block: usize,
    prev_hash: u64,
}

impl Iterator for BlockHashes<'_> {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        if self.next_block >= self.num_blocks {
            return None;
        }
        let start = self.next_block * self.block_size;
        // Blocks with no override in range hash exactly as a clean stream
        // does, so hand them the empty slice: the per-token scan in
        // `TokenImage::word` then costs one branch instead of one pass over
        // every override, turning the cost of k overrides on a T-token prompt
        // from O(T * k) into O(T + blocks * k).
        let overrides = if self
            .overrides
            .iter()
            .any(|entry| entry.position >= start && entry.position - start < self.block_size)
        {
            self.overrides
        } else {
            &[]
        };
        let image = TokenImage {
            tokens: self.tokens,
            overrides,
            start,
            block_size: self.block_size,
        };
        let mut hasher = AHasher::new([0; 4]);
        hasher.update_with_image(&image);
        let curr_hash = hash_uint64_pair(self.prev_hash, hasher.finish());
        self.prev_hash = curr_hash;
        self.next_block += 1;
        Some(curr_hash)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.num_blocks - self.next_block;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for BlockHashes<'_> {}

/// Hashes `tokens` into blocks of `block_size`, chaining from `parent_hash`.
///
/// Token values are serialized as little-endian `int32`, matching MAX; the
/// slice is `i64` so it takes the orchestrator's tokenized prompt (and Go's
/// `[]int`) without a narrowing copy, and the wrap Go and MAX both perform
/// happens during serialization.
///
/// A trailing partial block is dropped, so the iterator yields
/// `tokens.len() / block_size` hashes.
#[must_use]
pub fn hash_blocks(tokens: &[i64], block_size: NonZeroUsize, parent_hash: u64) -> BlockHashes<'_> {
    hash_blocks_with_overrides(tokens, block_size, parent_hash, &[])
}

/// [`hash_blocks`] with per-position token-value overrides applied before
/// serialization.
///
/// `tokens` is never modified: the caller keeps the clean stream to forward as
/// the worker's prefill tokens. Overrides at positions at or past
/// `tokens.len()`, or inside the dropped trailing partial block, have no
/// effect. Where several entries name the same position, the last one wins,
/// matching what building a map from the list would do. Go's implementation
/// also ignores negative positions; a negative position is unrepresentable
/// here.
#[must_use]
pub fn hash_blocks_with_overrides<'a>(
    tokens: &'a [i64],
    block_size: NonZeroUsize,
    parent_hash: u64,
    overrides: &'a [TokenHashOverride],
) -> BlockHashes<'a> {
    let block_size = block_size.get();
    BlockHashes {
        tokens,
        overrides,
        block_size,
        num_blocks: tokens.len() / block_size,
        next_block: 0,
        prev_hash: parent_hash,
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "fixtures serialize tokens as int32 the way the hasher does, and \
              index small loop bounds into i64 token values"
)]
mod tests {
    use core::num::NonZeroUsize;
    use std::sync::LazyLock;

    use proptest::prelude::*;
    use serde::Deserialize;

    use super::{
        AHasher, BlockHashes, TokenHashOverride, TokenImage, folded_multiply, hash_blocks,
        hash_blocks_with_overrides, hash_bytes, hash_uint64_pair, matches_max, read_small,
    };

    /// Cross-language fixture: token sequences and their per-block hashes, taken
    /// from the Go implementation at the parity pin (mammoth `5ea615600`,
    /// `internal/blockhash`). `max_anchor` is the one hash in that package's
    /// tests that came from MAX's own Mojo generator rather than from Go, so it
    /// ties the whole chain back to MAX.
    const GOLDEN_JSON: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/blockhash_golden.json"
    ));

    #[derive(Deserialize)]
    struct Golden {
        schema: String,
        hasher_id: String,
        max_anchor: MaxAnchor,
        folded_multiply: Vec<FoldedCase>,
        read_small: Vec<HexCase<[u64; 2]>>,
        ahasher_keyed: Vec<KeyedCase>,
        hash_bytes: Vec<HexCase<u64>>,
        hash_uint64_pair: Vec<PairCase>,
        hash_blocks: Vec<BlocksCase>,
        hash_blocks_with_overrides: Vec<BlocksCase>,
        invalid_block_sizes: Vec<i64>,
    }

    #[derive(Deserialize)]
    struct MaxAnchor {
        expected_signed: i64,
    }

    #[derive(Deserialize)]
    struct FoldedCase {
        name: String,
        lhs: u64,
        rhs: u64,
        expected: u64,
    }

    /// A case whose input is a hex-encoded byte string; `T` is whatever the
    /// function under test returns.
    #[derive(Deserialize)]
    struct HexCase<T> {
        name: String,
        data_hex: String,
        expected: T,
    }

    /// A hasher built from a non-zero key. Block hashing itself only ever
    /// uses the all-zero key, so these are what pin which key word reaches
    /// which field.
    #[derive(Deserialize)]
    struct KeyedCase {
        name: String,
        key: [u64; 4],
        data_hex: String,
        expected: u64,
    }

    #[derive(Deserialize)]
    struct PairCase {
        name: String,
        a: u64,
        b: u64,
        expected: u64,
    }

    /// Shared by the `hash_blocks` and `hash_blocks_with_overrides` fixtures;
    /// the former's cases carry no `overrides` key.
    #[derive(Deserialize)]
    struct BlocksCase {
        name: String,
        tokens: Vec<i64>,
        block_size: i64,
        parent_hash: u64,
        #[serde(default)]
        overrides: Vec<OverrideEntry>,
        expected: Vec<u64>,
    }

    #[derive(Deserialize)]
    struct OverrideEntry {
        position: i64,
        value: i64,
    }

    /// Parsed once: every test reads the same 50 KB fixture.
    static GOLDEN: LazyLock<Golden> =
        LazyLock::new(|| serde_json::from_str(GOLDEN_JSON).expect("golden fixture parses"));

    fn from_hex(text: &str) -> Vec<u8> {
        assert!(text.len().is_multiple_of(2), "hex string has an odd length");
        text.as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let digits = str::from_utf8(pair).expect("hex digits are ASCII");
                u8::from_str_radix(digits, 16).expect("hex digits parse")
            })
            .collect()
    }

    fn block_size(value: i64) -> NonZeroUsize {
        NonZeroUsize::new(usize::try_from(value).expect("block size fits in usize"))
            .expect("block size is non-zero")
    }

    fn collect(hashes: BlockHashes<'_>) -> Vec<u64> {
        hashes.collect()
    }

    #[test]
    fn fixture_is_the_expected_schema() {
        assert_eq!(GOLDEN.schema, "blockhash-golden-v1");
        assert_eq!(GOLDEN.hasher_id, super::AHASH_ID);
        assert_eq!(super::AHASH_ID, "ahash-v1");
        assert_eq!(super::DEFAULT_BLOCK_SIZE.get(), 128);
    }

    /// The single hash in the Go package's tests that MAX's Mojo generator
    /// produced. Matching it means this port agrees with MAX itself, not merely
    /// with the Go port of MAX.
    #[test]
    fn matches_the_max_generated_anchor_hash() {
        let tokens: Vec<i64> = (0..128).collect();
        let hashes = collect(hash_blocks(&tokens, block_size(128), 0));
        assert_eq!(hashes.len(), 1);
        assert_eq!(hashes[0].cast_signed(), GOLDEN.max_anchor.expected_signed);
    }

    #[test]
    fn folded_multiply_matches_golden() {
        for case in &GOLDEN.folded_multiply {
            assert_eq!(
                folded_multiply(case.lhs, case.rhs),
                case.expected,
                "folded_multiply case {}",
                case.name
            );
        }
    }

    #[test]
    fn read_small_matches_golden() {
        for case in &GOLDEN.read_small {
            let data = from_hex(&case.data_hex);
            assert_eq!(
                read_small(data.as_slice()),
                case.expected,
                "read_small case {}",
                case.name
            );
        }
    }

    #[test]
    fn hash_bytes_matches_golden() {
        for case in &GOLDEN.hash_bytes {
            let data = from_hex(&case.data_hex);
            assert_eq!(
                hash_bytes(&data),
                case.expected,
                "hash_bytes case {}",
                case.name
            );
        }
    }

    /// Which key word lands in which hasher field, pinned.
    ///
    /// Every other fixture here hashes under the all-zero key, which cannot
    /// tell `key[1] -> pad` from `key[2]`/`key[3] -> extra_keys`, nor catch a
    /// swap between the latter two: a zero key word XORs into any of them and
    /// leaves the same hasher. Go's own `TestAHasher_DifferentKeys` only
    /// asserts that
    /// different keys produce different hashes, so the mapping was unpinned on
    /// both sides -- a refactor of `new` could have diverged from MAX's
    /// `hash_seeded` with every test still green. These vectors come from the
    /// same Go implementation at the same parity pin as the rest of the
    /// fixture.
    #[test]
    fn a_keyed_hasher_matches_golden() {
        for case in &GOLDEN.ahasher_keyed {
            let data = from_hex(&case.data_hex);
            let mut hasher = AHasher::new(case.key);
            hasher.update_with_bytes(&data);
            assert_eq!(
                hasher.finish(),
                case.expected,
                "keyed hasher case {}",
                case.name
            );
        }
    }

    /// A block size above four that is not a multiple of four leaves
    /// `block_size % 4` tokens of every block unread, so prompts differing only
    /// there collide.
    ///
    /// This is Go's behaviour reproduced deliberately, not a defect in the
    /// port -- but it is why the module doc's MAX-parity claim is conditional,
    /// and it is a total collision class rather than a rounding difference.
    /// Pinned so that if the loop bound ever moves, it moves visibly.
    #[test]
    fn a_block_size_that_is_not_a_multiple_of_four_ignores_each_blocks_head() {
        let five = block_size(5);
        assert_eq!(
            collect(hash_blocks(&[7, 1, 2, 3, 4], five, 0)),
            collect(hash_blocks(&[9, 1, 2, 3, 4], five, 0)),
            "token 0 of a five-token block is never fed to the hasher"
        );

        // Four, and every other multiple of four, reads the whole block.
        let four = block_size(4);
        assert_ne!(
            collect(hash_blocks(&[7, 1, 2, 3], four, 0)),
            collect(hash_blocks(&[9, 1, 2, 3], four, 0))
        );
    }

    #[test]
    fn hash_uint64_pair_matches_golden() {
        for case in &GOLDEN.hash_uint64_pair {
            assert_eq!(
                hash_uint64_pair(case.a, case.b),
                case.expected,
                "hash_uint64_pair case {}",
                case.name
            );
        }
    }

    #[test]
    fn hash_blocks_matches_golden() {
        for case in &GOLDEN.hash_blocks {
            let hashes = collect(hash_blocks(
                &case.tokens,
                block_size(case.block_size),
                case.parent_hash,
            ));
            assert_eq!(hashes, case.expected, "hash_blocks case {}", case.name);
        }
    }

    #[test]
    fn hash_blocks_with_overrides_matches_golden() {
        for case in &GOLDEN.hash_blocks_with_overrides {
            // Go ignores negative override positions; `usize` makes them
            // unrepresentable, so dropping them here is the same behavior.
            let overrides: Vec<TokenHashOverride> = case
                .overrides
                .iter()
                .filter_map(|entry| {
                    usize::try_from(entry.position)
                        .ok()
                        .map(|position| TokenHashOverride::new(position, entry.value))
                })
                .collect();
            let hashes = collect(hash_blocks_with_overrides(
                &case.tokens,
                block_size(case.block_size),
                case.parent_hash,
                &overrides,
            ));
            assert_eq!(
                hashes, case.expected,
                "hash_blocks_with_overrides case {}",
                case.name
            );
        }
    }

    /// Go returns `ErrInvalidBlockSize` for a block size of zero or less. This
    /// port takes a `NonZeroUsize`, so those calls do not typecheck; the
    /// fixture's cases are covered by the constructor rejecting them.
    #[test]
    fn invalid_block_sizes_are_unrepresentable() {
        for &value in &GOLDEN.invalid_block_sizes {
            let as_usize = usize::try_from(value).ok();
            assert!(
                as_usize.is_none_or(|size| NonZeroUsize::new(size).is_none()),
                "block size {value} should not be constructible"
            );
        }
    }

    #[test]
    fn empty_and_partial_input_yield_no_blocks() {
        let none: Vec<u64> = Vec::new();
        assert_eq!(collect(hash_blocks(&[], block_size(128), 0)), none);
        assert_eq!(collect(hash_blocks(&[1, 2, 3], block_size(4), 0)), none);
    }

    #[test]
    fn iterator_reports_an_exact_length() {
        let tokens: Vec<i64> = (0..385).collect();
        let hashes = hash_blocks(&tokens, block_size(128), 0);
        assert_eq!(hashes.len(), 3);
        assert_eq!(hashes.count(), 3);
    }

    /// Arbitrary token sequences, small enough that the shrinker stays useful
    /// and wide enough to cross the `int32` boundaries -- including values
    /// outside them, which exercise the wrap `TokenImage::word` performs.
    fn tokens_strategy(max_len: usize) -> impl Strategy<Value = Vec<i64>> {
        prop::collection::vec(
            prop_oneof![
                3 => any::<i32>().prop_map(i64::from),
                1 => -4i64..4,
                1 => Just(i64::from(i32::MIN)),
                1 => Just(i64::from(i32::MAX)),
                1 => any::<i64>(),
            ],
            0..=max_len,
        )
    }

    proptest! {
        /// The chained-prefix invariant: a block hash is a hash of the whole
        /// prefix up to and including that block. Splitting the stream at any
        /// block boundary and re-entering with the preceding hash as the parent
        /// reproduces the same tail, and hashing only the prefix reproduces the
        /// same head.
        #[test]
        fn chained_prefix_invariant(
            tokens in tokens_strategy(40),
            size in 1usize..=8,
            parent in any::<u64>(),
        ) {
            let size = NonZeroUsize::new(size).expect("size is non-zero");
            let all = collect(hash_blocks(&tokens, size, parent));
            prop_assert_eq!(all.len(), tokens.len() / size.get());

            for split in 0..=all.len() {
                let boundary = split * size.get();

                let head = collect(hash_blocks(&tokens[..boundary], size, parent));
                prop_assert_eq!(&head[..], &all[..split]);

                let carried = if split == 0 { parent } else { all[split - 1] };
                let tail = collect(hash_blocks(&tokens[boundary..], size, carried));
                prop_assert_eq!(&tail[..], &all[split..]);
            }
        }

        /// Hashing a block through the in-place token image must equal hashing
        /// its materialized little-endian `int32` bytes. This is what keeps the
        /// allocation-free token path from drifting away from the byte path the
        /// golden `hash_bytes` vectors pin.
        #[test]
        fn token_image_equals_serialized_bytes(
            tokens in tokens_strategy(40),
            size in 1usize..=8,
        ) {
            let block_count = tokens.len() / size;
            for block in 0..block_count {
                let start = block * size;
                let image = TokenImage {
                    tokens: &tokens,
                    overrides: &[],
                    start,
                    block_size: size,
                };
                let mut hasher = AHasher::new([0; 4]);
                hasher.update_with_image(&image);

                let bytes: Vec<u8> = tokens[start..start + size]
                    .iter()
                    .flat_map(|token| (*token as i32).to_le_bytes())
                    .collect();
                prop_assert_eq!(hasher.finish(), hash_bytes(&bytes));
            }
        }

        /// Overriding positions while hashing is indistinguishable from baking
        /// those values into the token stream, which is the property MAX's
        /// `TokenHashOverride` relies on -- and the caller's slice is untouched.
        #[test]
        fn overrides_equal_a_baked_stream(
            tokens in tokens_strategy(40).prop_filter("non-empty", |t| !t.is_empty()),
            raw_overrides in prop::collection::vec((0usize..48, any::<i64>()), 0..6),
            size in 1usize..=8,
            parent in any::<u64>(),
        ) {
            let size = NonZeroUsize::new(size).expect("size is non-zero");
            let overrides: Vec<TokenHashOverride> = raw_overrides
                .iter()
                .map(|(position, value)| TokenHashOverride::new(*position, *value))
                .collect();

            let mut baked = tokens.clone();
            for entry in &overrides {
                if let Some(slot) = baked.get_mut(entry.position) {
                    *slot = entry.value;
                }
            }

            let with_overrides =
                collect(hash_blocks_with_overrides(&tokens, size, parent, &overrides));
            let from_baked = collect(hash_blocks(&baked, size, parent));
            prop_assert_eq!(with_overrides, from_baked);
        }
    }

    /// [`matches_max`] must agree with the hasher it describes, not with a
    /// rule of thumb about it. A size "matches MAX" exactly when every token
    /// in the block reaches the hasher; the sizes that drop one are the sizes
    /// where Go's bound and Mojo's part company.
    ///
    /// Sizes 1 to 3 are the ones a `% 4` rule gets wrong: their blocks are at
    /// most 16 bytes, so both implementations take the small-input path.
    #[test]
    fn matches_max_agrees_with_which_sizes_hash_every_token() {
        for block_size in 1..=16usize {
            let n = NonZeroUsize::new(block_size).expect("nonzero");
            let tokens: Vec<i64> = (1..=block_size as i64).collect();
            let baseline = hash_blocks(&tokens, n, 0).next().expect("one block");

            let every_token_counts = (0..block_size).all(|i| {
                let mut bumped = tokens.clone();
                bumped[i] += 1 << 20;
                hash_blocks(&bumped, n, 0).next().expect("one block") != baseline
            });

            assert_eq!(
                matches_max(block_size),
                every_token_counts,
                "block_size {block_size}: matches_max says {}, but every-token-counts is {}",
                matches_max(block_size),
                every_token_counts,
            );
        }
    }
}
