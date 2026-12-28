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
//! `page-hash` — the KV-cache page hash, as a dependency-light leaf crate.
//!
//! The engine keys its prefix cache on these hashes (in `engine-kv`) and the
//! router reproduces them, without running the model, to route a request to the
//! worker already holding those pages. A one-bit divergence does not fail
//! loudly, it silently destroys cache affinity.
//!
//! The scheme is the chained aHash block hash MAX, mammoth and the
//! orchestrator key on, computed through the shared `block-hash` crate rather
//! than reimplemented.
//!
//! Three properties come with reproducing that key:
//!
//! - Tokens serialize as little-endian `int32`, so tokens differing only above
//!   bit 31 share a page key. No real vocabulary reaches 2^31.
//! - Keys match MAX at a page size aHash hashes whole, which
//!   [`block_hash::matches_max`] defines: a multiple of four tokens, or at
//!   most four, where the block is under 16 bytes and the two implementations
//!   share a path. Anywhere else `page_size % 4` tokens of every page never
//!   reach the hasher, so two pages differing only there share a key. That is
//!   a collision class rather than a rounding difference, and it costs
//!   correctness rather than affinity, so [`hash_pages`] yields nothing for
//!   such a size.
//! - Media identity folds in by substitution at the item's placeholder slot,
//!   not as an appended suffix — see [`hash_page_with_media`].
//! - A cache salt folds into the parent of the first page, so a salted chain
//!   shares no key with another salt's or an unsalted one's — see
//!   [`MediaHashSpan::cache_salt`]. The router does not salt, so a salted
//!   request's pages are invisible to its prefix-aware routing.
//!
//! The crate sits apart from `engine-kv` because the encoder would otherwise
//! depend on it, which pulls `engine-core` → `max-sys` and links `libmax.so`.
//! The encoder runs where there is no engine at all — the orchestrator, or a
//! disaggregated encode stage on CPU nodes.

use core::{num::NonZeroUsize, ops::Range};

use block_hash::TokenHashOverride;

#[cfg(test)]
mod shared_golden;

/// A page's content key: the chained aHash block hash of its tokens.
///
/// `PageKey(0)` is the "not committed" sentinel; see [`hash_page`] for why a
/// real hash of 0 is not remapped away from it.
///
/// The carrier is 128-bit while the scheme is 64-bit, so keys zero-extend
/// losslessly and truncate back for dKV's `u64` block key.
///
/// TODO(DISTINF-596): the upper 64 bits are always zero now, so narrow to
/// `u64` unless the dKV keying decision lands a 128-bit scheme needing them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PageKey(pub u128);

impl PageKey {
    /// The "not committed" sentinel.
    pub const UNCOMMITTED: PageKey = PageKey(0);

    #[must_use]
    pub fn is_uncommitted(self) -> bool {
        self.0 == 0
    }

    /// The key as the `u64` the chain and dKV's block key run on. Lossless:
    /// every key this crate produces is `<= u64::MAX`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn as_u64(self) -> u64 {
        debug_assert!(
            u64::try_from(self.0).is_ok(),
            "page keys always fit in u64 under the aHash scheme",
        );
        self.0 as u64
    }
}

impl From<u64> for PageKey {
    fn from(hash: u64) -> Self {
        PageKey(u128::from(hash))
    }
}

/// One media item's KV-hash contribution: the page containing `start` (its
/// first placeholder slot) is salted via [`hash_page_with_media`].
///
/// A request's cache salt rides the same list as a span with no slot (see
/// [`Self::cache_salt`]), so it reaches every place that hashes the
/// request's pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaHashSpan {
    /// Sequence position (token index) of the item's first placeholder token.
    pub start: usize,
    /// Stable content key of the media bytes (per-frame for video).
    pub content_key: i64,
}

/// The `start` of a cache-salt span. No prompt reaches this position, so the
/// span never substitutes a token.
const CACHE_SALT_SLOT: usize = usize::MAX;

/// Separates a salt key from the page hashes `hash_uint64_pair` also chains.
const CACHE_SALT_DOMAIN: u64 = 0x6361_6368_6573_616c;

impl MediaHashSpan {
    /// The span that isolates a request's pages under the cache salt `key`.
    ///
    /// [`hash_page_with_media`] folds it into the parent of the page at
    /// position 0, so every key of the chain depends on it. Requests share
    /// prefix pages only when their salt keys are equal.
    #[must_use]
    pub const fn cache_salt(key: i64) -> Self {
        Self {
            start: CACHE_SALT_SLOT,
            content_key: key,
        }
    }

    /// Whether this span is a cache salt rather than a media item.
    #[must_use]
    pub const fn is_cache_salt(&self) -> bool {
        self.start == CACHE_SALT_SLOT
    }
}

/// `parent` with each cache-salt span in `media` folded in.
fn salted_root(parent: PageKey, media: &[MediaHashSpan]) -> PageKey {
    media
        .iter()
        .filter(|span| span.is_cache_salt())
        .fold(parent, |root, span| {
            let salt =
                block_hash::hash_uint64_pair(CACHE_SALT_DOMAIN, span.content_key.cast_unsigned());
            PageKey::from(block_hash::hash_uint64_pair(root.as_u64(), salt))
        })
}

/// One page's chained aHash block hash, seeded at `parent`. An empty page
/// commits nothing, so the parent passes through.
///
/// A hash of 0 collides with [`PageKey::UNCOMMITTED`] and is not remapped away
/// (that would fork the key from MAX's), so a consumer must treat it as
/// uncommitted.
#[must_use]
pub fn hash_page(tokens: &[i64], parent: PageKey) -> PageKey {
    hash_page_with_overrides(tokens, &[], parent)
}

/// [`hash_page`] with per-slot token substitutions, page-relative.
fn hash_page_with_overrides(
    tokens: &[i64],
    overrides: &[TokenHashOverride],
    parent: PageKey,
) -> PageKey {
    let Some(block_size) = NonZeroUsize::new(tokens.len()) else {
        return parent;
    };
    block_hash::hash_blocks_with_overrides(tokens, block_size, parent.as_u64(), overrides)
        .next()
        .expect("one block per full-length page")
        .into()
}

/// [`hash_page`] with each in-page media item's content key substituted at its
/// placeholder slot, which is MAX's convention: `block_manager.py` builds a
/// `TokenHashOverride` at the item's first placeholder and substitutes there.
/// The orchestrator's router substitutes the same way, through
/// `block_hash::hash_blocks_with_overrides`.
///
/// Spans outside `[page_start, page_start + tokens.len())` are ignored, so a
/// page with no item in it hashes byte-identically to the text-only page,
/// which is what keeps a multimodal request sharing its text prefix with a
/// text-only one. Span order does not matter, because `block-hash` resolves an
/// override by position and where two name one slot the last wins.
///
/// At `page_start` 0, `parent` is the chain's root, and each cache-salt span
/// in `media` is folded into it first.
#[must_use]
pub fn hash_page_with_media(
    tokens: &[i64],
    page_start: usize,
    media: &[MediaHashSpan],
    parent: PageKey,
) -> PageKey {
    let parent = if page_start == 0 {
        salted_root(parent, media)
    } else {
        parent
    };
    let page_end = page_start + tokens.len();
    let overrides: Vec<TokenHashOverride> = media
        .iter()
        .filter(|span| span.start >= page_start && span.start < page_end)
        .map(|span| TokenHashOverride::new(span.start - page_start, span.content_key))
        .collect();
    hash_page_with_overrides(tokens, &overrides, parent)
}

/// One key per complete page of `tokens`, chained: the whole-sequence form of
/// [`hash_page`], for a caller holding a token stream and no page table.
///
/// Only tests call it; the router hashes through
/// `block_hash::hash_blocks_with_overrides` directly.
///
/// A trailing partial page is uncommitted and so omitted.
/// `parent` seeds the chain: [`PageKey::UNCOMMITTED`] for a fresh request, or
/// an existing prefix's last key to extend it.
///
/// A `page_size` [`block_hash::matches_max`] rejects yields no pages, since no
/// key it returned would identify its page.
#[must_use]
pub fn hash_pages(tokens: &[i64], page_size: usize, parent: PageKey) -> Vec<PageKey> {
    let Some(page_size) = NonZeroUsize::new(page_size).filter(|s| block_hash::matches_max(s.get()))
    else {
        return Vec::new();
    };
    until_sentinel(block_hash::hash_blocks(tokens, page_size, parent.as_u64()))
}

/// [`hash_pages`] from the root seed with `media` folded in at each item's
/// placeholder slot, one key per complete page.
///
/// Two requests share a key exactly when the cache would share the page. With
/// no media it equals `hash_pages(tokens, page_size, PageKey::UNCOMMITTED)`.
#[must_use]
pub fn hash_pages_with_media(
    tokens: &[i64],
    page_size: usize,
    media: &[MediaHashSpan],
) -> Vec<PageKey> {
    let pages = tokens.len().checked_div(page_size).unwrap_or(0);
    let mut keys = Vec::with_capacity(pages);
    extend_pages_with_media(
        &mut keys,
        PageKey::UNCOMMITTED,
        0..pages,
        page_size,
        media,
        |i| tokens.get(i).copied(),
    );
    keys
}

/// Appends to `keys` the chained keys of pages `pages` of a sequence whose
/// token at position `i` is `token_at(i)`, seeded by `parent`: the key of the
/// page before `pages.start`, or [`PageKey::UNCOMMITTED`] from page 0. This is
/// the one definition of a media-salted chain, for a caller that hashes it in
/// pieces (a request extending its keys over generated tokens) or reads its
/// tokens from something other than one `i64` slice.
///
/// Stops at the first page `token_at` cannot fill, and at a key back on the
/// root seed (see [`until_sentinel`]). A `page_size`
/// [`block_hash::matches_max`] rejects appends nothing.
pub fn extend_pages_with_media(
    keys: &mut Vec<PageKey>,
    parent: PageKey,
    pages: Range<usize>,
    page_size: usize,
    media: &[MediaHashSpan],
    mut token_at: impl FnMut(usize) -> Option<i64>,
) {
    if !block_hash::matches_max(page_size) {
        return;
    }
    let mut parent = parent;
    let mut page = Vec::with_capacity(page_size);
    for p in pages {
        let start = p * page_size;
        page.clear();
        for i in start..start + page_size {
            let Some(token) = token_at(i) else {
                return;
            };
            page.push(token);
        }
        let key = hash_page_with_media(&page, start, media, parent);
        if key.is_uncommitted() {
            return;
        }
        keys.push(key);
        parent = key;
    }
}

/// Takes a chain up to, but not including, the first key back on the root seed.
///
/// A chain landing on the seed stops encoding position, and every key derived
/// from it after that is ambiguous with a fresh chain's, so the tail would name
/// page 0 of any request.
///
/// Split out because no input can be made to hash to the sentinel on demand, so
/// the truncation is only testable on its own.
fn until_sentinel(hashes: impl Iterator<Item = u64>) -> Vec<PageKey> {
    hashes
        .map(PageKey::from)
        .take_while(|key| !key.is_uncommitted())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chain_is_cut_at_the_first_sentinel() {
        let keys = |hashes: &[u64]| until_sentinel(hashes.iter().copied());
        assert_eq!(keys(&[1, 2, 3]), vec![PageKey(1), PageKey(2), PageKey(3)]);
        // The sentinel and everything derived from it are dropped, not skipped:
        // page 4 here is the first page of a chain that restarted at the root.
        assert_eq!(keys(&[1, 2, 0, 4]), vec![PageKey(1), PageKey(2)]);
        assert_eq!(keys(&[0, 1]), Vec::new());
        assert_eq!(keys(&[]), Vec::new());
    }

    #[test]
    fn every_token_its_position_and_the_parent_matter() {
        let page = [10_i64, 20, 30, 40];
        let base = hash_page(&page, PageKey(7));
        // Changing any one token changes the key.
        for i in 0..page.len() {
            let mut other = page;
            other[i] += 1;
            assert_ne!(hash_page(&other, PageKey(7)), base, "token {i}");
        }
        // The same tokens in another order, or under another parent, do not
        // collide with it.
        assert_ne!(hash_page(&[20, 10, 30, 40], PageKey(7)), base);
        assert_ne!(hash_page(&page, PageKey(8)), base);
        // And the hash is a function of its inputs.
        assert_eq!(hash_page(&page, PageKey(7)), base);
    }

    #[test]
    fn a_long_chain_equals_the_pages_hashed_one_by_one() {
        let tokens: Vec<i64> = (0..12).collect();
        let whole = hash_pages(&tokens, 4, PageKey::UNCOMMITTED);
        let (head, tail) = tokens.split_at(8);
        let mut split = hash_pages(head, 4, PageKey::UNCOMMITTED);
        split.extend(hash_pages(tail, 4, *split.last().expect("two pages")));
        assert_eq!(whole, split, "chaining a parent equals hashing the whole");
    }

    #[test]
    fn an_empty_page_passes_the_parent_through() {
        assert_eq!(hash_page(&[], PageKey(42)), PageKey(42));
    }

    #[test]
    fn keys_stay_within_u64() {
        // dKV's block key truncates to u64; a wider key would silently alias.
        for i in 0..200_i64 {
            let key = hash_page(
                &[i, i + 1, i + 2, i + 3],
                PageKey(u128::from(i.unsigned_abs())),
            );
            assert!(u64::try_from(key.0).is_ok());
        }
    }

    #[test]
    fn media_hash_no_span_in_page_is_byte_identical() {
        // Or a multimodal request stops sharing its text prefix with a
        // text-only one.
        let tokens = [1_i64, 2, 3, 4];
        let media = [MediaHashSpan {
            start: 100,
            content_key: 7,
        }];
        assert_eq!(
            hash_page_with_media(&tokens, 0, &media, PageKey::UNCOMMITTED),
            hash_page(&tokens, PageKey::UNCOMMITTED),
        );
        assert_eq!(
            hash_page_with_media(&tokens, 0, &[], PageKey::UNCOMMITTED),
            hash_page(&tokens, PageKey::UNCOMMITTED),
        );
    }

    #[test]
    fn media_hash_offset_and_order_semantics() {
        // Slot is part of the identity; span iteration order is not.
        let tokens = [5_i64; 8];
        let span = |start, key| MediaHashSpan {
            start,
            content_key: key,
        };
        let h =
            |media: &[MediaHashSpan]| hash_page_with_media(&tokens, 0, media, PageKey::UNCOMMITTED);
        assert_ne!(h(&[span(1, 9)]), h(&[span(2, 9)]));
        assert_eq!(h(&[span(1, 9), span(4, 11)]), h(&[span(4, 11), span(1, 9)]));
    }

    #[test]
    fn a_cache_salt_isolates_the_whole_chain() {
        let tokens: Vec<i64> = (0..12).collect();
        let keys = |media: &[MediaHashSpan]| hash_pages_with_media(&tokens, 4, media);
        let plain = keys(&[]);
        let a = keys(&[MediaHashSpan::cache_salt(1)]);
        let b = keys(&[MediaHashSpan::cache_salt(2)]);
        assert_eq!(a.len(), plain.len());
        for page in 0..plain.len() {
            assert_ne!(a[page], plain[page], "page {page}");
            assert_ne!(a[page], b[page], "page {page}");
        }
        // The same salt shares every page.
        assert_eq!(a, keys(&[MediaHashSpan::cache_salt(1)]));
    }

    #[test]
    fn a_cache_salt_substitutes_no_token() {
        // Two prompts under one salt differ wherever their tokens do.
        let salt = [MediaHashSpan::cache_salt(7)];
        let page = |tokens: &[i64]| hash_page_with_media(tokens, 0, &salt, PageKey::UNCOMMITTED);
        assert_ne!(page(&[1, 2, 3, 4]), page(&[9, 2, 3, 4]));
        assert_ne!(page(&[1, 2, 3, 4]), page(&[1, 2, 3, 9]));
    }

    #[test]
    fn a_cache_salt_composes_with_media() {
        let tokens = [5_i64, 6, 7, 8];
        let image = MediaHashSpan {
            start: 2,
            content_key: 99,
        };
        let salt = MediaHashSpan::cache_salt(3);
        let page =
            |media: &[MediaHashSpan]| hash_page_with_media(&tokens, 0, media, PageKey::UNCOMMITTED);
        assert_eq!(page(&[image, salt]), page(&[salt, image]));
        assert_ne!(page(&[image, salt]), page(&[image]));
        assert_ne!(page(&[image, salt]), page(&[salt]));
    }

    #[test]
    fn a_cache_salt_seeds_only_the_first_page() {
        // Extending a chain from its last key matches hashing the whole
        // prompt, so the pool may resume a salted chain mid-way.
        let tokens: Vec<i64> = (0..12).collect();
        let salt = [MediaHashSpan::cache_salt(5)];
        let whole = hash_pages_with_media(&tokens, 4, &salt);
        let resumed = hash_page_with_media(&tokens[8..], 8, &salt, whole[1]);
        assert_eq!(resumed, whole[2]);
    }

    #[test]
    fn media_hash_substitutes_rather_than_appends() {
        // The router's scheme: baking the key into the token stream at the
        // item's slot gives the identical hash.
        let tokens = [5_i64, 6, 7, 8];
        let salted = hash_page_with_media(
            &tokens,
            0,
            &[MediaHashSpan {
                start: 2,
                content_key: 99,
            }],
            PageKey::UNCOMMITTED,
        );
        assert_eq!(salted, hash_page(&[5, 6, 99, 8], PageKey::UNCOMMITTED));
    }

    #[test]
    fn hash_pages_drops_the_trailing_partial_page() {
        let tokens: Vec<i64> = (0..10).collect();
        assert_eq!(hash_pages(&tokens, 4, PageKey::UNCOMMITTED).len(), 2);
    }

    #[test]
    fn hash_pages_agrees_with_the_per_page_primitive() {
        let tokens: Vec<i64> = (0..8).collect();
        let keys = hash_pages(&tokens, 4, PageKey::UNCOMMITTED);
        let first = hash_page(&tokens[..4], PageKey::UNCOMMITTED);
        assert_eq!(keys, vec![first, hash_page(&tokens[4..], first)]);
    }

    #[test]
    fn hash_pages_seeds_from_the_parent() {
        let tokens: Vec<i64> = (0..8).collect();
        assert_ne!(
            hash_pages(&tokens, 4, PageKey::UNCOMMITTED),
            hash_pages(&tokens, 4, PageKey(99)),
        );
    }

    #[test]
    fn hash_pages_with_media_matches_hash_pages_without_media() {
        let tokens: Vec<i64> = (0..40).collect();
        assert_eq!(
            hash_pages_with_media(&tokens, 8, &[]),
            hash_pages(&tokens, 8, PageKey::UNCOMMITTED),
        );
    }

    #[test]
    fn hash_pages_with_media_salts_the_item_page_and_every_page_after_it() {
        let tokens: Vec<i64> = (0..32).collect();
        let span = MediaHashSpan {
            start: 9,
            content_key: 77,
        };
        let plain = hash_pages_with_media(&tokens, 8, &[]);
        let salted = hash_pages_with_media(&tokens, 8, &[span]);
        assert_eq!(plain[0], salted[0]);
        assert_ne!(plain[1], salted[1]);
        assert_ne!(plain[2], salted[2]);
    }

    /// The boundary is [`block_hash::matches_max`], not "multiple of four":
    /// sizes up to 4 take aHash's small-input path and hash every token, so
    /// they identify their page and are allowed through. Only the sizes that
    /// actually drop a token yield nothing.
    #[test]
    fn hash_pages_refuses_only_a_page_size_that_drops_tokens() {
        let tokens: Vec<i64> = (0..24).collect();

        for page_size in [0, 5, 6, 7, 9, 10, 11] {
            assert!(
                hash_pages(&tokens, page_size, PageKey::UNCOMMITTED).is_empty(),
                "page size {page_size} drops tokens, so it must yield no keys",
            );
        }

        for page_size in [1, 2, 3, 4, 8, 12] {
            assert_eq!(
                hash_pages(&tokens, page_size, PageKey::UNCOMMITTED).len(),
                24 / page_size,
                "page size {page_size} hashes whole, so it must yield one key per page",
            );
        }
    }
}
