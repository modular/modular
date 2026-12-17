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
//! Parity with the router, against the one shared fixture.
//!
//! The point of hashing pages with aHash is that a mach engine and the
//! orchestrator's router produce the *same* key for the same prefix. Two
//! independent computations that happen to agree today would not catch the day
//! one of them moves, so both sides are checked against
//! `block-hash/testdata/blockhash_golden.json` — the vectors the router is
//! already pinned to, one of which came from MAX's own Mojo generator.

use core::num::NonZeroUsize;
use std::sync::LazyLock;

use serde::Deserialize;

use crate::{MediaHashSpan, PageKey, hash_page, hash_page_with_media, hash_pages};

const GOLDEN_JSON: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../block-hash/testdata/blockhash_golden.json"
));

#[derive(Deserialize)]
struct Golden {
    hasher_id: String,
    max_anchor: MaxAnchor,
    hash_blocks: Vec<BlocksCase>,
}

#[derive(Deserialize)]
struct MaxAnchor {
    expected_signed: i64,
}

#[derive(Deserialize)]
struct BlocksCase {
    name: String,
    tokens: Vec<i64>,
    block_size: usize,
    parent_hash: u64,
    expected: Vec<u64>,
}

static GOLDEN: LazyLock<Golden> =
    LazyLock::new(|| serde_json::from_str(GOLDEN_JSON).expect("golden fixture parses"));

fn keys(hashes: &[u64]) -> Vec<PageKey> {
    hashes.iter().copied().map(PageKey::from).collect()
}

#[test]
fn the_fixture_is_the_one_the_router_is_pinned_to() {
    assert_eq!(GOLDEN.hasher_id, block_hash::AHASH_ID);
}

/// The contract this scheme exists for: the engine's page chain is the
/// router's block chain, vector for vector.
///
/// Sizes [`block_hash::matches_max`] rejects are skipped rather than expected
/// to match: there the fixture pins a Go-identical value that is deliberately
/// not MAX-identical, and `hash_pages` yields nothing at all. The predicate is
/// production's, so the sizes it newly accepts (1 to 3, which hash whole) are
/// checked here too rather than skipped by a stricter local rule.
#[test]
fn the_engine_chain_reproduces_the_routers_chain() {
    let mut checked = 0;
    for case in &GOLDEN.hash_blocks {
        if !block_hash::matches_max(case.block_size) {
            continue;
        }
        assert_eq!(
            hash_pages(&case.tokens, case.block_size, case.parent_hash.into(),),
            keys(&case.expected),
            "hash_blocks case {}",
            case.name,
        );
        checked += 1;
    }
    assert!(
        checked >= 10,
        "expected the fixture to still carry the aligned cases",
    );
}

/// And the chain is tied to MAX itself, not only to the Go port: this is the
/// one fixture value MAX's Mojo generator produced.
#[test]
fn the_engine_chain_reproduces_the_max_generated_anchor() {
    let tokens: Vec<i64> = (0..128).collect();
    let chain = hash_pages(&tokens, 128, PageKey::UNCOMMITTED);
    assert_eq!(chain.len(), 1);
    let expected = GOLDEN.max_anchor.expected_signed.cast_unsigned();
    assert_eq!(chain[0], expected.into());
}

/// aHash serializes a token as little-endian `int32`, where the old BLAKE3
/// chain fed all 64 bits. Tokens differing only above bit 31 therefore now
/// share a page key — the router's behaviour reproduced, not an improvement on
/// it, and out of reach of any real vocabulary.
#[test]
fn the_engine_serializes_tokens_as_int32() {
    let low = [1_i64, 2, 3, 4];
    let high = [1_i64, 2, 3, 4 + (1 << 40)];
    assert_eq!(
        hash_page(&low, PageKey::UNCOMMITTED),
        hash_page(&high, PageKey::UNCOMMITTED),
    );
}

/// A span's absolute start becomes the right page-relative override slot.
///
/// That translation is what this pins, not parity: the expected value comes
/// from the same `block_hash` call `hash_page_with_media` makes. The router's
/// media parity is pinned on its side, where the chain a route keying media for
/// Mach hashes an image request into is held to `hash_page_with_media` over
/// the ids and items it sends (the orchestrator's `http/media_keys.rs`).
#[test]
fn media_spans_translate_to_page_relative_override_slots() {
    let tokens = [7_i64; 8];
    let span = MediaHashSpan {
        start: 5,
        content_key: 0x0BAD_F00D,
    };
    let page_size = NonZeroUsize::new(4).expect("non-zero");
    let overrides = [block_hash::TokenHashOverride::new(1, span.content_key)];

    // Page 1 (tokens 4..8) carries the span at in-page offset 1.
    let first = hash_page(&tokens[..4], PageKey::UNCOMMITTED);
    let got = hash_page_with_media(&tokens[4..], 4, &[span], first);

    let expected =
        block_hash::hash_blocks_with_overrides(&tokens[4..], page_size, first.as_u64(), &overrides)
            .next()
            .expect("one complete block");
    assert_eq!(got, expected.into());
    assert_ne!(got, hash_page(&tokens[4..], first));
}
