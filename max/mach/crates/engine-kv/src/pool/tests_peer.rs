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
//! Cross-DP-replica prefix copies: the lifecycle of a destination page (queued,
//! pinned, enqueued), the source read pin, and what a peer may see
//! and save. Admission with peer presence has its own tests below.
#![allow(clippy::too_many_lines)]

use page_hash::PageKey;

use super::{
    Admit, AdmitCtx, Engine, Op, PeerPage, check_invariants,
    request::Release,
    slab::PageState,
    spec::{LeafId, LittleId, ReqId},
    testing::{TestSpec, family_prompt},
    tier::TierBits,
};

const KV: LeafId = LeafId(0);
const PAD: LeafId = LeafId(1);
const PAGE: usize = 16;

pub(super) fn spec2() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .full("pad", 2)
        .max_seq_len(128)
}

fn toks(family: u64, pages: usize, extra: usize) -> Vec<u32> {
    family_prompt(family, usize::MAX / 2, 0, pages * PAGE + extra)
}

fn id(n: u64) -> ReqId {
    ReqId(n)
}

fn admit(e: &mut Engine, n: u64, t: &[u32], through: u32) {
    let adm = Admit {
        id: id(n),
        tokens: t,
        media: &[],
        through,
        presence: None,
        peer: None,
    };
    e.try_admit(&adm, AdmitCtx::default()).expect("admit");
}

/// `e` computes and finishes `t` (3 full pages published, lease dropped).
fn seed(e: &mut Engine, n: u64, t: &[u32]) {
    admit(e, n, t, 48);
    e.commit(id(n), t, 48);
    let lease = e.release(id(n), Release::Finish).expect("release");
    e.drop_lease(lease);
    let _ = e.take_ops();
}

/// Replica `a` admits `t` as a miss, then turns its first `pages` pages of
/// both leaves into peer copies from `b`'s resident pages and publishes them,
/// as an admission with peer presence does.
fn adopt(
    a: &mut Engine,
    b: &Engine,
    n: u64,
    t: &[u32],
    pages: u32,
) -> Vec<(LeafId, u32, LittleId)> {
    admit(a, n, t, 48);
    let keys: Vec<PageKey> = a.chain_keys(t, &[], pages);
    let src = b.resident_pages(&keys);
    let mut dsts = Vec::new();
    for leaf in [KV, PAD] {
        for p in 0..pages {
            let dst = a.request(id(n)).unwrap().slots[leaf.index()].pages[p as usize];
            let from = src[leaf.index()][p as usize].expect("the peer holds the page");
            a.queue_peer_copy(
                leaf,
                PeerPage {
                    replica: 1,
                    id: from,
                },
                dst,
                false,
            );
            dsts.push((leaf, p, dst));
        }
    }
    for (leaf, p, dst) in &dsts {
        assert!(a.publish_peer_page(ReqId(1), &keys, *leaf, *p, *dst));
    }
    dsts
}

fn pair() -> (Engine, Engine) {
    let ts = spec2();
    (ts.engine(30), ts.engine(30))
}

#[test]
fn a_pending_page_is_pinned_hidden_and_unevictable_until_its_fence_completes() {
    let (mut a, mut b) = pair();
    let t = toks(1, 3, 5);
    seed(&mut b, 1, &t);
    let dsts = adopt(&mut a, &b, 2, &t, 3);
    check_invariants(&a).expect("pending pages are consistent");
    let keys = a.chain_keys(&t, &[], 3);
    for (leaf, _, dst) in &dsts {
        let m = a.pool().meta(*leaf, *dst);
        assert!(m.tier.contains(TierBits::PEER_PENDING) && m.tier.contains(TierBits::FROM_PEER));
        assert_eq!(m.pins, 1);
        assert!(m.node.is_some(), "published at admission");
    }
    // Hidden from a third replica's probe, but a local hit sees it.
    assert!(
        a.resident_pages(&keys)
            .iter()
            .flatten()
            .all(Option::is_none)
    );
    assert_eq!(a.resident_prefix_pages_keyed(&keys, 64), Some(3));
    // The owner releasing does not unpin or unpublish.
    let lease = a.release(id(2), Release::Cancel).unwrap();
    a.drop_lease(lease);
    for (leaf, _, dst) in &dsts {
        assert_eq!(a.pool().meta(*leaf, *dst).state, PageState::Active);
        assert!(a.pool().meta(*leaf, *dst).node.is_some());
    }
    assert_eq!(a.reset_prefix_cache(), 0, "a pending page is not evictable");
    check_invariants(&a).unwrap();
    let ops = a.take_ops();
    assert_eq!(
        ops.iter()
            .filter(|o| matches!(o, Op::PeerCopy { .. }))
            .count(),
        6
    );
    // Enqueued is not executed: the pins hold until the fence completes.
    let pairs: Vec<_> = dsts.iter().map(|(l, _, d)| (*l, *d)).collect();
    assert_eq!(a.claim_peer_copies(&pairs).len(), pairs.len());
    assert_eq!(a.peer_copies_pending(), 6);
    assert!(
        a.resident_pages(&keys)
            .iter()
            .flatten()
            .all(Option::is_none)
    );
    assert_eq!(a.reset_prefix_cache(), 0);
    // The fence completed: the pins end, the pages turn cached, and a peer
    // may now copy from them.
    a.peer_copies_done(&pairs);
    assert_eq!(a.peer_copies_pending(), 0);
    // The request left while the copy was pending, so the pin's end is what
    // returns the deepest block to the eviction LRU.
    let deepest = dsts.iter().find(|(l, p, _)| *l == KV && *p == 2).unwrap().2;
    let node = a.pool().meta(KV, deepest).node.expect("published");
    assert!(a.chain.in_lru(node), "a settled copy rejoins the LRU");
    for (leaf, _, dst) in &dsts {
        assert_eq!(a.pool().meta(*leaf, *dst).state, PageState::Evictable);
        assert!(
            a.pool()
                .meta(*leaf, *dst)
                .tier
                .contains(TierBits::FROM_PEER)
        );
    }
    assert!(
        a.resident_pages(&keys)[KV.index()]
            .iter()
            .all(Option::is_some)
    );
    check_invariants(&a).unwrap();
}

#[test]
fn a_request_with_a_pending_page_cannot_be_exported() {
    let (mut a, mut b) = pair();
    let t = toks(5, 3, 5);
    seed(&mut b, 1, &t);
    let dsts = adopt(&mut a, &b, 2, &t, 3);
    assert!(
        a.pin_request(id(2)).is_none(),
        "the bytes are not there yet"
    );
    let pairs: Vec<_> = dsts.iter().map(|(l, _, d)| (*l, *d)).collect();
    let _ = a.take_ops();
    let _ = a.claim_peer_copies(&pairs);
    assert!(a.pin_request(id(2)).is_none(), "enqueued is not executed");
    a.peer_copies_done(&pairs);
    let lease = a.pin_request(id(2)).expect("the copies executed");
    a.drop_lease(lease);
    check_invariants(&a).unwrap();
}

#[test]
fn a_source_read_pin_keeps_the_page_until_released() {
    let (mut a, mut b) = pair();
    let t = toks(4, 3, 5);
    seed(&mut b, 1, &t);
    let keys = b.chain_keys(&t, &[], 3);
    let src = b.resident_pages(&keys)[KV.index()][0].unwrap();
    b.pin_peer_read(KV, src);
    b.pin_peer_read(KV, src);
    check_invariants(&b).unwrap();
    assert_eq!(b.pool().meta(KV, src).state, PageState::Active);
    assert_eq!(b.reset_prefix_cache(), 5, "all but the pinned page go");
    b.release_peer_read(KV, src);
    assert!(b.pool().meta(KV, src).tier.contains(TierBits::PEER_READ));
    assert_eq!(b.reset_prefix_cache(), 0, "one reader is left");
    b.release_peer_read(KV, src);
    assert_eq!(b.reset_prefix_cache(), 1);
    check_invariants(&b).unwrap();
    drop(a.take_ops());
}
