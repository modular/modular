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
//! The image index's engine-level scenarios: allocating, claiming, readying
//! and releasing an image's pages, and what a request's release and preemption
//! do to a hold.

use super::{
    Engine, Release,
    images::ImageHold,
    request::Refusal,
    slab::PageState,
    spec::{LeafId, LeafKind, LittleId, ReqId},
    testing::{Sim, TestSpec},
    tests_engine::{prompt, r, run_and_finish},
};

const PAGE: usize = 16;

/// One full leaf and one embedding leaf of 4096-byte rows, four a page.
/// The full leaf's page is a whole huge page, so a short `max_seq_len`
/// keeps the boot checks small.
fn spec() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .embedding("img", 4096, 4)
        .max_seq_len(64)
}

fn embedding_of(e: &Engine) -> LeafId {
    e.plan()
        .leaves
        .iter()
        .find(|l| l.class.kind() == LeafKind::Embedding)
        .map(|l| l.id)
        .expect("an embedding leaf")
}

fn admit(s: &mut Sim, id: ReqId, family: u64) -> Result<(), Refusal> {
    s.admit(
        id,
        &prompt(family, 1, 0),
        &[],
        u32::try_from(PAGE).expect("page"),
    )
    .map(|_| ())
}

/// Fills the free slots beside the embedding leaf's null page with an image
/// `id` holds, so the next image types a huge page of its own.
fn fill_pinned(s: &mut Sim, id: ReqId) {
    let leaf = embedding_of(&s.eng);
    let free = s.eng.pool().ratio(leaf) - 1;
    s.eng.image_alloc(id, -1, 4 * free, free).expect("filler");
}

fn states(s: &Sim, leaf: LeafId, pages: &[LittleId]) -> Vec<PageState> {
    pages
        .iter()
        .map(|id| s.eng.pool().meta(leaf, *id).state)
        .collect()
}

#[test]
fn alloc_ready_release_caches_and_a_later_claim_reuses_the_pages() {
    let mut s = Sim::new(&spec(), 8);
    admit(&mut s, r(1), 1).expect("admit");
    let hold = s.eng.image_alloc(r(1), 7, 8, 2).expect("alloc");
    s.check().expect("invariants");
    s.eng.image_ready(7);
    s.check().expect("invariants");
    s.eng.image_release(r(1), 7);
    s.check().expect("invariants");
    let leaf = embedding_of(&s.eng);
    assert_eq!(states(&s, leaf, &hold.pages), [PageState::Evictable; 2]);
    // A second request claims the same pages: nothing new is allocated.
    let free = s.eng.usage().leaves[leaf.index()].pristine;
    admit(&mut s, r(2), 2).expect("admit");
    let claimed = s.eng.image_claim(r(2), 7, 8).expect("claim");
    s.check().expect("invariants");
    assert_eq!(claimed.pages, hold.pages);
    assert!(claimed.ready);
    assert_eq!(s.eng.usage().leaves[leaf.index()].pristine, free);
}

/// Retain drops the images the keep list does not name and leaves the named
/// one held: the dropped image's pages cache through their link, the kept
/// image's stay held by the request.
#[test]
fn retain_releases_the_images_the_keep_list_does_not_name() {
    let mut s = Sim::new(&spec(), 8);
    admit(&mut s, r(1), 1).expect("admit");
    let a = s.eng.image_alloc(r(1), 7, 8, 2).expect("alloc");
    let b = s.eng.image_alloc(r(1), 9, 8, 2).expect("alloc");
    s.eng.image_ready(7);
    s.eng.image_ready(9);
    s.eng.image_retain(r(1), &[9]);
    s.check().expect("invariants");
    let leaf = embedding_of(&s.eng);
    assert_eq!(states(&s, leaf, &a.pages), [PageState::Evictable; 2]);
    assert_eq!(states(&s, leaf, &b.pages), [PageState::Active; 2]);
    // The kept image is still the request's hold, its pages unchanged.
    let again = s.eng.image_claim(r(1), 9, 8).expect("claim");
    assert_eq!(again.pages, b.pages);
    assert!(again.ready);
    let kept = s.eng.images.get(9).expect("kept");
    assert_eq!(s.eng.images.entry(kept).holders, 1);
    s.check().expect("invariants");
}

#[test]
fn a_second_claim_by_the_same_request_returns_the_hold_and_takes_no_reference() {
    let mut s = Sim::new(&spec(), 8);
    admit(&mut s, r(1), 1).expect("admit");
    let hold = s.eng.image_alloc(r(1), 7, 8, 2).expect("alloc");
    // A chunked prefill asks again before the rows are written.
    let again = s.eng.image_claim(r(1), 7, 8).expect("claim");
    assert_eq!(again, hold);
    let leaf = embedding_of(&s.eng);
    for id in &hold.pages {
        assert_eq!(s.eng.pool().meta(leaf, *id).refcnt, 1);
    }
    assert_eq!(s.eng.images.entry(hold.idx).holders, 1);
    s.check().expect("invariants");
}

#[test]
fn two_holders_keep_the_pages_held_until_the_last_release() {
    let mut s = Sim::new(&spec(), 8);
    admit(&mut s, r(1), 1).expect("admit");
    admit(&mut s, r(2), 2).expect("admit");
    let hold = s.eng.image_alloc(r(1), 7, 8, 2).expect("alloc");
    s.eng.image_ready(7);
    let second = s.eng.image_claim(r(2), 7, 8).expect("claim");
    assert_eq!(second.pages, hold.pages);
    s.check().expect("invariants");
    let leaf = embedding_of(&s.eng);
    s.eng.image_release(r(1), 7);
    s.check().expect("invariants");
    assert_eq!(states(&s, leaf, &hold.pages), [PageState::Active; 2]);
    s.eng.image_release(r(2), 7);
    s.check().expect("invariants");
    assert_eq!(states(&s, leaf, &hold.pages), [PageState::Evictable; 2]);
}

#[test]
fn a_claim_of_other_rows_or_an_unknown_key_is_refused() {
    let mut s = Sim::new(&spec(), 8);
    admit(&mut s, r(1), 1).expect("admit");
    s.eng.image_alloc(r(1), 7, 8, 2).expect("alloc");
    assert_eq!(s.eng.image_claim(r(1), 7, 9), None);
    assert_eq!(s.eng.image_claim(r(1), 8, 8), None);
    s.check().expect("invariants");
}

/// A key indexed with other rows, as a hash collision or an ingest bypass
/// can name it, is neither claimed nor allocated: the scheduler's fallback
/// from a refused claim gets `None` and the image takes the host path.
#[test]
fn an_indexed_key_with_other_rows_is_not_allocated_again() {
    let mut s = Sim::new(&spec(), 8);
    admit(&mut s, r(1), 1).expect("admit");
    let held = s.eng.image_alloc(r(1), 7, 8, 2).expect("alloc");
    s.eng.image_ready(7);
    admit(&mut s, r(2), 2).expect("admit");
    let before = s.eng.usage();
    assert_eq!(s.eng.image_claim(r(2), 7, 12), None);
    assert_eq!(s.eng.image_alloc(r(2), 7, 12, 3), None);
    assert_eq!(s.eng.usage(), before, "nothing allocated");
    let entry = s.eng.images.get(7).expect("still indexed");
    assert_eq!(s.eng.images.entry(entry).pages, held.pages);
    s.check().expect("invariants");
}

#[test]
fn releasing_the_only_holder_of_a_pending_entry_unindexes_it_and_frees_its_pages() {
    let mut s = Sim::new(&spec(), 8);
    admit(&mut s, r(1), 1).expect("admit");
    let hold = s.eng.image_alloc(r(1), 7, 8, 2).expect("alloc");
    s.eng.image_release(r(1), 7);
    s.check().expect("invariants");
    assert_eq!(s.eng.images.get(7), None);
    let leaf = embedding_of(&s.eng);
    assert_eq!(states(&s, leaf, &hold.pages), [PageState::Pristine; 2]);
}

#[test]
fn release_and_preempt_unindex_a_pending_entry_and_free_its_pages_with_the_lease() {
    for how in [0, 1] {
        let mut s = Sim::new(&spec(), 8);
        admit(&mut s, r(1), 1).expect("admit");
        s.prefill(r(1), u32::try_from(PAGE).expect("page"))
            .expect("prefill");
        let hold = s.eng.image_alloc(r(1), 7, 8, 2).expect("alloc");
        if how == 0 {
            s.release(r(1), Release::Cancel);
        } else {
            s.preempt(r(1));
        }
        s.check().expect("invariants");
        assert_eq!(s.eng.images.get(7), None);
        let leaf = embedding_of(&s.eng);
        // The lease holds the pages until it drops.
        assert_eq!(states(&s, leaf, &hold.pages), [PageState::Active; 2]);
        s.drop_all_leases();
        s.check().expect("invariants");
        assert_eq!(states(&s, leaf, &hold.pages), [PageState::Pristine; 2]);
    }
}

#[test]
fn image_alloc_refuses_when_nothing_fits_and_leaves_the_pool_unchanged() {
    let mut s = Sim::new(&spec(), 6);
    admit(&mut s, r(1), 1).expect("admit");
    // One-page images, so the pinned page's free slots fill too.
    let mut key = 0;
    while s.eng.image_alloc(r(1), key, 4, 1).is_some() {
        key += 1;
        s.check().expect("invariants");
    }
    let before = s.eng.usage();
    assert_eq!(s.eng.image_alloc(r(1), key, 4, 1), None);
    assert_eq!(s.eng.usage(), before);
    s.check().expect("invariants");
}

/// A pool of six huge pages, one request seated and one ready, released
/// image of three pages cached in the embedding leaf's huge page.
fn released_image(key: i64, rows: u32) -> (Sim, ImageHold) {
    let mut s = Sim::new(&spec(), 6);
    admit(&mut s, r(1), 1).expect("admit");
    fill_pinned(&mut s, r(1));
    let hold = s.eng.image_alloc(r(1), key, rows, 3).expect("alloc");
    s.eng.image_ready(key);
    s.eng.image_release(r(1), key);
    s.check().expect("invariants");
    (s, hold)
}

#[test]
fn full_leaf_pressure_on_the_evictable_huge_page_evicts_the_whole_image() {
    let (mut s, hold) = released_image(7, 12);
    let leaf = embedding_of(&s.eng);
    // Seat requests until every pristine huge page is gone.
    for n in 2u64..=5 {
        admit(&mut s, r(n), n).expect("admit");
        s.check().expect("invariants");
    }
    // The next full-leaf page comes out of the image's evictable huge page.
    admit(&mut s, r(6), 6).expect("admit");
    s.check().expect("invariants");
    assert_eq!(s.eng.images.get(7), None);
    assert_eq!(states(&s, leaf, &hold.pages), [PageState::Pristine; 3]);
    assert_eq!(s.eng.stats().images_evicted, 1);
}

/// Seats requests until every pristine huge page is gone, then admits one
/// more, which must evict either the cached KV block of request 2 or the
/// evictable image huge page. Returns whether the KV block survived.
fn kv_block_survives_pressure(s: &mut Sim) -> bool {
    for n in 3u64..=5 {
        admit(s, r(n), n).expect("admit");
        s.check().expect("invariants");
    }
    // A hit leaves a token to compute, so probe past the block's page.
    let tokens = prompt(2, 1, 3);
    assert!(
        s.eng.hit_pages(&tokens, &[]) > 0,
        "request 2's block is cached"
    );
    admit(s, r(6), 6).expect("admit");
    s.check().expect("invariants");
    s.eng.hit_pages(&tokens, &[]) > 0
}

/// Images older than every cached KV block go first under KV pressure,
/// though the blocks path never sees image pages.
#[test]
fn kv_pressure_evicts_an_image_older_than_the_cached_blocks() {
    let (mut s, hold) = released_image(7, 12);
    run_and_finish(&mut s, r(2), &prompt(2, 1, 0), 16);
    assert!(
        kv_block_survives_pressure(&mut s),
        "the newer KV block stays"
    );
    assert_eq!(s.eng.images.get(7), None);
    let leaf = embedding_of(&s.eng);
    assert_eq!(states(&s, leaf, &hold.pages), [PageState::Pristine; 3]);
    assert_eq!(s.eng.stats().images_evicted, 1);
}

/// A cached KV block older than the images goes first, and the images stay.
#[test]
fn kv_pressure_evicts_a_block_older_than_the_cached_images() {
    let mut s = Sim::new(&spec(), 6);
    run_and_finish(&mut s, r(2), &prompt(2, 1, 0), 16);
    admit(&mut s, r(1), 1).expect("admit");
    fill_pinned(&mut s, r(1));
    s.eng.image_alloc(r(1), 7, 12, 3).expect("alloc");
    s.eng.image_ready(7);
    s.eng.image_release(r(1), 7);
    s.check().expect("invariants");
    assert!(
        !kv_block_survives_pressure(&mut s),
        "the older KV block goes"
    );
    assert!(s.eng.images.get(7).is_some(), "the newer image stays");
    assert_eq!(s.eng.stats().images_evicted, 0);
}

#[test]
fn retyping_the_image_huge_page_drops_the_image_and_caches_nothing_of_it() {
    let (mut s, hold) = released_image(7, 12);
    let leaf = embedding_of(&s.eng);
    let h = s.eng.pool().locate(leaf, hold.pages[0]).0;
    s.eng.retype_huge(h, LeafId(0));
    s.check().expect("invariants");
    assert_eq!(s.eng.images.get(7), None);
    assert_eq!(states(&s, leaf, &hold.pages), [PageState::Pristine; 3]);
    assert_eq!(s.eng.stats().images_evicted, 1);
}

/// A prefix-cache reset drops cached KV and leaves a cached image claimable,
/// as the host vision cache survives the same reset.
#[test]
fn a_prefix_cache_reset_keeps_cached_images() {
    let (mut s, hold) = released_image(7, 12);
    run_and_finish(&mut s, r(2), &prompt(2, 2, 0), 32);
    assert!(!s.eng.chain().is_empty());
    assert_eq!(s.reset(), 2, "the finished request's two KV pages");
    s.check().expect("invariants");
    assert!(s.eng.chain().is_empty());
    let leaf = embedding_of(&s.eng);
    assert_eq!(states(&s, leaf, &hold.pages), [PageState::Evictable; 3]);
    assert_eq!(s.eng.stats().images_evicted, 0);
    admit(&mut s, r(3), 3).expect("admit");
    let claimed = s.eng.image_claim(r(3), 7, 12).expect("claim");
    assert_eq!(claimed.pages, hold.pages);
    assert!(claimed.ready);
    s.check().expect("invariants");
}

#[test]
fn a_held_image_survives_the_same_pressure() {
    let (mut s, hold) = released_image(7, 12);
    let leaf = embedding_of(&s.eng);
    // A second request claims the image, so its huge page is active.
    admit(&mut s, r(2), 2).expect("admit");
    let claimed = s.eng.image_claim(r(2), 7, 12).expect("claim");
    assert_eq!(claimed.pages, hold.pages);
    s.check().expect("invariants");
    for n in 3u64..=5 {
        admit(&mut s, r(n), n).expect("admit");
        s.check().expect("invariants");
    }
    // Nothing is left to take, and a held image is never a source.
    assert!(matches!(admit(&mut s, r(6), 6), Err(Refusal::NoRoom)));
    s.check().expect("invariants");
    assert_eq!(s.eng.images.get(7), Some(claimed.idx));
    assert_eq!(states(&s, leaf, &hold.pages), [PageState::Active; 3]);
    assert_eq!(s.eng.stats().images_evicted, 0);
}
