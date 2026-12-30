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
//! Window anchor spacing: `8 * max W` for every window leaf while
//! saves to a tier can be staged, the byte-priced local stride otherwise, and
//! what the local stride buys a hybrid pool under pressure. Also how running
//! windows share huge pages.

use std::num::NonZeroU32;

use super::{
    Engine, EngineConfig, Plan,
    evict::Bucket,
    geometry::{local_window_anchor_stride, tier_window_anchor_stride},
    request::Release,
    slab::PageState,
    spec::{Caching, LeafClass, LeafId, LeafKind},
    testing::{Sim, TestSpec, class_of, plan_with_huge},
    tests_engine::{prompt, r},
};

/// A logical plan with these leaves (kind, ratio) and page size, as the
/// registry golden records them.
fn plan_of(page: u32, leaves: &[(LeafKind, u32)]) -> Plan {
    let ratios: Vec<u32> = leaves.iter().map(|(_, r)| *r).collect();
    let mut p = plan_with_huge(&ratios, 64);
    p.page_size = page;
    for (i, (l, (kind, _))) in p.leaves.iter_mut().zip(leaves).enumerate() {
        l.class = class_of(*kind, u32::try_from(i).expect("leaf count"), 1);
    }
    p
}

fn stride(page: u32, leaves: &[(LeafKind, u32)]) -> u32 {
    local_window_anchor_stride(&plan_of(page, leaves))
}

const fn win(tokens: u32) -> LeafKind {
    LeafKind::Window { tokens }
}

#[test]
fn the_local_stride_prices_anchor_windows_against_the_full_leaves() {
    let full = LeafKind::Full;
    let rec = LeafKind::Recurrent;
    // MiMo-V2.6-Flash TP1-4: 8 * (1 page * 26 / 3) = 69.3, so 70 pages.
    assert_eq!(stride(128, &[(win(128), 3), (full, 26)]), 70);
    // TP8 halves the window page, so the full leaf's ratio halves.
    assert_eq!(stride(128, &[(win(128), 3), (full, 13)]), 35);
    // MiMo + DFlash: the 8-page draft window counts too, at one common stride.
    let dflash = |full_ratio| plan_of(128, &[(win(128), 15), (full, full_ratio), (win(1024), 234)]);
    assert_eq!(local_window_anchor_stride(&dflash(130)), 105);
    // At TP8 the price (53) is under the 8W floor of the 8-page draft window.
    assert_eq!(local_window_anchor_stride(&dflash(65)), 64);
    // Gemma 4: priced at 640 and 1,280 pages, capped at 16,384 tokens.
    assert_eq!(stride(128, &[(win(1024), 1), (full, 10)]), 128);
    assert_eq!(stride(128, &[(win(1024), 1), (full, 20)]), 128);
    // Qwen3.8 + DFlash2 (page 256): cheap draft window, the 8W floor.
    let qwen = plan_of(
        256,
        &[
            (full, 45),
            (win(2048), 144),
            (rec, 256),
            (rec, 10),
            (LeafKind::Scratch, 96),
        ],
    );
    assert_eq!(local_window_anchor_stride(&qwen), 64);
    // No full leaf to price against: the floor. No window leaf: no stride.
    assert_eq!(stride(128, &[(win(128), 3)]), 8);
    assert_eq!(stride(128, &[(full, 1)]), 0);
}

#[test]
fn the_tier_stride_is_8w_of_the_widest_window() {
    let full = LeafKind::Full;
    let tier = |page, leaves: &[(LeafKind, u32)]| tier_window_anchor_stride(&plan_of(page, leaves));
    // MiMo-V2.6-Flash + DFlash: the 8-page draft window sets it for the
    // 1-page target window too.
    assert_eq!(
        tier(128, &[(win(128), 15), (full, 130), (win(1024), 234)]),
        64
    );
    assert_eq!(tier(128, &[(win(128), 3), (full, 26)]), 8);
    assert_eq!(tier(128, &[(win(1024), 1), (full, 10)]), 64);
    assert_eq!(tier(256, &[(full, 45), (win(2048), 144)]), 64);
    assert_eq!(tier(128, &[(full, 1)]), 0);
    // A window outside the prefix cache never anchors, so it sets neither
    // stride.
    let mut p = plan_of(128, &[(win(128), 15), (full, 130), (win(1024), 234)]);
    p.leaves[2].class = LeafClass::Window {
        tokens: NonZeroU32::new(1024).expect("nonzero"),
        group_index: 2,
        caching: Caching::Replayed,
    };
    assert_eq!(tier_window_anchor_stride(&p), 8);
    assert_eq!(local_window_anchor_stride(&p), 70);
}

/// `full` 1 MiB and `w` 4 MiB pages, a one-page window: a window page costs
/// four full pages, so the local stride is `8 * 4 = 32` pages against the
/// tier's `8W = 8`.
fn hybrid() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .window("w", 16, 4)
        .max_seq_len(4096)
}

const W: LeafId = LeafId(1);

/// Prefill a 100-page prompt in 4-page chunks and decode one token, so every
/// window page below the prompt end has slid out; return the bucket of each
/// published window page below `pages`.
fn slid_out_buckets(s: &mut Sim, pages: u32) -> Vec<(u32, Bucket)> {
    let t = prompt(5, 100, 5);
    s.admit(r(1), &t, &[], 64).unwrap();
    s.prefill(r(1), 64).unwrap();
    s.decode(r(1), 1).unwrap();
    s.finish_saves(true);
    s.check().unwrap();
    let keys = s.eng.chain_keys(&t, &[], pages);
    let out = (0..pages)
        .map(|p| {
            let node = s.eng.chain().lookup(keys[p as usize]).expect("published");
            let id = s.eng.chain().node(node).local_page(W).expect("window page");
            let m = s.eng.pool().meta(W, id);
            assert_eq!(m.state, PageState::Evictable, "page {p} slid out");
            (p, m.bucket)
        })
        .collect();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    out
}

fn default_pages(buckets: &[(u32, Bucket)]) -> Vec<u32> {
    buckets
        .iter()
        .filter(|(_, b)| *b == Bucket::Default)
        .map(|(p, _)| *p)
        .collect()
}

#[test]
fn without_a_tier_slid_out_windows_anchor_at_the_local_stride() {
    let mut s = Sim::new(&hybrid(), 300);
    assert_eq!(local_window_anchor_stride(s.eng.plan()), 32);
    // Pages 0..99 slid out; the prompt-end window (page 99) is still held.
    let b = slid_out_buckets(&mut s, 99);
    assert_eq!(default_pages(&b), vec![31, 63, 95]);
}

#[test]
fn a_saving_tier_keeps_the_8w_anchors() {
    let mut s = Sim::new(&hybrid(), 300);
    s.attach_tier();
    let b = slid_out_buckets(&mut s, 99);
    let want: Vec<u32> = (0..99).filter(|p| p % 8 == 7).collect();
    assert_eq!(default_pages(&b), want);
}

#[test]
fn a_tier_that_cannot_save_anchors_at_the_local_stride() {
    // A faulted pipeline stage tier: attached, but nothing is saved.
    let mut s = Sim::new(&hybrid(), 300);
    s.attach_tier();
    s.eng.set_tier(true, false);
    let b = slid_out_buckets(&mut s, 99);
    assert_eq!(default_pages(&b), vec![31, 63, 95]);
}

/// A one-page window `w` and a two-page window `w2`.
fn two_windows() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .window("w", 16, 4)
        .window("w2", 32, 4)
        .max_seq_len(4096)
}

/// Prefill a 200-page prompt in 4-page chunks and decode one token; return,
/// per window leaf, the slid-out pages below 198 left in the `Default` bucket.
fn two_window_defaults(s: &mut Sim) -> [Vec<u32>; 2] {
    let t = prompt(9, 200, 5);
    s.admit(r(1), &t, &[], 64).unwrap();
    s.prefill(r(1), 64).unwrap();
    s.decode(r(1), 1).unwrap();
    let keys = s.eng.chain_keys(&t, &[], 198);
    let defaults = |leaf: LeafId| -> Vec<u32> {
        (0..198u32)
            .filter(|p| {
                let node = s.eng.chain().lookup(keys[*p as usize]).unwrap();
                let id = s.eng.chain().node(node).local_page(leaf).unwrap();
                s.eng.pool().meta(leaf, id).bucket == Bucket::Default
            })
            .collect()
    };
    [defaults(W), defaults(LeafId(2))]
}

/// Two window sizes anchor at the same depths without a tier, so their
/// anchors can serve one joint hit.
#[test]
fn window_leaves_of_different_sizes_share_the_local_stride() {
    let mut s = Sim::new(&two_windows(), 600);
    let stride = local_window_anchor_stride(s.eng.plan());
    // 8 * (1 * 4 + 2 * 4) / 1 = 96.
    assert_eq!(stride, 96);
    // Windows ending at 96 and 192: one page of `w`, two of `w2`.
    let [w, w2] = two_window_defaults(&mut s);
    assert_eq!(w, vec![95, 191]);
    assert_eq!(w2, vec![94, 95, 190, 191]);
}

/// With a saving tier, every window leaf anchors at one shared stride,
/// `8 * max W`.
#[test]
fn a_saving_tier_anchors_window_leaves_of_different_sizes_at_8_max_w() {
    let mut s = Sim::new(&two_windows(), 600);
    s.attach_tier();
    assert_eq!(tier_window_anchor_stride(s.eng.plan()), 16);
    let [w, w2] = two_window_defaults(&mut s);
    let ends: Vec<u32> = (16..198).step_by(16).collect();
    assert_eq!(w, ends.iter().map(|e| e - 1).collect::<Vec<_>>());
    assert_eq!(
        w2,
        ends.iter().flat_map(|e| [e - 2, e - 1]).collect::<Vec<_>>()
    );
}

/// The starvation the local stride removes: without a tier, the `Default`
/// anchor windows of other requests would crowd a conversation's history out
/// of a full pool. Each 64-page request leaves eight `8W` anchor windows (32
/// full pages' worth) but two at the local stride (8). After four other
/// requests, the conversation's next turn must still hit its whole history.
#[test]
fn local_anchors_leave_room_for_full_attention_history() {
    let mut s = Sim::new(&hybrid(), 96);
    let turn = prompt(1, 64, 5);
    let run = |s: &mut Sim, id: u64, t: &[u32]| {
        s.admit(r(id), t, &[], 64).unwrap();
        s.prefill(r(id), 64).unwrap();
        s.decode(r(id), 1).unwrap();
        s.release(r(id), Release::Finish);
        s.drop_all_leases();
        s.check().unwrap();
    };
    run(&mut s, 1, &turn);
    for i in 0..4u64 {
        run(&mut s, 10 + i, &prompt(100 + i, 64, 5));
    }
    let mut next = turn.clone();
    next.extend(prompt(2, 2, 0));
    let adm = s.admit(r(2), &next, &[], 64).unwrap();
    assert_eq!(adm.cached_tokens, 64 * 16, "the history survived");
}

/// The window leaf's huge pages that hold a page a request holds, and the
/// pages held.
fn live_window_spread(s: &Sim, leaf: LeafId) -> (u64, u64) {
    s.eng
        .pool()
        .huge
        .iter()
        .filter(|h| h.leaf == Some(leaf) && h.active > 0)
        .fold((0, 0), |(n, held), h| (n + 1, held + u64::from(h.active)))
}

/// Every running request slides its window a page at a time. Taking the leaf's
/// oldest unreferenced page each time would scatter their live pages over every
/// huge page the leaf ever grew to, so none could be evicted for a full leaf to
/// retype; filling one huge page at a time keeps them together.
#[test]
fn running_windows_fill_few_huge_pages() {
    // A two-page window (three reserved) twelve to a huge page, so it fills.
    let mut plan = plan_of(16, &[(LeafKind::Full, 8), (win(32), 12)]);
    plan.max_seq_len = 1024;
    plan.huge_pages = 32;
    let mut s = Sim::with_engine(Engine::new(plan, EngineConfig::default()));
    // Continuous batching: four rows, each a prompt of 8 to 20 pages and 1 to
    // 6 pages out, advanced a page a step; a finished row is replaced.
    let mut rows: Vec<(u64, u32)> = Vec::new();
    let mut next = 1u64;
    let mut widest = 0;
    for _ in 0..400 {
        while rows.len() < 4 {
            let pages = 8 + usize::try_from(next * 7 % 13).unwrap();
            s.admit(r(next), &prompt(next, pages, 5), &[], 16).unwrap();
            let steps = u32::try_from(pages).unwrap() + 1 + u32::try_from(next * 5 % 6).unwrap();
            rows.push((next, steps));
            next += 1;
        }
        for (id, left) in &mut rows {
            s.decode(r(*id), 16).unwrap();
            *left -= 1;
        }
        let (spread, held) = live_window_spread(&s, W);
        // One fill page per kind, plus the one a full fill page leaves and
        // the pinned one.
        assert!(
            spread <= held.div_ceil(12) + 3,
            "{held} live window pages over {spread} huge pages"
        );
        widest = widest.max(spread);
        for (id, _) in rows.iter().filter(|(_, left)| *left == 0) {
            s.release(r(*id), Release::Finish);
        }
        rows.retain(|(_, left)| *left > 0);
        s.drop_all_leases();
    }
    super::check_invariants(&s.eng).unwrap();
    assert!(widest > 0 && next > 40);
}

#[test]
fn skipped_window_writes_merge_into_sorted_disjoint_ranges() {
    let mut s = Sim::new(&hybrid(), 300);
    let t = prompt(5, 10, 5);
    s.admit(r(1), &t, &[], 64).unwrap();
    for range in [20..30, 0..5, 4..8, 30..31, 10..12, 9..13] {
        s.eng.skip_window_writes(r(1), range);
    }
    s.eng.skip_window_writes(r(1), 50..50);
    assert_eq!(s.eng.unwritten_window_tokens(r(1)), [0..8, 9..13, 20..31]);
}

/// A window page a forward left partly unwritten never serves a hit, even in
/// the prompt-end window a replayed window keeps, so a hit that needs it
/// stops below it.
#[test]
fn a_window_page_left_partly_unwritten_is_never_published() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .replayed_window();
    let mut s = Sim::new(&ts, 60);
    let w = LeafId(1);
    let t = prompt(62, 10, 4);
    s.admit(r(1), &t, &[], 16).unwrap();
    // A trimmed forward writes no window KV for token 140, on page 8.
    s.eng.skip_window_writes(r(1), 140..141);
    s.prefill(r(1), 16).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    // Of the prompt-end window, pages 8 and 9, only page 9 is cached.
    assert_eq!(s.eng.pool().evictable_pages(w).count(), 1);
    let adm = s.admit(r(2), &t, &[], 164).unwrap();
    assert_eq!((adm.cached_tokens, adm.replays_window), (128, false));
}

/// The buckets of the two window pages ending at page `end` of `tokens`.
fn window_buckets(s: &Sim, tokens: &[u32], end: u32) -> Vec<Bucket> {
    let keys = s.eng.chain_keys(tokens, &[], end);
    (end - 2..end)
        .map(|i| {
            let node = s.eng.chain().lookup(keys[i as usize]).expect("published");
            let id = s.eng.chain().node(node).local_page(W).expect("window page");
            s.eng.pool().meta(W, id).bucket
        })
        .collect()
}

/// One turn: admit, prefill, decode `out` pages, finish, drop the lease.
/// Returns the hit in pages.
fn turn(s: &mut Sim, id: u64, tokens: &[u32], out: u32) -> u32 {
    let hit = s.admit(r(id), tokens, &[], 16).unwrap().cached_tokens / 16;
    s.prefill(r(id), 16).unwrap();
    for _ in 0..out {
        s.decode(r(id), 16).unwrap();
    }
    s.release(r(id), Release::Finish);
    s.drop_all_leases();
    hit
}

/// A harness that re-renders each answer resumes every turn at the last
/// prompt end, then slides past it. Where window pages fill huge pages,
/// that window then goes `Demoted`: it serves only a resubmission of the
/// turn, and kept `Default` turn after turn it would crowd the full-attention
/// prefix out of the pool. A branch point's window, which every sibling
/// resumes from, stays `Default`. A pool that does not fill keeps the
/// prompt-end windows `Default`, unless it has recurrent state: there a
/// window serves a hit only beside the rung at its end, which the next
/// turn's prompt-end rung demotes.
#[test]
fn a_superseded_prompt_end_window_goes_demoted_where_windows_fill() {
    for (ratio, recurrent, fills) in [(12, false, true), (4, false, false), (4, true, false)] {
        let mut leaves = vec![(LeafKind::Full, 8), (win(32), ratio)];
        if recurrent {
            leaves.push((LeafKind::Recurrent, 8));
        }
        let mut plan = plan_of(16, &leaves);
        plan.max_seq_len = 1024;
        plan.huge_pages = 64;
        let mut s = Sim::with_engine(Engine::new(plan, EngineConfig::default()));
        // Hold the free pages beside the window's null page for good, so the
        // fills start on huge pages of their own.
        let held = (1..s.eng.pool().ratio(W))
            .map(|_| (W, s.eng.alloc_page(W).unwrap()))
            .collect();
        let _held = s.eng.new_lease(held);
        // Prompt ends at pages 8, 10 and 12; each turn hits the last one.
        let turn1 = prompt(1, 8, 5);
        let turn2 = [turn1.clone(), prompt(2, 2, 3)].concat();
        let turn3 = [turn2.clone(), prompt(3, 2, 3)].concat();
        assert_eq!(turn(&mut s, 1, &turn1, 2), 0);
        assert_eq!(turn(&mut s, 2, &turn2, 2), 8);
        assert_eq!(turn(&mut s, 3, &turn3, 2), 10);
        let superseded = if fills || recurrent {
            Bucket::Demoted
        } else {
            Bucket::Default
        };
        assert_eq!(
            window_buckets(&s, &turn3, 8),
            [superseded; 2],
            "ratio {ratio} recurrent {recurrent}"
        );
        assert_eq!(
            window_buckets(&s, &turn3, 10),
            [superseded; 2],
            "ratio {ratio} recurrent {recurrent}"
        );
        assert_eq!(
            window_buckets(&s, &turn3, 12),
            [Bucket::Default; 2],
            "ratio {ratio} recurrent {recurrent}"
        );

        // Conversations under one system prompt all resume at its end. Where
        // windows fill, the first one's slid-out pages there are soon reused,
        // so the second branches there and keeps that window; the third
        // slides past it and leaves it `Default`.
        let system = prompt(10, 6, 0);
        let conv = |k: u64| [system.clone(), prompt(10 + k, 3, 5)].concat();
        turn(&mut s, 11, &conv(1), 1);
        turn(&mut s, 12, &conv(2), 1);
        assert_eq!(
            turn(&mut s, 13, &conv(3), 1),
            6,
            "ratio {ratio} recurrent {recurrent}"
        );
        if fills {
            assert_eq!(window_buckets(&s, &system, 6), [Bucket::Default; 2]);
        }
        assert_eq!(
            turn(&mut s, 14, &conv(4), 1),
            6,
            "ratio {ratio} recurrent {recurrent}"
        );
        super::check_invariants(&s.eng).unwrap();
    }
}

/// Pressure on a replayed window leaf never evicts the shared full leaf's
/// pages from under a later prefix hit. Prompt-end windows age like any
/// cached page: pressure takes the oldest prefix first, and the newest
/// request's window still restores.
#[test]
fn replayed_window_pressure_keeps_the_newest_prompt_end_window() {
    let spec = TestSpec::new()
        .window("replayed", 32, 2)
        .replayed_window()
        .full("shared", 1)
        .max_seq_len(512);
    let mut s = Sim::new(&spec, 52);
    let first = vec![900; 193];
    for n in 1..=8 {
        let tokens = if n == 1 {
            first.clone()
        } else {
            vec![900 + u32::try_from(n).unwrap(); 193]
        };
        s.admit(r(n), &tokens, &[], 16).expect("admit");
        s.prefill(r(n), 16).expect("prefill");
        s.release(r(n), Release::Finish);
        s.drop_all_leases();
        s.check().expect("invariants");
    }
    let hit = s.admit(r(9), &[908; 193], &[], 193).expect("hit");
    assert_eq!(hit.cached_tokens, 192);
    assert!(!hit.replays_window);
    // Pages 10 to 12: the 32-token window below the 192-token hit, then the
    // token the request computes.
    assert!(s.eng.request(r(9)).unwrap().slots[0].held().count() <= 3);
}

/// A turn whose hit stops where its drafter starts reading computes its
/// prompt-end window from there and keeps it, so the next turn that resumes
/// at that prompt end restores the part it reads.
#[test]
fn a_turn_that_computes_its_window_keeps_its_prompt_end_window() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .replayed_window();
    let mut s = Sim::new(&ts, 60);
    let a = prompt(70, 8, 5);
    assert_eq!(turn(&mut s, 1, &a, 1), 0);
    // E shares A's first 6 pages and no window ends there, so its hit stops
    // at page 5, where its prompt end starts reading.
    let e = [a[..6 * 16].to_vec(), prompt(71, 1, 5)].concat();
    let adm = s.admit(r(2), &e, &[], 16).unwrap();
    assert_eq!((adm.cached_tokens, adm.replays_window), (80, false));
    s.prefill(r(2), 16).unwrap();
    s.decode(r(2), 16).unwrap();
    s.release(r(2), Release::Finish);
    s.drop_all_leases();
    // E's prompt ends on page 7, so its window is pages 5 to 7. A next turn
    // a page longer reads from page 6.
    let next = [e, prompt(72, 1, 0)].concat();
    let adm = s.admit(r(3), &next, &[], 16).unwrap();
    assert_eq!((adm.cached_tokens, adm.replays_window), (112, false));
    super::check_invariants(&s.eng).unwrap();
}
