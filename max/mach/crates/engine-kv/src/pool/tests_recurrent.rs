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
//! Recurrent checkpoints: zero on fresh, restore from a
//! rung, publish on a boundary with the successor copy, the stamp/retire
//! machine under simulated overlap, skipped rungs, speculative rows
//! and the derived rung period.
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use super::{
    evict::Bucket,
    geometry::{local_window_anchor_stride, tier_window_anchor_stride},
    ops::{CopyDir, Op},
    recurrent::RungKind,
    request::Release,
    slab::PageState,
    spec::{InForwardCheckpoint, LeafId, ReqId},
    testing::{Sim, Tag, TestSpec, family_prompt},
    tests_engine::{PAGE, prompt, r, run_and_finish},
};

const KV: LeafId = LeafId(0);
const CONV: LeafId = LeafId(1);
const STATE: LeafId = LeafId(2);

/// kv 1 MiB, coupled conv 1 MiB + state 2 MiB: `H` = 2 MiB, ratios 2, 2, 1 and
/// a derived rung period `R = ceil(3 / 1) = 3` pages.
fn hybrid() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
}

fn rung_bucket(s: &Sim, t: &[u32], depth: usize) -> Option<Bucket> {
    let keys = s.eng.chain_keys(t, &[], depth as u32);
    let n = s.eng.chain().lookup(keys[depth - 1])?;
    let id = s.eng.chain().node(n).local_page(STATE)?;
    Some(s.eng.pool().meta(STATE, id).bucket)
}

/// Prefill `id` in forwards of `chunk` tokens, each ended where
/// [`Engine::chunk_hint`](super::Engine::chunk_hint) says, as the scheduler
/// does, then retire and finish it.
fn hinted_run(s: &mut Sim, id: ReqId, tokens: &[u32], chunk: u32) {
    s.admit(id, tokens, &[], chunk).unwrap();
    loop {
        let (stamped, prompt_len) = (s.reqs[&id].stamped, s.reqs[&id].prompt_len as u32);
        if stamped >= prompt_len {
            break;
        }
        let end = s.eng.chunk_hint(id, (stamped + chunk).min(prompt_len));
        s.forward_to(id, end).unwrap();
        s.retire_all(id);
    }
    s.release(id, Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
}

fn rung_at(s: &Sim, t: &[u32], depth: usize) -> bool {
    let keys = s.eng.chain_keys(t, &[], depth as u32);
    s.eng
        .chain()
        .lookup(keys[depth - 1])
        .is_some_and(|n| s.eng.chain().node(n).local_page(STATE).is_some())
}

#[test]
fn the_rung_period_is_derived_from_bytes() {
    let s = Sim::new(&hybrid(), 40);
    assert_eq!(s.eng.plan().rung_period_pages, 3);
    let ratios: Vec<u32> = s.eng.plan().leaves.iter().map(|l| l.ratio).collect();
    assert_eq!(ratios, vec![2, 2, 1]);
}

#[test]
fn window_recurrent_pool_publishes_rungs_after_older_hash_entries_disappear() {
    let ts = TestSpec::new()
        .window("window", 32, 1)
        .recurrent_pair("conv", 1, "state", 2);
    let mut s = Sim::new(&ts, 40);
    let t = prompt(71, 8, 5);
    prefill_in_chunks(&mut s, r(1), &t, 32);
    let first = s.eng.chain_keys(&t, &[], 1)[0];
    let node = s.eng.chain().lookup(first).unwrap();
    let old_window = s.eng.chain().node(node).local_page(KV).unwrap();
    assert_eq!(
        s.eng.pool().meta(KV, old_window).state,
        PageState::Evictable
    );
    s.eng.evict_cached(KV, old_window);
    assert!(s.eng.chain().lookup(first).is_none());
    s.decode(r(1), 27).unwrap();
    let mut next = s.reqs[&r(1)].tokens.clone();
    assert_eq!(next.len(), 10 * PAGE);
    assert!(
        rung_at(&s, &next, 10),
        "missing early windows cannot block a new rung"
    );
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    next.push(u32::MAX - 1);
    let admitted = s.admit(r(2), &next, &[], next.len() as u32).unwrap();
    assert_eq!(admitted.cached_tokens, 10 * PAGE as u32);
    s.check().unwrap();
}

/// Under a saving tier the window anchor stride and the rung ladder are one
/// checkpoint period ([`Engine::checkpoint_period`]): a ladder rung lands at
/// the window anchor depths, `8 * max W`, not at the tierless local stride.
#[test]
fn a_saving_tier_places_rungs_on_the_window_anchor_stride() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .window("window", 16, 4)
        .recurrent_pair("conv", 1, "state", 2)
        .max_seq_len(512);
    let mut s = Sim::new(&ts, 40);
    // The one-page window sets a tier stride of 8 pages, while the byte-priced
    // local stride is wider: a rung on the wrong stride would land elsewhere.
    assert_eq!(tier_window_anchor_stride(s.eng.plan()), 8);
    assert_ne!(local_window_anchor_stride(s.eng.plan()), 8);
    s.attach_tier();
    assert_eq!(s.eng.checkpoint_period(), 8);
    let t = prompt(2, 20, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    // Page 6 is a checkpoint at neither stride, so no rung lands there.
    s.forward_to(r(1), 6 * PAGE as u32).unwrap();
    s.retire_all(r(1));
    assert!(!rung_at(&s, &t, 6));
    // Pages 8 and 16 are the tier's window anchor depths: rungs land there.
    s.forward_to(r(1), 8 * PAGE as u32).unwrap();
    s.retire_all(r(1));
    assert!(rung_at(&s, &t, 8));
    s.forward_to(r(1), 16 * PAGE as u32).unwrap();
    s.retire_all(r(1));
    assert!(rung_at(&s, &t, 16));
}

#[test]
fn fresh_request_zeroes_its_live_pages_before_the_first_forward() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(1, 4, 5);
    // Dirty the recorder so a missing zero would show.
    s.admit(r(1), &t, &[], 32).unwrap();
    let rec = &s.eng.request(r(1)).unwrap().rec[0];
    assert_eq!(s.mem.tag(CONV, rec.live[0]), Tag::Empty);
    assert_eq!(s.mem.tag(STATE, rec.live[1]), Tag::Empty);
    s.check().unwrap();
}

/// Prefill the whole of `t` as request `id` in forwards of `chunk` tokens;
/// returns where each forward ended.
fn prefill_in_chunks(s: &mut Sim, id: ReqId, t: &[u32], chunk: u32) -> Vec<u32> {
    s.admit(id, t, &[], chunk).unwrap();
    let mut ends = Vec::new();
    loop {
        let st = &s.reqs[&id];
        if st.stamped as usize >= st.prompt_len {
            break;
        }
        let want = (st.stamped + chunk).min(st.prompt_len as u32);
        let end = s.forward_to(id, want).unwrap();
        s.retire_all(id);
        ends.push(end);
    }
    ends
}

/// A rung publishes only where a forward ends: a ladder boundary a forward
/// steps over publishes nothing, one a forward lands on does, and so does
/// the prompt end.
#[test]
fn rungs_publish_only_where_a_forward_ends() {
    let mut s = Sim::new(&hybrid(), 40);
    // 133 tokens, prompt end at page 8, ladder rungs due at 3 and 6, R = 3.
    let t = prompt(2, 8, 5);
    let ends = prefill_in_chunks(&mut s, r(1), &t, 32);
    assert_eq!(ends, vec![32, 64, 96, 128, 133]);
    s.check().unwrap();
    assert!(rung_at(&s, &t, 6) && rung_at(&s, &t, 8));
    assert!(!rung_at(&s, &t, 2) && !rung_at(&s, &t, 3) && !rung_at(&s, &t, 4));
    assert_eq!(s.eng.stats().rungs_published, 2);
}

/// The prefill chunk is cut only at the last page boundary of a prompt that
/// does not end on one: never at a ladder boundary, never a page-aligned
/// prompt, never a chunk that stops short of the boundary, and never past a
/// rung the request already has.
#[test]
fn chunk_hint_cuts_only_at_an_unaligned_prompt_end() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(2, 8, 5); // 133 tokens: the last page boundary is 128
    s.admit(r(1), &t, &[], 32).unwrap();
    assert_eq!(s.eng.chunk_hint(r(1), 133), 128);
    assert_eq!(
        s.eng.chunk_hint(r(1), 100),
        100,
        "no ladder cut at 48 or 96"
    );
    assert_eq!(s.eng.chunk_hint(r(1), 128), 128);
    assert_eq!(s.forward_to(r(1), 128).unwrap(), 128);
    s.retire_all(r(1));
    assert!(rung_at(&s, &t, 8), "the prompt-end rung");
    assert_eq!(s.eng.chunk_hint(r(1), 133), 133, "the tail runs whole");
    assert_eq!(s.forward_to(r(1), 133).unwrap(), 133);
    s.retire_all(r(1));
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    // A page-aligned prompt is never cut.
    let aligned = prompt(9, 2, 0);
    s.admit(r(2), &aligned, &[], 32).unwrap();
    assert_eq!(s.eng.chunk_hint(r(2), 32), 32);
    // A resubmission restored at the prompt-end rung runs its tail whole.
    let adm = s.admit(r(3), &t, &[], 133).unwrap();
    assert_eq!(adm.cached_tokens, 128);
    assert_eq!(s.eng.chunk_hint(r(3), 133), 133);
    s.check().unwrap();
}

/// A prompt ending exactly on a page boundary publishes a rung at its full
/// depth: the next turn of the conversation (the prompt plus the reply plus a
/// new message) hits every page of it, not one page short.
#[test]
fn a_page_aligned_prompt_publishes_a_rung_its_next_turn_hits_in_full() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(9, 2, 0);
    assert_eq!(t.len(), 2 * PAGE);
    s.admit(r(1), &t, &[], t.len() as u32).unwrap();
    s.prefill(r(1), t.len() as u32).unwrap();
    // A few decoded tokens: the release's terminal rung (at the retired depth)
    // no longer sits on the prompt's boundary.
    for _ in 0..4 {
        s.decode(r(1), 1).unwrap();
    }
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
    assert!(rung_at(&s, &t, 2), "a rung at the whole aligned prompt");
    let mut next = t.clone();
    next.extend(prompt(10, 0, 20));
    let adm = s.admit(r(2), &next, &[], next.len() as u32).unwrap();
    assert_eq!(
        adm.cached_tokens,
        2 * PAGE as u32,
        "the next turn hits both pages of the aligned prompt"
    );
    s.check().unwrap();
    assert_eq!(
        s.eng.stats().rungs_restored_by_kind[RungKind::AlignedPrompt.index()],
        1,
        "the restore counts as an aligned-prompt rung"
    );
}

#[test]
fn an_identical_resubmission_lands_exactly_on_the_prompt_end_rung() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(3, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
    let adm = s.admit(r(2), &t, &[], 133).unwrap();
    assert_eq!(
        adm.cached_tokens,
        8 * PAGE as u32,
        "exactly the rung at the deepest boundary below prompt_len"
    );
    // The rung was copied into the live pages before the first forward.
    let rec = &s.eng.request(r(2)).unwrap().rec[0];
    let keys = s.eng.chain_keys(&t, &[], 8);
    assert_eq!(
        s.mem.tag(STATE, rec.live[1]),
        Tag::State {
            tokens: 128,
            key: keys[7]
        }
    );
    // The restore source stays held until the first retire.
    let src = rec.restore_from.clone().unwrap();
    assert_eq!(s.eng.pool().meta(STATE, src[1]).state, PageState::Active);
    s.forward(r(2), 133).unwrap();
    s.retire_all(r(2));
    assert_eq!(s.eng.pool().meta(STATE, src[1]).state, PageState::Evictable);
    s.check().unwrap();
    assert_eq!(s.eng.stats().rungs_restored, 1);
    let mut want = [0; RungKind::ALL.len()];
    want[RungKind::PromptEnd.index()] = 1;
    assert_eq!(
        s.eng.stats().rungs_restored_by_kind,
        want,
        "the restore counts as a prompt-end rung"
    );
}

#[test]
fn a_prefix_hit_without_a_rung_at_the_hit_depth_falls_back_to_the_deepest_rung() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(4, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    // Remove the prompt-end rung: the deepest remaining one (page 6) is the hit.
    let keys = s.eng.chain_keys(&t, &[], 8);
    let n7 = s.eng.chain().lookup(keys[7]).unwrap();
    let id = s.eng.chain().node(n7).local_page(STATE).unwrap();
    s.eng.evict_cached(STATE, id);
    // Coupled pages go together: the conv rung at the same node is gone too.
    assert!(s.eng.chain().node(n7).local_page(CONV).is_none());
    s.check().unwrap();
    assert_eq!(s.eng.hit_pages(&t, &[]), 6);
}

#[test]
fn successor_copy_is_ordered_between_the_forwards_and_the_rung_publishes_at_retire() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(5, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.forward(r(1), 32).unwrap(); // k0: ends at page 2
    s.forward(r(1), 64).unwrap(); // k1: clamps to page 3 (a rung boundary), pending {A}
    let a = s.eng.request(r(1)).unwrap().rec[0].live.clone();
    let _ = s.eng.take_ops();
    s.forward(r(1), 80).unwrap(); // k2: stamped before k1 retires -> redirect + Copy(A -> B)
    let rec = &s.eng.request(r(1)).unwrap().rec[0];
    assert_ne!(rec.live, a, "live moved to the successor");
    assert!(rec.successor.is_none());
    assert_eq!(rec.pending.len(), 1);
    assert!(rec.pending[0].redirected && !rec.pending[0].published);
    // Nothing is published until k1 retires.
    assert!(!rung_at(&s, &t, 3));
    // A still holds the state as of page 3 (k2 wrote B).
    let keys = s.eng.chain_keys(&t, &[], 3);
    assert_eq!(
        s.mem.tag(STATE, a[1]),
        Tag::State {
            tokens: 48,
            key: keys[2]
        }
    );
    s.retire(r(1)); // k0
    assert!(!rung_at(&s, &t, 3));
    s.retire(r(1)); // k1: the rung publishes
    assert!(rung_at(&s, &t, 3));
    assert!(s.eng.request(r(1)).unwrap().rec[0].pending.is_empty());
    s.retire(r(1)); // k2
    s.check().unwrap();
}

#[test]
fn the_redirect_emits_exactly_one_copy_out_of_live_per_leaf() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(6, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.forward(r(1), 32).unwrap();
    s.forward(r(1), 64).unwrap();
    // Capture the ops of the next stamp without replaying them.
    let id = r(1);
    let st = s.reqs[&id].clone();
    s.eng.grow(id, 80, st.stamped).unwrap();
    s.eng.stamp(&super::recurrent::Stamp {
        id,
        forward: 99,
        start_tokens: 64,
        end_tokens: 80,
        phase: super::recurrent::Phase::Prefill,
        speculative: false,
    });
    let ops = s.eng.take_ops();
    let copies: Vec<_> = ops
        .iter()
        .filter(|o| {
            matches!(
                o,
                Op::Copy {
                    dir: CopyDir::OutOfLive,
                    ..
                }
            )
        })
        .collect();
    assert_eq!(copies.len(), 2, "conv and state: {ops:?}");
}

#[test]
fn a_failed_successor_allocation_skips_the_rung_and_preempts_nothing() {
    let ts = hybrid().max_seq_len(112);
    let mut s = Sim::new(&ts, 10);
    let t = prompt(8, 5, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.forward(r(1), 32).unwrap();
    s.retire(r(1));
    // A neighbour takes every page the pool has left.
    s.admit(r(2), &prompt(9, 1, 1), &[], 17).unwrap();
    let mut hog = Vec::new();
    while let Ok(id) = s.eng.alloc_page(KV) {
        hog.push((KV, id));
    }
    for leaf in [CONV, STATE] {
        while let Ok(id) = s.eng.alloc_page(leaf) {
            hog.push((leaf, id));
        }
    }
    let lease = s.eng.new_lease(hog);
    s.leases.push(lease);
    // The next chunk would land the rung at page 3; the successor cannot be taken.
    let seated = s.eng.seated();
    s.eng.grow(r(1), 48, 32).ok();
    let out = s.eng.stamp(&super::recurrent::Stamp {
        id: r(1),
        forward: 5,
        start_tokens: 32,
        end_tokens: 48,
        phase: super::recurrent::Phase::Prefill,
        speculative: false,
    });
    assert!(out.rung_skipped && !out.rung_scheduled, "{out:?}");
    assert_eq!(s.eng.seated(), seated, "nothing was preempted");
    assert!(s.eng.request(r(1)).unwrap().rec[0].pending.is_empty());
    s.check().unwrap();
}

#[test]
fn speculative_rows_publish_only_prefill_rungs_and_no_terminal_rung() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(10, 4, 3); // 67 tokens: prompt end at page 4
    s.admit(r(1), &t, &[], 32).unwrap();
    // The prefill stamps are non-speculative, as the scheduler stamps the
    // rows of a context step: the prompt-end rung is a prefill rung.
    s.prefill(r(1), 32).unwrap();
    assert!(rung_at(&s, &t, 4), "the prompt-end rung is a prefill rung");
    // From here the row speculates: decode up to a page boundary (80 tokens
    // = page 5, and 96 = page 6 which is also an R boundary): a
    // non-speculative row would publish at 6; a spec row must not.
    s.reqs.get_mut(&r(1)).unwrap().spec = true;
    s.decode(r(1), 13).unwrap(); // 67 + 13 = 80
    s.decode(r(1), 16).unwrap(); // 96
    let all: Vec<u32> = s.reqs[&r(1)].tokens.clone();
    assert!(
        !rung_at(&s, &all, 6),
        "no decode-time rung under speculation"
    );
    // No terminal rung at release either: the retired depth of a speculating
    // row is its stamped query width, not the depth its recurrence consumed,
    // and checkpointing decode-produced positions is out of the
    // prefix-caching V1 scope.
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    assert!(!rung_at(&s, &all, 6), "no terminal rung under speculation");
    assert_eq!(rung_bucket(&s, &all, 4), Some(Bucket::Default));
    s.check().unwrap();
    // A resubmission of the whole stream still hits the prompt-end rung the
    // prefill published.
    let mut next = all[..96].to_vec();
    next.extend(prompt(101, 0, 4));
    let adm = s.admit(r(2), &next, &[], 100).unwrap();
    assert_eq!(adm.cached_tokens, 4 * PAGE as u32);
    s.check().unwrap();
}

/// A row that leaves speculation for a step, such as a context step's decode
/// row or a widened decode row, is stamped non-speculatively with
/// `Phase::Decode`. Such a forward consumed exactly its query, so the boundary
/// it retires on is a real depth: its rung publishes at the stamp and the
/// terminal rung at release is allowed again, because the last stamp did not
/// speculate. Only a speculative stamp's decode-produced positions are
/// suppressed.
#[test]
fn a_context_step_decode_row_keeps_its_exact_rungs_under_spec() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(10, 4, 3); // 67 tokens: prompt end at page 4
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    // The row speculates: verify stamps walk to 80 (page 5) and publish
    // nothing there.
    s.reqs.get_mut(&r(1)).unwrap().spec = true;
    s.decode(r(1), 13).unwrap();
    let walked: Vec<u32> = s.reqs[&r(1)].tokens.clone();
    assert!(
        !rung_at(&s, &walked, 5),
        "a speculative stamp's decode positions publish nothing"
    );
    // The boot's context plan takes the row back for one step: the same
    // request, a plain decode forward to 96 — page 6, on the ladder — and
    // the boundary is a depth the state actually sat at.
    s.reqs.get_mut(&r(1)).unwrap().spec = false;
    s.decode(r(1), 16).unwrap(); // 96
    let all: Vec<u32> = s.reqs[&r(1)].tokens.clone();
    assert!(
        rung_at(&s, &all, 6),
        "an exact decode forward's boundary is a checkpoint"
    );
    // The terminal rung is allowed again too: the last stamp did not
    // speculate, so the retired depth is publishable at release.
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    assert!(
        rung_at(&s, &all, 6),
        "a context row's terminal rung survives release"
    );
    // A resubmission covering the decode-produced boundary hits it: the rung
    // is exact, so the hit is sound.
    let mut next = all[..96].to_vec();
    next.extend(prompt(102, 0, 4));
    let adm = s.admit(r(2), &next, &[], 100).unwrap();
    assert_eq!(adm.cached_tokens, 6 * PAGE as u32);
    s.check().unwrap();
}

/// A speculative prefill stamp's end is the chunk plus the batch's k MAGIC
/// drafts, which the recurrence never consumes, so the stamped end is not a
/// depth the state sat at. A speculative stamp schedules no rung there —
/// never a successor page, a redirect or a pending rung the pairing
/// invariant would only drop at retire — while the same chunks stamped
/// non-speculatively keep their rungs.
#[test]
fn a_speculative_prefill_stamp_schedules_no_rung_off_its_draft_widened_end() {
    // Rungs alone: the stamps below bypass the simulated device, which a
    // tail's partial page would need to have written.
    let mut s = Sim::without_tails(&hybrid(), 40);
    let t = prompt(10, 5, 9); // 89 tokens: prompt end at page 5, ladder R = 3
    s.admit(r(1), &t, &[], 32).unwrap();
    // The cut chunks run as context steps: rungs land at the ladder (3) and
    // the prompt end (5).
    s.forward_to(r(1), 48).unwrap();
    s.retire_all(r(1));
    s.forward_to(r(1), 80).unwrap();
    s.retire_all(r(1));
    assert!(rung_at(&s, &t, 3) && rung_at(&s, &t, 5));
    // The final 9-token chunk rides a mixed verify batch: cache 80, chunk 9,
    // k = 7 MAGIC drafts after it. The stamped end is 96, page 6, a ladder
    // boundary where no rung may be scheduled.
    let out = s.eng.stamp(&super::recurrent::Stamp {
        id: r(1),
        forward: 7,
        start_tokens: 80,
        end_tokens: 96,
        phase: super::recurrent::Phase::Prefill,
        speculative: true,
    });
    assert!(
        !out.rung_scheduled && !out.rung_skipped,
        "a speculative stamp schedules no rung: {out:?}"
    );
    assert!(s.eng.request(r(1)).unwrap().rec[0].successor.is_none());
    s.eng.grow(r(1), 96, 89).unwrap();
    s.sync();
    let toks = s.reqs[&r(1)].tokens.clone();
    s.eng.retire(r(1), 7, &toks, 89);
    s.sync();
    // Page 6's key needs a 96-token stream; the rung must be absent from it.
    let mut long = t.clone();
    long.extend(super::testing::gen_tokens(9, 7));
    assert!(!rung_at(&s, &long, 6), "no rung at the draft-widened end");
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    assert!(!rung_at(&s, &long, 6), "no terminal rung under speculation");
    // The prompt-end rung the context steps published still serves a hit.
    let mut next = t.clone();
    next.push(u32::MAX - 1);
    let adm = s.admit(r(2), &next, &[], 89).unwrap();
    assert_eq!(adm.cached_tokens, 5 * PAGE as u32);
    s.check().unwrap();
}

#[test]
fn non_speculative_decode_publishes_ladder_rungs() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(11, 4, 3);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.decode(r(1), 13).unwrap(); // 80
    s.decode(r(1), 16).unwrap(); // 96: page 6 is on the ladder (R = 3)
    s.decode(r(1), 1).unwrap(); // the next stamp redirects off the retired rung
    let all = s.reqs[&r(1)].tokens.clone();
    assert!(rung_at(&s, &all, 6));
    s.check().unwrap();
}

#[test]
fn preempt_at_a_boundary_publishes_a_terminal_rung_the_resume_hits() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(12, 4, 3);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.decode(r(1), 29).unwrap(); // 67 + 29 = 96 tokens: a boundary
    let (_, tokens) = s.preempt(r(1)).unwrap();
    s.drop_all_leases();
    s.check().unwrap();
    assert_eq!(tokens.len(), 96);
    let mut longer = tokens.clone();
    longer.extend(prompt(99, 0, 4));
    let adm = s.admit(r(1), &longer, &[], 100).unwrap();
    assert_eq!(
        adm.cached_tokens, 96,
        "resumes from the terminal rung, not the prompt"
    );
}

#[test]
fn the_prompt_end_rung_demotes_shallower_non_anchor_rungs() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(13, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    let keys = s.eng.chain_keys(&t, &[], 8);
    let bucket = |depth: usize| {
        let n = s.eng.chain().lookup(keys[depth - 1]).unwrap();
        let id = s.eng.chain().node(n).local_page(STATE).unwrap();
        s.eng.pool().meta(STATE, id).bucket
    };
    assert_eq!(bucket(3), Bucket::Demoted);
    assert_eq!(bucket(6), Bucket::Demoted);
    assert_eq!(bucket(8), Bucket::Default);
}

/// A non-speculative decode step that fills a page publishes a rung there,
/// and a deeper one demotes the request's shallower rungs in
/// generated tokens, never its prompt-end rung.
#[test]
fn a_decode_step_that_fills_a_page_publishes_a_rung() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(16, 8, 5); // 133 tokens, prompt-end rung at page 8
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    // 44 decode steps: the sequence reaches 177, past pages 9, 10 and 11.
    for _ in 0..44 {
        s.decode(r(1), 1).unwrap();
    }
    let tokens = s.reqs[&r(1)].tokens.clone();
    s.check().unwrap();
    let keys = s.eng.chain_keys(&tokens, &[], 11);
    let bucket = |depth: usize| {
        let n = s.eng.chain().lookup(keys[depth - 1]).expect("node");
        let id = s.eng.chain().node(n).local_page(STATE).expect("a rung");
        s.eng.pool().meta(STATE, id).bucket
    };
    assert_eq!(bucket(11), Bucket::Default, "the deepest decode rung");
    assert_eq!(bucket(10), Bucket::Demoted);
    assert_eq!(bucket(9), Bucket::Demoted, "page 9 holds generated tokens");
    assert_eq!(bucket(8), Bucket::Default, "the prompt-end rung stays");
    let kind = |depth: usize| {
        let n = s.eng.chain().lookup(keys[depth - 1]).expect("node");
        let id = s.eng.chain().node(n).local_page(STATE).expect("a rung");
        s.eng.pool().meta(STATE, id).rung_kind
    };
    assert_eq!(kind(8), Some(RungKind::PromptEnd));
    assert_eq!(
        kind(9),
        Some(RungKind::Decode),
        "the first page holding generated tokens"
    );
    assert_eq!(kind(11), Some(RungKind::Decode));
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
    // The next turn extends the prompt and the reply: it resumes at page 11.
    let mut next = tokens[..176].to_vec();
    next.extend(prompt(17, 0, 20));
    let adm = s.admit(r(2), &next, &[], next.len() as u32).unwrap();
    assert_eq!(adm.cached_tokens, 11 * PAGE as u32);
    s.check().unwrap();
    let mut want = [0; RungKind::ALL.len()];
    want[RungKind::Decode.index()] = 1;
    assert_eq!(
        s.eng.stats().rungs_restored_by_kind,
        want,
        "the next turn resumes from a decode rung"
    );
}

#[test]
fn no_prefix_caching_means_no_successor_and_no_rungs() {
    let ts = hybrid().prefix_caching(false);
    let mut s = Sim::new(&ts, 40);
    let t = prompt(15, 4, 3);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    assert_eq!(s.eng.stats().rungs_published, 0);
    assert!(s.eng.request(r(1)).unwrap().rec[0].successor.is_none());
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    assert!(s.eng.chain().is_empty());
    s.check().unwrap();
}

/// Shared by the in-flight preempt tests: `A` publishes the KV pages of a
/// 4-page prefix and a rung at depth 3 (`R = 3`); `B` shares those 4 pages and
/// resumes from the depth-3 rung. Its next forward ends at 64 tokens, page
/// boundary 4, which is not a due rung (due: 3, 6, ... and the prompt end 5).
fn in_flight_setup() -> (Sim, Vec<u32>) {
    use super::testing::family_prompt;
    let mut s = Sim::new(&hybrid(), 40);
    let a = family_prompt(21, 64, 1, 85);
    s.admit(r(1), &a, &[], 85).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    let b = family_prompt(21, 64, 2, 85);
    let adm = s.admit(r(2), &b, &[], 85).unwrap();
    assert_eq!(adm.cached_tokens, 48, "B resumes from A's depth-3 rung");
    assert!(!rung_at(&s, &b, 4), "no rung at depth 4 yet");
    (s, b)
}

#[test]
fn preempting_with_a_forward_in_flight_publishes_no_terminal_rung() {
    let (mut s, b) = in_flight_setup();
    assert_eq!(s.forward(r(2), 64).unwrap(), 64);
    assert_eq!(s.in_flight(r(2)), 1);
    // Overlap: the scheduler preempts before the forward retires.
    s.preempt(r(2)).unwrap();
    s.drop_all_leases();
    s.check().unwrap();
    assert!(
        !rung_at(&s, &b, 4),
        "a forward still in flight never contributes to a terminal rung"
    );
}

#[test]
fn a_retired_forward_on_a_boundary_still_publishes_its_terminal_rung() {
    let (mut s, b) = in_flight_setup();
    s.forward(r(2), 64).unwrap();
    s.retire_all(r(2));
    s.preempt(r(2)).unwrap();
    s.drop_all_leases();
    s.check().unwrap();
    assert!(rung_at(&s, &b, 4), "the retired depth is publishable");
}

#[test]
fn a_speculative_row_in_flight_publishes_no_terminal_rung_either() {
    let (mut s, b) = in_flight_setup();
    s.reqs.get_mut(&r(2)).unwrap().spec = true;
    s.forward(r(2), 64).unwrap();
    s.preempt(r(2)).unwrap();
    s.drop_all_leases();
    s.check().unwrap();
    assert!(!rung_at(&s, &b, 4));
}

/// The preemption path (`Engine::preempt` publishes the terminal rung of the
/// retired depth) is the second half of the speculative-terminal suppression:
/// a speculating request whose forward retired exactly on a page boundary
/// still publishes nothing there, and its resubmission resumes from the
/// prefill rung below it, never from the decode-produced boundary.
#[test]
fn a_speculative_row_retired_on_a_boundary_publishes_no_terminal_rung_on_preempt() {
    let (mut s, b) = in_flight_setup();
    s.reqs.get_mut(&r(2)).unwrap().spec = true;
    s.forward(r(2), 64).unwrap();
    s.retire_all(r(2));
    s.preempt(r(2)).unwrap();
    s.drop_all_leases();
    s.check().unwrap();
    assert!(
        !rung_at(&s, &b, 4),
        "a retired spec row's decode-produced boundary is not a checkpoint"
    );
    // The resubmission of the 64 tokens B computed resumes from A's depth-3
    // rung, the prefill boundary below the retired depth.
    let mut longer = b[..64].to_vec();
    longer.extend(prompt(99, 0, 4));
    let adm = s.admit(r(3), &longer, &[], 100).unwrap();
    assert_eq!(
        adm.cached_tokens, 48,
        "the resume hits the prefill rung at 3"
    );
    s.check().unwrap();
}

/// A finished hybrid request's lease holds unpublished pages (the partial
/// last page, the live recurrent state); its release still demotes the
/// decoded pages below the branch's deepest rung, which no hit can end on.
#[test]
fn a_released_lease_with_unpublished_pages_demotes_the_tail_below_its_last_rung() {
    let mut s = Sim::without_tails(&hybrid(), 40);
    let t = prompt(73, 5, 7);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.decode(r(1), 40).unwrap();
    let all = s.reqs[&r(1)].tokens.clone();
    assert_eq!(all.len(), 7 * PAGE + 15);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    assert!(rung_at(&s, &all, 5) && !rung_at(&s, &all, 6) && !rung_at(&s, &all, 7));
    let keys = s.eng.chain_keys(&all, &[], 7);
    let bucket = |s: &Sim, depth: usize| {
        let n = s.eng.chain().lookup(keys[depth - 1]).unwrap();
        let id = s.eng.chain().node(n).local_page(KV).unwrap();
        s.eng.pool().meta(KV, id).bucket
    };
    assert_eq!(
        bucket(&s, 5),
        Bucket::Default,
        "the rung's entry serves hits"
    );
    for depth in [6, 7] {
        assert_eq!(bucket(&s, depth), Bucket::Dead, "depth {depth} has no rung");
    }
    s.check().unwrap();
}

/// The release walk re-stamps the cached pages sharing a node with a released
/// page right after it, so a multi-page node (a rung beside its KV page) takes
/// a contiguous block of stamps, and shallower nodes are newer than deeper ones.
#[test]
fn release_stamps_follow_depth_with_a_node_of_several_pages_contiguous() {
    let mut s = Sim::new(&hybrid(), 40);
    let t = prompt(73, 5, 7);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.decode(r(1), 40).unwrap();
    let all = s.reqs[&r(1)].tokens.clone();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    let keys = s.eng.chain_keys(&all, &[], 7);
    let mut by_depth: Vec<Vec<u64>> = Vec::new();
    for key in keys.iter().take(7) {
        let n = s.eng.chain().lookup(*key).unwrap();
        let stamps: Vec<u64> = [KV, CONV, STATE]
            .into_iter()
            .filter_map(|l| s.eng.chain().node(n).local_page(l).map(|id| (l, id)))
            .filter(|(l, id)| s.eng.pool().meta(*l, *id).state == PageState::Evictable)
            .map(|(l, id)| s.eng.pool().meta(l, id).stamp)
            .collect();
        by_depth.push(stamps);
    }
    assert!(
        by_depth.iter().any(|v| v.len() > 1),
        "a node holds several cached pages: {by_depth:?}"
    );
    for (d, v) in by_depth.iter().enumerate() {
        let (lo, hi) = (v.iter().min().unwrap(), v.iter().max().unwrap());
        assert_eq!(
            hi - lo + 1,
            v.len() as u64,
            "depth {} is contiguous: {v:?}",
            d + 1
        );
        if let Some(deeper) = by_depth.get(d + 1) {
            assert!(
                deeper.iter().max().unwrap() < lo,
                "shallower is newer: {by_depth:?}"
            );
        }
    }
    s.check().unwrap();
}

/// A recurrent page under full pressure comes from its own lists or an evictable
/// huge page, never by evicting whole prefix blocks of other leaves.
#[test]
fn a_starved_recurrent_page_does_not_pop_prefix_blocks() {
    let mut s = Sim::new(&hybrid(), 40);
    for i in 0..3 {
        run_and_finish(&mut s, r(i + 1), &prompt(200 + i, 3, 7), 16);
    }
    while s.eng.pool.pristine_count() > 0 {
        s.eng.pool.alloc_pristine(KV).unwrap();
    }
    let before = s.eng.stats().clone();
    s.eng.alloc_page(STATE).unwrap();
    let after = s.eng.stats();
    assert_eq!(after.block_allocs, before.block_allocs);
    assert_eq!(after.block_fallbacks, before.block_fallbacks);
}

const TAIL: LeafId = LeafId(3);

/// GLM-5.3-Flash's shape: a third coupled leaf (the indexer's k-pool tail
/// ring) beside conv and state. `R = ceil(4 / 1) = 4` pages.
fn hybrid_with_tail() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .recurrent_group(&[("conv", 1), ("state", 2), ("tail", 1)])
}

#[test]
fn a_third_coupled_leaf_is_zeroed_published_and_restored_with_the_others() {
    let mut s = Sim::new(&hybrid_with_tail(), 60);
    let t = prompt(3, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    let live = s.eng.request(r(1)).unwrap().rec[0].live.clone();
    assert_eq!(live.len(), 3);
    for (leaf, id) in [CONV, STATE, TAIL].into_iter().zip(&live) {
        assert_eq!(s.mem.tag(leaf, *id), Tag::Empty);
    }
    s.prefill(r(1), 32).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    // `check` asserts every published page, the tail's included, holds the
    // state its node's depth promises.
    s.check().unwrap();

    let adm = s.admit(r(2), &t, &[], 133).unwrap();
    assert_eq!(adm.cached_tokens, 8 * PAGE as u32);
    let rec = &s.eng.request(r(2)).unwrap().rec[0];
    let keys = s.eng.chain_keys(&t, &[], 8);
    let restored = Tag::State {
        tokens: 128,
        key: keys[7],
    };
    for (leaf, id) in [CONV, STATE, TAIL].into_iter().zip(&rec.live) {
        assert_eq!(s.mem.tag(leaf, *id), restored, "{leaf:?}");
    }
    s.forward(r(2), 133).unwrap();
    s.retire_all(r(2));
    s.check().unwrap();
    assert_eq!(s.eng.stats().rungs_restored, 1);
}

#[test]
fn the_redirect_copies_out_of_every_coupled_leaf() {
    let mut s = Sim::new(&hybrid_with_tail(), 60);
    let t = prompt(6, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.forward(r(1), 32).unwrap();
    s.forward(r(1), 64).unwrap(); // lands the rung boundary (page 4)
    let id = r(1);
    let st = s.reqs[&id].clone();
    s.eng.grow(id, 80, st.stamped).unwrap();
    s.eng.stamp(&super::recurrent::Stamp {
        id,
        forward: 99,
        start_tokens: 64,
        end_tokens: 80,
        phase: super::recurrent::Phase::Prefill,
        speculative: false,
    });
    let leaves: Vec<LeafId> = s
        .eng
        .take_ops()
        .iter()
        .filter_map(|o| match o {
            Op::Copy {
                dir: CopyDir::OutOfLive,
                leaf,
                ..
            } => Some(*leaf),
            _ => None,
        })
        .collect();
    assert_eq!(leaves, vec![CONV, STATE, TAIL]);
}

#[test]
fn evicting_the_tail_rung_takes_its_coupled_pages_and_the_hit_falls_back() {
    let mut s = Sim::new(&hybrid_with_tail(), 60);
    let t = prompt(4, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    let keys = s.eng.chain_keys(&t, &[], 8);
    let n7 = s.eng.chain().lookup(keys[7]).unwrap();
    let id = s.eng.chain().node(n7).local_page(TAIL).unwrap();
    s.eng.evict_cached(TAIL, id);
    let node = s.eng.chain().node(n7);
    assert!(node.local_page(CONV).is_none() && node.local_page(STATE).is_none());
    s.check().unwrap();
    assert_eq!(s.eng.hit_pages(&t, &[]), 4);
}

/// A fork short of a rung period past the last shared rung still gets a
/// branch-point rung, so the next sibling resumes at the fork, not one rung
/// period back.
#[test]
fn a_fork_inside_a_rung_period_gets_a_branch_point_rung() {
    let mut s = Sim::new(&hybrid(), 60);
    // R = 3: the ladder rungs are at 3, 6 and 9. The siblings share 7 pages,
    // one past the rung at 6.
    let (shared, total) = (7 * PAGE, 11 * PAGE + 5);
    run_and_finish(
        &mut s,
        r(1),
        &family_prompt(4, shared, 1, total),
        PAGE as u32,
    );
    run_and_finish(
        &mut s,
        r(2),
        &family_prompt(4, shared, 2, total),
        PAGE as u32,
    );
    let next = family_prompt(4, shared, 3, total);
    assert!(
        rung_at(&s, &next, 7),
        "the second sibling checkpointed the fork"
    );
    let adm = s.admit(r(3), &next, &[], PAGE as u32).unwrap();
    assert_eq!(
        adm.cached_tokens,
        7 * PAGE as u32,
        "the hit reaches the fork"
    );
    s.check().unwrap();
}

/// The ladder prune keeps the rung of an entry with more than one child: a
/// shared system prompt's branch-point rung is what every other user resumes
/// from, and none of a later request's rungs serves them.
#[test]
fn the_ladder_prune_keeps_a_branch_points_rung() {
    let mut s = Sim::new(&hybrid(), 60);
    let (shared, total) = (6 * PAGE, 10 * PAGE + 5);
    // The first request prefills whole: its only rung is at its prompt end.
    hinted_run(&mut s, r(1), &family_prompt(6, shared, 1, total), 1024);
    // The second leaves the first at page 6 and checkpoints it there.
    hinted_run(&mut s, r(2), &family_prompt(6, shared, 2, total), 1024);
    let third = family_prompt(6, shared, 3, total);
    assert_eq!(rung_bucket(&s, &third, 6), Some(Bucket::Default));
    // The third resumes there; its own prompt-end prune passes the branch.
    hinted_run(&mut s, r(3), &third, 1024);
    assert_eq!(
        rung_bucket(&s, &third, 6),
        Some(Bucket::Default),
        "the branch point keeps its value"
    );
}

/// A finished request that decoded past its prompt supersedes its own
/// prompt-end rung: it goes `Demoted`, still a hit for an identical
/// resubmission, while the deepest decode rung the next turn resumes from
/// stays `Default`.
#[test]
fn a_decoded_turn_demotes_its_prompt_end_rung() {
    let mut s = Sim::new(&hybrid(), 60);
    // 101 tokens: the prompt-end rung is at page 6; 60 decoded tokens put
    // the deepest decode rung at page 10.
    let t = prompt(64, 6, 5);
    s.admit(r(1), &t, &[], 1024).unwrap();
    for want in [96, 101] {
        let end = s.eng.chunk_hint(r(1), want);
        s.forward_to(r(1), end).unwrap();
        s.retire_all(r(1));
    }
    // A decode forward ending on page 10's boundary lands a rung there.
    s.decode(r(1), 59).unwrap();
    s.decode(r(1), 1).unwrap();
    let tokens = s.reqs[&r(1)].tokens.clone();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    assert_eq!(rung_bucket(&s, &tokens, 6), Some(Bucket::Demoted));
    assert_eq!(rung_bucket(&s, &tokens, 10), Some(Bucket::Default));
    s.check().unwrap();
    let admitted = s.admit(r(2), &t, &[], 1024).unwrap();
    assert_eq!(admitted.cached_tokens, 6 * PAGE as u32);
    s.check().unwrap();
}

/// A rung the ladder prune demoted while its entry had one child, before a
/// second branch reached it, gets its value back once the entry branches.
#[test]
fn a_rung_demoted_before_its_entry_branched_gets_its_value_back() {
    let mut s = Sim::new(&hybrid(), 60);
    let (shared, total) = (6 * PAGE, 10 * PAGE + 5);
    // Forwards of 3 pages land ladder rungs at 3, 6 and 9; the prompt-end
    // prune demotes them while the chain is still a line.
    hinted_run(
        &mut s,
        r(1),
        &family_prompt(7, shared, 1, total),
        3 * PAGE as u32,
    );
    let second = family_prompt(7, shared, 2, total);
    assert_eq!(rung_bucket(&s, &second, 6), Some(Bucket::Demoted));
    // The second request resumes at 6, and the entry gains a second child.
    hinted_run(&mut s, r(2), &second, 3 * PAGE as u32);
    assert_eq!(
        rung_bucket(&s, &second, 6),
        Some(Bucket::Default),
        "the branch point's rung is valued again"
    );
    assert_eq!(
        rung_bucket(&s, &second, 3),
        Some(Bucket::Demoted),
        "the line below it stays pruned"
    );
}

/// Evicting a rung counts it once, not once per coupled leaf.
#[test]
fn an_evicted_rung_counts_once() {
    let mut s = Sim::new(&hybrid(), 60);
    let t = prompt(8, 6, 5);
    run_and_finish(&mut s, r(1), &t, PAGE as u32);
    let keys = s.eng.chain_keys(&t, &[], 6);
    let n = s.eng.chain().lookup(keys[5]).expect("the prompt-end entry");
    let id = s
        .eng
        .chain()
        .node(n)
        .local_page(STATE)
        .expect("a rung at 6");
    let before = s.eng.stats().rungs_evicted;
    s.eng.evict_cached(STATE, id);
    assert_eq!(s.eng.stats().rungs_evicted, before + 1);
    assert!(
        s.eng.chain().node(n).local_page(CONV).is_none(),
        "the conv page went with it"
    );
    super::check_invariants(&s.eng).unwrap();
}

/// LFM3's shape: a conv-only pool is one uncoupled recurrent leaf, and it is
/// zeroed, published and restored on its own.
#[test]
fn a_lone_conv_leaf_is_zeroed_published_and_restored() {
    let ts = TestSpec::new().full("kv", 1).recurrent("conv", 1);
    let mut s = Sim::new(&ts, 40);
    let t = prompt(8, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    let live = s.eng.request(r(1)).unwrap().rec[0].live.clone();
    assert_eq!(live.len(), 1);
    assert_eq!(s.mem.tag(CONV, live[0]), Tag::Empty);
    s.prefill(r(1), 32).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();

    let adm = s.admit(r(2), &t, &[], 133).unwrap();
    assert_eq!(adm.cached_tokens, 8 * PAGE as u32);
    let rec = &s.eng.request(r(2)).unwrap().rec[0];
    let keys = s.eng.chain_keys(&t, &[], 8);
    assert_eq!(
        s.mem.tag(CONV, rec.live[0]),
        Tag::State {
            tokens: 128,
            key: keys[7]
        }
    );
    s.forward(r(2), 133).unwrap();
    s.retire_all(r(2));
    s.check().unwrap();
    assert_eq!(s.eng.stats().rungs_restored, 1);
}

/// Inkling's shape: eight coupled conv rings, four over 7 global layers and
/// four over 35 local layers, each with its own page bytes. `R = ceil(16 /
/// 4) = 4` pages.
fn inkling_rings() -> TestSpec {
    TestSpec::new().full("kv", 4).recurrent_group_layered(&[
        ("conv/global/k", 1, 7),
        ("conv/global/v", 1, 7),
        ("conv/global/attn_out", 2, 7),
        ("conv/global/mlp_out", 2, 7),
        ("conv/local/k", 1, 35),
        ("conv/local/v", 1, 35),
        ("conv/local/attn_out", 4, 35),
        ("conv/local/mlp_out", 4, 35),
    ])
}

const RINGS: [LeafId; 8] = [
    LeafId(1),
    LeafId(2),
    LeafId(3),
    LeafId(4),
    LeafId(5),
    LeafId(6),
    LeafId(7),
    LeafId(8),
];

#[test]
fn eight_coupled_rings_of_two_layer_counts_checkpoint_and_restore_together() {
    let mut s = Sim::new(&inkling_rings(), 60);
    assert_eq!(s.eng.plan().rung_period_pages, 4);
    let t = prompt(5, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    let live = s.eng.request(r(1)).unwrap().rec[0].live.clone();
    assert_eq!(
        live.len(),
        RINGS.len(),
        "one coupled group holds every ring"
    );
    for (leaf, id) in RINGS.into_iter().zip(&live) {
        assert_eq!(s.mem.tag(leaf, *id), Tag::Empty, "{leaf:?} is zeroed");
    }
    // Each ring's row table is staged with its own layer count.
    let m = s.eng.step_metadata(0, &[(r(1), 0)], 1);
    assert_eq!(m.rows.len(), RINGS.len());
    for (k, rows) in m.rows.iter().enumerate() {
        let layers = if k < 4 { 7 } else { 35 };
        assert_eq!((rows.leaf, rows.layers), (RINGS[k], layers));
        let want: Vec<u32> = (0..layers)
            .map(|layer| super::metadata::row_id(live[k], layers, layer))
            .collect();
        assert_eq!(rows.rows, want, "{:?}", rows.leaf);
    }

    s.prefill(r(1), 32).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    // `check` asserts every published ring page holds its node's state.
    s.check().unwrap();
    assert_eq!(s.eng.hit_pages(&t, &[]), 8);

    // Evicting one local ring's prompt-end page takes the other seven with
    // it, so the hit falls back to the ladder rung at 4.
    let keys = s.eng.chain_keys(&t, &[], 8);
    let n7 = s.eng.chain().lookup(keys[7]).unwrap();
    let id = s.eng.chain().node(n7).local_page(RINGS[6]).unwrap();
    let before = s.eng.stats().rungs_evicted;
    s.eng.evict_cached(RINGS[6], id);
    assert_eq!(s.eng.stats().rungs_evicted, before + 1);
    let node = s.eng.chain().node(n7);
    assert!(RINGS.iter().all(|&leaf| node.local_page(leaf).is_none()));
    s.check().unwrap();
    assert_eq!(s.eng.hit_pages(&t, &[]), 4);

    let adm = s.admit(r(2), &t, &[], 133).unwrap();
    assert_eq!(adm.cached_tokens, 4 * PAGE as u32);
    let rec = &s.eng.request(r(2)).unwrap().rec[0];
    let restored = Tag::State {
        tokens: 4 * PAGE as u32,
        key: keys[3],
    };
    for (leaf, id) in RINGS.into_iter().zip(&rec.live) {
        assert_eq!(s.mem.tag(leaf, *id), restored, "{leaf:?}");
    }
    s.forward(r(2), 133).unwrap();
    s.retire_all(r(2));
    s.check().unwrap();
    assert_eq!(s.eng.stats().rungs_restored, 1);
}

/// Inkling's eight rings as its export declares them: each written in the
/// forward at any token, two slots a row. One prompt forward lands its
/// prompt-end rung from inside, with a checkpoint table per ring at that
/// ring's own layer count, and the next turn restores all eight from it.
#[test]
fn eight_written_rings_land_the_prompt_end_from_inside() {
    let names: Vec<&str> = [
        "conv/global/k",
        "conv/global/v",
        "conv/global/attn_out",
        "conv/global/mlp_out",
        "conv/local/k",
        "conv/local/v",
        "conv/local/attn_out",
        "conv/local/mlp_out",
    ]
    .to_vec();
    let spec = inkling_rings().checkpointing(&names);
    let mut s = Sim::without_tails(&spec, 60);
    let t = prompt(5, 8, 5); // 133 tokens: the last page boundary is 128
    s.admit(r(1), &t, &[], 133).unwrap();
    assert_eq!(s.eng.chunk_hint(r(1), 133), 133, "no cut for the rung");
    s.forward_to(r(1), 133).unwrap();
    let pend: Vec<_> = s.eng.request(r(1)).unwrap().rec[0].pending.clone().into();
    assert_eq!(pend.len(), 1);
    assert!(pend[0].in_forward && pend[0].depth_pages == 8);
    let meta = s.eng.step_metadata(s.next_forward() - 1, &[(r(1), 0)], 1);
    assert_eq!(meta.checkpoint_tokens, vec![128, -1]);
    assert_eq!(meta.checkpoint_rows.len(), RINGS.len());
    for (k, (table, id)) in meta.checkpoint_rows.iter().zip(&pend[0].pages).enumerate() {
        let layers = if k < 4 { 7 } else { 35 };
        assert_eq!((table.leaf, table.layers), (RINGS[k], layers));
        for layer in 0..layers {
            assert_eq!(
                table.rows[layer as usize * 2],
                super::metadata::row_id(*id, layers, layer),
                "{:?}",
                table.leaf
            );
        }
    }
    s.retire_all(r(1));
    assert_eq!(s.eng.stats().rungs_in_forward, 1);
    assert_eq!(s.eng.stats().in_forward_cut_fallbacks, 0);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
    let mut next = t.clone();
    next.extend([7, 8, 9]);
    let adm = s.admit(r(2), &next, &[], 136).unwrap();
    assert_eq!(adm.cached_tokens, 128);
    s.check().unwrap();
}

/// [`hybrid`] with a graph that writes checkpoints inside a forward.
fn checkpointing() -> TestSpec {
    hybrid().checkpointing(&["conv", "state"])
}

/// Written checkpoints, `slots` a row, at any token.
fn written(slots: u32) -> InForwardCheckpoint {
    InForwardCheckpoint::Written {
        granularity: 1,
        slots,
    }
}

/// A prompt that runs as one forward publishes its prompt-end rung from
/// inside it: no chunk is cut, the forward's checkpoint tables name the
/// rung's pages at its offset, and the next turn resumes there.
#[test]
fn an_in_forward_rung_lands_the_prompt_end_without_a_cut() {
    // No exact-end tail, so the next turn resumes at the rung.
    let mut s = Sim::without_tails(&checkpointing(), 40);
    let t = prompt(2, 8, 5); // 133 tokens: the last page boundary is 128
    s.admit(r(1), &t, &[], 133).unwrap();
    assert_eq!(s.eng.chunk_hint(r(1), 133), 133, "no cut for the rung");
    s.forward_to(r(1), 133).unwrap();
    let pend: Vec<_> = s.eng.request(r(1)).unwrap().rec[0].pending.clone().into();
    assert_eq!(pend.len(), 1);
    assert!(pend[0].in_forward && pend[0].redirected && pend[0].depth_pages == 8);
    let meta = s.eng.step_metadata(s.next_forward() - 1, &[(r(1), 0)], 2);
    assert_eq!(meta.checkpoint_tokens, vec![128, -1, -1, -1]);
    assert_eq!(meta.checkpoint_rows.len(), 2);
    for (table, (leaf, id)) in meta
        .checkpoint_rows
        .iter()
        .zip([CONV, STATE].into_iter().zip(&pend[0].pages))
    {
        assert_eq!(table.leaf, leaf);
        let null = s.eng.plan().null_id(leaf);
        let layers = table.layers;
        for layer in 0..layers {
            let at = |b: usize, slot: usize| table.rows[(layer as usize * 2 + b) * 2 + slot];
            assert_eq!(at(0, 0), super::metadata::row_id(*id, layers, layer));
            assert_eq!(at(0, 1), super::metadata::row_id(null, layers, layer));
            assert_eq!(at(1, 0), super::metadata::row_id(null, layers, layer));
        }
    }
    s.retire_all(r(1));
    assert!(rung_at(&s, &t, 8), "the prompt-end rung");
    assert!(s.eng.request(r(1)).unwrap().rec[0].pending.is_empty());
    assert_eq!(s.eng.stats().rungs_in_forward, 1);
    assert_eq!(s.eng.stats().in_forward_cut_fallbacks, 0);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
    let mut next = t.clone();
    next.extend([7, 8, 9]);
    let adm = s.admit(r(2), &next, &[], 136).unwrap();
    assert_eq!(adm.cached_tokens, 128);
    s.check().unwrap();
}

/// A state written only at multiples of half a page, beside a conv written at
/// any token, still lands the prompt-end rung inside the forward, as a state
/// written at any token does.
#[test]
fn a_chunk_granular_state_lands_its_rung_inside_the_forward() {
    let spec = hybrid().checkpoint(&["conv"], written(2)).checkpoint(
        &["state"],
        InForwardCheckpoint::Written {
            granularity: PAGE as u32 / 2,
            slots: 2,
        },
    );
    let mut s = Sim::without_tails(&spec, 40);
    let t = prompt(2, 8, 5); // 133 tokens: the last page boundary is 128
    s.admit(r(1), &t, &[], 133).unwrap();
    assert_eq!(s.eng.chunk_hint(r(1), 133), 133, "no cut for the rung");
    s.forward_to(r(1), 133).unwrap();
    let meta = s.eng.step_metadata(s.next_forward() - 1, &[(r(1), 0)], 2);
    assert_eq!(meta.checkpoint_tokens, vec![128, -1, -1, -1]);
    s.retire_all(r(1));
    assert!(rung_at(&s, &t, 8), "the prompt-end rung");
    assert_eq!(s.eng.stats().rungs_in_forward, 1);
    assert_eq!(s.eng.stats().in_forward_cut_fallbacks, 0);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
    let mut next = t.clone();
    next.extend([7, 8, 9]);
    let adm = s.admit(r(2), &next, &[], 136).unwrap();
    assert_eq!(adm.cached_tokens, 128);
    s.check().unwrap();
}

/// A fork and a prompt end inside one forward both publish from it.
#[test]
fn one_forward_lands_the_branch_point_and_the_prompt_end() {
    let mut s = Sim::new(&checkpointing(), 60);
    let (shared, total) = (7 * PAGE, 11 * PAGE + 5);
    hinted_run(
        &mut s,
        r(1),
        &family_prompt(4, shared, 1, total),
        total as u32,
    );
    assert_eq!(s.eng.stats().rungs_in_forward, 1, "no branch yet");
    let second = family_prompt(4, shared, 2, total);
    hinted_run(&mut s, r(2), &second, total as u32);
    assert!(rung_at(&s, &second, 11), "the second's prompt end");
    let next = family_prompt(4, shared, 3, total);
    assert!(rung_at(&s, &next, 7), "the fork");
    let adm = s.admit(r(3), &next, &[], PAGE as u32).unwrap();
    assert_eq!(adm.cached_tokens, 7 * PAGE as u32);
    s.check().unwrap();
}

/// Where its forwards checkpoint inside, a chunk short of the prompt end
/// stops on a page boundary, so the next one starts on one.
#[test]
fn checkpointing_chunks_end_on_page_boundaries() {
    let mut s = Sim::new(&checkpointing(), 40);
    let t = prompt(2, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    assert_eq!(s.eng.chunk_hint(r(1), 40), 32);
    assert_eq!(
        s.eng.chunk_hint(r(1), 10),
        10,
        "nothing below the first page"
    );
    assert_eq!(s.eng.chunk_hint(r(1), 133), 133, "the prompt end is kept");
    s.check().unwrap();
}

/// A forward whose start is off the written granularity (20 at `G = 8`)
/// cannot checkpoint inside: the old cut at the prompt end lands its rung
/// instead.
#[test]
fn an_off_granularity_start_falls_back_to_the_cut() {
    let spec = hybrid().checkpoint(
        &["conv", "state"],
        InForwardCheckpoint::Written {
            granularity: 8,
            slots: 2,
        },
    );
    let mut s = Sim::new(&spec, 40);
    let t = prompt(2, 8, 5);
    s.admit(r(1), &t, &[], 20).unwrap();
    s.forward_to(r(1), 20).unwrap();
    assert_eq!(s.eng.chunk_hint(r(1), 133), 128);
    s.forward_to(r(1), 128).unwrap();
    s.forward_to(r(1), 133).unwrap();
    s.retire_all(r(1));
    assert!(rung_at(&s, &t, 8));
    assert_eq!(s.eng.stats().rungs_in_forward, 0);
    assert_eq!(
        s.eng.stats().in_forward_cut_fallbacks,
        1,
        "the 20..128 forward"
    );
    s.check().unwrap();
}

/// Leaves written at different granularities checkpoint inside only from a
/// start that is a multiple of every one, their least common multiple, as
/// GLM-5.3-Flash's conv (`G = 1`) and recurrent state (`G = 32`) do: here
/// `G = 1` and `G = 8`. A start of 4 keeps the cut; a start of 8 does not.
#[test]
fn mixed_granularities_take_their_least_common_multiple() {
    let spec = hybrid().checkpoint(&["conv"], written(2)).checkpoint(
        &["state"],
        InForwardCheckpoint::Written {
            granularity: 8,
            slots: 2,
        },
    );
    assert_eq!(spec.plan(40).checkpoint_granularity(), 8);
    assert_eq!(
        hybrid().plan(40).checkpoint_granularity(),
        1,
        "none written"
    );

    let t = prompt(2, 8, 5); // 133 tokens: the last page boundary is 128
    let mut s = Sim::new(&spec, 40);
    s.admit(r(1), &t, &[], 4).unwrap();
    s.forward_to(r(1), 4).unwrap();
    assert!(!s.eng.checkpoints_inside(4));
    assert_eq!(
        s.eng.chunk_hint(r(1), 133),
        128,
        "a start of 4 keeps the cut"
    );
    s.forward_to(r(1), 128).unwrap();
    assert_eq!(
        s.eng.stats().in_forward_cut_fallbacks,
        1,
        "the 4..128 forward"
    );

    let mut s = Sim::new(&spec, 40);
    s.admit(r(2), &t, &[], 8).unwrap();
    s.forward_to(r(2), 8).unwrap();
    assert!(s.eng.checkpoints_inside(8));
    assert_eq!(s.eng.chunk_hint(r(2), 133), 133, "no cut from a start of 8");
    s.forward_to(r(2), 133).unwrap();
    s.retire_all(r(2));
    assert_eq!(s.eng.stats().rungs_in_forward, 1);
    assert_eq!(s.eng.stats().in_forward_cut_fallbacks, 0);
    s.check().unwrap();
}

/// At granularity 1 a forward that starts inside a page, as a resume from an
/// exact-end tail does, still lands the prompt end from inside: its offset
/// to the boundary is one every leaf writes, so nothing is cut.
#[test]
fn a_granularity_one_plan_checkpoints_from_inside_a_page() {
    let mut s = Sim::new(&checkpointing(), 40);
    let t = prompt(2, 8, 5); // 133 tokens: the last page boundary is 128
    s.admit(r(1), &t, &[], 20).unwrap();
    s.forward_to(r(1), 20).unwrap();
    assert_eq!(s.eng.chunk_hint(r(1), 133), 133, "no cut for the rung");
    s.forward_to(r(1), 133).unwrap();
    let meta = s.eng.step_metadata(s.next_forward() - 1, &[(r(1), 20)], 1);
    assert_eq!(meta.checkpoint_tokens, vec![108, -1], "128 - 20");
    s.retire_all(r(1));
    assert!(rung_at(&s, &t, 8));
    assert_eq!(s.eng.stats().rungs_in_forward, 1);
    assert_eq!(s.eng.stats().in_forward_cut_fallbacks, 0);
    s.check().unwrap();
}

/// A checkpointing plan prices a page per checkpoint slot beside each
/// recurrent leaf's live page; the successor shares them.
#[test]
fn checkpointing_groups_price_their_slots() {
    let demand = |ts: &TestSpec| super::accounting::max_request_demand(&ts.plan(40));
    let plain = demand(&hybrid());
    let slots = demand(&checkpointing());
    let one = demand(&hybrid().checkpoint(&["conv", "state"], written(1)));
    assert_eq!(plain.pages[STATE.index()], 2);
    for leaf in [CONV, STATE] {
        assert_eq!(slots.pages[leaf.index()], 1 + 2, "{leaf:?}");
        assert_eq!(one.pages[leaf.index()], 1 + 1, "{leaf:?}");
    }
}

/// A leaf of a checkpointing group that is empty at a page boundary (an
/// indexer's tail ring) gets its rung page zeroed.
#[test]
fn a_leaf_empty_at_a_page_boundary_is_zeroed() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_group(&[("conv", 1), ("state", 2), ("tail", 1)])
        .checkpointing(&["conv", "state"])
        .checkpoint(&["tail"], InForwardCheckpoint::EmptyAtPageBoundary);
    let tail = LeafId(3);
    let mut s = Sim::new(&ts, 60);
    let t = prompt(2, 8, 5);
    s.admit(r(1), &t, &[], 133).unwrap();
    s.eng.grow(r(1), 133, 0).unwrap();
    s.eng.stamp(&super::recurrent::Stamp {
        id: r(1),
        forward: 99,
        start_tokens: 0,
        end_tokens: 133,
        phase: super::recurrent::Phase::Prefill,
        speculative: false,
    });
    let rung = s.eng.request(r(1)).unwrap().rec[0].pending[0].pages.clone();
    let ops = s.eng.take_ops();
    assert!(ops.contains(&Op::Zero {
        leaf: tail,
        id: rung[2]
    }));
    for (leaf, id) in [CONV, STATE].into_iter().zip(&rung) {
        assert!(!ops.contains(&Op::Zero { leaf, id: *id }), "{leaf:?}");
    }
    let meta = s.eng.step_metadata(99, &[(r(1), 0)], 1);
    let leaves: Vec<LeafId> = meta.checkpoint_rows.iter().map(|t| t.leaf).collect();
    assert_eq!(leaves, vec![CONV, STATE]);
    // An idle data-parallel replica builds a step with no rows: its
    // checkpoint tables are empty, not a panic.
    let idle = s.eng.step_metadata(99, &[], 0);
    assert!(idle.checkpoint_tokens.is_empty());
    assert!(idle.checkpoint_rows.iter().all(|t| t.rows.is_empty()));
}

/// A request preempted or cancelled while its forward's in-forward rung is
/// pending lets go of the rung's pages with its lease and publishes nothing.
#[test]
fn a_preempt_or_cancel_frees_pending_in_forward_rungs() {
    for preempt in [true, false] {
        let mut s = Sim::without_tails(&checkpointing(), 40);
        let t = prompt(2, 8, 5);
        s.admit(r(1), &t, &[], 133).unwrap();
        s.forward_to(r(1), 133).unwrap();
        let pend = &s.eng.request(r(1)).unwrap().rec[0].pending;
        assert!(pend.iter().any(|p| p.in_forward), "{pend:?}");
        if preempt {
            s.preempt(r(1)).unwrap();
        } else {
            s.release(r(1), Release::Cancel).unwrap();
        }
        s.drop_all_leases();
        assert!(!rung_at(&s, &t, 8), "preempt {preempt}");
        assert_eq!(s.eng.stats().rungs_published, 0);
        for leaf in [CONV, STATE] {
            assert_eq!(s.eng.usage().leaves[leaf.index()].active, 0, "{leaf:?}");
        }
        s.check().unwrap();
    }
}

/// Forward N+1 stamped before forward N retires: each forward's tables name
/// only its own in-forward rung, at its own offset, and a forward that did
/// not stamp the row names none while both are pending.
#[test]
fn overlapped_forwards_each_carry_their_own_in_forward_rungs() {
    let mut s = Sim::new(&checkpointing(), 60);
    let (shared, total) = (7 * PAGE, 11 * PAGE + 5);
    hinted_run(
        &mut s,
        r(1),
        &family_prompt(4, shared, 1, total),
        total as u32,
    );
    let second = family_prompt(4, shared, 2, total);
    s.admit(r(2), &second, &[], 8 * PAGE as u32).unwrap();
    assert_eq!(s.reqs[&r(2)].stamped, 0);
    let n = s.next_forward();
    assert_eq!(s.eng.chunk_hint(r(2), 8 * PAGE as u32 + 3), 8 * PAGE as u32);
    s.forward_to(r(2), 8 * PAGE as u32).unwrap();
    s.forward_to(r(2), total as u32).unwrap();
    assert_eq!(s.in_flight(r(2)), 2);
    let tokens = |forward, start| {
        s.eng
            .step_metadata(forward, &[(r(2), start)], 1)
            .checkpoint_tokens
    };
    let page = i32::try_from(PAGE).expect("page fits");
    assert_eq!(tokens(n, 0), [7 * page, -1], "the branch point");
    assert_eq!(
        tokens(n + 1, 8 * PAGE as u32),
        [3 * page, -1],
        "the prompt end"
    );
    assert_eq!(tokens(n + 2, total as u32), [-1, -1], "a row not stamped");
    s.retire_all(r(2));
    assert!(rung_at(&s, &second, 11), "the prompt end");
    assert!(
        rung_at(&s, &family_prompt(4, shared, 3, total), 7),
        "the fork"
    );
    assert_eq!(s.eng.stats().rungs_in_forward, 3);
    s.check().unwrap();
}

/// With more boundaries due inside a forward than the plan has checkpoint
/// slots, the prompt end is kept.
#[test]
fn one_slot_keeps_the_prompt_end_over_the_branch_point() {
    let mut s = Sim::new(&hybrid().checkpoint(&["conv", "state"], written(1)), 60);
    let (shared, total) = (7 * PAGE, 11 * PAGE + 5);
    hinted_run(
        &mut s,
        r(1),
        &family_prompt(4, shared, 1, total),
        total as u32,
    );
    let second = family_prompt(4, shared, 2, total);
    hinted_run(&mut s, r(2), &second, total as u32);
    assert!(rung_at(&s, &second, 11), "the prompt end");
    assert!(
        !rung_at(&s, &family_prompt(4, shared, 3, total), 7),
        "no fork"
    );
    assert_eq!(s.eng.stats().rungs_in_forward, 2);
    s.check().unwrap();
}

/// An in-forward rung that finds no free page is skipped: its slot stays
/// unused, nothing is preempted, and nothing publishes at retire.
#[test]
fn an_in_forward_rung_without_a_free_page_is_skipped() {
    let mut s = Sim::without_tails(&checkpointing(), 40);
    let t = prompt(2, 8, 5);
    s.admit(r(1), &t, &[], 133).unwrap();
    s.eng.grow(r(1), 133, 0).unwrap();
    let mut hog = Vec::new();
    for leaf in [CONV, STATE] {
        while let Ok(id) = s.eng.alloc_page(leaf) {
            hog.push((leaf, id));
        }
    }
    let lease = s.eng.new_lease(hog);
    s.leases.push(lease);
    let seated = s.eng.seated();
    let forward = s.next_forward();
    s.forward_to(r(1), 133).unwrap();
    assert_eq!(s.eng.seated(), seated, "nothing was preempted");
    assert_eq!(s.eng.stats().rungs_in_forward, 0);
    assert_eq!(s.eng.stats().rungs_in_forward_skipped, 1);
    let meta = s.eng.step_metadata(forward, &[(r(1), 0)], 1);
    assert_eq!(meta.checkpoint_tokens, [-1, -1]);
    for table in &meta.checkpoint_rows {
        let null = s.eng.plan().null_id(table.leaf);
        for layer in 0..table.layers {
            for slot in 0..2 {
                assert_eq!(
                    table.rows[layer as usize * 2 + slot],
                    super::metadata::row_id(null, table.layers, layer)
                );
            }
        }
    }
    s.retire_all(r(1));
    assert!(!rung_at(&s, &t, 8));
    assert_eq!(s.eng.stats().rungs_published, 0);
    s.check().unwrap();
}
