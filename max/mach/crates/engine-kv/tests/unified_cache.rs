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
//! `UnifiedKvCache` over a `FakeBridge`: the request lifecycle, leases,
//! demand, DP replicas, the tier seam and op execution.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::{
    collections::HashSet,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::{
    BatchRow, BatchView, CommitPhase, ImportOp, ImportResult, KvAdmit, KvAdmitCtx, KvDemand,
    KvDemandQuery, KvGrowError, KvOp, KvRefusal, KvRelease, LeafId, RequestId, StepPhase,
    disagg::{DisaggCapabilities, ImportOutcome, KvTransferError},
    pipeline_artifact::{KVCache, KVCacheLayout, KVPoolGroup, test_support},
};
use engine_kv::{
    ExportSnapshot, HandleState, KvTransferConnector, LayoutBounds, LeafStore, LeafTier,
    PostFailure, PrefixViews, RungSaves, StoreHandle, TransferPoll, UnifiedKvCache,
    pool::{
        LeafId as PoolLeaf,
        testing::{TestSpec, family_prompt},
    },
    test_util::{MemStore, TEST_SM_COUNT},
    transfer::{GroupPages, ImportTargets, PageOrigin},
};

/// A clock offset just past a tier lookup's 5 s deadline, in milliseconds.
const PAST_DEADLINE_MS: u64 = 5_010;

fn allocated(
    spec: engine_kv::pool::KvSpec,
    pool_bytes: u64,
) -> (UnifiedKvCache, engine_core::test_util::FakeBridge) {
    let kv = UnifiedKvCache::for_test(spec, pool_bytes);
    let mut rt = engine_core::test_util::FakeBridge::new();
    kv.allocate(&mut rt).expect("the fake arena allocates");
    (kv, rt)
}

const PAGE: usize = 16;

fn spec() -> TestSpec {
    TestSpec::new().full("kv", 1).full("pad", 2).max_batch(3)
}

fn cache(m: u64) -> UnifiedKvCache {
    let ts = spec();
    UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(m))
}

/// Queue `req` as the scheduler does: a refresh creates its record, then
/// its tier is asked. Returns the step's views.
fn enqueue(kv: &UnifiedKvCache, req: &KvAdmit<'_>) -> PrefixViews {
    let ask = kv.prefix_ask_for_test(req.id, req.tokens, req.media, Some(req.replica), true);
    let mut views = kv.refresh_prefix_views(vec![ask]);
    let lookup = kv.ask_tier_queued(req.id, req.replica, req.hint);
    views.set_tier(req.id, lookup);
    views
}

/// Resident depths, uncached pieces and the answered tier run.
type DepthsAndPieces = (Option<(u32, u32)>, (u32, u32), Option<u32>);

/// `(local, start)` of queued `req` on its replica
/// ([`UnifiedKvCache::prefix_depths`]), with its tier asked when `tier`,
/// and its own uncached pieces: the replica's walk, the union-aware start
/// and the lookup's answered run, capped like the resident one. The record
/// leaves afterwards.
fn depths_and_pieces(kv: &UnifiedKvCache, req: &KvAdmit<'_>, tier: bool) -> DepthsAndPieces {
    let views = if tier {
        enqueue(kv, req)
    } else {
        let ask = kv.prefix_ask_for_test(req.id, req.tokens, req.media, Some(req.replica), true);
        kv.refresh_prefix_views(vec![ask])
    };
    let depths = kv
        .prefix_depths(&views, req.id, req.replica)
        .map(|d| (d.local, d.start));
    let tier_run = views.tier(req.id).and_then(|l| l.hit_pages(Instant::now()));
    kv.untrack_queued(req.id);
    let uncached = kv.refresh_prefix_views(vec![kv.prefix_ask_for_test(
        RequestId(u64::MAX),
        req.tokens,
        req.media,
        Some(req.replica),
        false,
    )]);
    let view = uncached.get(RequestId(u64::MAX)).expect("a view");
    let r = req.replica as usize;
    let resident = view.start_on(r);
    let page = kv.page_size().max(1);
    let cap = u32::try_from(req.tokens.len().saturating_sub(1) / page).unwrap_or(u32::MAX);
    let start = tier_run.map_or(resident, |t| resident.max(t.min(cap)));
    (depths, (view.local(r), start), tier_run)
}

fn prompt(family: u64, pages: usize, extra: usize) -> Vec<u32> {
    family_prompt(family, usize::MAX / 2, 0, pages * PAGE + extra)
}

fn admit(tokens: &[u32], id: u64, through: u32) -> KvAdmit<'_> {
    KvAdmit {
        id: RequestId(id),
        tokens,
        media: &[],
        through,
        replica: 0,
        hint: None,
    }
}

/// Run and retire forward `n`: a `phase` step that takes request `id` from
/// `from` to `to` tokens.
fn forward(
    kv: &UnifiedKvCache,
    n: u64,
    phase: StepPhase,
    id: u64,
    tokens: &[u32],
    (from, to): (u32, u32),
) {
    kv.grow(RequestId(id), to, from).expect("grow");
    kv.build_step(&BatchView {
        forward: n,
        rows: &[BatchRow {
            id: RequestId(id),
            cache_len: from,
            query_len: to - from,
            phase,
            speculative: false,
            discarded_tail: 0,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    kv.commit(
        RequestId(id),
        tokens,
        to,
        CommitPhase::Retired { forward: n },
    );
}

/// Prefill `tokens` in one forward and retire it.
fn prefill(kv: &UnifiedKvCache, id: u64, tokens: &[u32], through: u32, n: u64) {
    forward(kv, n, StepPhase::Prefill, id, tokens, (0, through));
}

fn active(kv: &UnifiedKvCache) -> u64 {
    kv.stats().leaves.iter().map(|l| l.active).sum()
}

fn evictable_pages(kv: &UnifiedKvCache) -> u64 {
    kv.stats().leaves.iter().map(|l| l.evictable).sum()
}

/// A cache whose second leaf zeroes every page it hands out fresh (a
/// drafter's), with request 1 admitted and grown through `len` tokens.
fn zeroing_cache_with_one_request(len: u32) -> UnifiedKvCache {
    let ts = TestSpec::new()
        .full("kv", 1)
        .full("draft", 1)
        .zero_fresh()
        .max_batch(3);
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(40));
    let t = prompt(1, 2, 0);
    kv.ask_and_admit(&admit(&t, 1, len)).expect("admit");
    kv.grow(RequestId(1), len, 0).expect("grow");
    kv
}

fn prefill_view(rows: &[BatchRow]) -> BatchView<'_> {
    BatchView {
        forward: 1,
        rows,
        pad_to: 1,
        decode_width: 1,
    }
}

const PREFILL_ROW: BatchRow = BatchRow {
    id: RequestId(1),
    cache_len: 0,
    query_len: 32,
    phase: StepPhase::Prefill,
    speculative: false,
    discarded_tail: 0,
};

/// A step's page ops stay with the cache, not the step, until a launch takes
/// them; taking them twice finds nothing left.
#[test]
fn a_built_step_leaves_its_ops_with_the_cache_until_taken() {
    let kv = zeroing_cache_with_one_request(32);
    let step = kv.build_step(&prefill_view(&[PREFILL_ROW]));
    assert_eq!(step.real_rows, 1);
    let ops = kv.take_pending_ops(0);
    assert!(
        ops.iter().any(|op| matches!(op, KvOp::Zero { .. })),
        "the drafter's fresh pages owe zeros: {ops:?}"
    );
    assert!(kv.take_pending_ops(0).is_empty());
    let t = prompt(1, 2, 0);
    kv.commit(RequestId(1), &t, 32, CommitPhase::Retired { forward: 1 });
}

/// Under a device runtime, a forward that retires while the ops built for it
/// never ran read pages nobody zeroed: the debug check names the launch path
/// that skipped them.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "before its page ops were applied")]
fn retiring_a_forward_whose_page_ops_never_ran_panics() {
    let kv = zeroing_cache_with_one_request(32);
    kv.require_applied_ops();
    let _ = kv.build_step(&prefill_view(&[PREFILL_ROW]));
    let t = prompt(1, 2, 0);
    kv.commit(RequestId(1), &t, 32, CommitPhase::Retired { forward: 1 });
}

#[test]
fn a_finished_request_leaves_its_pages_to_the_next_admission() {
    let kv = cache(40);
    let t = prompt(1, 5, 3);
    let a = kv.ask_and_admit(&admit(&t, 1, 48)).expect("admit");
    assert_eq!(a.cached_tokens, 0);
    prefill(&kv, 1, &t, 48, 1);
    let lease = kv.release(RequestId(1), KvRelease::Finish);
    assert!(active(&kv) > 0, "the lease still holds the pages");
    drop(lease);
    assert_eq!(active(&kv), 0, "dropping the lease returns them");
    assert!(evictable_pages(&kv) > 0, "full pages stay cached");
    let a = kv.ask_and_admit(&admit(&t, 2, 80)).expect("admit again");
    assert_eq!(a.cached_tokens, 48, "three committed pages hit");
    assert!(kv.stats().prefix_hit_tokens_local >= 48);
}

#[test]
fn a_lease_clone_keeps_the_pages_until_the_last_holder_drops() {
    let kv = cache(40);
    let t = prompt(2, 3, 1);
    kv.ask_and_admit(&admit(&t, 1, 48)).expect("admit");
    prefill(&kv, 1, &t, 48, 1);
    let lease = kv.release(RequestId(1), KvRelease::Finish);
    let other = lease.clone();
    drop(lease);
    assert!(active(&kv) > 0, "one holder left");
    drop(other);
    assert_eq!(active(&kv), 0);
}

#[test]
fn a_lease_outliving_the_cache_drops_quietly() {
    let kv = cache(40);
    let t = prompt(3, 2, 1);
    kv.ask_and_admit(&admit(&t, 1, 32)).expect("admit");
    let lease = kv.release(RequestId(1), KvRelease::Cancel);
    drop(kv);
    drop(lease);
}

#[test]
fn seats_are_capped_at_max_batch_size_and_freed_at_release() {
    let kv = cache(60);
    let ts: Vec<Vec<u32>> = (0..4).map(|f| prompt(10 + f, 2, 1)).collect();
    for (i, t) in ts.iter().take(3).enumerate() {
        kv.ask_and_admit(&admit(t, i as u64 + 1, 32)).expect("seat");
    }
    assert_eq!(
        kv.ask_and_admit(&admit(&ts[3], 4, 32)),
        Err(KvRefusal::Seats)
    );
    drop(kv.release(RequestId(1), KvRelease::Cancel));
    kv.ask_and_admit(&admit(&ts[3], 4, 32))
        .expect("a seat freed at release");
    assert_eq!(
        kv.ask_and_admit(&admit(&ts[3], 4, 32)),
        Err(KvRefusal::Duplicate(RequestId(4)))
    );
}

#[test]
fn unknown_requests_are_inert() {
    let kv = cache(40);
    assert_eq!(
        kv.grow(RequestId(9), 32, 0),
        Err(KvGrowError::Unknown(RequestId(9)))
    );
    assert_eq!(kv.chunk_hint(RequestId(9), 77), 77);
    kv.commit(RequestId(9), &[], 0, CommitPhase::Pages);
    drop(kv.release(RequestId(9), KvRelease::Cancel));
    drop(kv.preempt(RequestId(9), &[], 0));
}

#[test]
fn demand_is_priced_and_gated_by_can_satisfy() {
    let kv = cache(40);
    let d = kv.demand_for(
        0,
        &KvDemandQuery::Admit {
            through: 64,
            hit_pages: 0,
            reserve: false,
        },
    );
    assert_eq!(d.pages.to_vec(), vec![4, 4]);
    assert!(kv.can_satisfy(0, std::slice::from_ref(&d)));
    let huge = KvDemand {
        pages: [100_000, 0].into_iter().collect(),
    };
    assert!(!kv.can_satisfy(0, &[huge]));
    // Two requests' demands add up.
    let both = [d.clone(), d];
    assert!(kv.can_satisfy(0, &both));
}

#[test]
fn preempt_commits_full_pages_and_the_retry_hits_them() {
    let kv = cache(40);
    let t = prompt(4, 4, 5);
    kv.ask_and_admit(&admit(&t, 1, 72)).expect("admit");
    prefill(&kv, 1, &t, 72, 1);
    let lease = kv.preempt(RequestId(1), &t, 72);
    drop(lease);
    assert_eq!(active(&kv), 0);
    let a = kv.ask_and_admit(&admit(&t, 1, 80)).expect("re-admit");
    assert_eq!(a.cached_tokens, 64, "the preempt published four pages");
}

#[test]
fn export_pins_pages_until_the_lease_drops() {
    let kv = cache(40);
    let t = prompt(5, 3, 2);
    kv.ask_and_admit(&admit(&t, 1, 50)).expect("admit");
    prefill(&kv, 1, &t, 50, 1);
    let ex = kv.export(RequestId(1), &t).expect("export");
    assert_eq!(ex.leaves.len(), 2);
    assert!(ex.keys.len() >= 3);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    assert!(active(&kv) > 0, "the export lease still pins the pages");
    drop(ex);
    assert_eq!(active(&kv), 0);
}

/// A window page the forward left unwritten is never handed to a reader
/// (decoder-side replay declares the rows it skips): it exports as the null
/// page, so the slots stay aligned and the written pages travel.
#[test]
fn an_export_never_hands_out_a_window_page_a_forward_skipped() {
    let ts = TestSpec::new().full("kv", 1).window("win", 64, 1);
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(40));
    let t = prompt(5, 3, 5);
    kv.ask_and_admit(&admit(&t, 1, 53)).expect("admit");
    // Tokens 0..20 touch window pages 0 and 1; page 2 starts at 32.
    kv.skip_window_writes(RequestId(1), 0..20);
    prefill(&kv, 1, &t, 53, 1);
    let ex = kv.export(RequestId(1), &t).expect("export");
    let [full, window] = &ex.leaves[..] else {
        panic!("one full and one window leaf");
    };
    assert!(full.pages.iter().all(|&p| p != 0), "{:?}", full.pages);
    assert_eq!(window.pages.len(), 4);
    assert_eq!(window.pages[..2], [0, 0], "the skipped pages");
    assert!(
        window.pages[2..].iter().all(|&p| p != 0),
        "the written ones"
    );
    drop(ex);
}

#[test]
fn reset_prefix_cache_forgets_cached_pages() {
    let kv = cache(40);
    let t = prompt(6, 3, 1);
    kv.ask_and_admit(&admit(&t, 1, 48)).expect("admit");
    prefill(&kv, 1, &t, 48, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    assert!(kv.reset_prefix_cache() > 0);
    assert_eq!(evictable_pages(&kv), 0);
    let a = kv.ask_and_admit(&admit(&t, 2, 48)).expect("admit");
    assert_eq!(a.cached_tokens, 0);
    assert_eq!(kv.resident_prefix_pages(0, &t, &[]), 0);
}

/// A reset drops what no request holds; a running request's prefix stays
/// published (MAX Python's behaviour) and serves a new request.
#[test]
fn reset_prefix_cache_keeps_a_running_requests_prefix() {
    let kv = cache(40);
    let t = prompt(7, 3, 1);
    kv.ask_and_admit(&admit(&t, 1, 48)).expect("admit");
    prefill(&kv, 1, &t, 48, 1);
    let done = prompt(8, 2, 1);
    kv.ask_and_admit(&admit(&done, 2, 32)).expect("admit");
    prefill(&kv, 2, &done, 32, 1);
    drop(kv.release(RequestId(2), KvRelease::Finish));
    assert!(kv.reset_prefix_cache() > 0);
    assert_eq!(evictable_pages(&kv), 0);
    assert_eq!(kv.resident_prefix_pages(0, &done, &[]), 0);
    assert!(kv.resident_prefix_pages(0, &t, &[]) > 0);
    let a = kv.ask_and_admit(&admit(&t, 3, 48)).expect("admit");
    assert!(a.cached_tokens > 0, "the held prefix is a hit");
}

#[test]
fn stats_name_every_leaf_and_the_pool() {
    let kv = cache(40);
    let s = kv.stats();
    assert_eq!(
        s.leaves.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(),
        ["kv", "pad"]
    );
    assert_eq!(s.pool_bytes, kv.arena_layout().pool_bytes);
    // The 40 the test asked for, beside one pinned per leaf.
    assert_eq!(s.huge_pages, 42);
    assert_eq!(s.seated, 0);
}

// ---- ops on the device ------------------------------------------------------

#[test]
fn apply_ops_zeroes_and_copies_inside_the_arena() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .scratch_zeroed("ring", 2)
        .max_batch(3);
    let (kv, mut rt) = allocated(ts.spec(), ts.pool_bytes(30));
    let t = prompt(7, 2, 1);
    kv.ask_and_admit(&admit(&t, 1, 33)).expect("admit");
    kv.grow(RequestId(1), 33, 0).expect("grow");
    let _ = kv.build_step(&BatchView {
        forward: 1,
        rows: &[BatchRow {
            id: RequestId(1),
            cache_len: 0,
            query_len: 33,
            phase: StepPhase::Prefill,
            speculative: false,
            discarded_tail: 0,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    let ring = LeafId(1);
    let zero = kv
        .pending_ops(0)
        .iter()
        .find_map(|o| match *o {
            KvOp::Zero { leaf, page } if leaf == ring => Some(page),
            _ => None,
        })
        .expect("a zeroed scratch leaf emits Zero at admission");
    kv.apply_pending_ops(&mut rt, 0);
    let calls = rt.zero_tensor_range_calls();
    assert_eq!(calls.len(), 1);
    let b = kv.leaf_binding(ring);
    assert_eq!(
        calls[0].byte_offset as u64,
        b.arena_offset + u64::from(zero) * b.page_bytes
    );
    assert_eq!(calls[0].byte_len as u64, b.page_bytes);
    // A copy is a range copy inside the one arena tensor.
    kv.apply_ops(
        &mut rt,
        0,
        &[KvOp::Copy {
            leaf: LeafId(0),
            src: 1,
            dst: 2,
        }],
    );
    let c = rt.copy_tensor_range_calls();
    assert_eq!(c.len(), 1);
    assert_eq!(c[0].src_id, c[0].dst_id, "one arena, one tensor");
    let pb = kv.leaf_binding(LeafId(0)).page_bytes as usize;
    assert_eq!(c[0].byte_len, pb);
    assert_eq!(c[0].dst_offset - c[0].src_offset, pb);
}

/// Fresh drafter pages are zeroed before the step's forward, one memset per
/// contiguous range rather than one per page; a copy between two runs of
/// zeros keeps its place in the order.
#[test]
fn fresh_draft_pages_zero_in_one_launch_per_contiguous_range() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .window("draft", 64, 1)
        .draft()
        .zero_fresh()
        .max_batch(3);
    let (kv, mut rt) = allocated(ts.spec(), ts.pool_bytes(30));
    let t = prompt(9, 4, 1);
    kv.ask_and_admit(&admit(&t, 1, 65)).expect("admit");
    let _ = kv.build_step(&BatchView {
        forward: 1,
        rows: &[BatchRow {
            id: RequestId(1),
            cache_len: 0,
            query_len: 65,
            phase: StepPhase::Prefill,
            speculative: false,
            discarded_tail: 0,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    let draft = LeafId(1);
    let pages: Vec<u32> = kv
        .pending_ops(0)
        .iter()
        .filter_map(|o| match *o {
            KvOp::Zero { leaf, page } if leaf == draft => Some(page),
            _ => None,
        })
        .collect();
    assert_eq!(
        pages.len(),
        5,
        "one zero per fresh draft page: {:?}",
        kv.pending_ops(0)
    );
    assert!(
        kv.pending_ops(0)
            .iter()
            .all(|o| !matches!(o, KvOp::Zero { leaf, .. } if *leaf == LeafId(0))),
        "target KV is not zeroed: {:?}",
        kv.pending_ops(0)
    );
    let b = kv.leaf_binding(draft);
    let mut sorted = pages.clone();
    sorted.sort_unstable();
    assert!(
        sorted.windows(2).all(|w| w[1] == w[0] + 1),
        "a fresh request's draft pages sit side by side: {sorted:?}"
    );
    kv.apply_pending_ops(&mut rt, 0);
    let calls = rt.zero_tensor_range_calls();
    assert_eq!(calls.len(), 1, "one memset for the whole run: {calls:?}");
    assert_eq!(
        calls[0].byte_offset as u64,
        b.arena_offset + u64::from(sorted[0]) * b.page_bytes
    );
    assert_eq!(calls[0].byte_len as u64, 5 * b.page_bytes);

    // Two separate runs with a copy between them: three calls, in order.
    let before = rt.zero_tensor_range_calls().len();
    kv.apply_ops(
        &mut rt,
        0,
        &[
            KvOp::Zero {
                leaf: draft,
                page: 3,
            },
            KvOp::Zero {
                leaf: draft,
                page: 1,
            },
            KvOp::Copy {
                leaf: LeafId(0),
                src: 1,
                dst: 2,
            },
            KvOp::Zero {
                leaf: draft,
                page: 2,
            },
        ],
    );
    let zeros = &rt.zero_tensor_range_calls()[before..];
    assert_eq!(zeros.len(), 3, "pages 1 and 3 are not adjacent: {zeros:?}");
    assert_eq!(
        zeros[0].byte_offset as u64,
        b.arena_offset + b.page_bytes,
        "a run is applied in offset order"
    );
    assert_eq!(rt.copy_tensor_range_calls().len(), 1);
}

/// Retyping clears the new leaf's page on the device before its first
/// forward, while preserving the same leaf's reused page and the null page.
#[test]
fn retyped_pages_issue_memsets_at_the_new_leaves_byte_offsets() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .full("other", 2)
        .prefix_caching(false);
    let (kv, mut rt) = allocated(ts.spec(), ts.pool_bytes(40));
    let a = prompt(1, 1, 0);
    kv.ask_and_admit(&admit(&a, 1, 16))
        .expect("first admission");
    prefill(&kv, 1, &a, 16, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    let (foreign, own) = kv.with_engine(0, |e| {
        (
            // Huge pages 0 and 1 are pinned: other's page went to 2, kv's
            // beside kv's null page.
            e.pool().id_at(PoolLeaf(0), 2, 0).0,
            e.pool().id_at(PoolLeaf(0), 0, 1).0,
        )
    });
    let b = prompt(2, 2, 3);
    kv.ask_and_admit(&admit(&b, 2, 35))
        .expect("retyping admission");
    let _ = kv.build_step(&BatchView {
        forward: 2,
        rows: &[BatchRow {
            id: RequestId(2),
            cache_len: 0,
            query_len: 35,
            phase: StepPhase::Prefill,
            speculative: false,
            discarded_tail: 0,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    assert!(kv.pending_ops(0).contains(&KvOp::Zero {
        leaf: LeafId(0),
        page: foreign,
    }));
    assert!(!kv.pending_ops(0).contains(&KvOp::Zero {
        leaf: LeafId(0),
        page: own,
    }));
    kv.apply_pending_ops(&mut rt, 0);
    let binding = kv.leaf_binding(LeafId(0));
    let calls = rt.zero_tensor_range_calls();
    assert!(calls.iter().any(|c| {
        c.byte_offset as u64 == u64::from(foreign) * binding.page_bytes
            && c.byte_len as u64 >= binding.page_bytes
    }));
    assert!(
        calls.iter().all(|c| c.byte_offset > 0),
        "null page is untouched"
    );
    assert!(
        rt.copy_tensor_range_calls().is_empty(),
        "zeros use memset, not copies"
    );
}

// ---- DP replicas ------------------------------------------------------------

fn dp2() -> UnifiedKvCache {
    let mut s = spec().spec();
    s.dp_degree = 2;
    let bytes = spec().pool_bytes(40);
    UnifiedKvCache::for_test(s, bytes)
}

#[test]
fn dp_replicas_are_independent_pools() {
    let kv = dp2();
    assert_eq!(kv.replicas(), 2);
    assert_eq!(kv.replica_devices(0), 0..1);
    assert_eq!(kv.replica_devices(1), 1..2);
    let t = prompt(8, 3, 1);
    let mut a = admit(&t, 1, 48);
    a.replica = 1;
    kv.ask_and_admit(&a).expect("admit on replica 1");
    assert_eq!(kv.resident_prefix_pages(0, &t, &[]), 0);
    kv.grow(RequestId(1), 48, 0)
        .expect("grow finds its replica");
    let before = kv.stats();
    assert_eq!(before.seated, 1);
    // Replica 0 still has every page.
    let d = kv.demand_for(
        0,
        &KvDemandQuery::Admit {
            through: 64,
            hit_pages: 0,
            reserve: false,
        },
    );
    assert!(kv.can_satisfy(0, &[d]));
}

/// Admit `tokens` on `replica`, run its prefill and finish it.
fn warm(kv: &UnifiedKvCache, replica: u32, id: u64, tokens: &[u32], through: u32) {
    let mut a = admit(tokens, id, through);
    a.replica = replica;
    kv.ask_and_admit(&a).expect("admit");
    prefill(kv, id, tokens, through, id);
    drop(kv.release(RequestId(id), KvRelease::Finish));
}

/// A prefix warmed on one replica is unknown to the others: each replica has
/// its own chain index, and a hit is counted where the pages are. (With
/// cross-replica copies on, `tests/peer_copy.rs`, a peer's pages are copied in
/// instead.)
#[test]
fn replicas_keep_separate_prefix_caches() {
    let kv = dp2();
    kv.set_cross_replica_prefix_copy(false);
    let t = prompt(20, 3, 1);
    warm(&kv, 1, 1, &t, 48);
    assert_eq!(kv.resident_prefix_pages(1, &t, &[]), 3);
    assert_eq!(kv.resident_prefix_pages(0, &t, &[]), 0);
    let mut a = admit(&t, 2, 48);
    a.replica = 0;
    assert_eq!(
        kv.ask_and_admit(&a).expect("admit").cached_tokens,
        0,
        "a miss here"
    );
    drop(kv.release(RequestId(2), KvRelease::Cancel));
    let mut a = admit(&t, 3, 64);
    a.replica = 1;
    assert_eq!(
        kv.ask_and_admit(&a).expect("admit").cached_tokens,
        48,
        "a hit there"
    );
}

/// A full replica refuses however idle its neighbour is: pages are never
/// borrowed across replicas.
#[test]
fn a_dry_replica_does_not_borrow_from_its_neighbor() {
    let kv = dp2();
    for i in 0..3u64 {
        let t = prompt(30 + i, 6, 1);
        let mut a = admit(&t, i + 1, 97);
        a.replica = 0;
        kv.ask_and_admit(&a).expect("seat on replica 0");
    }
    // 3 requests of 7 pages hold 3 * (4 + 7) huge pages of 40; the next
    // demand fits an idle replica but not the busy one.
    let d = KvDemand {
        pages: [20, 20].into_iter().collect(),
    };
    assert!(!kv.can_satisfy(0, std::slice::from_ref(&d)));
    assert!(kv.can_satisfy(1, &[d]));
}

/// DP routing reads each replica's own prefix, and import placement each
/// replica's own huge pages it could still retype.
#[test]
fn each_replica_reports_its_own_prefix_and_free_pages() {
    let kv = dp2();
    let t = prompt(50, 3, 1);
    warm(&kv, 1, 1, &t, 48);
    assert_eq!(
        (
            kv.resident_prefix_pages(0, &t, &[]),
            kv.resident_prefix_pages(1, &t, &[])
        ),
        (0, 3)
    );
    let before = (kv.replica_free_huge_pages(0), kv.replica_free_huge_pages(1));
    // A running request takes pages from its own replica only.
    let busy = prompt(51, 4, 1);
    let mut a = admit(&busy, 2, 80);
    a.replica = 1;
    kv.ask_and_admit(&a).expect("admit");
    assert_eq!(kv.replica_free_huge_pages(0), before.0);
    assert!(kv.replica_free_huge_pages(1) < before.1);
}

/// An import's placement estimate is what admitting it leaves: claiming a
/// resident prefix cached in otherwise idle huge pages takes those huge
/// pages out of the free supply, as admission's own accounting counts it.
/// `busy` is a running row's prompt, sharing the first turn's prefix or not.
fn placement_matches_admission(busy: &[u32], reuse: bool) {
    let transfer = Arc::new(PartialImport::suffix());
    let kv = after_first_turn(&spec(), 5, &transfer);
    kv.ask_and_admit(&admit(busy, 5, busy.len() as u32))
        .expect("admit the running row");
    let second = prompt(1, 8, 5);
    let through = second.len() as u32 - 1;
    let predicted = kv.import_placement(0, &second, &[], None, through, reuse);
    let wide: Vec<i64> = second.iter().map(|&t| i64::from(t)).collect();
    let keys = page_hash::hash_pages_with_media(&wide, PAGE, &[]);
    assert_eq!(
        kv.import_placement(0, &second, &[], Some(&keys), through, reuse),
        predicted,
        "the prompt's keys answer as its tokens"
    );
    let reused = start(&kv, 2, &second, reuse);
    assert_eq!(predicted.hit_pages * PAGE as u32, reused);
    assert_eq!(
        kv.replica_free_huge_pages(0),
        predicted.free_huge_pages,
        "reuse {reuse}: the estimate is what admission left"
    );
    invariants(&kv);
}

#[test]
fn import_placement_charges_a_cached_prefix_it_claims() {
    placement_matches_admission(&prompt(9, 6, 0), true);
}

#[test]
fn import_placement_matches_admission_without_reuse() {
    placement_matches_admission(&prompt(9, 6, 0), false);
}

#[test]
fn import_placement_matches_admission_beside_a_row_holding_the_prefix() {
    placement_matches_admission(&prompt(1, 7, 0), true);
}

/// A reset clears every replica's prefix cache, not just the first.
#[test]
fn reset_prefix_cache_clears_every_replica() {
    let kv = dp2();
    kv.set_cross_replica_prefix_copy(false);
    let t = prompt(40, 3, 1);
    warm(&kv, 0, 1, &t, 48);
    warm(&kv, 1, 2, &t, 48);
    assert_eq!(kv.resident_prefix_pages(0, &t, &[]), 3);
    assert_eq!(kv.resident_prefix_pages(1, &t, &[]), 3);
    assert!(kv.reset_prefix_cache() > 0);
    assert_eq!(kv.resident_prefix_pages(0, &t, &[]), 0);
    assert_eq!(kv.resident_prefix_pages(1, &t, &[]), 0);
}

#[test]
#[should_panic(expected = "one DP replica")]
fn a_batch_mixing_replicas_must_use_build_step_for() {
    let kv = dp2();
    let (t1, t2) = (prompt(8, 2, 1), prompt(9, 2, 1));
    let mut a = admit(&t1, 1, 32);
    kv.ask_and_admit(&a).unwrap();
    a = admit(&t2, 2, 32);
    a.replica = 1;
    kv.ask_and_admit(&a).unwrap();
    let row = |id| BatchRow {
        id: RequestId(id),
        cache_len: 0,
        query_len: 32,
        phase: StepPhase::Prefill,
        speculative: false,
        discarded_tail: 0,
    };
    kv.build_step(&BatchView {
        forward: 1,
        rows: &[row(1), row(2)],
        pad_to: 2,
        decode_width: 1,
    });
}

// ---- the tier seam ----------------------------------------------------------

/// A tier over a fresh [`MemStore`] for a cache of `leaves` leaves.
fn mem_tier(store: MemStore, leaves: usize) -> Arc<LeafTier<MemStore>> {
    Arc::new(LeafTier::new(store, vec![true; leaves]))
}

/// The `(leaf, page index)` of each block `tier` was asked to save, for a
/// request over `tokens`.
fn saved_pages(tier: &LeafTier<MemStore>, tokens: &[u32]) -> Vec<(u16, u32)> {
    let i64s: Vec<i64> = tokens.iter().map(|x| i64::from(*x)).collect();
    let keys = page_hash::hash_pages_with_media(&i64s, PAGE, &[]);
    let mut out: Vec<(u16, u32)> = tier
        .store()
        .saves
        .lock()
        .unwrap()
        .iter()
        .map(|(_, leaf, h, _)| {
            let i = keys
                .iter()
                .position(|k| k.as_u64() == *h)
                .expect("a key of the request");
            (leaf.0, u32::try_from(i).expect("fits"))
        })
        .collect();
    out.sort_unstable();
    out
}

/// A prefix cache reset reaches the attached tier, so the next request does
/// not reload from the tier what the reset dropped from the device.
#[test]
fn reset_prefix_cache_clears_the_attached_tier() {
    let ts = TestSpec::new().full("kv", 1).max_batch(3);
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60));
    let tier = mem_tier(
        MemStore {
            clears_on_reset: true,
            ..MemStore::default()
        },
        1,
    );
    tier.store().hold(PoolLeaf(0), [7]);
    kv.attach_tier(tier.clone());
    kv.reset_prefix_cache();
    assert!(tier.store().blocks.lock().unwrap().is_empty());
}

/// `attach_tier` reads whether the tier holds recurrent state and tells the
/// pool: the default backend (dKV) is never asked about a rung, one that says
/// it holds them is asked about every depth that can carry one.
#[test]
fn attach_tier_tells_the_pool_whether_it_holds_recurrent_state() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(3);
    let t = prompt(3, 4, 0);
    let asked = |holds_rungs: bool| -> Vec<u16> {
        let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60));
        kv.attach_tier(mem_tier(
            MemStore {
                rungs: if holds_rungs {
                    RungSaves::Every
                } else {
                    RungSaves::None
                },
                ..MemStore::default()
            },
            3,
        ));
        let mut leaves: Vec<u16> = kv
            .with_engine(0, |e| e.tier_query(&e.keys_of(&t, &[]), t.len()).asks)
            .into_iter()
            .map(|a| a.leaf.0)
            .collect();
        leaves.sort_unstable();
        leaves
    };
    assert_eq!(asked(false), vec![0], "dKV holds no rungs");
    assert_eq!(asked(true), vec![0, 1, 2], "every leaf is asked");
}

/// `prefix_depths` answers what its pieces answer separately — the
/// replica's walk, the union-aware start and the request's answered tier
/// lookup, capped like the resident run — across the pool states a queued
/// prompt's steps see: nothing cached, the prefix local, its tier lookup
/// answered, and the local copy gone.
#[test]
fn tiered_prefix_depths_match_the_separate_walks() {
    let t = prompt(11, 3, 0);
    let check = |kv: &UnifiedKvCache, id: u64, tier: bool| {
        let (depths, separate, tier_run) = depths_and_pieces(kv, &admit(&t, id, 64), tier);
        assert_eq!(depths, Some(separate));
        (depths, tier_run)
    };

    // Nothing cached, no lookup asked.
    let kv = cache(40);
    kv.attach_tier(Arc::new(LeafTier::new(
        ScriptedStore::default(),
        vec![true, true],
    )));
    check(&kv, 2, false);

    // The prefix is local, and request 2's lookup has answered.
    kv.ask_and_admit(&admit(&t, 1, 64)).expect("admit");
    prefill(&kv, 1, &t, 64, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    kv.poll();
    check(&kv, 2, false);
    let (depths, tier_run) = check(&kv, 2, true);
    assert!(tier_run.is_some(), "the tier answers");
    assert!(
        depths.is_some_and(|(_, start)| start > 0),
        "the start counts the hit"
    );

    // The local copy is gone; only the tier holds the prefix.
    kv.reset_prefix_cache();
    check(&kv, 3, false);
    check(&kv, 3, true);
}

/// With cross-replica copies on, `prefix_depths`'s `start` counts the pages
/// a peer replica holds — the union-aware answer — while `local` stays this
/// replica's own run, before and after the admission that pins the peer
/// copy.
#[test]
fn tiered_prefix_depths_start_counts_peer_pages_local_stays_local() {
    let ts = spec();
    let mut s = ts.spec();
    s.dp_degree = 2;
    let (kv, _rt) = allocated(s, ts.pool_bytes(60));
    let t = prompt(11, 3, 5);

    // Replica 1 computes the prompt and finishes: its pages stay cached there.
    let to = t.len() as u32;
    kv.ask_and_admit(&KvAdmit {
        id: RequestId(1),
        tokens: &t,
        media: &[],
        through: 64,
        replica: 1,
        hint: None,
    })
    .expect("admit");
    kv.grow(RequestId(1), to, 0).expect("grow");
    let _ = kv.build_step_for(
        1,
        &BatchView {
            forward: 1,
            rows: &[BatchRow {
                id: RequestId(1),
                cache_len: 0,
                query_len: to,
                phase: StepPhase::Prefill,
                speculative: false,
                discarded_tail: 0,
            }],
            pad_to: 1,
            decode_width: 1,
        },
    );
    kv.commit(RequestId(1), &t, to, CommitPhase::Retired { forward: 1 });
    drop(kv.release(RequestId(1), KvRelease::Finish));

    // Replica 0 holds nothing of the prefix; its peer holds all of it.
    assert_eq!(kv.resident_prefix_pages(0, &t, &[]), 0);
    let (depths, separate, _) = depths_and_pieces(&kv, &admit(&t, 2, 64), false);
    assert_eq!(separate, (0, 3));
    assert_eq!(
        depths,
        Some((0, 3)),
        "start is the union over replicas, local the own run"
    );

    // The admission that pins the peer copy lands its pages on this
    // replica, so its own run covers the whole prefix. `local` is pinned so
    // the tuple cannot pass with its two depths swapped.
    kv.ask_and_admit(&admit(&t, 2, 64)).expect("admit");
    assert_eq!(
        kv.resident_prefix_pages(0, &t, &[]),
        3,
        "the admission copied the peer's pages onto this replica"
    );
    let (depths, _, _) = depths_and_pieces(&kv, &admit(&t, 3, 64), false);
    assert_eq!(depths, Some((3, 3)));
}

/// With both a peer copy and an answered tier lookup, `start` is the deeper
/// of the two: the tier's run when it reaches past the peer's pages, the
/// peer's union when it reaches past the tier's.
#[test]
fn tiered_prefix_depths_start_is_the_deeper_of_peer_and_tier() {
    let ts = spec();
    let mut s = ts.spec();
    s.dp_degree = 2;
    let t = prompt(11, 3, 5);
    let t_mid = prompt(11, 2, 5);
    let i64s: Vec<i64> = t.iter().map(|x| i64::from(*x)).collect();
    let keys = page_hash::hash_pages_with_media(&i64s, PAGE, &[]);

    // A tier holding `of` of `t`'s pages on every leaf.
    let tier_holding = |of: usize| {
        let store = ScriptedStore::default();
        {
            let mut resident = store.resident.lock().unwrap();
            for leaf in 0..2u16 {
                for key in &keys[..of] {
                    resident.insert((leaf, key.as_u64()));
                }
            }
        }
        Arc::new(LeafTier::new(store, vec![true, true]))
    };
    // Replica 1 computes `tokens` and finishes: its pages stay cached there.
    let run_on_peer = |kv: &UnifiedKvCache, id: u64, tokens: &[u32]| {
        kv.ask_and_admit(&KvAdmit {
            id: RequestId(id),
            tokens,
            media: &[],
            through: 64,
            replica: 1,
            hint: None,
        })
        .expect("admit");
        prefill(kv, id, tokens, tokens.len() as u32, 1);
        drop(kv.release(RequestId(id), KvRelease::Finish));
    };

    // The tier reaches past the peer: replica 1 holds only `t_mid`'s two
    // pages, the tier all three.
    let (kv, _rt) = allocated(s.clone(), ts.pool_bytes(60));
    run_on_peer(&kv, 1, &t_mid);
    kv.attach_tier(tier_holding(3));
    let (depths, _, tier_run) = depths_and_pieces(&kv, &admit(&t, 2, 64), true);
    assert_eq!(tier_run, Some(3));
    assert_eq!(
        depths,
        Some((0, 3)),
        "the tier's deeper run wins over the peer's two pages"
    );

    // The peer reaches past the tier: replica 1 holds all three pages, the
    // tier only two.
    let (kv, _rt) = allocated(s, ts.pool_bytes(60));
    run_on_peer(&kv, 1, &t);
    kv.attach_tier(tier_holding(2));
    let (depths, _, tier_run) = depths_and_pieces(&kv, &admit(&t, 2, 64), true);
    assert_eq!(tier_run, Some(2));
    assert_eq!(
        depths,
        Some((0, 3)),
        "the peer's deeper union wins over the tier's two pages"
    );
}

/// `mach.kv.tier_bytes` counts what a save post landed, not what it was
/// asked for: a tier that refuses the post moves nothing, so nothing is
/// counted, while one that takes the pages counts their bytes.
#[test]
fn tier_save_bytes_count_only_what_a_post_lands() {
    let t = prompt(11, 4, 3);
    let counted = |refuse: bool| -> u64 {
        let kv = cache(40);
        kv.attach_tier(mem_tier(
            MemStore {
                refuse_saves: refuse,
                ..MemStore::default()
            },
            2,
        ));
        kv.ask_and_admit(&admit(&t, 1, 64)).expect("admit");
        prefill(&kv, 1, &t, 64, 1);
        drop(kv.release(RequestId(1), KvRelease::Finish));
        kv.flush_saves();
        kv.poll();
        kv.stats().tier_saved_bytes
    };
    assert_eq!(counted(true), 0, "a refused post lands nothing");
    assert!(
        counted(false) > 0,
        "a save the tier took counts its bytes once it lands"
    );
}

#[test]
fn saved_pages_come_back_through_the_tier() {
    let kv = cache(40);
    let tier = mem_tier(MemStore::default(), 2);
    kv.attach_tier(tier.clone());
    let t = prompt(11, 4, 3);
    kv.ask_and_admit(&admit(&t, 1, 64)).expect("admit");
    prefill(&kv, 1, &t, 64, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    assert!(
        !tier.store().saves.lock().unwrap().is_empty(),
        "committed pages are saved write-through"
    );
    // The saves complete, then the local cache is dropped.
    assert!(kv.poll().landed.is_empty());
    kv.reset_prefix_cache();
    // The second admission finds the pages in the tier and plans a load.
    let a = kv
        .ask_and_admit(&admit(&t, 2, 64))
        .expect("admit from tier");
    let load = a.load.expect("a tier hit plans a load");
    assert!(a.cached_tokens > 0 && !load.items.is_empty());
    assert_eq!(tier.store().loads.lock().unwrap().len(), 1);
    assert_eq!(
        kv.grow(RequestId(2), 80, 0),
        Err(KvGrowError::Loading(RequestId(2))),
        "a loading request cannot grow"
    );
    let ev = kv.poll();
    assert_eq!(ev.landed, vec![RequestId(2)]);
    kv.grow(RequestId(2), 80, a.cached_tokens)
        .expect("active after the load lands");
}

#[test]
fn a_request_hint_reaches_the_tier_lookup_and_its_load() {
    let kv = cache(40);
    let tier = mem_tier(MemStore::default(), 2);
    kv.attach_tier(tier.clone());
    let t = prompt(14, 4, 3);
    kv.ask_and_admit(&admit(&t, 1, 64)).expect("admit");
    prefill(&kv, 1, &t, 64, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    kv.poll();
    kv.reset_prefix_cache();
    tier.store().hints.lock().unwrap().clear();

    let hint = b"peer-7".to_vec();
    let hinted = KvAdmit {
        hint: Some(&hint),
        ..admit(&t, 2, 64)
    };
    let a = kv.ask_and_admit(&hinted).expect("admit from tier");
    assert!(a.load.is_some(), "the hinted lookup found the saved pages");
    assert_eq!(
        *tier.store().hints.lock().unwrap(),
        vec![("lookup", Some(hint.clone())), ("load", Some(hint))],
        "the hint rides the lookup and the load of its own request"
    );

    // A request without a hint reaches the same entry points unhinted.
    drop(kv.release(RequestId(2), KvRelease::Cancel));
    kv.poll();
    kv.reset_prefix_cache();
    tier.store().hints.lock().unwrap().clear();
    kv.ask_and_admit(&admit(&t, 3, 64)).expect("admit");
    assert!(
        tier.store()
            .hints
            .lock()
            .unwrap()
            .iter()
            .all(|(_, h)| h.is_none()),
        "no hint, no hint on the wire"
    );
}

#[test]
fn a_detached_tier_never_saves_and_always_misses() {
    let kv = cache(40);
    let tier = mem_tier(MemStore::default(), 2);
    kv.attach_tier(tier.clone());
    kv.detach_tier();
    let t = prompt(12, 3, 1);
    kv.ask_and_admit(&admit(&t, 1, 48)).expect("admit");
    prefill(&kv, 1, &t, 48, 1);
    kv.flush_saves();
    assert!(tier.store().saves.lock().unwrap().is_empty());
}

/// A transfer whose state the test sets.
type Wire = Arc<Mutex<HandleState>>;

struct ScriptedHandle(Wire);

impl StoreHandle for ScriptedHandle {
    fn poll(&mut self) -> HandleState {
        *self.0.lock().unwrap()
    }
}

/// A `LeafStore` whose saves land at once and whose loads wait on the test.
#[derive(Default)]
struct ScriptedStore {
    resident: Mutex<HashSet<(u16, u64)>>,
    loads: Mutex<Vec<Wire>>,
}

impl ScriptedStore {
    fn set_loads(&self, state: HandleState) {
        for w in self.loads.lock().unwrap().iter() {
            *w.lock().unwrap() = state;
        }
    }
}

impl ScriptedStore {
    fn lookup(&self, _replica: u32, leaf: PoolLeaf, hashes: &[u64]) -> Vec<bool> {
        let resident = self.resident.lock().unwrap();
        hashes
            .iter()
            .map(|h| resident.contains(&(leaf.0, *h)))
            .collect()
    }

    fn post_load(
        &self,
        _replica: u32,
        _leaf: PoolLeaf,
        _hashes: &[u64],
        _dst: &[u32],
    ) -> Box<dyn StoreHandle> {
        let wire = Arc::new(Mutex::new(HandleState::Pending));
        self.loads.lock().unwrap().push(Arc::clone(&wire));
        Box::new(ScriptedHandle(wire))
    }
}

impl LeafStore for ScriptedStore {
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[engine_kv::LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        asks.iter()
            .map(|ask| Some(self.lookup(replica, ask.leaf, ask.hashes)))
            .collect()
    }

    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[engine_kv::LeafPost<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn engine_kv::StoreHandle>, engine_kv::PostFailure>> {
        engine_kv::post_leaves_in_turn(loads, |load| {
            Ok(self.post_load(replica, load.leaf, load.hashes, load.dst))
        })
    }

    fn post_save(
        &self,
        _replica: u32,
        leaf: PoolLeaf,
        hashes: &[u64],
        _src: &[u32],
        _placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        self.resident
            .lock()
            .unwrap()
            .extend(hashes.iter().map(|h| (leaf.0, *h)));
        Ok(Box::new(ScriptedHandle(Arc::new(Mutex::new(
            HandleState::Landed,
        )))))
    }
}

/// A cache over a `LeafTier` whose store holds `t`'s pages and not the
/// device, with request 2's load of them posted and pending. Returns the
/// pages held before that admission.
fn loading_from_a_leaf_tier(t: &[u32]) -> (UnifiedKvCache, Arc<LeafTier<ScriptedStore>>, u64) {
    let kv = cache(40);
    let tier = Arc::new(LeafTier::new(ScriptedStore::default(), vec![true, true]));
    kv.attach_tier(tier.clone());
    kv.ask_and_admit(&admit(t, 1, 64)).expect("admit");
    prefill(&kv, 1, t, 64, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    kv.poll();
    kv.reset_prefix_cache();
    let base = active(&kv);
    let a = kv
        .ask_and_admit(&admit(t, 2, 64))
        .expect("admit from the tier");
    assert!(a.load.is_some() && a.cached_tokens > 0);
    assert_eq!(tier.in_flight().0, 1);
    (kv, tier, base)
}

/// A store whose lookups answer only once their gate opens, and which counts
/// the synchronous lookups made on it: an admission that blocks on the
/// engine thread shows up as one.
#[derive(Default)]
struct GatedStore {
    inner: ScriptedStore,
    sync_lookups: std::sync::atomic::AtomicUsize,
}

impl GatedStore {
    fn sync_lookup_count(&self) -> usize {
        self.sync_lookups.load(std::sync::atomic::Ordering::Acquire)
    }
}

/// [`GatedStore`]'s unanswered lookup: its answer is computed at once but
/// handed out only once the gate opens, and a wait that outlasts the test's
/// patience fails it rather than hanging.
struct GatedLookup {
    gate: std::sync::atomic::AtomicBool,
    masks: Vec<Option<Vec<bool>>>,
}

impl engine_kv::PendingLookup for GatedLookup {
    fn ready(&self) -> bool {
        self.gate.load(std::sync::atomic::Ordering::Acquire)
    }

    fn wait(self: Box<Self>) -> Vec<Option<Vec<bool>>> {
        for _ in 0..2_000 {
            if self.gate.load(std::sync::atomic::Ordering::Acquire) {
                return self.masks;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("an admission waited on an answer it was given up on");
    }
}

impl GatedStore {
    fn lookup(&self, replica: u32, leaf: PoolLeaf, hashes: &[u64]) -> Vec<bool> {
        self.sync_lookups
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.inner.lookup(replica, leaf, hashes)
    }

    fn post_load(
        &self,
        replica: u32,
        leaf: PoolLeaf,
        hashes: &[u64],
        dst: &[u32],
    ) -> Box<dyn StoreHandle> {
        self.inner.post_load(replica, leaf, hashes, dst)
    }
}

impl LeafStore for GatedStore {
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[engine_kv::LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        asks.iter()
            .map(|ask| Some(self.lookup(replica, ask.leaf, ask.hashes)))
            .collect()
    }

    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[engine_kv::LeafPost<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn engine_kv::StoreHandle>, engine_kv::PostFailure>> {
        engine_kv::post_leaves_in_turn(loads, |load| {
            Ok(self.post_load(replica, load.leaf, load.hashes, load.dst))
        })
    }

    fn prefetch_leaves(
        &self,
        replica: u32,
        asks: &[engine_kv::LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Box<dyn engine_kv::PendingLookup> {
        let masks = asks
            .iter()
            .map(|ask| Some(self.inner.lookup(replica, ask.leaf, ask.hashes)))
            .collect();
        Box::new(GatedLookup {
            gate: std::sync::atomic::AtomicBool::new(false),
            masks,
        })
    }

    fn post_save(
        &self,
        replica: u32,
        leaf: PoolLeaf,
        hashes: &[u64],
        src: &[u32],
        placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        self.inner
            .post_save(replica, leaf, hashes, src, placement_keys)
    }
}

/// A cache over a [`GatedStore`] primed with `t`'s pages, whose lookups stay
/// unanswered until the test says otherwise. The tier reads `clock`, an
/// offset in milliseconds the test moves past a lookup's deadline.
fn gated_tier(t: &[u32], clock: Arc<AtomicU64>) -> (UnifiedKvCache, Arc<LeafTier<GatedStore>>) {
    let kv = cache(40);
    let epoch = Instant::now();
    let tier = Arc::new(
        LeafTier::new(GatedStore::default(), vec![true, true]).with_clock(Box::new(move || {
            epoch + Duration::from_millis(clock.load(Ordering::Relaxed))
        })),
    );
    kv.attach_tier(tier.clone());
    kv.admit(&admit(t, 1, 64)).expect("admit");
    prefill(&kv, 1, t, 64, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    kv.poll();
    kv.reset_prefix_cache();
    (kv, tier)
}

/// A lookup that never answers is given up on past its deadline, as MAX
/// gives up on one past `_CONNECTOR_LOOKUP_TIMEOUT_S`: it no longer holds its
/// request, and the admission is served as a miss with no synchronous lookup
/// on the engine thread, even though the store holds the pages.
#[test]
fn a_lookup_past_its_deadline_is_served_as_a_miss() {
    let t = prompt(15, 4, 3);
    let clock = Arc::new(AtomicU64::new(0));
    let (kv, tier) = gated_tier(&t, Arc::clone(&clock));
    let views = enqueue(&kv, &admit(&t, 2, 64));
    assert!(views.tier(RequestId(2)).is_some(), "a lookup");
    assert!(views.cordoned(RequestId(2)), "the lookup has not answered");
    clock.store(PAST_DEADLINE_MS, Ordering::Relaxed);
    assert!(
        !views.cordoned(RequestId(2)),
        "a lookup past its deadline no longer holds its request"
    );
    drop(views);
    let (a, _) = kv
        .try_admit(&admit(&t, 2, 64), &KvAdmitCtx::default())
        .expect("admit as a miss");
    assert_eq!(a.cached_tokens, 0, "the request is served as a miss");
    assert!(a.load.is_none(), "nothing to load from a miss");
    assert_eq!(
        tier.store().sync_lookup_count(),
        0,
        "no synchronous lookup ran on the engine thread"
    );
    assert_eq!(kv.stats().tier_lookups_given_up, 1);
}

/// A lookup answered for one replica answers nothing on another: the
/// request admits there as a miss, with no lookup on the engine thread.
#[test]
fn a_lookup_of_another_replica_is_served_as_a_miss() {
    let t = prompt(15, 4, 3);
    let kv = dp2();
    let tier = Arc::new(LeafTier::new(GatedStore::default(), vec![true, true]));
    kv.attach_tier(tier.clone());
    // Prime the store with the pages, so a blocking lookup would find them.
    kv.admit(&admit(&t, 1, 64)).expect("admit");
    prefill(&kv, 1, &t, 64, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    kv.poll();
    kv.reset_prefix_cache();
    let views = enqueue(&kv, &admit(&t, 2, 64));
    assert!(views.tier(RequestId(2)).is_some(), "a lookup");
    drop(views);
    let rebound = KvAdmit {
        replica: 1,
        ..admit(&t, 2, 64)
    };
    let (a, _) = kv
        .try_admit(&rebound, &KvAdmitCtx::default())
        .expect("admit as a miss");
    assert_eq!(a.cached_tokens, 0, "the request is served as a miss");
    assert!(a.load.is_none());
    assert_eq!(
        tier.store().sync_lookup_count(),
        0,
        "no synchronous lookup ran on the engine thread"
    );
}

/// A doomed load rolls its request back on the next poll, long before the
/// cordon deadline, and its landing pages stay held until the handle is
/// terminal, then free once.
#[test]
fn a_doomed_leaf_tier_load_rolls_its_request_back_on_the_next_poll() {
    let t = prompt(15, 4, 3);
    let (kv, tier, base) = loading_from_a_leaf_tier(&t);
    let loading = active(&kv);
    tier.store().set_loads(HandleState::Doomed);
    let ev = kv.poll();
    assert_eq!(ev.failed, vec![(RequestId(2), 0)], "rolled back at once");
    assert!(ev.landed.is_empty());
    assert_eq!(tier.in_flight().0, 1, "the handle is still polled");
    assert_eq!(active(&kv), loading, "the landing pages stay pinned");
    let ev = kv.poll();
    assert!(
        ev.failed.is_empty() && ev.landed.is_empty(),
        "no second rollback"
    );
    tier.store().set_loads(HandleState::Failed);
    let ev = kv.poll();
    assert!(ev.failed.is_empty() && ev.landed.is_empty());
    assert_eq!(tier.in_flight(), (0, 0));
    let freed = active(&kv);
    assert!(
        freed < loading,
        "the terminal report frees the landing pages"
    );
    kv.poll();
    assert_eq!(active(&kv), freed, "a later poll frees nothing more");
    drop(kv.release(RequestId(2), KvRelease::Finish));
    assert_eq!(active(&kv), base);
}

/// A doomed load whose bytes later land frees its pages once and publishes
/// nothing, so the next request with the prompt loads it from the tier again.
#[test]
fn a_doomed_leaf_tier_load_that_later_lands_publishes_nothing() {
    let t = prompt(16, 4, 3);
    let (kv, tier, base) = loading_from_a_leaf_tier(&t);
    tier.store().set_loads(HandleState::Doomed);
    assert_eq!(kv.poll().failed, vec![(RequestId(2), 0)]);
    tier.store().set_loads(HandleState::Landed);
    let ev = kv.poll();
    assert!(ev.landed.is_empty(), "the rolled-back request is not told");
    assert!(ev.failed.is_empty());
    assert_eq!(tier.in_flight(), (0, 0));
    drop(kv.release(RequestId(2), KvRelease::Cancel));
    assert_eq!(active(&kv), base, "every landing page freed");
    let local = kv.stats().prefix_hit_tokens_local;
    let a = kv.ask_and_admit(&admit(&t, 3, 64)).expect("admit");
    assert!(a.load.is_some(), "the doomed bytes were never published");
    assert_eq!(kv.stats().prefix_hit_tokens_local, local);
}

/// The cache of a 52-layer hybrid of a 512-token window group and a full
/// group on 128-token pages, 512 tokens of context and four seats, with the
/// GPU vision cache's 5,120-wide bf16 rows when `images`.
fn window_hybrid_cache(images: bool) -> UnifiedKvCache {
    let bounds = LayoutBounds {
        image_row_bytes: images.then_some(5_120 * 2),
        ..LayoutBounds::for_test(512, 4)
    };
    UnifiedKvCache::from_layout(&window_hybrid_layout(), &bounds, 1 << 40, TEST_SM_COUNT).unwrap()
}

fn window_hybrid_layout() -> KVCacheLayout {
    test_support::kv_layout(128, &[(43, Some(512)), (9, None)])
}

/// A ring group beside a private window lays out: the ring is a scratch leaf
/// that no hit rebuilds, so only the window's leaf is request-private.
#[test]
fn a_ring_beside_a_private_window_lays_out() {
    let mut layout = window_hybrid_layout();
    let KVCache::Mha(window) = &mut layout.caches[0] else {
        unreachable!("the hybrid holds MHA caches")
    };
    window.leaves[0].request_private = true;
    let mut ring = test_support::mha("g2", 9);
    ring.slots_per_page = 8;
    ring.scratch = true;
    ring.leaves[0].leaf_id = "g2.ring".into();
    ring.leaves[0].group = KVPoolGroup::Scratch;
    ring.leaves[0].bytes_per_page = 2 * 9 * 8 * 8 * 128 * 2;
    layout.caches.push(KVCache::Mha(ring));
    let bounds = LayoutBounds::for_test(512, 4);
    let private: Vec<bool> = (layout.caches.iter())
        .flat_map(KVCache::leaves)
        .map(|leaf| leaf.request_private)
        .collect();
    assert_eq!(private, [true, false, false]);
    UnifiedKvCache::from_layout(&layout, &bounds, 1 << 40, TEST_SM_COUNT)
        .expect("a ring beside a private window lays out");
}

/// The image index through the manager: a run with the GPU vision cache on
/// allocates an image's own pages, a second request claims the same pages
/// once written, and the layout names where each row lives. A run without
/// the leaf answers nothing.
#[test]
fn image_holds_and_layout_run_through_the_manager() {
    let kv = window_hybrid_cache(true);
    let t = prompt(1, 1, 0);
    kv.ask_and_admit(&admit(&t, 1, 16)).expect("admit");
    // 300 rows over pages of up to 128 rows: three little pages, not written
    // yet.
    let hold = kv
        .image_alloc(RequestId(1), 7, 300)
        .expect("the leaf holds the image");
    assert_eq!(hold.pages.len(), 3);
    assert!(!hold.ready);
    kv.image_ready(RequestId(1), 7);
    kv.ask_and_admit(&admit(&t, 2, 16)).expect("admit");
    let claimed = kv.image_claim(RequestId(2), 7, 300).expect("claimed");
    assert_eq!(claimed.pages, hold.pages);
    assert!(claimed.ready);
    let l = kv.image_layout().expect("the embedding leaf's layout");
    assert_eq!(kv.leaf_bindings()[l.leaf.index()].name, "img.embed");
    assert!((101..=128).contains(&l.rows_per_device), "{l:?}");
    assert!(u64::from(l.rows_per_device) * 10_240 <= l.stride_bytes);
    assert_eq!(l.devices, 1);

    // The switch off: no leaf, so no holds and no layout.
    let off = window_hybrid_cache(false);
    off.admit(&admit(&t, 1, 16)).expect("admit");
    assert_eq!(off.image_alloc(RequestId(1), 7, 300), None);
    assert_eq!(off.image_claim(RequestId(1), 7, 300), None);
    assert_eq!(off.image_layout(), None);
}

/// Retain through the manager drops the images the keep list does not name
/// and leaves the named one held, and an unknown request is a no-op.
#[test]
fn image_retain_through_the_manager_drops_the_unnamed_keys() {
    let kv = window_hybrid_cache(true);
    let t = prompt(1, 1, 0);
    kv.ask_and_admit(&admit(&t, 1, 16)).expect("admit");
    let a = kv
        .image_alloc(RequestId(1), 7, 300)
        .expect("the leaf holds the image");
    let b = kv
        .image_alloc(RequestId(1), 9, 300)
        .expect("the leaf holds the image");
    kv.image_ready(RequestId(1), 7);
    kv.image_ready(RequestId(1), 9);
    let leaf = kv.image_layout().expect("the embedding leaf's layout").leaf;
    let active_evictable = |kv: &UnifiedKvCache| {
        let l = &kv.stats().leaves[leaf.index()];
        (l.active, l.evictable)
    };
    assert_eq!(active_evictable(&kv), (6, 0));
    kv.image_retain(RequestId(1), &[9]);
    // A's pages cache through their link, B's stay held.
    assert_eq!(active_evictable(&kv), (3, 3));
    let again = kv.image_claim(RequestId(1), 9, 300).expect("claim");
    assert_eq!(again.pages, b.pages);
    assert!(again.ready);
    assert_eq!(a.pages.len(), 3);
    // An unknown request is a no-op, as release treats one.
    kv.image_retain(RequestId(42), &[]);
    assert_eq!(active_evictable(&kv), (3, 3));
}

/// A prompt chunk that a mixed verify widens by its drafts still lands the
/// prompt-end rung at the chunk's end: its state stops before the drafts.
#[test]
fn a_prompt_chunk_widened_by_drafts_lands_its_rung_at_the_chunk_end() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(3);
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60));
    let t = prompt(13, 3, 4);
    let chunk = 3 * PAGE as u32;
    let drafts = 3;
    kv.ask_and_admit(&admit(&t, 1, 52)).expect("admit");
    kv.grow(RequestId(1), chunk + drafts, 0).expect("grow");
    kv.build_step(&BatchView {
        forward: 1,
        rows: &[BatchRow {
            id: RequestId(1),
            cache_len: 0,
            query_len: chunk + drafts,
            phase: StepPhase::Prefill,
            speculative: false,
            discarded_tail: drafts,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    kv.commit(RequestId(1), &t, chunk, CommitPhase::Retired { forward: 1 });
    assert_eq!(kv.stats().rungs_published, 1);
}

/// The rung of a prompt chunk a mixed verify widened by its drafts saves to a
/// tier that holds recurrent state at the chunk end, and a later request
/// reloads it and resumes from there.
#[test]
fn a_widened_chunks_rung_round_trips_through_the_tier_at_the_chunk_end() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(3);
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60));
    let tier = mem_tier(
        MemStore {
            rungs: RungSaves::Every,
            ..MemStore::default()
        },
        3,
    );
    kv.attach_tier(tier.clone());
    let t = prompt(19, 3, 4);
    let chunk = 3 * PAGE as u32;
    let drafts = 3;
    kv.ask_and_admit(&admit(&t, 1, 52)).expect("admit");
    kv.grow(RequestId(1), chunk + drafts, 0).expect("grow");
    kv.build_step(&BatchView {
        forward: 1,
        rows: &[BatchRow {
            id: RequestId(1),
            cache_len: 0,
            query_len: chunk + drafts,
            phase: StepPhase::Prefill,
            speculative: false,
            discarded_tail: drafts,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    kv.commit(RequestId(1), &t, chunk, CommitPhase::Retired { forward: 1 });
    kv.flush_saves();
    kv.poll();
    let rungs: Vec<(u16, u32)> = saved_pages(&tier, &t)
        .into_iter()
        .filter(|(leaf, _)| *leaf != 0)
        .collect();
    assert_eq!(
        rungs,
        vec![(1, 2), (2, 2)],
        "one rung page per coupled leaf"
    );

    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    kv.poll();
    kv.reset_prefix_cache();
    let a = kv
        .ask_and_admit(&admit(&t, 2, 52))
        .expect("admit from the tier");
    assert_eq!(a.cached_tokens, chunk);
    let load = a.load.expect("the rung loads");
    let mut loaded: Vec<(u16, u32)> = load
        .items
        .iter()
        .filter(|i| i.leaf != LeafId(0))
        .map(|i| (i.leaf.0, i.page_index))
        .collect();
    loaded.sort_unstable();
    assert_eq!(loaded, vec![(1, 2), (2, 2)]);
    assert_eq!(kv.poll().landed, vec![RequestId(2)]);
    kv.grow(RequestId(2), 52, a.cached_tokens)
        .expect("the recurrence resumes from the rung");
    assert_eq!(kv.stats().rungs_restored, 1);
}

/// A later chunk of a cached prefill, widened by its drafts, lands its rung
/// at its own end: the tier saves both coupled pages there.
#[test]
fn a_later_widened_chunk_lands_its_rung_at_its_end() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(3);
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60));
    let tier = mem_tier(
        MemStore {
            rungs: RungSaves::Every,
            ..MemStore::default()
        },
        3,
    );
    kv.attach_tier(tier.clone());
    let t = prompt(23, 3, 4);
    let first = 2 * PAGE as u32;
    let chunk = PAGE as u32;
    let drafts = 3;
    kv.ask_and_admit(&admit(&t, 1, 52)).expect("admit");
    let step = |forward: u64, cache_len: u32, query_len: u32, discarded_tail: u32| {
        kv.grow(RequestId(1), cache_len + query_len, 0)
            .expect("grow");
        kv.build_step(&BatchView {
            forward,
            rows: &[BatchRow {
                id: RequestId(1),
                cache_len,
                query_len,
                phase: StepPhase::Prefill,
                speculative: false,
                discarded_tail,
            }],
            pad_to: 1,
            decode_width: 1,
        });
        kv.commit(
            RequestId(1),
            &t,
            cache_len + query_len - discarded_tail,
            CommitPhase::Retired { forward },
        );
    };
    step(1, 0, first, 0);
    kv.flush_saves();
    kv.poll();
    tier.store().saves.lock().unwrap().clear();
    step(2, first, chunk + drafts, drafts);
    kv.flush_saves();
    kv.poll();
    let rungs: Vec<(u16, u32)> = saved_pages(&tier, &t)
        .into_iter()
        .filter(|(leaf, _)| *leaf != 0)
        .collect();
    assert_eq!(rungs, vec![(1, 2), (2, 2)], "the rung at the chunk's end");
}

/// A prefix hit lands on the rung a mixed verify's widened chunk published:
/// the second request restores the state at the chunk end.
#[test]
fn a_prefix_hit_restores_the_rung_a_mixed_chunk_published() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(3);
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60));
    let t = prompt(13, 3, 4);
    let chunk = 3 * PAGE as u32;
    let drafts = 3;
    kv.ask_and_admit(&admit(&t, 1, 52)).expect("admit");
    kv.grow(RequestId(1), chunk + drafts, 0).expect("grow");
    kv.build_step(&BatchView {
        forward: 1,
        rows: &[BatchRow {
            id: RequestId(1),
            cache_len: 0,
            query_len: chunk + drafts,
            phase: StepPhase::Prefill,
            speculative: false,
            discarded_tail: drafts,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    kv.commit(RequestId(1), &t, chunk, CommitPhase::Retired { forward: 1 });
    drop(kv.release(RequestId(1), KvRelease::Finish));
    let a = kv.ask_and_admit(&admit(&t, 2, 52)).expect("admit again");
    assert_eq!(a.cached_tokens, chunk, "the mixed chunk's rung hits");
    assert!(kv.stats().prefix_hit_tokens_local >= u64::from(chunk));
    assert!(a.load.is_none(), "the rung is local, not a tier load");
}

/// The scheduler's copy of the decode-reserve constant (it cannot import the
/// pool) must stay equal to the pool's.
#[test]
fn the_scheduler_decode_reserve_constant_is_the_pools() {
    assert_eq!(
        engine_core::DECODE_RESERVE_PAGES,
        engine_kv::pool::DECODE_RESERVE_PAGES
    );
}

/// An import whose transfer writes every group but `partial`'s: that one
/// from its slot on, or none of it. It records the targets it was asked to
/// write, holds every release until the test lets go, and with `suffix`
/// reads a suffix of a handle's group.
#[derive(Default)]
struct PartialImport {
    partial: Option<(usize, Option<usize>)>,
    suffix: bool,
    /// Report the handle's first `n` slots of every group as restored.
    restored: Option<usize>,
    targets: Mutex<Vec<ImportTargets>>,
    /// Refuse to post every read, as for a lease past its post margin.
    refuse_start: bool,
    /// Reads that landed, reported by the next poll.
    landed: Mutex<Vec<RequestId>>,
    /// Imports abandoned, in order.
    aborted: Mutex<Vec<RequestId>>,
    held: Mutex<Vec<RequestId>>,
    let_go: AtomicBool,
}

impl PartialImport {
    fn suffix() -> Self {
        PartialImport {
            suffix: true,
            ..PartialImport::default()
        }
    }

    fn last_targets(&self) -> ImportTargets {
        self.targets
            .lock()
            .unwrap()
            .last()
            .cloned()
            .expect("an import started")
    }

    /// `id`'s read lands, reported by the next poll.
    fn land(&self, id: RequestId) {
        self.landed.lock().unwrap().push(id);
    }
}

impl KvTransferConnector for PartialImport {
    fn capabilities(&self) -> DisaggCapabilities {
        DisaggCapabilities {
            kv_import: true,
            ..DisaggCapabilities::default()
        }
    }

    fn export(
        &self,
        _id: RequestId,
        _snapshot: &ExportSnapshot,
        _tokens: &[i64],
        _lease: Option<Duration>,
        _images: &[engine_core::request::RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError> {
        Err(KvTransferError::Unsupported)
    }

    fn on_release(&self, id: RequestId) -> bool {
        self.held.lock().unwrap().push(id);
        true
    }

    fn release_export(&self, _handle: &[u8]) -> bool {
        false
    }

    fn plan_import(
        &self,
        _id: RequestId,
        _handle: &[u8],
        tokens: &[i64],
        _images: &[engine_core::request::RequestImage],
    ) -> Result<usize, KvTransferError> {
        Ok(tokens.len() - 1)
    }

    fn start_import(&self, _id: RequestId, targets: &ImportTargets) -> Result<(), KvTransferError> {
        if self.refuse_start {
            return Err(KvTransferError::LeaseExpired);
        }
        self.targets.lock().unwrap().push(targets.clone());
        Ok(())
    }

    fn reads_suffix(&self) -> bool {
        self.suffix
    }

    fn import_origins(&self, _id: RequestId) -> Vec<GroupPages> {
        let Some(n) = self.restored else {
            return Vec::new();
        };
        let restored = PageOrigin {
            loaded_from_dkv: true,
            ..PageOrigin::default()
        };
        (0..2)
            .map(|g| GroupPages {
                group_index: g,
                first_slot: 0,
                pages: Vec::new(),
                origins: vec![restored.clone(); n],
            })
            .collect()
    }

    fn first_written_slot(&self, _id: RequestId, group: usize) -> Option<usize> {
        match self.partial {
            Some((g, first)) if g == group => first,
            _ => Some(0),
        }
    }

    fn abort_import(&self, id: RequestId) {
        self.aborted.lock().unwrap().push(id);
    }

    fn poll(&self) -> TransferPoll {
        let released = if self.let_go.load(Ordering::Relaxed) {
            std::mem::take(&mut *self.held.lock().unwrap())
        } else {
            Vec::new()
        };
        let imports = std::mem::take(&mut *self.landed.lock().unwrap())
            .into_iter()
            .map(|id| (id, ImportOutcome::Landed))
            .collect();
        TransferPoll {
            released,
            imports,
            ..TransferPoll::default()
        }
    }

    fn imports_in_flight(&self) -> bool {
        false
    }

    fn pending(&self) -> bool {
        false
    }
}

/// The pages a started import zeroes in each leaf before its first step, for a
/// three-page prompt.
fn import_zeros(partial: Option<(usize, Option<usize>)>) -> [usize; 2] {
    let kv = cache(40);
    kv.attach_transfer(Arc::new(PartialImport {
        partial,
        ..PartialImport::default()
    }));
    let t = prompt(1, 3, 3);
    let wide: Vec<i64> = t.iter().map(|&x| i64::from(x)).collect();
    let imported = kv
        .plan_import(RequestId(1), b"handle", &wide, &[])
        .expect("plan");
    let imported = u32::try_from(imported).expect("fits");
    kv.start_import(RequestId(1), &t, &[], imported, 0, false, &[], &[], None)
        .expect("start");
    let _ = kv.build_step(&BatchView {
        forward: 1,
        rows: &[],
        pad_to: 1,
        decode_width: 1,
    });
    let zeroed = |leaf: u16| {
        kv.pending_ops(0)
            .iter()
            .filter(|o| matches!(o, KvOp::Zero { leaf: l, .. } if *l == LeafId(leaf)))
            .count()
    };
    [zeroed(0), zeroed(1)]
}

/// A group the import leaves unwritten, such as a drafter's, holds no context
/// for the imported tokens, so its pages are zeroed: otherwise the drafter
/// reads the bytes a previous request left there.
#[test]
fn an_import_zeroes_a_group_it_leaves_unwritten() {
    assert_eq!(
        import_zeros(None),
        [0, 0],
        "every group written: the transfer fills them, nothing is zeroed"
    );
    let zeros = import_zeros(Some((1, None)));
    assert_eq!(zeros[0], 0, "the written group is left to the transfer");
    assert_eq!(zeros[1], 4, "every page of the unwritten group is zeroed");
}

/// A group the import writes from a slot on, such as a drafter whose window
/// alone a pipeline ships, has its head zeroed and its window left to the
/// transfer: zeroing a written page could land after the read.
#[test]
fn an_import_zeroes_only_the_head_below_the_slots_it_writes() {
    let zeros = import_zeros(Some((1, Some(3))));
    assert_eq!(zeros, [0, 3]);
    assert_eq!(import_zeros(Some((1, Some(0)))), [0, 0]);
}

/// Run a conversation's first turn of `pages` full pages and 3 tokens as
/// request 1, finish it, and return its cache with `transfer` attached.
fn after_first_turn(ts: &TestSpec, pages: usize, transfer: &Arc<PartialImport>) -> UnifiedKvCache {
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(40));
    let t = prompt(1, pages, 3);
    let n = t.len() as u32;
    kv.ask_and_admit(&admit(&t, 1, n))
        .expect("admit the first turn");
    prefill(&kv, 1, &t, n, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.attach_transfer(Arc::clone(transfer) as Arc<dyn KvTransferConnector>);
    kv
}

/// Plan and start the import of `t` as request `id`; what it reused.
fn start(kv: &UnifiedKvCache, id: u64, t: &[u32], reuse: bool) -> u32 {
    start_on(kv, 0, id, t, reuse)
}

fn start_on(kv: &UnifiedKvCache, replica: u32, id: u64, t: &[u32], reuse: bool) -> u32 {
    let wide: Vec<i64> = t.iter().map(|&x| i64::from(x)).collect();
    let imported = kv
        .plan_import(RequestId(id), b"handle", &wide, &[])
        .expect("plan");
    kv.start_import(
        RequestId(id),
        t,
        &[],
        imported as u32,
        replica,
        reuse,
        &[],
        &[],
        None,
    )
    .expect("start")
}

/// `(first_slot, pages)` of each target group.
fn spans(t: &ImportTargets) -> Vec<(usize, usize)> {
    t.groups
        .iter()
        .map(|g| (g.first_slot, g.pages.len()))
        .collect()
}

fn invariants(kv: &UnifiedKvCache) {
    kv.with_engine(0, |e| engine_kv::pool::check_invariants(e))
        .expect("pool invariants");
}

/// A decoder holding the first five pages of the prompt reads only the slots
/// past them, `[5, E)`, and reports `5 * page` tokens reused.
#[test]
fn an_import_reads_only_the_slots_past_its_resident_prefix() {
    let transfer = Arc::new(PartialImport::suffix());
    let kv = after_first_turn(&spec(), 5, &transfer);
    // N = 8 pages + 4 tokens: E = 9.
    let t = prompt(1, 8, 5);
    assert_eq!(start(&kv, 2, &t, true), 5 * PAGE as u32);
    assert_eq!(kv.import_reused_tokens(RequestId(2)), 5 * PAGE as u32);
    let targets = transfer.last_targets();
    assert_eq!(targets.num_tokens, t.len() - 1);
    assert_eq!(spans(&targets), [(5, 4), (5, 4)]);
    invariants(&kv);
}

/// Page aligned and fully resident: the cap at `(N - 1) / page` leaves the
/// last page to the transfer, so each group still reads exactly one slot.
#[test]
fn a_fully_resident_page_aligned_import_reads_one_slot() {
    let transfer = Arc::new(PartialImport::suffix());
    let kv = after_first_turn(&spec(), 5, &transfer);
    let t = prompt(1, 5, 1);
    assert_eq!(start(&kv, 2, &t, true), 4 * PAGE as u32);
    assert_eq!(spans(&transfer.last_targets()), [(4, 1), (4, 1)]);
}

/// A window leaf reads from `max(W, h)`: the hit when the window starts
/// below it, the window start otherwise.
#[test]
fn a_window_leaf_reads_from_the_later_of_its_window_start_and_the_hit() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .window("win", 64, 1)
        .max_batch(3);
    let transfer = Arc::new(PartialImport::suffix());
    let kv = after_first_turn(&ts, 5, &transfer);
    // N = 116: W = 3 < h = 5, E = 8.
    let t = prompt(1, 7, 5);
    assert_eq!(start(&kv, 2, &t, true), 5 * PAGE as u32);
    assert_eq!(spans(&transfer.last_targets()), [(5, 3), (5, 3)]);
    // N = 196: W = 8 > h = 5, E = 13.
    let t = prompt(1, 12, 5);
    assert_eq!(start(&kv, 3, &t, true), 5 * PAGE as u32);
    assert_eq!(spans(&transfer.last_targets()), [(5, 8), (8, 5)]);
    invariants(&kv);
}

/// Without reuse, or with a connector that cannot read a suffix, the targets
/// read every slot from 0 (or W), and nothing is reported reused.
#[test]
fn an_import_without_reuse_reads_today_s_targets() {
    let today = |suffix: bool, reuse: bool| {
        let transfer = Arc::new(PartialImport {
            suffix,
            ..PartialImport::default()
        });
        let kv = after_first_turn(&spec(), 5, &transfer);
        let t = prompt(1, 8, 5);
        let reused = start(&kv, 2, &t, reuse);
        (reused, transfer.last_targets())
    };
    let cold = {
        let transfer = Arc::new(PartialImport::suffix());
        let kv = cache(40);
        kv.attach_transfer(Arc::clone(&transfer) as Arc<dyn KvTransferConnector>);
        start(&kv, 2, &prompt(1, 8, 5), true);
        transfer.last_targets()
    };
    assert_eq!(spans(&cold), [(0, 9), (0, 9)]);
    for (suffix, reuse) in [(true, false), (false, true), (false, false)] {
        let (reused, targets) = today(suffix, reuse);
        assert_eq!(reused, 0, "suffix {suffix}, reuse {reuse}");
        assert_eq!(spans(&targets), spans(&cold));
        assert_eq!(targets.num_tokens, cold.num_tokens);
    }
}

/// A pool with recurrent leaves reuses its resident paged prefix too, with no
/// rung at the hit: the first turn's one prefill forward ended inside a page,
/// so it left none. The transfer reads only the paged suffix and every
/// recurrent leaf's live row whole, the state after the imported tokens;
/// nothing zeroes or restores those rows before the transfer writes them.
#[test]
fn a_recurrent_pool_import_reads_the_paged_suffix_and_the_live_rows() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(3);
    let transfer = Arc::new(PartialImport::suffix());
    let kv = after_first_turn(&ts, 5, &transfer);
    let rungs = kv.stats().rungs_published;
    let t = prompt(1, 8, 5);
    assert_eq!(start(&kv, 2, &t, true), 5 * PAGE as u32);
    assert_eq!(kv.import_reused_tokens(RequestId(2)), 5 * PAGE as u32);
    let targets = transfer.last_targets();
    assert_eq!(targets.num_tokens, t.len() - 1);
    assert_eq!(spans(&targets), [(5, 4), (0, 1), (0, 1)]);
    let live: Vec<(LeafId, u32)> = (1..3)
        .map(|g| {
            let row = &targets.groups[g];
            (LeafId(g as u16), row.pages[0] as u32)
        })
        .collect();
    let ops = bare_step(&kv, 2);
    assert!(
        !ops.iter().any(|o| match *o {
            KvOp::Zero { leaf, page }
            | KvOp::Copy {
                leaf, dst: page, ..
            } => live.contains(&(leaf, page)),
            KvOp::PeerCopy { .. } => false,
        }),
        "the transfer writes the live rows: {ops:?}"
    );
    assert_eq!(kv.stats().rungs_restored, 0);
    assert_eq!(kv.stats().rungs_published, rungs);
    invariants(&kv);
}

/// A [`MemStore`] that serves imports, as the in-process host tier does.
fn import_store() -> MemStore {
    MemStore {
        serves_imports: true,
        ..MemStore::default()
    }
}

/// The `(leaf, page index)` of each block the last load posted to `tier`
/// asked for, for a request over `tokens`.
fn last_loaded_pages(tier: &LeafTier<MemStore>, tokens: &[u32]) -> Vec<(u16, u32)> {
    let i64s: Vec<i64> = tokens.iter().map(|x| i64::from(*x)).collect();
    let keys = page_hash::hash_pages_with_media(&i64s, PAGE, &[]);
    let loads = tier.store().loads.lock().unwrap();
    let mut out: Vec<(u16, u32)> = Vec::new();
    for (leaf, blocks, _) in loads.last().expect("a load") {
        for h in blocks {
            let i = keys
                .iter()
                .position(|k| k.as_u64() == *h)
                .expect("a key of the request");
            out.push((leaf.0, u32::try_from(i).expect("fits")));
        }
    }
    out.sort_unstable();
    out
}

/// A decoder whose first turn of six pages went to its tier over `store` and
/// left the device, with that tier and `transfer` attached.
fn tiered_after_first_turn(
    store: MemStore,
    transfer: &Arc<PartialImport>,
) -> (UnifiedKvCache, Arc<LeafTier<MemStore>>) {
    let kv = cache(40);
    let tier = mem_tier(store, 2);
    kv.attach_tier(tier.clone());
    let t = prompt(1, 6, 0);
    let n = t.len() as u32;
    kv.ask_and_admit(&admit(&t, 1, n))
        .expect("admit the first turn");
    prefill(&kv, 1, &t, n, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    assert!(kv.poll().landed.is_empty(), "the saves land");
    kv.reset_prefix_cache();
    kv.attach_transfer(Arc::clone(transfer) as Arc<dyn KvTransferConnector>);
    (kv, tier)
}

/// Two DP replicas over `store`'s tier: the first turn of six pages ran on
/// replica 1, went to the tier and left both devices; `transfer` attached.
fn dp2_tiered_after_first_turn(
    store: MemStore,
    transfer: &Arc<PartialImport>,
) -> (UnifiedKvCache, Arc<LeafTier<MemStore>>) {
    let ts = spec();
    let mut s = ts.spec();
    s.dp_degree = 2;
    let kv = UnifiedKvCache::for_test(s, ts.pool_bytes(60));
    let tier = mem_tier(store, 2);
    kv.attach_tier(tier.clone());
    let t = prompt(1, 6, 0);
    let n = t.len() as u32;
    kv.ask_and_admit(&KvAdmit {
        replica: 1,
        ..admit(&t, 1, n)
    })
    .expect("admit the first turn");
    prefill(&kv, 1, &t, n, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    assert!(kv.poll().landed.is_empty(), "the saves land");
    kv.reset_prefix_cache();
    kv.attach_transfer(Arc::clone(transfer) as Arc<dyn KvTransferConnector>);
    (kv, tier)
}

/// Replica 1 runs a request over the first `pages` of family 1 and a 5-token
/// tail as request `id`: the pages load from the tier, the tail is computed,
/// and the pages stay resident there once it finishes, so a peer holds them.
fn peer_holds(kv: &UnifiedKvCache, id: u64, pages: usize) {
    let t = prompt(1, pages, 5);
    let n = t.len() as u32;
    kv.ask_and_admit(&KvAdmit {
        replica: 1,
        ..admit(&t, id, n)
    })
    .expect("admit on the peer");
    assert_eq!(kv.poll().landed, vec![RequestId(id)], "the pages load");
    let from = u32::try_from(pages * PAGE).expect("fits");
    forward(kv, id, StepPhase::Prefill, id, &t, (from, n));
    drop(kv.release(RequestId(id), KvRelease::Finish));
    kv.flush_saves();
    drop(kv.poll());
    assert_eq!(kv.resident_prefix_pages(1, &t, &[]), pages as u32);
}

/// The page indices each lookup `tier` saw asked, per leaf, after the first
/// `from`.
fn asked_since(tier: &LeafTier<MemStore>, from: usize) -> Vec<Vec<Vec<u32>>> {
    (tier.store().lookups.lock().unwrap()[from..].iter())
        .map(|l| l.iter().map(|(_, pages)| pages.clone()).collect())
        .collect()
}

/// A DP decoder's import beside a peer and a tier: the tier is probed once,
/// over every page the hit may claim, and loads only the pages the peer
/// lacks, which are copied in; the transfer reads past both. A peer that
/// holds every page the tier holds leaves nothing to load, and the tier is
/// still probed once.
#[test]
fn a_tier_hit_beside_a_peer_copy_loads_only_the_pages_the_peer_lacks() {
    let t = prompt(1, 8, 5);
    let all: Vec<u32> = (0..8).collect();
    // The peer holds pages 0..3, the tier 0..6.
    let transfer = Arc::new(PartialImport::suffix());
    let (kv, tier) = dp2_tiered_after_first_turn(import_store(), &transfer);
    peer_holds(&kv, 2, 3);
    let seen = tier.store().lookups.lock().unwrap().len();
    assert_eq!(start_on(&kv, 0, 3, &t, true), 6 * PAGE as u32);
    assert_eq!(
        asked_since(&tier, seen),
        [[all.clone(), all.clone()]],
        "one probe, over every page the hit may claim"
    );
    assert!(kv.import_loads_from_tier(RequestId(3)));
    assert_eq!(
        last_loaded_pages(&tier, &t),
        [(0, 3), (0, 4), (0, 5), (1, 3), (1, 4), (1, 5)],
        "only the pages the peer lacks load"
    );
    kv.with_engine(0, |e| {
        assert_eq!(e.peer_copies_pending(), 6, "three pages of each leaf");
    });
    assert_eq!(spans(&transfer.last_targets()), [(6, 3), (6, 3)]);

    // The peer holds every page the tier holds.
    let transfer = Arc::new(PartialImport::suffix());
    let (kv, tier) = dp2_tiered_after_first_turn(import_store(), &transfer);
    peer_holds(&kv, 2, 6);
    let seen = tier.store().lookups.lock().unwrap().len();
    let loads = tier.store().loads.lock().unwrap().len();
    assert_eq!(start_on(&kv, 0, 3, &t, true), 6 * PAGE as u32);
    assert_eq!(asked_since(&tier, seen), [[all.clone(), all]]);
    assert!(!kv.import_loads_from_tier(RequestId(3)));
    assert_eq!(tier.store().loads.lock().unwrap().len(), loads, "no load");
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 12));
    assert_eq!(spans(&transfer.last_targets()), [(6, 3), (6, 3)]);
}

/// An import whose ask runs past the inline lookup bound skips the tier: it
/// is not probed, nothing loads, and the transfer reads the whole prefix. At
/// the bound the tier is asked. Two full leaves, so the bound is reached at
/// half as many pages.
#[test]
fn an_import_asking_past_the_inline_bound_skips_the_tier() {
    let half = engine_kv::INLINE_LOOKUP_HASHES / 2;
    for (pages, asked) in [(half, true), (half + 1, false)] {
        let ts = spec().max_batch(1).max_seq_len(40_000);
        let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(2 * half as u64 + 40));
        let tier = mem_tier(import_store(), 2);
        kv.attach_tier(tier.clone());
        let transfer = Arc::new(PartialImport::suffix());
        kv.attach_transfer(Arc::clone(&transfer) as Arc<dyn KvTransferConnector>);
        let t = prompt(1, pages, 5);
        assert_eq!(start(&kv, 2, &t, true), 0, "nothing is resident");
        let probes = tier.store().lookups.lock().unwrap();
        assert_eq!(probes.len(), usize::from(asked), "{pages} pages");
        if asked {
            let hashes: usize = probes[0].iter().map(|(_, p)| p.len()).sum();
            assert_eq!(hashes, engine_kv::INLINE_LOOKUP_HASHES);
        }
        assert!(!kv.import_loads_from_tier(RequestId(2)));
        assert_eq!(
            spans(&transfer.last_targets()),
            [(0, pages + 1), (0, pages + 1)]
        );
    }
}

/// A decoder's host tier serves an import's prefix: the read is posted at the
/// start beside the load, from past the planned load. The import completes
/// once both landed, in either order, and the load's landing is the
/// manager's own, never the scheduler's event.
#[test]
fn a_tier_hit_import_reads_beside_its_load_and_completes_once_both_land() {
    for read_first in [true, false] {
        let transfer = Arc::new(PartialImport::suffix());
        let (kv, tier) = tiered_after_first_turn(import_store(), &transfer);
        let t = prompt(1, 8, 5);
        assert_eq!(start(&kv, 2, &t, true), 6 * PAGE as u32);
        assert_eq!(
            spans(&transfer.last_targets()),
            [(6, 3), (6, 3)],
            "the read is posted at the start"
        );
        assert!(kv.import_loads_from_tier(RequestId(2)));
        assert!(kv.imports_in_flight() && kv.transfers_pending());
        let loaded = last_loaded_pages(&tier, &t);
        assert_eq!(loaded.len(), 12, "six pages of each leaf");
        assert!(loaded.iter().all(|(_, p)| *p < 6));
        if read_first {
            transfer.land(RequestId(2));
            assert!(
                kv.poll_transfers().completed.is_empty(),
                "the load is still in flight"
            );
        }
        let events = kv.poll();
        assert!(events.landed.is_empty() && events.failed.is_empty());
        assert!(!kv.import_loads_from_tier(RequestId(2)));
        if !read_first {
            assert!(
                kv.poll_transfers().completed.is_empty(),
                "the read is still in flight"
            );
            transfer.land(RequestId(2));
        }
        assert_eq!(kv.poll_transfers().completed, [RequestId(2)]);
        assert!(kv.poll_transfers().completed.is_empty(), "reported once");
        assert_eq!(kv.import_reused_tokens(RequestId(2)), 6 * PAGE as u32);
        assert!(transfer.aborted.lock().unwrap().is_empty());
        invariants(&kv);
    }
}

/// A load that fails fails the import into a local prefill, through the next
/// transfer poll, and abandons its read: the read was posted past the load,
/// and the connector reads only a suffix of the exporter's pages.
#[test]
fn a_failed_tier_load_fails_the_import() {
    let transfer = Arc::new(PartialImport::suffix());
    let store = MemStore {
        short_loads: Mutex::new(Some(Vec::new())),
        ..import_store()
    };
    let (kv, _tier) = tiered_after_first_turn(store, &transfer);
    let t = prompt(1, 8, 5);
    assert_eq!(start(&kv, 2, &t, true), 6 * PAGE as u32);
    assert_eq!(spans(&transfer.last_targets()), [(6, 3), (6, 3)]);
    let events = kv.poll();
    assert!(
        events.landed.is_empty() && events.failed.is_empty(),
        "the import's load is not the scheduler's"
    );
    assert_eq!(*transfer.aborted.lock().unwrap(), [RequestId(2)]);
    assert!(
        kv.transfers_pending(),
        "the failure waits for the next transfer poll"
    );
    assert_eq!(
        kv.poll_transfers().failed,
        [(RequestId(2), KvTransferError::TierLoadFailed)]
    );
    assert!(kv.poll_transfers().failed.is_empty(), "reported once");
    drop(kv.release(RequestId(2), KvRelease::Cancel));
    invariants(&kv);
}

/// A remote tier (the default, as dKV) is never asked for an import: the read
/// is posted at the start, over the whole prompt the device lacks.
#[test]
fn an_import_does_not_ask_a_tier_that_does_not_serve_imports() {
    let transfer = Arc::new(PartialImport::suffix());
    let (kv, tier) = tiered_after_first_turn(MemStore::default(), &transfer);
    let loads = tier.store().loads.lock().unwrap().len();
    let t = prompt(1, 8, 5);
    assert_eq!(start(&kv, 2, &t, true), 0);
    assert_eq!(tier.store().loads.lock().unwrap().len(), loads);
    assert!(!kv.import_loads_from_tier(RequestId(2)));
    assert_eq!(spans(&transfer.last_targets()), [(0, 9), (0, 9)]);
}

/// A read that cannot be posted fails the start and releases the request;
/// the tier load it started drains as an orphan and reports nothing.
#[test]
fn a_refused_read_releases_the_import_and_its_load_drains() {
    let transfer = Arc::new(PartialImport {
        refuse_start: true,
        ..PartialImport::suffix()
    });
    let (kv, tier) = tiered_after_first_turn(import_store(), &transfer);
    let loads = tier.store().loads.lock().unwrap().len();
    let t = prompt(1, 8, 5);
    let wide: Vec<i64> = t.iter().map(|&x| i64::from(x)).collect();
    let imported = kv
        .plan_import(RequestId(2), b"handle", &wide, &[])
        .expect("plan");
    let refused = kv.start_import(
        RequestId(2),
        &t,
        &[],
        imported as u32,
        0,
        true,
        &[],
        &[],
        None,
    );
    assert_eq!(refused, Err(KvTransferError::LeaseExpired));
    assert_eq!(
        tier.store().loads.lock().unwrap().len(),
        loads + 1,
        "a load started"
    );
    assert!(!kv.holds(RequestId(2)));
    assert!(!kv.import_loads_from_tier(RequestId(2)));
    let events = kv.poll();
    assert!(events.landed.is_empty() && events.failed.is_empty());
    let polled = kv.poll_transfers();
    assert!(polled.completed.is_empty() && polled.failed.is_empty());
    invariants(&kv);
}

/// A canceled import gives up its seat at once. Its hit references ride the
/// release lease with its landing pages, which the connector holds until the
/// transfer settles; once it lets go, the hit is back in the cache and
/// nothing stays held.
#[test]
fn a_canceled_reusing_import_returns_its_hit_when_the_connector_lets_go() {
    let transfer = Arc::new(PartialImport::suffix());
    let kv = after_first_turn(&spec(), 5, &transfer);
    let cached_before = evictable_pages(&kv);
    let t = prompt(1, 8, 5);
    start(&kv, 2, &t, true);
    // Five hit pages and four landing pages per leaf.
    assert_eq!(active(&kv), 2 * 9);
    kv.abort_import(RequestId(2));
    drop(kv.release(RequestId(2), KvRelease::Cancel));
    assert!(!kv.holds(RequestId(2)));
    assert_eq!(active(&kv), 2 * 9, "the connector holds the lease");
    invariants(&kv);
    transfer.let_go.store(true, Ordering::Relaxed);
    let _ = kv.poll_transfers();
    assert_eq!(active(&kv), 0);
    assert_eq!(
        evictable_pages(&kv),
        cached_before,
        "the hit is cached again"
    );
    invariants(&kv);
    // The same prefix still hits.
    assert_eq!(start(&kv, 3, &t, true), 5 * PAGE as u32);
}

/// A reused page is a shared cached page the transfer never writes: a
/// group the import writes only from a later slot has its unwritten head
/// zeroed, but never the hit pages in it.
#[test]
fn an_import_never_zeroes_a_reused_page() {
    let transfer = Arc::new(PartialImport {
        partial: Some((1, Some(7))),
        ..PartialImport::suffix()
    });
    let kv = after_first_turn(&spec(), 5, &transfer);
    let t = prompt(1, 8, 5);
    assert_eq!(start(&kv, 2, &t, true), 5 * PAGE as u32);
    let _ = kv.build_step(&BatchView {
        forward: 2,
        rows: &[],
        pad_to: 1,
        decode_width: 1,
    });
    let zeroed = |leaf: u16| {
        kv.pending_ops(0)
            .iter()
            .filter(|o| matches!(o, KvOp::Zero { leaf: l, .. } if *l == LeafId(leaf)))
            .count()
    };
    assert_eq!(zeroed(0), 0);
    assert_eq!(zeroed(1), 2, "only the landing slots 5 and 6 below slot 7");
}

/// The exporter's origins describe the slots it holds, the reused prefix
/// included; a reused page keeps its own tier bits, and only the slots the
/// transfer wrote take the exporter's.
#[test]
fn an_import_leaves_a_reused_page_s_origin_alone() {
    let transfer = Arc::new(PartialImport {
        restored: Some(9),
        ..PartialImport::suffix()
    });
    let kv = after_first_turn(&spec(), 5, &transfer);
    let t = prompt(1, 8, 5);
    let n = start(&kv, 2, &t, true);
    assert_eq!(n, 5 * PAGE as u32);
    let imported = t.len() as u32 - 1;
    assert_eq!(
        kv.import(ImportOp {
            id: RequestId(2),
            tokens: &t,
            media: &[],
            imported,
        }),
        ImportResult::Imported {
            cached_tokens: imported
        }
    );
    let export = kv.export(RequestId(2), &[]).expect("seated");
    for leaf in &export.leaves {
        // Slots 0..5 are reused, 5..8 landed full, 8 is the partial last page.
        let restored: Vec<bool> = leaf.restored.iter().copied().take(9).collect();
        assert_eq!(
            restored,
            [false, false, false, false, false, true, true, true, false],
            "{:?}",
            leaf.leaf
        );
    }
    drop(export);
}

/// An import whose exporter restored its pages from the tier publishes them
/// already restored, so neither write-through nor an eviction save offloads
/// them again (#103579).
#[test]
fn a_restored_import_is_never_saved() {
    let kv = cache(40);
    let tier = mem_tier(MemStore::default(), 2);
    kv.attach_tier(tier.clone());
    kv.attach_transfer(Arc::new(PartialImport {
        restored: Some(8),
        ..PartialImport::default()
    }));
    let t = prompt(16, 3, 3);
    let wide: Vec<i64> = t.iter().map(|&x| i64::from(x)).collect();
    let imported = kv
        .plan_import(RequestId(1), b"handle", &wide, &[])
        .expect("plan");
    let imported = u32::try_from(imported).expect("fits");
    kv.start_import(RequestId(1), &t, &[], imported, 0, false, &[], &[], None)
        .expect("start");
    let landed = kv.import(ImportOp {
        id: RequestId(1),
        tokens: &t,
        media: &[],
        imported,
    });
    assert_eq!(
        landed,
        ImportResult::Imported {
            cached_tokens: imported
        }
    );
    kv.flush_saves();
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    assert!(tier.store().saves.lock().unwrap().is_empty());
}

/// Two decode rows in a pool of `m` huge pages, with their decode reserves
/// and a transfer attached. A full leaf has eight pages to a huge page and a
/// private window leaf one. Each row's two full-leaf pages share a huge page
/// with six cached pages of a finished request, so the full leaf has cache
/// to evict in active huge pages and no free page.
fn rows_beside_cache(m: u64) -> (UnifiedKvCache, Vec<KvDemand>) {
    let ts = TestSpec::new()
        .full("kv", 1)
        .window("win", 32, 8)
        .private_window();
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(m));
    let page = PAGE as u32;
    let mut reserves = Vec::new();
    let mut n = 0;
    let mut step = |phase, id, tokens: &[u32], span| {
        n += 1;
        forward(&kv, n, phase, id, tokens, span);
    };
    for i in 0..2 {
        let (finished, row) = (10 + i, 1 + i);
        let cached = prompt(100 + i, 6, 0);
        kv.ask_and_admit(&admit(&cached, finished, page))
            .expect("admit");
        for p in 0..6 {
            let span = (p * page, (p + 1) * page);
            step(StepPhase::Prefill, finished, &cached, span);
        }
        let mut t = prompt(200 + i, 1, 4);
        let len = t.len() as u32;
        kv.ask_and_admit(&admit(&t, row, len)).expect("admit");
        step(StepPhase::Prefill, row, &t, (0, len));
        t.push(0);
        step(StepPhase::Decode, row, &t, (len, len + 1));
        drop(kv.release(RequestId(finished), KvRelease::Finish));
        reserves.push(kv.demand_for(
            0,
            &KvDemandQuery::Decode {
                id: RequestId(row),
                cache_len: len + 1,
                spec: None,
            },
        ));
    }
    invariants(&kv);
    kv.attach_transfer(Arc::new(PartialImport::default()));
    (kv, reserves)
}

/// The rows' decode reserves reach the claim. An import the gate passed
/// evicts the full leaf's own cache for its landing pages: planned without
/// the reserves it would take the free huge pages the gate counted for the
/// rows' window reserves.
#[test]
fn an_import_started_beside_decode_rows_leaves_them_their_reserves() {
    // Five free huge pages: two for the import's window pages, one for its
    // decode reserve and one for each row's.
    let (kv, reserves) = rows_beside_cache(11);
    assert_eq!(kv.with_engine(0, |e| e.usage().pristine), 5);
    let t = prompt(300, 10, 0);
    let through = t.len() as u32 - 1;
    assert!(kv.can_admit_import(&admit(&t, 9, through), None, false, &reserves));
    kv.start_import(
        RequestId(9),
        &t,
        &[],
        through,
        0,
        false,
        &reserves,
        &[],
        None,
    )
    .expect("the gate passed");
    invariants(&kv);
    assert!(
        kv.can_satisfy(0, &reserves),
        "the rows can still take their next step"
    );
}

/// The import gate counts the rows' decode reserves: with one free huge page
/// fewer the same import fits alone, and so do the reserves, but not both.
#[test]
fn the_import_gate_holds_back_an_import_that_would_take_the_rows_reserves() {
    let (kv, reserves) = rows_beside_cache(10);
    let t = prompt(300, 10, 0);
    let a = admit(&t, 9, t.len() as u32 - 1);
    assert!(kv.can_satisfy(0, &reserves));
    assert!(kv.can_admit_import(&a, None, false, &[]));
    assert!(!kv.can_admit_import(&a, None, false, &reserves));
}

/// The import gate prices the prefix a running row holds only for an import
/// that reuses it: without reuse the whole prompt lands.
#[test]
fn the_import_gate_discounts_a_held_prefix_only_with_reuse() {
    // The row holds six pages, five of them the prefix. Eight are free:
    // enough for the four pages past the prefix and a reserve page, not for
    // all nine.
    let ts = TestSpec::new().full("kv", 1).max_seq_len(160);
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(14));
    let first = prompt(1, 5, 3);
    let n = first.len() as u32;
    kv.ask_and_admit(&admit(&first, 1, n)).expect("admit");
    prefill(&kv, 1, &first, n, 1);
    let reserves = [kv.demand_for(
        0,
        &KvDemandQuery::Decode {
            id: RequestId(1),
            cache_len: n,
            spec: None,
        },
    )];
    let t = prompt(1, 8, 5);
    let a = admit(&t, 2, t.len() as u32 - 1);
    assert!(kv.can_admit_import(&a, None, true, &reserves));
    assert!(!kv.can_admit_import(&a, None, false, &reserves));
}

/// Two DP replicas, the first turn (five pages and 3 tokens) run and finished
/// on replica 1, `transfer` attached.
fn dp2_after_first_turn(
    transfer: &Arc<PartialImport>,
) -> (UnifiedKvCache, engine_core::test_util::FakeBridge) {
    let ts = spec();
    let mut s = ts.spec();
    s.dp_degree = 2;
    let (kv, rt) = allocated(s, ts.pool_bytes(60));
    let t = prompt(1, 5, 3);
    let n = t.len() as u32;
    let first = KvAdmit {
        replica: 1,
        ..admit(&t, 1, n)
    };
    kv.ask_and_admit(&first).expect("admit the first turn");
    prefill(&kv, 1, &t, n, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.attach_transfer(Arc::clone(transfer) as Arc<dyn KvTransferConnector>);
    (kv, rt)
}

fn bare_step(kv: &UnifiedKvCache, forward: u64) -> Vec<KvOp> {
    let _ = kv.build_step_for(
        0,
        &BatchView {
            forward,
            rows: &[],
            pad_to: 1,
            decode_width: 1,
        },
    );
    kv.take_pending_ops(0)
}

/// A DP decoder's import copies the pages a peer replica holds (the first
/// turn ran there), the transfer reads only past them, and the placement
/// estimate is what the admission left.
#[test]
fn a_dp_import_copies_the_pages_a_peer_holds_and_the_transfer_reads_past_them() {
    let transfer = Arc::new(PartialImport::suffix());
    let (kv, mut rt) = dp2_after_first_turn(&transfer);
    rt.hold_fences(true);
    let t = prompt(1, 8, 5);
    let through = t.len() as u32 - 1;
    let theirs = kv.import_placement(0, &t, &[], None, through, true);
    let holder = kv.import_placement(1, &t, &[], None, through, true);
    assert_eq!((theirs.hit_pages, theirs.local_hit_pages), (5, 0));
    assert_eq!((holder.hit_pages, holder.local_hit_pages), (5, 5));
    assert_eq!(start_on(&kv, 0, 2, &t, true), 5 * PAGE as u32);
    assert_eq!(kv.replica_free_huge_pages(0), theirs.free_huge_pages);
    assert_eq!(spans(&transfer.last_targets()), [(5, 4), (5, 4)]);
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 10));
    let ops = bare_step(&kv, 3);
    let copies = ops
        .iter()
        .filter(|o| matches!(o, KvOp::PeerCopy { src_replica: 1, .. }))
        .count();
    assert_eq!(copies, 10, "five pages of each of two leaves");
    kv.apply_ops(&mut rt, 0, &ops);
    // The copies are enqueued, not executed: the sources stay pinned.
    assert_eq!(
        kv.with_engine(1, engine_kv::pool::Engine::reset_prefix_cache),
        0
    );
    rt.complete_fences();
    drop(kv.poll());
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 0));
    assert_eq!(
        kv.with_engine(1, engine_kv::pool::Engine::reset_prefix_cache),
        10
    );
    kv.with_engine(0, |e| engine_kv::pool::check_invariants(e))
        .expect("invariants");
}

#[test]
fn a_dp_import_copies_nothing_with_the_flag_off() {
    let transfer = Arc::new(PartialImport::suffix());
    let (kv, _rt) = dp2_after_first_turn(&transfer);
    kv.set_cross_replica_prefix_copy(false);
    let t = prompt(1, 8, 5);
    let through = t.len() as u32 - 1;
    assert_eq!(
        kv.import_placement(0, &t, &[], None, through, true)
            .hit_pages,
        0
    );
    assert_eq!(start_on(&kv, 0, 2, &t, true), 0);
    assert_eq!(spans(&transfer.last_targets()), [(0, 9), (0, 9)]);
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 0));
}
