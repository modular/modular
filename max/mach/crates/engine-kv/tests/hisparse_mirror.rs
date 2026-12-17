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
//! Device-to-host copies of completed sparse pages into the pinned host
//! mirror, through `UnifiedKvCache` over a `FakeBridge` with a side copy
//! engine and a registered host region.
#![allow(clippy::cast_possible_truncation)]

use engine_core::{
    BatchRow, BatchView, CommitPhase, HostRegionToken, HostStagingAlloc, KvAdmit, KvRelease,
    KvSparseStats, RequestId, RuntimeBridge, StepPhase, test_util::FakeBridge,
};
use engine_kv::{
    UnifiedKvCache,
    pool::{
        spec::LeafClass,
        testing::{TestSpec, family_prompt},
    },
};

const PAGE: usize = 16;

fn spec() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .page_size(PAGE as u32)
        .max_batch(4)
        .max_seq_len(128)
}

/// A cache whose one full leaf is `sparse`, with `host_pages` registered host
/// pages and the mirror copy path installed over a fake side copy engine.
fn rig(sparse: bool, host_pages: u32) -> (UnifiedKvCache, FakeBridge, HostRegionToken, usize) {
    rig_with(true, sparse, host_pages)
}

/// [`rig`] over a bridge with no side copy engine, as a backend whose CUDA
/// driver has no peer access: the mirror's copy path cannot be installed.
fn rig_without_copy_engine(
    sparse: bool,
    host_pages: u32,
) -> (UnifiedKvCache, FakeBridge, HostRegionToken, usize) {
    rig_with(false, sparse, host_pages)
}

/// The rig both bridges share: `copier` installs the fake side copy engine.
fn rig_with(
    copier: bool,
    sparse: bool,
    host_pages: u32,
) -> (UnifiedKvCache, FakeBridge, HostRegionToken, usize) {
    let ts = spec();
    let mut spec = ts.spec();
    let LeafClass::Full { sparse_offload, .. } = &mut spec.leaves[0].class else {
        panic!("leaf 0 is a full leaf");
    };
    *sparse_offload = sparse;
    let kv = UnifiedKvCache::for_test(spec, ts.pool_bytes(24));
    let mut rt = FakeBridge::new().with_host_regions();
    if copier {
        rt = rt.with_peer_copy_engine();
    }
    kv.allocate(&mut rt).expect("the fake arena allocates");
    let data_bytes =
        usize::try_from(kv.plan().layout.as_ref().expect("allocated").leaves[0].data_bytes)
            .expect("page bytes fit usize");
    let (region, chunks) = rt
        .alloc_host_region(
            data_bytes * host_pages as usize,
            data_bytes,
            data_bytes * host_pages as usize,
            0,
            HostStagingAlloc::Registered,
            false,
        )
        .expect("the fake registers host memory");
    let host_addr = chunks.bases[0];
    if sparse {
        kv.with_engine(0, |e| e.configure_sparse(0..host_pages, 1, 3));
    }
    kv.attach_sparse_mirror(
        &mut rt,
        u64::try_from(host_addr).expect("host address fits u64"),
        u64::try_from(data_bytes).expect("page bytes fit u64"),
    );
    (kv, rt, region, host_addr)
}

fn seed(kv: &UnifiedKvCache, pages: usize) {
    seed_id(kv, 1, 1, pages);
}

/// [`seed`] for request `id` at `forward`, with the same prompt as request 1:
/// a request the first one's prefix-cache entry covers.
fn seed_id(kv: &UnifiedKvCache, id: u64, forward: u64, pages: usize) {
    let tokens = family_prompt(1, usize::MAX / 2, 0, pages * PAGE);
    let len = tokens.len() as u32;
    kv.admit(&KvAdmit {
        id: RequestId(id),
        tokens: &tokens,
        media: &[],
        through: len,
        replica: 0,
        tier: None,
        hint: None,
    })
    .expect("admit");
    kv.grow(RequestId(id), len, 0).expect("grow");
    let _ = kv.build_step_for(
        0,
        &BatchView {
            forward,
            rows: &[BatchRow {
                id: RequestId(id),
                cache_len: 0,
                query_len: len,
                phase: StepPhase::Prefill,
                speculative: false,
                discarded_tail: 0,
            }],
            pad_to: 1,
            decode_width: 1,
        },
    );
    kv.commit(
        RequestId(id),
        &tokens,
        len,
        CommitPhase::Retired { forward },
    );
}

fn arena(rt: &FakeBridge) -> u32 {
    rt.alloc_calls()
        .into_iter()
        .find(|a| a.name == "kv_arena")
        .expect("the fake arena")
        .id
}

fn first_page_offset(kv: &UnifiedKvCache) -> (u64, u32) {
    let leaf = kv.with_engine(0, |e| e.sparse_leaf().expect("a sparse leaf"));
    let page = kv.with_engine(0, |e| {
        e.request(engine_kv::pool::ReqId(1)).expect("seated").slots[leaf.index()].pages[0]
    });
    (
        kv.plan()
            .block_offset(leaf, page.0)
            .expect("the layout knows the leaf"),
        page.0,
    )
}

#[test]
fn a_drained_mirror_job_lands_its_page_in_the_host_region() {
    let (kv, rt, _region, _host_addr) = rig(true, 4);
    seed(&kv, 1);
    let (offset, _) = first_page_offset(&kv);
    let page_bytes =
        usize::try_from(kv.plan().layout.as_ref().expect("allocated").leaves[0].data_bytes)
            .expect("page bytes fit usize");
    let pattern: Vec<u8> = (0..page_bytes).map(|i| (i % 251) as u8).collect();
    rt.write_device_bytes_id(arena(&rt), usize::try_from(offset).unwrap(), &pattern);

    assert_eq!(
        kv.with_engine(0, |e| e.sparse_stats().jobs_in_flight),
        1,
        "the commit queued one copy"
    );
    let _ = kv.poll();

    let stats = kv.sparse_stats(0);
    assert_eq!(stats.mirrored_pages, 1);
    assert_eq!(stats.host_pages_in_use, 1);
    assert_eq!(stats.mirror_bytes, page_bytes as u64);
    assert_eq!(kv.with_engine(0, |e| e.sparse_stats().jobs_in_flight), 0);
    let submit = rt.peer_copy_submits().pop().expect("one copy went out");
    assert!(submit.copies.is_empty(), "no device-to-device copy");
    assert_eq!(submit.host_copies.len(), 1, "one copy for the one job");
    let copy = submit.host_copies[0];
    assert_eq!(
        copy.src_offset, offset,
        "the copy reads the page's arena offset"
    );
    assert_eq!(
        rt.host_region_bytes(copy.dst_host as usize, copy.len),
        Some(pattern),
        "the host mirror holds exactly the device page's bytes"
    );
}

#[test]
fn one_poll_batches_a_replica_s_mirror_copies_behind_one_fence() {
    let (kv, rt, _region, _host_addr) = rig(true, 4);
    seed(&kv, 4);
    let _ = kv.poll();
    let submits = rt.peer_copy_submits();
    assert_eq!(submits.len(), 1, "one submit per replica per poll");
    assert_eq!(
        submits[0].host_copies.len(),
        4,
        "every page of the poll is in it"
    );
    let stats = kv.sparse_stats(0);
    assert_eq!(stats.mirrored_pages, 4, "one fence marks every page");
    assert_eq!(stats.host_pages_in_use, 4);
    assert_eq!(kv.with_engine(0, |e| e.sparse_jobs_in_flight()), 0);
}

#[test]
fn a_failed_copy_returns_its_host_page() {
    let (kv, rt, _region, _host_addr) = rig(true, 2);
    seed(&kv, 2);
    rt.hold_fences(true);
    let _ = kv.poll();
    assert_eq!(kv.sparse_stats(0).host_pages_in_use, 2);
    assert_eq!(kv.sparse_stats(0).mirrored_pages, 0);

    rt.fail_fences(true);
    let _ = kv.poll();
    assert_eq!(kv.sparse_stats(0).host_pages_in_use, 0);
    assert_eq!(kv.sparse_stats(0).mirrored_pages, 0);
    assert_eq!(kv.sparse_stats(0).mirror_bytes, 0);
    assert_eq!(kv.with_engine(0, |e| e.sparse_stats().jobs_in_flight), 0);
}

#[test]
fn a_copy_that_lands_after_its_request_keeps_the_page_it_mirrors() {
    let (kv, rt, _region, _host_addr) = rig(true, 2);
    seed(&kv, 2);
    rt.hold_fences(true);
    let _ = kv.poll();
    assert_eq!(kv.sparse_stats(0).host_pages_in_use, 2);

    let lease = kv.release(RequestId(1), KvRelease::Finish);
    assert_eq!(
        kv.sparse_stats(0).host_pages_in_use,
        2,
        "a running copy keeps its host page until it reports"
    );
    rt.complete_fences();
    let _ = kv.poll();
    // The request is gone, but the pages it computed are the lease's, so the
    // copies of them stay: a prefix hit on them needs no new copy.
    assert_eq!(kv.sparse_stats(0).host_pages_in_use, 2);
    assert_eq!(kv.sparse_stats(0).mirrored_pages, 0);
    assert_eq!(kv.with_engine(0, |e| e.sparse_stats().jobs_in_flight), 0);
    drop(lease);
}

#[test]
fn a_second_request_on_the_same_prefix_copies_only_what_it_computes() {
    let (kv, rt, _region, _host_addr) = rig(true, 4);
    seed(&kv, 3);
    let _ = kv.poll();
    let page_bytes =
        usize::try_from(kv.plan().layout.as_ref().expect("allocated").leaves[0].data_bytes)
            .expect("page bytes fit usize");
    assert_eq!(kv.sparse_stats(0).host_pages_in_use, 3);
    assert_eq!(kv.sparse_stats(0).mirror_bytes, 3 * page_bytes as u64);
    let copies = rt
        .peer_copy_submits()
        .iter()
        .map(|s| s.host_copies.len())
        .sum::<usize>();
    assert_eq!(copies, 3, "one copy per page of the first request");

    // The second request shares the first one's prefix pages; only the page
    // past them is its own, so the mirror takes one more copy, not three.
    seed_id(&kv, 2, 2, 3);
    let _ = kv.poll();
    assert_eq!(
        kv.sparse_stats(0).host_pages_in_use,
        4,
        "the shared pages take no new host page"
    );
    assert_eq!(
        kv.sparse_stats(0).mirror_bytes,
        4 * page_bytes as u64,
        "and cost no new mirror bytes"
    );
    let copies = rt
        .peer_copy_submits()
        .iter()
        .map(|s| s.host_copies.len())
        .sum::<usize>();
    assert_eq!(copies, 4, "the second request copied only its own page");
    assert_eq!(kv.with_engine(0, |e| e.sparse_stats().jobs_in_flight), 0);
}

#[test]
fn a_model_without_a_sparse_leaf_mirrors_nothing() {
    let (kv, rt, _region, _host_addr) = rig(false, 2);
    seed(&kv, 2);
    let _ = kv.poll();
    assert!(rt.peer_copy_submits().is_empty());
    assert_eq!(kv.sparse_stats(0), KvSparseStats::default());
    assert_eq!(kv.with_engine(0, |e| e.sparse_stats().jobs_in_flight), 0);
}

#[test]
fn no_copy_engine_keeps_completed_pages_on_the_device() {
    let (kv, rt, _region, _host_addr) = rig_without_copy_engine(true, 4);
    seed(&kv, 3);
    let _ = kv.poll();

    assert_eq!(kv.sparse_stats(0), KvSparseStats::default());
    assert_eq!(
        kv.with_engine(0, |e| e.sparse_stats().jobs_in_flight),
        0,
        "no mirror job waits for a copier that does not exist"
    );
    for p in 0..3 {
        assert!(
            !kv.with_engine(0, |e| e.page_mirroring(engine_kv::pool::ReqId(1), p)),
            "page {p} stays on the device, pinned for no mirror copy"
        );
    }
    assert!(rt.peer_copy_submits().is_empty());
}
