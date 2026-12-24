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
//! Cross-DP-replica prefix copies on real device arenas: two replicas on two
//! GPUs, a synthetic KV spec, the page bytes a peer hit copies, and a source
//! page rewritten right after the copy is enqueued.
//!
//! Needs two CUDA GPUs and the release native libraries; run on a GPU box with
//!
//! ```text
//! gpurun 2 cargo test -p engine-rt --lib peer_gpu_tests -- --ignored --nocapture
//! ```
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::similar_names
)]

use std::time::{Duration, Instant};

use engine_core::{
    ArenaCopy, BatchRow, BatchView, CommitPhase, FenceState, HostCopy, HostStagingAlloc, KvAdmit,
    KvOp, KvRelease, RequestId, RuntimeBridge as _, StepPhase,
};
use engine_kv::{
    UnifiedKvCache,
    pool::{
        LeafId as PoolLeaf,
        testing::{TestSpec, family_prompt},
    },
};

use super::{gpu_tests::stall, *};

const PAGE: usize = 16;

/// Two accelerators and the runtime context over them, no model: what the KV
/// arena needs from the bridge.
fn two_gpu_bridge() -> RuntimeBridge {
    let rt = RuntimeBridge::open(&[0, 1]).expect("a runtime on GPUs 0 and 1");
    super::gpu_tests::assert_backend_arm(&rt);
    rt
}

/// What a fake forward leaves at arena byte `i` of replica `replica`.
fn pattern(replica: u64, i: u64) -> u8 {
    (i.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(replica * 0x1234_5678_9ABC_DEF1)
        >> 52) as u8
}

fn read_arena(rt: &mut RuntimeBridge, kv: &UnifiedKvCache, device: usize, len: usize) -> Vec<u8> {
    let host = rt.copy_tensor_to_host(kv.arena_tensor(device));
    // SAFETY: the host copy has at least `len` bytes (the arena's).
    unsafe { std::slice::from_raw_parts(rt.tensor_data(&host), len).to_vec() }
}

fn admit(tokens: &[u32], id: u64, replica: u32) -> KvAdmit<'_> {
    KvAdmit {
        id: RequestId(id),
        tokens,
        media: &[],
        through: 48,
        replica,
        hint: None,
    }
}

/// What a peer-hit test starts from: replica 1 computed a five-page prefix and
/// its arena holds [`pattern`] bytes; replica 0 admitted the same prompt and
/// its step (ops built, not applied) carries the ten copies.
struct Setup {
    kv: UnifiedKvCache,
    total: usize,
    ops: Vec<KvOp>,
    copies: Vec<(engine_core::LeafId, u32, u32)>,
}

fn full_pair() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .full("pad", 2)
        .max_batch(4)
        .max_seq_len(128)
}

/// A full leaf beside a two-page sliding window: a copy reads the whole prefix
/// of the first and the last window of the second.
fn window_and_full() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .window("w", 32, 1)
        .max_batch(4)
        .max_seq_len(128)
}

fn setup(rt: &mut RuntimeBridge) -> Setup {
    setup_with(rt, &full_pair(), 10)
}

/// [`setup`] over `ts`, whose admission must queue `copies` copies.
fn setup_with(rt: &mut RuntimeBridge, ts: &TestSpec, copies: usize) -> Setup {
    let mut s = setup_without_admission_with(rt, ts);
    let kv = &s.kv;
    let t = family_prompt(7, usize::MAX / 2, 0, 5 * PAGE + 3);
    let len = t.len() as u32;
    let row = |id, cache_len, query_len| BatchRow {
        id: RequestId(id),
        cache_len,
        query_len,
        phase: StepPhase::Prefill,
        speculative: false,
        discarded_tail: 0,
    };
    // Replica 0 admits the same prompt: five pages of two leaves are copies.
    let a = kv.admit(&admit(&t, 2, 0)).expect("admit on replica 0");
    assert_eq!(a.cached_tokens, 80);
    kv.grow(RequestId(2), len, 80).expect("grow");
    let _ = kv.build_step_for(
        0,
        &BatchView {
            forward: 2,
            rows: &[row(2, 80, 3)],
            pad_to: 1,
            decode_width: 1,
        },
    );
    let ops = kv.take_pending_ops(0);
    let queued: Vec<(engine_core::LeafId, u32, u32)> = ops
        .iter()
        .filter_map(|o| match *o {
            KvOp::PeerCopy { leaf, src, dst, .. } => Some((leaf, src, dst)),
            _ => None,
        })
        .collect();
    assert_eq!(queued.len(), copies);
    s.ops = ops;
    s.copies = queued;
    s
}

/// Replica 1 computed the five-page prefix; replica 0 has admitted nothing.
fn setup_without_admission(rt: &mut RuntimeBridge) -> Setup {
    setup_without_admission_with(rt, &full_pair())
}

fn setup_without_admission_with(rt: &mut RuntimeBridge, ts: &TestSpec) -> Setup {
    seeded(rt, ts, false)
}

/// Replica 1 computed the five-page prefix over `ts`, with admissions' copies
/// on the side stream when `side`.
fn seeded(rt: &mut RuntimeBridge, ts: &TestSpec, side: bool) -> Setup {
    let mut spec = ts.spec();
    spec.dp_degree = 2;
    let kv = UnifiedKvCache::for_test(spec, ts.pool_bytes(30));
    kv.set_cross_replica_copy_side_stream(side);
    kv.allocate(rt).expect("the arenas allocate");
    assert_eq!(kv.cross_replica_copy_side_stream(), side);
    let total = usize::try_from(kv.arena_layout().total_bytes).unwrap();

    // Replica 1's arena holds what its forwards wrote; replica 0's is zero.
    let src_bytes: Vec<u8> = (0..total as u64).map(|i| pattern(1, i)).collect();
    rt.copy_to_tensor(kv.arena_tensor(1), &src_bytes);

    // Replica 1 computed a five-page prefix: its pages are published.
    let t = family_prompt(7, usize::MAX / 2, 0, 5 * PAGE + 3);
    let len = t.len() as u32;
    kv.admit(&admit(&t, 1, 1)).expect("admit on replica 1");
    kv.grow(RequestId(1), len, 0).expect("grow");
    let row = |id, cache_len, query_len| BatchRow {
        id: RequestId(id),
        cache_len,
        query_len,
        phase: StepPhase::Prefill,
        speculative: false,
        discarded_tail: 0,
    };
    let _ = kv.build_step_for(
        1,
        &BatchView {
            forward: 1,
            rows: &[row(1, 0, len)],
            pad_to: 1,
            decode_width: 1,
        },
    );
    kv.commit(RequestId(1), &t, len, CommitPhase::Retired { forward: 1 });
    drop(kv.release(RequestId(1), KvRelease::Finish));

    Setup {
        kv,
        total,
        ops: Vec::new(),
        copies: Vec::new(),
    }
}

#[test]
#[ignore = "requires two GPUs; run //max/mach/crates/engine-rt:peer_gpu_test"]
fn a_side_stream_copy_lands_the_peer_pages_after_earlier_writes_to_them() {
    let mut rt = two_gpu_bridge();
    let ts = full_pair();
    let Setup { kv, total, .. } = seeded(&mut rt, &ts, true);
    // Replica 0's arena holds its own bytes, so a stale write shows.
    let mine: Vec<u8> = (0..total as u64).map(|i| pattern(0, i)).collect();
    rt.copy_to_tensor(kv.arena_tensor(0), &mine);
    let t = family_prompt(7, usize::MAX / 2, 0, 5 * PAGE + 3);
    let a = kv.admit(&admit(&t, 2, 0)).expect("admit on replica 0");
    assert!(a.peer_loading, "the copies run on the side stream");
    assert_eq!(a.cached_tokens, 80);
    let offset = |leaf: PoolLeaf, page: u32| {
        usize::try_from(kv.plan().block_offset(leaf, page).expect("layout")).unwrap()
    };
    let page_bytes = |leaf: PoolLeaf| {
        usize::try_from(kv.leaf_binding(engine_core::LeafId(leaf.0)).page_bytes).unwrap()
    };
    let keys = kv.with_engine(1, |e| e.chain_keys(&t, &[], 5));
    let src = kv.with_engine(1, |e| e.resident_pages(&keys));
    let mut pairs = Vec::new();
    kv.with_engine(0, |e| {
        let r = e.request(engine_kv::pool::ReqId(2)).expect("seated");
        for leaf in [PoolLeaf(0), PoolLeaf(1)] {
            for (s, d) in src[leaf.index()]
                .iter()
                .zip(&r.slots[leaf.index()].pages)
                .take(5)
            {
                pairs.push((leaf, s.expect("replica 1 holds it").0, d.0));
            }
        }
    });
    // A stale writer of the landing pages, held on replica 0's compute stream
    // before the copies go out: the copy stream waits for it.
    let release = stall(&mut rt, 0);
    for &(leaf, _, dst) in &pairs {
        rt.copy_tensor_range(
            kv.arena_tensor(0),
            offset(leaf, dst),
            kv.arena_tensor(0),
            0,
            page_bytes(leaf),
        );
    }
    // A step on replica 0 with no ops hands the copies out after it; the
    // request lands only once a poll sees them executed.
    kv.apply_ops(&mut rt, 0, &[]);
    let held = Instant::now() + Duration::from_millis(300);
    while Instant::now() < held {
        assert!(
            kv.poll().landed.is_empty(),
            "landed ahead of the stalled writer"
        );
        assert_ne!(kv.with_engine(0, |e| e.peer_copies_pending()), 0);
        std::thread::sleep(Duration::from_millis(5));
    }
    release.go();
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut landed = Vec::new();
    loop {
        landed.extend(kv.poll().landed);
        if kv.with_engine(0, |e| e.peer_copies_pending()) == 0 {
            break;
        }
        assert!(landed.is_empty(), "landed before its copies executed");
        assert!(Instant::now() < deadline, "the copy fence never completed");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(landed, vec![RequestId(2)]);
    rt.synchronize_devices();
    let dst_arena = read_arena(&mut rt, &kv, 0, total);
    for &(leaf, s, d) in &pairs {
        let n = page_bytes(leaf);
        let (so, dof) = (offset(leaf, s), offset(leaf, d));
        let want: Vec<u8> = (0..n as u64).map(|i| pattern(1, so as u64 + i)).collect();
        assert_eq!(
            &dst_arena[dof..dof + n],
            want.as_slice(),
            "leaf {leaf:?}: page {d} holds replica 1's page {s}, not the stale write"
        );
    }
    assert_eq!(
        kv.with_engine(1, engine_kv::pool::Engine::reset_prefix_cache),
        10,
        "the read pins ended with the fence"
    );
}

#[test]
#[ignore = "requires two CUDA GPUs; run under gpurun 2"]
fn a_peer_hit_copies_the_pages_and_a_rewritten_source_does_not_leak_into_them() {
    peer_hit_copies_the_pages(&full_pair(), 10, 10);
}

#[test]
#[ignore = "requires two CUDA GPUs; run under gpurun 2"]
fn a_window_and_a_full_leaf_copy_their_pages_and_a_rewritten_source_does_not_leak() {
    peer_hit_copies_the_pages(&window_and_full(), 7, 10);
}

/// A peer hit over `ts` queues `copies` copies; `freed` pages of replica 1 are
/// cached once they ran.
fn peer_hit_copies_the_pages(ts: &TestSpec, copies: usize, freed: usize) {
    let mut rt = two_gpu_bridge();
    let Setup {
        kv,
        total,
        ops,
        copies,
    } = setup_with(&mut rt, ts, copies);
    kv.apply_ops(&mut rt, 0, &ops);

    // The source pages are recycled right after the copy is enqueued: replica
    // 1's own stream overwrites them from another region of its arena. The
    // driver's events order that write after the copy, so replica 0 must still
    // see the old bytes.
    let offset = |leaf: engine_core::LeafId, page: u32| {
        usize::try_from(
            kv.plan()
                .block_offset(PoolLeaf(leaf.0), page)
                .expect("layout"),
        )
        .unwrap()
    };
    let page_bytes =
        |leaf: engine_core::LeafId| usize::try_from(kv.leaf_binding(leaf).page_bytes).unwrap();
    // The leaf's null page is never a copy source and holds other bytes.
    let null = |leaf: engine_core::LeafId| offset(leaf, kv.plan().null_id(PoolLeaf(leaf.0)).0);
    for &(leaf, src, _) in &copies {
        rt.copy_tensor_range(
            kv.arena_tensor(1),
            offset(leaf, src),
            kv.arena_tensor(1),
            null(leaf),
            page_bytes(leaf),
        );
    }

    // The fence completes and the pins end.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        drop(kv.poll());
        if kv.with_engine(0, |e| e.peer_copies_pending()) == 0 {
            break;
        }
        assert!(Instant::now() < deadline, "the copy fence never completed");
        std::thread::sleep(Duration::from_millis(1));
    }
    rt.synchronize_devices();

    let dst_arena = read_arena(&mut rt, &kv, 0, total);
    let src_arena = read_arena(&mut rt, &kv, 1, total);
    for &(leaf, src, dst) in &copies {
        let n = page_bytes(leaf);
        let (so, dof) = (offset(leaf, src), offset(leaf, dst));
        let want: Vec<u8> = (0..n as u64).map(|i| pattern(1, so as u64 + i)).collect();
        assert_eq!(
            &dst_arena[dof..dof + n],
            want.as_slice(),
            "leaf {leaf:?}: page {dst} holds replica 1's page {src} as it was at the copy"
        );
        let rewritten: Vec<u8> = (0..n as u64)
            .map(|i| pattern(1, null(leaf) as u64 + i))
            .collect();
        assert_eq!(
            &src_arena[so..so + n],
            rewritten.as_slice(),
            "leaf {leaf:?}: the source page {src} was rewritten after the copy"
        );
    }
    // Pages replica 0 did not receive are untouched.
    let touched: std::collections::HashSet<usize> = copies
        .iter()
        .flat_map(|&(leaf, _, dst)| (0..page_bytes(leaf)).map(move |i| (leaf, dst, i)))
        .map(|(leaf, dst, i)| offset(leaf, dst) + i)
        .collect();
    let stray = dst_arena
        .iter()
        .enumerate()
        .filter(|(i, b)| **b != 0 && !touched.contains(i))
        .count();
    assert_eq!(stray, 0, "{stray} bytes outside the copied pages changed");
    // The sources are free again now that the copy executed.
    assert_eq!(
        kv.with_engine(1, engine_kv::pool::Engine::reset_prefix_cache),
        freed
    );
}

/// A transfer connector that reads a suffix of any handle and records nothing:
/// enough for [`UnifiedKvCache::start_import`].
struct NoopImport;

impl engine_kv::KvTransferConnector for NoopImport {
    fn capabilities(&self) -> engine_core::disagg::DisaggCapabilities {
        engine_core::disagg::DisaggCapabilities {
            kv_import: true,
            ..Default::default()
        }
    }
    fn export(
        &self,
        _: RequestId,
        _: &engine_kv::ExportSnapshot,
        _: &[i64],
        _: Option<Duration>,
        _: &[engine_core::request::RequestImage],
    ) -> Result<std::sync::Arc<[u8]>, engine_core::disagg::KvTransferError> {
        Err(engine_core::disagg::KvTransferError::Unsupported)
    }
    fn on_release(&self, _: RequestId) -> bool {
        false
    }
    fn release_export(&self, _: &[u8]) -> bool {
        false
    }
    fn plan_import(
        &self,
        _: RequestId,
        _: &[u8],
        tokens: &[i64],
        _: &[engine_core::request::RequestImage],
    ) -> Result<usize, engine_core::disagg::KvTransferError> {
        Ok(tokens.len() - 1)
    }
    fn import_origins(&self, _: RequestId) -> Vec<engine_kv::GroupPages> {
        Vec::new()
    }
    fn start_import(
        &self,
        _: RequestId,
        _: &engine_kv::transfer::ImportTargets,
    ) -> Result<(), engine_core::disagg::KvTransferError> {
        Ok(())
    }
    fn reads_suffix(&self) -> bool {
        true
    }
    fn abort_import(&self, _: RequestId) {}
    fn poll(&self) -> engine_kv::TransferPoll {
        engine_kv::TransferPoll::default()
    }
    fn imports_in_flight(&self) -> bool {
        false
    }
    fn pending(&self) -> bool {
        false
    }
}

/// A disaggregated import on replica 0 copies the pages replica 1 holds, byte
/// for byte, and the pages its transfer is to write (every slot past the hit)
/// stay untouched by the copies.
#[test]
#[ignore = "requires two CUDA GPUs; run under gpurun 2"]
fn an_import_copies_the_peer_prefix_and_leaves_the_transfers_pages_alone() {
    let mut rt = two_gpu_bridge();
    let Setup { kv, total, .. } = setup_without_admission(&mut rt);
    kv.attach_transfer(std::sync::Arc::new(NoopImport));
    let t = family_prompt(7, usize::MAX / 2, 0, 6 * PAGE + 5);
    let wide: Vec<i64> = t.iter().map(|&x| i64::from(x)).collect();
    let imported = kv
        .plan_import(RequestId(3), b"handle", &wide, &[])
        .expect("plan");
    let reused = kv
        .start_import(
            RequestId(3),
            &t,
            &[],
            imported as u32,
            0,
            true,
            &[],
            &[],
            None,
        )
        .expect("start");
    assert_eq!(reused, 80, "the five pages replica 1 holds");
    let _ = kv.build_step_for(
        0,
        &BatchView {
            forward: 3,
            rows: &[],
            pad_to: 1,
            decode_width: 1,
        },
    );
    let copies: Vec<(engine_core::LeafId, u32, u32)> = kv
        .pending_ops(0)
        .iter()
        .filter_map(|o| match *o {
            KvOp::PeerCopy { leaf, src, dst, .. } => Some((leaf, src, dst)),
            _ => None,
        })
        .collect();
    assert_eq!(copies.len(), 10);
    kv.apply_pending_ops(&mut rt, 0);
    let deadline = Instant::now() + Duration::from_secs(30);
    while kv.with_engine(0, |e| e.peer_copies_pending()) != 0 {
        drop(kv.poll());
        assert!(Instant::now() < deadline, "the copy fence never completed");
        std::thread::sleep(Duration::from_millis(1));
    }
    rt.synchronize_devices();
    let dst_arena = read_arena(&mut rt, &kv, 0, total);
    let offset = |leaf: engine_core::LeafId, page: u32| {
        usize::try_from(
            kv.plan()
                .block_offset(PoolLeaf(leaf.0), page)
                .expect("layout"),
        )
        .unwrap()
    };
    let page_bytes =
        |leaf: engine_core::LeafId| usize::try_from(kv.leaf_binding(leaf).page_bytes).unwrap();
    let mut touched = std::collections::HashSet::new();
    for &(leaf, src, dst) in &copies {
        let n = page_bytes(leaf);
        let (so, dof) = (offset(leaf, src), offset(leaf, dst));
        let want: Vec<u8> = (0..n as u64).map(|i| pattern(1, so as u64 + i)).collect();
        assert_eq!(&dst_arena[dof..dof + n], want.as_slice(), "leaf {leaf:?}");
        touched.extend(dof..dof + n);
    }
    let stray = dst_arena
        .iter()
        .enumerate()
        .filter(|(i, b)| **b != 0 && !touched.contains(i))
        .count();
    assert_eq!(stray, 0, "{stray} bytes outside the copied pages changed");
}

#[test]
#[ignore = "requires two CUDA GPUs; run under gpurun 2"]
fn a_source_rewritten_off_the_compute_stream_waits_for_the_copy_fence() {
    // The driver's events order only the writers on the compute streams. A
    // writer on another stream (a dKV load under overlap, a NIXL import) is
    // ordered by nothing but the pins: the source page must not be recyclable
    // while the copy, held back here on a stalled stream, has not executed.
    let mut rt = two_gpu_bridge();
    let Setup {
        kv,
        total,
        ops,
        copies,
    } = setup(&mut rt);
    let offset = |leaf: engine_core::LeafId, page: u32| {
        usize::try_from(
            kv.plan()
                .block_offset(PoolLeaf(leaf.0), page)
                .expect("layout"),
        )
        .unwrap()
    };
    let page_bytes =
        |leaf: engine_core::LeafId| usize::try_from(kv.leaf_binding(leaf).page_bytes).unwrap();

    // Stall replica 0's compute stream: the copy queues behind the gate, so it
    // cannot execute until the host signals.
    let release = stall(&mut rt, 0);

    kv.apply_ops(&mut rt, 0, &ops);

    // While the copy cannot have run, its fence is pending and so are both
    // pins: the source pages cannot be recycled by anyone.
    let until = Instant::now() + Duration::from_millis(500);
    while Instant::now() < until {
        drop(kv.poll());
        assert_eq!(
            kv.with_engine(0, |e| e.peer_copies_pending()),
            10,
            "the fence completed before the copy could run"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        kv.with_engine(1, engine_kv::pool::Engine::reset_prefix_cache),
        0,
        "every source page is read-pinned while the copy is outstanding"
    );

    // The copy runs, the fence completes, the source is recyclable: only now
    // does the off-stream writer overwrite it.
    release.go();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        drop(kv.poll());
        if kv.with_engine(0, |e| e.peer_copies_pending()) == 0 {
            break;
        }
        assert!(Instant::now() < deadline, "the copy fence never completed");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        kv.with_engine(1, engine_kv::pool::Engine::reset_prefix_cache),
        10,
        "the pins ended with the fence"
    );
    for &(leaf, src, _) in &copies {
        let n = page_bytes(leaf);
        let fresh: Vec<u8> = (0..n as u64).map(|i| pattern(7, i)).collect();
        // SAFETY: the host buffer holds `n` bytes; the range is inside the arena.
        let rc = unsafe {
            max_sys_internal::m_ext_tensor_copy_from_host_range_side_stream(
                kv.arena_tensor(1).as_ptr(),
                offset(leaf, src),
                fresh.as_ptr().cast(),
                n,
            )
        };
        assert_eq!(rc, 0, "the side-stream write");
    }
    rt.synchronize_devices();

    let dst_arena = read_arena(&mut rt, &kv, 0, total);
    let src_arena = read_arena(&mut rt, &kv, 1, total);
    for &(leaf, src, dst) in &copies {
        let n = page_bytes(leaf);
        let (so, dof) = (offset(leaf, src), offset(leaf, dst));
        let want: Vec<u8> = (0..n as u64).map(|i| pattern(1, so as u64 + i)).collect();
        assert_eq!(
            &dst_arena[dof..dof + n],
            want.as_slice(),
            "leaf {leaf:?}: page {dst} holds replica 1's page {src} as it was at the copy"
        );
        let rewritten: Vec<u8> = (0..n as u64).map(|i| pattern(7, i)).collect();
        assert_eq!(
            &src_arena[so..so + n],
            rewritten.as_slice(),
            "leaf {leaf:?}: the source page {src} holds the side-stream write"
        );
    }
}

fn upload_on(rt: &mut RuntimeBridge, name: &str, bytes: &[u8], device: usize) -> TensorHandle {
    let len = i64::try_from(bytes.len()).expect("a small tensor");
    rt.upload_to_gpu_on(name, bytes, &[len], Dtype::Uint8, device)
}

fn read_back_bytes(rt: &mut RuntimeBridge, tensor: &TensorHandle, len: usize) -> Vec<u8> {
    let host = rt.copy_tensor_to_host(tensor);
    // SAFETY: the host copy holds the tensor's `len` bytes.
    unsafe { std::slice::from_raw_parts(rt.tensor_data(&host), len).to_vec() }
}

const RANGE_LEN: usize = 16 << 20;

fn wait_for(fence: &mut dyn DeviceFence) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match fence.poll() {
            FenceState::Done => return,
            FenceState::Pending => assert!(Instant::now() < deadline, "the fence never fired"),
            FenceState::Failed => panic!("the copy failed"),
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The side-stream engine at distinct nonzero offsets: device 1's arena into
/// device 0's, and device 0's arena into pinned host memory. A swapped device
/// or offset lands other bytes, or the right bytes in the wrong place.
#[test]
#[ignore = "requires two GPUs; run //max/mach/crates/engine-rt:peer_gpu_test"]
fn side_stream_copies_land_at_their_arena_offsets() {
    const LEN: usize = 4096;
    const ARENA: usize = 4 * LEN;
    let (dst_offset, src_offset, host_src) = (LEN, 3 * LEN - 256, 2 * LEN + 128);
    let mut rt = two_gpu_bridge();
    let bytes = |replica| -> Vec<u8> { (0..ARENA as u64).map(|i| pattern(replica, i)).collect() };
    let arena0 = upload_on(&mut rt, "arena0", &bytes(0), 0);
    let arena1 = upload_on(&mut rt, "arena1", &bytes(1), 1);
    rt.synchronize_devices();
    let (_region, chunks) = rt
        .alloc_host_region(LEN, LEN, LEN, 0, HostStagingAlloc::Registered, false)
        .expect("a pinned host region");
    let host = chunks.bases[0];
    let mut engine = rt
        .peer_copy_engine(&[&arena0, &arena1])
        .expect("a side-stream copy engine on two GPUs with peer access");

    let mut peer = engine.submit(
        0,
        &[ArenaCopy {
            dst_offset: dst_offset as u64,
            src_device: 1,
            src_offset: src_offset as u64,
            len: LEN,
        }],
    );
    let mut to_host = engine.submit_to_host(
        0,
        &[HostCopy {
            dst_host: host as u64,
            src_offset: host_src as u64,
            len: LEN,
        }],
    );
    wait_for(&mut *peer);
    wait_for(&mut *to_host);
    drop(engine);

    let mut want = bytes(0);
    want[dst_offset..dst_offset + LEN].copy_from_slice(&bytes(1)[src_offset..src_offset + LEN]);
    assert!(
        read_back_bytes(&mut rt, &arena0, ARENA) == want,
        "device 0's arena holds device 1's range at the destination offset and nothing else"
    );
    // SAFETY: the region holds `LEN` bytes, and the fence says the copy ran.
    let landed = unsafe { std::slice::from_raw_parts(host as *const u8, LEN) };
    assert!(
        landed == &bytes(0)[host_src..host_src + LEN],
        "the host holds device 0's range at the source offset"
    );
}

/// The batch runs on GPU 0, so it must wait for a write to its source still
/// held on GPU 1.
#[test]
#[ignore = "requires two GPUs; run //max/mach/crates/engine-rt:peer_gpu_test"]
fn cross_device_ranges_wait_for_source_writes() {
    let mut rt = two_gpu_bridge();
    let want: Vec<u8> = (0..RANGE_LEN as u64).map(|i| pattern(3, i)).collect();
    let fresh = upload_on(&mut rt, "fresh", &want, 1);
    let src = upload_on(&mut rt, "src", &vec![0; RANGE_LEN], 1);
    let dst = upload_on(&mut rt, "dst", &vec![0; RANGE_LEN], 0);
    rt.synchronize_devices();

    let release = stall(&mut rt, 1);
    rt.copy_tensor_range(&src, 0, &fresh, 0, RANGE_LEN);
    rt.copy_tensor_ranges(&[TensorRangeCopy {
        dst: &dst,
        dst_offset: 0,
        src: &src,
        src_offset: 0,
        byte_len: RANGE_LEN,
    }]);
    release.go();
    rt.synchronize_devices();
    assert!(
        read_back_bytes(&mut rt, &dst, RANGE_LEN) == want,
        "the copy read its source before GPU 1's write to it"
    );
}

/// A write to the source enqueued after the batch must wait for it, even
/// while the batch is held on GPU 0.
#[test]
#[ignore = "requires two GPUs; run //max/mach/crates/engine-rt:peer_gpu_test"]
fn source_writes_after_cross_device_ranges_wait_for_them() {
    let mut rt = two_gpu_bridge();
    let want: Vec<u8> = (0..RANGE_LEN as u64).map(|i| pattern(3, i)).collect();
    let later: Vec<u8> = (0..RANGE_LEN as u64).map(|i| pattern(4, i)).collect();
    let src = upload_on(&mut rt, "src", &want, 1);
    let rewrite = upload_on(&mut rt, "rewrite", &later, 1);
    let dst = upload_on(&mut rt, "dst", &vec![0; RANGE_LEN], 0);
    rt.synchronize_devices();

    let release = stall(&mut rt, 0);
    rt.copy_tensor_ranges(&[TensorRangeCopy {
        dst: &dst,
        dst_offset: 0,
        src: &src,
        src_offset: 0,
        byte_len: RANGE_LEN,
    }]);
    rt.copy_tensor_range(&src, 0, &rewrite, 0, RANGE_LEN);
    release.go();
    rt.synchronize_devices();
    assert!(
        read_back_bytes(&mut rt, &dst, RANGE_LEN) == want,
        "the copy read the write enqueued on its source after it"
    );
}
