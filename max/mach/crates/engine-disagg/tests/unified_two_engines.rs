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
//! A prefill engine and a decode engine in one process, both over the unified
//! KV cache (design 3.14, 8.3): real `Scheduler::new_unified` and
//! `UnifiedKvCache` on both sides, the transfer connector over the loopback
//! transport, and a host buffer per engine standing in for the arena. The
//! forward is simulated by stamping each page with a pattern naming its group
//! and slot, so a hand-off is checked byte for byte.
//!
//! The scenarios are those of `two_engines.rs` (the old manager) on the leaf
//! layout: window and full leaves are the transfer groups, an import claims
//! landing pages of its own through `try_admit`, and the connector holds a
//! lease over every page a transfer may still touch.
#![allow(clippy::cast_possible_truncation, clippy::too_many_lines)]

use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use engine_core::{
    AsyncTokenStream, BatchRow, BatchView, CommitPhase, Config, EngineError, ImportOp,
    ImportResult, KVCacheConfig, KvAdmit, KvRelease, ModelParams, SampledToken, StepPhase,
    disagg::{
        DisaggConfig, DisaggRole, Disaggregation, ImportOutputReserve, KvExport, KvImport,
        KvTransferError,
    },
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{EmbeddingSource, MediaGrid, Request, RequestId, RequestImage},
};
use engine_disagg::{
    Clock, ConnectorSetup, DisaggConnector, LeafConnector, LeafExports, LeafLayout, LoopbackFabric,
    LoopbackTransport,
};
use engine_kv::{
    ExportSnapshot, GroupPages, ImportTargets, KvTransferConnector, UnifiedKvCache,
    pool::{ReqId, testing::TestSpec, window_start_page},
};
use engine_sched::Scheduler;
use smallvec::{SmallVec, smallvec};

const PAGE: usize = 16;
const WINDOW: usize = 32;
const EOS: i64 = 2;

fn model() -> ModelParams {
    ModelParams {
        name: "test/unified-disagg".into(),
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 8,
            ..Default::default()
        }],
        page_size: PAGE,
        vocab_size: 32_000,
        eos_token_ids: smallvec![EOS],
        ..Default::default()
    }
}

fn config(role: DisaggRole, max_batch_size: usize) -> Config {
    Config {
        max_batch_size,
        max_seq_len: 512,
        enable_prefix_caching: true,
        disagg: DisaggConfig {
            role: Some(role),
            ..DisaggConfig::default()
        },
        ..Config::default()
    }
}

/// A clock tests can move forward.
struct TestClock {
    start: Instant,
    offset: Mutex<Duration>,
}

impl TestClock {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            start: Instant::now(),
            offset: Mutex::new(Duration::ZERO),
        })
    }

    fn advance(&self, by: Duration) {
        *self.offset.lock().unwrap() += by;
    }
}

impl Clock for TestClock {
    fn now(&self) -> Instant {
        self.start + *self.offset.lock().unwrap()
    }

    fn unix_ms(&self) -> u64 {
        1_000_000 + u64::try_from(self.offset.lock().unwrap().as_millis()).unwrap()
    }
}

struct Engine {
    sched: Scheduler,
    kv: Arc<UnifiedKvCache>,
    transport: Arc<LoopbackTransport>,
    connector: Arc<DisaggConnector>,
    layout: LeafLayout,
    /// The stand-in arena: the leaf units the layout addresses.
    arena: Vec<u8>,
    /// The arenas of the replica's further TP devices, if any.
    others: Vec<Vec<u8>>,
}

impl Engine {
    fn new(role: DisaggRole, fabric: &Arc<LoopbackFabric>, clock: Arc<TestClock>) -> Self {
        Self::with_seats(role, fabric, clock, 4)
    }

    fn with_seats(
        role: DisaggRole,
        fabric: &Arc<LoopbackFabric>,
        clock: Arc<TestClock>,
        seats: u32,
    ) -> Self {
        Self::with_reserve(role, fabric, clock, seats, ImportOutputReserve::Full)
    }

    /// [`Self::with_seats`] whose decoder holds an import's output as
    /// `reserve` (`--disagg-import-output-reserve`).
    fn with_reserve(
        role: DisaggRole,
        fabric: &Arc<LoopbackFabric>,
        clock: Arc<TestClock>,
        seats: u32,
        reserve: ImportOutputReserve,
    ) -> Self {
        Self::with_options(role, fabric, clock, seats, reserve, 1, false)
    }

    /// An engine whose one replica spans `devices` TP devices.
    fn with_devices(
        role: DisaggRole,
        fabric: &Arc<LoopbackFabric>,
        clock: Arc<TestClock>,
        devices: usize,
    ) -> Self {
        Self::with_options(
            role,
            fabric,
            clock,
            4,
            ImportOutputReserve::Full,
            devices,
            false,
        )
    }

    /// [`Self::with_reserve`], with reads posted from a worker thread when
    /// `asynchronous`, as the NIXL transport posts them.
    fn with_options(
        role: DisaggRole,
        fabric: &Arc<LoopbackFabric>,
        clock: Arc<TestClock>,
        seats: u32,
        reserve: ImportOutputReserve,
        devices: usize,
        asynchronous: bool,
    ) -> Self {
        let ts = TestSpec::new()
            .window("win", WINDOW as u32, 1)
            .full("kv", 2)
            .max_seq_len(512)
            .max_batch(seats);
        let kv = Arc::new(UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60)));
        Self::from_kv(
            kv,
            role,
            fabric,
            clock,
            seats,
            reserve,
            devices,
            asynchronous,
        )
    }

    /// An engine over `kv` (a spec of its own, such as a padded one).
    #[allow(clippy::too_many_arguments)] // a test fixture's knobs, all positional at call sites
    fn from_kv(
        kv: Arc<UnifiedKvCache>,
        role: DisaggRole,
        fabric: &Arc<LoopbackFabric>,
        clock: Arc<TestClock>,
        seats: u32,
        reserve: ImportOutputReserve,
        devices: usize,
        asynchronous: bool,
    ) -> Self {
        let fl = kv.fabric_layout();
        let arena = vec![0u8; fl.arena_len as usize];
        let others: Vec<Vec<u8>> = (1..devices * kv.replicas())
            .map(|_| vec![0u8; fl.arena_len as usize])
            .collect();
        let bases: Vec<usize> = std::iter::once(arena.as_ptr() as usize)
            .chain(others.iter().map(|a| a.as_ptr() as usize))
            .collect();
        let layout = LeafLayout::from_fabric(&fl, &bases, devices, true);
        // SAFETY: a read copies between the arenas of two engines on this
        // fabric, which the test keeps alive, and nothing touches them meanwhile.
        let transport = Arc::new(unsafe {
            if asynchronous {
                LoopbackTransport::new_async(fabric.clone(), bases.len())
            } else {
                LoopbackTransport::new(fabric.clone(), bases.len())
            }
        });
        let mut cfg = config(role, seats as usize);
        cfg.disagg.output_reserve = reserve;
        let connector = Arc::new(DisaggConnector::with_clock(
            ConnectorSetup {
                role,
                config: cfg.disagg.clone(),
                model_id: "test/unified-disagg".to_owned(),
                windows: layout.windows.clone(),
                kv_layout: layout.kv_layout.clone(),
                transfer: layout.transfer.clone(),
            },
            transport.clone(),
            clock,
        ));
        kv.attach_transfer(Arc::new(LeafConnector::new(
            connector.clone(),
            LeafExports::new(
                layout.leaves.clone(),
                layout.rows.clone(),
                layout.windows.clone(),
                PAGE,
            ),
        )));
        let sched = Scheduler::new(cfg, &model(), kv.clone(), None);
        Self {
            sched,
            kv,
            transport,
            connector,
            layout,
            arena,
            others,
        }
    }

    /// The pages `id` holds in transfer group `g`, by slot.
    fn pages(&self, g: usize, id: u64) -> Vec<usize> {
        let leaf = self.layout.leaves[g];
        self.kv.with_engine(0, |e| {
            e.request(ReqId(id)).map_or_else(Vec::new, |r| {
                r.slots[leaf.index()]
                    .pages
                    .iter()
                    .map(|p| p.0 as usize)
                    .collect()
            })
        })
    }

    fn device_range(&self, device: usize, g: usize, page: usize) -> std::ops::Range<usize> {
        let addr = self.layout.transfer.page_addr(g, device, page);
        let start = addr - self.layout.transfer.groups[g].bases[device] + self.unit(g);
        start..start + self.layout.transfer.groups[g].page_bytes
    }

    /// Where group `g`'s leaf unit starts within an arena.
    fn unit(&self, g: usize) -> usize {
        self.layout.transfer.groups[g].bases[0] - self.arena.as_ptr() as usize
    }

    fn arena_mut(&mut self, device: usize) -> &mut Vec<u8> {
        if device == 0 {
            &mut self.arena
        } else {
            &mut self.others[device - 1]
        }
    }

    /// What the forward would have written: every page `id` holds, stamped,
    /// on every device.
    fn write_kv(&mut self, id: u64) {
        for g in 0..self.layout.leaves.len() {
            for (slot, page) in self.pages(g, id).into_iter().enumerate() {
                if page == 0 {
                    continue;
                }
                for device in 0..=self.others.len() {
                    let range = self.device_range(device, g, page);
                    self.arena_mut(device)[range].fill(stamp(g, slot));
                }
            }
        }
    }

    fn page(&self, g: usize, page: usize) -> &[u8] {
        self.device_page(0, g, page)
    }

    fn device_page(&self, device: usize, g: usize, page: usize) -> &[u8] {
        let arena = if device == 0 {
            &self.arena
        } else {
            &self.others[device - 1]
        };
        &arena[self.device_range(device, g, page)]
    }

    /// Little pages held (referenced by a request, a lease or a pin).
    fn held(&self) -> u64 {
        self.kv.stats().leaves.iter().map(|l| l.active).sum()
    }
}

fn stamp(group: usize, slot: usize) -> u8 {
    u8::try_from((group * 31 + slot * 3 + 1) % 251).unwrap()
}

fn to_u32(t: &[i64]) -> Vec<u32> {
    t.iter().map(|&x| u32::try_from(x).unwrap()).collect()
}

fn prompt(n: usize) -> Vec<i64> {
    (0..n).map(|t| 100 + i64::try_from(t).unwrap()).collect()
}

fn base_request(id: u64, tokens: &[i64], max_new: usize) -> Request {
    Request {
        id: RequestId(id),
        prompt_tokens: tokens.iter().copied().collect(),
        max_new_tokens: max_new,
        eos_token_ids: smallvec![EOS],
        stream: Some(Arc::new(AsyncTokenStream::new(RequestId(id)))),
        ..Request::default()
    }
}

fn run(batch: ReadyBatch, tokens: &[i64]) -> ExecutionResult {
    let mut result = ExecutionResult {
        batch,
        sampled_tokens: SmallVec::new(),
        ..Default::default()
    };
    for &t in tokens {
        result.sampled_tokens.push(smallvec![SampledToken::new(t)]);
    }
    result
}

/// Prefill `tokens` on `p` as an export, stamping KV before every advance.
/// Returns the handle.
fn export(p: &mut Engine, id: u64, tokens: &[i64]) -> Arc<[u8]> {
    export_with_images(p, id, tokens, &[])
}

fn export_with_images(
    p: &mut Engine,
    id: u64,
    tokens: &[i64],
    images: &[RequestImage],
) -> Arc<[u8]> {
    let slot = Arc::new(KvExport::new(None));
    p.sched.enqueue(Request {
        images: images.iter().cloned().collect(),
        disaggregation: Some(Disaggregation::Export(Arc::clone(&slot))),
        ..base_request(id, tokens, 1)
    });
    while slot.result().is_none() {
        let batch = p.sched.construct_batch().expect("the export prefills");
        p.write_kv(id);
        p.sched.advance(&run(batch, &[777]));
    }
    slot.result().unwrap().clone().expect("exported")
}

fn import(d: &mut Engine, id: u64, tokens: &[i64], handle: Arc<[u8]>) -> Arc<AsyncTokenStream> {
    let req = Request {
        disaggregation: Some(Disaggregation::Import(Arc::new(KvImport::new(handle)))),
        ..base_request(id, tokens, 4)
    };
    let stream = req.stream.clone().unwrap();
    d.sched.enqueue(req);
    stream
}

/// Drive `d` until a batch comes out.
fn next_batch(d: &mut Engine) -> ReadyBatch {
    for _ in 0..8 {
        if let Some(batch) = d.sched.construct_batch() {
            return batch;
        }
    }
    panic!("no batch after 8 constructs");
}

/// [`next_batch`] for a decoder whose reads post from a worker thread: its
/// import lands when the worker gets to it, so keep constructing.
fn next_batch_async(d: &mut Engine) -> ReadyBatch {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if let Some(batch) = d.sched.construct_batch() {
            return batch;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("no batch within 5 s");
}

/// Poll the decoder's transfers until `done` holds.
fn settle_async(d: &mut Engine, done: impl Fn(&Engine) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        let _ = d.sched.poll_pending_saves();
        if done(d) {
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("the transfers never settled");
}

fn async_pair() -> (Engine, Engine, Arc<TestClock>) {
    let fabric = LoopbackFabric::new();
    let clock = TestClock::new();
    let p = Engine::new(DisaggRole::Export, &fabric, clock.clone());
    let d = Engine::with_options(
        DisaggRole::Import,
        &fabric,
        clock.clone(),
        4,
        ImportOutputReserve::Full,
        1,
        true,
    );
    (p, d, clock)
}

fn pair(role_p: DisaggRole) -> (Engine, Engine, Arc<TestClock>) {
    let fabric = LoopbackFabric::new();
    let clock = TestClock::new();
    let p = Engine::new(role_p, &fabric, clock.clone());
    let d = Engine::new(DisaggRole::Import, &fabric, clock.clone());
    (p, d, clock)
}

fn ring_pair() -> (Engine, Engine) {
    let fabric = LoopbackFabric::new();
    let clock = TestClock::new();
    let ts = TestSpec::new()
        .full("kv", 1)
        .paged_scratch("ring", 2)
        .max_seq_len(512)
        .max_batch(4);
    let new_engine = |role| {
        Engine::from_kv(
            Arc::new(UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60))),
            role,
            &fabric,
            clock.clone(),
            4,
            ImportOutputReserve::Full,
            1,
            false,
        )
    };
    (
        new_engine(DisaggRole::Export),
        new_engine(DisaggRole::Import),
    )
}

fn private_window_pair() -> (Engine, Engine) {
    let fabric = LoopbackFabric::new();
    let clock = TestClock::new();
    let ts = TestSpec::new()
        .window("win", WINDOW as u32, 1)
        .private_window()
        .full("kv", 2)
        .max_seq_len(512)
        .max_batch(4);
    let new_engine = |role| {
        Engine::from_kv(
            Arc::new(UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60))),
            role,
            &fabric,
            clock.clone(),
            4,
            ImportOutputReserve::Full,
            1,
            false,
        )
    };
    (
        new_engine(DisaggRole::Export),
        new_engine(DisaggRole::Import),
    )
}

fn hybrid_pair() -> (Engine, Engine) {
    let fabric = LoopbackFabric::new();
    let clock = TestClock::new();
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_seq_len(512)
        .max_batch(4);
    let new_engine = |role| {
        Engine::from_kv(
            Arc::new(UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60))),
            role,
            &fabric,
            clock.clone(),
            4,
            ImportOutputReserve::Full,
            1,
            false,
        )
    };
    (
        new_engine(DisaggRole::Export),
        new_engine(DisaggRole::Import),
    )
}

#[test]
fn a_hybrid_import_carries_the_live_rows() {
    for n in [32, 33] {
        let (mut p, mut d) = hybrid_pair();
        let tokens = prompt(n + 1);
        let handle = export(&mut p, 1, &tokens[..n]);
        let decoded = engine_disagg::KvHandle::decode_checked(&handle).expect("handle");
        assert_eq!(decoded.groups.len(), 3);
        for g in 1..3 {
            assert_eq!(decoded.groups[g].first_slot, 0);
            assert_eq!(decoded.groups[g].page_ids.len(), 1);
            let source = decoded.groups[g].page_ids[0] as usize;
            assert_ne!(source, 0);
            let range = p.device_range(0, g, source);
            p.arena_mut(0)[range].fill(0xA0 + g as u8);
        }
        import(&mut d, 7, &tokens, handle);
        let batch = next_batch(&mut d);
        assert!(!batch.sequences[0].is_prefilling);
        let live =
            d.kv.with_engine(0, |e| e.request(ReqId(7)).unwrap().rec[0].live.clone());
        for (i, target) in live.iter().enumerate() {
            assert_ne!(target.0, 0);
            assert!(
                d.page(i + 1, target.0 as usize)
                    .iter()
                    .all(|b| *b == 0xA1 + i as u8)
            );
        }
    }
}

fn ring_round_trip(n: usize) {
    let (mut p, mut d) = ring_pair();
    let tokens = prompt(n + 1);
    let handle = export(&mut p, 1, &tokens[..n]);
    let decoded = engine_disagg::KvHandle::decode_checked(&handle).expect("handle");
    assert_eq!(decoded.groups.len(), 2);
    assert_eq!(decoded.groups[1].first_slot, 0);
    assert_eq!(decoded.groups[1].page_ids.len(), 1);
    let source_row = decoded.groups[1].page_ids[0] as usize;
    let source_bytes = p.page(1, source_row).to_vec();
    import(&mut d, 7, &tokens, handle);
    let batch = next_batch(&mut d);
    assert!(!batch.sequences[0].is_prefilling);
    let target_row = d.pages(1, 7)[0];
    assert_ne!(source_row, 0);
    assert_ne!(target_row, 0);
    assert_eq!(d.page(1, target_row), source_bytes);
}

#[test]
fn an_odd_length_import_carries_the_ring_row() {
    ring_round_trip(33);
}

#[test]
fn an_even_length_import_carries_the_ring_row() {
    ring_round_trip(32);
}

#[test]
fn a_ring_changes_the_handoff_digest_for_the_same_paged_geometry() {
    let paged = TestSpec::new().full("kv", 1);
    let ring = TestSpec::new().full("kv", 1).paged_scratch("ring", 2);
    let digest = |spec: &TestSpec| {
        let kv = UnifiedKvCache::for_test(spec.spec(), spec.pool_bytes(60));
        let layout = LeafLayout::from_fabric(&kv.fabric_layout(), &[0], 1, true);
        engine_disagg::compat_digest("test/ring", &layout.kv_layout, &layout.windows)
    };
    assert_ne!(digest(&paged), digest(&ring));
}

#[test]
fn an_import_reusing_paged_kv_still_reads_the_whole_ring() {
    let (mut p, mut d) = ring_pair();
    let tokens = prompt(100);
    cache_locally(&mut d, 3, &tokens[..80], 0xEE);
    let handle = export(&mut p, 1, &tokens[..99]);
    let decoded = engine_disagg::KvHandle::decode_checked(&handle).expect("handle");
    let source_row = decoded.groups[1].page_ids[0] as usize;
    let source_bytes = p.page(1, source_row).to_vec();
    let (imported, reused) = import_reusing(&d, 7, &tokens, &handle);
    assert_eq!(imported, 99);
    assert!(reused > 0);
    let target_row = d.pages(1, 7)[0];
    assert_eq!(d.page(1, target_row), source_bytes);
}

/// Every prompt length across the window edge: the decode engine ends up with
/// exactly the exporter's bytes in every slot its first query reads, and it
/// computed none of them.
#[test]
fn an_import_delivers_the_exporters_bytes_slot_for_slot() {
    for l in [2, 17, 33, 48, 49, 60, 65, 97, 130] {
        let (mut p, mut d, _) = pair(DisaggRole::Export);
        let tokens = prompt(l);
        let n = l - 1;

        let handle = export(&mut p, 1, &tokens[..n]);
        import(&mut d, 7, &tokens, handle);
        let batch = next_batch(&mut d);
        let seq = &batch.sequences[0];
        assert!(!seq.is_prefilling, "L={l}");
        assert_eq!(seq.active_tokens.as_slice(), &[tokens[n]], "L={l}");
        assert_eq!(seq.cached_token_count, n, "L={l}");

        for g in 0..2 {
            let pages = d.pages(g, 7);
            let first = if g == 0 {
                window_start_page(WINDOW as u32, n as u32, PAGE as u32) as usize
            } else {
                0
            };
            for (slot, &page) in pages.iter().enumerate().take(n.div_ceil(PAGE)).skip(first) {
                assert!(
                    page != 0,
                    "L={l} group {g} slot {slot} holds a landing page"
                );
                assert!(
                    d.page(g, page).iter().all(|&b| b == stamp(g, slot)),
                    "L={l} group {g} slot {slot}"
                );
            }
        }
        d.kv.with_engine(0, |e| {
            engine_kv::pool::check_invariants(e).expect("invariants");
        });
    }
}

#[test]
fn the_reads_release_the_exporters_pages() {
    let (mut p, mut d, _) = pair(DisaggRole::Export);
    let before = p.held();
    let tokens = prompt(100);
    let handle = export(&mut p, 1, &tokens[..99]);
    assert!(p.held() > before, "held for the reader");

    import(&mut d, 7, &tokens, handle);
    let _ = next_batch(&mut d);
    assert!(p.sched.poll_pending_saves() || p.held() == before);
    let _ = p.sched.poll_pending_saves();
    assert_eq!(p.held(), before, "every device's read notification arrived");
    assert!(!p.kv.transfers_pending());
}

/// The engine loop polls the connector when it parks, and a busy exporter
/// never parks, so a construct alone must settle an export: after a read, a
/// release RPC or an expiry.
#[test]
fn an_exporter_settles_its_exports_on_construct_without_parking() {
    let (mut p, mut d, clock) = pair(DisaggRole::Export);
    let before = p.held();
    let distinct = |k: i64| -> Vec<i64> { (0..99).map(|t| 1_000 * k + t).collect() };

    let read = distinct(1);
    let handle = export(&mut p, 1, &read[..98]);
    import(&mut d, 7, &read, handle);
    let _ = next_batch(&mut d);
    assert!(p.sched.construct_batch().is_none());
    assert_eq!(p.held(), before, "settled by the read notifications");

    let handle = export(&mut p, 2, &distinct(2));
    assert!(p.kv.release_export(&handle));
    assert!(p.sched.construct_batch().is_none());
    assert_eq!(p.held(), before, "settled by the release RPC");

    let _ = export(&mut p, 3, &distinct(3));
    clock.advance(Duration::from_secs(31));
    assert!(p.sched.construct_batch().is_none());
    assert_eq!(p.held(), before, "settled by the lease deadline");
    assert!(!p.kv.transfers_pending());
}

#[test]
fn the_decode_engine_streams_the_first_token_and_keeps_decoding() {
    let (mut p, mut d, _) = pair(DisaggRole::Export);
    let tokens = prompt(40);
    let handle = export(&mut p, 1, &tokens[..39]);
    let stream = import(&mut d, 7, &tokens, handle);

    let first = next_batch(&mut d);
    d.sched.advance(&run(first, &[501]));
    let second = d.sched.construct_batch().unwrap();
    assert_eq!(second.sequences[0].active_tokens.as_slice(), &[501]);
    assert_eq!(second.sequences[0].cached_token_count, 40);
    d.sched.advance(&run(second, &[EOS]));
    assert_eq!(stream.drain_all(), vec![501, EOS]);
    assert!(stream.is_done());
    assert_eq!(
        d.kv.stats().seated,
        0,
        "the finished import released its seat"
    );
}

#[test]
fn a_failed_read_falls_back_and_releases_the_export() {
    let (mut p, mut d, _) = pair(DisaggRole::Export);
    let before = p.held();
    let tokens = prompt(60);
    let handle = export(&mut p, 1, &tokens[..59]);

    d.transport.fail_next_read();
    import(&mut d, 7, &tokens, Arc::clone(&handle));
    let batch = next_batch(&mut d);
    assert!(batch.sequences[0].is_prefilling, "computed locally instead");
    assert_eq!(batch.sequences[0].active_tokens.len(), 60);

    let _ = p.sched.poll_pending_saves();
    assert_eq!(p.held(), before, "terminal failure sent a drop");
    assert!(!p.kv.release_export(&handle), "idempotent");
}

#[test]
fn an_expired_lease_returns_the_pages_and_its_late_reader_computes_locally() {
    let (mut p, mut d, clock) = pair(DisaggRole::Export);
    let before = p.held();
    let tokens = prompt(60);
    let handle = export(&mut p, 1, &tokens[..59]);

    clock.advance(Duration::from_secs(31));
    let _ = p.sched.poll_pending_saves();
    assert_eq!(p.held(), before);

    import(&mut d, 7, &tokens, handle);
    let batch = next_batch(&mut d);
    assert!(batch.sequences[0].is_prefilling);
}

#[test]
fn a_read_that_never_finishes_times_out_into_a_local_prefill() {
    let (mut p, mut d, clock) = pair(DisaggRole::Export);
    let d_before = d.held();
    let tokens = prompt(60);
    let handle = export(&mut p, 1, &tokens[..59]);

    d.transport.hold_reads(true);
    import(&mut d, 7, &tokens, handle);
    assert!(d.sched.construct_batch().is_none());
    assert!(d.sched.imports_in_flight());

    clock.advance(Duration::from_secs(11));
    let batch = next_batch(&mut d);
    assert!(batch.sequences[0].is_prefilling);
    // The stuck read's pages stay out of the pool while it may still write.
    d.sched.advance(&run(batch, &[EOS]));
    assert_ne!(d.held(), d_before);

    d.transport.complete_reads();
    let _ = d.sched.poll_pending_saves();
    assert_eq!(d.held(), d_before);
}

#[test]
fn a_read_stuck_past_quarantine_leaks_its_pages_rather_than_reuse_them() {
    let (mut p, mut d, clock) = pair(DisaggRole::Export);
    let d_before = d.held();
    let tokens = prompt(60);
    let handle = export(&mut p, 1, &tokens[..59]);

    d.transport.hold_reads(true);
    import(&mut d, 7, &tokens, handle);
    assert!(d.sched.construct_batch().is_none());
    clock.advance(Duration::from_secs(11));
    let batch = next_batch(&mut d);
    d.sched.advance(&run(batch, &[EOS]));
    let held = d.held();
    assert_ne!(held, d_before);

    clock.advance(Duration::from_secs(61));
    let _ = d.sched.poll_pending_saves();
    assert_eq!(d.held(), held, "leaked, never reused");
    assert_eq!(
        (d.transport.tracked_reads(), d.transport.attached_peers()),
        (1, 1),
        "a read that may still write keeps its transfer and peer"
    );

    d.transport.complete_reads();
    let _ = d.sched.poll_pending_saves();
    assert_eq!(
        (d.transport.tracked_reads(), d.transport.attached_peers()),
        (0, 0)
    );
    assert_eq!(d.held(), held, "its pages stay leaked");
}

/// A leaked read is no longer pending, so an idle decoder parks over it, but it
/// stays settling until the transport reports it terminal, which the shutdown
/// drain waits for.
#[test]
fn a_leaked_read_settles_without_holding_the_engine_awake() {
    let (mut p, mut d, clock) = pair(DisaggRole::Export);
    let tokens = prompt(60);
    let handle = export(&mut p, 1, &tokens[..59]);

    d.transport.hold_reads(true);
    import(&mut d, 7, &tokens, handle);
    assert!(d.sched.construct_batch().is_none());
    clock.advance(Duration::from_secs(11));
    let batch = next_batch(&mut d);
    d.sched.advance(&run(batch, &[EOS]));
    assert!(d.kv.transfers_pending(), "quarantined");
    assert!(!d.kv.transfers_settling());

    clock.advance(Duration::from_secs(61));
    let _ = d.sched.poll_pending_saves();
    assert!(
        !d.kv.transfers_pending(),
        "leaked reads let the engine park"
    );
    assert!(d.kv.transfers_settling(), "but the NIC may still write");

    d.transport.complete_reads();
    let _ = d.sched.poll_pending_saves();
    assert!(!d.kv.transfers_pending());
    assert!(!d.kv.transfers_settling());
}

/// A read that completes inside the clock-skew margin before the lease
/// deadline is not trusted: the import computes locally and commits nothing.
#[test]
fn a_read_landing_inside_the_skew_margin_computes_locally() {
    let (mut p, mut d, clock) = pair(DisaggRole::Export);
    let tokens = prompt(60);
    let slot = Arc::new(KvExport::new(Some(Duration::from_secs(8))));
    p.sched.enqueue(Request {
        disaggregation: Some(Disaggregation::Export(Arc::clone(&slot))),
        ..base_request(1, &tokens[..59], 1)
    });
    let batch = p.sched.construct_batch().unwrap();
    p.write_kv(1);
    p.sched.advance(&run(batch, &[777]));
    let handle = slot.result().unwrap().clone().expect("exported");

    d.transport.hold_reads(true);
    import(&mut d, 7, &tokens, handle);
    assert!(d.sched.construct_batch().is_none());
    assert!(d.sched.imports_in_flight());
    clock.advance(Duration::from_millis(6_500));
    d.transport.complete_reads();
    let batch = next_batch(&mut d);
    let seq = &batch.sequences[0];
    assert!(seq.is_prefilling, "computed locally instead");
    assert_eq!(seq.active_tokens.len(), 60);
    assert_eq!(
        seq.cached_token_count, 0,
        "the untrusted pages never reached the prefix cache"
    );
}

/// The exporter's lease lapses under a pending read and its pages go to
/// another request, so the read lands that request's bytes. The importer must
/// not trust them: it computes locally and neither a hit nor a later request
/// can reach the foreign bytes.
#[test]
fn a_read_of_pages_the_exporter_reused_is_never_trusted_or_published() {
    // Outside every `stamp`, which stays below 251.
    const FOREIGN: u8 = 0xFE;

    let (mut p, mut d, clock) = pair(DisaggRole::Export);
    let p_before = p.held();
    let tokens = prompt(60);
    let n = 59;
    let handle = export(&mut p, 1, &tokens[..n]);

    d.transport.hold_reads(true);
    import(&mut d, 7, &tokens, handle);
    assert!(d.sched.construct_batch().is_none());
    assert!(d.sched.imports_in_flight());
    let landing: Vec<usize> = d.pages(1, 7).into_iter().filter(|&pg| pg != 0).collect();
    assert!(!landing.is_empty(), "the import claimed landing pages");

    // The importer stalls past the lease, so the exporter frees the pages and
    // another request takes them over.
    clock.advance(Duration::from_secs(31));
    let _ = p.sched.poll_pending_saves();
    assert_eq!(p.held(), p_before, "the lapsed lease returned the pages");
    let other: Vec<i64> = prompt(n).into_iter().map(|t| t + 5_000).collect();
    let _ = export(&mut p, 2, &other);
    assert!(p.held() > p_before, "the new request holds pages");
    p.arena.fill(FOREIGN);

    d.transport.complete_reads();
    assert!(
        landing
            .iter()
            .any(|&pg| d.page(1, pg).iter().all(|&b| b == FOREIGN)),
        "the read carried the other request's bytes, so the check below bites"
    );

    let batch = next_batch(&mut d);
    let seq = &batch.sequences[0];
    assert!(seq.is_prefilling, "computed locally instead");
    assert_eq!(seq.active_tokens.len(), tokens.len());
    assert_eq!(
        seq.cached_token_count, 0,
        "the foreign pages are not attended over"
    );
    assert_eq!(
        d.kv.resident_prefix_pages(0, &to_u32(&tokens), &[]),
        0,
        "nothing the read landed reached the prefix cache"
    );
    d.kv.with_engine(0, |e| {
        engine_kv::pool::check_invariants(e).expect("invariants");
    });
}

#[test]
fn a_handle_for_other_tokens_is_computed_locally() {
    let (mut p, mut d, _) = pair(DisaggRole::Export);
    let tokens = prompt(40);
    let handle = export(&mut p, 1, &tokens[..39]);
    let mut other = tokens.clone();
    other[5] += 1;
    import(&mut d, 7, &other, handle);
    let batch = next_batch(&mut d);
    assert!(batch.sequences[0].is_prefilling);
}

#[test]
fn cancelling_mid_read_holds_the_pages_until_the_read_settles() {
    let (mut p, mut d, _) = pair(DisaggRole::Export);
    let before = d.held();
    let tokens = prompt(60);
    let handle = export(&mut p, 1, &tokens[..59]);

    d.transport.hold_reads(true);
    let stream = import(&mut d, 7, &tokens, handle);
    assert!(d.sched.construct_batch().is_none());
    d.sched.request_manager().enqueue_cancel(RequestId(7));
    assert!(d.sched.construct_batch().is_none());
    assert!(stream.is_done());
    assert_ne!(d.held(), before, "the landing pages stay out of the pool");
    assert_eq!(d.kv.stats().seated, 0, "but the seat is free");

    let _ = p.sched.poll_pending_saves();
    assert!(
        p.kv.transfers_pending(),
        "a cancelled reader may still access source pages"
    );

    d.transport.complete_reads();
    let _ = d.sched.poll_pending_saves();
    assert_eq!(d.held(), before);
    // The cancel sent the exporter a drop, so its pages went too.
    let _ = p.sched.poll_pending_saves();
    assert!(!p.kv.transfers_pending());
}

/// An import writes only its own landing pages: a prompt the decode engine
/// already caches is neither claimed as a hit nor overwritten, and once the
/// transfer landed the imported pages publish like computed ones.
#[test]
fn an_import_never_writes_a_cached_prefix_and_publishes_what_it_landed() {
    let (mut p, mut d, _) = pair(DisaggRole::Export);
    let tokens = prompt(60);
    let n = 59;

    // The decode engine computes (and caches) the same prompt first.
    d.sched.enqueue(base_request(3, &tokens[..n], 1));
    // `construct_batch` drains the arrival, so `has_work` is only trustworthy
    // after it.
    while let Some(batch) = d.sched.construct_batch() {
        d.write_kv(3);
        d.sched.advance(&run(batch, &[EOS]));
    }
    let cached = d.kv.resident_prefix_pages(0, &to_u32(&tokens), &[]);
    assert!(cached > 0, "the prompt is cached locally");
    // Wipe the cached bytes: an import must not rely on them.
    d.arena.fill(0);

    let handle = export(&mut p, 1, &tokens[..n]);
    import(&mut d, 7, &tokens, handle);
    let batch = next_batch(&mut d);
    assert_eq!(batch.sequences[0].cached_token_count, n);
    for g in 0..2 {
        let first = if g == 0 {
            window_start_page(WINDOW as u32, n as u32, PAGE as u32) as usize
        } else {
            0
        };
        for (slot, &page) in d
            .pages(g, 7)
            .iter()
            .enumerate()
            .take(n.div_ceil(PAGE))
            .skip(first)
        {
            assert!(
                d.page(g, page).iter().all(|&b| b == stamp(g, slot)),
                "group {g} slot {slot} was landed, not inherited"
            );
        }
    }
    d.kv.with_engine(0, |e| {
        engine_kv::pool::check_invariants(e).expect("invariants");
    });
}

/// The decode engine publishes what the transfer landed like it would pages it
/// computed: a later request with the same prompt hits them.
#[test]
fn a_landed_import_publishes_its_full_pages_to_the_prefix_cache() {
    let (mut p, mut d, _) = pair(DisaggRole::Export);
    let tokens = prompt(60);
    let n = 59;
    let handle = export(&mut p, 1, &tokens[..n]);
    let as_u32 = to_u32(&tokens);
    assert_eq!(
        d.kv.resident_prefix_pages(0, &as_u32, &[]),
        0,
        "nothing cached yet"
    );
    import(&mut d, 7, &tokens, handle);
    let _ = next_batch(&mut d);
    assert_eq!(
        d.kv.resident_prefix_pages(0, &as_u32, &[]),
        (n / PAGE) as u32,
        "every full imported page is a prefix hit"
    );
}

/// A decoder grant holds a seat before any pages: a local request waits behind
/// it, a second grant is refused, and releasing it frees the seat.
/// Under incremental output reserve (#104111) a grant is priced at its
/// prompt and expected output, the consumed import lands, and the decoder
/// grows the row past what the grant priced through ordinary growth.
#[test]
fn an_incremental_decoder_grants_lands_and_decodes_an_import() {
    let fabric = LoopbackFabric::new();
    let clock = TestClock::new();
    let mut p = Engine::new(DisaggRole::Export, &fabric, clock.clone());
    let mut d = Engine::with_reserve(
        DisaggRole::Import,
        &fabric,
        clock,
        4,
        ImportOutputReserve::Incremental,
    );
    let tokens = prompt(40);
    let mut reply = d.sched.request_manager().reserve_kv_import(
        RequestId(7),
        tokens.clone(),
        4,
        Duration::from_secs(30),
        None,
    );
    let _ = d.sched.construct_batch();
    let grant = reply
        .try_recv()
        .expect("reservation command processed")
        .expect("granted");
    let handle = export(&mut p, 1, &tokens[..39]);
    let req = Request {
        disaggregation: Some(Disaggregation::Import(Arc::new(KvImport::new(handle)))),
        ..base_request(7, &tokens, 4)
    };
    let stream = req.stream.clone().unwrap();
    let (consumed, mut answer) = tokio::sync::oneshot::channel();
    d.sched
        .request_manager()
        .consume_kv_import(req, grant.token, consumed);
    let first = next_batch(&mut d);
    answer
        .try_recv()
        .expect("consume answered")
        .expect("consumed");
    d.sched.advance(&run(first, &[501]));
    for token in [502, 503, EOS] {
        let batch = d.sched.construct_batch().expect("a decode step");
        d.sched.advance(&run(batch, &[token]));
    }
    assert_eq!(stream.drain_all(), vec![501, 502, 503, EOS]);
    assert!(stream.is_done());
    assert_eq!(
        d.kv.stats().seated,
        0,
        "the finished import released its seat"
    );
}

#[test]
fn an_unused_grant_reserves_a_seat_before_local_admission() {
    let fabric = LoopbackFabric::new();
    let clock = TestClock::new();
    let mut d = Engine::with_seats(DisaggRole::Import, &fabric, clock, 1);
    let tokens = prompt(40);
    let reserve = |d: &mut Engine, id: u64| {
        let mut reply = d.sched.request_manager().reserve_kv_import(
            RequestId(id),
            tokens.clone(),
            4,
            Duration::from_secs(30),
            None,
        );
        let _ = d.sched.construct_batch();
        reply.try_recv().expect("reservation command processed")
    };
    let grant = reserve(&mut d, 1).expect("a seat is free");
    d.sched.enqueue(base_request(2, &prompt(20), 4));
    assert!(
        d.sched.construct_batch().is_none(),
        "the grant holds the only seat"
    );
    assert!(matches!(
        reserve(&mut d, 3),
        Err(EngineError::ImportCapacityExhausted(_))
    ));
    assert_eq!(d.kv.stats().seated, 0, "a grant claims no pages");

    d.sched.request_manager().release_kv_import(grant.token);
    let batch = d
        .sched
        .construct_batch()
        .expect("the released seat admits local work");
    assert_eq!(batch.sequences[0].id, RequestId(2));
    assert!(batch.sequences[0].is_prefilling);
}

#[test]
fn engines_report_matching_capabilities() {
    let (p, d, _) = pair(DisaggRole::Export);
    let (pc, dc) = (p.connector.capabilities(), d.connector.capabilities());
    assert!(pc.kv_export && !pc.kv_import);
    assert!(dc.kv_import && !dc.kv_export);
    assert_eq!(pc.compat_digest, dc.compat_digest);
    assert_eq!(pc.transport, "loopback");
    assert_eq!(pc.page_size, 16);
    assert_eq!(p.kv.transfer_capabilities(), Some(pc));
    assert!(p.kv.export_admission().is_ok());
}

/// A request that opted out of the prefix cache never exports: its pages are
/// salted, no reader could use them.
#[test]
fn a_bypass_request_does_not_export() {
    let (mut p, _, _) = pair(DisaggRole::Export);
    let tokens = prompt(40);
    let slot = Arc::new(KvExport::new(None));
    p.sched.enqueue(Request {
        disaggregation: Some(Disaggregation::Export(Arc::clone(&slot))),
        prefix_cache_policy: engine_core::PrefixCachePolicy::Bypass,
        ..base_request(1, &tokens, 1)
    });
    while slot.result().is_none() {
        let batch = p.sched.construct_batch().expect("prefill");
        p.write_kv(1);
        p.sched.advance(&run(batch, &[777]));
    }
    assert!(slot.result().unwrap().is_err());
}

#[test]
fn malformed_export_origins_fail_before_a_lease_is_minted() {
    let fabric = LoopbackFabric::new();
    let p = Engine::new(DisaggRole::Export, &fabric, TestClock::new());
    let snapshot = ExportSnapshot {
        num_tokens: 1,
        replica: 0,
        groups: (0..2)
            .map(|group_index| GroupPages {
                group_index,
                first_slot: 0,
                pages: vec![0],
                origins: vec![engine_kv::PageOrigin {
                    loaded_from_dkv: true,
                    sources: vec![Arc::new(engine_kv::DkvSource::default())],
                    ..Default::default()
                }],
            })
            .collect(),
    };
    let id = RequestId(9);
    assert!(matches!(
        p.connector.export(id, &snapshot, &[7], None, &[]),
        Err(KvTransferError::InvalidHandle(_))
    ));
    assert!(!p.connector.on_release(id));
}

#[test]
fn real_connector_round_trip_keeps_origin_without_a_peer_endpoint() {
    let fabric = LoopbackFabric::new();
    let p = Engine::new(DisaggRole::Export, &fabric, TestClock::new());
    let d = Engine::new(DisaggRole::Import, &fabric, TestClock::new());
    let restored = engine_kv::PageOrigin {
        loaded_from_dkv: true,
        unknown: false,
        sources: Vec::new(),
    };
    let snapshot = ExportSnapshot {
        num_tokens: 48,
        replica: 0,
        groups: vec![
            GroupPages {
                group_index: 0,
                first_slot: 1,
                pages: vec![1, 2],
                origins: vec![
                    restored.clone(),
                    engine_kv::PageOrigin {
                        unknown: true,
                        ..Default::default()
                    },
                ],
            },
            GroupPages {
                group_index: 1,
                first_slot: 0,
                pages: vec![1, 2, 3],
                origins: vec![restored.clone(), engine_kv::PageOrigin::default(), restored],
            },
        ],
    };
    let tokens = vec![7; 49];
    let handle = p
        .connector
        .export(RequestId(1), &snapshot, &tokens[..48], None, &[])
        .unwrap();
    assert_eq!(p.connector.capabilities().schema_version, 1);
    assert_eq!(
        d.connector
            .plan_import(RequestId(2), &handle, &tokens, &[])
            .unwrap(),
        48
    );
    let origins = d.connector.import_origins(RequestId(2));
    for (actual, expected) in origins.iter().zip(&snapshot.groups) {
        assert_eq!(actual.first_slot, expected.first_slot);
        assert!(actual.pages.is_empty());
        assert_eq!(actual.origins, expected.origins);
    }
    d.connector.abort_import(RequestId(2));
    let mut invalid = engine_disagg::KvHandle::decode_checked(&handle).unwrap();
    invalid.groups[0].origins[0].source_indices.push(0);
    assert!(matches!(
        d.connector
            .plan_import(RequestId(3), &invalid.encode_to_bytes(), &tokens, &[]),
        Err(KvTransferError::InvalidHandle(_))
    ));
}

#[test]
fn a_legacy_import_preserves_unknown_origins_and_retires_the_source_lease() {
    let fabric = LoopbackFabric::new();
    let p = Engine::new(DisaggRole::Export, &fabric, TestClock::new());
    let d = Engine::new(DisaggRole::Import, &fabric, TestClock::new());
    let snapshot = ExportSnapshot {
        num_tokens: 1,
        replica: 0,
        groups: (0..2)
            .map(|group_index| GroupPages {
                group_index,
                first_slot: 0,
                pages: vec![0],
                origins: vec![engine_kv::PageOrigin::default()],
            })
            .collect(),
    };
    let handle = p
        .connector
        .export(RequestId(1), &snapshot, &[7], None, &[])
        .unwrap();
    let mut legacy = engine_disagg::KvHandle::decode_checked(&handle).unwrap();
    for group in &mut legacy.groups {
        group.origins.clear();
        group.tensor_bytes = 0;
    }
    assert!(p.connector.on_release(RequestId(1)));
    assert_eq!(
        d.connector
            .plan_import(RequestId(2), &legacy.encode_to_bytes(), &[7, 8], &[])
            .unwrap(),
        1
    );
    let origins = d.connector.import_origins(RequestId(2));
    assert!(
        origins
            .iter()
            .flat_map(|group| &group.origins)
            .all(|origin| origin.unknown && origin.sources.is_empty())
    );
    d.connector
        .start_import(
            RequestId(2),
            &engine_kv::ImportTargets {
                num_tokens: 1,
                replica: 0,
                groups: snapshot.groups,
            },
        )
        .unwrap();
    assert_eq!(
        d.connector.poll().imports,
        vec![(RequestId(2), engine_core::disagg::ImportOutcome::Landed)]
    );
    assert_eq!(p.connector.poll().released, vec![RequestId(1)]);
    assert_eq!(d.transport.attached_peers(), 0);
    assert_eq!(d.transport.tracked_reads(), 0);
}

fn test_image() -> RequestImage {
    RequestImage {
        content_key: 1234,
        image_token_indices: smallvec![4, 5, 6, 7],
        num_tokens: 4,
        source: EmbeddingSource::HostBytes(Arc::from(vec![0u8; 32])),
        grid: MediaGrid::Image { h: 2, w: 2 },
        positions: None,
    }
}

#[test]
fn media_handle_rejects_different_content_or_placeholder_spans() {
    let (mut p, d, _) = pair(DisaggRole::Export);
    let tokens = prompt(60);
    let image = test_image();
    let handle = export_with_images(&mut p, 1, &tokens[..59], std::slice::from_ref(&image));
    let mut different_content = image.clone();
    different_content.content_key += 1;
    let mut different_span = image.clone();
    different_span.image_token_indices[0] -= 1;
    // The replayed last token is computed locally, so no placeholder may sit there.
    let mut at_replayed_token = image.clone();
    at_replayed_token.image_token_indices = smallvec![59];
    for images in [
        vec![],
        vec![different_content],
        vec![different_span],
        vec![at_replayed_token],
    ] {
        assert!(matches!(
            d.connector
                .plan_import(RequestId(7), &handle, &tokens, &images),
            Err(KvTransferError::TokenMismatch)
        ));
    }
    let text_handle = export(&mut p, 2, &tokens[..59]);
    assert!(matches!(
        d.connector.plan_import(
            RequestId(8),
            &text_handle,
            &tokens,
            std::slice::from_ref(&image)
        ),
        Err(KvTransferError::TokenMismatch)
    ));
    assert_eq!(
        d.connector
            .plan_import(RequestId(7), &handle, &tokens, &[image])
            .unwrap(),
        59
    );
}

#[test]
fn imported_media_retains_images_and_publishes_media_hashes() {
    for fail_read in [false, true] {
        let (mut p, mut d, _) = pair(DisaggRole::Export);
        let tokens = prompt(60);
        let image = test_image();
        let handle = export_with_images(&mut p, 1, &tokens[..59], std::slice::from_ref(&image));
        let req = Request {
            images: smallvec![image.clone()],
            media_content_keys: smallvec![image.content_key],
            disaggregation: Some(Disaggregation::Import(Arc::new(KvImport::new(handle)))),
            ..base_request(7, &tokens, 4)
        };
        let spans = req.media_hash_spans();
        if fail_read {
            d.transport.fail_next_read();
        }
        d.sched.enqueue(req);
        let batch = next_batch(&mut d);
        let req = d
            .sched
            .requests()
            .get(RequestId(7))
            .expect("active media request");
        assert_eq!(req.images[0].content_key, image.content_key);
        assert_eq!(req.images[0].image_token_indices, image.image_token_indices);
        assert_eq!(batch.sequences[0].is_prefilling, fail_read);
        if fail_read {
            assert_eq!(batch.sequences[0].images[0].content_key, image.content_key);
            assert_eq!(
                batch.sequences[0].images[0].image_token_indices,
                image.image_token_indices
            );
        } else {
            assert!(batch.sequences[0].images.is_empty());
            assert_eq!(d.kv.resident_prefix_pages(0, &to_u32(&tokens), &spans), 3);
            assert_eq!(d.kv.resident_prefix_pages(0, &to_u32(&tokens), &[]), 0);
        }
    }
}

/// A padded leaf hands off its whole stride: the importer's pages hold the
/// exporter's bytes, pad included, at `page * stride`.
#[test]
fn a_padded_leaf_hands_off_its_whole_stride() {
    let ts = TestSpec::new()
        .full("a", 5)
        .full_bytes("b", 7_360_512)
        .stride_aligned()
        .padding(0.1)
        .max_seq_len(512)
        .max_batch(4);
    let engine = |role, fabric: &Arc<LoopbackFabric>, clock: Arc<TestClock>| {
        let kv = Arc::new(UnifiedKvCache::for_test_padded(
            ts.spec(),
            ts.pool_bytes(12),
            0.1,
        ));
        Engine::from_kv(
            kv,
            role,
            fabric,
            clock,
            4,
            ImportOutputReserve::Full,
            1,
            false,
        )
    };
    let fabric = LoopbackFabric::new();
    let clock = TestClock::new();
    let mut p = engine(DisaggRole::Export, &fabric, clock.clone());
    let mut d = engine(DisaggRole::Import, &fabric, clock);
    assert_eq!(
        p.layout.transfer.groups[1].page_bytes, 7_536_640,
        "the stride"
    );
    assert_eq!(
        p.layout.transfer.groups[1].tensor_bytes as u64,
        p.kv.fabric_layout().leaves[1].blocks * 7_536_640
    );
    let tokens = prompt(49);
    let n = 48;
    let handle = export(&mut p, 1, &tokens[..n]);
    import(&mut d, 7, &tokens, handle);
    let batch = next_batch(&mut d);
    assert_eq!(batch.sequences[0].cached_token_count, n);
    for g in 0..2 {
        for (slot, &page) in d.pages(g, 7).iter().enumerate().take(n.div_ceil(PAGE)) {
            assert!(page != 0, "group {g} slot {slot}");
            let bytes = d.page(g, page);
            assert_eq!(bytes.len(), d.layout.transfer.groups[g].page_bytes);
            assert!(
                bytes.iter().all(|&b| b == stamp(g, slot)),
                "group {g} slot {slot}"
            );
        }
    }
}

/// A read a worker posts lands the exporter's bytes just as an inline one
/// does, and releases the exporter's pages.
#[test]
fn a_queued_read_lands_when_its_worker_posts_it() {
    let (mut p, mut d, _) = async_pair();
    let before = p.held();
    let tokens = prompt(60);
    let handle = export(&mut p, 1, &tokens[..59]);

    d.transport.pause_posting(true);
    import(&mut d, 7, &tokens, handle);
    assert!(d.sched.construct_batch().is_none(), "queued, not landed");
    assert!(d.sched.imports_in_flight());
    d.transport.pause_posting(false);

    let batch = next_batch_async(&mut d);
    let seq = &batch.sequences[0];
    assert!(!seq.is_prefilling, "the import landed");
    assert_eq!(seq.cached_token_count, 59);
    for g in 0..2 {
        for (slot, &page) in d
            .pages(g, 7)
            .iter()
            .enumerate()
            .take(59usize.div_ceil(PAGE))
        {
            if g == 0 && page == 0 {
                continue;
            }
            assert!(
                d.page(g, page).iter().all(|&b| b == stamp(g, slot)),
                "group {g} slot {slot}"
            );
        }
    }
    let _ = p.sched.poll_pending_saves();
    assert_eq!(p.held(), before, "every device's read notification arrived");
}

/// An import cancelled while its read is still queued settles at once: the
/// worker never posts it, so nothing writes the landing pages.
#[test]
fn an_abort_while_queued_never_posts_and_frees_the_pages_at_once() {
    let (mut p, mut d, _) = async_pair();
    let before = d.held();
    let tokens = prompt(60);
    let handle = export(&mut p, 1, &tokens[..59]);

    d.transport.pause_posting(true);
    let stream = import(&mut d, 7, &tokens, handle);
    assert!(d.sched.construct_batch().is_none());
    d.sched.request_manager().enqueue_cancel(RequestId(7));
    assert!(d.sched.construct_batch().is_none());
    assert!(stream.is_done());

    settle_async(&mut d, |d| d.held() == before);
    d.transport.pause_posting(false);
    // Give a worker that wrongly posted time to copy.
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        d.arena.iter().all(|&b| b == 0),
        "a cancelled queued read must not write"
    );
    let _ = p.sched.poll_pending_saves();
    assert!(
        !p.kv.transfers_pending(),
        "the cancel sent the exporter a drop"
    );
}

/// A cancel that loses the race to the worker leaves the part posting: the
/// landing pages stay held until the read ends, then free.
#[test]
fn an_abort_while_posting_holds_the_pages_until_the_read_ends() {
    let (mut p, mut d, _) = async_pair();
    let before = d.held();
    let tokens = prompt(60);
    let handle = export(&mut p, 1, &tokens[..59]);

    d.transport.hold_posting(true);
    let stream = import(&mut d, 7, &tokens, handle);
    let deadline = Instant::now() + Duration::from_secs(5);
    while d.transport.reads_posting() == 0 {
        assert!(Instant::now() < deadline, "the worker never took the read");
        let _ = d.sched.construct_batch();
        std::thread::sleep(Duration::from_millis(1));
    }
    d.sched.request_manager().enqueue_cancel(RequestId(7));
    let _ = d.sched.construct_batch();
    assert!(stream.is_done());
    let _ = d.sched.poll_pending_saves();
    assert_ne!(d.held(), before, "the read may still write its pages");

    d.transport.hold_posting(false);
    settle_async(&mut d, |d| d.held() == before);
}

/// A read that fails after queueing reports through the poll, and the import
/// falls back to a local prefill.
#[test]
fn a_failed_queued_read_falls_back_and_releases_the_export() {
    let (mut p, mut d, _) = async_pair();
    let before = p.held();
    let tokens = prompt(60);
    let handle = export(&mut p, 1, &tokens[..59]);

    d.transport.fail_next_read();
    import(&mut d, 7, &tokens, Arc::clone(&handle));
    let batch = next_batch_async(&mut d);
    assert!(batch.sequences[0].is_prefilling, "computed locally instead");
    assert_eq!(batch.sequences[0].active_tokens.len(), 60);

    let _ = p.sched.poll_pending_saves();
    assert_eq!(p.held(), before, "terminal failure sent a drop");
}

/// Run `tokens` as a local request on `d` to completion, so its full pages
/// are cached, then overwrite every page of every device with `fill`: a
/// reused page then shows that no read touched it.
fn cache_locally(d: &mut Engine, id: u64, tokens: &[i64], fill: u8) {
    d.sched.enqueue(base_request(id, tokens, 1));
    while let Some(batch) = d.sched.construct_batch() {
        d.write_kv(id);
        d.sched.advance(&run(batch, &[EOS]));
    }
    d.arena.fill(fill);
    for arena in &mut d.others {
        arena.fill(fill);
    }
}

/// Plan and start `d`'s import of `handle` with prefix reuse straight through
/// the KV manager, drive it until it lands and activate it. Returns the
/// imported tokens and the reused ones.
fn import_reusing(d: &Engine, id: u64, tokens: &[i64], handle: &[u8]) -> (usize, u32) {
    let rid = RequestId(id);
    let n = d.kv.plan_import(rid, handle, tokens, &[]).expect("planned");
    let as_u32 = to_u32(tokens);
    let reused =
        d.kv.start_import(rid, &as_u32, &[], n as u32, 0, true, &[], &[])
            .expect("started");
    for _ in 0..8 {
        let poll = d.kv.poll_transfers();
        assert!(poll.failed.is_empty(), "{:?}", poll.failed);
        if poll.completed.contains(&rid) {
            let activated = d.kv.import(ImportOp {
                id: rid,
                tokens: &as_u32,
                media: &[],
                imported: n as u32,
            });
            assert_eq!(
                activated,
                ImportResult::Imported {
                    cached_tokens: n as u32
                }
            );
            return (n, reused);
        }
    }
    panic!("the import never landed");
}

/// A decoder that caches a prefix of the prompt reads only the pages past it:
/// the bytes moved are exactly the suffix slots of every group on every
/// device, the reused pages are untouched, every read slot holds the
/// exporter's bytes, and the export settles with nothing left held. Covers a
/// window start below the hit and the page-aligned, fully cached prompt that
/// still reads its last page.
#[test]
fn a_suffix_read_moves_only_the_pages_the_decoder_lacks() {
    const FILL: u8 = 0xEE;
    // (prompt length L, tokens the decoder computed first)
    for (l, cached) in [(100, 80), (97, 96), (130, 40)] {
        for devices in [1, 2] {
            let what = format!("L={l} cached={cached} devices={devices}");
            let fabric = LoopbackFabric::new();
            let clock = TestClock::new();
            let mut p = Engine::with_devices(DisaggRole::Export, &fabric, clock.clone(), devices);
            let mut d = Engine::with_devices(DisaggRole::Import, &fabric, clock, devices);
            let tokens = prompt(l);
            let n = l - 1;
            let end = n.div_ceil(PAGE);

            cache_locally(&mut d, 3, &tokens[..cached], FILL);
            let resident = d.kv.resident_prefix_pages(0, &to_u32(&tokens), &[]) as usize;
            let h = resident.min((n - 1) / PAGE);
            assert!(h > 0, "{what}: the decoder caches a prefix");

            let p_before = p.held();
            let handle = export(&mut p, 1, &tokens[..n]);
            let copied_before = d.transport.bytes_copied();
            let (imported, reused) = import_reusing(&d, 7, &tokens, &handle);
            assert_eq!(imported, n, "{what}");
            assert_eq!(reused as usize, h * PAGE, "{what}");

            let firsts: Vec<usize> = (0..2)
                .map(|g| {
                    if g == 0 {
                        window_start_page(WINDOW as u32, n as u32, PAGE as u32) as usize
                    } else {
                        0
                    }
                })
                .collect();
            let per_device: u64 = (0..2)
                .map(|g| {
                    let read = end - firsts[g].max(h);
                    (read * d.layout.transfer.groups[g].page_bytes) as u64
                })
                .sum();
            let copied: Vec<u64> = d
                .transport
                .bytes_copied()
                .iter()
                .zip(&copied_before)
                .map(|(after, before)| after - before)
                .collect();
            assert_eq!(copied, vec![per_device; devices], "{what}: bytes read");

            for (g, &first) in firsts.iter().enumerate() {
                let pages = d.pages(g, 7);
                for (slot, &page) in pages.iter().enumerate().take(end).skip(first) {
                    assert_ne!(page, 0, "{what}: group {g} slot {slot} holds a page");
                    let want = if slot < h { FILL } else { stamp(g, slot) };
                    for device in 0..devices {
                        assert!(
                            d.device_page(device, g, page).iter().all(|&b| b == want),
                            "{what}: group {g} slot {slot} device {device}"
                        );
                    }
                }
            }
            d.kv.with_engine(0, |e| {
                engine_kv::pool::check_invariants(e).expect("invariants");
            });

            // Every device's read carried its notification: the lease settles.
            for _ in 0..4 {
                let _ = p.sched.poll_pending_saves();
            }
            assert_eq!(p.held(), p_before, "{what}: the export settled");
            assert!(!p.kv.transfers_pending(), "{what}");
            drop(d.kv.release(RequestId(7), KvRelease::Finish));
            d.kv.with_engine(0, |e| {
                engine_kv::pool::check_invariants(e).expect("invariants");
            });
        }
    }
}

#[test]
fn an_import_reusing_shared_pages_reads_the_entire_private_window() {
    let (mut p, mut d) = private_window_pair();
    let tokens = prompt(100);
    let n = tokens.len() - 1;
    cache_locally(&mut d, 3, &tokens[..80], 0xEE);
    let handle = export(&mut p, 1, &tokens[..n]);
    let before = d.transport.bytes_copied();
    let (_, reused) = import_reusing(&d, 7, &tokens, &handle);
    assert!(reused > 0);
    let first = window_start_page(WINDOW as u32, n as u32, PAGE as u32) as usize;
    let end = n.div_ceil(PAGE);
    assert_eq!(
        d.transport.bytes_copied()[0] - before[0],
        ((end - first) * d.layout.transfer.groups[0].page_bytes
            + (end - reused as usize / PAGE) * d.layout.transfer.groups[1].page_bytes)
            as u64
    );
    for slot in first..end {
        let page = d.pages(0, 7)[slot];
        assert_ne!(page, 0);
        assert!(d.page(0, page).iter().all(|&b| b == stamp(0, slot)));
    }
}

#[test]
fn dp2_export_from_replica_one_lands_and_releases_its_lease() {
    let fabric = LoopbackFabric::new();
    let clock = TestClock::new();
    let engine = |role, clock| {
        let ts = TestSpec::new()
            .window("win", WINDOW as u32, 1)
            .full("kv", 2)
            .max_seq_len(512)
            .max_batch(4);
        let mut spec = ts.spec();
        spec.dp_degree = 2;
        let kv = Arc::new(UnifiedKvCache::for_test(spec, ts.pool_bytes(60)));
        Engine::from_kv(
            kv,
            role,
            &fabric,
            clock,
            4,
            ImportOutputReserve::Full,
            1,
            false,
        )
    };
    let mut p = engine(DisaggRole::Export, clock.clone());
    let d = engine(DisaggRole::Import, clock);
    let before = p.held();
    let tokens = prompt(60);
    let n = tokens.len() - 1;
    let source = RequestId(1);
    let source_tokens = to_u32(&tokens[..n]);
    p.kv.admit(&KvAdmit {
        id: source,
        tokens: &source_tokens,
        media: &[],
        through: n as u32,
        replica: 1,
        tier: None,
        hint: None,
    })
    .expect("admit source on replica 1");
    p.kv.grow(source, n as u32, 0).expect("grow source");
    let _ = p.kv.build_step_for(
        1,
        &BatchView {
            forward: 1,
            rows: &[BatchRow {
                id: source,
                cache_len: 0,
                query_len: n as u32,
                phase: StepPhase::Prefill,
                speculative: false,
                discarded_tail: 0,
            }],
            pad_to: 1,
            decode_width: 1,
        },
    );
    for g in 0..2 {
        let pages = p.kv.with_engine(1, |e| {
            e.request(ReqId(1)).unwrap().slots[p.layout.leaves[g].index()]
                .pages
                .iter()
                .map(|p| p.0 as usize)
                .collect::<Vec<_>>()
        });
        for (slot, page) in pages.into_iter().enumerate() {
            if page != 0 {
                let range = p.device_range(1, g, page);
                p.arena_mut(1)[range].fill(stamp(g, slot));
            }
        }
    }
    p.arena.fill(0xEE);
    p.kv.commit(
        source,
        &source_tokens,
        n as u32,
        CommitPhase::Retired { forward: 1 },
    );
    let handle =
        p.kv.export_handle(source, &tokens[..n], None, &[])
            .expect("export replica 1");
    let decoded = engine_disagg::KvHandle::decode_checked(&handle).expect("decode handle");
    assert_eq!(decoded.devices.len(), 1);
    assert_eq!(decoded.devices[0].device_id, 1);
    for (group, local) in decoded.groups.iter().zip(&p.layout.transfer.groups) {
        assert_eq!(group.base_addrs, vec![local.bases[1] as u64]);
    }
    assert!(matches!(
        p.connector.export(
            RequestId(9),
            &ExportSnapshot {
                num_tokens: n,
                replica: 2,
                groups: Vec::new(),
            },
            &tokens[..n],
            None,
            &[],
        ),
        Err(KvTransferError::LayoutMismatch)
    ));
    drop(p.kv.release(source, KvRelease::Finish));
    assert!(p.kv.transfers_pending(), "export lease is held");

    let target = RequestId(7);
    assert_eq!(d.kv.plan_import(target, &handle, &tokens, &[]).unwrap(), n);
    d.kv.start_import(target, &to_u32(&tokens), &[], n as u32, 1, false, &[], &[])
        .expect("start import on replica 1");
    let poll = d.kv.poll_transfers();
    assert!(poll.failed.is_empty(), "{:?}", poll.failed);
    assert!(poll.completed.contains(&target));
    for g in 0..2 {
        let pages = d.kv.with_engine(1, |e| {
            e.request(ReqId(7)).unwrap().slots[d.layout.leaves[g].index()]
                .pages
                .iter()
                .map(|p| p.0 as usize)
                .collect::<Vec<_>>()
        });
        let first = if g == 0 {
            window_start_page(WINDOW as u32, n as u32, PAGE as u32) as usize
        } else {
            0
        };
        for (slot, &page) in pages.iter().enumerate().take(n.div_ceil(PAGE)).skip(first) {
            assert!(
                d.device_page(1, g, page)
                    .iter()
                    .all(|&b| b == stamp(g, slot))
            );
            assert!(d.device_page(0, g, page).iter().all(|&b| b == 0));
        }
    }
    assert_eq!(d.transport.bytes_copied()[0], 0);
    assert!(d.transport.bytes_copied()[1] > 0);
    let _ = p.kv.poll_transfers();
    assert!(
        !p.kv.transfers_pending(),
        "replica 1's read released the lease"
    );
    assert_eq!(p.held(), before);
}

#[test]
fn dp2_export_from_replica_one_carries_its_ring_row() {
    let fabric = LoopbackFabric::new();
    let clock = TestClock::new();
    let engine = |role, clock| {
        let ts = TestSpec::new()
            .full("kv", 1)
            .paged_scratch("ring", 2)
            .max_seq_len(512)
            .max_batch(4);
        let mut spec = ts.spec();
        spec.dp_degree = 2;
        let kv = Arc::new(UnifiedKvCache::for_test(spec, ts.pool_bytes(60)));
        Engine::from_kv(
            kv,
            role,
            &fabric,
            clock,
            4,
            ImportOutputReserve::Full,
            1,
            false,
        )
    };
    let mut p = engine(DisaggRole::Export, clock.clone());
    let d = engine(DisaggRole::Import, clock);
    let tokens = prompt(34);
    let n = tokens.len() - 1;
    let source = RequestId(1);
    let source_tokens = to_u32(&tokens[..n]);
    p.kv.admit(&KvAdmit {
        id: source,
        tokens: &source_tokens,
        media: &[],
        through: n as u32,
        replica: 1,
        tier: None,
        hint: None,
    })
    .expect("admit source on replica 1");
    p.kv.grow(source, n as u32, 0).expect("grow source");
    let _ = p.kv.build_step_for(
        1,
        &BatchView {
            forward: 1,
            rows: &[BatchRow {
                id: source,
                cache_len: 0,
                query_len: n as u32,
                phase: StepPhase::Prefill,
                speculative: false,
                discarded_tail: 0,
            }],
            pad_to: 1,
            decode_width: 1,
        },
    );
    let source_row = p.kv.with_engine(1, |e| {
        e.request(ReqId(1)).unwrap().slots[p.layout.leaves[1].index()].pages[0].0 as usize
    });
    assert_ne!(source_row, 0);
    let stamp = 0xA7;
    let source_range = p.device_range(1, 1, source_row);
    p.arena_mut(1)[source_range].fill(stamp);
    p.arena.fill(0xEE);
    p.kv.commit(
        source,
        &source_tokens,
        n as u32,
        CommitPhase::Retired { forward: 1 },
    );
    let handle =
        p.kv.export_handle(source, &tokens[..n], None, &[])
            .expect("export replica 1");
    let decoded = engine_disagg::KvHandle::decode_checked(&handle).expect("decode handle");
    assert_eq!(decoded.devices.len(), 1);
    assert_eq!(decoded.devices[0].device_id, 1);
    assert_eq!(decoded.groups.len(), 2);
    assert_eq!(
        decoded.groups[1].base_addrs,
        vec![p.layout.transfer.groups[1].bases[1] as u64]
    );
    assert_eq!(decoded.groups[1].page_ids, vec![source_row as u32]);
    drop(p.kv.release(source, KvRelease::Finish));

    let target = RequestId(7);
    assert_eq!(d.kv.plan_import(target, &handle, &tokens, &[]).unwrap(), n);
    d.kv.start_import(target, &to_u32(&tokens), &[], n as u32, 1, false, &[], &[])
        .expect("start import on replica 1");
    let poll = d.kv.poll_transfers();
    assert!(poll.failed.is_empty(), "{:?}", poll.failed);
    assert!(poll.completed.contains(&target));
    let target_row = d.kv.with_engine(1, |e| {
        e.request(ReqId(7)).unwrap().slots[d.layout.leaves[1].index()].pages[0].0 as usize
    });
    assert_ne!(target_row, 0);
    assert!(d.device_page(1, 1, target_row).iter().all(|&b| b == stamp));
    assert!(d.device_page(0, 1, target_row).iter().all(|&b| b == 0));
    assert_eq!(d.transport.bytes_copied()[0], 0);
    assert!(d.transport.bytes_copied()[1] > 0);
}

#[test]
fn dp2_export_from_replica_one_carries_its_recurrent_live_rows() {
    let fabric = LoopbackFabric::new();
    let clock = TestClock::new();
    let engine = |role, clock| {
        let ts = TestSpec::new()
            .full("kv", 1)
            .recurrent_pair("conv", 1, "state", 2)
            .max_seq_len(512)
            .max_batch(4);
        let mut spec = ts.spec();
        spec.dp_degree = 2;
        Engine::from_kv(
            Arc::new(UnifiedKvCache::for_test(spec, ts.pool_bytes(60))),
            role,
            &fabric,
            clock,
            4,
            ImportOutputReserve::Full,
            1,
            false,
        )
    };
    let mut p = engine(DisaggRole::Export, clock.clone());
    let d = engine(DisaggRole::Import, clock);
    let tokens = prompt(33);
    let n = tokens.len() - 1;
    let source = RequestId(1);
    let source_tokens = to_u32(&tokens[..n]);
    p.kv.admit(&KvAdmit {
        id: source,
        tokens: &source_tokens,
        media: &[],
        through: n as u32,
        replica: 1,
        tier: None,
        hint: None,
    })
    .expect("admit source on replica 1");
    p.kv.grow(source, n as u32, 0).expect("grow source");
    let _ = p.kv.build_step_for(
        1,
        &BatchView {
            forward: 1,
            rows: &[BatchRow {
                id: source,
                cache_len: 0,
                query_len: n as u32,
                phase: StepPhase::Prefill,
                speculative: false,
                discarded_tail: 0,
            }],
            pad_to: 1,
            decode_width: 1,
        },
    );
    let source_live =
        p.kv.with_engine(1, |e| e.request(ReqId(1)).unwrap().rec[0].live.clone());
    for (i, row) in source_live.iter().enumerate() {
        assert_ne!(row.0, 0);
        let range = p.device_range(1, i + 1, row.0 as usize);
        p.arena_mut(1)[range].fill(0xA1 + i as u8);
    }
    p.arena.fill(0xEE);
    p.kv.commit(
        source,
        &source_tokens,
        n as u32,
        CommitPhase::Retired { forward: 1 },
    );
    let handle =
        p.kv.export_handle(source, &tokens[..n], None, &[])
            .expect("export replica 1");
    let decoded = engine_disagg::KvHandle::decode_checked(&handle).expect("decode handle");
    assert_eq!(decoded.devices.len(), 1);
    assert_eq!(decoded.devices[0].device_id, 1);
    assert_eq!(decoded.groups.len(), 3);
    for (i, row) in source_live.iter().enumerate() {
        assert_eq!(
            decoded.groups[i + 1].base_addrs,
            vec![p.layout.transfer.groups[i + 1].bases[1] as u64]
        );
        assert_eq!(decoded.groups[i + 1].page_ids, vec![row.0]);
    }
    drop(p.kv.release(source, KvRelease::Finish));

    let target = RequestId(7);
    assert_eq!(d.kv.plan_import(target, &handle, &tokens, &[]).unwrap(), n);
    d.kv.start_import(target, &to_u32(&tokens), &[], n as u32, 1, false, &[], &[])
        .expect("start import on replica 1");
    let poll = d.kv.poll_transfers();
    assert!(poll.failed.is_empty(), "{:?}", poll.failed);
    assert!(poll.completed.contains(&target));
    let target_live =
        d.kv.with_engine(1, |e| e.request(ReqId(7)).unwrap().rec[0].live.clone());
    for (i, row) in target_live.iter().enumerate() {
        assert_ne!(row.0, 0);
        assert!(
            d.device_page(1, i + 1, row.0 as usize)
                .iter()
                .all(|&b| b == 0xA1 + i as u8)
        );
        assert!(
            d.device_page(0, i + 1, row.0 as usize)
                .iter()
                .all(|&b| b == 0)
        );
    }
    assert_eq!(d.transport.bytes_copied()[0], 0);
    assert!(d.transport.bytes_copied()[1] > 0);
    let _ = p.kv.poll_transfers();
    assert!(!p.kv.transfers_pending());
}

/// A target group must read a non-empty suffix of the handle's group: one that
/// starts before the handle, ends short of or past it, or reads nothing of a
/// group with pages is a layout mismatch. A suffix is read.
#[test]
fn an_import_target_must_be_a_suffix_of_the_handle() {
    let fabric = LoopbackFabric::new();
    let p = Engine::new(DisaggRole::Export, &fabric, TestClock::new());
    let d = Engine::new(DisaggRole::Import, &fabric, TestClock::new());
    // A window group over slots [1, 4) and a full one over [0, 4).
    let snapshot = ExportSnapshot {
        num_tokens: 60,
        replica: 0,
        groups: vec![
            GroupPages {
                group_index: 0,
                first_slot: 1,
                pages: vec![1, 2, 3],
                origins: vec![engine_kv::PageOrigin::default(); 3],
            },
            GroupPages {
                group_index: 1,
                first_slot: 0,
                pages: vec![1, 2, 3, 4],
                origins: vec![engine_kv::PageOrigin::default(); 4],
            },
        ],
    };
    let tokens = prompt(61);
    let handle = p
        .connector
        .export(RequestId(1), &snapshot, &tokens[..60], None, &[])
        .unwrap();
    let targets = |window: (usize, usize), full: (usize, usize)| ImportTargets {
        num_tokens: 60,
        replica: 0,
        groups: [window, full]
            .into_iter()
            .enumerate()
            .map(|(g, (first, len))| GroupPages {
                group_index: g,
                first_slot: first,
                pages: (10..10 + len).collect(),
                origins: Vec::new(),
            })
            .collect(),
    };
    let refused = [
        ("starts before the handle", targets((0, 4), (0, 4))),
        ("ends short", targets((1, 2), (0, 4))),
        ("ends past", targets((2, 3), (0, 4))),
        ("empty full group", targets((3, 1), (4, 0))),
        ("empty window group", targets((4, 0), (3, 1))),
    ];
    for (i, (why, targets)) in refused.into_iter().enumerate() {
        let id = RequestId(10 + i as u64);
        d.connector.plan_import(id, &handle, &tokens, &[]).unwrap();
        assert!(
            matches!(
                d.connector.start_import(id, &targets),
                Err(KvTransferError::LayoutMismatch)
            ),
            "{why}"
        );
    }
    let id = RequestId(20);
    d.connector.plan_import(id, &handle, &tokens, &[]).unwrap();
    d.connector
        .start_import(id, &targets((3, 1), (2, 2)))
        .expect("a suffix of every group is read");
    let page = |g: usize| d.layout.transfer.groups[g].page_bytes as u64;
    assert_eq!(d.transport.bytes_copied(), vec![page(0) + 2 * page(1)]);
}

#[test]
fn the_connectors_read_a_suffix() {
    let (p, d, _) = pair(DisaggRole::Export);
    assert!(p.connector.reads_suffix() && d.connector.reads_suffix());
    let leaf = LeafConnector::new(
        d.connector.clone(),
        LeafExports::new(
            d.layout.leaves.clone(),
            d.layout.rows.clone(),
            d.layout.windows.clone(),
            PAGE,
        ),
    );
    assert!(
        engine_kv::LeafTransfer::reads_suffix(&leaf),
        "the leaf connector forwards it"
    );
}
