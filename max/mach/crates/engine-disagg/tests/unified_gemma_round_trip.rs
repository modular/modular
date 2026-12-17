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
//! A prefill/decode hand-off at Gemma-4-12B's KV geometry, byte for byte.
//!
//! Gemma-4-12B has a 1024-token sliding-window leaf and a full-attention leaf,
//! 128-token pages, and a window page twenty times the size of a full one, so
//! a huge page holds one window page and twenty full ones. The prompt here is
//! the `disagg_smoke --facts 150` length (L = 2634), which crosses the window.
//!
//! The forward is simulated position by position through the kernel's own
//! addressing (each leaf view's arena offset plus page id times its page
//! bytes, as `Arena::allocate` creates it), not through the connector's
//! transfer layout, so the test checks the connector's addresses against what
//! the graph reads. Both engines first run another prompt, so the importer's
//! landing pages are recycled ids that differ from the exporter's.
#![allow(clippy::cast_possible_truncation, clippy::too_many_lines)]

use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use engine_core::{
    AsyncTokenStream, Config, ImportOp, KVCacheConfig, KvStorage, LeafDeclKind, LeafId,
    ModelParams, SampledToken,
    disagg::{DisaggConfig, DisaggRole, Disaggregation, KvExport, KvImport},
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{Request, RequestId},
};
use engine_disagg::{
    Clock, ConnectorSetup, DisaggConnector, LeafConnector, LeafExports, LeafLayout, LoopbackFabric,
    LoopbackTransport,
};
use engine_kv::{
    UnifiedKvCache,
    pool::{ReqId, testing::TestSpec, window_start_page},
};
use engine_sched::Scheduler;
use smallvec::{SmallVec, smallvec};

/// Gemma-4-12B's page size and window (`registry_contract.jsonl`).
const PAGE: usize = 128;
const WINDOW: usize = 1024;
/// Bytes of one full-leaf page; a window page is `RATIO` times that, as
/// Gemma's (40 layers x 8 heads x 256) over (8 layers x 1 head x 512) is.
const FULL_PAGE_BYTES: u64 = 8 * 1024;
const RATIO: u64 = 20;
const MAX_SEQ: usize = 4096;
const EOS: i64 = 2;
/// The smoke test's prompt length: the decode request's L, the export's L - 1.
const L: usize = 2634;

fn model() -> ModelParams {
    ModelParams {
        name: "test/gemma-geometry-disagg".into(),
        kv_cache_configs: smallvec![
            KVCacheConfig {
                num_layers: 2,
                num_kv_heads: 2,
                head_dim: 8,
                storage: KvStorage::window(WINDOW),
                ..Default::default()
            },
            KVCacheConfig {
                num_layers: 2,
                num_kv_heads: 2,
                head_dim: 8,
                ..Default::default()
            },
        ],
        page_size: PAGE,
        vocab_size: 32_000,
        eos_token_ids: smallvec![EOS],
        ..Default::default()
    }
}

fn config(role: DisaggRole) -> Config {
    Config {
        max_batch_size: 4,
        max_seq_len: MAX_SEQ,
        enable_prefix_caching: true,
        disagg: DisaggConfig {
            role: Some(role),
            ..DisaggConfig::default()
        },
        ..Config::default()
    }
}

struct FixedClock(Instant);

impl Clock for FixedClock {
    fn now(&self) -> Instant {
        self.0
    }

    fn unix_ms(&self) -> u64 {
        1_000_000
    }
}

struct Engine {
    sched: Scheduler,
    kv: Arc<UnifiedKvCache>,
    layout: LeafLayout,
    transport: Arc<LoopbackTransport>,
    /// The stand-in arena, one device.
    arena: Mutex<Vec<u8>>,
    base: usize,
}

impl Engine {
    fn new(role: DisaggRole, fabric: &Arc<LoopbackFabric>, clock: Arc<FixedClock>) -> Self {
        let ts = TestSpec::new()
            .page_size(PAGE as u32)
            .window("g0.window", WINDOW as u32, 1)
            .full("g1.full", 1)
            .max_seq_len(MAX_SEQ as u32)
            .max_batch(4);
        let mut spec = ts.spec();
        spec.leaves[0].data_bytes = FULL_PAGE_BYTES * RATIO;
        spec.leaves[1].data_bytes = FULL_PAGE_BYTES;
        for leaf in &mut spec.leaves {
            leaf.row_bytes = FULL_PAGE_BYTES;
        }
        let layout = engine_kv::pool::plan(&spec, 1 << 34)
            .expect("spec plans")
            .layout
            .expect("layout");
        assert_eq!(
            layout.huge_bytes,
            FULL_PAGE_BYTES * RATIO,
            "one window page"
        );
        let kv = Arc::new(UnifiedKvCache::for_test(spec, (1 + 80) * layout.huge_bytes));
        let fl = kv.fabric_layout();
        let arena = vec![0u8; fl.arena_len as usize];
        let base = arena.as_ptr() as usize;
        let leaf_layout = LeafLayout::from_fabric(&fl, &[base], 1, true);
        // SAFETY: a read copies between the arenas of two engines on this
        // fabric, which the test keeps alive, and nothing touches them meanwhile.
        let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
        let cfg = config(role);
        let connector = Arc::new(DisaggConnector::with_clock(
            ConnectorSetup {
                role,
                config: cfg.disagg.clone(),
                model_id: "test/gemma-geometry-disagg".to_owned(),
                windows: leaf_layout.windows.clone(),
                kv_layout: leaf_layout.kv_layout.clone(),
                transfer: leaf_layout.transfer.clone(),
            },
            transport.clone(),
            clock,
        ));
        kv.attach_transfer(Arc::new(LeafConnector::new(
            connector,
            LeafExports::new(
                leaf_layout.leaves.clone(),
                leaf_layout.rows.clone(),
                leaf_layout.windows.clone(),
                PAGE,
            ),
        )));
        let sched = Scheduler::new(cfg, &model(), kv.clone(), None);
        Self {
            sched,
            kv,
            layout: leaf_layout,
            transport,
            arena: Mutex::new(arena),
            base,
        }
    }

    /// The page ids `id` holds in leaf `leaf`, by slot.
    fn pages(&self, leaf: LeafId, id: u64) -> Vec<usize> {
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

    /// The paged leaves, window first, as the graph binds them.
    fn leaves(&self) -> Vec<LeafId> {
        self.kv
            .leaf_bindings()
            .iter()
            .filter(|b| matches!(b.kind, LeafDeclKind::Full | LeafDeclKind::Window { .. }))
            .map(|b| b.leaf)
            .collect()
    }

    /// Arena bytes of token `pos` in page `page` of `leaf`, through the leaf
    /// view the graph reads (`arena_offset + page * page_bytes`).
    fn token_range(&self, leaf: LeafId, page: usize, pos: usize) -> std::ops::Range<usize> {
        let b = self.kv.leaf_binding(leaf);
        let per_token = b.page_bytes as usize / PAGE;
        let start =
            b.arena_offset as usize + page * b.page_bytes as usize + (pos % PAGE) * per_token;
        start..start + per_token
    }

    /// The forward of `count` tokens of `id` from position `from`: each
    /// token's K/V lands in the page its slot holds, in every paged leaf.
    fn forward(&self, id: u64, from: usize, count: usize) {
        let mut arena = self.arena.lock().unwrap();
        for leaf in self.leaves() {
            let pages = self.pages(leaf, id);
            for pos in from..from + count {
                let page = pages[pos / PAGE];
                assert_ne!(
                    page, 0,
                    "the forward writes {leaf:?} position {pos} to the null page"
                );
                let range = self.token_range(leaf, page, pos);
                for (i, byte) in arena[range].iter_mut().enumerate() {
                    *byte = stamp(leaf, pos, i);
                }
            }
        }
    }

    fn token(&self, leaf: LeafId, page: usize, pos: usize) -> Vec<u8> {
        self.arena.lock().unwrap()[self.token_range(leaf, page, pos)].to_vec()
    }
}

fn stamp(leaf: LeafId, pos: usize, i: usize) -> u8 {
    let x = ((usize::from(leaf.0) + 1) * 0x9E37) ^ pos.wrapping_mul(0x85EB) ^ i.wrapping_mul(31);
    (x % 251) as u8 + 1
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

fn run(batch: ReadyBatch, token: i64) -> ExecutionResult {
    let mut result = ExecutionResult {
        sampled_tokens: SmallVec::new(),
        ..Default::default()
    };
    for _ in &batch.sequences {
        result
            .sampled_tokens
            .push(smallvec![SampledToken::new(token)]);
    }
    result.batch = batch;
    result
}

/// One step: the forward writes every row's tokens, then the scheduler
/// advances. Returns the chunk lengths it ran.
fn step(e: &mut Engine, batch: ReadyBatch) -> Vec<usize> {
    let mut ran = Vec::new();
    for seq in &batch.sequences {
        e.forward(seq.id.0, seq.cached_token_count, seq.active_tokens.len());
        ran.push(seq.active_tokens.len());
    }
    e.sched.advance(&run(batch, 777));
    ran
}

/// Run a local request to completion, so the pool's free pages are recycled.
fn churn(e: &mut Engine, id: u64, tokens: &[i64]) {
    let req = base_request(id, tokens, 1);
    let stream = req.stream.clone().unwrap();
    e.sched.enqueue(req);
    for _ in 0..64 {
        if stream.is_done() {
            return;
        }
        if let Some(batch) = e.sched.construct_batch() {
            step(e, batch);
        }
    }
    panic!("the churn request never finished");
}

fn distinct(seed: i64, n: usize) -> Vec<i64> {
    (0..n)
        .map(|t| 1_000 + seed * 10_000 + i64::try_from(t).unwrap())
        .collect()
}

/// The connector's addresses are the graph's: a transfer group is the leaf
/// view at the same arena offset and page stride, in leaf order.
#[test]
fn the_transfer_layout_addresses_the_leaf_views() {
    let fabric = LoopbackFabric::new();
    let e = Engine::new(
        DisaggRole::Export,
        &fabric,
        Arc::new(FixedClock(Instant::now())),
    );
    assert_eq!(
        e.layout.leaves,
        e.leaves(),
        "one transfer group per paged leaf"
    );
    assert_eq!(e.layout.windows, vec![Some(WINDOW), None]);
    for (g, &leaf) in e.layout.leaves.iter().enumerate() {
        let b = e.kv.leaf_binding(leaf);
        assert_eq!(e.layout.transfer.groups[g].page_bytes as u64, b.page_bytes);
        for page in [1, 2, 19, 20, 21, 40, b.blocks as usize - 1] {
            assert_eq!(
                e.layout.transfer.page_addr(g, 0, page),
                e.base + b.arena_offset as usize + page * b.page_bytes as usize,
                "group {g} page {page}"
            );
        }
    }
}

/// The smoke test's hand-off at Gemma's geometry: the decode engine's landing
/// pages hold exactly the exporter's K/V for every position its first query
/// reads, in every leaf, across the window edge and the partial last page.
#[test]
fn a_gemma_geometry_import_lands_the_exporters_bytes_position_for_position() {
    let fabric = LoopbackFabric::new();
    let clock = Arc::new(FixedClock(Instant::now()));
    let mut p = Engine::new(DisaggRole::Export, &fabric, clock.clone());
    let mut d = Engine::new(DisaggRole::Import, &fabric, clock);

    // Different histories, so the two pools hand out different page ids.
    churn(&mut p, 50, &distinct(1, 300));
    churn(&mut d, 60, &distinct(2, 1_500));
    churn(&mut d, 61, &distinct(3, 700));

    let tokens = distinct(9, L);
    let n = L - 1;
    let slot = Arc::new(KvExport::new(Some(Duration::from_secs(30))));
    p.sched.enqueue(Request {
        disaggregation: Some(Disaggregation::Export(Arc::clone(&slot))),
        ..base_request(1, &tokens[..n], 1)
    });
    // The exporter's pages, captured before its release.
    let mut exported: Vec<Vec<usize>> = Vec::new();
    let mut chunks = Vec::new();
    while slot.result().is_none() {
        let batch = p.sched.construct_batch().expect("the export prefills");
        exported = p.leaves().iter().map(|&l| p.pages(l, 1)).collect();
        chunks.extend(step(&mut p, batch));
    }
    let handle = slot.result().unwrap().clone().expect("exported");
    assert_eq!(chunks.iter().sum::<usize>(), n, "chunks {chunks:?}");

    let req = Request {
        disaggregation: Some(Disaggregation::Import(Arc::new(KvImport::new(handle)))),
        ..base_request(7, &tokens, 4)
    };
    d.sched.enqueue(req);
    let batch = (0..8)
        .find_map(|_| d.sched.construct_batch())
        .expect("the import lands");
    let seq = &batch.sequences[0];
    assert!(!seq.is_prefilling);
    assert_eq!(seq.active_tokens.as_slice(), &[tokens[n]]);
    assert_eq!(seq.cached_token_count, n);

    let end = n.div_ceil(PAGE);
    let mut recycled = 0;
    for (g, &leaf) in d.leaves().iter().enumerate() {
        let landed = d.pages(leaf, 7);
        let (first, from) = if g == 0 {
            let ws = window_start_page(WINDOW as u32, n as u32, PAGE as u32) as usize;
            // The reader at n attends [n + 1 - W, n].
            assert!(ws * PAGE <= n + 1 - WINDOW && n + 1 - WINDOW < (ws + 1) * PAGE);
            (ws, ws * PAGE)
        } else {
            (0, 0)
        };
        for (s, &page) in landed.iter().enumerate().take(first) {
            assert_eq!(page, 0, "leaf {g} slot {s} below the window holds a page");
        }
        for s in first..end {
            assert_ne!(landed[s], 0, "leaf {g} slot {s} has no landing page");
            recycled += usize::from(landed[s] != exported[g][s]);
        }
        for pos in from..n {
            let s = pos / PAGE;
            assert_eq!(
                d.token(leaf, landed[s], pos),
                p.token(leaf, exported[g][s], pos),
                "leaf {g} position {pos} (slot {s}: exporter page {}, landing page {})",
                exported[g][s],
                landed[s]
            );
            assert_eq!(
                d.token(leaf, landed[s], pos)[0],
                stamp(leaf, pos, 0),
                "leaf {g} position {pos}"
            );
        }
    }
    assert!(
        recycled > 0,
        "the landing pages are the exporter's ids: the test proves nothing"
    );
    d.kv.with_engine(0, |e| {
        engine_kv::pool::check_invariants(e).expect("invariants");
    });

    // The decode step then writes position n into the page the reader reads.
    step(&mut d, batch);
}

/// The second turn of a conversation at Gemma's geometry: the decoder already
/// caches the first turn's prompt, so it claims that prefix and reads only the
/// pages past it, in both leaves, and still holds the exporter's K/V for every
/// position its first query reads, across the window edge.
#[test]
fn a_gemma_geometry_import_reads_only_the_suffix_past_a_cached_prefix() {
    let fabric = LoopbackFabric::new();
    let clock = Arc::new(FixedClock(Instant::now()));
    let mut exporter = Engine::new(DisaggRole::Export, &fabric, clock.clone());
    let mut decoder = Engine::new(DisaggRole::Import, &fabric, clock);

    let tokens = distinct(9, L);
    let imported_tokens = L - 1;
    // Turn 1 ran on the decoder: a prompt 300 tokens short of turn 2's.
    churn(&mut decoder, 60, &tokens[..imported_tokens - 300]);
    let as_u32: Vec<u32> = tokens
        .iter()
        .map(|&t| u32::try_from(t).expect("token fits u32"))
        .collect();
    let hit_pages = (decoder.kv.resident_prefix_pages(0, &as_u32, &[]) as usize)
        .min((imported_tokens - 1) / PAGE);
    let window_start =
        window_start_page(WINDOW as u32, imported_tokens as u32, PAGE as u32) as usize;
    assert!(
        window_start < hit_pages,
        "the window starts inside the cached prefix: window_start {window_start}, hit_pages {hit_pages}"
    );

    let slot = Arc::new(KvExport::new(Some(Duration::from_secs(30))));
    exporter.sched.enqueue(Request {
        disaggregation: Some(Disaggregation::Export(Arc::clone(&slot))),
        ..base_request(1, &tokens[..imported_tokens], 1)
    });
    let mut export_pages: Vec<Vec<usize>> = Vec::new();
    while slot.result().is_none() {
        let batch = exporter
            .sched
            .construct_batch()
            .expect("the export prefills");
        export_pages = exporter
            .leaves()
            .iter()
            .map(|&l| exporter.pages(l, 1))
            .collect();
        step(&mut exporter, batch);
    }
    let handle = slot.result().unwrap().clone().expect("exported");

    let id = RequestId(7);
    let planned = decoder
        .kv
        .plan_import(id, &handle, &tokens, &[])
        .expect("planned");
    assert_eq!(planned, imported_tokens);
    let reused = decoder
        .kv
        .start_import(id, &as_u32, &[], imported_tokens as u32, 0, true, &[], &[])
        .expect("started");
    assert_eq!(reused as usize, hit_pages * PAGE);
    let poll = decoder.kv.poll_transfers();
    assert_eq!(poll.completed, vec![id], "the loopback read lands at once");
    decoder.kv.import(ImportOp {
        id,
        tokens: &as_u32,
        media: &[],
        imported: imported_tokens as u32,
    });

    // Both leaves read [hit_pages, E): the window's start lies inside the hit.
    let end = imported_tokens.div_ceil(PAGE);
    let read: u64 = decoder
        .leaves()
        .iter()
        .map(|&leaf| (end - hit_pages) as u64 * decoder.kv.leaf_binding(leaf).page_bytes)
        .sum();
    assert_eq!(decoder.transport.bytes_copied(), vec![read]);

    for (g, &leaf) in decoder.leaves().iter().enumerate() {
        let held = decoder.pages(leaf, 7);
        let (first, from) = if g == 0 {
            (window_start, imported_tokens + 1 - WINDOW)
        } else {
            (0, 0)
        };
        for (slot_idx, &page) in held.iter().enumerate().take(first) {
            assert_eq!(
                page, 0,
                "leaf {g} slot {slot_idx} below the window holds a page"
            );
        }
        for pos in from..imported_tokens {
            let slot_idx = pos / PAGE;
            assert_ne!(held[slot_idx], 0, "leaf {g} slot {slot_idx} holds no page");
            assert_eq!(
                decoder.token(leaf, held[slot_idx], pos),
                exporter.token(leaf, export_pages[g][slot_idx], pos),
                "leaf {g} position {pos} (slot {slot_idx}, reused: {})",
                slot_idx < hit_pages
            );
        }
    }
    decoder.kv.with_engine(0, |e| {
        engine_kv::pool::check_invariants(e).expect("invariants");
    });
}
