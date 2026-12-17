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
//! A two-turn PP hand-off into a `UnifiedKvCache` decoder with
//! `--disagg-import-reuse`: turn 1's import publishes its pages, and turn 2,
//! which extends turn 1's prompt, reads from each stage only the slots past
//! the prefix the decoder still caches. Two stages each hold one layer of a
//! window and a full group; the decoder holds both layers of each, and a
//! full group of its own (a drafter's) that no stage exports.
//!
//! The same decoder under a scheduler also admits a reserved import whose
//! handle carries another token than its grant.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]

use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use engine_core::{
    AsyncTokenStream, BatchRow, BatchView, Config, ImportOp, ImportResult, KVCacheConfig, KvOp,
    KvRelease, ModelParams, RequestId,
    disagg::{DisaggConfig, DisaggRole, Disaggregation, KvImport},
    request::Request,
};
use engine_disagg::{
    Clock, ConnectorSetup, DisaggConnector, GroupTransferLayout, KvHandle, LeafConnector,
    LeafExports, LeafLayout, LoopbackFabric, LoopbackTransport, TransferLayout,
    handle::DeviceAgent,
    pipeline::{PipelineContract, PipelineImportConnector, PipelineKvHandle},
    transport::{KvTransport, PeerId, PeerSpec, ReadPart, TransferId, TransferState},
};
use engine_kv::{
    ExportSnapshot, GroupPages, KVLayout, KvTransferConnector, UnifiedKvCache,
    pool::{ReqId, testing::TestSpec, window_start_page},
};
use engine_sched::Scheduler;
use smallvec::smallvec;

/// Slots of pages that hold exactly their layers.
fn tight_slots(layers: &[Vec<Vec<usize>>]) -> Vec<Vec<usize>> {
    layers
        .iter()
        .map(|stage| stage.iter().map(Vec::len).collect())
        .collect()
}

const PAGE: usize = 16;
const WINDOW: usize = 48;
/// Pages each stage's stand-in arena holds per group, past the null page.
const STAGE_PAGES: usize = 16;
const FILL: u8 = 0xEE;

struct FixedClock(Instant);

impl Clock for FixedClock {
    fn now(&self) -> Instant {
        self.0
    }

    fn unix_ms(&self) -> u64 {
        1_000_000
    }
}

/// What stage `stage`'s layer of group `group` holds at `slot`.
fn stamp(group: usize, slot: usize, stage: usize) -> u8 {
    (1 + group * 61 + slot * 13 + stage * 7) as u8
}

fn prompt(n: usize) -> Vec<i64> {
    (0..n).map(|t| 100 + t as i64).collect()
}

fn to_u32(t: &[i64]) -> Vec<u32> {
    t.iter().map(|&x| u32::try_from(x).unwrap()).collect()
}

/// The first slot a fragment of `n` tokens carries in `group`.
fn fragment_first(group: usize, n: usize) -> usize {
    if group == 0 {
        window_start_page(WINDOW as u32, n as u32, PAGE as u32) as usize
    } else {
        0
    }
}

/// A transport that records the bytes each posted read names.
struct Posted {
    inner: LoopbackTransport,
    reads: Mutex<Vec<u64>>,
}

impl KvTransport for Posted {
    fn backend(&self) -> String {
        self.inner.backend()
    }
    fn local_agents(&self) -> Vec<DeviceAgent> {
        self.inner.local_agents()
    }
    fn attach(&self, peer: &PeerSpec<'_>) -> Result<PeerId, String> {
        self.inner.attach(peer)
    }
    fn detach(&self, peer: PeerId) {
        self.inner.detach(peer);
    }
    fn post_read(
        &self,
        peer: PeerId,
        parts: Vec<ReadPart>,
        notifications: Vec<Vec<u8>>,
        post_by: Instant,
    ) -> Result<TransferId, String> {
        let bytes = parts
            .iter()
            .flat_map(|part| &part.descs)
            .map(|desc| desc.len as u64)
            .sum();
        self.reads.lock().unwrap().push(bytes);
        self.inner.post_read(peer, parts, notifications, post_by)
    }
    fn cancel(&self, transfer: TransferId) {
        self.inner.cancel(transfer);
    }
    fn state(&self, transfer: TransferId) -> TransferState {
        self.inner.state(transfer)
    }
    fn forget(&self, transfer: TransferId) {
        self.inner.forget(transfer);
    }
    fn notify(&self, peer: PeerId, message: &[u8]) -> Result<(), String> {
        self.inner.notify(peer, message)
    }
    fn take_notifications(&self) -> Vec<Vec<u8>> {
        self.inner.take_notifications()
    }
}

/// One stage: an exporter over an arena holding its layer of every group,
/// each slot `s` in page `1 + s`.
struct Stage {
    exporter: DisaggConnector,
    _arena: Vec<u8>,
}

struct Pipeline {
    kv: Arc<UnifiedKvCache>,
    layout: LeafLayout,
    arena: Vec<u8>,
    transport: Arc<Posted>,
    importer: Arc<PipelineImportConnector>,
    contract: PipelineContract,
    stages: Vec<Stage>,
}

impl Pipeline {
    fn new() -> Self {
        let clock = Arc::new(FixedClock(Instant::now()));
        let fabric = LoopbackFabric::new();
        let ts = TestSpec::new()
            .window("win", WINDOW as u32, 1)
            .full("kv", 1)
            .full("draft", 1)
            .max_seq_len(256)
            .max_batch(4);
        let kv = Arc::new(UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(100)));
        let fl = kv.fabric_layout();
        let arena = vec![0u8; fl.arena_len as usize];
        let layout = LeafLayout::from_fabric(&fl, &[arena.as_ptr() as usize], 1, true);
        let contract = PipelineContract {
            digest: vec![7; 32],
            model: "pipeline/test".into(),
            leaves: vec![0, 1],
            layers: vec![vec![vec![0]; 2], vec![vec![1]; 2]],
            slots: tight_slots(&[vec![vec![0]; 2], vec![vec![1]; 2]]),
            draft_leaf: None,
            row_leaves: Vec::new(),
        };
        // The complete model's class geometry: a leaf page is two layers.
        let mut class = layout.kv_layout.clone();
        for group in &mut class.groups {
            group.arity = 1;
            group.num_layers = 2;
        }
        let import_config = DisaggConfig {
            role: Some(DisaggRole::Import),
            ..DisaggConfig::default()
        };
        let ordinary = ConnectorSetup {
            role: DisaggRole::Import,
            config: import_config,
            model_id: "test/decoder".into(),
            kv_layout: layout.kv_layout.clone(),
            windows: layout.windows.clone(),
            transfer: layout.transfer.clone(),
        };
        let setup = ConnectorSetup {
            kv_layout: class.clone(),
            ..ordinary.clone()
        };
        let stages = (0..2)
            .map(|stage| Self::stage(&fabric, &clock, &contract, &class, &layout, stage))
            .collect();
        let transport = Arc::new(Posted {
            // SAFETY: a read copies between this test's arenas, which outlive
            // it, and nothing else touches them meanwhile.
            inner: unsafe { LoopbackTransport::new(fabric.clone(), 1) },
            reads: Mutex::new(Vec::new()),
        });
        let importer = Arc::new(
            PipelineImportConnector::with_clock(
                ordinary,
                setup,
                transport.clone(),
                contract.clone(),
                clock,
            )
            .expect("the decoder covers the pipeline's layers"),
        );
        kv.attach_transfer(Arc::new(LeafConnector::new(
            importer.clone(),
            LeafExports::new(
                layout.leaves.clone(),
                layout.rows.clone(),
                layout.windows.clone(),
                PAGE,
            ),
        )));
        Self {
            kv,
            layout,
            arena,
            transport,
            importer,
            contract,
            stages,
        }
    }

    fn stage(
        fabric: &Arc<LoopbackFabric>,
        clock: &Arc<FixedClock>,
        contract: &PipelineContract,
        class: &KVLayout,
        decoder: &LeafLayout,
        stage: usize,
    ) -> Stage {
        let mut kv_layout = class.clone();
        kv_layout.groups.truncate(2);
        for group in &mut kv_layout.groups {
            group.num_layers = 1;
            group.bytes_per_page_per_device /= 2;
            group.pages = STAGE_PAGES;
        }
        let page_bytes: Vec<usize> = kv_layout
            .groups
            .iter()
            .map(|g| g.bytes_per_page_per_device)
            .collect();
        let tensor = |g: usize| (STAGE_PAGES + 1) * page_bytes[g];
        let mut arena = vec![0u8; tensor(0) + tensor(1)];
        for g in 0..2 {
            for slot in 0..STAGE_PAGES {
                let start = g * tensor(0) + (1 + slot) * page_bytes[g];
                arena[start..start + page_bytes[g]].fill(stamp(g, slot, stage));
            }
        }
        let base = arena.as_ptr() as usize;
        let transfer = TransferLayout {
            groups: (0..2)
                .map(|g| GroupTransferLayout {
                    page_bytes: page_bytes[g],
                    data_bytes: page_bytes[g],
                    tensor_bytes: tensor(g),
                    bases: vec![base + g * tensor(0)],
                })
                .collect(),
            arenas: Vec::new(),
        };
        // SAFETY: as for the decoder's transport.
        let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
        let exporter = DisaggConnector::with_clock(
            ConnectorSetup {
                role: DisaggRole::Export,
                config: DisaggConfig {
                    role: Some(DisaggRole::Export),
                    ..DisaggConfig::default()
                },
                model_id: contract.model.clone(),
                kv_layout,
                windows: decoder.windows[..2].to_vec(),
                transfer,
            },
            transport,
            clock.clone(),
        )
        .with_pipeline_stage(contract.digest.clone(), stage as u32);
        Stage {
            exporter,
            _arena: arena,
        }
    }

    /// Every stage's fragment of `tokens`, joined.
    fn handoff(&self, id: RequestId, tokens: &[i64]) -> Vec<u8> {
        let n = tokens.len();
        let snapshot = ExportSnapshot {
            num_tokens: n,
            replica: 0,
            groups: (0..2)
                .map(|g| {
                    let pages: Vec<usize> = (fragment_first(g, n)..n.div_ceil(PAGE))
                        .map(|slot| 1 + slot)
                        .collect();
                    GroupPages {
                        group_index: g,
                        first_slot: fragment_first(g, n),
                        origins: vec![engine_kv::PageOrigin::default(); pages.len()],
                        pages,
                    }
                })
                .collect(),
        };
        let fragments = self
            .stages
            .iter()
            .map(|stage| {
                let handle = stage
                    .exporter
                    .export(id, &snapshot, tokens, None, &[])
                    .expect("the stage exports");
                assert!(stage.exporter.on_release(id), "the export holds its pages");
                handle.to_vec()
            })
            .collect();
        PipelineKvHandle::join(
            &self.contract,
            self.importer.capabilities().compat_digest,
            fragments,
            tokens,
        )
        .expect("the fragments join")
        .encode_to_bytes()
    }

    /// Plan and start the import of `prompt`'s hand-off. Returns the tokens
    /// reused and each stage's read bytes.
    fn start(&self, id: u64, prompt: &[i64], reuse: bool) -> (u32, Vec<u64>) {
        let rid = RequestId(id);
        let n = prompt.len() - 1;
        let handle = self.handoff(rid, &prompt[..n]);
        assert_eq!(self.kv.plan_import(rid, &handle, prompt, &[]), Ok(n));
        assert!(
            self.kv.can_reuse_import(rid),
            "a pipeline import reads a suffix"
        );
        self.transport.reads.lock().unwrap().clear();
        let reused = self
            .kv
            .start_import(rid, &to_u32(prompt), &[], n as u32, 0, reuse, &[], &[])
            .expect("the import starts");
        (reused, self.transport.reads.lock().unwrap().clone())
    }

    /// Drive `id`'s started import until it lands, and activate it.
    fn land(&self, id: u64, prompt: &[i64]) {
        let rid = RequestId(id);
        let n = prompt.len() as u32 - 1;
        for _ in 0..8 {
            let poll = self.kv.poll_transfers();
            assert!(poll.failed.is_empty(), "{:?}", poll.failed);
            if poll.completed.contains(&rid) {
                assert_eq!(
                    self.kv.import(ImportOp {
                        id: rid,
                        tokens: &to_u32(prompt),
                        media: &[],
                        imported: n,
                    }),
                    ImportResult::Imported { cached_tokens: n }
                );
                return;
            }
        }
        panic!("the import never landed");
    }

    /// Which stages' exports of `id` released their pages.
    fn settled(&self, id: u64) -> [bool; 2] {
        let mut settled = [false; 2];
        for _ in 0..8 {
            for (stage, settled) in self.stages.iter().zip(&mut settled) {
                *settled |= stage.exporter.poll().released.contains(&RequestId(id));
            }
        }
        settled
    }

    /// The pages of each group the next step zeroes.
    fn zeros(&self) -> Vec<usize> {
        let _ = self.kv.build_step(&BatchView {
            forward: 1,
            rows: &[] as &[BatchRow],
            pad_to: 1,
            decode_width: 1,
        });
        let ops = self.kv.take_pending_ops(0);
        self.layout
            .leaves
            .iter()
            .map(|&leaf| {
                ops.iter()
                    .filter(|o| matches!(o, KvOp::Zero { leaf: l, .. } if *l == leaf))
                    .count()
            })
            .collect()
    }

    /// Turn 1: a 70-token prompt, imported and finished, so its four full
    /// pages stay cached. Then every byte of the decoder is `FILL`.
    fn first_turn(&mut self, reuse: bool) {
        let first = prompt(70);
        let (reused, _) = self.start(1, &first, reuse);
        assert_eq!(reused, 0, "reuse {reuse}: turn 1 has nothing cached");
        self.land(1, &first);
        assert_eq!(self.settled(1), [true; 2]);
        drop(self.kv.release(RequestId(1), KvRelease::Finish));
        let _ = self.zeros();
        self.arena.fill(FILL);
    }

    /// The pages `id` holds in group `g`, by slot.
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

    fn page(&self, g: usize, page: usize) -> &[u8] {
        let transfer = &self.layout.transfer;
        let start = transfer.page_addr(g, 0, page) - self.arena.as_ptr() as usize;
        &self.arena[start..start + transfer.groups[g].page_bytes]
    }
}

/// Turn 2 extends turn 1's prompt. With reuse, each stage reads only its
/// layer of the slots past the decoder's cached prefix, which keeps its
/// bytes, and only the drafter's slots past it are zeroed; without it, each
/// stage reads the whole fragment and every drafter slot is zeroed. Every
/// read slot holds both stages' layers either way, and every stage's export
/// settles.
#[test]
fn a_second_turn_reads_only_each_stages_suffix() {
    for reuse in [false, true] {
        let mut pipeline = Pipeline::new();
        pipeline.first_turn(reuse);

        let second = prompt(100);
        let n = second.len() - 1;
        let end = n.div_ceil(PAGE);
        let (reused, reads) = pipeline.start(2, &second, reuse);
        // Turn 1 cached its four full pages of 69 tokens.
        let h = if reuse { 4 } else { 0 };
        assert_eq!(reused as usize, h * PAGE, "reuse {reuse}");
        assert_eq!(pipeline.zeros(), vec![0, 0, end - h], "reuse {reuse}");
        pipeline.land(2, &second);
        assert_eq!(pipeline.settled(2), [true; 2], "reuse {reuse}");

        let first_read = |g: usize| fragment_first(g, n).max(h);
        let stage_bytes: u64 = (0..2)
            .map(|g| {
                ((end - first_read(g)) * pipeline.layout.transfer.groups[g].page_bytes / 2) as u64
            })
            .sum();
        assert_eq!(
            reads,
            vec![stage_bytes; 2],
            "reuse {reuse}: each stage's read"
        );

        for g in 0..2 {
            let pages = pipeline.pages(g, 2);
            let half = pipeline.layout.transfer.groups[g].page_bytes / 2;
            for (slot, &page) in pages
                .iter()
                .enumerate()
                .take(end)
                .skip(fragment_first(g, n))
            {
                let page = pipeline.page(g, page);
                let (low, high) = page.split_at(half);
                let what = format!("reuse {reuse} group {g} slot {slot}");
                if slot < h {
                    assert!(page.iter().all(|&b| b == FILL), "{what}: reused");
                } else {
                    assert!(
                        low.iter().all(|&b| b == stamp(g, slot, 0)),
                        "{what}: stage 0"
                    );
                    assert!(
                        high.iter().all(|&b| b == stamp(g, slot, 1)),
                        "{what}: stage 1"
                    );
                }
            }
        }
        pipeline.kv.with_engine(0, |e| {
            engine_kv::pool::check_invariants(e).expect("invariants");
        });
        drop(pipeline.kv.release(RequestId(2), KvRelease::Finish));
    }
}

/// A stage read that fails fails the whole import, the reused prefix
/// included: once released, the decoder still caches turn 1's prefix and
/// nothing of turn 2's suffix, and both stages' exports settle.
#[test]
fn a_failed_stage_read_publishes_none_of_the_suffix() {
    let mut pipeline = Pipeline::new();
    pipeline.first_turn(true);
    let second = prompt(100);
    let tokens = to_u32(&second);
    assert_eq!(pipeline.kv.resident_prefix_pages(0, &tokens, &[]), 4);

    pipeline.transport.inner.fail_next_read();
    let (reused, _) = pipeline.start(2, &second, true);
    assert_eq!(reused as usize, 4 * PAGE);
    let mut failed = false;
    for _ in 0..8 {
        let poll = pipeline.kv.poll_transfers();
        assert!(!poll.completed.contains(&RequestId(2)), "never lands");
        failed |= poll.failed.iter().any(|(id, _)| *id == RequestId(2));
    }
    assert!(failed, "the failed stage read fails the import");
    drop(pipeline.kv.release(RequestId(2), KvRelease::Cancel));
    assert_eq!(pipeline.settled(2), [true; 2]);
    assert_eq!(pipeline.kv.resident_prefix_pages(0, &tokens, &[]), 4);
    pipeline.kv.with_engine(0, |e| {
        engine_kv::pool::check_invariants(e).expect("invariants");
    });
}

/// `handle` with `token` stamped into its envelope and every stage fragment,
/// as a PP exporter stamps `KvExport.reservation`.
fn stamped(handle: &[u8], token: &[u8]) -> Vec<u8> {
    let mut joined = PipelineKvHandle::decode_checked(handle).expect("a pipeline handle");
    joined.reservation = token.to_vec();
    for fragment in &mut joined.stages {
        let mut stage = KvHandle::decode_checked(fragment).expect("a stage fragment");
        stage.reservation = token.to_vec();
        *fragment = stage.encode_to_bytes();
    }
    joined.encode_to_bytes()
}

/// Schema 3 drops the grant-to-handle binding: a router may send the export
/// under a token it minted and reserve the decoder afterwards. The decoder
/// admits the import under its own grant, whatever token the handle carries,
/// and reads every stage. A decoder that matches the two again must advertise
/// a new schema.
#[test]
fn a_reserved_import_is_admitted_under_its_grant_whatever_token_the_handle_carries() {
    let pipeline = Pipeline::new();
    let model = ModelParams {
        name: "pipeline/test".into(),
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 1,
            head_dim: 4,
            ..Default::default()
        }],
        page_size: PAGE,
        vocab_size: 32_000,
        eos_token_ids: smallvec![2],
        ..Default::default()
    };
    let config = Config {
        max_batch_size: 4,
        max_seq_len: 256,
        disagg: DisaggConfig {
            role: Some(DisaggRole::Import),
            ..DisaggConfig::default()
        },
        ..Config::default()
    };
    let kv: Arc<UnifiedKvCache> = pipeline.kv.clone();
    let mut sched = Scheduler::new(config, &model, kv, None);

    let id = RequestId(7);
    let tokens = prompt(70);
    let n = tokens.len() - 1;
    let mut reply = sched.request_manager().reserve_kv_import(
        id,
        tokens.clone(),
        4,
        Duration::from_secs(30),
        None,
    );
    let _ = sched.construct_batch();
    let grant = reply
        .try_recv()
        .expect("reservation command processed")
        .expect("granted");
    let router_token = vec![0xA5; 24];
    assert_eq!(grant.token.len(), router_token.len());
    assert_ne!(grant.token, router_token);

    let handle = stamped(&pipeline.handoff(id, &tokens[..n]), &router_token);
    assert_eq!(
        PipelineKvHandle::decode_checked(&handle)
            .expect("a pipeline handle")
            .reservation,
        router_token
    );
    let mut import = KvImport::new(Arc::from(handle));
    import.reservation.clone_from(&grant.token);
    let request = Request {
        id,
        prompt_tokens: tokens.iter().copied().collect(),
        max_new_tokens: 4,
        eos_token_ids: smallvec![2],
        stream: Some(Arc::new(AsyncTokenStream::new(id))),
        disaggregation: Some(Disaggregation::Import(Arc::new(import))),
        ..Request::default()
    };
    let (consumed, mut answer) = tokio::sync::oneshot::channel();
    sched
        .request_manager()
        .consume_kv_import(request, grant.token, consumed);

    let batch = (0..8)
        .find_map(|_| sched.construct_batch())
        .expect("the import lands and decodes");
    answer
        .try_recv()
        .expect("consume answered")
        .expect("admitted under the decoder's grant");
    let row = &batch.sequences[0];
    assert_eq!(row.id, id);
    assert_eq!(row.cached_token_count, n, "the prompt came from the stages");
    assert_eq!(row.active_tokens.len(), 1, "only the last token runs");
    assert_eq!(pipeline.settled(7), [true; 2], "every stage was read");
}
