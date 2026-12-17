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
//! An eight-stage PP hand-off into a DCP8 decoder whose ranks each own whole
//! stage pages: stage page `8k + r` lands, layer by layer, on rank `r`'s
//! logical page `k`.
//!
//! Every stage holds one layer of the main leaf; the last also holds the
//! `NextN` leaf's one layer. A rank page is a stage page, so the decoder's
//! scheduler page is eight of them.
#![allow(clippy::cast_possible_truncation, clippy::too_many_lines)]

use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use engine_core::{
    Dtype, RequestId,
    disagg::{DisaggConfig, DisaggRole, ImportOutcome, KvTransferError},
};
use engine_disagg::{
    Clock, ConnectorSetup, DisaggConnector, GroupTransferLayout, LoopbackFabric, LoopbackTransport,
    TransferLayout,
    handle::DeviceAgent,
    pipeline::{DecoderRanks, PipelineContract, PipelineImportConnector, PipelineKvHandle},
    transport::{KvTransport, PeerId, PeerSpec, ReadPart, TransferId, TransferState},
};
use engine_kv::{
    ExportSnapshot, GroupPages, ImportTargets, KVGroupLayout, KVLayout, KvTransferConnector,
};

const DCP: usize = 8;
const STAGES: usize = 8;
/// Tokens of a stage page, which is one rank's device page.
const RANK_PAGE: usize = 4;
/// Tokens of the decoder's scheduler page.
const PAGE: usize = RANK_PAGE * DCP;
const ARITY: usize = 2;
const LAYER_BYTES: usize = 8;
/// Main-leaf layers of the complete decoder, one per stage.
const LAYERS: [usize; 2] = [STAGES, 1];
/// Device pages per tensor, null page included.
const PAGES: usize = 24;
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

/// One device's layout of `layers[g]` layers per group over `page`-token
/// pages.
fn layout(layers: &[usize], page: usize, n_devices: usize) -> KVLayout {
    KVLayout {
        groups: layers
            .iter()
            .enumerate()
            .map(|(group_index, &layers)| KVGroupLayout {
                group_index,
                arity: ARITY,
                num_layers: layers,
                slots_per_page: RANK_PAGE,
                page_size: page,
                kv_heads_per_device: 1,
                head_dim: 4,
                dtype: Dtype::Bfloat16,
                pages: PAGES - 1,
                null_page_id: 0,
                bytes_per_page_per_device: ARITY * layers * LAYER_BYTES,
                scales: None,
            })
            .collect(),
        n_devices,
    }
}

/// One device's tensors of `layers[g]` layers each, back to back.
struct Arena {
    bytes: Vec<u8>,
    layers: Vec<usize>,
}

impl Arena {
    fn new(layers: &[usize]) -> Self {
        let total: usize = layers
            .iter()
            .map(|&l| PAGES * ARITY * l * LAYER_BYTES)
            .sum();
        Self {
            bytes: vec![FILL; total],
            layers: layers.to_vec(),
        }
    }

    fn page_bytes(&self, group: usize) -> usize {
        ARITY * self.layers[group] * LAYER_BYTES
    }

    fn base(&self, group: usize) -> usize {
        (0..group).map(|g| PAGES * self.page_bytes(g)).sum()
    }

    fn offset(&self, group: usize, page: usize, plane: usize, layer: usize) -> usize {
        self.base(group)
            + page * self.page_bytes(group)
            + (plane * self.layers[group] + layer) * LAYER_BYTES
    }

    fn fill(&mut self, group: usize, page: usize, plane: usize, layer: usize, value: u8) {
        let start = self.offset(group, page, plane, layer);
        self.bytes[start..start + LAYER_BYTES].fill(value);
    }

    fn slice(&self, group: usize, page: usize, plane: usize, layer: usize) -> &[u8] {
        let start = self.offset(group, page, plane, layer);
        &self.bytes[start..start + LAYER_BYTES]
    }

    fn group_layout(&self, group: usize) -> GroupTransferLayout {
        GroupTransferLayout {
            page_bytes: self.page_bytes(group),
            data_bytes: self.page_bytes(group),
            tensor_bytes: PAGES * self.page_bytes(group),
            bases: vec![self.bytes.as_ptr() as usize + self.base(group)],
        }
    }
}

/// The transfer layout over `arenas`, one device each.
fn transfer(arenas: &[Arena]) -> TransferLayout {
    TransferLayout {
        groups: (0..arenas[0].layers.len())
            .map(|g| {
                let mut group = arenas[0].group_layout(g);
                group.bases = arenas.iter().map(|a| a.group_layout(g).bases[0]).collect();
                group
            })
            .collect(),
        arenas: Vec::new(),
    }
}

/// What stage page `slot` of `group` holds for global `layer`'s `plane`.
fn stamp(group: usize, slot: usize, plane: usize, layer: usize) -> u8 {
    (1 + group * 61 + slot * 13 + plane * 7 + layer * 3) as u8
}

fn contract() -> PipelineContract {
    let layers: Vec<Vec<Vec<usize>>> = (0..STAGES)
        .map(|stage| {
            let nextn = if stage == STAGES - 1 {
                vec![0]
            } else {
                Vec::new()
            };
            vec![vec![stage], nextn]
        })
        .collect();
    let slots = layers
        .iter()
        .map(|stage| stage.iter().map(Vec::len).collect())
        .collect();
    PipelineContract {
        digest: vec![7; 32],
        model: "pipeline/test".into(),
        leaves: vec![0, 1],
        layers,
        slots,
        draft_leaf: None,
        row_leaves: Vec::new(),
    }
}

fn import_setup(transfer: TransferLayout, layout: KVLayout) -> ConnectorSetup {
    ConnectorSetup {
        role: DisaggRole::Import,
        config: DisaggConfig {
            role: Some(DisaggRole::Import),
            ..DisaggConfig::default()
        },
        model_id: "test/decoder-dcp8".into(),
        kv_layout: layout,
        windows: vec![None, None],
        transfer,
    }
}

/// A loopback transport that records every part it posts.
struct Recording {
    inner: LoopbackTransport,
    parts: Mutex<Vec<Vec<ReadPart>>>,
}

impl KvTransport for Recording {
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
        self.parts.lock().unwrap().push(parts.clone());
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

/// Eight stage exporters and a DCP8 decoder on one loopback fabric. The
/// arenas sit behind the transports' raw addresses, so they live as long.
struct Bed {
    contract: PipelineContract,
    exporters: Vec<DisaggConnector>,
    stages: Vec<Arena>,
    decoder: PipelineImportConnector,
    ranks: Vec<Arena>,
    transport: Arc<Recording>,
}

/// Stage `stage`'s device page for its page `slot`: distinct per slot.
fn stage_page(stage: usize, slot: usize) -> usize {
    1 + (slot + 3 * stage) % (PAGES - 1)
}

/// The decoder's device page for logical page `k`, the same on every rank.
fn rank_page(k: usize) -> usize {
    PAGES - 1 - k
}

fn bed() -> Bed {
    let clock = Arc::new(FixedClock(Instant::now()));
    let fabric = LoopbackFabric::new();
    let contract = contract();
    let mut stages: Vec<Arena> = (0..STAGES)
        .map(|stage| Arena::new(&[1, 1][..contract.stage_leaves(stage)]))
        .collect();
    for (stage, arena) in stages.iter_mut().enumerate() {
        for g in 0..arena.layers.len() {
            for slot in 0..PAGES - 1 {
                for plane in 0..ARITY {
                    let layer = contract.layers[stage][g][0];
                    arena.fill(
                        g,
                        stage_page(stage, slot),
                        plane,
                        0,
                        stamp(g, slot, plane, layer),
                    );
                }
            }
        }
    }
    let exporters = stages
        .iter()
        .enumerate()
        .map(|(stage, arena)| {
            // SAFETY: the arenas outlive every read, and nothing else touches them.
            let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
            DisaggConnector::with_clock(
                ConnectorSetup {
                    role: DisaggRole::Export,
                    config: DisaggConfig {
                        role: Some(DisaggRole::Export),
                        ..DisaggConfig::default()
                    },
                    model_id: contract.model.clone(),
                    kv_layout: layout(&arena.layers, RANK_PAGE, 1),
                    windows: vec![None; arena.layers.len()],
                    transfer: transfer(std::slice::from_ref(arena)),
                },
                transport,
                clock.clone(),
            )
            .with_pipeline_stage(contract.digest.clone(), stage as u32)
        })
        .collect();
    let ranks: Vec<Arena> = (0..DCP).map(|_| Arena::new(&LAYERS)).collect();
    let transport = Arc::new(Recording {
        // SAFETY: as above.
        inner: unsafe { LoopbackTransport::new(fabric, DCP) },
        parts: Mutex::new(Vec::new()),
    });
    let ranks_transfer = transfer(&ranks);
    let decoder = PipelineImportConnector::with_ranks(
        import_setup(ranks_transfer.clone(), layout(&LAYERS, PAGE, DCP)),
        import_setup(ranks_transfer, layout(&LAYERS, RANK_PAGE, 1)),
        transport.clone(),
        contract.clone(),
        clock.clone(),
        DecoderRanks::Dcp {
            size: DCP,
            interleave: RANK_PAGE,
        },
    )
    .expect("a page-aligned DCP8 decoder takes the pipeline");
    Bed {
        contract,
        exporters,
        stages,
        decoder,
        ranks,
        transport,
    }
}

impl Bed {
    /// Exports `n` tokens from every stage and joins the hand-off.
    fn hand_off(&self, n: usize) -> (Vec<i64>, Vec<u8>) {
        let tokens: Vec<i64> = (0..i64::try_from(n).unwrap()).map(|t| 100 + t).collect();
        let fragments = self
            .exporters
            .iter()
            .enumerate()
            .map(|(stage, exporter)| {
                let pages: Vec<usize> = (0..n.div_ceil(RANK_PAGE))
                    .map(|slot| stage_page(stage, slot))
                    .collect();
                let snapshot = ExportSnapshot {
                    num_tokens: n,
                    replica: 0,
                    groups: (0..self.contract.stage_leaves(stage))
                        .map(|g| GroupPages {
                            group_index: g,
                            first_slot: 0,
                            pages: pages.clone(),
                            origins: vec![engine_kv::PageOrigin::default(); pages.len()],
                        })
                        .collect(),
                };
                let handle = exporter
                    .export(RequestId(1), &snapshot, &tokens, None, &[])
                    .expect("the stage exports");
                assert!(
                    exporter.on_release(RequestId(1)),
                    "the export holds its pages"
                );
                handle.to_vec()
            })
            .collect();
        let handle = PipelineKvHandle::join(
            &self.contract,
            self.decoder.capabilities().compat_digest,
            fragments,
            &tokens,
        )
        .expect("the fragments join");
        (tokens, handle.encode_to_bytes())
    }

    /// Plans and starts the import of `n` tokens into logical pages
    /// `first..`, then polls until it lands and every stage export settles.
    fn import(&self, n: usize, first: usize) {
        let (tokens, handle) = self.hand_off(n);
        let mut prompt = tokens;
        prompt.push(1);
        let id = RequestId(9);
        assert_eq!(self.decoder.plan_import(id, &handle, &prompt, &[]), Ok(n));
        let pages: Vec<usize> = (first..n.div_ceil(PAGE)).map(rank_page).collect();
        self.decoder
            .start_import(
                id,
                &ImportTargets {
                    num_tokens: n,
                    replica: 0,
                    groups: (0..2)
                        .map(|g| GroupPages {
                            group_index: g,
                            first_slot: first,
                            pages: pages.clone(),
                            origins: Vec::new(),
                        })
                        .collect(),
                },
            )
            .expect("the import starts");
        let mut landed = false;
        let mut settled = [false; STAGES];
        for _ in 0..100 {
            for (exporter, settled) in self.exporters.iter().zip(&mut settled) {
                *settled |= exporter.poll().released.contains(&RequestId(1));
            }
            landed |= self
                .decoder
                .poll()
                .imports
                .iter()
                .any(|(i, outcome)| *i == id && matches!(outcome, ImportOutcome::Landed));
            if landed && settled.iter().all(|&s| s) {
                break;
            }
        }
        assert!(landed, "every stage's read lands");
        assert_eq!(settled, [true; STAGES], "every stage's export settles");
        assert!(self.exporters.iter().all(|e| !e.pending()));
    }

    /// Checks every rank's landed bytes: rank `r`'s logical page `k` holds
    /// stage page `8k + r` of every layer, for `k` from `first`, if the
    /// prompt reaches that page; every other byte is untouched.
    fn check(&self, n: usize, first: usize) {
        let stage_pages = n.div_ceil(RANK_PAGE);
        for (r, rank) in self.ranks.iter().enumerate() {
            for k in 0..n.div_ceil(PAGE) {
                let slot = k * DCP + r;
                for (g, &layers) in LAYERS.iter().enumerate() {
                    for plane in 0..ARITY {
                        for layer in 0..layers {
                            let want = if k >= first && slot < stage_pages {
                                stamp(g, slot, plane, layer)
                            } else {
                                FILL
                            };
                            assert_eq!(
                                rank.slice(g, rank_page(k), plane, layer),
                                vec![want; LAYER_BYTES],
                                "rank {r} page {k} group {g} plane {plane} layer {layer}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The parts each stage posted, in stage order.
    fn posted(&self) -> Vec<Vec<ReadPart>> {
        self.transport.parts.lock().unwrap().clone()
    }
}

/// 70 tokens: 18 stage pages over three logical pages, the last of which
/// reaches ranks 0 and 1 only. Every rank reads from every stage, and every
/// stage's lease settles on the eight `cover`ed reads from its one device.
#[test]
fn eight_stages_land_on_dcp8_ranks() {
    let bed = bed();
    bed.import(70, 0);
    bed.check(70, 0);
    let posted = bed.posted();
    assert_eq!(posted.len(), STAGES);
    for (stage, parts) in posted.iter().enumerate() {
        assert_eq!(parts.len(), DCP, "stage {stage}");
        for (r, part) in parts.iter().enumerate() {
            assert_eq!((part.local_device, part.remote_device), (r, 0));
            let pages = if r < 2 { 3 } else { 2 };
            // One span per plane per page; the last stage adds its NextN leaf.
            let leaves = if stage == STAGES - 1 { 2 } else { 1 };
            assert_eq!(
                part.descs.len(),
                pages * ARITY * leaves,
                "stage {stage} rank {r}"
            );
            assert!(part.descs.iter().all(|desc| desc.len == LAYER_BYTES));
        }
    }
}

/// Rank `r`'s descriptors for stage `s`'s layer: the decoder page of logical
/// page `k`, at the layer's offset in its plane, from stage page `8k + r`.
#[test]
fn a_stride_read_scatters_each_layer_into_the_rank_page() {
    let bed = bed();
    bed.import(70, 0);
    let posted = bed.posted();
    let stage = 3;
    let r = 5;
    let part = &posted[stage][r];
    let page_bytes = ARITY * STAGES * LAYER_BYTES;
    let stage_page_bytes = ARITY * LAYER_BYTES;
    let rank_base = bed.ranks[r].bytes.as_ptr() as usize;
    let stage_base = bed.stages[stage].bytes.as_ptr() as usize;
    let mut want = Vec::new();
    for k in 0..2 {
        for plane in 0..ARITY {
            want.push((
                rank_base + rank_page(k) * page_bytes + (plane * STAGES + stage) * LAYER_BYTES,
                stage_base
                    + stage_page(stage, k * DCP + r) * stage_page_bytes
                    + plane * LAYER_BYTES,
            ));
        }
    }
    let got: Vec<(usize, usize)> = part.descs.iter().map(|d| (d.local, d.remote)).collect();
    assert_eq!(got, want);
}

/// A 10-token prompt fills three stage pages, so only ranks 0 to 2 read.
/// Each stage's lease settles after those three reads.
#[test]
fn a_short_prompt_settles_after_the_ranks_it_reaches() {
    let bed = bed();
    bed.import(10, 0);
    bed.check(10, 0);
    for parts in bed.posted() {
        let ranks: Vec<usize> = parts.iter().map(|part| part.local_device).collect();
        assert_eq!(ranks, [0, 1, 2]);
    }
}

/// A decoder prefix hit drops whole scheduler pages: logical pages 0 and 1
/// keep their bytes, and only ranks 0 and 1 read logical page 2.
#[test]
fn a_prefix_hit_reads_only_the_ranks_of_the_suffix_pages() {
    let bed = bed();
    bed.import(70, 2);
    bed.check(70, 2);
    for parts in bed.posted() {
        let ranks: Vec<usize> = parts.iter().map(|part| part.local_device).collect();
        assert_eq!(ranks, [0, 1]);
    }
}

/// Only the last stage holds the `NextN` leaf, so only its reads carry the
/// leaf's pages; the decoder's `NextN` pages hold the last stage's layer.
#[test]
fn only_the_last_stage_reads_the_nextn_leaf() {
    let bed = bed();
    bed.import(70, 0);
    let nextn_base = bed.ranks[0].bytes.as_ptr() as usize + bed.ranks[0].base(1);
    for (stage, parts) in bed.posted().iter().enumerate() {
        let reads_nextn = parts[0].descs.iter().any(|desc| desc.local >= nextn_base);
        assert_eq!(reads_nextn, stage == STAGES - 1, "stage {stage}");
    }
}

/// The DCP decoder advertises the hand-off digest a TP1 decoder of one rank's
/// geometry does, which is what the stages' coordinator computes.
#[test]
fn a_dcp_decoder_advertises_the_per_rank_handoff_digest() {
    let bed = bed();
    let fabric = LoopbackFabric::new();
    let rank = Arena::new(&LAYERS);
    // SAFETY: nothing is read.
    let transport = Arc::new(unsafe { LoopbackTransport::new(fabric, 1) });
    let setup = import_setup(
        transfer(std::slice::from_ref(&rank)),
        layout(&LAYERS, RANK_PAGE, 1),
    );
    let tp1 = PipelineImportConnector::new(setup.clone(), setup, transport, contract()).unwrap();
    let dcp = bed.decoder.capabilities();
    assert_eq!(dcp.compat_digest, tp1.capabilities().compat_digest);
    assert_eq!((dcp.dcp_size, dcp.dcp_interleave), (8, RANK_PAGE as u32));
}

/// A DCP decoder must own whole stage pages per rank, over whole replicas of
/// its ranks.
#[test]
fn a_decoder_that_cannot_take_stage_pages_is_refused() {
    let fabric = LoopbackFabric::new();
    let ranks: Vec<Arena> = (0..DCP).map(|_| Arena::new(&LAYERS)).collect();
    // SAFETY: nothing is read.
    let transport: Arc<dyn KvTransport> = Arc::new(unsafe { LoopbackTransport::new(fabric, DCP) });
    let clock: Arc<dyn Clock> = Arc::new(FixedClock(Instant::now()));
    // The ordinary connector reads complete engines' handles into every rank
    // of a replica, so a DCP decoder's ordinary layout spans its ranks.
    let ordinary_for = |setup: &ConnectorSetup, ranks| {
        let mut ordinary = setup.clone();
        if let DecoderRanks::Dcp { size, .. } = ranks {
            ordinary.kv_layout = layout(&LAYERS, PAGE, size);
        }
        ordinary
    };
    let build = |setup: ConnectorSetup, ranks| {
        PipelineImportConnector::with_ranks(
            ordinary_for(&setup, ranks),
            setup,
            transport.clone(),
            contract(),
            clock.clone(),
            ranks,
        )
        .err()
    };
    let per_rank = import_setup(transfer(&ranks), layout(&LAYERS, RANK_PAGE, 1));
    let dcp = |size, interleave| DecoderRanks::Dcp { size, interleave };
    // Eight one-device DP replicas, or two DCP4 replicas, take it too.
    assert!(build(per_rank.clone(), DecoderRanks::Tp1).is_none());
    assert!(build(per_rank.clone(), dcp(4, RANK_PAGE)).is_none());
    assert!(build(per_rank.clone(), dcp(DCP, 1)).is_some_and(|e| e.contains("interleave")));
    assert!(build(per_rank.clone(), dcp(3, RANK_PAGE)).is_some_and(|e| e.contains("ranks")));
    let mut whole = per_rank.clone();
    whole.kv_layout = layout(&LAYERS, PAGE, DCP);
    assert!(build(whole, dcp(DCP, RANK_PAGE)).is_some_and(|e| e.contains("one device's")));
    let mut windowed = per_rank.clone();
    windowed.windows = vec![Some(16), None];
    assert!(build(windowed, dcp(DCP, RANK_PAGE)).is_some_and(|e| e.contains("windows")));
    let one_device_ordinary = PipelineImportConnector::with_ranks(
        per_rank.clone(),
        per_rank.clone(),
        transport.clone(),
        contract(),
        clock.clone(),
        dcp(DCP, RANK_PAGE),
    )
    .err();
    assert!(one_device_ordinary.is_some_and(|e| e.contains("ordinary layout")));
    assert!(build(per_rank, dcp(DCP, RANK_PAGE)).is_none());
}

/// A stage fragment sent alone takes the decoder's ordinary path and is
/// refused there: its compat digest (one stage's layers) is not the
/// decoder's. Only a pipeline hand-off reads stage fragments.
#[test]
fn a_lone_stage_fragment_is_not_an_ordinary_import() {
    let bed = bed();
    let (tokens, _) = bed.hand_off(10);
    let fragment = {
        let exporter = &bed.exporters[0];
        let pages: Vec<usize> = (0..3).map(|slot| stage_page(0, slot)).collect();
        exporter
            .export(
                RequestId(2),
                &ExportSnapshot {
                    num_tokens: 10,
                    replica: 0,
                    groups: vec![GroupPages {
                        group_index: 0,
                        first_slot: 0,
                        pages: pages.clone(),
                        origins: vec![engine_kv::PageOrigin::default(); 3],
                    }],
                },
                &tokens,
                None,
                &[],
            )
            .unwrap()
    };
    let mut prompt = tokens;
    prompt.push(1);
    assert_eq!(
        bed.decoder
            .plan_import(RequestId(3), &fragment, &prompt, &[]),
        Err(KvTransferError::LayoutMismatch)
    );
}
