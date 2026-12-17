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
//! A PP hand-off over the unified pool, byte for byte: two stages each export
//! their half of the layers of a sliding-window and a full KV group, and a
//! complete decoder scatters every stage's layers into its own pages.
//!
//! A page is laid out plane-major, then layer-major (a class page, which a KV
//! group's leaf page is), so a stage's page of layers `[a, b)` lands in the
//! decoder page's slices for those layers, plane by plane.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::{
    Dtype, KvLease, KvLeaseHandle, RequestId,
    disagg::{DisaggConfig, DisaggRole, ImportOutcome, KvTransferError},
    request::{EmbeddingSource, MediaGrid, RequestImage},
};
use engine_disagg::{
    Clock, ConnectorSetup, DisaggConnector, GroupTransferLayout, LeafExports, LoopbackFabric,
    LoopbackTransport, TransferLayout,
    handle::DeviceAgent,
    pipeline::{PipelineContract, PipelineImportConnector, PipelineKvHandle},
    transport::{KvTransport, PeerId, PeerSpec, ReadPart, TransferId, TransferState},
};
use engine_kv::{
    ExportSnapshot, GroupPages, ImportTargets, KVGroupLayout, KVLayout, KvTransferConnector,
};

/// Slots of pages that hold exactly their layers.
fn tight_slots(layers: &[Vec<Vec<usize>>]) -> Vec<Vec<usize>> {
    layers
        .iter()
        .map(|stage| stage.iter().map(Vec::len).collect())
        .collect()
}

const PAGE: usize = 4;
const WINDOW: usize = 8;
const ARITY: usize = 2;
/// Bytes of one layer's plane of a page: 4 tokens x 1 head x 4 dims x bf16.
const LAYER_BYTES: usize = PAGE * 4 * 2;
const DECODER_LAYERS: usize = 4;
const STAGE_LAYERS: usize = 2;
/// Logical pages per group (the tensor holds one more, the null page).
const PAGES: usize = 8;
/// The exported prompt: 14 tokens, so the window group sends its last three
/// pages (a reader at 14 reads from token 7) and the full group all four.
const N: usize = 14;

struct FixedClock(Instant);

impl Clock for FixedClock {
    fn now(&self) -> Instant {
        self.0
    }

    fn unix_ms(&self) -> u64 {
        1_000_000
    }
}

fn layout(layers: usize) -> KVLayout {
    KVLayout {
        groups: (0..2)
            .map(|group_index| KVGroupLayout {
                group_index,
                arity: ARITY,
                num_layers: layers,
                slots_per_page: PAGE,
                page_size: PAGE,
                kv_heads_per_device: 1,
                head_dim: 4,
                dtype: Dtype::Bfloat16,
                pages: PAGES,
                null_page_id: 0,
                bytes_per_page_per_device: ARITY * layers * LAYER_BYTES,
                scales: None,
            })
            .collect(),
        n_devices: 1,
    }
}

/// One engine's stand-in arena: each group's tensor back to back.
struct Arena {
    bytes: Mutex<Vec<u8>>,
    data_bytes: usize,
    page_bytes: usize,
}

impl Arena {
    fn new(layers: usize) -> Self {
        Self::padded(layers, 0)
    }

    /// Each page's data followed by `pad` bytes, as a padded leaf strides.
    fn padded(layers: usize, pad: usize) -> Self {
        let data_bytes = ARITY * layers * LAYER_BYTES;
        let page_bytes = data_bytes + pad;
        Self {
            bytes: Mutex::new(vec![0; 2 * (PAGES + 1) * page_bytes]),
            data_bytes,
            page_bytes,
        }
    }

    fn tensor_bytes(&self) -> usize {
        (PAGES + 1) * self.page_bytes
    }

    fn transfer(&self) -> TransferLayout {
        let base = self.bytes.lock().unwrap().as_ptr() as usize;
        TransferLayout {
            groups: (0..2)
                .map(|g| GroupTransferLayout {
                    page_bytes: self.page_bytes,
                    data_bytes: self.data_bytes,
                    tensor_bytes: self.tensor_bytes(),
                    bases: vec![base + g * self.tensor_bytes()],
                })
                .collect(),
            arenas: Vec::new(),
        }
    }

    fn slice(
        &self,
        group: usize,
        page: usize,
        plane: usize,
        layer: usize,
        layers: usize,
    ) -> Vec<u8> {
        let start = group * self.tensor_bytes()
            + page * self.page_bytes
            + (plane * layers + layer) * LAYER_BYTES;
        self.bytes.lock().unwrap()[start..start + LAYER_BYTES].to_vec()
    }

    /// The bytes past `page`'s data, up to its stride.
    fn pad(&self, group: usize, page: usize) -> Vec<u8> {
        let start = group * self.tensor_bytes() + page * self.page_bytes;
        self.bytes.lock().unwrap()[start + self.data_bytes..start + self.page_bytes].to_vec()
    }

    fn fill(&self, group: usize, page: usize, plane: usize, layer: usize, layers: usize, v: u8) {
        let start = group * self.tensor_bytes()
            + page * self.page_bytes
            + (plane * layers + layer) * LAYER_BYTES;
        self.bytes.lock().unwrap()[start..start + LAYER_BYTES].fill(v);
    }
}

/// What a page of `group` at `slot` holds for global `layer`'s `plane`.
fn stamp(group: usize, slot: usize, plane: usize, layer: usize) -> u8 {
    (1 + group * 61 + slot * 13 + plane * 7 + layer * 3) as u8
}

fn first_slot(group: usize) -> usize {
    if group == 0 {
        N.saturating_sub(WINDOW - 1) / PAGE
    } else {
        0
    }
}

fn windows() -> Vec<Option<usize>> {
    vec![Some(WINDOW), None]
}

/// A transport that counts how often its owner drains notifications, and
/// the bytes each posted read names.
struct CountingDrains {
    inner: LoopbackTransport,
    drains: AtomicUsize,
    posted: Mutex<Vec<u64>>,
}

impl KvTransport for CountingDrains {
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
        post_by: std::time::Instant,
    ) -> Result<TransferId, String> {
        let bytes = parts
            .iter()
            .flat_map(|part| &part.descs)
            .map(|desc| desc.len as u64)
            .sum();
        self.posted.lock().unwrap().push(bytes);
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
        self.drains.fetch_add(1, Ordering::Relaxed);
        self.inner.take_notifications()
    }
}

/// Each stage reads only the pages past a prefix the decoder reuses: its
/// read names the suffix slots of every leaf it holds, the decoder's prefix
/// pages keep their bytes, and every stage's export settles. `read_from` 0 is
/// a whole hand-off; 3 reads the last, partial page alone.
#[test]
fn every_stage_lands_its_layers_in_the_decoders_pages() {
    for read_from in [0, 2, 3] {
        land_from(read_from, 0, &[0, 1]);
    }
}

/// A decoder whose groups are in another order than the pipeline's leaves (an
/// artifact decoder lists each cache's scales after its values, a pipeline
/// every values leaf first) lands each leaf in its own group, and names
/// groups to the engine in its own order.
#[test]
fn a_decoder_in_another_group_order_lands_each_leaf_in_its_group() {
    for read_from in [0, 3] {
        land_from(read_from, 0, &[1, 0]);
    }
}

/// A padded decoder (`--kv-jenga-max-padding-fraction`) scatters each stage's
/// layers at its own stride, not at the data's, and leaves the pad untouched.
#[test]
fn a_padded_decoder_lands_every_stages_layers_at_its_stride() {
    for read_from in [0, 3] {
        land_from(read_from, 3 * LAYER_BYTES, &[0, 1]);
    }
}

/// `decoder_pad` bytes of pad follow each of the decoder's pages' data, and
/// leaf `g` lands in the decoder's group `leaf_groups[g]`.
fn land_from(read_from: usize, decoder_pad: usize, leaf_groups: &[usize]) {
    const FILL: u8 = 0xEE;
    let clock = Arc::new(FixedClock(Instant::now()));
    let fabric = LoopbackFabric::new();
    let contract = PipelineContract {
        digest: vec![7; 32],
        model: "pipeline/test".into(),
        leaves: vec![0, 1],
        layers: vec![vec![vec![0, 1]; 2], vec![vec![2, 3]; 2]],
        slots: tight_slots(&[vec![vec![0, 1]; 2], vec![vec![2, 3]; 2]]),
        draft_leaf: None,
        row_leaves: Vec::new(),
    };
    let tokens: Vec<i64> = (0..N as i64).map(|t| 100 + t).collect();
    // Each stage writes its layers into its own (different) pages.
    let stages: Vec<(Arena, Vec<Vec<usize>>)> = (0..2)
        .map(|stage| {
            let arena = Arena::new(STAGE_LAYERS);
            let pages: Vec<Vec<usize>> = (0..2)
                .map(|g| {
                    (first_slot(g)..N.div_ceil(PAGE))
                        .map(|slot| 1 + (slot + stage * 3) % (PAGES - 1))
                        .collect()
                })
                .collect();
            for (g, group_pages) in pages.iter().enumerate() {
                for (i, &page) in group_pages.iter().enumerate() {
                    let slot = first_slot(g) + i;
                    for plane in 0..ARITY {
                        for local in 0..STAGE_LAYERS {
                            let layer = stage * STAGE_LAYERS + local;
                            arena.fill(
                                g,
                                page,
                                plane,
                                local,
                                STAGE_LAYERS,
                                stamp(g, slot, plane, layer),
                            );
                        }
                    }
                }
            }
            (arena, pages)
        })
        .collect();
    let mut fragments = Vec::new();
    for (stage, (arena, pages)) in stages.iter().enumerate() {
        // SAFETY: the arenas outlive every read, and nothing else touches them.
        let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
        let exporter = DisaggConnector::with_clock(
            ConnectorSetup {
                role: DisaggRole::Export,
                config: DisaggConfig {
                    role: Some(DisaggRole::Export),
                    ..DisaggConfig::default()
                },
                model_id: contract.model.clone(),
                kv_layout: layout(STAGE_LAYERS),
                windows: windows(),
                transfer: arena.transfer(),
            },
            transport,
            clock.clone(),
        )
        .with_pipeline_stage(contract.digest.clone(), stage as u32);
        let snapshot = ExportSnapshot {
            num_tokens: N,
            replica: 0,
            groups: pages
                .iter()
                .enumerate()
                .map(|(g, pages)| GroupPages {
                    group_index: g,
                    first_slot: first_slot(g),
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
        fragments.push((exporter, handle.to_vec()));
    }

    let decoder = Arena::padded(DECODER_LAYERS, decoder_pad);
    decoder.bytes.lock().unwrap().fill(FILL);
    let transport = Arc::new(CountingDrains {
        // SAFETY: as above.
        inner: unsafe { LoopbackTransport::new(fabric.clone(), 1) },
        drains: AtomicUsize::new(0),
        posted: Mutex::new(Vec::new()),
    });
    let setup = ConnectorSetup {
        role: DisaggRole::Import,
        config: DisaggConfig {
            role: Some(DisaggRole::Import),
            ..DisaggConfig::default()
        },
        model_id: "test/decoder".into(),
        kv_layout: layout(DECODER_LAYERS),
        windows: leaf_groups.iter().map(|&g| windows()[g]).collect(),
        transfer: decoder.transfer(),
    };
    let importer = PipelineImportConnector::with_leaf_groups(
        setup.clone(),
        setup,
        transport.clone(),
        contract.clone(),
        clock,
        leaf_groups.to_vec(),
    )
    .expect("the decoder covers the pipeline's layers");
    assert!(importer.reads_suffix(), "stages read a suffix");
    let handle = PipelineKvHandle::join(
        &contract,
        importer.capabilities().compat_digest,
        fragments.iter().map(|(_, h)| h.clone()).collect(),
        &tokens,
    )
    .expect("the fragments join");
    let mut prompt = tokens.clone();
    prompt.push(1);
    // The stages take the one digest check for granted: it must still catch
    // a different prompt.
    let mut other = prompt.clone();
    other[3] += 1;
    assert_eq!(
        importer.plan_import(RequestId(8), &handle.encode_to_bytes(), &other, &[]),
        Err(KvTransferError::TokenMismatch)
    );
    let id = RequestId(9);
    assert_eq!(
        importer.plan_import(id, &handle.encode_to_bytes(), &prompt, &[]),
        Ok(N)
    );
    // The decoder lands into pages of its own, past the slots it reuses.
    let first = |g: usize| first_slot(g).max(read_from);
    let slot_page = |slot: usize| PAGES - 1 - slot;
    let targets: Vec<Vec<usize>> = (0..2)
        .map(|g| (first(g)..N.div_ceil(PAGE)).map(slot_page).collect())
        .collect();
    // The engine names its groups in its own order.
    let leaf_of = |group: usize| leaf_groups.iter().position(|&g| g == group).unwrap();
    importer
        .start_import(
            id,
            &ImportTargets {
                num_tokens: N,
                replica: 0,
                groups: (0..2)
                    .map(|group| GroupPages {
                        group_index: group,
                        first_slot: first(leaf_of(group)),
                        pages: targets[leaf_of(group)].clone(),
                        origins: Vec::new(),
                    })
                    .collect(),
            },
        )
        .expect("the import starts");
    for (g, &group) in leaf_groups.iter().enumerate() {
        assert_eq!(
            importer.first_written_slot(id, group),
            Some(first_slot(g)),
            "group {group} holds leaf {g}"
        );
    }
    let mut origins: Vec<(usize, usize)> = importer
        .import_origins(id)
        .iter()
        .map(|group| (group.group_index, group.first_slot))
        .collect();
    origins.sort_unstable();
    let mut want: Vec<(usize, usize)> = (0..2).map(|g| (leaf_groups[g], first_slot(g))).collect();
    want.sort_unstable();
    assert_eq!(origins, want, "origins name the decoder's groups");
    let stage_page = (ARITY * STAGE_LAYERS * LAYER_BYTES) as u64;
    let suffix: u64 = targets.iter().map(|pages| pages.len() as u64).sum();
    assert_eq!(
        *transport.posted.lock().unwrap(),
        vec![suffix * stage_page; 2],
        "read_from {read_from}: each stage reads its layers of the suffix pages"
    );
    let mut landed = false;
    let mut settled = [false; 2];
    for _ in 0..100 {
        for ((exporter, _), settled) in fragments.iter().zip(&mut settled) {
            *settled |= exporter.poll().released.contains(&RequestId(1));
        }
        if importer
            .poll()
            .imports
            .iter()
            .any(|(i, outcome)| *i == id && matches!(outcome, ImportOutcome::Landed))
        {
            landed = true;
            break;
        }
    }
    assert!(landed, "every stage's read lands");
    for _ in 0..100 {
        for ((exporter, _), settled) in fragments.iter().zip(&mut settled) {
            *settled |= exporter.poll().released.contains(&RequestId(1));
        }
    }
    assert_eq!(settled, [true; 2], "every stage's export settles");
    // Peers notify only exporters, so the import-only decoder never drains:
    // on NIXL a drain locks every agent.
    assert_eq!(transport.drains.load(Ordering::Relaxed), 0);
    for (g, &group) in leaf_groups.iter().enumerate() {
        for slot in first_slot(g)..N.div_ceil(PAGE) {
            let want = |plane, layer| {
                if slot < first(g) {
                    FILL
                } else {
                    stamp(g, slot, plane, layer)
                }
            };
            for plane in 0..ARITY {
                for layer in 0..DECODER_LAYERS {
                    assert_eq!(
                        decoder.slice(group, slot_page(slot), plane, layer, DECODER_LAYERS),
                        vec![want(plane, layer); LAYER_BYTES],
                        "read_from {read_from} group {g} slot {slot} plane {plane} layer {layer}"
                    );
                }
            }
            assert_eq!(
                decoder.pad(group, slot_page(slot)),
                vec![FILL; decoder_pad],
                "read_from {read_from} group {g} slot {slot}"
            );
        }
    }
}

/// A per-request row leaf (a KV group's compressor ring, a sparse indexer's K
/// ring) travels as its one page whatever the prompt's length, and each
/// stage's layers of it land in the decoder's row beside the paged group's
/// pages.
#[test]
fn every_stage_lands_its_layers_of_a_ring_row() {
    const FILL: u8 = 0xEE;
    const ROW: usize = 1;
    let clock = Arc::new(FixedClock(Instant::now()));
    let fabric = LoopbackFabric::new();
    let stage_layers = vec![vec![vec![0, 1]; 2], vec![vec![2, 3]; 2]];
    let contract = PipelineContract {
        digest: vec![7; 32],
        model: "pipeline/test".into(),
        leaves: vec![0, 0],
        slots: tight_slots(&stage_layers),
        layers: stage_layers,
        draft_leaf: None,
        row_leaves: vec![false, true],
    };
    let windows = vec![None, None];
    // Group 0 is paged over the prompt; group 1 is the request's one row.
    let slots = |g: usize| if g == ROW { 1 } else { N.div_ceil(PAGE) };
    let tokens: Vec<i64> = (0..N as i64).map(|t| 100 + t).collect();
    let stages: Vec<(Arena, Vec<Vec<usize>>)> = (0..2)
        .map(|stage| {
            let arena = Arena::new(STAGE_LAYERS);
            let pages: Vec<Vec<usize>> = (0..2)
                .map(|g| {
                    (0..slots(g))
                        .map(|slot| 1 + (slot + stage * 3 + g) % (PAGES - 1))
                        .collect()
                })
                .collect();
            for (g, group_pages) in pages.iter().enumerate() {
                for (slot, &page) in group_pages.iter().enumerate() {
                    for plane in 0..ARITY {
                        for local in 0..STAGE_LAYERS {
                            let layer = stage * STAGE_LAYERS + local;
                            arena.fill(
                                g,
                                page,
                                plane,
                                local,
                                STAGE_LAYERS,
                                stamp(g, slot, plane, layer),
                            );
                        }
                    }
                }
            }
            (arena, pages)
        })
        .collect();
    let mut fragments = Vec::new();
    for (stage, (arena, pages)) in stages.iter().enumerate() {
        // SAFETY: the arenas outlive every read, and nothing else touches them.
        let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
        let exporter = DisaggConnector::with_clock(
            ConnectorSetup {
                role: DisaggRole::Export,
                config: DisaggConfig {
                    role: Some(DisaggRole::Export),
                    ..DisaggConfig::default()
                },
                model_id: contract.model.clone(),
                kv_layout: layout(STAGE_LAYERS),
                windows: windows.clone(),
                transfer: arena.transfer(),
            },
            transport,
            clock.clone(),
        )
        .with_pipeline_stage(contract.digest.clone(), stage as u32);
        let snapshot = ExportSnapshot {
            num_tokens: N,
            replica: 0,
            groups: pages
                .iter()
                .enumerate()
                .map(|(g, pages)| GroupPages {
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
        fragments.push((exporter, handle.to_vec()));
    }

    let decoder = Arena::new(DECODER_LAYERS);
    decoder.bytes.lock().unwrap().fill(FILL);
    // SAFETY: as above.
    let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
    let setup = ConnectorSetup {
        role: DisaggRole::Import,
        config: DisaggConfig {
            role: Some(DisaggRole::Import),
            ..DisaggConfig::default()
        },
        model_id: "test/decoder".into(),
        kv_layout: layout(DECODER_LAYERS),
        windows,
        transfer: decoder.transfer(),
    };
    let importer = PipelineImportConnector::with_clock(
        setup.clone(),
        setup,
        transport,
        contract.clone(),
        clock,
    )
    .expect("the decoder covers the pipeline's layers");
    let handle = PipelineKvHandle::join(
        &contract,
        importer.capabilities().compat_digest,
        fragments.iter().map(|(_, h)| h.clone()).collect(),
        &tokens,
    )
    .expect("the fragments join");
    let mut prompt = tokens.clone();
    prompt.push(1);
    let id = RequestId(9);
    assert_eq!(
        importer.plan_import(id, &handle.encode_to_bytes(), &prompt, &[]),
        Ok(N)
    );
    let slot_page = |g: usize, slot: usize| PAGES - 1 - slot - g;
    let targets: Vec<Vec<usize>> = (0..2)
        .map(|g| (0..slots(g)).map(|slot| slot_page(g, slot)).collect())
        .collect();
    importer
        .start_import(
            id,
            &ImportTargets {
                num_tokens: N,
                replica: 0,
                groups: targets
                    .iter()
                    .enumerate()
                    .map(|(g, pages)| GroupPages {
                        group_index: g,
                        first_slot: 0,
                        pages: pages.clone(),
                        origins: Vec::new(),
                    })
                    .collect(),
            },
        )
        .expect("the import starts");
    let mut landed = false;
    for _ in 0..100 {
        for (exporter, _) in &fragments {
            exporter.poll();
        }
        if importer
            .poll()
            .imports
            .iter()
            .any(|(i, outcome)| *i == id && matches!(outcome, ImportOutcome::Landed))
        {
            landed = true;
            break;
        }
    }
    assert!(landed, "every stage's read lands");
    for g in 0..2 {
        for slot in 0..slots(g) {
            for plane in 0..ARITY {
                for layer in 0..DECODER_LAYERS {
                    assert_eq!(
                        decoder.slice(g, slot_page(g, slot), plane, layer, DECODER_LAYERS),
                        vec![stamp(g, slot, plane, layer); LAYER_BYTES],
                        "group {g} slot {slot} plane {plane} layer {layer}"
                    );
                }
            }
        }
    }
    // The row's one page is all a stage reads of it, however long the
    // prompt: the decoder's other pages of the row's group, the null page
    // included, stay untouched in every layer.
    for page in 0..=PAGES {
        if page != slot_page(ROW, 0) {
            for plane in 0..ARITY {
                for layer in 0..DECODER_LAYERS {
                    assert_eq!(
                        decoder.slice(ROW, page, plane, layer, DECODER_LAYERS),
                        vec![FILL; LAYER_BYTES],
                        "row group page {page} plane {plane} layer {layer}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_decoder_missing_a_pipeline_layer_is_refused() {
    let fabric = LoopbackFabric::new();
    let decoder = Arena::new(DECODER_LAYERS);
    // SAFETY: nothing is read.
    let transport = Arc::new(unsafe { LoopbackTransport::new(fabric, 1) });
    let setup = ConnectorSetup {
        role: DisaggRole::Import,
        config: DisaggConfig::default(),
        model_id: "test/decoder".into(),
        kv_layout: layout(DECODER_LAYERS),
        windows: windows(),
        transfer: decoder.transfer(),
    };
    let contract = PipelineContract {
        digest: vec![7; 32],
        model: "pipeline/test".into(),
        leaves: vec![0, 1],
        layers: vec![vec![vec![0, 1]; 2], vec![vec![2]; 2]],
        slots: tight_slots(&[vec![vec![0, 1]; 2], vec![vec![2]; 2]]),
        draft_leaf: None,
        row_leaves: Vec::new(),
    };
    let refused = PipelineImportConnector::new(setup.clone(), setup, transport, contract);
    assert!(refused.is_err_and(|e| e.contains("missing")));
}

/// The hand-off digest a decoder advertises covers its groups in the
/// pipeline's leaf order, so a decoder in another order pairs with the
/// pipeline only once its groups are mapped to the leaves.
#[test]
fn a_reordered_decoder_advertises_the_pipelines_digest_once_mapped() {
    let fabric = LoopbackFabric::new();
    let decoder = Arena::new(DECODER_LAYERS);
    let contract = PipelineContract {
        digest: vec![7; 32],
        model: "pipeline/test".into(),
        leaves: vec![0, 1],
        layers: vec![vec![vec![0, 1]; 2], vec![vec![2, 3]; 2]],
        slots: tight_slots(&[vec![vec![0, 1]; 2], vec![vec![2, 3]; 2]]),
        draft_leaf: None,
        row_leaves: Vec::new(),
    };
    let digest = |windows: Vec<Option<usize>>, leaf_groups: Vec<usize>| {
        // SAFETY: nothing is read.
        let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
        let setup = ConnectorSetup {
            role: DisaggRole::Import,
            config: DisaggConfig::default(),
            model_id: "test/decoder".into(),
            kv_layout: layout(DECODER_LAYERS),
            windows,
            transfer: decoder.transfer(),
        };
        PipelineImportConnector::with_leaf_groups(
            setup.clone(),
            setup,
            transport,
            contract.clone(),
            Arc::new(FixedClock(Instant::now())),
            leaf_groups,
        )
        .expect("the decoder covers the pipeline's layers")
        .capabilities()
        .compat_digest
    };
    let pipeline = digest(windows(), vec![0, 1]);
    let reordered = vec![None, Some(WINDOW)];
    assert_ne!(digest(reordered.clone(), vec![0, 1]), pipeline);
    assert_eq!(digest(reordered, vec![1, 0]), pipeline);
}

#[test]
fn leaves_take_the_next_decoder_group_of_their_kind() {
    use engine_disagg::pipeline::leaf_groups;
    // M3.1 NVFP4: MSA and index-K values, then their scales; an artifact
    // decoder puts each cache's scales after its values, then its drafter.
    let (f, t) = (false, true);
    assert_eq!(
        leaf_groups(&[f, f, t, t], &[f, t, f, t, f]),
        Ok(vec![0, 2, 1, 3])
    );
    // GLM NVFP4: the indexer's own scales are a values-kind leaf.
    assert_eq!(
        leaf_groups(&[f, f, f, t], &[f, t, f, f]),
        Ok(vec![0, 2, 3, 1])
    );
    // A registry decoder is already in leaf order.
    assert_eq!(
        leaf_groups(&[f, f, t, t], &[f, f, t, t]),
        Ok(vec![0, 1, 2, 3])
    );
    assert!(leaf_groups(&[f, f, t, t], &[f, f, f, t]).is_err());
    assert!(leaf_groups(&[f, f, t], &[f, t]).is_err());
}

/// An image of four placeholder tokens from position 2, keyed `key`.
fn image(key: i64) -> RequestImage {
    RequestImage {
        content_key: key,
        image_token_indices: smallvec::smallvec![2, 3, 4, 5],
        num_tokens: 4,
        source: EmbeddingSource::HostBytes(Arc::from(vec![0u8; 4].into_boxed_slice())),
        grid: MediaGrid::Unknown,
        positions: None,
    }
}

/// Every stage's KV depends on the images the first stage merged, so a
/// decoder imports a pipeline's handle only for the request's own images,
/// and a handle joins only fragments that bind the same ones.
#[test]
fn a_pipeline_handle_binds_the_requests_images() {
    let clock = Arc::new(FixedClock(Instant::now()));
    let fabric = LoopbackFabric::new();
    let contract = PipelineContract {
        digest: vec![7; 32],
        model: "pipeline/test".into(),
        leaves: vec![0, 1],
        layers: vec![vec![vec![0, 1]; 2], vec![vec![2, 3]; 2]],
        slots: tight_slots(&[vec![vec![0, 1]; 2], vec![vec![2, 3]; 2]]),
        draft_leaf: None,
        row_leaves: Vec::new(),
    };
    let tokens: Vec<i64> = (0..N as i64).map(|t| 100 + t).collect();
    let arenas: Vec<Arena> = (0..2).map(|_| Arena::new(STAGE_LAYERS)).collect();
    let fragment = |stage: usize, images: &[RequestImage]| {
        // SAFETY: the arenas outlive the exporters, and nothing is read.
        let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
        let exporter = DisaggConnector::with_clock(
            ConnectorSetup {
                role: DisaggRole::Export,
                config: DisaggConfig {
                    role: Some(DisaggRole::Export),
                    ..DisaggConfig::default()
                },
                model_id: contract.model.clone(),
                kv_layout: layout(STAGE_LAYERS),
                windows: windows(),
                transfer: arenas[stage].transfer(),
            },
            transport,
            clock.clone(),
        )
        .with_pipeline_stage(contract.digest.clone(), stage as u32);
        let snapshot = ExportSnapshot {
            num_tokens: N,
            replica: 0,
            groups: (0..2)
                .map(|g| {
                    let pages: Vec<usize> =
                        (first_slot(g)..N.div_ceil(PAGE)).map(|s| 1 + s).collect();
                    GroupPages {
                        group_index: g,
                        first_slot: first_slot(g),
                        origins: vec![engine_kv::PageOrigin::default(); pages.len()],
                        pages,
                    }
                })
                .collect(),
        };
        exporter
            .export(RequestId(1), &snapshot, &tokens, None, images)
            .expect("the stage exports")
            .to_vec()
    };
    let red = [image(11)];
    let blue = [image(22)];
    let decoder = Arena::new(DECODER_LAYERS);
    // SAFETY: nothing is read.
    let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
    let setup = ConnectorSetup {
        role: DisaggRole::Import,
        config: DisaggConfig {
            role: Some(DisaggRole::Import),
            ..DisaggConfig::default()
        },
        model_id: "test/decoder".into(),
        kv_layout: layout(DECODER_LAYERS),
        windows: windows(),
        transfer: decoder.transfer(),
    };
    let importer = PipelineImportConnector::with_clock(
        setup.clone(),
        setup,
        transport,
        contract.clone(),
        clock.clone(),
    )
    .expect("the decoder covers the pipeline's layers");
    let compat = importer.capabilities().compat_digest;
    assert_eq!(
        PipelineKvHandle::join(
            &contract,
            compat.clone(),
            vec![fragment(0, &red), fragment(1, &blue)],
            &tokens,
        ),
        Err(KvTransferError::TokenMismatch),
        "fragments that bind different images do not join"
    );
    let handle = PipelineKvHandle::join(
        &contract,
        compat,
        vec![fragment(0, &red), fragment(1, &red)],
        &tokens,
    )
    .expect("the fragments join")
    .encode_to_bytes();
    let mut prompt = tokens.clone();
    prompt.push(1);
    for (id, images) in [(RequestId(8), &[][..]), (RequestId(9), &blue[..])] {
        assert_eq!(
            importer.plan_import(id, &handle, &prompt, images),
            Err(KvTransferError::TokenMismatch),
            "a request without the prefill's images is refused"
        );
    }
    assert_eq!(
        importer.plan_import(RequestId(10), &handle, &prompt, &red),
        Ok(N)
    );
}

/// While an exporter is cold, one import reads from it and the others wait
/// unposted: concurrent first contact outlasted the read deadline on a cold
/// decoder.
#[test]
fn imports_from_a_cold_exporter_wait_for_the_first_to_land() {
    let clock = Arc::new(FixedClock(Instant::now()));
    let fabric = LoopbackFabric::new();
    let contract = PipelineContract {
        digest: vec![7; 32],
        model: "pipeline/test".into(),
        leaves: vec![0, 1],
        layers: vec![vec![vec![0, 1]; 2], vec![vec![2, 3]; 2]],
        slots: tight_slots(&[vec![vec![0, 1]; 2], vec![vec![2, 3]; 2]]),
        draft_leaf: None,
        row_leaves: Vec::new(),
    };
    let tokens: Vec<i64> = (0..N as i64).map(|t| 100 + t).collect();
    let arenas: Vec<Arena> = (0..2).map(|_| Arena::new(STAGE_LAYERS)).collect();
    let exporters: Vec<DisaggConnector> = arenas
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
                    kv_layout: layout(STAGE_LAYERS),
                    windows: windows(),
                    transfer: arena.transfer(),
                },
                transport,
                clock.clone(),
            )
            .with_pipeline_stage(contract.digest.clone(), stage as u32)
        })
        .collect();
    let snapshot = |base: usize| ExportSnapshot {
        num_tokens: N,
        replica: 0,
        groups: (0..2)
            .map(|g| {
                let pages: Vec<usize> = (first_slot(g)..N.div_ceil(PAGE))
                    .map(|slot| 1 + (slot + base) % (PAGES - 1))
                    .collect();
                GroupPages {
                    group_index: g,
                    first_slot: first_slot(g),
                    origins: vec![engine_kv::PageOrigin::default(); pages.len()],
                    pages,
                }
            })
            .collect(),
    };
    let decoder = Arena::new(DECODER_LAYERS);
    // SAFETY: as above.
    let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
    transport.hold_reads(true);
    let setup = ConnectorSetup {
        role: DisaggRole::Import,
        config: DisaggConfig {
            role: Some(DisaggRole::Import),
            ..DisaggConfig::default()
        },
        model_id: "test/decoder".into(),
        kv_layout: layout(DECODER_LAYERS),
        windows: windows(),
        transfer: decoder.transfer(),
    };
    let importer = PipelineImportConnector::with_clock(
        setup.clone(),
        setup,
        transport.clone(),
        contract.clone(),
        clock,
    )
    .unwrap();
    let mut prompt = tokens.clone();
    prompt.push(1);
    let ids = [RequestId(21), RequestId(22)];
    for (k, &id) in ids.iter().enumerate() {
        let fragments = exporters
            .iter()
            .map(|e| {
                let source = RequestId(1 + k as u64);
                let h = e
                    .export(source, &snapshot(k * 2), &tokens, None, &[])
                    .unwrap();
                assert!(e.on_release(source));
                h.to_vec()
            })
            .collect();
        let handle = PipelineKvHandle::join(
            &contract,
            importer.capabilities().compat_digest,
            fragments,
            &tokens,
        )
        .unwrap();
        assert_eq!(
            importer.plan_import(id, &handle.encode_to_bytes(), &prompt, &[]),
            Ok(N)
        );
    }
    let targets = |k: usize| ImportTargets {
        num_tokens: N,
        replica: 0,
        groups: (0..2)
            .map(|g| GroupPages {
                group_index: g,
                first_slot: first_slot(g),
                pages: (first_slot(g)..N.div_ceil(PAGE))
                    .map(|slot| 1 + (slot + 3 * k) % (PAGES - 1))
                    .collect(),
                origins: Vec::new(),
            })
            .collect(),
    };
    for (k, &id) in ids.iter().enumerate() {
        importer.start_import(id, &targets(k)).unwrap();
    }
    assert_eq!(
        transport.tracked_reads(),
        2,
        "only the first import reads, one per stage"
    );
    let mut landed = Vec::new();
    for _ in 0..100 {
        transport.complete_reads();
        for e in &exporters {
            let _ = e.poll();
        }
        for (id, outcome) in importer.poll().imports {
            assert!(matches!(outcome, ImportOutcome::Landed), "{outcome:?}");
            landed.push(id);
        }
        if landed.len() == 2 {
            break;
        }
    }
    assert_eq!(
        landed,
        ids.to_vec(),
        "the held import starts once the first landed"
    );
}

/// A clock a test moves forward.
struct StepClock {
    start: Instant,
    offset: Mutex<Duration>,
}

impl StepClock {
    fn advance(&self, by: Duration) {
        *self.offset.lock().unwrap() += by;
    }
}

impl Clock for StepClock {
    fn now(&self) -> Instant {
        self.start + *self.offset.lock().unwrap()
    }

    fn unix_ms(&self) -> u64 {
        1_000_000 + self.offset.lock().unwrap().as_millis() as u64
    }
}

struct ProbeLease;

impl KvLeaseHandle for ProbeLease {}

/// A lease, and whether its last clone has dropped (its pages are back in the
/// pool).
fn probe_lease() -> (KvLease, impl Fn() -> bool) {
    let handle: Arc<dyn KvLeaseHandle> = Arc::new(ProbeLease);
    let weak = Arc::downgrade(&handle);
    (KvLease::new(handle), move || weak.upgrade().is_none())
}

/// A two-stage import whose reads the decoder's transport holds pending.
struct HeldImport {
    clock: Arc<StepClock>,
    transport: Arc<LoopbackTransport>,
    /// Each stage exporter's transport, kept to read its notifications.
    exporters: Vec<Arc<LoopbackTransport>>,
    importer: PipelineImportConnector,
    id: RequestId,
    /// The pipeline hand-off and the prompt it was planned with.
    handle: Vec<u8>,
    prompt: Vec<i64>,
    /// The memory the held reads copy between: bind both for the whole test.
    _arenas: Vec<Arena>,
    _decoder: Arena,
}

fn start_held_import() -> HeldImport {
    let clock = Arc::new(StepClock {
        start: Instant::now(),
        offset: Mutex::new(Duration::ZERO),
    });
    let fabric = LoopbackFabric::new();
    let contract = PipelineContract {
        digest: vec![7; 32],
        model: "pipeline/test".into(),
        leaves: vec![0, 1],
        layers: vec![vec![vec![0, 1]; 2], vec![vec![2, 3]; 2]],
        slots: tight_slots(&[vec![vec![0, 1]; 2], vec![vec![2, 3]; 2]]),
        draft_leaf: None,
        row_leaves: Vec::new(),
    };
    let tokens: Vec<i64> = (0..N as i64).map(|t| 100 + t).collect();
    let pages =
        |g: usize| -> Vec<usize> { (first_slot(g)..N.div_ceil(PAGE)).map(|s| 1 + s).collect() };
    let snapshot = ExportSnapshot {
        num_tokens: N,
        replica: 0,
        groups: (0..2)
            .map(|g| GroupPages {
                group_index: g,
                first_slot: first_slot(g),
                origins: vec![engine_kv::PageOrigin::default(); pages(g).len()],
                pages: pages(g),
            })
            .collect(),
    };
    let arenas: Vec<Arena> = (0..2).map(|_| Arena::new(STAGE_LAYERS)).collect();
    let mut exporters = Vec::new();
    let fragments: Vec<Vec<u8>> = arenas
        .iter()
        .enumerate()
        .map(|(stage, arena)| {
            // SAFETY: the arenas outlive every read, and nothing else touches them.
            let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
            exporters.push(transport.clone());
            DisaggConnector::with_clock(
                ConnectorSetup {
                    role: DisaggRole::Export,
                    config: DisaggConfig {
                        role: Some(DisaggRole::Export),
                        ..DisaggConfig::default()
                    },
                    model_id: contract.model.clone(),
                    kv_layout: layout(STAGE_LAYERS),
                    windows: windows(),
                    transfer: arena.transfer(),
                },
                transport,
                clock.clone(),
            )
            .with_pipeline_stage(contract.digest.clone(), stage as u32)
            .export(RequestId(1), &snapshot, &tokens, None, &[])
            .unwrap()
            .to_vec()
        })
        .collect();
    let decoder = Arena::new(DECODER_LAYERS);
    // SAFETY: as above.
    let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
    transport.hold_reads(true);
    let setup = ConnectorSetup {
        role: DisaggRole::Import,
        config: DisaggConfig {
            role: Some(DisaggRole::Import),
            ..DisaggConfig::default()
        },
        model_id: "test/decoder".into(),
        kv_layout: layout(DECODER_LAYERS),
        windows: windows(),
        transfer: decoder.transfer(),
    };
    let importer = PipelineImportConnector::with_clock(
        setup.clone(),
        setup,
        transport.clone(),
        contract.clone(),
        clock.clone(),
    )
    .unwrap();
    let handle = PipelineKvHandle::join(
        &contract,
        importer.capabilities().compat_digest,
        fragments,
        &tokens,
    )
    .unwrap();
    let mut prompt = tokens.clone();
    prompt.push(1);
    let id = RequestId(9);
    let handle = handle.encode_to_bytes();
    assert_eq!(importer.plan_import(id, &handle, &prompt, &[]), Ok(N));
    let targets = ImportTargets {
        num_tokens: N,
        replica: 0,
        groups: (0..2)
            .map(|g| GroupPages {
                group_index: g,
                first_slot: first_slot(g),
                pages: pages(g),
                origins: Vec::new(),
            })
            .collect(),
    };
    importer.start_import(id, &targets).unwrap();
    HeldImport {
        clock,
        transport,
        exporters,
        importer,
        id,
        handle,
        prompt,
        _arenas: arenas,
        _decoder: decoder,
    }
}

/// A failed import's local prefill reuses its request id. Its release frees
/// only its own pages: the landing pages a timed-out stage read may still
/// write stay out of the pool until that read settles.
#[test]
fn a_fallbacks_release_keeps_the_pages_a_stuck_stage_read_may_write() {
    let HeldImport {
        clock,
        transport,
        exporters: _exporters,
        importer,
        id,
        _arenas,
        _decoder,
        handle: _handle,
        prompt: _prompt,
    } = start_held_import();

    clock.advance(Duration::from_secs(11));
    let exports = LeafExports::new(Vec::new(), Vec::new(), Vec::new(), PAGE);
    let poll = importer.poll();
    assert!(
        matches!(
            poll.imports.as_slice(),
            [(i, ImportOutcome::Failed(KvTransferError::TimedOut))] if *i == id
        ),
        "{:?}",
        poll.imports
    );
    exports.settle(&poll);
    let (landing, landing_freed) = probe_lease();
    assert!(
        exports.on_release_lease(&importer, id, landing),
        "the timed-out reads hold the landing pages"
    );
    let (local, local_freed) = probe_lease();
    assert!(
        !exports.on_release_lease(&importer, id, local),
        "the local prefill's own pages are not held"
    );
    assert!(local_freed());

    exports.settle(&importer.poll());
    assert!(
        !landing_freed(),
        "the landing pages stay out of the pool while a read may still write them"
    );

    transport.complete_reads();
    exports.settle(&importer.poll());
    assert!(
        landing_freed(),
        "the settled reads return the landing pages"
    );
}

/// A stage read pending past quarantine leaks its import, but the stage keeps
/// its transfer and peer until the read settles, then tells its exporter to
/// drop the lease.
#[test]
fn a_leaked_stage_read_is_dropped_and_forgotten_once_it_settles() {
    let HeldImport {
        clock,
        transport,
        exporters,
        importer,
        id,
        _arenas,
        _decoder,
        handle: _handle,
        prompt: _prompt,
    } = start_held_import();
    let drops = |exporter: &LoopbackTransport| {
        exporter
            .take_notifications()
            .iter()
            .filter(|m| String::from_utf8_lossy(m).contains(" drop "))
            .count()
    };

    clock.advance(Duration::from_secs(11));
    let poll = importer.poll();
    assert!(
        matches!(
            poll.imports.as_slice(),
            [(i, ImportOutcome::Failed(KvTransferError::TimedOut))] if *i == id
        ),
        "{:?}",
        poll.imports
    );
    assert!(
        importer.on_release(id),
        "the timed-out reads hold the pages"
    );

    clock.advance(Duration::from_secs(61));
    let poll = importer.poll();
    assert_eq!(poll.leaked, vec![id]);
    assert!(poll.released.is_empty());
    assert_eq!(transport.tracked_reads(), 2);
    assert_eq!(transport.attached_peers(), 2);
    assert!(exporters.iter().all(|e| drops(e) == 0));

    transport.complete_reads();
    let poll = importer.poll();
    assert!(poll.leaked.is_empty() && poll.released.is_empty());
    assert_eq!(
        transport.tracked_reads(),
        0,
        "the settled reads are forgotten"
    );
    assert_eq!(transport.attached_peers(), 0, "the exporters are detached");
    assert!(
        exporters.iter().all(|e| drops(e) == 1),
        "each exporter is told to drop its lease"
    );
    assert!(!importer.pending());
}

/// A leaked import's hand-off stays consumed while any stage read may still
/// write, even past its lease, and leaves the replay ledger once the last one
/// settles: a replay then fails on its expired lease instead.
#[test]
fn a_leaked_imports_handoff_ages_out_once_its_last_stage_read_settles() {
    let HeldImport {
        clock,
        transport,
        importer,
        id,
        handle,
        prompt,
        exporters: _exporters,
        _arenas,
        _decoder,
    } = start_held_import();
    let consumed = |replay| {
        matches!(
            importer.plan_import(RequestId(replay), &handle, &prompt, &[]),
            Err(KvTransferError::InvalidHandle(why)) if why.contains("already consumed")
        )
    };

    clock.advance(Duration::from_secs(11));
    importer.poll();
    assert!(importer.on_release(id));
    clock.advance(Duration::from_secs(61));
    assert_eq!(importer.poll().leaked, vec![id]);
    assert!(consumed(10), "past its 30 s lease, a stuck read keeps it");

    transport.complete_oldest_read();
    importer.poll();
    assert!(consumed(11), "the other stage's read may still write");

    transport.complete_reads();
    importer.poll();
    assert_eq!(
        importer.plan_import(RequestId(12), &handle, &prompt, &[]),
        Err(KvTransferError::LeaseExpired)
    );
}

/// A leaked stage read is not pending once its import is reported, but the
/// connector stays settling until the read settles, so the shutdown drain
/// waits for it.
#[test]
fn a_leaked_stage_read_settles_after_it_stops_pending() {
    let HeldImport {
        clock,
        transport,
        exporters: _exporters,
        importer,
        id,
        _arenas,
        _decoder,
        handle: _handle,
        prompt: _prompt,
    } = start_held_import();

    clock.advance(Duration::from_secs(11));
    let _ = importer.poll();
    assert!(importer.on_release(id));
    assert!(importer.pending(), "quarantined");
    assert!(!importer.settling());

    clock.advance(Duration::from_secs(61));
    assert_eq!(importer.poll().leaked, vec![id]);
    assert!(!importer.pending(), "the leaked import is gone");
    assert!(importer.settling(), "its stage reads may still write");

    transport.complete_reads();
    let _ = importer.poll();
    assert!(!importer.pending());
    assert!(!importer.settling());
}
