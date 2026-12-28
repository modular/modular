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
    Dtype, RequestId,
    disagg::{DisaggConfig, DisaggRole, ImportOutcome, KvTransferError},
    request::{EmbeddingSource, MediaGrid, RequestImage},
};
use engine_disagg::{
    Clock, ConnectorSetup, DisaggConnector, DkvShare, GroupTransferLayout, KvHandle,
    LoopbackFabric, LoopbackTransport, ShareGroup, TransferLayout,
    handle::DeviceAgent,
    pipeline::{DecoderRanks, PipelineContract, PipelineImportConnector, PipelineKvHandle},
    transport::{KvTransport, PeerId, PeerSpec, ReadPart, TransferId, TransferState},
};
use engine_kv::{
    ExportSnapshot, GroupPages, ImportTargets, KVGroupLayout, KVLayout, KvTransferConnector,
};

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
/// The model the decoder serves, which the pipeline's hand-offs name.
const MODEL: &str = "test/decoder";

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
/// pages keep their bytes, and every stage's export settles. The decoder
/// tells a share listener each stage's slices from the hand-off's split.
/// `read_from` 0 is a whole hand-off; 3 reads the last, partial page alone.
#[test]
fn every_stage_lands_its_layers_in_the_decoders_pages() {
    for read_from in [0, 2, 3] {
        land_from(read_from, 0);
    }
}

/// A padded decoder (leaves that declare a `stride_alignment`) scatters each stage's
/// layers at its own stride, not at the data's, and leaves the pad untouched.
#[test]
fn a_padded_decoder_lands_every_stages_layers_at_its_stride() {
    for read_from in [0, 3] {
        land_from(read_from, 3 * LAYER_BYTES);
    }
}

/// Each stage's dKV share. Stage 1's names no tenant, so no reader could
/// attach to it, and its export leaves it off.
fn stage_share(stage: usize) -> DkvShare {
    DkvShare {
        endpoint: format!("ipc:///run/dkv-{stage}.sock"),
        tenant_id: if stage == 0 {
            "prefill".into()
        } else {
            String::new()
        },
        kv_config_hash: 0x100 + stage as u64,
        groups: vec![
            ShareGroup {
                id: 1,
                block_bytes: 4096,
                recency: 2,
            },
            ShareGroup {
                id: 2,
                block_bytes: 4096,
                recency: 1,
            },
        ],
    }
}

/// `decoder_pad` bytes of pad follow each of the decoder's pages' data.
fn land_from(read_from: usize, decoder_pad: usize) {
    const FILL: u8 = 0xEE;
    let clock = Arc::new(FixedClock(Instant::now()));
    let fabric = LoopbackFabric::new();
    let contract = two_stage_contract();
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
        .with_pipeline_stage(contract.digest.clone(), stage as u32)
        .with_dkv_share(Some(stage_share(stage)));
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
        model_id: MODEL.into(),
        kv_layout: layout(DECODER_LAYERS),
        windows: windows(),
        transfer: decoder.transfer(),
    };
    let importer = PipelineImportConnector::new(
        setup.clone(),
        setup,
        transport.clone(),
        clock,
        DecoderRanks::Tp1,
        0,
    )
    .expect("the decoder's pipeline import");
    assert!(importer.reads_suffix(), "stages read a suffix");
    let heard = Arc::new(std::sync::Mutex::new(Vec::new()));
    let listener = Arc::clone(&heard);
    importer.on_stage_shares(Arc::new(move |set| {
        listener.lock().unwrap().push(set.clone());
    }));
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
    // Refused on its images instead, past the fragments' own checks.
    assert_eq!(
        importer.plan_import(
            RequestId(7),
            &handle.encode_to_bytes(),
            &prompt,
            &[image(1)]
        ),
        Err(KvTransferError::TokenMismatch)
    );
    assert!(
        heard.lock().unwrap().is_empty(),
        "a refused hand-off names none"
    );
    // The export leg: stage 1's share names no tenant, so its exporter
    // leaves it off the fragment.
    let named = |(_, bytes): &(DisaggConnector, Vec<u8>)| {
        KvHandle::decode_checked(bytes).unwrap().dkv_share
    };
    assert_eq!(named(&fragments[0]), Some(stage_share(0)));
    assert_eq!(
        named(&fragments[1]),
        None,
        "an exporter drops an unattachable share"
    );
    let id = RequestId(9);
    assert_eq!(
        importer.plan_import(id, &handle.encode_to_bytes(), &prompt, &[]),
        Ok(N)
    );
    // Stage 0 names its share; stage 1's exporter named none. The listener
    // hears the new set once.
    let heard = heard.lock().unwrap().clone();
    assert_eq!(
        (heard.iter())
            .map(|set| set.shares.clone())
            .collect::<Vec<_>>(),
        vec![vec![Some(stage_share(0)), None]],
        "the decoder learns each stage's dKV share from the hand-off"
    );
    // With it, where each stage's part lands in the decoder's pages, from the
    // hand-off's split.
    // Stage 0 holds the decoder's first two layers of each leaf, stage 1 the
    // last two.
    let placed: Vec<Vec<Vec<usize>>> = (heard[0].slices.iter())
        .map(|stage| stage.iter().map(|slice| slice.layers.clone()).collect())
        .collect();
    assert_eq!(placed, vec![vec![vec![0, 1]; 2], vec![vec![2, 3]; 2]]);
    // A listener installed after a hand-off hears the set it named at once.
    let late = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = Arc::clone(&late);
    importer.on_stage_shares(Arc::new(move |set| {
        sink.lock().unwrap().push(set.shares.clone());
    }));
    assert_eq!(
        *late.lock().unwrap(),
        vec![vec![Some(stage_share(0)), None]],
        "a late listener hears the current set"
    );
    // The decoder lands into pages of its own, past the slots it reuses.
    let first = |g: usize| first_slot(g).max(read_from);
    let slot_page = |slot: usize| PAGES - 1 - slot;
    let targets: Vec<Vec<usize>> = (0..2)
        .map(|g| (first(g)..N.div_ceil(PAGE)).map(slot_page).collect())
        .collect();
    importer
        .start_import(
            id,
            &ImportTargets {
                num_tokens: N,
                replica: 0,
                groups: (0..2)
                    .map(|g| GroupPages {
                        group_index: g,
                        first_slot: first(g),
                        pages: targets[g].clone(),
                        origins: Vec::new(),
                    })
                    .collect(),
            },
        )
        .expect("the import starts");
    for g in 0..2 {
        assert_eq!(
            importer.first_written_slot(id, g),
            Some(first_slot(g)),
            "group {g}"
        );
    }
    let mut origins: Vec<(usize, usize)> = importer
        .import_origins(id)
        .iter()
        .map(|group| (group.group_index, group.first_slot))
        .collect();
    origins.sort_unstable();
    let want: Vec<(usize, usize)> = (0..2).map(|g| (g, first_slot(g))).collect();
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
    for g in 0..2 {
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
                        decoder.slice(g, slot_page(slot), plane, layer, DECODER_LAYERS),
                        vec![want(plane, layer); LAYER_BYTES],
                        "read_from {read_from} group {g} slot {slot} plane {plane} layer {layer}"
                    );
                }
            }
            assert_eq!(
                decoder.pad(g, slot_page(slot)),
                vec![FILL; decoder_pad],
                "read_from {read_from} group {g} slot {slot}"
            );
        }
    }

    // The import leg, on later hand-offs whose fragments name other shares
    // (each under a fresh lease, so none replays the first).
    let renamed = |lease: u64, shares: [Option<DkvShare>; 2]| {
        let named = fragments
            .iter()
            .zip(shares)
            .map(|((_, bytes), share)| {
                let mut fragment = KvHandle::decode_checked(bytes).unwrap();
                fragment.lease_id += lease;
                fragment.dkv_share = share;
                fragment.encode_to_bytes()
            })
            .collect();
        PipelineKvHandle::join(
            &contract,
            importer.capabilities().compat_digest,
            named,
            &tokens,
        )
        .expect("the renamed fragments join")
        .encode_to_bytes()
    };
    let restarted = |stage: usize| DkvShare {
        tenant_id: "prefill".into(),
        kv_config_hash: 0x200 + stage as u64,
        ..stage_share(stage)
    };
    for (lease, shares, want) in [
        // A share the exporter should have left off counts as absent here
        // too, and the set the stages restarted onto replaces the first once
        // the first has gone unnamed long enough.
        (
            100,
            [Some(stage_share(1)), Some(restarted(1))],
            vec![None, Some(restarted(1))],
        ),
        // An older engine's fragment names none beside one that does.
        (
            200,
            [Some(restarted(0)), None],
            vec![Some(restarted(0)), None],
        ),
    ] {
        let before = late.lock().unwrap().len();
        // A decoder moves to another set only once the one it reads has gone
        // unnamed for 16 hand-offs, so pipelines handing off in turn never
        // churn its readers.
        for handoff in 0..16 {
            let id = RequestId(10 + lease + handoff);
            assert_eq!(
                importer.plan_import(id, &renamed(lease + handoff, shares.clone()), &prompt, &[]),
                Ok(N)
            );
            importer.abort_import(id);
        }
        let heard = late.lock().unwrap().clone();
        assert_eq!(heard.len(), before + 1, "lease {lease}: told once");
        assert_eq!(heard.last().cloned(), Some(want), "lease {lease}");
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
    let contract = PipelineContract::from_stage_leaves(
        MODEL.into(),
        &[vec![STAGE_LAYERS; 2], vec![STAGE_LAYERS; 2]],
        None,
        1,
    )
    .expect("two stages of two leaves, the last a row");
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
        model_id: MODEL.into(),
        kv_layout: layout(DECODER_LAYERS),
        windows,
        transfer: decoder.transfer(),
    };
    let importer =
        PipelineImportConnector::new(setup.clone(), setup, transport, clock, DecoderRanks::Tp1, 1)
            .expect("the decoder's pipeline import");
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
    let contract = two_stage_contract();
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
        model_id: MODEL.into(),
        kv_layout: layout(DECODER_LAYERS),
        windows: windows(),
        transfer: decoder.transfer(),
    };
    let importer = PipelineImportConnector::new(
        setup.clone(),
        setup,
        transport,
        clock.clone(),
        DecoderRanks::Tp1,
        0,
    )
    .expect("the decoder's pipeline import");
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
    let contract = two_stage_contract();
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
        model_id: MODEL.into(),
        kv_layout: layout(DECODER_LAYERS),
        windows: windows(),
        transfer: decoder.transfer(),
    };
    let importer = PipelineImportConnector::new(
        setup.clone(),
        setup,
        transport.clone(),
        clock,
        DecoderRanks::Tp1,
        0,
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
    let contract = two_stage_contract();
    let tokens: Vec<i64> = (0..N as i64).map(|t| 100 + t).collect();
    let arenas: Vec<Arena> = (0..2).map(|_| Arena::new(STAGE_LAYERS)).collect();
    let (exporters, fragments) = stage_fragments(
        &fabric,
        &(clock.clone() as Arc<dyn Clock>),
        &contract,
        &arenas,
        &tokens,
        [None, None],
    );
    let decoder = Arena::new(DECODER_LAYERS);
    // SAFETY: the arenas outlive every read, and nothing else touches them.
    let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
    transport.hold_reads(true);
    let importer = two_stage_importer(&decoder, transport.clone(), clock.clone() as Arc<dyn Clock>);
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
                pages: stage_pages(g),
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

/// A failed import's local prefill reuses its request id. Only the first
/// release is held: the landing pages a timed-out stage read may still write
/// stay out of the pool until that read settles.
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
        "the timed-out reads hold the landing pages"
    );
    assert!(
        !importer.on_release(id),
        "the local prefill's own pages are not held"
    );
    let poll = importer.poll();
    assert!(
        !poll.released.contains(&id) && !poll.leaked.contains(&id),
        "the landing pages stay out of the pool while a read may still write them"
    );

    transport.complete_reads();
    assert!(
        importer.poll().released.contains(&id),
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

/// Two stages, each holding two layers of both leaves.
fn two_stage_contract() -> PipelineContract {
    PipelineContract::from_stage_leaves(
        MODEL.into(),
        &[vec![STAGE_LAYERS; 2], vec![STAGE_LAYERS; 2]],
        None,
        0,
    )
    .expect("two stages of two leaves")
}

#[test]
fn pipeline_join_rejects_an_oversized_envelope_before_decoding_fragments() {
    let stages = vec![vec![0; engine_disagg::handle::MAX_HANDLE_BYTES], Vec::new()];
    assert_eq!(
        PipelineKvHandle::join(&two_stage_contract(), Vec::new(), stages, &[]),
        Err(KvTransferError::NoCapacity)
    );
}

/// The pages a stage of [`two_stage_contract`] exports leaf `g` from.
fn stage_pages(g: usize) -> Vec<usize> {
    (first_slot(g)..N.div_ceil(PAGE)).map(|s| 1 + s).collect()
}

/// Each stage's fragment of a hand-off of `tokens`, stage `i` naming
/// `shares[i]`, with each exporter's transport.
fn stage_fragments(
    fabric: &Arc<LoopbackFabric>,
    clock: &Arc<dyn Clock>,
    contract: &PipelineContract,
    arenas: &[Arena],
    tokens: &[i64],
    shares: [Option<DkvShare>; 2],
) -> (Vec<Arc<LoopbackTransport>>, Vec<Vec<u8>>) {
    let snapshot = ExportSnapshot {
        num_tokens: N,
        replica: 0,
        groups: (0..2)
            .map(|g| GroupPages {
                group_index: g,
                first_slot: first_slot(g),
                origins: vec![engine_kv::PageOrigin::default(); stage_pages(g).len()],
                pages: stage_pages(g),
            })
            .collect(),
    };
    (arenas.iter().zip(shares))
        .enumerate()
        .map(|(stage, (arena, share))| {
            // SAFETY: the arenas outlive every read, and nothing else touches them.
            let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
            let fragment = DisaggConnector::with_clock(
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
                transport.clone(),
                clock.clone(),
            )
            .with_pipeline_stage(contract.digest.clone(), stage as u32)
            .with_dkv_share(share)
            .export(RequestId(1), &snapshot, tokens, None, &[])
            .unwrap()
            .to_vec();
            (transport, fragment)
        })
        .unzip()
}

/// A complete decoder importing [`two_stage_contract`]'s hand-offs into
/// `decoder`.
fn two_stage_importer(
    decoder: &Arena,
    transport: Arc<LoopbackTransport>,
    clock: Arc<dyn Clock>,
) -> PipelineImportConnector {
    let setup = ConnectorSetup {
        role: DisaggRole::Import,
        config: DisaggConfig {
            role: Some(DisaggRole::Import),
            ..DisaggConfig::default()
        },
        model_id: MODEL.into(),
        kv_layout: layout(DECODER_LAYERS),
        windows: windows(),
        transfer: decoder.transfer(),
    };
    PipelineImportConnector::new(setup.clone(), setup, transport, clock, DecoderRanks::Tp1, 0)
        .unwrap()
}

/// A hand-off whose split does not cover each of the decoder's groups'
/// layers is refused before the decoder reads any stage.
#[test]
fn a_split_missing_a_decoder_layer_is_refused() {
    let clock: Arc<dyn Clock> = Arc::new(FixedClock(Instant::now()));
    let fabric = LoopbackFabric::new();
    let contract = two_stage_contract();
    let decoder = Arena::new(DECODER_LAYERS);
    // SAFETY: nothing is read.
    let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
    let importer = two_stage_importer(&decoder, transport, clock.clone());
    let arenas: Vec<Arena> = (0..2).map(|_| Arena::new(STAGE_LAYERS)).collect();
    let tokens: Vec<i64> = (0..N as i64).map(|t| 100 + t).collect();
    let (_, fragments) =
        stage_fragments(&fabric, &clock, &contract, &arenas, &tokens, [None, None]);
    let mut handle = PipelineKvHandle::join(
        &contract,
        importer.capabilities().compat_digest,
        fragments,
        &tokens,
    )
    .expect("the fragments join");
    // The last stage claims one layer fewer of the first leaf.
    handle.split[1].leaf_layers[0] -= 1;
    let mut prompt = tokens;
    prompt.push(1);
    assert_eq!(
        importer.plan_import(RequestId(9), &handle.encode_to_bytes(), &prompt, &[]),
        Err(KvTransferError::LayoutMismatch)
    );
}

/// `on_stage_shares` holds the shares lock across installing the listener
/// and replaying the current set, and a hand-off tells its set under the same
/// lock. So a set a hand-off notes during the replay is told after it, and
/// the listener hears each set once, in the order the book told them.
#[test]
fn a_set_told_during_a_listeners_replay_is_heard_after_it() {
    let clock: Arc<dyn Clock> = Arc::new(FixedClock(Instant::now()));
    let fabric = LoopbackFabric::new();
    let contract = two_stage_contract();
    let decoder = Arena::new(DECODER_LAYERS);
    // SAFETY: the arenas outlive every read, and nothing else touches them.
    let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
    let importer = two_stage_importer(&decoder, transport, clock.clone());
    let arenas: Vec<Arena> = (0..2).map(|_| Arena::new(STAGE_LAYERS)).collect();
    let share = |stage: usize, tenant: &str| DkvShare {
        tenant_id: tenant.into(),
        ..stage_share(stage)
    };
    let plan = |id: u64, first: i64, shares: [Option<DkvShare>; 2]| {
        let tokens: Vec<i64> = (0..N as i64).map(|t| first + t).collect();
        let (_, fragments) = stage_fragments(&fabric, &clock, &contract, &arenas, &tokens, shares);
        let handle = PipelineKvHandle::join(
            &contract,
            importer.capabilities().compat_digest,
            fragments,
            &tokens,
        )
        .unwrap()
        .encode_to_bytes();
        let mut prompt = tokens;
        prompt.push(1);
        assert_eq!(
            importer.plan_import(RequestId(id), &handle, &prompt, &[]),
            Ok(N)
        );
    };
    // Set A names no share for stage 1, which holds layers, so the next
    // readable set replaces it at once.
    let a = vec![Some(share(0, "a")), None];
    let b = vec![Some(share(0, "b")), Some(share(1, "b"))];
    plan(1, 100, [a[0].clone(), None]);

    let heard = Arc::new(Mutex::new(Vec::new()));
    let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let gate = Mutex::new(Some((entered_tx, release_rx)));
    let sink = Arc::clone(&heard);
    let told_during_replay = std::thread::scope(|scope| {
        let replay = scope.spawn(|| {
            importer.on_stage_shares(Arc::new(move |set| {
                sink.lock().unwrap().push(set.shares.clone());
                // Only the replay blocks, inside the listener.
                let first = gate.lock().unwrap().take();
                if let Some((entered, release)) = first {
                    entered.send(()).unwrap();
                    release.recv().unwrap();
                }
            }));
        });
        entered_rx.recv().unwrap();
        let (planning_tx, planning_rx) = std::sync::mpsc::channel::<()>();
        let (told_tx, told_rx) = std::sync::mpsc::channel::<()>();
        let b_shares = b.clone();
        let plan = &plan;
        let tell = scope.spawn(move || {
            planning_tx.send(()).unwrap();
            plan(2, 200, [b_shares[0].clone(), b_shares[1].clone()]);
            told_tx.send(()).unwrap();
        });
        // Wait from the moment the hand-off starts, so the window measures a
        // hand-off held behind the replay, not one that has yet to run.
        planning_rx.recv().unwrap();
        let told = told_rx.recv_timeout(Duration::from_millis(500)).is_ok();
        // Released before any assert, so a failure cannot leave the replay
        // blocked and hang the scope.
        release_tx.send(()).unwrap();
        replay.join().unwrap();
        tell.join().unwrap();
        told
    });
    assert!(
        !told_during_replay,
        "a hand-off told its set during the replay"
    );
    assert_eq!(
        *heard.lock().unwrap(),
        vec![a, b],
        "the listener hears the replayed set, then the newer one, once each"
    );
}
