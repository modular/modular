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
//! A PP hand-off of a `DSpark` draft's window, byte for byte: two stages share a
//! full target group, the last also exports a window leaf only it holds (the
//! draft's), and a decoder that keeps every page of its draft group lands
//! only that window, zeroing the head below it.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]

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
    pipeline::{PipelineContract, PipelineImportConnector, PipelineKvHandle},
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
const TARGET_LAYERS: usize = 4;
const STAGE_TARGET_LAYERS: usize = 2;
const DRAFT_LAYERS: usize = 2;
const PAGES: usize = 8;
/// The exported prompt: the target group sends all four pages, the draft's
/// window its last three (a reader at 14 reads from token 7).
const N: usize = 14;
const DRAFT_BEGIN: usize = (N - (WINDOW - 1)) / PAGE;

struct FixedClock(Instant);

impl Clock for FixedClock {
    fn now(&self) -> Instant {
        self.0
    }

    fn unix_ms(&self) -> u64 {
        1_000_000
    }
}

fn group(group_index: usize, layers: usize) -> KVGroupLayout {
    KVGroupLayout {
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
    }
}

/// One engine's stand-in arena: each group's tensor back to back, a group of
/// `layers[g]` layers.
struct Arena {
    bytes: Mutex<Vec<u8>>,
    layers: Vec<usize>,
}

impl Arena {
    fn new(layers: &[usize]) -> Self {
        let total = layers
            .iter()
            .map(|l| (PAGES + 1) * ARITY * l * LAYER_BYTES)
            .sum();
        Self {
            bytes: Mutex::new(vec![0; total]),
            layers: layers.to_vec(),
        }
    }

    fn page_bytes(&self, group: usize) -> usize {
        ARITY * self.layers[group] * LAYER_BYTES
    }

    fn tensor_start(&self, group: usize) -> usize {
        (0..group).map(|g| (PAGES + 1) * self.page_bytes(g)).sum()
    }

    fn layout(&self) -> KVLayout {
        KVLayout {
            groups: self
                .layers
                .iter()
                .enumerate()
                .map(|(g, &l)| group(g, l))
                .collect(),
            n_devices: 1,
        }
    }

    fn transfer(&self) -> TransferLayout {
        let base = self.bytes.lock().unwrap().as_ptr() as usize;
        TransferLayout {
            groups: (0..self.layers.len())
                .map(|g| GroupTransferLayout {
                    page_bytes: self.page_bytes(g),
                    data_bytes: self.page_bytes(g),
                    tensor_bytes: (PAGES + 1) * self.page_bytes(g),
                    bases: vec![base + self.tensor_start(g)],
                })
                .collect(),
            arenas: Vec::new(),
        }
    }

    fn offset(&self, group: usize, page: usize, plane: usize, layer: usize) -> usize {
        self.tensor_start(group)
            + page * self.page_bytes(group)
            + (plane * self.layers[group] + layer) * LAYER_BYTES
    }

    fn slice(&self, group: usize, page: usize, plane: usize, layer: usize) -> Vec<u8> {
        let start = self.offset(group, page, plane, layer);
        self.bytes.lock().unwrap()[start..start + LAYER_BYTES].to_vec()
    }

    fn fill(&self, group: usize, page: usize, plane: usize, layer: usize, v: u8) {
        let start = self.offset(group, page, plane, layer);
        self.bytes.lock().unwrap()[start..start + LAYER_BYTES].fill(v);
    }
}

fn stamp(group: usize, slot: usize, plane: usize, layer: usize) -> u8 {
    (1 + group * 61 + slot * 13 + plane * 7 + layer * 3) as u8
}

#[test]
fn the_last_stage_lands_the_drafts_window_in_a_decoder_keeping_every_page() {
    round_trip([0, DRAFT_BEGIN], true).unwrap();
}

#[test]
fn the_last_stage_lands_nextn_in_the_decoders_draft_group() {
    round_trip([0, 0], false).unwrap();
}

/// After a prefix hit the exporter computed only the window's tail, so it
/// ships from its first computed page and the decoder zeroes everything below.
#[test]
fn a_draft_leaf_shipped_from_a_later_slot_lands_from_there() {
    round_trip([0, DRAFT_BEGIN + 1], true).unwrap();
}

/// Only the draft leaf may start late: a target leaf that does would land
/// with its head zeroed.
#[test]
fn a_target_leaf_shipped_from_a_later_slot_is_refused() {
    assert_eq!(
        round_trip([1, DRAFT_BEGIN], true),
        Err(KvTransferError::LayoutMismatch)
    );
}

/// Hands off a prompt whose stages export each group `g` from slot
/// `first_slots[g]`.
fn round_trip(first_slots: [usize; 2], dspark: bool) -> Result<(), KvTransferError> {
    let clock = Arc::new(FixedClock(Instant::now()));
    let fabric = LoopbackFabric::new();
    let draft_layers = if dspark { DRAFT_LAYERS } else { 1 };
    let mapping: Vec<usize> = (0..draft_layers).collect();
    let layers = vec![vec![vec![0, 1], vec![]], vec![vec![2, 3], mapping]];
    let contract = PipelineContract {
        digest: vec![7; 32],
        model: "pipeline/test".into(),
        leaves: vec![0, usize::from(dspark)],
        slots: tight_slots(&layers),
        layers,
        draft_leaf: dspark.then_some(1),
        row_leaves: Vec::new(),
    };
    assert_eq!(contract.stage_leaves(0), 1);
    assert_eq!(contract.stage_leaves(1), 2);
    let tokens: Vec<i64> = (0..N as i64).map(|t| 100 + t).collect();
    let stage_layers = [
        vec![STAGE_TARGET_LAYERS],
        vec![STAGE_TARGET_LAYERS, draft_layers],
    ];
    let stage_windows = [vec![None], vec![None, dspark.then_some(WINDOW)]];
    let mut arenas = Vec::new();
    let mut fragments = Vec::new();
    for stage in 0..2 {
        let arena = Arena::new(&stage_layers[stage]);
        let pages: Vec<Vec<usize>> = (0..stage_layers[stage].len())
            .map(|g| {
                (first_slots[g]..N.div_ceil(PAGE))
                    .map(|slot| 1 + (slot + stage * 3) % (PAGES - 1))
                    .collect()
            })
            .collect();
        for (g, group_pages) in pages.iter().enumerate() {
            for (i, &page) in group_pages.iter().enumerate() {
                let slot = first_slots[g] + i;
                for plane in 0..ARITY {
                    for local in 0..stage_layers[stage][g] {
                        let layer = if g == 0 {
                            stage * STAGE_TARGET_LAYERS + local
                        } else {
                            local
                        };
                        arena.fill(g, page, plane, local, stamp(g, slot, plane, layer));
                    }
                }
            }
        }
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
                kv_layout: arena.layout(),
                windows: stage_windows[stage].clone(),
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
                    first_slot: first_slots[g],
                    pages: pages.clone(),
                    origins: vec![engine_kv::PageOrigin::default(); pages.len()],
                })
                .collect(),
        };
        let handle = exporter
            .export(RequestId(1), &snapshot, &tokens, None, &[])
            .expect("the stage exports");
        assert!(exporter.on_release(RequestId(1)));
        fragments.push((exporter, handle.to_vec()));
        arenas.push(arena);
    }

    // The decoder keeps every page of its draft group, including the
    // `DSpark` window's uncopied head.
    let decoder = Arena::new(&[TARGET_LAYERS, draft_layers]);
    // SAFETY: as above.
    let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
    let setup = ConnectorSetup {
        role: DisaggRole::Import,
        config: DisaggConfig {
            role: Some(DisaggRole::Import),
            ..DisaggConfig::default()
        },
        model_id: "test/decoder".into(),
        kv_layout: decoder.layout(),
        windows: vec![None, dspark.then_some(WINDOW)],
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
    let planned = importer.plan_import(id, &handle.encode_to_bytes(), &prompt, &[])?;
    assert_eq!(planned, N);
    // Every slot of both groups, as a full leaf claims them.
    let targets: Vec<Vec<usize>> = (0..2)
        .map(|g| (0..N.div_ceil(PAGE)).map(|slot| PAGES - slot - g).collect())
        .collect();
    let untouched = 0xEE;
    for &page in &targets[1][..first_slots[1]] {
        for plane in 0..ARITY {
            for layer in 0..draft_layers {
                decoder.fill(1, page, plane, layer, untouched);
            }
        }
    }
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
    assert_eq!(importer.first_written_slot(id, 0), Some(0));
    assert_eq!(importer.first_written_slot(id, 1), Some(first_slots[1]));
    assert_eq!(importer.first_written_slot(id, 2), None);
    let mut landed = false;
    for _ in 0..100 {
        for (exporter, _) in &fragments {
            let _ = exporter.poll();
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
    for (g, layers) in [TARGET_LAYERS, draft_layers].into_iter().enumerate() {
        for (slot, &page) in targets[g].iter().enumerate() {
            for plane in 0..ARITY {
                for layer in 0..layers {
                    let expected = if slot < first_slots[g] {
                        untouched
                    } else {
                        stamp(g, slot, plane, layer)
                    };
                    assert_eq!(
                        decoder.slice(g, page, plane, layer),
                        vec![expected; LAYER_BYTES],
                        "group {g} slot {slot} plane {plane} layer {layer}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn a_stage_holding_a_leaf_past_one_it_lacks_is_refused() {
    let fabric = LoopbackFabric::new();
    let decoder = Arena::new(&[TARGET_LAYERS, DRAFT_LAYERS]);
    // SAFETY: nothing is read.
    let transport = Arc::new(unsafe { LoopbackTransport::new(fabric, 1) });
    let setup = ConnectorSetup {
        role: DisaggRole::Import,
        config: DisaggConfig::default(),
        model_id: "test/decoder".into(),
        kv_layout: decoder.layout(),
        windows: vec![None, Some(WINDOW)],
        transfer: decoder.transfer(),
    };
    let contract = PipelineContract {
        digest: vec![7; 32],
        model: "pipeline/test".into(),
        leaves: vec![0, 1],
        layers: vec![vec![vec![], vec![0, 1]], vec![vec![0, 1, 2, 3], vec![]]],
        slots: tight_slots(&[vec![vec![], vec![0, 1]], vec![vec![0, 1, 2, 3], vec![]]]),
        draft_leaf: Some(1),
        row_leaves: Vec::new(),
    };
    assert!(
        PipelineImportConnector::new(setup.clone(), setup, transport, contract).is_err(),
        "stage 0 holds the draft leaf but not the target leaf before it"
    );
}
