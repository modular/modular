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
//! A PP hand-off of a `NextN` draft group, byte for byte: two stages share a
//! full target group, and the last also exports the draft leaf only it holds.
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
    pipeline::{DecoderRanks, PipelineContract, PipelineImportConnector, PipelineKvHandle},
};
use engine_kv::{
    ExportSnapshot, GroupPages, ImportTargets, KVGroupLayout, KVLayout, KvTransferConnector,
};

const PAGE: usize = 4;
const ARITY: usize = 2;
/// Bytes of one layer's plane of a page: 4 tokens x 1 head x 4 dims x bf16.
const LAYER_BYTES: usize = PAGE * 4 * 2;
const TARGET_LAYERS: usize = 4;
const STAGE_TARGET_LAYERS: usize = 2;
const DRAFT_LAYERS: usize = 2;
const PAGES: usize = 8;
/// The exported prompt: every group sends all four pages.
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
fn the_last_stage_lands_nextn_in_the_decoders_draft_group() {
    round_trip(&nextn_shape([0, 0])).unwrap();
}

/// A leaf that starts late would land with its head zeroed.
#[test]
fn a_target_leaf_shipped_from_a_later_slot_is_refused() {
    assert_eq!(
        round_trip(&nextn_shape([1, 0])),
        Err(KvTransferError::LayoutMismatch)
    );
}

/// The shape of a byte round trip through a pipeline hand-off.
struct RoundTripShape {
    contract: PipelineContract,
    /// The pipeline leaves each stage holds, in the stage's export order.
    held_leaves: Vec<Vec<usize>>,
    /// Each pipeline leaf's window, in pipeline leaf order.
    windows: Vec<Option<usize>>,
    /// The first slot each pipeline leaf's fragment covers.
    first_slots: Vec<usize>,
    /// The number of pages each pipeline leaf covers.
    page_ends: Vec<usize>,
    /// The decoder's layer count for each pipeline leaf.
    decoder_layers: Vec<usize>,
    /// The byte left in a leaf's skipped head, when the test checks one.
    untouched: Option<u8>,
    /// The first written slot checks the shape makes.
    first_written_checks: Vec<(usize, Option<usize>)>,
    /// The import origins the shape expects, when it checks them.
    expected_origins: Option<Vec<usize>>,
}

/// The two-stage `NextN` shape, whose stages share a target leaf and whose
/// last stage also holds the draft leaf.
fn nextn_shape(first_slots: [usize; 2]) -> RoundTripShape {
    let draft_layers = 1;
    let contract = PipelineContract::from_stage_leaves(
        "test/decoder".into(),
        &[
            vec![STAGE_TARGET_LAYERS],
            vec![STAGE_TARGET_LAYERS, draft_layers],
        ],
        None,
        0,
    )
    .expect("the NextN split");
    assert_eq!(contract.stage_leaves(0), 1);
    assert_eq!(contract.stage_leaves(1), 2);
    RoundTripShape {
        contract,
        held_leaves: vec![vec![0], vec![0, 1]],
        windows: vec![None, None],
        first_slots: first_slots.to_vec(),
        page_ends: vec![N.div_ceil(PAGE), N.div_ceil(PAGE)],
        decoder_layers: vec![TARGET_LAYERS, draft_layers],
        untouched: Some(0xEE),
        first_written_checks: vec![(0, Some(0)), (1, Some(first_slots[1])), (2, None)],
        expected_origins: None,
    }
}

/// Hands off a prompt whose stages export each group `g` from slot
/// `first_slots[g]`.
fn round_trip(shape: &RoundTripShape) -> Result<(), KvTransferError> {
    let clock = Arc::new(FixedClock(Instant::now()));
    let fabric = LoopbackFabric::new();
    let tokens: Vec<i64> = (0..N as i64).map(|t| 100 + t).collect();
    let mut fragments = Vec::new();
    let mut arenas = Vec::new();
    for (stage, held) in shape.held_leaves.iter().enumerate() {
        let layers: Vec<usize> = held
            .iter()
            .map(|&leaf| shape.contract.layers[stage][leaf].len())
            .collect();
        let arena = Arena::new(&layers);
        let pages: Vec<Vec<usize>> = held
            .iter()
            .map(|&leaf| {
                (shape.first_slots[leaf]..shape.page_ends[leaf])
                    .map(|slot| 1 + (slot + stage * 3 + leaf) % (PAGES - 1))
                    .collect()
            })
            .collect();
        for (g, &leaf) in held.iter().enumerate() {
            for (i, &page) in pages[g].iter().enumerate() {
                let slot = shape.first_slots[leaf] + i;
                for plane in 0..ARITY {
                    for (local, &layer) in shape.contract.layers[stage][leaf].iter().enumerate() {
                        arena.fill(g, page, plane, local, stamp(leaf, slot, plane, layer));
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
                model_id: shape.contract.model.clone(),
                kv_layout: arena.layout(),
                windows: held.iter().map(|&leaf| shape.windows[leaf]).collect(),
                transfer: arena.transfer(),
            },
            transport,
            clock.clone(),
        )
        .with_pipeline_stage(shape.contract.digest.clone(), stage as u32);
        let snapshot = ExportSnapshot {
            num_tokens: N,
            replica: 0,
            groups: (held.iter().zip(&pages).enumerate())
                .map(|(g, (&leaf, pages))| GroupPages {
                    group_index: g,
                    first_slot: shape.first_slots[leaf],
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
    let decoder = Arena::new(&shape.decoder_layers);
    // SAFETY: as above.
    let transport = Arc::new(unsafe { LoopbackTransport::new(fabric.clone(), 1) });
    let setup = ConnectorSetup {
        role: DisaggRole::Import,
        config: DisaggConfig {
            role: Some(DisaggRole::Import),
            ..DisaggConfig::default()
        },
        model_id: shape.contract.model.clone(),
        kv_layout: decoder.layout(),
        windows: shape.windows.clone(),
        transfer: decoder.transfer(),
    };
    let importer = PipelineImportConnector::new(
        setup.clone(),
        setup,
        transport,
        clock,
        DecoderRanks::Tp1,
        shape.contract.trailing_rows(),
    )
    .expect("the decoder's pipeline import");
    let handle = PipelineKvHandle::join(
        &shape.contract,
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
    let targets: Vec<Vec<usize>> = (0..shape.decoder_layers.len())
        .map(|g| {
            (0..shape.page_ends[g])
                .map(|slot| PAGES - slot - g)
                .collect()
        })
        .collect();
    if let Some(untouched) = shape.untouched {
        for (g, &layers) in shape.decoder_layers.iter().enumerate() {
            for &page in &targets[g][..shape.first_slots[g]] {
                for plane in 0..ARITY {
                    for layer in 0..layers {
                        decoder.fill(g, page, plane, layer, untouched);
                    }
                }
            }
        }
    }
    importer
        .start_import(
            id,
            &ImportTargets {
                num_tokens: N,
                replica: 0,
                groups: (targets.iter().enumerate())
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
    for (group, expected) in &shape.first_written_checks {
        assert_eq!(importer.first_written_slot(id, *group), *expected);
    }
    if let Some(expected) = &shape.expected_origins {
        let origins: Vec<usize> = (importer.import_origins(id).iter())
            .map(|group| group.group_index)
            .collect();
        assert_eq!(
            origins, *expected,
            "each stage's origins name the decoder's groups"
        );
    }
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
    for (g, &layers) in shape.decoder_layers.iter().enumerate() {
        for (slot, &page) in targets[g].iter().enumerate() {
            if shape.untouched.is_none() && slot < shape.first_slots[g] {
                continue;
            }
            for plane in 0..ARITY {
                for layer in 0..layers {
                    let expected = match shape.untouched {
                        Some(untouched) if slot < shape.first_slots[g] => untouched,
                        _ => stamp(g, slot, plane, layer),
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

/// A pipeline artifact whose indexer keeps `tail_k` and `tail_pos` rings and
/// whose last stage writes a `DSpark` draft's context: every stage holds
/// `main` and `index`, paged over the prompt, and the `tail_k` and `tail_pos`
/// rings, per-request rows; the last stage also holds the draft's window leaf,
/// which a decoder keeps among its paged groups, before its rings. The earlier
/// stage hands off four leaves under a carried split that gives it none of the
/// draft, so its own leaf 2 is the pipeline's leaf 3, a row. Each stage's
/// leaves land in the decoder's group of the same leaf: a row as its one page,
/// the draft from its window's start.
#[test]
fn a_pro_pipelines_draft_and_rings_land_in_the_decoders_leaves() {
    const MODEL: &str = "pipeline/test";
    const RINGS: usize = 2;
    const WINDOW: usize = 8;
    // The draft's window sends its last three pages: a reader at 14 reads
    // from token 7.
    const DRAFT_BEGIN: usize = (N - (WINDOW - 1)) / PAGE;
    let held = STAGE_TARGET_LAYERS;
    let split = [
        vec![held, held, 0, held, held],
        vec![held, held, DRAFT_LAYERS, held, held],
    ];
    let contract = PipelineContract::from_stage_leaves(MODEL.into(), &split, None, RINGS)
        .expect("the carried split");
    assert_eq!(contract.row_leaves, [false, false, false, true, true]);
    let page_ends = (0..5)
        .map(|leaf| {
            if contract.is_row_leaf(leaf) {
                1
            } else {
                N.div_ceil(PAGE)
            }
        })
        .collect::<Vec<_>>();
    let shape = RoundTripShape {
        contract,
        held_leaves: vec![vec![0, 1, 3, 4], vec![0, 1, 2, 3, 4]],
        windows: vec![None, None, Some(WINDOW), None, None],
        first_slots: vec![0, 0, DRAFT_BEGIN, 0, 0],
        page_ends,
        decoder_layers: vec![
            TARGET_LAYERS,
            TARGET_LAYERS,
            DRAFT_LAYERS,
            TARGET_LAYERS,
            TARGET_LAYERS,
        ],
        untouched: None,
        first_written_checks: vec![(2, Some(DRAFT_BEGIN)), (3, Some(0))],
        expected_origins: Some(vec![0, 1, 3, 4, 2]),
    };
    round_trip(&shape).unwrap();
}
