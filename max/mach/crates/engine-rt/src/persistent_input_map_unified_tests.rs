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
//! [`PersistentInputMap::new_unified`] against a `FakeBridge` and a real
//! `UnifiedKvCache` (design 3.5, 3.11): per-leaf views at the leaf offsets,
//! one lookup table per group, conv/state row tables from the manager's step
//! inputs (never the batch position), padded rows.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use engine_core::{
    BatchRow, BatchView, Config, Dtype, InputSlotMap, KvAdmit, KvStepInputs, LeafId, ModelParams,
    ReadyBatch, RequestId, StatePoolConfig, StatePoolSlots, StepPhase,
    mixed_step_split::{MIXED_STEP_SPLIT_SHAPE, MIXED_STEP_SPLIT_SIZE},
    ready_batch::SequenceInfo,
    test_util::FakeBridge,
};
use smallvec::smallvec;

use super::{PersistentInputMap, PimInput};
use crate::kv_leaves::{
    RowLeaf, UnifiedKv, pad_step,
    test_models::{
        LAYERS, LEAF_LAYERS, PAGE, Shape, TAIL_LAYERS, config, model, unified, unified_for,
    },
};

const POOL: u64 = 256 << 20;

struct Fixture {
    rt: FakeBridge,
    kv: UnifiedKv,
    cfg: Config,
    model: ModelParams,
    pim: PersistentInputMap,
    forward: u64,
}

fn fixture(shape: Shape) -> Fixture {
    let (kv, mut rt) = unified(shape, POOL);
    let cfg = config(shape);
    let model = model(shape);
    let pim = PersistentInputMap::new(&cfg, &model, &mut rt, &kv, None);
    Fixture {
        rt,
        kv,
        cfg,
        model,
        pim,
        forward: 0,
    }
}

fn tokens(id: u64, len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| i + 10_000 * id as u32).collect()
}

impl Fixture {
    /// Admit request `id` with `len` tokens resident and grown.
    fn seat(&self, id: u64, len: usize) {
        let toks = tokens(id, len);
        self.kv
            .cache()
            .admit(&KvAdmit {
                id: RequestId(id),
                tokens: &toks,
                media: &[],
                through: len as u32,
                replica: 0,
                tier: None,
                hint: None,
            })
            .expect("admit");
        self.kv
            .cache()
            .grow(RequestId(id), len as u32, 0)
            .expect("grow");
    }

    /// A one-token decode batch over `reqs` (id, resident tokens), padded to
    /// `pad_to` KV rows.
    fn step(&mut self, reqs: &[(u64, usize)], pad_to: usize) -> KvStepInputs {
        self.forward += 1;
        let rows: Vec<BatchRow> = reqs
            .iter()
            .map(|(id, len)| BatchRow {
                id: RequestId(*id),
                cache_len: *len as u32 - 1,
                query_len: 1,
                phase: StepPhase::Decode,
                speculative: false,
                discarded_tail: 0,
            })
            .collect();
        self.kv.cache().build_step(&BatchView {
            forward: self.forward,
            rows: &rows,
            pad_to,
            decode_width: 1,
        })
    }

    fn batch(&mut self, reqs: &[(u64, usize)]) -> ReadyBatch {
        let step = self.step(reqs, reqs.len());
        let mut batch = ReadyBatch {
            tokens: reqs.iter().map(|_| 0).collect(),
            row_offsets: (0..=reqs.len() as u32).collect(),
            ..ReadyBatch::default()
        };
        for (id, len) in reqs {
            batch.sequences.push(SequenceInfo {
                id: RequestId(*id),
                active_tokens: smallvec![0],
                cached_token_count: *len - 1,
                ..SequenceInfo::default()
            });
        }
        batch.attach_kv_steps([step], self.kv.bindings());
        batch
    }
}

/// The sentinel id a fake handle carries.
fn id_of(t: &engine_core::TensorHandle) -> u32 {
    (t.as_ptr() as usize >> 3) as u32
}

/// The bytes the tensor last wired at `slot` holds on its device.
fn wired_bytes(rt: &FakeBridge, slot: usize) -> Vec<u8> {
    let id = rt
        .wire_slot_calls()
        .into_iter()
        .rev()
        .find(|w| w.slot_idx == slot)
        .and_then(|w| w.tensor_id)
        .unwrap_or_else(|| panic!("slot {slot} is wired"));
    rt.device_bytes_id(id)
}

fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn wired(rt: &FakeBridge, slot: usize) -> Vec<Option<u32>> {
    rt.wire_slot_calls()
        .into_iter()
        .filter(|w| w.slot_idx == slot)
        .map(|w| w.tensor_id)
        .collect()
}

#[test]
fn every_group_and_pool_is_wired_to_its_own_leaf_view() {
    let f = fixture(Shape::default());
    let slots = f.model.input_slots.clone();
    let views = f.rt.create_view_at_calls();
    for g in 0..2 {
        let leaf = f.kv.group_leaf(g);
        let b = f.kv.cache().leaf_binding(leaf);
        // The view is the leaf's: created once from arena byte 0, packed.
        assert_eq!(views[leaf.index()].byte_offset as u64, b.arena_offset);
        assert_eq!(views[leaf.index()].new_shape, b.shape);
        assert_eq!(
            wired(&f.rt, slots.kv_blocks(g, 0)),
            vec![Some(id_of(f.kv.kv_blocks(g, 0)))],
            "group {g} wires its own leaf",
        );
        // page_stride is the leaf's: -1 packed, else its stride in elements,
        // and the scalar the map wired for the group says so.
        let binding = f.kv.cache().leaf_binding(leaf);
        let stride = f.kv.cache().arena_layout().leaves[leaf.index()].stride;
        assert_eq!(
            binding.page_stride,
            if stride == binding.page_bytes {
                -1
            } else {
                (stride / binding.dtype.size_bytes() as u64) as i64
            }
        );
        assert_eq!(f.kv.group_page_stride(g), binding.page_stride);
        let wired_stride =
            f.rt.wire_scalar_slot_calls()
                .into_iter()
                .rev()
                .find(|c| c.slot_idx == slots.page_stride(g, 0))
                .expect("the group's page stride is wired");
        // SAFETY: the map owning the scalar is alive in the fixture.
        assert_eq!(
            unsafe { *(wired_stride.ptr_addr as *const i64) },
            binding.page_stride
        );
    }
    assert_ne!(
        wired(&f.rt, slots.kv_blocks(0, 0)),
        wired(&f.rt, slots.kv_blocks(1, 0))
    );
    let pool = slots.state_pool.expect("declared");
    assert_eq!(
        wired(&f.rt, pool.conv_pool_on(0)),
        vec![Some(id_of(f.kv.pool(RowLeaf::Conv, 0).unwrap()))]
    );
    assert_eq!(
        wired(&f.rt, pool.state_pool_on(0)),
        vec![Some(id_of(f.kv.pool(RowLeaf::State, 0).unwrap()))]
    );
    // The row ids are per-step: not wired at construction.
    assert!(wired(&f.rt, pool.conv_rows_on(0)).is_empty());
    assert!(wired(&f.rt, pool.state_rows_on(0)).is_empty());
    // One persistent lookup table per group, each its own input with its own
    // device bytes, max-sized at `[max_batch, lut_width]`.
    let stager = &f.pim.set.stager;
    let width = f.kv.lut_width() as i64;
    let tables = [0, 1].map(|class| PimInput::LookupTable { class, replica: 0 });
    for table in tables {
        assert_eq!(
            stager.descriptor(table),
            (
                engine_core::Dtype::Uint32,
                vec![f.cfg.max_batch_size as i64, width]
            ),
        );
    }
    assert_ne!(
        stager.backing(tables[0], 0).1,
        stager.backing(tables[1], 0).1,
        "the two tables never share bytes",
    );
}

#[test]
fn each_group_reads_its_own_lookup_table() {
    let mut f = fixture(Shape::default());
    // 160 tokens: the windowed group (64) has dropped its oldest pages, the
    // full group keeps them all, so the two tables differ.
    f.seat(1, 10 * PAGE);
    f.seat(2, 3 * PAGE);
    let batch = f.batch(&[(1, 10 * PAGE), (2, 3 * PAGE)]);
    let step = batch.kv_step(0).expect("step");
    let l0 = step.lut_of(f.kv.group_leaf(0)).unwrap();
    let l1 = step.lut_of(f.kv.group_leaf(1)).unwrap();
    assert_ne!(l0.rows, l1.rows, "the leaves hold different pages");
    // The derived per-group view carries each leaf's own table.
    assert_eq!(batch.kv_inputs.classes[0].lookup_table.as_slice(), &l0.rows);
    assert_eq!(batch.kv_inputs.classes[1].lookup_table.as_slice(), &l1.rows);

    f.pim.update(&mut f.rt, &batch);
    for g in 0..2usize {
        let table = &batch.kv_inputs.classes[g].lookup_table;
        assert_eq!(
            wired_bytes(&f.rt, f.model.input_slots.lookup_table(g, 0)),
            u32s(table),
            "group {g}'s table is copied from its own leaf's LUT",
        );
    }
}

/// A padded group's stride scalar is wired once at construction, with the
/// binding's value, and nothing rewires or rewrites it across updates (a
/// captured graph replays the same pointer).
#[test]
fn a_padded_groups_stride_scalars_are_wired_once_and_stable() {
    use engine_kv::{
        UnifiedKvCache,
        derive::{DeriveInput, Derived, attention_geometry, derive},
        pool::geometry::SearchBounds,
    };
    let shape = Shape::default();
    let (cfg, model) = (config(shape), model(shape));
    let derived = derive(&DeriveInput {
        model: &model,
        ctx: engine_core::LeafDeclCtx::plain(1),
        max_seq_len: 256,
        max_batch_size: 4,
        prefix_caching: true,
    })
    .expect("derives");
    let derived = Derived {
        bounds: SearchBounds {
            force_pad: 0b1,
            ..SearchBounds::default()
        },
        ..derived
    };
    let attention = attention_geometry(&model, derived.n_devices);
    let cache = UnifiedKvCache::from_derived(
        derived,
        Some(attention),
        4 << 30,
        engine_kv::test_util::TEST_SM_COUNT,
    )
    .expect("the forced fixture plans");
    let mut rt = FakeBridge::new();
    cache.allocate(&mut rt).expect("the fake arena allocates");
    let kv = UnifiedKv::new(cache);
    assert!(kv.group_page_stride(0) > 0, "group 0 is padded");
    assert_eq!(kv.group_page_stride(1), -1, "group 1 stays packed");
    let pim = PersistentInputMap::new(&cfg, &model, &mut rt, &kv, None);
    let mut f = Fixture {
        rt,
        kv,
        cfg,
        model,
        pim,
        forward: 0,
    };
    let slots = f.model.input_slots.clone();
    let read = |f: &Fixture, g: usize| {
        let calls: Vec<_> =
            f.rt.wire_scalar_slot_calls()
                .into_iter()
                .filter(|c| c.slot_idx == slots.page_stride(g, 0))
                .collect();
        assert_eq!(calls.len(), 1, "group {g} wires its stride once");
        // SAFETY: the map owning the scalar is alive in the fixture.
        (calls[0].ptr_addr, unsafe {
            *(calls[0].ptr_addr as *const i64)
        })
    };
    let before = [read(&f, 0), read(&f, 1)];
    assert_eq!(before[0].1, f.kv.group_page_stride(0));
    assert_eq!(before[1].1, -1);
    f.seat(1, 4 * PAGE);
    let batch = f.batch(&[(1, 4 * PAGE)]);
    f.pim.update(&mut f.rt, &batch);
    f.pim.update(&mut f.rt, &batch);
    assert_eq!([read(&f, 0), read(&f, 1)], before);
}

#[test]
fn row_ids_come_from_the_requests_pages_not_the_batch_position() {
    let mut f = fixture(Shape::default());
    f.seat(1, 2 * PAGE);
    f.seat(2, 5 * PAGE);
    let pool = f.model.input_slots.state_pool.expect("declared");

    let ab = f.batch(&[(1, 2 * PAGE), (2, 5 * PAGE)]);
    let ba = f.batch(&[(2, 5 * PAGE), (1, 2 * PAGE)]);
    let conv = f.kv.row_leaf(RowLeaf::Conv).unwrap();
    let state = f.kv.row_leaf(RowLeaf::State).unwrap();
    let col = |b: &ReadyBatch, leaf: LeafId, row: usize, layer: usize| {
        let t = b.kv_step(0).unwrap().rows_of(leaf).unwrap();
        t.rows[layer * 2 + row]
    };
    for layer in 0..LAYERS {
        // Request 1's column is the same wherever it sits in the batch.
        assert_eq!(col(&ab, conv, 0, layer), col(&ba, conv, 1, layer));
        assert_eq!(col(&ab, conv, 1, layer), col(&ba, conv, 0, layer));
        assert_eq!(col(&ab, state, 0, layer), col(&ba, state, 1, layer));
    }
    // A request's rows are its page's `layers` consecutive rows.
    let first = col(&ab, conv, 0, 0);
    assert_eq!(first % LAYERS as u32, 0);
    assert_eq!(col(&ab, conv, 0, LAYERS - 1), first + LAYERS as u32 - 1);

    let wires_before = f.rt.wire_slot_calls().len();
    f.pim.update(&mut f.rt, &ab);
    let step = ab.kv_step(0).unwrap();
    for (leaf, slot) in [(conv, pool.conv_rows_on(0)), (state, pool.state_rows_on(0))] {
        assert_eq!(
            wired_bytes(&f.rt, slot),
            u32s(&step.rows_of(leaf).unwrap().rows),
            "{leaf:?}: the manager's own table is staged",
        );
    }
    // Conv and state are separate tables wired to their own row slots.
    let wires: Vec<_> =
        f.rt.wire_slot_calls()
            .into_iter()
            .skip(wires_before)
            .collect();
    let conv_rows = wires
        .iter()
        .find(|w| w.slot_idx == pool.conv_rows_on(0))
        .expect("conv rows wired");
    let state_rows = wires
        .iter()
        .find(|w| w.slot_idx == pool.state_rows_on(0))
        .expect("state rows wired");
    assert_ne!(conv_rows.tensor_id, state_rows.tensor_id);
}

#[test]
fn a_padded_step_is_inert_in_every_leaf() {
    let mut f = fixture(Shape {
        ring: true,
        tail: false,
        leaves: false,
    });
    f.seat(1, 4 * PAGE);
    let step = f.step(&[(1, 4 * PAGE)], 3);
    assert_eq!(step.real_rows, 1);
    assert_eq!(step.cache_lengths.as_slice()[1..], [0, 0]);
    let w = step.lut_width as usize;
    let null = |leaf: engine_core::LeafId| f.kv.bindings()[usize::from(leaf.0)].null_id;
    for lut in &step.luts {
        let n = null(lut.leaf);
        assert!(lut.rows[w..].iter().all(|&p| p == n), "null LUT rows");
    }
    for t in &step.rows {
        let n = 3;
        let null_row = null(t.leaf) * t.layers;
        for layer in 0..t.layers as usize {
            for pad in 1..3 {
                // The null page's row `layer`.
                let want = null_row + layer as u32;
                assert_eq!(t.rows[layer * n + pad], want, "{:?}", t.leaf);
            }
            let real = t.rows[layer * n];
            assert_ne!(
                real,
                null_row + layer as u32,
                "the real row is not the null page"
            );
        }
    }
    // The same padding, applied to an unpadded step, is what pad_step makes.
    let plain = f.step(&[(1, 4 * PAGE)], 1);
    let padded = pad_step(&plain, 3, f.kv.bindings());
    assert_eq!(padded.cache_lengths, step.cache_lengths);
    assert_eq!(padded.luts, step.luts);
    assert_eq!(padded.rows, step.rows);
}

#[test]
fn the_tail_ring_stages_its_own_rows_over_its_own_layers() {
    let mut f = fixture(Shape {
        tail: true,
        ..Shape::default()
    });
    f.seat(1, 2 * PAGE);
    f.seat(2, 5 * PAGE);
    let pool = f.model.input_slots.state_pool.expect("declared");
    assert!(pool.has_tail());

    let batch = f.batch(&[(1, 2 * PAGE), (2, 5 * PAGE)]);
    let step = batch.kv_step(0).unwrap();
    let conv = step.rows_of(f.kv.row_leaf(RowLeaf::Conv).unwrap()).unwrap();
    let tail = step.rows_of(f.kv.row_leaf(RowLeaf::Tail).unwrap()).unwrap();
    // `[TAIL_LAYERS, rows]`, addressed by the tail leaf's own pages.
    assert_eq!(tail.layers as usize, TAIL_LAYERS);
    assert_eq!(tail.rows.len(), TAIL_LAYERS * 2);
    assert_eq!(conv.rows.len(), LAYERS * 2);
    for row in 0..2 {
        let first = tail.rows[row];
        assert_eq!(first % TAIL_LAYERS as u32, 0);
        assert_eq!(tail.rows[2 + row], first + 1);
    }

    let wires_before = f.rt.wire_slot_calls().len();
    f.pim.update(&mut f.rt, &batch);
    let wires: Vec<_> =
        f.rt.wire_slot_calls()
            .into_iter()
            .skip(wires_before)
            .collect();
    let slot = |s: usize| {
        wires
            .iter()
            .find(|w| w.slot_idx == s)
            .unwrap_or_else(|| panic!("slot {s} wired"))
            .tensor_id
    };
    let tail_rows = slot(pool.tail_rows_on(0));
    let held: Vec<u32> =
        f.rt.device_bytes_id(tail_rows.expect("wired"))
            .chunks(4)
            .map(|b| u32::from_ne_bytes(b.try_into().unwrap()))
            .collect();
    assert_eq!(held, tail.rows, "the tail leaf's own table is staged");
    assert_ne!(tail_rows, slot(pool.conv_rows_on(0)));
    assert_ne!(tail_rows, slot(pool.state_rows_on(0)));
}

/// The fixture's model with an LFM3-style conv-only pool in place of the
/// conv/state pair.
fn conv_only_fixture() -> Fixture {
    let shape = Shape::default();
    let cfg = config(shape);
    let mut model = model(shape);
    model.input_slots.state_pool = Some(StatePoolSlots::pooled_conv_from_devices(18, LAYERS, 1));
    model.state_pool = Some(StatePoolConfig::conv_only(LAYERS, 96, 3, Dtype::Bfloat16));
    let (kv, mut rt) = unified_for(&cfg, &model, POOL);
    let pim = PersistentInputMap::new(&cfg, &model, &mut rt, &kv, None);
    Fixture {
        rt,
        kv,
        cfg,
        model,
        pim,
        forward: 0,
    }
}

#[test]
fn a_conv_only_pool_wires_and_stages_its_conv_leaf_alone() {
    let mut f = conv_only_fixture();
    let pool = f.model.input_slots.state_pool.expect("declared");
    assert!(!pool.has_state());
    assert!(f.kv.row_leaf(RowLeaf::State).is_none());
    assert_eq!(
        wired(&f.rt, pool.conv_pool_on(0)),
        vec![Some(id_of(f.kv.pool(RowLeaf::Conv, 0).unwrap()))]
    );
    assert!(
        !f.rt
            .alloc_calls()
            .iter()
            .any(|a| a.name.starts_with("_pim_row_ids_1")),
        "no recurrent row table without a recurrent pool",
    );
    f.seat(1, 2 * PAGE);
    f.seat(2, 3 * PAGE);
    let batch = f.batch(&[(1, 2 * PAGE), (2, 3 * PAGE)]);
    let conv = batch
        .kv_step(0)
        .unwrap()
        .rows_of(f.kv.row_leaf(RowLeaf::Conv).unwrap())
        .unwrap();
    assert_eq!(conv.rows.len(), LAYERS * 2);
    let wires_before = f.rt.wire_slot_calls().len();
    f.pim.update(&mut f.rt, &batch);
    let wired_now: Vec<usize> =
        f.rt.wire_slot_calls()
            .into_iter()
            .skip(wires_before)
            .map(|w| w.slot_idx)
            .collect();
    assert!(wired_now.contains(&pool.conv_rows_on(0)));
    assert!(
        wired_now.iter().all(|&s| s < pool.start()
            || s >= pool.end()
            || s == pool.conv_pool_on(0)
            || s == pool.conv_rows_on(0)),
        "nothing past the conv pool and its rows is wired in the run",
    );
}

/// Each declared leaf's pool is wired at its slot, and its own row ids are
/// staged at the slot after it: row `page * num_layers_k + layer` over the
/// request's own page in leaf `k`.
#[test]
fn each_declared_leaf_stages_its_own_rows_over_its_own_layers() {
    let mut f = fixture(Shape {
        leaves: true,
        ..Shape::default()
    });
    let pool = f.model.input_slots.state_pool.expect("declared");
    let leaves = f.kv.coupled().to_vec();
    assert_eq!(leaves.len(), LEAF_LAYERS.len());
    assert!(!f.kv.has(RowLeaf::Conv), "no conv role without a conv pool");
    f.seat(1, 2 * PAGE);
    f.seat(2, 5 * PAGE);

    let batch = f.batch(&[(1, 2 * PAGE), (2, 5 * PAGE)]);
    let wires_before = f.rt.wire_slot_calls().len();
    f.pim.update(&mut f.rt, &batch);
    let wires: Vec<_> =
        f.rt.wire_slot_calls()
            .into_iter()
            .skip(wires_before)
            .collect();
    let step = batch.kv_step(0).unwrap();
    for (k, (&leaf, &layers)) in leaves.iter().zip(&LEAF_LAYERS).enumerate() {
        let table = step.rows_of(leaf).unwrap();
        assert_eq!(table.layers as usize, layers);
        for row in 0..2 {
            let page = table.rows[row] / layers as u32;
            for layer in 0..layers {
                assert_eq!(
                    table.rows[layer * 2 + row],
                    page * layers as u32 + layer as u32
                );
            }
        }
        let staged = wires
            .iter()
            .find(|w| w.slot_idx == pool.rows_on(0, k))
            .unwrap_or_else(|| panic!("leaf {k}'s row ids wired"))
            .tensor_id
            .expect("wired");
        let held: Vec<u32> =
            f.rt.device_bytes_id(staged)
                .chunks(4)
                .map(|b| u32::from_ne_bytes(b.try_into().unwrap()))
                .collect();
        assert_eq!(held, table.rows, "leaf {k}'s own table is staged");
        assert_eq!(
            wired(&f.rt, pool.pool_on(0, k)),
            [Some(id_of(f.kv.leaf_pool(leaf, 0)))],
            "leaf {k}'s pool is its view"
        );
    }
}

/// [`LEAF_LAYERS`]' declared leaves on two tensor-parallel devices: the
/// slot map shifts by the second device's signal buffer and KV groups, and
/// the pooled run is device-major.
fn two_device_leaves() -> Fixture {
    let shape = Shape {
        leaves: true,
        ..Shape::default()
    };
    let cfg = Config {
        device_ordinals: vec![0, 1],
        ..config(shape)
    };
    let base = model(shape);
    let model = ModelParams {
        input_slots: InputSlotMap {
            kv_cache_group_start: smallvec![5, 19],
            state_pool: Some(StatePoolSlots::pooled_leaves_from_devices(
                33,
                LEAF_LAYERS.len(),
                2,
            )),
            ..base.input_slots
        },
        ..base
    };
    let (kv, mut rt) = unified_for(&cfg, &model, POOL);
    let pim = PersistentInputMap::new(&cfg, &model, &mut rt, &kv, None);
    Fixture {
        rt,
        kv,
        cfg,
        model,
        pim,
        forward: 0,
    }
}

/// On every device, each declared leaf's pool slot holds that device's view
/// (half the row for a split leaf, the whole row for a replicated one), and
/// its row-id slot holds the step's table staged on that device.
#[test]
fn declared_leaves_wire_and_stage_on_every_device() {
    let mut f = two_device_leaves();
    let pool = f.model.input_slots.state_pool.expect("declared");
    let leaves = f.kv.coupled().to_vec();
    f.seat(1, 2 * PAGE);
    f.seat(2, 5 * PAGE);
    let batch = f.batch(&[(1, 2 * PAGE), (2, 5 * PAGE)]);
    f.pim.update(&mut f.rt, &batch);
    let step = batch.kv_step(0).unwrap();
    let views = f.rt.create_view_at_calls();
    let allocs = f.rt.alloc_calls();
    for (k, &leaf) in leaves.iter().enumerate() {
        let split = f.model.recurrent_leaves[k].tp_split_axis.is_some();
        for device in 0..2 {
            let view = id_of(f.kv.leaf_pool(leaf, device));
            assert_eq!(
                wired(&f.rt, pool.pool_on(device, k)),
                [Some(view)],
                "leaf {k}'s pool on device {device} is its view there"
            );
            let shape = &views
                .iter()
                .find(|v| v.view_id == view)
                .expect("a pool is a view over the arena")
                .new_shape;
            assert_eq!(
                shape[1..],
                [3, if split { 16 } else { 32 }],
                "leaf {k} on device {device}"
            );
            let staged = wired_bytes(&f.rt, pool.rows_on(device, k))
                .chunks(4)
                .map(|b| u32::from_ne_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(
                staged,
                step.rows_of(leaf).unwrap().rows,
                "leaf {k}'s rows on device {device}"
            );
            let staged_id =
                f.rt.wire_slot_calls()
                    .into_iter()
                    .rev()
                    .find(|w| w.slot_idx == pool.rows_on(device, k))
                    .and_then(|w| w.tensor_id)
                    .expect("wired");
            let (root, _) = f.rt.view_root_id(staged_id);
            let home = allocs
                .iter()
                .find(|a| a.id == root)
                .expect("the rows stage into an allocation")
                .device_index;
            assert_eq!(home, device, "leaf {k}'s rows live on device {device}");
        }
    }
}

#[test]
fn a_padded_tail_row_reads_the_null_rows() {
    let mut f = fixture(Shape {
        tail: true,
        ..Shape::default()
    });
    f.seat(1, 4 * PAGE);
    let step = f.step(&[(1, 4 * PAGE)], 3);
    let leaf = f.kv.row_leaf(RowLeaf::Tail).unwrap();
    let tail = step.rows_of(leaf).unwrap();
    assert_eq!(tail.rows.len(), TAIL_LAYERS * 3);
    let null_row = f.kv.bindings()[usize::from(leaf.0)].null_id * tail.layers;
    for layer in 0..TAIL_LAYERS {
        let want = null_row + layer as u32;
        for pad in 1..3 {
            assert_eq!(tail.rows[layer * 3 + pad], want);
        }
        assert_ne!(
            tail.rows[layer * 3],
            want,
            "the real row is not the null page"
        );
    }
}

/// The record the map last wired at `slot`, read through its pointer.
fn wired_record(rt: &FakeBridge, slot: usize) -> [u32; MIXED_STEP_SPLIT_SIZE] {
    let call = rt
        .wire_scalar_slot_calls()
        .into_iter()
        .rev()
        .find(|c| c.slot_idx == slot)
        .unwrap_or_else(|| panic!("slot {slot} is wired"));
    assert_eq!(
        (call.dtype, call.shape.as_slice()),
        (Dtype::Uint32, &[MIXED_STEP_SPLIT_SIZE as i64][..])
    );
    // SAFETY: the map owning the record is alive in the fixture.
    unsafe { *(call.ptr_addr as *const [u32; MIXED_STEP_SPLIT_SIZE]) }
}

/// An export whose leaves end with the split record reads the step's record
/// in every group, refreshed in place; an older export wires none.
#[test]
fn every_group_reads_the_steps_split_record() {
    let shape = Shape::default();
    let (kv, mut rt) = unified(shape, POOL);
    let cfg = config(shape);
    let mut model = model(shape);
    model.input_slots = model.input_slots.with_kv_mixed_step_split();
    let pim = PersistentInputMap::new(&cfg, &model, &mut rt, &kv, None);
    let mut f = Fixture {
        rt,
        kv,
        cfg,
        model,
        pim,
        forward: 0,
    };
    f.seat(1, 40);
    f.seat(2, 40);
    let slots = f.model.input_slots.clone();
    for record in [[1, 2, 3, 4, 5, 6, 7], [0; MIXED_STEP_SPLIT_SIZE]] {
        let mut batch = f.batch(&[(1, 40), (2, 40)]);
        std::sync::Arc::make_mut(&mut batch.kv_steps[0]).mixed_step_split = record;
        f.pim.update(&mut f.rt, &batch);
        for g in 0..slots.kv_cache_group_start.len() {
            let slot = slots.mixed_step_split(g, 0).expect("declared");
            assert_eq!(wired_record(&f.rt, slot), record, "group {g}");
        }
    }

    let plain = fixture(shape);
    assert_eq!(plain.model.input_slots.mixed_step_split(0, 0), None);
    assert!(
        plain
            .rt
            .wire_scalar_slot_calls()
            .iter()
            .all(|c| c.shape != MIXED_STEP_SPLIT_SHAPE)
    );
}

/// Admit `id` on DP `replica` with `len` tokens resident and grown.
impl Fixture {
    fn seat_on(&self, id: u64, len: usize, replica: u32) {
        let toks = tokens(id, len);
        self.kv
            .cache()
            .admit(&KvAdmit {
                id: RequestId(id),
                tokens: &toks,
                media: &[],
                through: len as u32,
                replica,
                tier: None,
                hint: None,
            })
            .expect("admit");
        self.kv
            .cache()
            .grow(RequestId(id), len as u32, 0)
            .expect("grow");
    }
}

/// A DP slot-map run over `n_devices`, two replicas, with the record
/// declared. The degree comes from the registry entry's name; the geometry
/// stays the fixture's own.
fn dp2_fixture(n_devices: usize) -> Fixture {
    let shape = Shape::default();
    let cfg = Config {
        device_ordinals: (0..n_devices).collect(),
        max_batch_size: 8,
        ..config(shape)
    };
    let base = model(shape);
    let model = ModelParams {
        data_parallel: 2,
        input_slots: base
            .input_slots
            .with_kv_mixed_step_split()
            .module_v3(n_devices)
            .expect("the fixture template expands"),
        ..base
    };
    let (kv, mut rt) = unified_for(&cfg, &model, POOL);
    let pim = PersistentInputMap::new(&cfg, &model, &mut rt, &kv, None);
    Fixture {
        rt,
        kv,
        cfg,
        model,
        pim,
        forward: 0,
    }
}

/// A two-replica batch: `rows[r]` is `(request, cache length, query width)`
/// for replica `r`, seated and built on that replica.
fn dp_batch(f: &mut Fixture, rows: [&[(u64, u32, u32)]; 2]) -> ReadyBatch {
    let mut batch = ReadyBatch::default();
    let mut steps: Vec<KvStepInputs> = Vec::new();
    let mut splits: smallvec::SmallVec<[usize; 3]> = smallvec::SmallVec::from_slice(&[0]);
    for reqs in rows {
        for (id, cache_len, query_len) in reqs {
            f.seat_on(
                *id,
                (cache_len + query_len) as usize,
                splits.len() as u32 - 1,
            );
        }
        f.forward += 1;
        let batch_rows: Vec<BatchRow> = reqs
            .iter()
            .map(|(id, cache_len, query_len)| BatchRow {
                id: RequestId(*id),
                cache_len: *cache_len,
                query_len: *query_len,
                phase: if *query_len > 1 {
                    StepPhase::Prefill
                } else {
                    StepPhase::Decode
                },
                speculative: false,
                discarded_tail: 0,
            })
            .collect();
        steps.push(f.kv.cache().build_step(&BatchView {
            forward: f.forward,
            rows: &batch_rows,
            pad_to: batch_rows.len(),
            decode_width: 1,
        }));
        for (id, cache_len, _) in reqs {
            batch.sequences.push(SequenceInfo {
                id: RequestId(*id),
                active_tokens: smallvec![0],
                cached_token_count: *cache_len as usize,
                ..SequenceInfo::default()
            });
            batch.tokens.push(0);
        }
        splits.push(batch.sequences.len());
    }
    batch.row_offsets = (0..=batch.tokens.len() as u32).collect();
    batch.data_parallel_splits = splits;
    batch.attach_kv_steps(steps, f.kv.bindings());
    batch
}

/// A single-replica bind on a batch that carries one step per replica reads
/// no record: the assert names the one it would have taken.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "a single-replica bind reads replica 0's record")]
fn a_single_replica_bind_refuses_a_dp_batch() {
    let mut f = dp2_fixture(2);
    let batch = dp_batch(&mut f, [&[(1, 40, 12)], &[(2, 40, 16)]]);
    let _ = batch.sole_step_mixed_step_split_record();
}

/// Each DP replica stages its own record on its own devices, on the first
/// update and after a refresh with new records; the replicas' rows differ
/// and replica 1 does not start at row 0.
#[test]
fn each_dp_replica_reads_its_own_split_record() {
    let rows0: &[(u64, u32, u32)] = &[(1, 40, 12), (2, 40, 1)];
    let rows1: &[(u64, u32, u32)] = &[(3, 30, 16), (4, 30, 1), (5, 20, 1)];
    let record = |rows: &[(u64, u32, u32)]| {
        engine_core::mixed_step_split::rows_split_record(
            rows.iter()
                .map(|(_, cache_len, query_len)| (*query_len as usize, *cache_len as usize)),
            engine_core::mixed_step_split::mixed_step_decode_width(0),
        )
    };
    let (want0, want1) = (record(rows0), record(rows1));
    assert_ne!(want0, want1, "the replicas' records differ");

    for n_devices in [2usize, 4] {
        let mut f = dp2_fixture(n_devices);
        let slots = f.model.input_slots.clone();
        let mut batch = dp_batch(&mut f, [rows0, rows1]);
        assert_eq!(batch.kv_steps.len(), 2, "one step per replica");
        assert_eq!(batch.mixed_step_split_record(0), want0);
        assert_eq!(batch.mixed_step_split_record(1), want1);
        f.pim.update(&mut f.rt, &batch);
        let check = |f: &Fixture,
                     want: [u32; MIXED_STEP_SPLIT_SIZE],
                     want1: [u32; MIXED_STEP_SPLIT_SIZE]| {
            let per_replica = n_devices / 2;
            for g in 0..slots.kv_cache_group_start.len() {
                for d in 0..per_replica {
                    let first = slots.mixed_step_split(g, d).expect("declared");
                    assert_eq!(wired_record(&f.rt, first), want, "group {g}, device {d}");
                    let second = slots
                        .mixed_step_split(g, per_replica + d)
                        .expect("declared");
                    assert_eq!(
                        wired_record(&f.rt, second),
                        want1,
                        "group {g}, device {}",
                        per_replica + d
                    );
                }
            }
        };
        check(&f, want0, want1);

        let refreshed0 = [1, 13, 13, 53, 1, 53, 53];
        let refreshed1 = [1, 17, 17, 47, 1, 47, 53];
        for (replica, record) in [(0, refreshed0), (1, refreshed1)] {
            std::sync::Arc::make_mut(&mut batch.kv_steps[replica]).mixed_step_split = record;
        }
        f.pim.update(&mut f.rt, &batch);
        check(&f, refreshed0, refreshed1);
    }
}

/// Every slot of the base map that reads the KV arena, with the view it
/// should hold now: each group's blocks on each device, and each coupled
/// leaf's pool.
fn kv_slot_views(model: &ModelParams, kv: &UnifiedKv) -> Vec<(usize, u32)> {
    let slots = &model.input_slots;
    let mut views = Vec::new();
    for g in 0..slots.kv_cache_group_start.len() {
        for d in 0..kv.n_devices() {
            views.push((slots.kv_blocks(g, d), id_of(kv.kv_blocks(g, d))));
        }
    }
    let pools = slots.state_pool.expect("the fixture has state pools");
    for d in 0..pools.n_devices {
        for (leaf, &id) in kv.coupled().iter().enumerate() {
            views.push((pools.pool_on(d, leaf), id_of(kv.leaf_pool(id, d))));
        }
    }
    views
}

/// A map wired over a stand-in cache reads the stand-in's arena until it is
/// rewired; `rewire_kv` then wires every KV slot to the sized cache's views,
/// after which the stand-in's arena can be freed.
#[test]
fn rewiring_after_sizing_points_every_kv_slot_at_the_sized_arena() {
    let shape = Shape::default();
    let (cfg, model) = (config(shape), model(shape));
    let mut rt = FakeBridge::new();
    let stand_in = engine_kv::UnifiedKvCache::stand_in(&cfg, &model, POOL, FakeBridge::SM_COUNT)
        .expect("the fixture plans");
    stand_in
        .allocate(&mut rt)
        .expect("the fake arena allocates");
    let kv = UnifiedKv::new(stand_in.clone());
    let mut pim = PersistentInputMap::new(&cfg, &model, &mut rt, &kv, None);
    let last_wired = |rt: &FakeBridge, slot: usize| {
        rt.wire_slot_calls()
            .into_iter()
            .rev()
            .find(|w| w.slot_idx == slot)
            .and_then(|w| w.tensor_id)
    };
    let before = kv_slot_views(&model, &kv);
    assert!(before.len() > 2, "blocks of both groups and the pools");
    for &(slot, id) in &before {
        assert_eq!(last_wired(&rt, slot), Some(id), "slot {slot} at build");
    }

    let sized = stand_in.sized(&cfg, POOL / 2).expect("one request fits");
    kv.size(&mut rt, sized).expect("the stand-in is sized");
    let after = kv_slot_views(&model, &kv);
    for (&(slot, old), &(_, new)) in before.iter().zip(&after) {
        assert_ne!(old, new, "slot {slot}'s view moved with the arena");
        assert_eq!(last_wired(&rt, slot), Some(old), "not rewired yet");
    }

    pim.rewire_kv(&mut rt);
    for &(slot, id) in &after {
        assert_eq!(last_wired(&rt, slot), Some(id), "slot {slot} rewired");
    }
    // SAFETY: every slot wired from a stand-in view was rewired above.
    unsafe { kv.release_stand_in() }.expect("a sized stand-in releases");
    assert!(!stand_in.is_allocated());
}
