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
//! The Gemma MTP adapter's per-group spec KV metadata and captured-map refresh
//! over a real unified KV cache: two paged leaves (windowed and full), one
//! lookup table each, built by the manager. Ported from the legacy suite that
//! drove a hand-built page table per allocation class.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::float_cmp
)]

use engine_core::{
    Config, SamplerConfig,
    test_util::{FakeBridge, FakeTensorMeta},
};
use smallvec::smallvec;

use super::*;
use crate::{
    kv_leaves::test_models::{self, Shape},
    unified_test_rig::{POOL, Rig, Row},
};

fn rig() -> Rig {
    Rig::of_shape(Shape::default())
}

fn no_sampling_inputs<'a>(
    batch_size: usize,
    k: usize,
    drafts: &'a SmallVec<[SmallVec<[i64; 4]>; 32]>,
    sampling: &'a SpecSamplingParams,
) -> RuntimeSpecInputs<'a> {
    RuntimeSpecInputs {
        batch_size,
        draft_width: k,
        next_draft_width: k,
        draft_tokens: drafts,
        sampling,
    }
}

#[test]
fn spec_kv_metadata_uses_verify_width_and_the_managers_lut() {
    let mut r = rig();
    let batch = r.batch(&[Row::decode(1, 127), Row::decode(2, 130)]);
    let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> =
        smallvec![smallvec![11, 12, 13], smallvec![21, 22, 23]];
    let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch);
    let inputs = no_sampling_inputs(2, 3, &drafts, &sampling);
    let kv = r.kv.clone();
    let src = KvSrc::new(&kv);

    let meta = make_spec_kv_metadata(&batch, &inputs, src, 0);

    assert_eq!(meta.target_width, 4);
    assert_eq!(meta.absolute_max_cache_len, 137);
    assert_eq!(meta.max_lengths, vec![4, 137]);
    assert_eq!(meta.cache_lengths, vec![127, 130]);
    // One width for every group, the manager's: no per-batch padding.
    let width = kv.lut_width();
    assert_eq!(meta.lut_width, width);
    let step = batch.kv_step(0).unwrap();
    assert_eq!(step.lut_width as usize, width);
    assert_eq!(meta.lookup_table.len(), 2 * width);
    assert_eq!(
        meta.lookup_table,
        step.lut_of(kv.group_leaf(0)).unwrap().rows,
        "the table is the manager's, padded rows and all"
    );
    let np = batch.kv_inputs.per_group_dispatch_metadata[0][2];
    let shape = spec_capture_key(&batch, 2, src).expect("one record per group");
    assert_eq!(
        spec_group_dispatch(src, &batch, &inputs, &shape, &meta, 0),
        (vec![2, 4, np, 137], vec![2, 3, np, 137]),
    );
}

/// For a multi-group model (Gemma-4: windowed plus global), each KV group's
/// spec lookup table must be its own leaf's: its own page-ID space and its own
/// padding, never group 0's. Regression guard for the per-class split: the
/// windowed group once received class-0 page ids indexing its window-sized
/// `kv_blocks` tensor (out of bounds, wrong KV).
#[test]
fn spec_kv_metadata_lut_is_per_leaf_for_a_multi_group_model() {
    let mut r = rig();
    // 160 tokens: the windowed group (64) has dropped its oldest pages, the
    // full group keeps them all, so the two tables differ.
    let batch = r.batch(&[Row::decode(1, 159)]);
    let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = smallvec![smallvec![11, 12, 13]];
    let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch);
    let inputs = no_sampling_inputs(1, 3, &drafts, &sampling);
    let kv = r.kv.clone();
    let step = batch.kv_step(0).unwrap();
    let g0 = make_spec_kv_metadata(&batch, &inputs, KvSrc::new(&kv), 0);
    let g1 = make_spec_kv_metadata(&batch, &inputs, KvSrc::new(&kv), 1);
    assert_eq!(g0.lookup_table, step.lut_of(kv.group_leaf(0)).unwrap().rows);
    assert_eq!(g1.lookup_table, step.lut_of(kv.group_leaf(1)).unwrap().rows);
    assert_ne!(g0.lookup_table, g1.lookup_table);
    // Both are padded past the request's pages with the null page.
    let used = 10usize;
    let null = kv.bindings()[usize::from(kv.group_leaf(1).0)].null_id;
    assert!(g1.lookup_table[used..].iter().all(|&p| p == null));
}

fn bytes_of_u64(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn bytes_of_i64(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn bytes_of_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

/// A decode batch over four rows whose per-row sampling comes from `rows`.
fn spec_batch_with_sampling(r: &mut Rig, rows: &[SamplerConfig]) -> ReadyBatch {
    let spec: Vec<Row> = (0..rows.len())
        .map(|i| Row::decode(i as u64 + 1, 100 + i))
        .collect();
    let mut batch = r.batch(&spec);
    for (i, s) in rows.iter().enumerate() {
        batch.sequences[i].sampling = s.clone();
    }
    batch
}

/// The replay-input half of captured spec: a capture-shaped `SpecInputMap`
/// refreshed by `update_in_place` must carry every row's REAL sampling params
/// (mixed greedy and non-greedy rows, distinct seeds, a per-row `top_k` under
/// the FI kernel's dispatch threshold, one above the default, and a
/// restrictive `top_p`) into the exact buffers the captured graph reads, with
/// the scalar extrema recomputed.
#[test]
fn update_in_place_refreshes_mixed_row_sampling_for_replay() {
    let mut r = rig();
    let mut exec = GemmaMtpSpecStepExecutor::new_unavailable();
    exec.vocab_size = 64;
    exec.sampleable = SampleableMask::new(64, 64);
    exec.hidden_size = 8;
    exec.completion_flag = Some(0x1000);
    exec.ensure_signal_buffers(&mut r.rt);
    let kv = r.kv.clone();

    // Capture-time batch: warmup's synthetic non-greedy rows.
    let warm_rows = vec![
        SamplerConfig {
            temperature: 1.0,
            ..Default::default()
        };
        4
    ];
    let capture_batch = spec_batch_with_sampling(&mut r, &warm_rows);
    let k = 2;
    let capture_sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&capture_batch);
    let capture_drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> =
        (0..4).map(|_| smallvec![0, 0]).collect();
    let capture_inputs = no_sampling_inputs(4, k, &capture_drafts, &capture_sampling);
    let (mut map, _sent) = build_spec_input_map(
        &mut exec,
        &capture_inputs,
        &capture_batch,
        &mut r.rt,
        KvSrc::new(&kv),
        0,
        DeviceBacking::Stable,
    );
    let wired_at_capture: Vec<_> = r.rt.wire_slot_calls();

    // Register geometry for every captured tensor so the refresh's shape
    // guards (and the fake's payload recording) can see it.
    for c in r.rt.alloc_calls() {
        let n = usize::try_from(c.shape.iter().product::<i64>().max(1)).unwrap();
        r.rt.set_tensor_meta(
            c.id,
            FakeTensorMeta {
                dtype: c.dtype,
                num_elements: n,
                data: Vec::new(),
            },
        );
    }

    // Replay batch: same shapes, real mixed rows.
    let mixed_rows = vec![
        // Greedy row: temperature 0 must resolve to effective top_k 1.
        SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.0,
            top_k: 50_000,
            top_p: 1.0,
            min_p: 0.0,
            seed: 101,
            thinking_temperature: None,
        },
        // Below the FI kernel's dispatch threshold (top_k < 10).
        SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.8,
            top_k: 5,
            top_p: 1.0,
            min_p: 0.0,
            seed: 202,
            thinking_temperature: None,
        },
        // Above the 50_000 default the capture rows carried.
        SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 1.0,
            top_k: 60_000,
            top_p: 1.0,
            min_p: 0.0,
            seed: 303,
            thinking_temperature: None,
        },
        // Restrictive top_p.
        SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.3,
            min_p: 0.0,
            seed: 404,
            thinking_temperature: None,
        },
    ];
    let replay_batch = spec_batch_with_sampling(&mut r, &mixed_rows);
    let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&replay_batch);
    assert_eq!(&sampling.per_row_top_k[..], [1, 5, 60_000, 40]);
    assert_eq!(&sampling.per_row_seed[..], [101, 202, 303, 404]);
    assert_eq!(sampling.max_k, 60_000);
    assert_eq!(sampling.min_top_p, 0.3);

    let replay_drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> =
        (0..4).map(|r| smallvec![100 + r, 200 + r]).collect();
    let replay_inputs = no_sampling_inputs(4, k, &replay_drafts, &sampling);
    let sampleable = SampleableMask::new(64, 64);
    let copies_before = r.rt.range_copy_calls().len();
    let _sent = map.update_in_place(
        &replay_inputs,
        &replay_batch,
        &mut r.rt,
        KvSrc::new(&kv),
        &sampleable,
    );
    assert!(
        r.rt.range_copy_calls().len() > copies_before,
        "the refresh copies"
    );

    // Each captured per-row tensor was refreshed IN PLACE (the same view the
    // capture wired) from the replay rows' own values.
    let refreshed = |id: SpecInput| {
        let view = map.stager.staged_view(id, 0).expect("staged");
        let id_of = (view.as_ptr() as usize >> 3) as u32;
        assert!(
            wired_at_capture.iter().any(|w| w.tensor_id == Some(id_of)),
            "{id:?} is the tensor the capture wired"
        );
        r.rt.device_bytes(view)
    };

    assert_eq!(
        refreshed(SpecInput::Seed),
        bytes_of_u64(&[101, 202, 303, 404])
    );
    assert_eq!(
        refreshed(SpecInput::Temperature),
        bytes_of_f32(&[0.0, 0.8, 1.0, 0.7])
    );
    assert_eq!(
        refreshed(SpecInput::TopK),
        bytes_of_i64(&[1, 5, 60_000, 40])
    );
    assert_eq!(
        refreshed(SpecInput::TopP),
        bytes_of_f32(&[1.0, 1.0, 1.0, 0.3])
    );

    // Fresh tokens and drafts rode the same refresh.
    let tokens = refreshed(SpecInput::Tokens);
    assert_eq!(tokens[..16], bytes_of_i64(&[10, 11]));
    assert_eq!(
        refreshed(SpecInput::DraftTokens),
        bytes_of_i64(&[100, 200, 101, 201, 102, 202, 103, 203])
    );

    // The rank-0 extrema the kernel dispatch reads were recomputed from the
    // replay rows, not left at the capture rows' values.
    assert_eq!(map.i64_buffers[map.slots.max_k_cpu][0], 60_000);
    assert_eq!(map.f32_buffers[map.slots.min_top_p_cpu][0], 0.3);

    // The refresh restaged each group's own table from the replay step.
    let step = replay_batch.kv_step(0).unwrap();
    for g in 0..2 {
        let rows = &step.lut_of(kv.group_leaf(g)).unwrap().rows;
        let want: Vec<u8> = rows.iter().flat_map(|v| v.to_ne_bytes()).collect();
        assert_eq!(
            refreshed(SpecInput::LookupTable(g)),
            want,
            "group {g}'s table is restaged"
        );
        assert_eq!(
            &replay_batch.kv_inputs.classes[g].lookup_table[..],
            &rows[..]
        );
    }
}

/// The eager overlap retire waits on an event recorded before its forward
/// reached a stream and awaits only the forward's submission, so a missing
/// output fails it with no device sync and before the D2H copy that would
/// have waited for the forward. The driver's retire-error sync covers it.
#[test]
fn a_failed_eager_retire_returns_before_its_forward_finished() {
    let mut r = rig();
    r.rt = std::mem::take(&mut r.rt).with_execute_recording();
    let mut exec = GemmaMtpSpecStepExecutor::new_unavailable();
    exec.compiled_handle = Some(CompiledModelHandle::test_sentinel(1));
    exec.model_handle = Some(ModelHandle::test_sentinel(2));
    exec.vocab_size = 64;
    exec.sampleable = SampleableMask::new(64, 64);
    exec.hidden_size = 8;
    // The graph's host-wait gate pointer; never dereferenced by the fake.
    exec.completion_flag = Some(0x1000);
    assert!(exec.set_unified_kv(r.kv.clone()));
    let batch = spec_batch_with_sampling(&mut r, &[SamplerConfig::default()]);
    let inputs = SpecStepInputs {
        batch_size: 1,
        k: 2,
        next_k: 2,
        draft_tokens: smallvec![smallvec![0, 0]],
        sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch),
        per_row: None,
    };
    let helper = ModelHandle::test_sentinel(3);
    let helpers = SpecOverlapHelpers {
        update_cache_lengths: &helper,
        realize_spec_tokens: &helper,
        realize_drafts: &helper,
        spec_realize_inplace: None,
    };

    let inflight = exec
        .launch_overlap_with(&inputs, &batch, &mut r.rt, &helpers, None, &[])
        .map(|(inflight, replayed)| {
            assert!(!replayed, "the eager launch reports the eager branch");
            inflight
        })
        .expect("the eager launch submits its forward");
    assert!(exec.retire_overlap(&mut r.rt, inflight).is_err());
    assert_eq!(r.rt.copy_tensor_to_host_calls(), 0);
    assert_eq!(r.rt.synchronize_devices_calls(), 0);
    assert_eq!(
        r.rt.execution_order(),
        ["execute", "record", "synchronize", "await"]
    );
}

/// Warmup builds a partition run's graph at the run's last decode length, but
/// a verify row's `k + 1` query tokens key it `k` lengths earlier, so the
/// run's last fed verify reaches one past a capture built without the fed
/// margin. A capture built for fed steps covers it; a synchronous engine's is
/// built at the host's lengths.
#[test]
fn the_last_fed_verify_of_a_partition_run_replays_its_capture() {
    let k = 3;
    let cfg = Config {
        max_batch_size: 4,
        max_seq_len: 2048,
        ..Config::default()
    };
    let model = test_models::model(Shape::default());
    // Warmup builds the one-partition run's graph at the top the planner
    // reports for the run. A verify keys at `cache + k + 1`, so the run's
    // last verify is cached at `top - k`.
    let top = engine_kv::CaptureGeometry::from_registry(&cfg, &model)
        .reachable_partition_shapes(FakeBridge::SM_COUNT, 2)[0]
        .max_cache_length;
    let verify_at = |r: &mut Rig, cache: usize| {
        let mut b = r.batch(&[Row::verify(1, cache, k + 1), Row::verify(2, cache, k + 1)]);
        b.tokens.clear();
        for s in &mut b.sequences {
            s.active_tokens.truncate(1);
            b.tokens.push(s.active_tokens[0]);
        }
        b
    };
    for fed in [false, true] {
        let mut r = Rig::of(&cfg, &model, POOL);
        r.rt = std::mem::take(&mut r.rt)
            .with_graph_recording()
            .with_completion_flags();
        let mut exec = GemmaMtpSpecStepExecutor::new_unavailable();
        exec.compiled_handle = Some(CompiledModelHandle::test_sentinel(1));
        exec.model_handle = Some(ModelHandle::test_sentinel(2));
        exec.vocab_size = 64;
        exec.sampleable = SampleableMask::new(64, 64);
        exec.hidden_size = 8;
        exec.capture_for_fed_steps(fed);
        let kv = r.kv.clone();
        let capture = r.batch(&[Row::decode(10, top), Row::decode(11, 1)]);
        let last = verify_at(&mut r, top - k);
        let past = verify_at(&mut r, top - k + 1);
        let key = spec_capture_key(&capture, 2, KvSrc::new(&kv)).expect("keyed");
        assert_eq!(
            spec_capture_key(&last, 2, KvSrc::new(&kv)),
            Some(key.clone())
        );
        assert_ne!(
            spec_capture_key(&past, 2, KvSrc::new(&kv)),
            Some(key.clone())
        );
        assert!(
            exec.warmup_spec_capture(&mut r.rt, KvSrc::new(&kv), &capture, k)
                .engaged()
        );
        // Built at `top` cached, 1 + k verified and k drafted, plus the fed
        // margin: past the `top + 2k + 2` the run's last fed verify reaches.
        let margin = if fed { k + 1 } else { 0 };
        let built = u32::try_from(top + 1 + 2 * k + margin).expect("fits u32");
        let map = &exec.captured_specs[0].payload.persistent_map;
        for g in &map.slots.kv_groups {
            assert_eq!(map.u32_buffers[g.max_lengths_cpu][1], built);
            assert_eq!(map.i64_buffers[g.target_dispatch_cpu][3], i64::from(built));
            assert_eq!(map.i64_buffers[g.draft_dispatch_cpu][3], i64::from(built));
        }
        let reach = GemmaMtpSpecStepExecutor::overlap_replay_reach(&last, k);
        assert_eq!(
            exec.replay_index(&last, k, key.clone(), reach).is_some(),
            fed,
            "fed captures: {fed}"
        );
    }
}

/// A capture that fails inside the record leaves no graph under its key
/// (the runtime records a key only once its capture succeeds), so the
/// retry captures under the same key and the store holds only that one.
#[test]
fn a_retry_after_a_failed_capture_reuses_its_key() {
    let mut r = rig();
    r.rt = std::mem::take(&mut r.rt)
        .with_graph_recording()
        .with_completion_flags();
    let mut exec = GemmaMtpSpecStepExecutor::new_unavailable();
    exec.compiled_handle = Some(CompiledModelHandle::test_sentinel(1));
    exec.model_handle = Some(ModelHandle::test_sentinel(2));
    exec.vocab_size = 64;
    exec.sampleable = SampleableMask::new(64, 64);
    exec.hidden_size = 8;
    let kv = r.kv.clone();
    let capture = r.batch(&[Row::decode(10, 127), Row::decode(11, 1)]);
    r.rt.fail_next_captures(1);
    assert!(
        !exec
            .warmup_spec_capture(&mut r.rt, KvSrc::new(&kv), &capture, 3)
            .engaged()
    );
    assert!(
        exec.warmup_spec_capture(&mut r.rt, KvSrc::new(&kv), &capture, 3)
            .engaged()
    );
    assert_eq!(exec.spec_captured_count(), 1);
    let calls = r.rt.graph_calls();
    assert_eq!(calls.len(), 2);
    assert_eq!((calls[0].0, calls[1].0), ("capture_failed", "capture"));
    assert_eq!(
        calls[0].1, calls[1].1,
        "the retry takes the failed attempt's key"
    );
}

/// The generic MTP adapter under the shared mixed verify suite, on `devices`
/// tensor-parallel devices: over the test model's own pages and window, or with
/// `entry_layout` over [`dense`]'s KV layout.
struct Tp {
    devices: usize,
    entry_layout: bool,
}

/// A sliding and a full group on 128-token pages, drafting with the generic
/// MTP adapter, which verifies in mixed batches.
fn dense() -> engine_core::ModelParams {
    engine_core::ModelParams {
        mtp_drafter: engine_core::model_registry::MtpDrafter::Generic,
        spec_mixed_verify: &[engine_core::SpecAlgorithm::Mtp],
        ..engine_core::test_models::windowed_full_hybrid()
    }
}

const TP1: Tp = Tp {
    devices: 1,
    entry_layout: false,
};
const TP2: Tp = Tp { devices: 2, ..TP1 };
const TP4: Tp = Tp { devices: 4, ..TP1 };
const DENSE_TP1: Tp = Tp {
    entry_layout: true,
    ..TP1
};
const DENSE_TP2: Tp = Tp {
    entry_layout: true,
    ..TP2
};
const DENSE_TP4: Tp = Tp {
    entry_layout: true,
    ..TP4
};
const DENSE_TP8: Tp = Tp {
    devices: 8,
    ..DENSE_TP1
};
const DENSE_TP16: Tp = Tp {
    devices: 16,
    ..DENSE_TP1
};

/// Pool bytes that seat the suite's rows at [`dense`]'s page size; the fake
/// bridge backs only the bytes a test writes.
const ENTRY_POOL: u64 = 4 << 30;

impl Tp {
    fn model(&self) -> engine_core::ModelParams {
        if self.entry_layout {
            dense()
        } else {
            test_models::model(Shape::default())
        }
    }
}

impl crate::mixed_verify_conformance::Fixture for Tp {
    type Adapter = GemmaMtpSpecStepExecutor;

    fn entry(&self) -> &'static str {
        engine_core::test_models::WINDOWED_FULL_HYBRID
    }

    fn model(&self) -> engine_core::ModelParams {
        dense()
    }

    fn k(&self) -> usize {
        3
    }

    fn replicas(&self) -> u32 {
        1
    }

    fn build(&self) -> (Self::Adapter, Rig) {
        let config = Config {
            device_ordinals: (0..self.devices).collect(),
            ..test_models::config(Shape::default())
        };
        let pool = if self.entry_layout { ENTRY_POOL } else { POOL };
        let mut r = Rig::of(&config, &self.model(), pool);
        r.rt = std::mem::take(&mut r.rt)
            .with_execute_recording()
            .with_graph_recording()
            .with_completion_flags();
        let mut exec = GemmaMtpSpecStepExecutor::new_unavailable();
        exec.compiled_handle = Some(CompiledModelHandle::test_sentinel(1));
        exec.model_handle = Some(ModelHandle::test_sentinel(2));
        exec.vocab_size = 64;
        exec.sampleable = SampleableMask::new(64, 64);
        exec.hidden_size = 8;
        exec.n_devices = self.devices;
        assert!(exec.set_unified_kv(r.kv.clone()));
        (exec, r)
    }

    fn serve_outputs(&self, rt: &FakeBridge, rows: usize) {
        for (name, id, values) in [
            ("output0", 7001, vec![1_i64; rows]),
            ("output1", 7002, vec![41; rows]),
            ("output2", 7003, vec![7; rows * 3]),
        ] {
            rt.set_map_lookup(name, id);
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype: Dtype::Int64,
                    num_elements: values.len(),
                    data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                },
            );
        }
    }

    fn syncs_before_a_mixed_step(&self) -> usize {
        0
    }

    fn launch_mapping(&self) -> Option<&'static [i64]> {
        Some(&[])
    }

    fn launches(&self, exec: &Self::Adapter) -> usize {
        exec.readback_parity
    }

    fn trace_graph_key(&self, exec: &Self::Adapter, key: u64) -> u64 {
        exec.captured_specs
            .iter()
            .find(|c| c.graph == key)
            .map_or(key, |c| legacy_packed_key(&c.shape.shape))
    }
}

/// The key a shape packed to before graph keys were minted per capture:
/// `[rows: 16 bits][group0 count: 8 bits]...`, one 8-bit field per group from
/// the low byte. The goldens below were recorded over it.
fn legacy_packed_key(shape: &SpecShape) -> u64 {
    shape
        .partitions
        .as_slice()
        .iter()
        .enumerate()
        .fold((shape.rows as u64) << 48, |key, (group, &count)| {
            key | ((count as u64) << (group * 8))
        })
}

/// Expands the suite for each layout.
macro_rules! suite_layouts {
    ($($module:ident: $layout:ident),+ $(,)?) => {
        $(
            mod $module {
                use super::$layout;

                crate::mixed_verify_conformance::mixed_verify_conformance!(
                    $layout;
                    takes_prompt_chunks_and_refuses_other_shapes,
                    a_mixed_step_runs_eager,
                    a_synchronous_mixed_step_keeps_the_launch_state,
                );
            }
        )+
    };
}

suite_layouts!(
    conformance_tp1: TP1,
    conformance_tp2: TP2,
    conformance_tp4: TP4,
    conformance_dense_tp1: DENSE_TP1,
    conformance_dense_tp2: DENSE_TP2,
    conformance_dense_tp4: DENSE_TP4,
    conformance_dense_tp8: DENSE_TP8,
    conformance_dense_tp16: DENSE_TP16,
);

/// A graph that declares the mixed-step split takes the record as the last
/// input of every KV shard; an older graph has no such slot.
#[test]
fn the_split_record_is_wired_only_when_the_graph_declares_it() {
    for declared in [false, true] {
        let mut r = rig();
        let mut exec = GemmaMtpSpecStepExecutor::new_unavailable();
        exec.set_kv_mixed_step_split(declared);
        exec.vocab_size = 64;
        exec.sampleable = SampleableMask::new(64, 64);
        exec.hidden_size = 8;
        exec.completion_flag = Some(0x1000);
        exec.ensure_signal_buffers(&mut r.rt);
        let kv = r.kv.clone();
        let batch = r.batch(&[Row::decode(1, 127)]);
        let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = smallvec![smallvec![11, 12, 13]];
        let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch);
        let inputs = no_sampling_inputs(1, 3, &drafts, &sampling);
        let (_map, _sent) = build_spec_input_map(
            &mut exec,
            &inputs,
            &batch,
            &mut r.rt,
            KvSrc::new(&kv),
            0,
            DeviceBacking::Fresh,
        );

        let layout = exec.slot_layout(1);
        let records: Vec<usize> =
            r.rt.wire_scalar_slot_calls()
                .into_iter()
                .filter(|c| c.shape == MIXED_STEP_SPLIT_SHAPE && c.dtype == Dtype::Uint32)
                .map(|c| c.slot_idx)
                .collect();
        if declared {
            assert_eq!(
                records,
                vec![
                    layout.mixed_step_split_slot(0, 0),
                    layout.mixed_step_split_slot(1, 0)
                ],
            );
        } else {
            assert!(records.is_empty(), "an old graph has no record slot");
        }
    }
}

/// Runs `with` over a warmup claim of `rows` rows reaching `cache`, then
/// releases it.
fn claimed<T>(
    r: &mut Rig,
    rows: usize,
    cache: usize,
    with: impl FnOnce(&mut Rig, &ReadyBatch) -> T,
) -> T {
    let (batch, held) =
        crate::executor::claim_spec_capture_batch(&r.kv, rows, cache).expect("the pool holds it");
    r.kv.apply_step_ops(&mut r.rt, &batch.kv_steps);
    let out = with(r, &batch);
    crate::unified_warmup::release(&r.kv, &held);
    out
}

/// Golden lookup, recorded at `0d905e03adf` before the Gemma MTP capture
/// policy moves onto the capture manager (DISTINF-814): captures warmed at
/// five shapes over [`dense`]'s KV layout, two of them one key, with
/// fed captures off and on, then the lookup of every batch of 1 to 4 rows at
/// five cache lengths and two draft widths, at the synchronous and the
/// overlap reach. Each capture is recorded by its shape's old packed key
/// ([`legacy_packed_key`]), since its graph key is now minted.
#[test]
fn golden_lookup_matches_main() {
    use crate::mixed_verify_conformance::Fixture;
    let mut actual = Vec::new();
    for fed in [false, true] {
        let (mut exec, mut r) = DENSE_TP1.build();
        exec.capture_for_fed_steps(fed);
        let mut warmed = Vec::new();
        for (rows, cache) in [(1, 16), (2, 40), (4, 16), (4, 30), (3, 200)] {
            warmed.push(claimed(&mut r, rows, cache, |r, batch| {
                RuntimeSpecStepExecutor::warmup_spec_capture(&mut exec, &mut r.rt, batch, 3)
                    .engaged()
            }));
        }
        let mut found = Vec::new();
        for rows in 1..=4 {
            for cache in [8, 16, 40, 120, 250] {
                claimed(&mut r, rows, cache, |r, batch| {
                    for k in [1, 3] {
                        let key = spec_capture_key(batch, rows, KvSrc::new(&r.kv)).expect("keyed");
                        let sync = spec_absolute_max_cache_len(batch, k, k);
                        let overlap = GemmaMtpSpecStepExecutor::overlap_replay_reach(batch, k);
                        let at = |reach| {
                            exec.replay_index(batch, k, key.clone(), reach)
                                .map_or(0, |i| i + 1)
                        };
                        found.push((rows * 10_000 + cache * 10 + k, at(sync) * 100 + at(overlap)));
                    }
                });
            }
        }
        let keys: Vec<(usize, usize)> = exec
            .captured_specs
            .iter()
            .map(|c| {
                (
                    legacy_packed_key(&c.shape.shape) as usize,
                    c.shape.reach as usize,
                )
            })
            .collect();
        actual.push((
            warmed,
            (keys.len(), crate::dp_spec::target_fingerprint(&keys)),
            (found.len(), crate::dp_spec::target_fingerprint(&found)),
        ));
    }
    assert_eq!(
        actual,
        [
            (
                vec![true; 5],
                (4, 0x1d7f_b8d7_6ab5_f90d),
                (40, 0xd7a3_4ea0_7f8f_a07f),
            ),
            (
                vec![true; 5],
                (4, 0xb948_dffa_57d3_e3e5),
                (40, 0x7e4e_cf5c_83a1_52c7),
            ),
        ],
        "{actual:?}"
    );
}

/// Golden retention, recorded at `0d905e03adf` before the Gemma MTP capture
/// policy moves onto the capture manager (DISTINF-814): warmup captures, a
/// refused capture and its retry, a re-offered shape, then synchronous and
/// overlapped steps that replay or miss, with fed captures off and on.
/// Captures are boot only: nothing is released and nothing a serving step
/// misses is captured. Graph calls are recorded by the captured shape's old
/// packed key ([`legacy_packed_key`]), since graph keys are now minted.
#[test]
fn golden_retention_trace_matches_main() {
    use crate::mixed_verify_conformance::{CaptureScript::*, CaptureTrace, capture_trace};
    let script = [
        Warm(1, 16),
        Warm(2, 16),
        Refused(4, 16),
        Warm(2, 16),
        Warm(1, 200),
        Serve(1, 16),
        Serve(2, 10),
        Serve(3, 16),
        Serve(2, 100),
        Overlap(1, 12),
        Overlap(2, 16),
        Serve(4, 16),
        Overlap(4, 220),
        Serve(1, 16),
    ];
    let traces: Vec<_> = [false, true]
        .into_iter()
        .map(|fed| capture_trace(&DENSE_TP1, |exec| exec.capture_for_fed_steps(fed), &script))
        .collect();
    let summaries: Vec<_> = traces.iter().map(CaptureTrace::summary).collect();
    assert_eq!(
        summaries,
        [
            [
                (10, 0x2062_3af7_568b_9fd3),
                (6, 0x28b2_ed97_567a_2745),
                (12, 0xfc64_4102_0165_8965),
                (3, 0),
            ],
            [
                (12, 0x921c_858b_7a7d_1693),
                (6, 0x28b2_ed97_567a_2745),
                (12, 0x21ee_66ff_3b9e_f1a5),
                (3, 0),
            ],
        ],
        "{traces:?}"
    );
}

/// Identity over [`dense`]'s KV layout, at TP1 and TP2: each claim's shape is
/// the fixed-index read the packed key took (so it packs to the same value),
/// and the runtime graph keys a warmup records are minted under the adapter's
/// tag, one per capture, and are the keys its replays name.
#[test]
fn dense_keys_match_the_packed_rule_and_graph_keys_are_minted() {
    use crate::mixed_verify_conformance::{Fixture, verify_inputs};

    let k = 3;
    for layout in [DENSE_TP1, DENSE_TP2] {
        let (mut exec, _) = layout.build();
        // The fixture's 256-token bound keeps every count at one; this one
        // reaches the lengths where the split-K counts move.
        let config = Config {
            device_ordinals: (0..layout.devices).collect(),
            max_batch_size: 8,
            max_seq_len: 8192,
            ..Config::default()
        };
        let mut r = Rig::of(&config, &layout.model(), 16 << 30);
        r.rt = std::mem::take(&mut r.rt)
            .with_execute_recording()
            .with_graph_recording()
            .with_completion_flags();
        assert!(exec.set_unified_kv(r.kv.clone()));
        let mut moved = std::collections::BTreeSet::new();
        for rows in 1..=8 {
            for cache in [1, 16, 200, 511, 512, 2047, 4000, 8000] {
                claimed(&mut r, rows, cache, |r, batch| {
                    let src = KvSrc::new(&r.kv);
                    let shape = spec_capture_key(batch, rows, src).expect("keyed");
                    let packed = batch
                        .kv_inputs
                        .per_group_dispatch_metadata
                        .iter()
                        .enumerate()
                        .fold((rows as u64) << 48, |key, (group, record)| {
                            let count = record.get(2).copied().unwrap_or(1).max(1);
                            key | (u64::try_from(count).expect("a count is positive")
                                << (group * 8))
                        });
                    assert_eq!(legacy_packed_key(&shape), packed, "{rows} rows at {cache}");
                    moved.insert(shape.partitions.as_slice().to_vec());
                });
            }
        }

        assert!(
            moved.len() > 2,
            "the claims reach several split-K counts: {moved:?}"
        );
        for (rows, cache) in [(1, 16), (2, 40), (4, 16)] {
            claimed(&mut r, rows, cache, |r, batch| {
                assert!(
                    RuntimeSpecStepExecutor::warmup_spec_capture(&mut exec, &mut r.rt, batch, k)
                        .engaged()
                );
            });
        }
        let graphs: Vec<u64> = exec.captured_specs.iter().map(|c| c.graph).collect();
        assert_eq!(
            graphs,
            (1..=3)
                .map(|n| GEMMA_MTP_CAPTURE_KEY_TAG | n)
                .collect::<Vec<_>>()
        );
        let (mut batch, held) =
            crate::executor::claim_spec_capture_batch(&r.kv, 2, 40).expect("the pool holds it");
        r.kv.apply_step_ops(&mut r.rt, &batch.kv_steps);
        let spec = verify_inputs(&mut batch, k, k);
        layout.serve_outputs(&r.rt, 2);
        let outputs = exec
            .execute_step(&spec, &batch, &mut r.rt)
            .expect("a decode step runs");
        assert!(
            outputs.replayed_captured,
            "the replaying step reports the replay branch"
        );
        crate::unified_warmup::release(&r.kv, &held);
        assert_eq!(
            r.rt.graph_calls().last(),
            Some(&("replay", GEMMA_MTP_CAPTURE_KEY_TAG | 2)),
            "the replay names the graph its shape was captured under"
        );
    }
}

/// A cache that adds a fed margin of its own would bake the bound past the
/// reach the adapter stages and its replay gate compares against, so the
/// boot refuses it rather than panicking on a later step.
#[test]
fn an_armed_fed_margin_is_refused_at_boot() {
    let r = rig();
    let mut exec = GemmaMtpSpecStepExecutor::new_unavailable();
    r.kv.cache().set_fed_margin(4);
    assert!(!exec.set_unified_kv(r.kv.clone()));
    r.kv.cache().set_fed_margin(0);
    assert!(exec.set_unified_kv(r.kv.clone()));
}

/// A batch that keys no shape — here one whose second group lost its
/// dispatch record — still stages its eager step rather than failing: the
/// group with a record stages that record's count, the other a single-CTA
/// launch.
#[test]
fn a_batch_that_keys_no_shape_stages_its_eager_step() {
    let mut r = rig();
    let mut exec = GemmaMtpSpecStepExecutor::new_unavailable();
    exec.vocab_size = 64;
    exec.sampleable = SampleableMask::new(64, 64);
    exec.hidden_size = 8;
    exec.completion_flag = Some(0x1000);
    exec.ensure_signal_buffers(&mut r.rt);
    let kv = r.kv.clone();
    let mut batch = r.batch(&[Row::decode(1, 127), Row::decode(2, 130)]);
    batch.kv_inputs.per_group_dispatch_metadata.truncate(1);
    let np = batch.kv_inputs.per_group_dispatch_metadata[0][2];
    assert_eq!(spec_capture_key(&batch, 2, KvSrc::new(&kv)), None);
    let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> =
        smallvec![smallvec![11, 12, 13], smallvec![21, 22, 23]];
    let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch);
    let inputs = no_sampling_inputs(2, 3, &drafts, &sampling);
    let (map, _) = build_spec_input_map(
        &mut exec,
        &inputs,
        &batch,
        &mut r.rt,
        KvSrc::new(&kv),
        0,
        DeviceBacking::Fresh,
    );
    let staged: Vec<i64> = map
        .slots
        .kv_groups
        .iter()
        .map(|g| map.i64_buffers[g.target_dispatch_cpu][2])
        .collect();
    assert_eq!(staged, [np, 1]);
}
