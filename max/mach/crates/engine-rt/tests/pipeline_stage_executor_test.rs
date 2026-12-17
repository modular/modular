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

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use engine_core::{
    Config, Dtype, ExtraInputKind, ExtraInputSpec, InputSlotMap, KVCacheConfig, KvStorage,
    ModelHandle, ModelParams, PageCaching, ReadyBatch, RuntimeBridge, SampledToken, Sampler,
    SamplerConfig, TensorHandle, TensorMapHandle,
    test_util::{FakeBridge, FakeTensorMeta},
};
use engine_kv::UnifiedKvCache;
use engine_proto::v1::PipelineSampling;
use engine_rt::{
    BoundaryTensorShape, PipelineStageExecutor, PipelineStageKind, PipelineStageOutput,
    kv_leaves::UnifiedKv,
};
use smallvec::{SmallVec, smallvec};

struct CountingSampler(Arc<AtomicUsize>);

impl Sampler for CountingSampler {
    fn sample(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) -> SmallVec<[SampledToken; 32]> {
        self.0.fetch_add(1, Ordering::SeqCst);
        assert!(!rt.get_tensor_from_map(output, "output0").is_null());
        smallvec![SampledToken::new(9); batch.batch_size()]
    }
}

fn setup() -> (Config, ModelParams, FakeBridge, UnifiedKv) {
    let config = Config {
        max_batch_size: 4,
        max_seq_len: 64,
        enable_graph_capture: false,
        overlap_enabled: false,
        ..Config::default()
    };
    let model = ModelParams {
        hidden_size: 8,
        page_size: 16,
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 4,
            head_dim: 32,
            ..KVCacheConfig::default()
        }],
        input_slots: InputSlotMap {
            tokens: 0,
            return_n_logits: 1,
            row_offsets: 2,
            kv_cache_group_start: smallvec![3],
            ..InputSlotMap::default()
        },
        ..ModelParams::default()
    };
    let mut rt = FakeBridge::new().with_execute_recording();
    let kv = stage_kv(&config, &model, &mut rt);
    (config, model, rt, kv)
}

/// The stage model of a stage after the first, which takes the activation
/// after its other inputs.
fn receiving(mut model: ModelParams) -> ModelParams {
    model.input_slots.extra_inputs.push(ExtraInputSpec {
        name: "pipeline_stage_value",
        kind: ExtraInputKind::PipelineStageValue,
    });
    model
}

/// The stage's arena the way a stage builds it: its own plan at the agreed M.
fn stage_kv(config: &Config, model: &ModelParams, rt: &mut FakeBridge) -> UnifiedKv {
    let cache = UnifiedKvCache::new_agreed(config, model, 1 << 26, None, 8, FakeBridge::SM_COUNT)
        .expect("stage plan");
    cache.allocate(rt).expect("the fake arena allocates");
    UnifiedKv::new(cache)
}

/// A one-row, two-token batch over pages 1 of the stage's single leaf.
fn batch(kv: &UnifiedKv, model: &ModelParams, prefill: bool) -> ReadyBatch {
    let mut batch = engine_rt::pipeline_plan_to_batch(
        &pipeline_plan(true),
        &engine_rt::StageGeometry::of_model(model),
        kv,
        64,
    )
    .unwrap();
    batch.batch_id = 7;
    batch.sequences[0].is_prefilling = prefill;
    batch
}

fn activation(rt: &FakeBridge, id: u32, dtype: Dtype, elements: usize) -> TensorHandle {
    rt.set_tensor_meta(
        id,
        FakeTensorMeta {
            dtype,
            num_elements: elements,
            data: vec![],
        },
    );
    TensorHandle::test_sentinel(id)
}

/// `n` boundary tensors of the test model's hidden states.
fn hidden(n: usize) -> Vec<BoundaryTensorShape> {
    vec![BoundaryTensorShape::hidden(8); n]
}

#[test]
fn head_returns_all_token_activations_after_fence() {
    let (config, model, mut rt, kv) = setup();
    let mut executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Head,
        ModelHandle::test_sentinel(90),
        None,
        hidden(1),
    )
    .unwrap();
    let expected_output = activation(&rt, 100, Dtype::Bfloat16, 16);
    rt.set_map_lookup("output0", 100);
    let output = executor
        .execute(&mut rt, &batch(&kv, &model, true), &[], false)
        .unwrap();
    let PipelineStageOutput::Activations(output) = output else {
        panic!("activation expected")
    };
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].as_ptr(), expected_output.as_ptr());
    assert_eq!(rt.execution_order(), ["execute", "record", "synchronize"]);
    assert_eq!(rt.execute_model_with_calls()[0].model_id, Some(90));
    assert_eq!(rt.execute_model_with_calls()[0].batch_id, 7);
    assert_eq!(rt.copy_tensor_to_host_calls(), 0);
}

#[test]
fn middle_rewires_bf16_view_on_every_forward() {
    let (config, model, mut rt, kv) = setup();
    let model = receiving(model);
    let mut executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Middle,
        ModelHandle::test_sentinel(90),
        None,
        hidden(1),
    )
    .unwrap();
    let input = activation(&rt, 101, Dtype::Bfloat16, 16);
    let _output = activation(&rt, 100, Dtype::Bfloat16, 16);
    rt.set_map_lookup("output0", 100);
    for _ in 0..2 {
        assert!(matches!(
            executor.execute(
                &mut rt,
                &batch(&kv, &model, true),
                std::slice::from_ref(&input),
                false
            ),
            Ok(PipelineStageOutput::Activations(_))
        ));
    }
    let views: Vec<_> = rt
        .create_view_calls()
        .into_iter()
        .filter(|v| v.src_id == Some(101))
        .collect();
    assert_eq!(views.len(), 2);
    assert!(
        views
            .iter()
            .all(|v| v.new_shape == [2, 8] && v.dtype == Dtype::Bfloat16)
    );
    let boundary_slot = model.input_slots.total_slots(1).unwrap() - 1;
    let wires = rt.wire_slot_calls();
    assert!(views.iter().all(|view| {
        wires
            .iter()
            .any(|wire| wire.slot_idx == boundary_slot && wire.tensor_id == Some(view.view_id))
    }));
    assert_eq!(rt.copy_tensor_to_host_calls(), 0);
}

#[test]
fn a_cut_of_two_tensors_is_wired_and_returned_in_boundary_order() {
    let (config, model, mut rt, kv) = setup();
    let model = receiving(receiving(model));
    let mut executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Middle,
        ModelHandle::test_sentinel(90),
        None,
        hidden(2),
    )
    .unwrap();
    let hidden = activation(&rt, 101, Dtype::Bfloat16, 16);
    let context = activation(&rt, 102, Dtype::Bfloat16, 16);
    let _hidden_out = activation(&rt, 100, Dtype::Bfloat16, 16);
    let _context_out = activation(&rt, 103, Dtype::Bfloat16, 16);
    rt.set_map_lookup("output0", 100);
    rt.set_map_lookup("output1", 103);
    assert!(
        executor
            .execute(
                &mut rt,
                &batch(&kv, &model, true),
                std::slice::from_ref(&hidden),
                false
            )
            .is_err()
    );
    let output = executor
        .execute(
            &mut rt,
            &batch(&kv, &model, true),
            &[hidden, context],
            false,
        )
        .unwrap();
    let PipelineStageOutput::Activations(output) = output else {
        panic!("activations expected")
    };
    let outputs: Vec<_> = output.iter().map(TensorHandle::as_ptr).collect();
    assert_eq!(
        outputs,
        [
            TensorHandle::test_sentinel(100).as_ptr(),
            TensorHandle::test_sentinel(103).as_ptr()
        ]
    );
    let last = model.input_slots.total_slots(1).unwrap() - 1;
    let view_of = |source| {
        rt.create_view_calls()
            .into_iter()
            .find(|v| v.src_id == Some(source))
            .map(|v| v.view_id)
    };
    let wired = |slot| {
        rt.wire_slot_calls()
            .into_iter()
            .find(|w| w.slot_idx == slot)
            .and_then(|w| w.tensor_id)
    };
    assert_eq!(wired(last - 1), view_of(101));
    assert_eq!(wired(last), view_of(102));
}

#[test]
fn a_cut_may_carry_an_int32_tensor_after_the_hidden_states() {
    // A GLM cut carries the last top-k selection's cache rows after the
    // hidden states.
    let (config, model, mut rt, kv) = setup();
    let model = receiving(receiving(model));
    let stage = |rt: &mut FakeBridge, boundary| {
        PipelineStageExecutor::new(
            &config,
            &model,
            rt,
            &kv,
            PipelineStageKind::Middle,
            ModelHandle::test_sentinel(90),
            None,
            boundary,
        )
    };
    let rows = BoundaryTensorShape {
        width: 3,
        dtype: Dtype::Int32,
    };
    // An int32 row travels as two BF16 elements.
    assert_eq!(rows.transport_width(), 6);
    assert!(
        stage(&mut rt, vec![rows, BoundaryTensorShape::hidden(8)]).is_err(),
        "the hidden states lead every cut"
    );
    let mut executor = stage(&mut rt, vec![BoundaryTensorShape::hidden(8), rows]).unwrap();
    let hidden = activation(&rt, 101, Dtype::Bfloat16, 16);
    let _hidden_out = activation(&rt, 100, Dtype::Bfloat16, 16);
    let _rows_out = activation(&rt, 103, Dtype::Int32, 6);
    rt.set_map_lookup("output0", 100);
    rt.set_map_lookup("output1", 103);
    let selection = activation(&rt, 102, Dtype::Int32, 6);
    assert!(matches!(
        executor.execute(
            &mut rt,
            &batch(&kv, &model, true),
            &[hidden, selection],
            false
        ),
        Ok(PipelineStageOutput::Activations(_))
    ));
    let view = rt
        .create_view_calls()
        .into_iter()
        .find(|v| v.src_id == Some(102))
        .unwrap();
    assert_eq!(
        (view.new_shape.as_slice(), view.dtype),
        (&[2, 3][..], Dtype::Int32)
    );
}

#[test]
fn a_stage_graph_must_take_every_tensor_its_cut_carries() {
    let (config, model, mut rt, kv) = setup();
    assert!(
        PipelineStageExecutor::new(
            &config,
            &receiving(model),
            &mut rt,
            &kv,
            PipelineStageKind::Tail,
            ModelHandle::test_sentinel(90),
            Some(Box::new(CountingSampler(Arc::new(AtomicUsize::new(0))))),
            hidden(2),
        )
        .is_err()
    );
}

#[test]
fn tail_skips_non_final_chunks_and_samples_final_chunk_and_decode() {
    let (config, model, mut rt, kv) = setup();
    let model = receiving(model);
    let count = Arc::new(AtomicUsize::new(0));
    let mut executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Tail,
        ModelHandle::test_sentinel(90),
        Some(Box::new(CountingSampler(Arc::clone(&count)))),
        hidden(1),
    )
    .unwrap();
    let input = activation(&rt, 101, Dtype::Bfloat16, 16);
    let _output = activation(&rt, 100, Dtype::Float32, 32);
    rt.set_map_lookup("output0", 100);
    assert!(matches!(
        executor.execute(
            &mut rt,
            &batch(&kv, &model, true),
            std::slice::from_ref(&input),
            false
        ),
        Ok(PipelineStageOutput::PrefillComplete)
    ));
    assert_eq!(count.load(Ordering::SeqCst), 0);
    assert!(matches!(
        executor.execute(
            &mut rt,
            &batch(&kv, &model, true),
            std::slice::from_ref(&input),
            true
        ),
        Ok(PipelineStageOutput::Tokens(_))
    ));
    assert!(matches!(
        executor.execute(
            &mut rt,
            &batch(&kv, &model, false),
            std::slice::from_ref(&input),
            true
        ),
        Ok(PipelineStageOutput::Tokens(_))
    ));
    assert_eq!(count.load(Ordering::SeqCst), 2);
    assert_eq!(rt.execute_model_with_calls().len(), 3);
}

#[test]
fn invalid_boundary_is_rejected_before_forward() {
    let (config, model, mut rt, kv) = setup();
    let model = receiving(model);
    let mut executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Middle,
        ModelHandle::test_sentinel(90),
        None,
        hidden(1),
    )
    .unwrap();
    let wrong_dtype = activation(&rt, 101, Dtype::Float32, 16);
    let wrong_size = activation(&rt, 102, Dtype::Bfloat16, 8);
    let empty: &[TensorHandle] = &[];
    for input in [
        std::slice::from_ref(&wrong_dtype),
        std::slice::from_ref(&wrong_size),
        empty,
    ] {
        assert!(
            executor
                .execute(&mut rt, &batch(&kv, &model, true), input, false)
                .is_err()
        );
    }
    assert!(
        executor
            .execute(
                &mut rt,
                &batch(&kv, &model, true),
                std::slice::from_ref(&wrong_size),
                true
            )
            .is_err()
    );
    assert!(rt.execute_model_with_calls().is_empty());
}

#[test]
fn unsupported_modes_fail_at_construction() {
    let (mut config, model, mut rt, kv) = setup();
    config.overlap_enabled = true;
    assert!(
        PipelineStageExecutor::new(
            &config,
            &model,
            &mut rt,
            &kv,
            PipelineStageKind::Head,
            ModelHandle::test_sentinel(90),
            None,
            hidden(1),
        )
        .is_err()
    );
    config.overlap_enabled = false;
    for (kind, model) in [
        (PipelineStageKind::Tail, receiving(model.clone())),
        (PipelineStageKind::Single, model.clone()),
    ] {
        assert!(
            PipelineStageExecutor::new(
                &config,
                &model,
                &mut rt,
                &kv,
                kind,
                ModelHandle::test_sentinel(90),
                None,
                hidden(1),
            )
            .is_err()
        );
    }
    for (kind, model) in [
        (PipelineStageKind::Head, model.clone()),
        (PipelineStageKind::Middle, receiving(model.clone())),
    ] {
        assert!(
            PipelineStageExecutor::new(
                &config,
                &model,
                &mut rt,
                &kv,
                kind,
                ModelHandle::test_sentinel(90),
                Some(Box::new(CountingSampler(Arc::new(AtomicUsize::new(0))))),
                hidden(1),
            )
            .is_err()
        );
    }
}

#[test]
fn activation_input_is_declared_exactly_by_consuming_stages() {
    let (config, model, mut rt, kv) = setup();
    for (kind, model) in [
        (PipelineStageKind::Head, receiving(model.clone())),
        (PipelineStageKind::Middle, model.clone()),
    ] {
        assert!(
            PipelineStageExecutor::new(
                &config,
                &model,
                &mut rt,
                &kv,
                kind,
                ModelHandle::test_sentinel(90),
                None,
                hidden(1),
            )
            .is_err()
        );
    }
}

struct RecordingTransport {
    calls: Arc<std::sync::Mutex<Vec<&'static str>>>,
    dropped: Arc<AtomicUsize>,
    fail: bool,
}

impl engine_rt::PipelineActivationTransport for RecordingTransport {
    fn receive(
        &mut self,
        _: &mut dyn RuntimeBridge,
        _: &TensorHandle,
        elements: usize,
    ) -> Result<(), String> {
        assert_eq!(elements, 16);
        self.calls.lock().unwrap().push("receive");
        if self.fail {
            Err("injected receive failure".into())
        } else {
            Ok(())
        }
    }

    fn send(
        &mut self,
        _: &mut dyn RuntimeBridge,
        _: &TensorHandle,
        elements: usize,
    ) -> Result<(), String> {
        assert_eq!(elements, 16);
        self.calls.lock().unwrap().push("send");
        if self.fail {
            Err("injected send failure".into())
        } else {
            Ok(())
        }
    }

    fn drain(&mut self) -> Result<(), String> {
        self.calls.lock().unwrap().push("drain");
        Ok(())
    }
}

impl Drop for RecordingTransport {
    fn drop(&mut self) {
        self.dropped.fetch_add(1, Ordering::SeqCst);
    }
}

fn pipeline_plan(sample: bool) -> engine_proto::v1::PipelinePlan {
    engine_proto::v1::PipelinePlan {
        work_id: 7,
        slot_id: 0,
        slot_generation: 1,
        rows: vec![engine_proto::v1::PipelineRow {
            draft_tokens: 0,
            sampling: None,
            request_id: 1,
            request_generation: 1,
            step_id: 0,
            cached_length: 0,
            chunk_end: 2,
            sample,
            page_tables: vec![engine_proto::v1::PipelinePageTable {
                cache_class: 0,
                pages: vec![1],
                allocation_generation: 1,
                start_position: 0,
            }],
        }],
        token_ids: vec![42, 43],
        row_offsets: vec![0, 2],
        logical_tokens: 2,
        padded_tokens: 2,
        boundary_schema_version: 1,
        ..Default::default()
    }
}

fn runner_config(stage_id: usize) -> engine_rt::PipelineStageRunnerConfig {
    engine_rt::PipelineStageRunnerConfig {
        stage_id,
        num_stages: 2,
        window: 2,
        max_rows: 4,
        max_tokens: 64,
        max_context: 64,
    }
}

#[test]
fn worker_runner_receives_before_tail_sampling_and_reuses_slots() {
    use engine_pp::worker::StageExecution;
    let (config, model, mut rt, kv) = setup();
    let model = receiving(model);
    let sampled = Arc::new(AtomicUsize::new(0));
    let executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Tail,
        ModelHandle::test_sentinel(90),
        Some(Box::new(CountingSampler(Arc::clone(&sampled)))),
        hidden(1),
    )
    .unwrap();
    rt.set_map_lookup("output0", 100);
    let calls = Arc::new(std::sync::Mutex::new(vec![]));
    let dropped = Arc::new(AtomicUsize::new(0));
    let transport = RecordingTransport {
        calls: Arc::clone(&calls),
        dropped: Arc::clone(&dropped),
        fail: false,
    };
    let mut runner = engine_rt::PipelineStageRunner::new(
        runner_config(1),
        engine_rt::StageGeometry::of_model(&model),
        Box::new(rt),
        kv,
        executor,
        Some(Box::new(transport)),
        None,
    )
    .unwrap();
    assert_eq!(runner.execute(&pipeline_plan(false)).unwrap(), None);
    assert_eq!(sampled.load(Ordering::SeqCst), 0);
    let mut final_chunk = pipeline_plan(true);
    final_chunk.slot_id = 1;
    final_chunk.slot_generation = 2;
    assert_eq!(
        runner
            .execute(&final_chunk)
            .unwrap()
            .map(|samples| samples.tokens),
        Some(vec![9])
    );
    assert_eq!(sampled.load(Ordering::SeqCst), 1);
    assert_eq!(*calls.lock().unwrap(), ["receive", "receive"]);
    runner.drain().unwrap();
    drop(runner);
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
}

#[test]
fn failed_send_quarantines_runtime_and_refuses_future_work() {
    use engine_pp::worker::StageExecution;
    let (config, model, mut rt, kv) = setup();
    let executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Head,
        ModelHandle::test_sentinel(90),
        None,
        hidden(1),
    )
    .unwrap();
    let _output = activation(&rt, 100, Dtype::Bfloat16, 16);
    rt.set_map_lookup("output0", 100);
    let calls = Arc::new(std::sync::Mutex::new(vec![]));
    let dropped = Arc::new(AtomicUsize::new(0));
    let transport = RecordingTransport {
        calls: Arc::clone(&calls),
        dropped: Arc::clone(&dropped),
        fail: true,
    };
    let mut runner = engine_rt::PipelineStageRunner::new(
        runner_config(0),
        engine_rt::StageGeometry::of_model(&model),
        Box::new(rt),
        kv,
        executor,
        None,
        Some(Box::new(transport)),
    )
    .unwrap();
    assert!(runner.execute(&pipeline_plan(false)).is_err());
    assert!(runner.execute(&pipeline_plan(false)).is_err());
    assert!(runner.drain().is_err());
    drop(runner);
    assert_eq!(
        calls
            .lock()
            .unwrap()
            .iter()
            .filter(|call| **call == "send")
            .count(),
        1
    );
    assert_eq!(
        dropped.load(Ordering::SeqCst),
        0,
        "failed runtime remains leased until process exit"
    );
}

#[test]
fn coordinator_pages_preserve_absolute_window_columns_and_the_null_page() {
    let (config, mut model, mut rt, _) = setup();
    model.kv_cache_configs[0].storage =
        KvStorage::window(16).with_caching(model.kv_cache_configs[0].caching());
    let kv = stage_kv(&config, &model, &mut rt);
    let mut plan = pipeline_plan(false);
    plan.rows[0].cached_length = 32;
    plan.rows[0].chunk_end = 34;
    plan.rows[0].page_tables[0].start_position = 16;
    plan.rows[0].page_tables[0].pages = vec![2, 3];
    let batch = engine_rt::pipeline_plan_to_batch(
        &plan,
        &engine_rt::StageGeometry::of_model(&model),
        &kv,
        64,
    )
    .unwrap();
    let step = batch.kv_step(0).expect("a unified step");
    assert_eq!(step.cache_lengths.as_slice(), [32]);
    let lut = &step.luts[0];
    assert_eq!(lut.leaf, kv.group_leaf(0));
    // The slot before the table starts is the null page 0, never a live page.
    assert_eq!(&lut.rows[..4], &[0, 2, 3, 0]);
    assert_eq!(step.max_lengths, [2, 34]);
    assert_eq!(step.lut_width as usize, kv.lut_width());
    assert_eq!(batch.kv_inputs.classes[0].lookup_table[..4], [0, 2, 3, 0]);
    assert_eq!(step.per_group_dispatch.len(), 1);
    // The KV layer's records over the row stage what the stage's own bound
    // `[max query, max chunk end]` did.
    assert_eq!(
        step.per_group_dispatch,
        kv.cache().dispatch_at_batch_size([2, 34], 1)
    );
    // A table that starts past the first page the window still reads is refused.
    plan.rows[0].page_tables[0].start_position = 32;
    plan.rows[0].page_tables[0].pages = vec![3];
    assert!(
        engine_rt::pipeline_plan_to_batch(
            &plan,
            &engine_rt::StageGeometry::of_model(&model),
            &kv,
            64
        )
        .is_err()
    );
}

/// A mixed stage step (a decode row beside a prefill row past the split's
/// decode cap) stages the unsplit records its launch runs, which bind no split
/// record: the decode view's fields stay zero even with the mixed-step split
/// switch on, as the stage's own bound `[max query, max chunk end]` derived.
#[test]
fn a_mixed_stage_step_stages_unsplit_records() {
    use engine_core::DispatchMetadataField::{
        BatchSize, DecodeBatchSize, DecodeNumPartitions, DecodeQMaxSeqLen, MaxCacheValidLen,
        NumPartitions, QMaxSeqLen,
    };
    let (config, mut model, mut rt, _) = setup();
    model.kv_cache_configs[0].dispatch_metadata.fields = smallvec![
        BatchSize,
        QMaxSeqLen,
        NumPartitions,
        MaxCacheValidLen,
        DecodeBatchSize,
        DecodeQMaxSeqLen,
        DecodeNumPartitions,
    ];
    let kv = stage_kv(&config, &model, &mut rt);
    let mut plan = pipeline_plan(false);
    let table = |pages: Vec<u32>| engine_proto::v1::PipelinePageTable {
        cache_class: 0,
        pages,
        allocation_generation: 1,
        start_position: 0,
    };
    plan.rows[0].chunk_end = 40;
    plan.rows[0].page_tables = vec![table(vec![1, 2, 3])];
    let mut decode = plan.rows[0].clone();
    decode.request_id = 2;
    decode.cached_length = 16;
    decode.chunk_end = 17;
    decode.page_tables = vec![table(vec![4, 5])];
    plan.rows.push(decode);
    plan.token_ids = vec![7; 41];
    plan.row_offsets = vec![0, 40, 41];
    plan.logical_tokens = 41;
    plan.padded_tokens = 41;
    let dims = [(40, 0), (1, 16)];
    let split = kv.cache().row_records(&dims, 1);
    assert_ne!(
        split.mixed_step_split,
        [0; engine_core::mixed_step_split::MIXED_STEP_SPLIT_SIZE],
        "the fixture must split with the switch on"
    );
    let batch = engine_rt::pipeline_plan_to_batch(
        &plan,
        &engine_rt::StageGeometry::of_model(&model),
        &kv,
        64,
    )
    .unwrap();
    let step = batch.kv_step(0).expect("a unified step");
    let unsplit = kv.cache().dispatch_at_batch_size([40, 40], 2);
    assert_eq!(step.max_lengths, [40, 40]);
    assert_eq!(step.per_group_dispatch, unsplit);
    assert_ne!(step.per_group_dispatch, split.per_group_dispatch);
    assert_eq!(&step.per_group_dispatch[0].fields[4..], &[0, 0, 0]);
}

/// A leaf outside the prefix cache (a `DSpark` draft's) holds only the pages
/// its request computes: its table may start at the page the row writes first,
/// past the window's start, but not after it.
#[test]
fn an_uncached_leaf_table_starts_at_the_page_the_row_writes() {
    let (config, mut model, mut rt, _) = setup();
    model.kv_cache_configs[0].storage =
        KvStorage::window(16).with_caching(model.kv_cache_configs[0].caching());
    model.kv_cache_configs[0].storage = model.kv_cache_configs[0]
        .storage
        .with_caching(PageCaching::Uncached);
    let kv = stage_kv(&config, &model, &mut rt);
    let mut plan = pipeline_plan(false);
    plan.rows[0].cached_length = 40;
    plan.rows[0].chunk_end = 42;
    plan.rows[0].page_tables[0].start_position = 32;
    plan.rows[0].page_tables[0].pages = vec![3];
    let batch = engine_rt::pipeline_plan_to_batch(
        &plan,
        &engine_rt::StageGeometry::of_model(&model),
        &kv,
        64,
    )
    .unwrap();
    let step = batch.kv_step(0).expect("a unified step");
    assert_eq!(&step.luts[0].rows[..4], &[0, 0, 3, 0]);
    plan.rows[0].page_tables[0].start_position = 48;
    plan.rows[0].page_tables[0].pages = vec![4];
    assert!(
        engine_rt::pipeline_plan_to_batch(
            &plan,
            &engine_rt::StageGeometry::of_model(&model),
            &kv,
            64
        )
        .is_err()
    );
}

/// A request-private window rebuilds its whole window on a hit, so its table
/// must reach back to the window's start like a cached window's; only an
/// uncached group may start at the page the row writes.
#[test]
fn of_model_checks_a_private_window_like_a_cached_one() {
    let group = |caching| KVCacheConfig {
        num_layers: 1,
        num_kv_heads: 4,
        head_dim: 32,
        storage: KvStorage::window(16).with_caching(caching),
        ..KVCacheConfig::default()
    };
    let model = ModelParams {
        page_size: 16,
        kv_cache_configs: smallvec![
            group(PageCaching::Shared),
            group(PageCaching::Private),
            group(PageCaching::Uncached),
        ],
        ..ModelParams::default()
    };
    let geometry = engine_rt::StageGeometry::of_model(&model);
    let cached: Vec<bool> = geometry.groups.iter().map(|g| g.prefix_cached).collect();
    assert_eq!(cached, [true, true, false]);
}

/// A scratch leaf holds the request's one page whatever the context's length:
/// the row reads it at column 0, and a table of other than one page is refused.
#[test]
fn a_scratch_leaf_reads_the_requests_one_page() {
    let (_, model, _, kv) = setup();
    let mut geometry = engine_rt::StageGeometry::of_model(&model);
    geometry.groups[0].paged_scratch = true;
    let mut plan = pipeline_plan(false);
    plan.rows[0].cached_length = 38;
    plan.rows[0].chunk_end = 40;
    plan.rows[0].page_tables[0].pages = vec![5];
    let batch = engine_rt::pipeline_plan_to_batch(&plan, &geometry, &kv, 64).unwrap();
    let step = batch.kv_step(0).expect("a unified step");
    assert_eq!(&step.luts[0].rows[..4], &[5, 0, 0, 0]);
    plan.rows[0].page_tables[0].pages = vec![5, 6];
    assert!(engine_rt::pipeline_plan_to_batch(&plan, &geometry, &kv, 64).is_err());
    plan.rows[0].page_tables[0].pages = vec![5];
    plan.rows[0].page_tables[0].start_position = 16;
    assert!(engine_rt::pipeline_plan_to_batch(&plan, &geometry, &kv, 64).is_err());
}

/// `of_kv` marks a `PagedScratch` leaf's group paged scratch, and no other
/// group.
#[test]
fn of_kv_marks_a_paged_scratch_leaf() {
    let spec = engine_kv::pool::testing::TestSpec::new()
        .full("kv", 1)
        .paged_scratch("ring", 2);
    let kv = UnifiedKv::new(UnifiedKvCache::for_test(spec.spec(), spec.pool_bytes(16)));
    let geometry = engine_rt::StageGeometry::of_kv(&kv);
    assert_eq!(geometry.groups.len(), 2);
    assert!(!geometry.groups[0].paged_scratch, "the full leaf's group");
    assert!(geometry.groups[1].paged_scratch, "the ring's group");
}

/// `of_model` marks a `ring_rows` group paged scratch, as the registry
/// derives it to a `PagedScratch` leaf, and no other group.
#[test]
fn of_model_marks_a_ring_rows_group() {
    let model = ModelParams {
        page_size: 16,
        kv_cache_configs: smallvec![
            KVCacheConfig {
                num_layers: 2,
                num_kv_heads: 4,
                head_dim: 32,
                ..KVCacheConfig::default()
            },
            KVCacheConfig {
                num_layers: 1,
                num_kv_heads: 4,
                head_dim: 32,
                storage: KvStorage::ring(8),
                ..KVCacheConfig::default()
            },
        ],
        ..ModelParams::default()
    };
    let geometry = engine_rt::StageGeometry::of_model(&model);
    assert_eq!(geometry.groups.len(), 2);
    assert!(!geometry.groups[0].paged_scratch, "the paged group");
    assert!(geometry.groups[1].paged_scratch, "the ring group");
}

#[test]
fn coordinator_metadata_rejects_missing_pages_and_out_of_bounds_physical_ids() {
    let (_, model, _, kv) = setup();
    let blocks = u32::try_from(kv.bindings()[0].blocks).unwrap();
    let mut plan = pipeline_plan(false);
    // The leaf's last page is the largest valid id; the next one is outside.
    plan.rows[0].page_tables[0].pages = vec![blocks - 1];
    assert!(
        engine_rt::pipeline_plan_to_batch(
            &plan,
            &engine_rt::StageGeometry::of_model(&model),
            &kv,
            64
        )
        .is_ok()
    );
    plan.rows[0].page_tables[0].pages = vec![blocks];
    assert!(
        engine_rt::pipeline_plan_to_batch(
            &plan,
            &engine_rt::StageGeometry::of_model(&model),
            &kv,
            64
        )
        .is_err()
    );
    // The null page is never a live page.
    plan.rows[0].page_tables[0].pages = vec![0];
    assert!(
        engine_rt::pipeline_plan_to_batch(
            &plan,
            &engine_rt::StageGeometry::of_model(&model),
            &kv,
            64
        )
        .is_err()
    );
    plan.rows[0].page_tables.clear();
    assert!(
        engine_rt::pipeline_plan_to_batch(
            &plan,
            &engine_rt::StageGeometry::of_model(&model),
            &kv,
            64
        )
        .is_err()
    );
}

#[test]
fn coordinator_metadata_rejects_duplicate_physical_pages_within_a_table() {
    let (_, model, _, kv) = setup();
    let mut plan = pipeline_plan(false);
    plan.rows[0].cached_length = 16;
    plan.rows[0].chunk_end = 18;
    plan.rows[0].page_tables[0].pages = vec![2, 2];
    assert!(
        engine_rt::pipeline_plan_to_batch(
            &plan,
            &engine_rt::StageGeometry::of_model(&model),
            &kv,
            64
        )
        .is_err()
    );
    plan.rows[0].page_tables[0].pages = vec![2, 3];
    assert!(
        engine_rt::pipeline_plan_to_batch(
            &plan,
            &engine_rt::StageGeometry::of_model(&model),
            &kv,
            64
        )
        .is_ok()
    );
}

#[test]
fn row_sampling_reaches_the_tail_batch_and_invalid_parameters_are_refused() {
    let (_, model, _, kv) = setup();
    let mut plan = pipeline_plan(true);
    let greedy = engine_rt::pipeline_plan_to_batch(
        &plan,
        &engine_rt::StageGeometry::of_model(&model),
        &kv,
        64,
    )
    .unwrap();
    assert_eq!(greedy.sequences[0].sampling, SamplerConfig::default());
    let sampling = PipelineSampling {
        seed: 1002,
        temperature: 0.7,
        top_k: 20,
        top_p: 0.9,
    };
    plan.rows[0].sampling = Some(sampling);
    let sampled = engine_rt::pipeline_plan_to_batch(
        &plan,
        &engine_rt::StageGeometry::of_model(&model),
        &kv,
        64,
    )
    .unwrap();
    assert_eq!(
        sampled.sequences[0].sampling,
        SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.7,
            top_k: 20,
            top_p: 0.9,
            min_p: 0.0,
            seed: 1002,
            thinking_temperature: None,
        }
    );
    for invalid in [
        PipelineSampling {
            temperature: -0.1,
            ..sampling
        },
        PipelineSampling {
            temperature: f32::NAN,
            ..sampling
        },
        PipelineSampling {
            top_k: 0,
            ..sampling
        },
        PipelineSampling {
            top_p: 0.0,
            ..sampling
        },
        PipelineSampling {
            top_p: 1.5,
            ..sampling
        },
    ] {
        plan.rows[0].sampling = Some(invalid);
        let err = engine_rt::pipeline_plan_to_batch(
            &plan,
            &engine_rt::StageGeometry::of_model(&model),
            &kv,
            64,
        )
        .expect_err("the tail refuses parameters its sampler cannot honor");
        assert!(err.contains("pipeline row sampling"), "{invalid:?}: {err}");
    }
}

fn plan_at(work: u64, slot: u32, generation: u64) -> engine_proto::v1::PipelinePlan {
    let mut plan = pipeline_plan(false);
    plan.work_id = work;
    plan.slot_id = slot;
    plan.slot_generation = generation;
    plan
}

/// The device calls the runner made, without the copies and page ops around
/// them.
fn forwards(order: &[&'static str]) -> Vec<&'static str> {
    order
        .iter()
        .copied()
        .filter(|call| matches!(*call, "execute" | "record" | "synchronize"))
        .collect()
}

type WaitLog = Arc<std::sync::Mutex<Vec<Vec<&'static str>>>>;

/// Logs the bridge's calls at each device-wide wait.
fn log_device_waits(rt: &mut FakeBridge) -> WaitLog {
    let waits = WaitLog::default();
    let seen = Arc::clone(&waits);
    rt.set_device_wait_hook(move |order| seen.lock().unwrap().push(forwards(order)));
    waits
}

fn recording_transport() -> (
    Box<RecordingTransport>,
    Arc<std::sync::Mutex<Vec<&'static str>>>,
) {
    let calls = Arc::new(std::sync::Mutex::new(vec![]));
    let transport = RecordingTransport {
        calls: Arc::clone(&calls),
        dropped: Arc::new(AtomicUsize::new(0)),
        fail: false,
    };
    (Box::new(transport), calls)
}

#[test]
fn an_executor_keeps_at_most_two_forwards_in_flight() {
    let (config, model, mut rt, kv) = setup();
    let mut executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Head,
        ModelHandle::test_sentinel(90),
        None,
        hidden(1),
    )
    .unwrap();
    let _output = activation(&rt, 100, Dtype::Bfloat16, 16);
    rt.set_map_lookup("output0", 100);
    let batch = batch(&kv, &model, true);
    executor.prepare(&mut rt, &batch).unwrap();
    let first = executor.launch(&mut rt, &batch, &[], false).unwrap();
    executor.prepare(&mut rt, &batch).unwrap();
    let second = executor.launch(&mut rt, &batch, &[], false).unwrap();
    assert!(executor.launch(&mut rt, &batch, &[], false).is_err());
    assert!(matches!(
        executor.finish(&mut rt, first, &batch).unwrap(),
        PipelineStageOutput::Activations(_)
    ));
    assert!(matches!(
        executor.finish(&mut rt, second, &batch).unwrap(),
        PipelineStageOutput::Activations(_)
    ));
    assert_eq!(
        forwards(&rt.execution_order()),
        [
            "execute",
            "record",
            "execute",
            "record",
            "synchronize",
            "synchronize"
        ]
    );
}

#[test]
fn a_head_stage_launches_the_queued_plan_before_fencing_the_current_one() {
    use engine_pp::worker::StageExecution;
    let (config, model, mut rt, kv) = setup();
    let executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Head,
        ModelHandle::test_sentinel(90),
        None,
        hidden(1),
    )
    .unwrap();
    let _output = activation(&rt, 100, Dtype::Bfloat16, 16);
    rt.set_map_lookup("output0", 100);
    let waits = log_device_waits(&mut rt);
    let (transport, calls) = recording_transport();
    let mut runner = engine_rt::PipelineStageRunner::new(
        runner_config(0),
        engine_rt::StageGeometry::of_model(&model),
        Box::new(rt),
        kv,
        executor,
        None,
        Some(transport),
    )
    .unwrap();
    let (first, second, third) = (plan_at(7, 0, 1), plan_at(8, 1, 2), plan_at(9, 0, 3));
    runner.launch(&first).unwrap();
    assert_eq!(runner.complete(&first, Some(&second)).unwrap(), None);
    assert_eq!(*calls.lock().unwrap(), ["send"]);
    // The first plan's completion launched the second; this turn fences it.
    runner.launch(&second).unwrap();
    assert_eq!(runner.complete(&second, Some(&third)).unwrap(), None);
    assert_eq!(*calls.lock().unwrap(), ["send", "send"]);
    // Draining waits for the third, still in flight. By then every plan was
    // launched before the fence of the plan ahead of it.
    runner.drain().unwrap();
    assert_eq!(
        *waits.lock().unwrap(),
        [vec![
            "execute",
            "record",
            "execute",
            "record",
            "synchronize",
            "execute",
            "record",
            "synchronize",
        ]]
    );
    assert_eq!(*calls.lock().unwrap(), ["send", "send", "drain"]);
}

#[test]
fn a_receiving_stage_prepares_the_queued_plan_and_receives_it_on_its_turn() {
    use engine_pp::worker::StageExecution;
    let (config, model, mut rt, kv) = setup();
    let model = receiving(model);
    let executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Tail,
        ModelHandle::test_sentinel(90),
        Some(Box::new(CountingSampler(Arc::new(AtomicUsize::new(0))))),
        hidden(1),
    )
    .unwrap();
    rt.set_map_lookup("output0", 100);
    let waits = log_device_waits(&mut rt);
    let (transport, calls) = recording_transport();
    let mut runner = engine_rt::PipelineStageRunner::new(
        runner_config(1),
        engine_rt::StageGeometry::of_model(&model),
        Box::new(rt),
        kv,
        executor,
        Some(transport),
        None,
    )
    .unwrap();
    let (first, second, third) = (plan_at(7, 0, 1), plan_at(8, 1, 2), plan_at(9, 0, 3));
    runner.launch(&first).unwrap();
    assert_eq!(runner.complete(&first, Some(&second)).unwrap(), None);
    // A transfer in flight slows the compute it overlaps, so the second
    // plan's receive waits for its turn.
    assert_eq!(*calls.lock().unwrap(), ["receive"]);
    runner.launch(&second).unwrap();
    assert_eq!(*calls.lock().unwrap(), ["receive", "receive"]);
    assert_eq!(runner.complete(&second, Some(&third)).unwrap(), None);
    // The third plan was only prepared: draining waits for its staged inputs
    // and finds no forward of it.
    runner.drain().unwrap();
    assert_eq!(
        *waits.lock().unwrap(),
        [vec![
            "execute",
            "record",
            "synchronize",
            "execute",
            "record",
            "synchronize"
        ]]
    );
}

#[test]
fn a_stage_holding_a_plan_ahead_refuses_any_other_plan_next() {
    use engine_pp::worker::StageExecution;
    let (config, model, mut rt, kv) = setup();
    let executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Head,
        ModelHandle::test_sentinel(90),
        None,
        hidden(1),
    )
    .unwrap();
    let _output = activation(&rt, 100, Dtype::Bfloat16, 16);
    rt.set_map_lookup("output0", 100);
    let (transport, _calls) = recording_transport();
    let mut runner = engine_rt::PipelineStageRunner::new(
        runner_config(0),
        engine_rt::StageGeometry::of_model(&model),
        Box::new(rt),
        kv,
        executor,
        None,
        Some(transport),
    )
    .unwrap();
    runner.launch(&plan_at(7, 0, 1)).unwrap();
    runner
        .complete(&plan_at(7, 0, 1), Some(&plan_at(8, 1, 2)))
        .unwrap();
    let error = runner.execute(&plan_at(9, 0, 3)).unwrap_err();
    assert!(error.contains("ahead"), "{error}");
    assert!(
        runner.execute(&plan_at(8, 1, 2)).is_err(),
        "the stage failed"
    );
}

/// A stand-in cache the way a measuring stage builds it.
fn stand_in_kv(config: &Config, model: &ModelParams, rt: &mut FakeBridge) -> UnifiedKv {
    let cache = UnifiedKvCache::stand_in(config, model, 1 << 26, FakeBridge::SM_COUNT)
        .expect("stand-in plan");
    cache.allocate(rt).expect("the fake arena allocates");
    UnifiedKv::new(cache)
}

/// A measuring tail stage warms its widest prefill and decode on the
/// stand-in, each reading the zeroed activations at its own row count, and
/// samples nothing.
#[test]
fn a_tail_stage_warms_prefill_and_decode_on_a_stand_in_without_sampling() {
    let (config, model, mut rt, _) = setup();
    let model = receiving(model);
    let kv = stand_in_kv(&config, &model, &mut rt);
    let sampled = Arc::new(AtomicUsize::new(0));
    let mut executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Tail,
        ModelHandle::test_sentinel(90),
        Some(Box::new(CountingSampler(Arc::clone(&sampled)))),
        hidden(1),
    )
    .unwrap();
    let input = activation(&rt, 101, Dtype::Bfloat16, 16 * 8);
    assert!(executor.warmup_prefill(&mut rt, &kv, 16, 48, std::slice::from_ref(&input)));
    assert!(executor.warmup_decode(&mut rt, &kv, 4, 63, std::slice::from_ref(&input)));
    assert_eq!(sampled.load(Ordering::SeqCst), 0);
    assert_eq!(
        rt.execution_order(),
        [
            "execute",
            "record",
            "synchronize",
            "execute",
            "record",
            "synchronize"
        ]
    );
    let shapes: Vec<_> = rt
        .create_view_calls()
        .into_iter()
        .filter(|v| v.src_id == Some(101))
        .map(|v| v.new_shape)
        .collect();
    assert_eq!(shapes, [vec![16, 8], vec![4, 8]]);
}

/// Only a stand-in is warmed: a sized pool cannot hold the widest shapes.
#[test]
fn a_stage_warms_nothing_on_an_agreed_cache() {
    let (config, model, mut rt, kv) = setup();
    let mut executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Head,
        ModelHandle::test_sentinel(90),
        None,
        hidden(1),
    )
    .unwrap();
    assert!(!executor.warmup_prefill(&mut rt, &kv, 16, 48, &[]));
    assert!(!executor.warmup_decode(&mut rt, &kv, 4, 63, &[]));
    assert!(rt.execute_model_with_calls().is_empty());
}

/// A measured stage moves its inputs from the stand-in to the agreed arena:
/// the KV slot is wired again from the agreed cache's view, and the stage
/// then serves a plan on it.
#[test]
fn a_measured_stage_rewires_its_kv_to_the_agreed_cache() {
    let (config, model, mut rt, _) = setup();
    let kv = stand_in_kv(&config, &model, &mut rt);
    let mut executor = PipelineStageExecutor::new(
        &config,
        &model,
        &mut rt,
        &kv,
        PipelineStageKind::Head,
        ModelHandle::test_sentinel(90),
        None,
        hidden(1),
    )
    .unwrap();
    assert!(executor.warmup_prefill(&mut rt, &kv, 16, 48, &[]));
    let kv_slot = model.input_slots.kv_cache_group_start[0];
    let wired = |rt: &FakeBridge| {
        rt.wire_slot_calls()
            .iter()
            .filter(|w| w.slot_idx == kv_slot)
            .count()
    };
    let before = wired(&rt);
    let agreed =
        UnifiedKvCache::new_agreed(&config, &model, 1 << 26, None, 8, FakeBridge::SM_COUNT)
            .expect("stage plan");
    kv.size(&mut rt, agreed).expect("sized");
    executor.rewire_kv(&mut rt);
    // SAFETY: the fake device is idle and the executor rewired its inputs.
    unsafe { kv.release_stand_in() }.expect("released");
    assert!(
        wired(&rt) > before,
        "the KV slot is wired from the agreed cache"
    );
    let _output = activation(&rt, 100, Dtype::Bfloat16, 16);
    rt.set_map_lookup("output0", 100);
    assert!(matches!(
        executor.execute(&mut rt, &batch(&kv, &model, true), &[], false),
        Ok(PipelineStageOutput::Activations(_))
    ));
}
