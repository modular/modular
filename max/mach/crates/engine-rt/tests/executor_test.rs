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
//! Smoke tests for the `Executor` wiring paths. GPU integration lives
//! in T17. Tests use a counting `FakeBridge` and a no-op `FakeKVCache`
//! so we can verify which sub-components got constructed without
//! touching real GPU APIs.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]

use std::{
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use engine_core::{
    CompiledModelHandle, Config, DeclaredDevice, DeclaredTensor, DispatchMetadataField,
    DispatchMetadataSchema, Dtype, InputSlotMap, KVCacheConfig, ModelHandle, ModelParams,
    SamplerConfig, SamplerSource, SpecDecodeConfig, TensorHandle, TensorMapHandle, TensorSide,
    VisionFamily, WeightAdaptation,
    config::SpecAlgorithm,
    ready_batch::{ReadyBatch, SequenceInfo},
    request::RequestId,
    traits::{Executor as ExecutorTrait, RuntimeBridge},
    vision_plan::test_plans,
};
use engine_rt::Executor;
use smallvec::{SmallVec, smallvec};

// ---- FakeBridge -------------------------------------------------------------

/// Minimal `RuntimeBridge` for executor wiring tests. Counts the calls
/// that matter for the wiring assertions; methods the wiring path
/// doesn't touch stay as `unimplemented!()` so a regression that adds
/// an unexpected call lights up loudly.
#[derive(Default)]
#[allow(clippy::struct_field_names)] // every field is a call-count
struct FakeBridge {
    alloc_calls: usize,
    create_input_map_calls: usize,
    wire_scalar_slot_calls: usize,
    wire_slot_calls: usize,
    load_mef_calls: usize,
    load_mef_paths: Vec<String>,
    init_mef_calls: usize,
    initialized_models_at_release: Mutex<Vec<usize>>,
    /// `(submodel, weight names)` per `init_mef_with_weights_named` call.
    named_inits: Vec<(String, Vec<String>)>,
    /// Devices of the outputs the M3 vision submodel declares; empty is the
    /// single-device export's one output on device 0.
    m3_vision_output_devices: Vec<u64>,
    /// The weight names per `init_mef_with_weights` call, which an artifact's
    /// planned vision graph initializes through.
    weight_inits: Vec<Vec<String>>,
    /// An artifact vision graph's declared inputs and outputs, reported for any
    /// submodel when set.
    vision_signature: Option<(Vec<DeclaredTensor>, Vec<DeclaredTensor>)>,
}

unsafe impl Sync for FakeBridge {}

impl RuntimeBridge for FakeBridge {
    fn release_weight_pages(&self) -> usize {
        self.initialized_models_at_release
            .lock()
            .unwrap()
            .push(self.init_mef_calls);
        0
    }

    fn target_checkpoint_identity(&self) -> engine_core::CheckpointIdentity {
        engine_core::CheckpointIdentity::Unrecorded
    }

    fn alloc_gpu_tensor(&mut self, _: &str, _: &[i64], _: Dtype) -> TensorHandle {
        self.alloc_calls += 1;
        TensorHandle::null()
    }

    fn upload_to_gpu(&mut self, _: &str, _: &[u8], _: &[i64], _: Dtype) -> TensorHandle {
        TensorHandle::null()
    }

    fn create_view(&self, _: &TensorHandle, _: &[i64], _: Dtype) -> TensorHandle {
        unimplemented!("create_view: not exercised by wiring tests")
    }
    fn create_view_at(&self, _: &TensorHandle, _: usize, _: &[i64], _: Dtype) -> TensorHandle {
        unimplemented!("create_view_at: not exercised by this fake")
    }

    fn zero_tensor_range(&mut self, _: &TensorHandle, _: usize, _: usize) {
        unimplemented!("zero_tensor_range: not exercised by wiring tests")
    }
    fn copy_tensor_range(
        &mut self,
        _: &TensorHandle,
        _: usize,
        _: &TensorHandle,
        _: usize,
        _: usize,
    ) {
        unimplemented!("copy_tensor_range: not exercised by wiring tests")
    }

    fn copy_to_tensor(&mut self, _: &TensorHandle, _: &[u8]) {
        unimplemented!("copy_to_tensor: not exercised by wiring tests")
    }

    fn create_input_map(&mut self, _: usize) -> TensorMapHandle {
        self.create_input_map_calls += 1;
        TensorMapHandle::null()
    }

    fn wire_slot(&mut self, _: &mut TensorMapHandle, _: usize, _: &TensorHandle) {
        self.wire_slot_calls += 1;
    }

    unsafe fn wire_scalar_slot(
        &mut self,
        _: &mut TensorMapHandle,
        _: usize,
        _: *mut u8,
        _: &[i64],
        _: Dtype,
    ) {
        self.wire_scalar_slot_calls += 1;
    }

    fn execute_model(&mut self, _: u64, _: &mut TensorMapHandle) -> TensorMapHandle {
        unimplemented!("execute_model: deferred to GPU integration in T17")
    }

    fn execute_model_with(
        &mut self,
        _: u64,
        _: &ModelHandle,
        _: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        unimplemented!("execute_model_with: deferred to GPU integration in T17")
    }

    fn capture_graph(&mut self, _: u64, _: u64, _: &mut TensorMapHandle) -> TensorMapHandle {
        unimplemented!("capture_graph: deferred to T17")
    }

    fn replay_graph(&mut self, _: u64, _: u64, _: &mut TensorMapHandle) {
        unimplemented!("replay_graph: deferred to T17")
    }

    fn get_tensor_from_map(&mut self, _: &mut TensorMapHandle, _: &str) -> TensorHandle {
        unimplemented!("get_tensor_from_map: deferred to T17")
    }

    fn copy_tensor_to_host(&mut self, _: &TensorHandle) -> TensorHandle {
        unimplemented!("copy_tensor_to_host: deferred to T17")
    }

    fn tensor_dtype(&self, _: &TensorHandle) -> Dtype {
        unimplemented!()
    }

    fn tensor_num_elements(&self, _: &TensorHandle) -> usize {
        unimplemented!()
    }

    unsafe fn tensor_data(&self, _: &TensorHandle) -> *const u8 {
        unimplemented!()
    }

    fn load_mef(&mut self, path: &str) -> CompiledModelHandle {
        self.load_mef_calls += 1;
        self.load_mef_paths.push(path.to_owned());
        CompiledModelHandle::null()
    }

    fn init_mef(&mut self, _: &CompiledModelHandle) -> ModelHandle {
        self.init_mef_calls += 1;
        ModelHandle::null()
    }

    unsafe fn init_mef_with_weights(
        &mut self,
        _: &CompiledModelHandle,
        weight_names: &[&str],
        _: &[*const u8],
    ) -> ModelHandle {
        self.init_mef_calls += 1;
        self.weight_inits
            .push(weight_names.iter().map(|n| (*n).to_owned()).collect());
        ModelHandle::null()
    }

    unsafe fn init_mef_with_weights_named(
        &mut self,
        _: &CompiledModelHandle,
        model_name: &str,
        weight_names: &[&str],
        _: &[*const u8],
    ) -> ModelHandle {
        self.init_mef_calls += 1;
        let names: Vec<String> = weight_names.iter().map(|n| (*n).to_owned()).collect();
        // A re-exec'd child exits before its parent can inspect the bridge.
        if let Ok(path) = std::env::var(VISION_INIT_RECORD_ENV) {
            std::fs::write(path, format!("{model_name}\n{}", names.join("\n"))).unwrap();
        }
        self.named_inits.push((model_name.to_owned(), names));
        ModelHandle::null()
    }

    /// The recorded `minimax_m3_vision` ABI: five inputs whose CPU scalars
    /// are four bytes each.
    fn named_submodel_input_info(
        &self,
        _: &CompiledModelHandle,
        model_name: &str,
        _size_slot: usize,
    ) -> Option<(usize, u64)> {
        (model_name == engine_rt::MINIMAX_M3_VISION_SUBMODEL_NAME).then_some((5, 4))
    }

    fn submodel_tensors(
        &self,
        _: &CompiledModelHandle,
        model_name: Option<&str>,
        side: TensorSide,
    ) -> Option<Vec<DeclaredTensor>> {
        if let Some((inputs, outputs)) = &self.vision_signature {
            return Some(match side {
                TensorSide::Inputs => inputs.clone(),
                TensorSide::Outputs => outputs.clone(),
            });
        }
        if side != TensorSide::Outputs
            || model_name != Some(engine_rt::MINIMAX_M3_VISION_SUBMODEL_NAME)
        {
            return None;
        }
        let devices = if self.m3_vision_output_devices.is_empty() {
            &[0][..]
        } else {
            &self.m3_vision_output_devices[..]
        };
        Some(
            devices
                .iter()
                .map(|&device| DeclaredTensor {
                    dtype: Dtype::Bfloat16,
                    shape: Some(vec![None, Some(M3_HIDDEN as u64)]),
                    device: Some(DeclaredDevice::Gpu(device)),
                })
                .collect(),
        )
    }

    fn gpu_sm_count(&self) -> usize {
        132
    }

    fn free_gpu_memory_bytes(&self) -> usize {
        0
    }
}

// ---- Unified KV -------------------------------------------------------------

/// A unified KV cache over `config` and `model`, allocated on its own bridge
/// so the executor's call-counting bridge sees only the executor's work.
fn kv_for(config: &Config, model: &ModelParams) -> engine_rt::kv_leaves::UnifiedKv {
    let mut rt = engine_core::test_util::FakeBridge::new();
    let cache = engine_kv::UnifiedKvCache::new(
        config,
        model,
        1 << 30,
        engine_core::test_util::FakeBridge::SM_COUNT,
    )
    .expect("the fixture model plans");
    cache.allocate(&mut rt).expect("the fake arena allocates");
    engine_rt::kv_leaves::UnifiedKv::new(cache)
}

/// Admit every row of `batch` as a one-token decode into `kv` and attach the
/// KV steps the executor reads.
fn attach_steps(kv: &engine_rt::kv_leaves::UnifiedKv, batch: &mut ReadyBatch) {
    use engine_core::{BatchRow, BatchView, KvAdmit, StepPhase};
    let mut rows = Vec::new();
    for seq in &batch.sequences {
        let end = u32::try_from(seq.cached_token_count + 1).unwrap();
        let tokens = vec![0u32; end as usize];
        kv.cache()
            .admit(&KvAdmit {
                id: seq.id,
                tokens: &tokens,
                media: &[],
                through: end,
                replica: 0,
                tier: None,
                hint: None,
            })
            .expect("admit");
        kv.cache().grow(seq.id, end, 0).expect("grow");
        rows.push(BatchRow {
            id: seq.id,
            cache_len: end - 1,
            query_len: 1,
            phase: StepPhase::Decode,
            speculative: false,
            discarded_tail: 0,
        });
    }
    let step = kv.cache().build_step(&BatchView {
        forward: 1,
        rows: &rows,
        pad_to: rows.len(),
        decode_width: 1,
    });
    batch.attach_kv_steps([step], kv.bindings());
}

// ---- Fixtures ---------------------------------------------------------------

fn config(sampler_source: SamplerSource, enable_graph_capture: bool) -> Config {
    Config {
        sampler_source,
        enable_graph_capture,
        max_batch_size: 4,
        max_seq_len: 128,
        sampler: SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.0,
            top_k: 50,
            top_p: 1.0,
            min_p: 0.0,
            seed: 42,
            thinking_temperature: None,
        },
        ..Config::default()
    }
}

/// Minimal `ModelParams` with one KV cache group so PIM's per-group
/// wiring loop has something to iterate. Without this, `total_slots()`
/// panics on the empty `kv_cache_group_start`.
fn model() -> ModelParams {
    let input_slots = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        kv_cache_group_start: SmallVec::from_slice(&[3]),
        ..InputSlotMap::default()
    };
    let mut kv_cache_configs: SmallVec<[KVCacheConfig; 2]> = SmallVec::new();
    kv_cache_configs.push(KVCacheConfig {
        num_layers: 2,
        num_kv_heads: 8,
        head_dim: 64,
        ..Default::default()
    });

    ModelParams {
        kv_cache_configs,
        input_slots,
        ..ModelParams::default()
    }
}

// ---- Spec staging fixtures --------------------------------------------------

/// A `RuntimeSpecStepExecutor` with no graph behind it: installed before
/// boot, it makes `load_spec_model` skip the fused-MEF load, and a verify
/// step accepts every draft.
#[derive(Default)]
struct InertSpecStep {
    release_calls: Arc<AtomicUsize>,
    overlap: bool,
}

impl engine_rt::RuntimeSpecStepExecutor for InertSpecStep {
    fn overlap_capable(&self) -> bool {
        self.overlap
    }

    fn release_weight_pages(&self) -> usize {
        self.release_calls.fetch_add(1, Ordering::Relaxed);
        0
    }

    fn set_handles(
        &mut self,
        _: CompiledModelHandle,
        _: ModelHandle,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
    ) {
    }

    fn execute_step(
        &mut self,
        inputs: &engine_spec_step::SpecStepInputs,
        _: &ReadyBatch,
        _: &mut dyn RuntimeBridge,
    ) -> Result<engine_spec_step::SpecStepOutputs, engine_spec_step::SpecStepError> {
        let k = u32::try_from(inputs.k).expect("k fits u32");
        Ok(engine_spec_step::SpecStepOutputs {
            num_accepted: smallvec![k; inputs.batch_size],
            next_tokens: smallvec![0; inputs.batch_size],
            next_draft_tokens: (0..inputs.batch_size)
                .map(|_| smallvec![0; inputs.next_k])
                .collect(),
            next_draft_scores: None,
            verify_lengths: None,
            replayed_captured: false,
        })
    }

    fn warmup_spec_capture(
        &mut self,
        _: &mut dyn RuntimeBridge,
        _: &ReadyBatch,
        _: usize,
    ) -> engine_rt::WarmupCapture {
        engine_rt::WarmupCapture::Refused
    }

    fn set_unified_kv(&mut self, _: engine_rt::kv_leaves::UnifiedKv) -> bool {
        true
    }

    fn spec_captured_count(&self) -> usize {
        0
    }
}

/// Two KV groups, which is what the Gemma MTP adapter gate demands before
/// `load_spec_model` will load a fused spec MEF.
fn spec_model() -> ModelParams {
    let mut model = model();
    let kv = model.kv_cache_configs[0].clone();
    model.kv_cache_configs.push(kv);
    model.input_slots.kv_cache_group_start = SmallVec::from_slice(&[3, 15]);
    model.mtp_drafter = engine_core::model_registry::MtpDrafter::Generic;
    model
}

// ---- Tests ------------------------------------------------------------------

#[test]
fn new_constructs_empty_executor() {
    let exec = Executor::new(&Config::default(), &model());
    assert_eq!(exec.graph_captured_count(), 0);
}

#[test]
fn shutdown_before_initialize_is_idempotent() {
    let mut exec = Executor::new(&Config::default(), &model())
        .with_unified_kv(kv_for(&Config::default(), &model()));
    ExecutorTrait::shutdown(&mut exec);
    ExecutorTrait::shutdown(&mut exec);
    assert_eq!(exec.graph_captured_count(), 0);
}

#[test]
fn initialize_releases_weight_pages_once_after_models_are_initialized_by_default() {
    let config = config(SamplerSource::Mef("/fake/sampler.mef".to_owned()), false);
    assert!(config.release_weight_pages);
    let spec = InertSpecStep::default();
    let spec_release_calls = Arc::clone(&spec.release_calls);
    let mut rt = FakeBridge::default();
    let mut exec = Executor::new(&config, &model()).with_unified_kv(kv_for(&config, &model()));
    exec.set_max_spec_executor(spec);
    exec.initialize(&mut rt);

    assert_eq!(*rt.initialized_models_at_release.lock().unwrap(), vec![1]);
    assert_eq!(spec_release_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn initialize_keeps_bridge_and_spec_weight_pages_when_release_is_disabled() {
    let config = Config {
        release_weight_pages: false,
        ..config(SamplerSource::Mef("/fake/sampler.mef".to_owned()), false)
    };
    let spec = InertSpecStep::default();
    let spec_release_calls = Arc::clone(&spec.release_calls);
    let mut rt = FakeBridge::default();
    let mut exec = Executor::new(&config, &model()).with_unified_kv(kv_for(&config, &model()));
    exec.set_max_spec_executor(spec);
    exec.initialize(&mut rt);

    assert_eq!(rt.init_mef_calls, 1);
    assert!(rt.initialized_models_at_release.lock().unwrap().is_empty());
    assert_eq!(spec_release_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn initialize_with_host_argmax_loads_no_mef() {
    let mut rt = FakeBridge::default();
    let mut exec = Executor::new(&config(SamplerSource::HostArgmax, false), &model())
        .with_unified_kv(kv_for(&config(SamplerSource::HostArgmax, false), &model()));
    exec.initialize(&mut rt);

    assert_eq!(
        rt.load_mef_calls, 0,
        "ArgmaxSampler must not load a sampler MEF"
    );
    assert_eq!(rt.init_mef_calls, 0);
}

/// `model`'s input slots after `Executor::initialize` on `n_devices`.
fn init_slots(model: &ModelParams, n_devices: usize) -> engine_core::InputSlotMap {
    let config = Config {
        device_ordinals: (0..n_devices).collect(),
        ..config(SamplerSource::HostArgmax, false)
    };
    let mut rt = FakeBridge::default();
    let mut exec = Executor::new(&config, model).with_unified_kv(kv_for(&config, model));
    exec.initialize(&mut rt);
    exec.input_slots().clone()
}

#[test]
fn initialize_a_dense_model_expands_only_kv_at_tp2_and_is_identity_at_n1() {
    // A single-group dense template has no per-device non-KV fields; through
    // Executor::initialize at N=2 only the KV group widens device-major, and N=1
    // is the exact identity.
    let s2 = init_slots(&model(), 2);
    assert_eq!(s2.tokens, 0);
    assert_eq!(s2.row_offsets, 1);
    assert_eq!(s2.return_n_logits, 2);
    assert!(!s2.has_slot(s2.signal_buffer));
    assert_eq!(s2.kv_cache_group_start.as_slice(), &[3]); // [3, 17)
    assert_eq!(s2.total_slots(2), Some(17));

    let s1 = init_slots(&model(), 1);
    assert_eq!(s1.tokens, 0);
    assert_eq!(s1.row_offsets, 1);
    assert_eq!(s1.return_n_logits, 2);
    assert_eq!(s1.kv_cache_group_start.as_slice(), &[3]);
}

#[test]
fn initialize_with_a_sampler_mef_uses_the_gpu_sampler() {
    let mut rt = FakeBridge::default();
    let mut exec = Executor::new(
        &config(SamplerSource::Mef("/fake/sampler.mef".to_owned()), false),
        &model(),
    )
    .with_unified_kv(kv_for(
        &config(SamplerSource::Mef("/fake/sampler.mef".to_owned()), false),
        &model(),
    ));
    exec.initialize(&mut rt);

    assert_eq!(
        rt.load_mef_calls, 1,
        "GPUSampler must load the sampler MEF exactly once"
    );
    assert_eq!(rt.init_mef_calls, 1);
}

#[test]
fn initialize_with_graph_capture_disabled_skips_graph_capture_manager() {
    let mut rt = FakeBridge::default();
    let mut exec = Executor::new(&config(SamplerSource::HostArgmax, false), &model())
        .with_unified_kv(kv_for(&config(SamplerSource::HostArgmax, false), &model()));
    exec.initialize(&mut rt);

    assert_eq!(
        exec.graph_captured_count(),
        0,
        "no graph-capture manager → count stays zero"
    );
}

#[test]
fn initialize_with_graph_capture_enabled_builds_manager_but_no_graphs_until_warmup() {
    let mut rt = FakeBridge::default();
    let mut exec = Executor::new(&config(SamplerSource::HostArgmax, true), &model())
        .with_unified_kv(kv_for(&config(SamplerSource::HostArgmax, true), &model()));
    exec.initialize(&mut rt);

    // GraphCaptureManager exists but warmup hasn't run, so the count
    // is still 0. The `Some` vs `None` distinction is observable via
    // a separate `warmup_graph_capture` call landing entries (covered
    // in the GPU integration test in T17 where warmup actually runs).
    assert_eq!(exec.graph_captured_count(), 0);
}

#[test]
fn graph_capture_disabled_for_capture_incompatible_schema() {
    // A KV group whose dispatch-metadata schema is a 2-field record is not
    // capture-compatible. Enabling graph capture must fall back to eager
    // (no manager built) rather than panicking in warmup's `>= 4` assert.
    let mut rt = FakeBridge::default();
    let mut m = model();
    m.kv_cache_configs[0].dispatch_metadata = DispatchMetadataSchema {
        fields: smallvec![
            DispatchMetadataField::BatchSize,
            DispatchMetadataField::MaxCacheValidLen,
        ],
        ..Default::default()
    };
    let mut exec = Executor::new(&config(SamplerSource::HostArgmax, true), &m)
        .with_unified_kv(kv_for(&config(SamplerSource::HostArgmax, true), &m));
    exec.initialize(&mut rt);
    // Guard set graph_capture = None, so warmup short-circuits before touching
    // the fakes — no panic, no captured graphs.
    ExecutorTrait::warmup_graph_capture(&mut exec, &mut rt);
    assert_eq!(exec.graph_captured_count(), 0);
}

#[test]
fn initialize_wires_persistent_input_map() {
    let mut rt = FakeBridge::default();
    let mut exec = Executor::new(&config(SamplerSource::HostArgmax, false), &model())
        .with_unified_kv(kv_for(&config(SamplerSource::HostArgmax, false), &model()));
    exec.initialize(&mut rt);

    // PIM::new on the default ModelParams allocates the tokens + row-
    // offsets buffers (one shared stager arena at this size) and creates
    // the input map with the `return_n_logits` scalar wired. A regression
    // that drops PIM construction (or moves it elsewhere) shows up here.
    assert!(
        rt.alloc_calls >= 1,
        "expected ≥1 alloc_gpu_tensor (the arena holding tokens and row_offsets); got {}",
        rt.alloc_calls,
    );
    assert_eq!(rt.create_input_map_calls, 1);
    assert!(rt.wire_scalar_slot_calls >= 1);
}

#[test]
fn shutdown_after_initialize_releases_components() {
    let mut rt = FakeBridge::default();
    let mut exec = Executor::new(&config(SamplerSource::HostArgmax, true), &model())
        .with_unified_kv(kv_for(&config(SamplerSource::HostArgmax, true), &model()));
    exec.initialize(&mut rt);
    ExecutorTrait::shutdown(&mut exec);

    // After shutdown, graph-capture manager is gone → count reports 0.
    // Subsequent shutdown stays idempotent.
    assert_eq!(exec.graph_captured_count(), 0);
    ExecutorTrait::shutdown(&mut exec);
}

#[test]
fn shutdown_clears_the_vision_embedding_cache() {
    // The cache Arc is shared with the scheduler, so shutdown dropping the
    // executor's handle alone would keep every cached embedding (hundreds of
    // MiB at real geometry) alive — it must clear the contents.
    let cfg = Config {
        vision_mef_path: "/fake/vision.mef".to_owned(),
        max_vision_cache_bytes: 1024,
        ..Config::default()
    };
    let mut exec = Executor::new(&cfg, &model()).with_unified_kv(kv_for(&cfg, &model()));
    let cache = exec
        .facts()
        .vision_cache
        .expect("vision config builds the embedding cache");
    cache
        .lock()
        .unwrap()
        .insert(7, std::sync::Arc::from(vec![0u8; 8].into_boxed_slice()), 2);
    assert_eq!(cache.lock().unwrap().len(), 1);

    ExecutorTrait::shutdown(&mut exec);
    assert!(
        cache.lock().unwrap().is_empty(),
        "shutdown must clear the shared vision embedding cache"
    );
}

// ---- Vision weight binding ---------------------------------------------------

/// Where a re-exec'd child's `init_mef_with_weights_named` records its call.
const VISION_INIT_RECORD_ENV: &str = "MACH_VISION_INIT_RECORD";

/// A fresh directory under the system temp dir, removed on drop.
struct ScratchDir(std::path::PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("engine-rt-executor-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn path_in(dir: &Path, name: &str) -> String {
    dir.join(name).to_string_lossy().into_owned()
}

fn write_safetensors(dest: &str, tensors: &[(&str, &str, &[usize], Vec<u8>)]) {
    use std::io::Write;
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()],
            }),
        );
        offset += bytes.len();
    }
    let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut file = std::fs::File::create(dest).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header).unwrap();
    for (.., bytes) in tensors {
        file.write_all(bytes).unwrap();
    }
}

fn vision_config(dir: &Path) -> Config {
    std::fs::write(dir.join("vision.mef"), b"a vision MEF").unwrap();
    Config {
        weights_path: dir.to_string_lossy().into_owned(),
        vision_mef_path: path_in(dir, "vision.mef"),
        max_vision_cache_bytes: 1024,
        ..config(SamplerSource::HostArgmax, false)
    }
}

/// A Gemma 4 vision checkpoint in `dir` and the model that binds it.
fn gemma_vision_model(dir: &Path) -> ModelParams {
    write_safetensors(
        &path_in(dir, "model.safetensors"),
        &[
            (
                "model.vision_tower.encoder.linear.weight",
                "BF16",
                &[2],
                vec![1; 4],
            ),
            (
                "model.language_model.embed.weight",
                "BF16",
                &[2],
                vec![2; 4],
            ),
        ],
    );
    ModelParams {
        weight_name_prefixes: smallvec![
            "model.language_model.".to_owned(),
            "model.vision_tower.".to_owned(),
        ],
        weight_name_replacements: smallvec![(".linear.".to_owned(), ".".to_owned())],
        vision_family: VisionFamily::Gemma4,
        ..model()
    }
}

/// Gemma 4 keeps the rename-only binding: the vision submodel is initialized
/// with every checkpoint tensor under the registry's renames.
#[test]
fn initialize_binds_gemma_vision_weights_under_the_registry_renames() {
    let dir = ScratchDir::new("gemma-vision");
    let m = gemma_vision_model(&dir.0);
    let mut rt = FakeBridge::default();
    let cfg = vision_config(&dir.0);
    let mut exec = Executor::new(&cfg, &m).with_unified_kv(kv_for(&cfg, &m));
    exec.initialize(&mut rt);

    assert_eq!(rt.named_inits.len(), 1);
    let (submodel, mut names) = rt.named_inits.remove(0);
    names.sort();
    assert_eq!(submodel, engine_rt::GEMMA4_VISION_SUBMODEL_NAME);
    assert_eq!(names, ["embed.weight", "encoder.weight"]);
}

/// An artifact's planned Gemma 4 vision graph, as `mach-encoder` loads it,
/// binds the same weights as the bare MEF, initialized as the artifact role's
/// only graph, after its tree checks out against the MEF's signature.
#[test]
fn a_planned_vision_graph_binds_gemma_weights_after_the_signature_check() {
    let dir = ScratchDir::new("planned-gemma-vision");
    let m = gemma_vision_model(&dir.0);
    let plan = Arc::new(test_plans::plan("gemma4", m.hidden_size));
    let mut rt = FakeBridge {
        vision_signature: Some((
            test_plans::declared(&test_plans::inputs("gemma4")),
            test_plans::declared(&test_plans::outputs(m.hidden_size)),
        )),
        ..FakeBridge::default()
    };
    let cfg = vision_config(&dir.0);
    let _encoder = engine_rt::load_vision_encoder(&mut rt, &cfg, &m, Some(&plan));

    assert!(
        rt.named_inits.is_empty(),
        "a planned graph initializes unnamed"
    );
    let mut names = rt.weight_inits.remove(0);
    names.sort();
    assert_eq!(names, ["embed.weight", "encoder.weight"]);
}

/// A pipeline stage serving an artifact's vision graph binds the checkpoint
/// under the artifact's weight entry, not the stage model's registry renames.
#[test]
fn an_artifact_vision_graph_binds_the_weights_its_entry_names() {
    let dir = ScratchDir::new("artifact-named-vision");
    let m = gemma_vision_model(&dir.0);
    let plan = Arc::new(test_plans::plan("gemma4", m.hidden_size));
    let naming: engine_core::pipeline_artifact::WeightTransform =
        serde_json::from_value(serde_json::json!({"rules": [
            {"rule": "Ignore", "pattern": "^model\\.language_model\\.", "reason": "text"},
            {"rule": "WeightRenaming", "pattern": "^model\\.vision_tower\\.", "replacement": "tower."},
        ]}))
        .unwrap();
    let mut rt = FakeBridge {
        vision_signature: Some((
            test_plans::declared(&test_plans::inputs("gemma4")),
            test_plans::declared(&test_plans::outputs(m.hidden_size)),
        )),
        ..FakeBridge::default()
    };
    let cfg = vision_config(&dir.0);
    let _encoder = engine_rt::load_artifact_vision_encoder(&mut rt, &cfg, &plan, &naming);

    assert!(rt.named_inits.is_empty());
    assert_eq!(rt.weight_inits.remove(0), ["tower.encoder.linear.weight"]);
}

/// The driver calls `load_vision_model` before it sizes the KV pool, so the
/// encoder and its weights are resident when free memory is read; the
/// executor allocates nothing else there, and `initialize` does not load the
/// encoder a second time.
#[test]
fn load_vision_model_loads_the_encoder_before_the_pool_and_only_once() {
    let dir = ScratchDir::new("gemma-vision-preload");
    let m = gemma_vision_model(&dir.0);
    let cfg = vision_config(&dir.0);
    let mut rt = FakeBridge::default();
    let mut exec = Executor::new(&cfg, &m).with_unified_kv(kv_for(&cfg, &m));
    exec.load_vision_model(&mut rt);
    assert_eq!(
        rt.load_mef_paths,
        std::slice::from_ref(&cfg.vision_mef_path)
    );
    assert_eq!(rt.named_inits.len(), 1);
    assert_eq!(
        rt.alloc_calls, 0,
        "no KV-era buffer is allocated before sizing"
    );

    exec.initialize(&mut rt);
    assert_eq!(
        rt.named_inits.len(),
        1,
        "initialize must reuse the encoder load_vision_model built"
    );
    assert_eq!(
        rt.load_mef_paths
            .iter()
            .filter(|path| **path == cfg.vision_mef_path)
            .count(),
        1
    );
}

/// The encoder load retains the identity of the vision MEF's weight-registry
/// contract it verified — the registry digest plus the MEF binding, which
/// the driver's dKV store hash folds, so the tier keys on what the load
/// checked, never a re-read of the MEF. A revised export rekeys it —
/// including one at an unchanged registry, which is how a weight-value
/// revision and a graph-only fix both arrive; a sidecar-less export leaves
/// `Unrecorded` for the driver's unrecorded marker.
#[test]
fn load_vision_model_retains_the_verified_contracts_identity() {
    use engine_core::CheckpointIdentity;

    let identity_of = |capture: CheckpointIdentity| match capture {
        CheckpointIdentity::Verified { identity, .. } => identity,
        other => panic!("expected a verified identity, got {other:?}"),
    };
    let dir = ScratchDir::new("vision-identity");
    let m = gemma_vision_model(&dir.0);
    let cfg = vision_config(&dir.0);
    let sidecar = engine_safetensors::weight_contract_path(&cfg.vision_mef_path);
    let write_sidecar = |registry: serde_json::Value| {
        let sha = engine_core::mef_hash::mef_sha256(&cfg.vision_mef_path).unwrap();
        std::fs::write(
            &sidecar,
            serde_json::json!({"mef_sha256": sha, "weights": registry}).to_string(),
        )
        .unwrap();
    };
    // Declared under the registry's renames, matching the renamed checkpoint
    // tensors (`encoder.weight`); the bind is not exhaustive, so an
    // undeclared language tensor is fine.
    let registry = serde_json::json!({
        "encoder.weight": {"dtype": "bfloat16", "shape": [2], "device": "cpu"},
    });

    let load = || {
        let mut exec = Executor::new(&cfg, &m).with_unified_kv(kv_for(&cfg, &m));
        exec.load_vision_model(&mut FakeBridge::default());
        exec.vision_checkpoint_identity()
    };

    write_sidecar(registry.clone());
    let first = identity_of(load());
    assert_eq!(
        identity_of(load()),
        first,
        "the same export keys the same identity"
    );

    // A revised encoder export at an unchanged registry — new weight values
    // or a graph-only fix arrive as re-exported MEF bytes, re-bound to the
    // same recorded registry. The registry digest alone would keep the key;
    // the folded binding hash must rekey it.
    std::fs::write(&cfg.vision_mef_path, b"a revised vision encoder MEF").unwrap();
    write_sidecar(registry.clone());
    let revised_export = identity_of(load());
    assert_ne!(
        revised_export, first,
        "a revised encoder export must rekey the identity, registry unchanged"
    );

    // The registry half stays load-bearing: the device spelling moved
    // (still host, so the bind still verifies) — the retained identity
    // rekeys at one MEF binding.
    let mut revised = registry;
    revised["encoder.weight"]["device"] = serde_json::json!("cpu:0");
    write_sidecar(revised);
    assert_ne!(
        identity_of(load()),
        revised_export,
        "a revised registry must rekey the identity"
    );

    // A sidecar-less export verified nothing, so there is no identity to fold.
    std::fs::remove_file(&sidecar).unwrap();
    assert!(
        matches!(load(), CheckpointIdentity::Unrecorded),
        "no sidecar leaves no identity to fold"
    );
}

/// A text engine's `load_vision_model` loads nothing.
#[test]
fn load_vision_model_is_a_no_op_without_a_vision_mef() {
    let mut rt = FakeBridge::default();
    let mut exec = Executor::new(&config(SamplerSource::HostArgmax, false), &model());
    exec.load_vision_model(&mut rt);
    assert_eq!(rt.load_mef_calls, 0);
    assert_eq!(rt.init_mef_calls, 0);
}

/// The published `nvidia/MiniMax-M3-NVFP4` vision keys, with `patch_size`
/// overridden.
fn m3_config_json(patch_size: u64) -> serde_json::Value {
    let compression = serde_json::json!({"spatial_merge_size": 2, "temporal_patch_size": 2});
    serde_json::json!({
        "image_token_index": 200_025,
        "video_token_index": 200_026,
        "img_token_compression_config": compression,
        "text_config": {"hidden_size": 6144},
        "vision_config": {
            "hidden_size": 1280, "num_hidden_layers": 32, "patch_size": patch_size,
            "num_channels": 3, "img_token_compression_config": compression,
            "vision_segment_max_frames": 4,
        },
    })
}

/// MiniMax-M3's language hidden size, the vision output's row width.
const M3_HIDDEN: usize = 6144;

/// Boots a MiniMax-M3 vision executor on a tiny tower whose `config.json`
/// states `patch_size`, over a vision MEF declaring one output per device in
/// `output_devices`; reached only in a re-exec'd child, which must exit. The
/// checkpoint goes beside the parent's init record, which the parent
/// removes.
fn boot_m3_vision_child(patch_size: u64, output_devices: &[u64]) -> ! {
    let record = std::env::var(VISION_INIT_RECORD_ENV).expect("the parent sets the record path");
    let dir = Path::new(&record).parent().unwrap();
    let patch: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    write_safetensors(
        &path_in(dir, "model.safetensors"),
        &[
            (
                "vision_tower.vision_model.embeddings.patch_embedding.weight",
                "F32",
                &[2, 1, 2, 1, 1],
                patch,
            ),
            (
                "vision_tower.vision_model.pre_layrnorm.weight",
                "BF16",
                &[2],
                vec![1; 4],
            ),
            ("language_model.lm_head.weight", "BF16", &[2], vec![2; 4]),
        ],
    );
    std::fs::write(
        dir.join("config.json"),
        m3_config_json(patch_size).to_string(),
    )
    .unwrap();
    let m = ModelParams {
        vision_family: VisionFamily::MiniMaxM3,
        weight_adaptation: WeightAdaptation::MiniMaxM3 {
            num_hidden_layers: 60,
        },
        hidden_size: M3_HIDDEN,
        ..model()
    };
    let mut rt = FakeBridge {
        m3_vision_output_devices: output_devices.to_vec(),
        ..FakeBridge::default()
    };
    let cfg = vision_config(dir);
    let mut exec = Executor::new(&cfg, &m).with_unified_kv(kv_for(&cfg, &m));
    exec.initialize(&mut rt);
    // Reached only when the boot built the encoder.
    engine_core::exit_now(0);
}

/// Re-runs `test` as a child recording its vision init; the exit code and the
/// recorded `(submodel, names)`, if init was reached.
fn rerun_recording_vision_init(test: &str, child_env: &str) -> (Option<i32>, Option<String>) {
    let dir = ScratchDir::new(&format!("record-{test}"));
    let record = path_in(&dir.0, "init.txt");
    let code = std::process::Command::new(std::env::current_exe().expect("test binary path"))
        .args(["--exact", test])
        .env(child_env, "1")
        .env(VISION_INIT_RECORD_ENV, &record)
        .status()
        .expect("re-exec test binary")
        .code();
    (code, std::fs::read_to_string(&record).ok())
}

/// M3 binds its adapted vision set (the tower's names, the language tensor
/// left out), then builds its encoder over the single-device vision MEF.
#[test]
fn m3_vision_boot_binds_the_adapted_tower_and_builds_the_encoder() {
    const CHILD_ENV: &str = "MACH_M3_VISION_BOOT_CHILD";
    if std::env::var(CHILD_ENV).is_ok() {
        boot_m3_vision_child(14, &[]);
    }
    let (code, record) = rerun_recording_vision_init(
        "m3_vision_boot_binds_the_adapted_tower_and_builds_the_encoder",
        CHILD_ENV,
    );
    assert_eq!(
        code,
        Some(0),
        "an M3 vision boot over a one-device MEF serves"
    );
    assert_eq!(
        record.as_deref(),
        Some(
            "minimax_m3_vision\nvision_model.embeddings.patch_embedding.weight\n\
             vision_model.pre_layrnorm.weight"
        ),
        "the vision submodel must be initialized with the adapted tower first"
    );
}

/// A vision MEF exported at two devices takes the same inputs but declares
/// an output per device; the boot refuses it rather than run a graph that
/// copies its rows to a device the engine never reads.
#[test]
fn m3_vision_boot_refuses_a_two_device_vision_export() {
    const CHILD_ENV: &str = "MACH_M3_VISION_TP2_CHILD";
    if std::env::var(CHILD_ENV).is_ok() {
        boot_m3_vision_child(14, &[0, 1]);
    }
    let (code, record) = rerun_recording_vision_init(
        "m3_vision_boot_refuses_a_two_device_vision_export",
        CHILD_ENV,
    );
    assert_eq!(code, Some(1));
    assert!(record.is_some(), "the refusal follows the init it inspects");
}

/// A checkpoint whose `vision_config` differs from the hardcoded geometry is
/// refused before the vision MEF initializes.
#[test]
fn m3_vision_boot_refuses_a_mismatched_vision_config_before_init() {
    const CHILD_ENV: &str = "MACH_M3_VISION_CONFIG_CHILD";
    if std::env::var(CHILD_ENV).is_ok() {
        boot_m3_vision_child(16, &[]);
    }
    let (code, record) = rerun_recording_vision_init(
        "m3_vision_boot_refuses_a_mismatched_vision_config_before_init",
        CHILD_ENV,
    );
    assert_eq!(code, Some(1));
    assert_eq!(record, None, "the refusal must precede the vision MEF init");
}

#[test]
fn executor_satisfies_send_sync() {
    fn assert_executor<T: ExecutorTrait>() {}
    assert_executor::<Executor>();
}

/// MiniMax-M3.1's `DSpark` pair loads its own adapter, not the block
/// adapter (which would refuse the model and serve on without spec), and a
/// failed init is fatal. The fixture's spec MEF does not exist, so the init
/// fails.
#[test]
fn minimax_m3_dspark_loads_its_own_adapter_and_a_failed_init_is_fatal() {
    const CHILD_ENV: &str = "MACH_M3_DSPARK_INIT_CHILD";
    if std::env::var(CHILD_ENV).is_ok() {
        const M31: &str = "modular/MiniMax-M3.1-preview-tp";
        let mut cfg = config(SamplerSource::HostArgmax, false);
        cfg.spec = SpecDecodeConfig {
            enabled: true,
            k: 7,
            algorithm: SpecAlgorithm::Dflash,
            spec_model_path: "/ckpt/MiniMax-M3.1/dspark".to_owned(),
            spec_mef_path: "/mefs/m31-dspark-spec.mef".to_owned(),
            ring_rollback: false,
            adaptive_widths: None,
        };
        let mut m = engine_core::model_registry::params_for_id(M31).expect("registered");
        m.kv_cache_configs.push(
            engine_core::model_registry::spec_draft_kv_group(M31, SpecAlgorithm::Dflash)
                .expect("declared"),
        );
        let mut exec = Executor::new(&cfg, &m).with_unified_kv(kv_for(&cfg, &m));
        let mut rt = FakeBridge::default();
        exec.load_spec_model(&mut rt);
        // Reached only if the init warned and served on.
        engine_core::exit_now(0);
    }
    assert_eq!(
        rerun_as_child(
            "minimax_m3_dspark_loads_its_own_adapter_and_a_failed_init_is_fatal",
            CHILD_ENV,
        ),
        Some(1),
        "a failed MiniMax-M3.1 DSpark init must abort (exit 1), not fall back"
    );
}

/// The Gemma MTP init runs in `load_spec_model`, before the driver sizes the
/// KV pool: on a spec-only load its fused graph holds the only copy of the
/// target weights. The fake bridge declares no spec inputs, so the init fails,
/// which is what makes it observable.
#[test]
fn load_spec_model_runs_the_gemma_mtp_init_before_the_kv_pool() {
    const CHILD_ENV: &str = "MACH_GEMMA_SPEC_PRELOAD_CHILD";
    if std::env::var(CHILD_ENV).is_ok() {
        let mut cfg = config(SamplerSource::HostArgmax, false);
        cfg.spec.enabled = true;
        cfg.spec.spec_mef_path = "/mefs/spec.mef".to_owned();
        cfg.spec.spec_model_path = "/models/draft".to_owned();
        let mut rt = FakeBridge::default();
        let mut exec = Executor::new(&cfg, &spec_model());
        exec.load_spec_model(&mut rt);
        engine_core::exit_now(0);
    }
    assert_eq!(
        rerun_as_child(
            "load_spec_model_runs_the_gemma_mtp_init_before_the_kv_pool",
            CHILD_ENV
        ),
        Some(1),
        "a failed Gemma MTP init must abort from load_spec_model, not fall back"
    );
}

/// Re-exec this test binary on one test with `child_env` set; its exit code.
fn rerun_as_child(test: &str, child_env: &str) -> Option<i32> {
    std::process::Command::new(std::env::current_exe().expect("test binary path"))
        .args(["--exact", test])
        .env(child_env, "1")
        .status()
        .expect("re-exec test binary")
        .code()
}

// ---- Spec-decode integration tests ------------------------------------------

/// Config with spec decode enabled (k=2), which resolves to the Gemma MTP
/// adapter; a test installs [`InertSpecStep`] in its place.
fn spec_config() -> Config {
    Config {
        max_batch_size: 4,
        max_seq_len: 128,
        sampler: SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.0,
            top_k: 50,
            top_p: 1.0,
            min_p: 0.0,
            seed: 42,
            thinking_temperature: None,
        },
        spec: SpecDecodeConfig {
            enabled: true,
            k: 2,
            algorithm: SpecAlgorithm::Mtp,
            spec_model_path: String::new(),
            spec_mef_path: String::new(),
            ring_rollback: false,
            adaptive_widths: None,
        },
        ..Config::default()
    }
}

fn make_decode_seq(id: u64) -> SequenceInfo {
    SequenceInfo {
        id: RequestId(id),
        active_tokens: smallvec![1],
        cached_token_count: 0,
        page_ids: smallvec![],
        is_prefilling: false,
        token_mask: None,
        images: smallvec![],
        ..Default::default()
    }
}

/// Execute takes the spec path and bypasses `execute_model` for an eligible
/// decode batch with draft tokens. [`InertSpecStep`] accepts all k drafts, so
/// each row has k+1 == 3 committed tokens.
#[test]
fn spec_path_execute_returns_k_plus_one_tokens_per_row() {
    let mut rt = FakeBridge::default();
    let kv = kv_for(&spec_config(), &model());
    let mut exec = Executor::new(&spec_config(), &model()).with_unified_kv(kv.clone());
    exec.set_max_spec_executor(InertSpecStep::default());
    exec.initialize(&mut rt);

    // Build a decode-only batch with 2 sequences.
    let mut batch = ReadyBatch::default();
    batch.sequences.push(make_decode_seq(1));
    batch.sequences.push(make_decode_seq(2));

    // Attach k=2 draft tokens per row.
    let draft_tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> =
        smallvec![smallvec![10, 11], smallvec![20, 21]];
    batch.set_spec_draft_tokens(draft_tokens, 2).unwrap();
    batch.spec_plan = engine_core::ready_batch::SpecStepPlan::Verify { k: 2 };
    attach_steps(&kv, &mut batch);

    // execute() must NOT call execute_model (which is unimplemented!) —
    // the spec path bypasses the forward pass entirely.
    let result = ExecutorTrait::execute(&mut exec, &mut rt, batch);

    assert_eq!(result.sampled_tokens.len(), 2, "one row per sequence");
    for (i, row) in result.sampled_tokens.iter().enumerate() {
        assert_eq!(
            row.len(),
            3, // k+1 (all k=2 drafts accepted)
            "sequence {i}: expected k+1=3 committed tokens, got {}",
            row.len()
        );
    }
}

// ---- GemmaMtpSpecStepExecutor unit tests ------------------------------------

/// Spec input assembly follows `ReadyBatch` row order and computes the scalar
/// extrema consumed by the fused sampler.
#[test]
fn spec_sampling_params_follow_rows_and_compute_extrema() {
    use engine_rt::GemmaMtpSpecStepExecutor;

    let m = model(); // 1 KV cache group
    assert_eq!(
        m.kv_cache_configs.len(),
        1,
        "model() has 1 KV group: num_kv_groups will be 1"
    );

    let mut batch = ReadyBatch {
        sequences: smallvec![
            SequenceInfo {
                id: RequestId(1),
                sampling: SamplerConfig {
                    repetition_penalty: 1.0,
                    temperature: 0.0,
                    top_k: 50_000,
                    top_p: 1.0,
                    min_p: 0.0,
                    seed: 101,
                    thinking_temperature: None,
                },
                ..Default::default()
            },
            SequenceInfo {
                id: RequestId(2),
                sampling: SamplerConfig {
                    repetition_penalty: 1.0,
                    temperature: 0.7,
                    top_k: 20,
                    top_p: 0.8,
                    min_p: 0.0,
                    seed: 202,
                    thinking_temperature: None,
                },
                ..Default::default()
            },
            SequenceInfo {
                id: RequestId(3),
                sampling: SamplerConfig {
                    repetition_penalty: 1.0,
                    temperature: 1.1,
                    top_k: 5,
                    top_p: 0.4,
                    min_p: 0.0,
                    seed: 303,
                    thinking_temperature: None,
                },
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch);
    assert_eq!(sampling.per_row_seed.as_slice(), &[101, 202, 303]);
    assert_eq!(sampling.per_row_temperature.as_slice(), &[0.0, 0.7, 1.1]);
    assert_eq!(
        sampling.per_row_top_k.as_slice(),
        &[1, 20, 5],
        "greedy rows must coerce effective top_k to one"
    );
    assert_eq!(sampling.per_row_top_p.as_slice(), &[1.0, 0.8, 0.4]);
    assert_eq!(sampling.max_k, 20);
    assert!((sampling.min_top_p - 0.4).abs() < f32::EPSILON);

    batch.sequences.swap(0, 2);
    let reordered = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch);
    assert_eq!(reordered.per_row_seed.as_slice(), &[303, 202, 101]);
    assert_eq!(reordered.per_row_temperature.as_slice(), &[1.1, 0.7, 0.0]);
    assert_eq!(reordered.per_row_top_k.as_slice(), &[5, 20, 1]);
    assert_eq!(reordered.per_row_top_p.as_slice(), &[0.4, 0.8, 1.0]);
    assert_eq!(reordered.max_k, 20);
    assert!((reordered.min_top_p - 0.4).abs() < f32::EPSILON);
}

#[test]
fn spec_sampling_params_are_derived_for_prefill_rows() {
    use engine_rt::GemmaMtpSpecStepExecutor;

    let batch = ReadyBatch {
        sequences: smallvec![
            SequenceInfo {
                id: RequestId(1),
                is_prefilling: true,
                sampling: SamplerConfig {
                    repetition_penalty: 1.0,
                    temperature: 0.0,
                    top_k: 99,
                    top_p: 0.75,
                    min_p: 0.0,
                    seed: 11,
                    thinking_temperature: None,
                },
                ..Default::default()
            },
            SequenceInfo {
                id: RequestId(2),
                is_prefilling: true,
                sampling: SamplerConfig {
                    repetition_penalty: 1.0,
                    temperature: 0.0,
                    top_k: 7,
                    top_p: 0.5,
                    min_p: 0.0,
                    seed: 22,
                    thinking_temperature: None,
                },
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch);
    assert_eq!(sampling.per_row_seed.as_slice(), &[11, 22]);
    assert_eq!(sampling.per_row_top_k.as_slice(), &[1, 1]);
    assert_eq!(sampling.max_k, 1);
    assert!((sampling.min_top_p - 0.5).abs() < f32::EPSILON);
}

#[test]
fn spec_overlap_helpers_do_not_admit_an_adapter_without_launch_support() {
    let config = Config {
        overlap_enabled: true,
        overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
        overlap_realize_drafts_mef_path: "/fake/drafts".into(),
        overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
        spec: SpecDecodeConfig {
            enabled: true,
            k: 3,
            spec_model_path: "/fake/draft".into(),
            spec_mef_path: "/fake/spec".into(),
            ..SpecDecodeConfig::default()
        },
        ..config(SamplerSource::HostArgmax, false)
    };
    for capable in [false, true] {
        let mut rt = FakeBridge::default();
        let mut exec =
            Executor::new(&config, &spec_model()).with_unified_kv(kv_for(&config, &spec_model()));
        exec.initialize(&mut rt);
        exec.set_max_spec_executor(InertSpecStep {
            overlap: capable,
            ..InertSpecStep::default()
        });
        assert_eq!(exec.spec_overlap_capable(), capable);
    }
}
