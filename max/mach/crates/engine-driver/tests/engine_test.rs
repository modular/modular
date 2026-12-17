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
//! Smoke tests for the [`Engine`] driver. The full execute path goes
//! through `RuntimeBridge`'s GPU C API, which we can't drive from a
//! fake without hitting the [`project_capi_handle_blocks_fake_bridge`]
//! limitation. These tests inject a `FakeExecutor` whose `execute`
//! short-circuits the GPU path entirely, so we can verify the
//! scheduler↔executor wiring, lifecycle, and submit/poll surface
//! without touching real GPU resources.

#![allow(clippy::disallowed_methods, reason = "registry fixtures")]
#![allow(clippy::disallowed_types, reason = "registry boot fixtures")]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::items_after_statements
)]

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::{
    CompiledModelHandle, Config, Dtype, InputSlotMap, KVCacheConfig, LaunchedBatch, ModelHandle,
    ModelParams, OverlapError, RequestId, SampledToken, SamplerCapabilities, StepOverlap,
    Submission, SubmitKind, TensorHandle, TensorMapHandle, TextSubmit,
    ready_batch::{ExecutionResult, ReadyBatch, SpecStepPlan},
    traits::{Executor as ExecutorTrait, RuntimeBridge},
};
use engine_driver::Engine;
use smallvec::{SmallVec, smallvec};

// ---- FakeExecutor -----------------------------------------------------------

/// Minimal `Executor` impl that records every `execute` call and
/// returns a synthetic result. Bypasses the real `engine_rt::Executor`
/// so tests don't need a working `RuntimeBridge`.
struct FakeExecutor {
    execute_calls: Arc<AtomicUsize>,
    idle_calls: Arc<AtomicUsize>,
    sampled_token: i64,
    capabilities: SamplerCapabilities,
    /// Device bytes `load_spec_model` takes, as a spec MEF's weights would.
    spec_model_bytes: usize,
    /// Device bytes `load_vision_model` takes, as a vision MEF's weights would.
    vision_model_bytes: usize,
}

impl FakeExecutor {
    fn new() -> (Self, Arc<AtomicUsize>) {
        Self::with_sampled_token(0)
    }

    fn with_sampled_token(sampled_token: i64) -> (Self, Arc<AtomicUsize>) {
        let counter = Arc::new(AtomicUsize::new(0));
        (
            Self {
                execute_calls: Arc::clone(&counter),
                idle_calls: Arc::new(AtomicUsize::new(0)),
                sampled_token,
                capabilities: SamplerCapabilities {
                    grammar_masks: true,
                    sampling_params: true,
                    min_tokens_mask: false,
                },
                spec_model_bytes: 0,
                vision_model_bytes: 0,
            },
            counter,
        )
    }
}

impl ExecutorTrait for FakeExecutor {
    fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

    fn load_spec_model(&mut self, _: &mut dyn RuntimeBridge) {
        PRELOADED_MODEL_BYTES.set(PRELOADED_MODEL_BYTES.get() + self.spec_model_bytes);
    }

    fn load_vision_model(&mut self, _: &mut dyn RuntimeBridge) {
        PRELOADED_MODEL_BYTES.set(PRELOADED_MODEL_BYTES.get() + self.vision_model_bytes);
    }

    fn idle_step(&mut self, _: &mut dyn RuntimeBridge) -> bool {
        self.idle_calls.fetch_add(1, Ordering::Relaxed);
        true
    }

    fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        self.execute_calls.fetch_add(1, Ordering::Relaxed);
        // Return one zero-token-per-sequence so the scheduler can
        // advance every request that was in the batch.
        let batch_size = batch.batch_size();
        let mut sampled: SmallVec<[SmallVec<[SampledToken; 4]>; 32]> =
            SmallVec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let mut row: SmallVec<[SampledToken; 4]> = SmallVec::new();
            row.push(SampledToken::new(self.sampled_token));
            sampled.push(row);
        }
        ExecutionResult {
            batch,
            sampled_tokens: sampled,
            ..Default::default()
        }
    }

    fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}

    fn shutdown(&mut self) {}

    fn graph_captured_count(&self) -> usize {
        0
    }

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            sampler: self.capabilities,
            ..engine_core::ExecutorFacts::default()
        }
    }
}

// ---- GatedExecutor ----------------------------------------------------------

/// Records each received batch and blocks inside `execute()` until the
/// test releases that batch index. Lets a test observe the loop's state
/// while a forward pass is outstanding.
#[derive(Clone)]
struct GatedExecutor {
    /// Total batches received so far (incremented at the top of each
    /// `execute()` call before any blocking).
    received: Arc<AtomicUsize>,
    /// Test releases batch N by setting `released >= N + 1` and
    /// notifying. `execute()` waits until `released > my_index`.
    release: Arc<(Mutex<usize>, Condvar)>,
}

impl GatedExecutor {
    fn new() -> Self {
        Self {
            received: Arc::new(AtomicUsize::new(0)),
            release: Arc::new((Mutex::new(0), Condvar::new())),
        }
    }

    fn release_one(&self) {
        let (lock, cvar) = &*self.release;
        let mut guard = lock.lock().expect("release mutex poisoned");
        *guard += 1;
        cvar.notify_all();
    }
}

impl ExecutorTrait for GatedExecutor {
    fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

    fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        let my_index = self.received.fetch_add(1, Ordering::AcqRel);
        let (lock, cvar) = &*self.release;
        let mut guard = lock.lock().expect("release mutex poisoned");
        while *guard <= my_index {
            guard = cvar.wait(guard).expect("release wait poisoned");
        }
        drop(guard);

        let batch_size = batch.batch_size();
        let mut sampled: SmallVec<[SmallVec<[SampledToken; 4]>; 32]> =
            SmallVec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let mut row: SmallVec<[SampledToken; 4]> = SmallVec::new();
            row.push(SampledToken::new(0));
            sampled.push(row);
        }
        ExecutionResult {
            batch,
            sampled_tokens: sampled,
            ..Default::default()
        }
    }

    fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}

    fn shutdown(&mut self) {}

    fn graph_captured_count(&self) -> usize {
        0
    }
}

// ---- PanickingExecutor ------------------------------------------------------

/// Panics on first `execute` call. Used to exercise the post-poison
/// shutdown path: when the loop thread panics mid-`execute`, the
/// shared `Arc<Mutex<Option<Box<dyn Executor>>>>` ends up poisoned,
/// and `Engine::shutdown` must recover instead of double-panicking
/// and skipping `exec.shutdown()`.
///
/// Both `panicked` (set just before the panic) and `shutdown_calls`
/// (incremented in `shutdown`) are observable from the test driver,
/// so the regression guard can wait for the panic deterministically
/// and assert that `exec.shutdown()` actually ran after recovery —
/// the leak-prevention contract the bd task names.
struct PanickingExecutor {
    panicked: Arc<AtomicBool>,
    shutdown_calls: Arc<AtomicUsize>,
}

impl PanickingExecutor {
    fn new() -> (Self, Arc<AtomicBool>, Arc<AtomicUsize>) {
        let panicked = Arc::new(AtomicBool::new(false));
        let shutdown_calls = Arc::new(AtomicUsize::new(0));
        (
            Self {
                panicked: Arc::clone(&panicked),
                shutdown_calls: Arc::clone(&shutdown_calls),
            },
            panicked,
            shutdown_calls,
        )
    }
}

impl ExecutorTrait for PanickingExecutor {
    fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

    fn execute(&mut self, _: &mut dyn RuntimeBridge, _: ReadyBatch) -> ExecutionResult {
        // Signal *before* panicking so the test driver can observe
        // the panic deterministically instead of guessing with sleep.
        self.panicked.store(true, Ordering::Release);
        panic!("PanickingExecutor: simulated worker-thread panic");
    }

    fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}

    fn shutdown(&mut self) {
        self.shutdown_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn graph_captured_count(&self) -> usize {
        0
    }
}

// ---- FakeRuntimeBridge ------------------------------------------------------

/// All-null `RuntimeBridge` so the engine's init path doesn't try to
/// hit real MAX. Methods that the test execute path never reaches
/// stay as `unimplemented!()`. It reports no device memory unless given
/// some, which leaves the configured KV budget in place.
#[derive(Default)]
struct FakeRuntimeBridge {
    free_bytes: usize,
    total_bytes: usize,
    indexer_input_size: Option<u64>,
}

unsafe impl Sync for FakeRuntimeBridge {}

impl RuntimeBridge for FakeRuntimeBridge {
    fn input_size_bytes(&self, _: usize) -> Option<u64> {
        self.indexer_input_size
    }

    fn target_checkpoint_identity(&self) -> engine_core::CheckpointIdentity {
        engine_core::CheckpointIdentity::Unrecorded
    }

    fn alloc_gpu_tensor(&mut self, _: &str, _: &[i64], _: Dtype) -> TensorHandle {
        TensorHandle::null()
    }
    fn upload_to_gpu(&mut self, _: &str, _: &[u8], _: &[i64], _: Dtype) -> TensorHandle {
        TensorHandle::null()
    }
    fn create_view(&self, _: &TensorHandle, _: &[i64], _: Dtype) -> TensorHandle {
        unimplemented!()
    }
    fn create_view_at(&self, _: &TensorHandle, _: usize, _: &[i64], _: Dtype) -> TensorHandle {
        unimplemented!("create_view_at: not exercised by this fake")
    }

    fn zero_tensor_range(&mut self, _: &TensorHandle, _: usize, _: usize) {
        unimplemented!("zero_tensor_range: no state pool in these tests")
    }
    fn copy_tensor_range(
        &mut self,
        _: &TensorHandle,
        _: usize,
        _: &TensorHandle,
        _: usize,
        _: usize,
    ) {
        unimplemented!("copy_tensor_range: no state pool in these tests")
    }
    fn copy_to_tensor(&mut self, _: &TensorHandle, _: &[u8]) {
        unimplemented!()
    }
    fn create_input_map(&mut self, _: usize) -> TensorMapHandle {
        TensorMapHandle::null()
    }
    fn wire_slot(&mut self, _: &mut TensorMapHandle, _: usize, _: &TensorHandle) {}
    unsafe fn wire_scalar_slot(
        &mut self,
        _: &mut TensorMapHandle,
        _: usize,
        _: *mut u8,
        _: &[i64],
        _: Dtype,
    ) {
    }
    fn execute_model(&mut self, _: u64, _: &mut TensorMapHandle) -> TensorMapHandle {
        unimplemented!()
    }
    fn execute_model_with(
        &mut self,
        _: u64,
        _: &ModelHandle,
        _: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        unimplemented!()
    }
    fn capture_graph(&mut self, _: u64, _: u64, _: &mut TensorMapHandle) -> TensorMapHandle {
        unimplemented!()
    }
    fn replay_graph(&mut self, _: u64, _: u64, _: &mut TensorMapHandle) {
        unimplemented!()
    }
    fn get_tensor_from_map(&mut self, _: &mut TensorMapHandle, _: &str) -> TensorHandle {
        unimplemented!()
    }
    fn copy_tensor_to_host(&mut self, _: &TensorHandle) -> TensorHandle {
        unimplemented!()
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
    fn load_mef(&mut self, _: &str) -> CompiledModelHandle {
        CompiledModelHandle::null()
    }
    fn init_mef(&mut self, _: &CompiledModelHandle) -> ModelHandle {
        ModelHandle::null()
    }
    unsafe fn init_mef_with_weights(
        &mut self,
        _: &CompiledModelHandle,
        _: &[&str],
        _: &[*const u8],
    ) -> ModelHandle {
        ModelHandle::null()
    }
    fn gpu_sm_count(&self) -> usize {
        132
    }
    fn free_gpu_memory_bytes(&self) -> usize {
        self.free_bytes.saturating_sub(PRELOADED_MODEL_BYTES.get())
    }
    fn total_gpu_memory_bytes(&self) -> usize {
        self.total_bytes
    }
}

thread_local! {
    /// Spec and vision MEF weight bytes `FakeExecutor`'s pre-sizing loads
    /// have made resident on this test thread; `FakeRuntimeBridge` reports
    /// them as used.
    static PRELOADED_MODEL_BYTES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

// ---- FakeKVCache ------------------------------------------------------------

// ---- Fixtures ---------------------------------------------------------------

fn small_config() -> Config {
    Config {
        max_batch_size: 4,
        max_seq_len: 32,
        ..Config::default()
    }
}

fn small_model() -> ModelParams {
    ModelParams::default()
}

/// A model whose decoder takes image rows, as a vision decoder does. Boot
/// refuses a vision MEF on a decoder without them.
fn small_vision_model() -> ModelParams {
    ModelParams {
        input_slots: InputSlotMap {
            image_embeddings: 3,
            image_token_indices: 4,
            ..InputSlotMap::default()
        },
        ..small_model()
    }
}

fn test_engine() -> Engine {
    engine_with(
        small_config(),
        small_model(),
        Box::new(FakeRuntimeBridge::default()),
    )
}

// ---- Tests ------------------------------------------------------------------

#[test]
fn new_then_drop_is_safe_without_initialize() {
    let _engine = test_engine();
    // Drop runs `shutdown` which must be a no-op in the
    // Uninitialized state.
}

#[test]
fn initialize_then_shutdown_is_clean() {
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    engine.shutdown();
    // Second shutdown should be a no-op.
    engine.shutdown();
}

#[test]
#[should_panic(expected = "multi-device serving")]
fn multi_device_engine_initialize_panics() {
    // The built-in engine path collides at >1 device without device-major
    // expansion; Engine::initialize must reject it for direct embedders (the
    // guard is unconditional, so it fires even with an injected executor).
    let mut config = small_config();
    config.device_ordinals = vec![0, 1];
    let mut engine = engine_with(
        config,
        small_model(),
        Box::new(FakeRuntimeBridge::default()),
    );
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
}

/// A downgrade wakes a parked loop, whose next construct takes it: an idle
/// decoder reports `full` without waiting for a request.
#[test]
fn a_downgrade_wakes_an_idle_loop() {
    use engine_core::EngineHandle;

    let (fake, _) = FakeExecutor::new();
    let mut engine = test_engine();
    engine.initialize(Some(Box::new(fake)), None);
    let requests = engine
        .scheduler_mut()
        .expect("initialized, not running")
        .request_manager();
    engine.run();
    // Long enough for the loop to reach its park with nothing queued.
    std::thread::sleep(Duration::from_millis(100));

    engine.downgrade_import_output_reserve();
    let start = Instant::now();
    while requests.output_reserve_downgrade_pending() {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "a parked loop must wake for the downgrade"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    engine.shutdown();
}

/// `--max-queue-size`: a request that arrives with the cap already waiting is
/// refused before it gets an id or stream, and room comes back as soon as a
/// waiting request is admitted to a batch.
#[test]
fn max_queue_size_sheds_at_the_cap_and_admits_again_once_the_queue_drains() {
    let mut engine = engine_with(
        Config {
            max_queue_size: 2,
            ..small_config()
        },
        small_model(),
        Box::new(FakeRuntimeBridge::default()),
    );
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);

    let first = engine
        .submit_polling(Submission::text(&[7], 1, true))
        .expect("under the cap");
    let second = engine
        .submit_polling(Submission::text(&[8], 1, true))
        .expect("under the cap");
    let err = engine
        .submit_polling(Submission::text(&[9], 1, true))
        .expect_err("the cap is reached");
    assert_eq!(
        err,
        engine_core::EngineError::QueueFull {
            queued: 2,
            max_queue_size: 2,
        }
    );
    // The streaming entry point sheds the same way, before a stream exists.
    assert!(matches!(
        engine.submit(Submission::text(&[9], 1, true)),
        Err(engine_core::EngineError::QueueFull { .. })
    ));

    let mut steps = 0_usize;
    while engine.step() {
        steps += 1;
        assert!(steps < 32, "step looped too many times, got {steps}");
    }
    assert_eq!(engine.poll(first).expect("poll"), Some(vec![0_i64]));
    assert_eq!(engine.poll(second).expect("poll"), Some(vec![0_i64]));

    let third = engine
        .submit_polling(Submission::text(&[9], 1, true))
        .expect("the queue drained, so there is room again");
    while engine.step() {}
    assert_eq!(engine.poll(third).expect("poll"), Some(vec![0_i64]));
}

#[test]
fn unset_max_queue_size_never_sheds() {
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    for token in 0..64 {
        engine
            .submit_polling(Submission::text(&[token], 1, true))
            .expect("unbounded by default");
    }
}

#[test]
fn step_returns_false_when_no_work() {
    let mut engine = test_engine();
    let (fake, calls) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    assert!(!engine.step(), "step with empty queue must return false");
    assert_eq!(
        calls.load(Ordering::Relaxed),
        0,
        "no executor calls when nothing is scheduled"
    );
}

#[test]
fn step_drives_a_request_to_completion() {
    // `step()` runs one iteration of the loop on the caller's thread — the
    // same `plain_step` `run()` calls. Exercise the happy path here, off the
    // loop thread, so a break in `construct_batch → execute → advance` fails
    // with no timing involved.
    let mut engine = test_engine();
    let (fake, calls) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);

    let id = engine
        .submit_polling(Submission::text(&[7], 1, true))
        .expect("submit");

    // Drive the engine until the queue drains. With `max_new_tokens=1`
    // + `ignore_eos=true` + FakeExecutor always returning token 0,
    // the request completes after the prefill + one decode step.
    let mut steps = 0_usize;
    while engine.step() {
        steps += 1;
        // Safety net: stepping must not spin forever in this fixture.
        assert!(steps < 16, "step looped too many times, got {steps}");
    }

    assert_eq!(engine.poll(id).expect("poll"), Some(vec![0_i64]));
    assert!(calls.load(Ordering::Relaxed) >= 1);
}

// ---- AdaptiveWidthExecutor ---------------------------------------------------

/// A [`FakeExecutor`] whose boot cost table the driver hands to the
/// scheduler, returning one non-EOS token per row so every verify step
/// accepts nothing and the controller trains toward the narrow width.
struct AdaptiveWidthExecutor {
    plans: Arc<Mutex<Vec<SpecStepPlan>>>,
}

impl AdaptiveWidthExecutor {
    fn new() -> (Self, Arc<Mutex<Vec<SpecStepPlan>>>) {
        let plans = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                plans: Arc::clone(&plans),
            },
            plans,
        )
    }
}

impl ExecutorTrait for AdaptiveWidthExecutor {
    fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

    fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        self.plans
            .lock()
            .expect("plans poisoned")
            .push(batch.spec_plan);
        let rows = batch.batch_size();
        // Every spec forward proposes K drafts per row, whatever width the
        // step verifies: the flow-back contract is width-independent.
        let k = 7;
        ExecutionResult {
            batch,
            sampled_tokens: (0..rows).map(|_| smallvec![SampledToken::new(7)]).collect(),
            request_errors: Vec::new(),
            spec_next_draft_tokens: Some((0..rows).map(|_| smallvec![7_i64; k]).collect()),
            spec_next_draft_scores: None,
            spec_verify_lengths: None,
            step_timing: None,
        }
    }

    fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}

    fn shutdown(&mut self) {}

    fn graph_captured_count(&self) -> usize {
        0
    }

    fn captured_verify_costs(&self) -> Vec<engine_core::CapturedVerifyCost> {
        [(1_usize, 0.1_f64), (7, 1.0)]
            .iter()
            .map(|&(width, time)| engine_core::CapturedVerifyCost {
                width,
                rows: 1,
                cache_length: 64,
                step_time_s: Some(time),
            })
            .collect()
    }

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            sampler: SamplerCapabilities {
                grammar_masks: true,
                sampling_params: true,
                min_tokens_mask: false,
            },
            ..engine_core::ExecutorFacts::default()
        }
    }
}

/// The boot's verify-cost table reaches the scheduler through
/// [`Engine::from_parts`], the artifact boot's hand-off: the executor's
/// `captured_verify_costs` is the only source the width choice reads, so a
/// dropped hand-off leaves the choice at K with no error.
#[test]
fn the_boot_cost_table_reaches_the_scheduler_and_narrows_the_choice() {
    use engine_core::{SpecAlgorithm, SpecDecodeConfig};
    use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy};

    // A spec MEF fixture: bytes plus the sidecar that binds them.
    let dir = std::env::temp_dir().join(format!("mach-adaptive-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("spec.mef");
    std::fs::write(&mef, b"adaptive").expect("mef");
    let mef_path = mef.to_string_lossy().into_owned();
    let sha = engine_core::mef_hash::mef_sha256(&mef_path).expect("hash");
    std::fs::write(
        mef.with_extension("input-spec.json"),
        format!(r#"{{"mef_sha256":"{sha}","acceptance_mode":"greedy"}}"#),
    )
    .expect("sidecar");

    let model = ModelParams {
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 64,
            ..Default::default()
        }],
        page_size: 128,
        vocab_size: 256,
        ..small_model()
    };
    let config = Config {
        max_batch_size: 4,
        max_seq_len: 256,
        spec: SpecDecodeConfig {
            enabled: true,
            k: 7,
            algorithm: SpecAlgorithm::Mtp,
            spec_model_path: "draft".into(),
            spec_mef_path: mef_path,
            adaptive_widths: Some(vec![1, 7]),
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 64,
        ..DefaultSchedulingConfig::default()
    });
    let kv = Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &config, &model, 64,
    ));
    let speculation = config.speculation(&model);
    let (exec, plans) = AdaptiveWidthExecutor::new();
    let mut engine = Engine::from_parts(engine_driver::EngineParts {
        settings: engine_driver::EngineSettings {
            max_batch_size: config.max_batch_size,
            max_seq_len: config.max_seq_len,
            max_queue_size: 0,
            sampler: engine_core::SamplerConfig::default(),
            min_new_tokens: 0,
            media: false,
            overlap: false,
            ep_idle_step: false,
            block_diffusion: false,
            block_diffusion_canvas_length: 0,
            reasoning_token_ids: None,
        },
        rt: Box::new(FakeRuntimeBridge::default()),
        executor: Box::new(exec),
        scheduler: engine_sched::Scheduler::new(config, &model, kv.clone(), Some(policy)),
        kv,
        eos_token_ids: SmallVec::new(),
        vocab_size: model.vocab_size,
        speculation,
        device_ordinals: vec![0],
        host_tier: None,
        transfer: None,
        dkv: None,
    })
    .expect("no tier to bring up");

    engine
        .submit_polling(Submission::text(&[7, 8, 9], 64, true))
        .expect("submit");
    for _ in 0..24 {
        engine.step();
    }
    let plans = plans.lock().expect("plans poisoned");
    assert!(
        plans
            .iter()
            .any(|plan| matches!(*plan, SpecStepPlan::Verify { k: 1 })),
        "the narrow cost table must pull the choice below K: {plans:?}"
    );
}

// ---- ScoringExecutor ---------------------------------------------------------

/// A [`FakeExecutor`] that scores like the samplers do: every row carrying a
/// handle gets one log-probability of `-1` per candidate.
struct ScoringExecutor {
    inner: FakeExecutor,
    scored_rows: Arc<AtomicUsize>,
}

impl ScoringExecutor {
    fn new() -> (Self, Arc<AtomicUsize>) {
        let scored_rows = Arc::new(AtomicUsize::new(0));
        (
            Self {
                inner: FakeExecutor::new().0,
                scored_rows: Arc::clone(&scored_rows),
            },
            scored_rows,
        )
    }
}

impl ExecutorTrait for ScoringExecutor {
    fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

    fn execute(&mut self, rt: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        for scoring in batch
            .sequences
            .iter()
            .filter_map(|s| s.label_scoring.as_ref())
        {
            scoring.publish(Ok(vec![-1.0; scoring.token_ids().len()]));
            self.scored_rows.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.execute(rt, batch)
    }

    fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}

    fn shutdown(&mut self) {}

    fn graph_captured_count(&self) -> usize {
        0
    }

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            label_scoring: true,
            ..engine_core::ExecutorFacts::default()
        }
    }
}

#[test]
fn a_label_scoring_request_publishes_through_the_executor_to_its_stream() {
    let mut engine = test_engine();
    let (executor, scored_rows) = ScoringExecutor::new();
    engine.initialize(Some(Box::new(executor)), None);
    assert!(engine.supports_label_scoring());

    let scoring = Arc::new(engine_core::LabelScoring::new(vec![3, 5]));
    let stream = engine
        .submit(Submission {
            tokens: &[7, 8, 9],
            tracker: None,
            kind: SubmitKind::LabelScoring(Arc::clone(&scoring)),
        })
        .expect("submit");
    let plain = engine
        .submit_polling(Submission::text(&[7, 8], 1, true))
        .expect("submit");
    while engine.step() {}

    assert_eq!(scoring.result(), Some(&Ok(vec![-1.0, -1.0])));
    assert!(stream.is_done(), "the request ends after its one step");
    assert_eq!(engine.poll(plain).expect("poll"), Some(vec![0_i64]));
    assert_eq!(
        scored_rows.load(Ordering::Relaxed),
        1,
        "the unscored request carries no handle"
    );
}

#[test]
fn label_scoring_is_refused_unless_the_executor_scores_without_speculation() {
    use engine_core::EngineError;

    let handle = || Arc::new(engine_core::LabelScoring::new(vec![1]));

    let mut plain = test_engine();
    plain.initialize(Some(Box::new(FakeExecutor::new().0)), None);
    assert!(!plain.supports_label_scoring());
    assert!(matches!(
        plain.submit(Submission {
            tokens: &[7],
            tracker: None,
            kind: SubmitKind::LabelScoring(handle())
        }),
        Err(EngineError::FeatureNotSupported(_))
    ));

    // A candidate beyond the logits' width, on an engine that scores.
    let mut scoring = test_engine();
    scoring.initialize(Some(Box::new(ScoringExecutor::new().0)), None);
    let wide = Arc::new(engine_core::LabelScoring::new(vec![1, i64::MAX]));
    assert!(matches!(
        scoring.submit(Submission {
            tokens: &[7],
            tracker: None,
            kind: SubmitKind::LabelScoring(wide)
        }),
        Err(EngineError::RequestNotSupported(_))
    ));

    // A speculative boot runs the fused graph, which has no logits to score,
    // whatever the executor claims.
    let mut config = small_config();
    config.spec.enabled = true;
    config.spec.spec_mef_path = "spec.mef".into();
    config.spec.spec_model_path = "spec-weights".into();
    let mut model = small_model();
    model.name = "google/gemma-4-31B-it".into();
    let kv = KVCacheConfig {
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 1,
        ..Default::default()
    };
    model.kv_cache_configs = smallvec![kv.clone(), kv];
    model.mtp_drafter = engine_core::model_registry::MtpDrafter::Generic;
    let mut speculative = engine_with(config, model, Box::new(FakeRuntimeBridge::default()));
    speculative.initialize(Some(Box::new(ScoringExecutor::new().0)), None);
    assert!(!speculative.supports_label_scoring());
    assert!(matches!(
        speculative.submit(Submission {
            tokens: &[7],
            tracker: None,
            kind: SubmitKind::LabelScoring(handle())
        }),
        Err(EngineError::FeatureNotSupported(_))
    ));
}

// ---- VisionSpyExecutor -------------------------------------------------------

/// [`FakeExecutor`] wrapper that records whether any executed batch carried
/// vision inputs (`ReadyBatch::vision`).
struct VisionSpyExecutor {
    inner: FakeExecutor,
    saw_vision: Arc<AtomicBool>,
}

impl VisionSpyExecutor {
    fn new() -> (Self, Arc<AtomicBool>) {
        let saw_vision = Arc::new(AtomicBool::new(false));
        (
            Self {
                inner: FakeExecutor::new().0,
                saw_vision: Arc::clone(&saw_vision),
            },
            saw_vision,
        )
    }
}

impl ExecutorTrait for VisionSpyExecutor {
    fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

    fn execute(&mut self, rt: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        if batch.vision.is_some() {
            self.saw_vision.store(true, Ordering::Release);
        }
        self.inner.execute(rt, batch)
    }

    fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}

    fn shutdown(&mut self) {}

    fn graph_captured_count(&self) -> usize {
        0
    }
}

// ---- OverlapVisionSpyExecutor -------------------------------------------------

/// Overlap-capable [`FakeExecutor`] wrapper: `launch` mirrors the production
/// executor's per-batch routing — a vision-free decode batch takes the "async
/// chain" (counted in `overlap_launches`), everything else (vision prefills
/// included) the synchronous `execute()` fallback. Records whether a prefill
/// batch arrived with its vision inputs intact.
struct OverlapVisionSpyExecutor {
    inner: FakeExecutor,
    saw_vision_prefill: Arc<AtomicBool>,
    overlap_launches: Arc<AtomicUsize>,
}

impl OverlapVisionSpyExecutor {
    fn new() -> (Self, Arc<AtomicBool>, Arc<AtomicUsize>) {
        let saw_vision_prefill = Arc::new(AtomicBool::new(false));
        let overlap_launches = Arc::new(AtomicUsize::new(0));
        (
            Self {
                inner: FakeExecutor::new().0,
                saw_vision_prefill: Arc::clone(&saw_vision_prefill),
                overlap_launches: Arc::clone(&overlap_launches),
            },
            saw_vision_prefill,
            overlap_launches,
        )
    }
}

impl ExecutorTrait for OverlapVisionSpyExecutor {
    fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

    fn execute(&mut self, rt: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        self.inner.execute(rt, batch)
    }

    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
        _prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        assert!(
            !(batch.is_decode() && batch.vision.is_some()),
            "decode batches never carry vision (scheduler invariant)"
        );
        if batch.vision.is_some() {
            self.saw_vision_prefill.store(true, Ordering::Release);
        } else if batch.is_decode() {
            self.overlap_launches.fetch_add(1, Ordering::Relaxed);
        }
        let launched = batch.clone();
        let result = self.execute(rt, batch);
        Ok(LaunchedBatch::new(launched).__retire_result(result))
    }

    fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}

    fn shutdown(&mut self) {}

    fn graph_captured_count(&self) -> usize {
        0
    }

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            step_overlap: StepOverlap::Plain {
                grammar_mask_gate: false,
            },
            sampler: self.inner.facts().sampler,
            ..engine_core::ExecutorFacts::default()
        }
    }
}

#[test]
fn disaggregated_media_requires_a_vision_mef() {
    let engine = test_engine();
    for disaggregation in [
        engine_core::disagg::Disaggregation::Export(Arc::new(engine_core::disagg::KvExport::new(
            None,
        ))),
        engine_core::disagg::Disaggregation::Import(Arc::new(engine_core::disagg::KvImport::new(
            Arc::from(&b"handle"[..]),
        ))),
    ] {
        let media = engine_core::PreparedMedia {
            images: smallvec![],
            content_keys: smallvec![42],
        };
        let err = engine
            .submit(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 1,
                    ignore_eos: true,
                    media,
                    disaggregation: Some(disaggregation),
                    ..TextSubmit::default()
                }),
            })
            .expect_err("media requires a vision MEF");
        assert!(matches!(err, engine_core::EngineError::MediaNotSupported));
    }
}

#[test]
fn submit_with_media_rejects_media_on_a_text_only_engine() {
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);

    let media = engine_core::PreparedMedia {
        images: smallvec![],
        content_keys: smallvec![42],
    };
    let err = engine
        .submit(Submission {
            tokens: &[7],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                media,
                ..TextSubmit::default()
            }),
        })
        .expect_err("media must be rejected without a vision MEF");
    assert!(matches!(err, engine_core::EngineError::MediaNotSupported));

    // Empty media delegates to the plain submission path.
    engine
        .submit(Submission::text(&[7], 1, true))
        .expect("empty media must submit like submit_with_sampling");
}

#[test]
fn submit_with_media_threads_images_into_a_vision_prefill() {
    // A vision-configured engine must carry the submitted images through the
    // Request into the scheduler's vision batch: the injected executor spies
    // ReadyBatch::vision on the prefill it receives.
    let mut config = small_config();
    config.vision_mef_path = "/fake/vision.mef".to_owned();
    // Config::validate requires a nonzero row capacity with a vision MEF
    // (the scheduler's vision admission gates are sized by it).
    config.max_image_embedding_rows = 64;
    let mut engine = engine_with(
        config,
        small_vision_model(),
        Box::new(FakeRuntimeBridge::default()),
    );
    let (spy, saw_vision) = VisionSpyExecutor::new();
    engine.initialize(Some(Box::new(spy)), None);

    let media = engine_core::PreparedMedia {
        images: smallvec![engine_core::RequestImage {
            content_key: 5,
            image_token_indices: smallvec![1, 2],
            num_tokens: 2,
            source: engine_core::EmbeddingSource::HostBytes(Arc::from(
                Vec::new().into_boxed_slice(),
            )),
            grid: engine_core::request::MediaGrid::Unknown,
            positions: None,
        }],
        content_keys: smallvec![5],
    };
    let _stream = engine
        .submit(Submission {
            tokens: &[9, 20, 21, 9],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                media,
                ..TextSubmit::default()
            }),
        })
        .expect("vision-configured engine must accept media");

    let mut steps = 0_usize;
    while engine.step() {
        steps += 1;
        assert!(steps < 16, "step looped too many times, got {steps}");
    }
    assert!(
        saw_vision.load(Ordering::Acquire),
        "the prefill batch must carry the vision inputs built from the media"
    );
}

#[test]
fn overlap_serves_vision_prefill_sync_and_decodes_on_the_overlap_chain() {
    // Vision + overlap on one boot (Config::validate no longer rejects it):
    // the vision prefill must reach the executor with its vision inputs
    // intact via the synchronous fallback, while the following decode steps
    // take the overlap launch chain.
    let mut config = small_config();
    config.vision_mef_path = "/fake/vision.mef".to_owned();
    config.max_image_embedding_rows = 64;
    config.overlap_enabled = true;
    let mut engine = engine_with(
        config,
        small_vision_model(),
        Box::new(FakeRuntimeBridge::default()),
    );
    let (spy, saw_vision_prefill, overlap_launches) = OverlapVisionSpyExecutor::new();
    engine.initialize(Some(Box::new(spy)), None);
    engine.run();

    let media = engine_core::PreparedMedia {
        images: smallvec![engine_core::RequestImage {
            content_key: 5,
            image_token_indices: smallvec![1, 2],
            num_tokens: 2,
            source: engine_core::EmbeddingSource::HostBytes(Arc::from(
                Vec::new().into_boxed_slice(),
            )),
            grid: engine_core::request::MediaGrid::Unknown,
            positions: None,
        }],
        content_keys: smallvec![5],
    };
    let stream = engine
        .submit(Submission {
            tokens: &[9, 20, 21, 9],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 4,
                ignore_eos: true,
                media,
                ..TextSubmit::default()
            }),
        })
        .expect("vision-configured overlap engine must accept media");

    let deadline = Instant::now() + Duration::from_secs(2);
    while !stream.is_done() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    engine.shutdown();

    assert!(stream.is_done(), "request did not complete within 2s");
    assert_eq!(stream.drain_all(), vec![0_i64; 4]);
    assert!(
        saw_vision_prefill.load(Ordering::Acquire),
        "the vision prefill must retire via the sync path with vision intact"
    );
    assert!(
        overlap_launches.load(Ordering::Relaxed) > 0,
        "decode steps after the vision prefill must take the overlap chain"
    );
}

#[test]
fn submit_assigns_unique_request_ids() {
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    let s1 = engine
        .submit(Submission::text(&[1, 2, 3], 4, false))
        .expect("submit");
    let s2 = engine
        .submit(Submission::text(&[4, 5, 6], 4, false))
        .expect("submit");
    assert_ne!(s1.id(), s2.id());
}

#[test]
fn submit_with_sampling_rejects_invalid_overrides_but_admits_valid() {
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);

    // `top_p` outside (0, 1] must be rejected at admission with a typed error,
    // not fault deeper in the sampler.
    let invalid = engine_core::SamplerOverrides {
        top_p: Some(2.0),
        ..Default::default()
    };
    let err = engine
        .submit_polling(Submission {
            tokens: &[7],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                sampling: invalid,
                ..TextSubmit::default()
            }),
        })
        .expect_err("invalid sampling must be rejected");
    assert!(matches!(err, engine_core::EngineError::InvalidSampling(_)));

    // A fully-specified valid override is admitted.
    let valid = engine_core::SamplerOverrides {
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
        temperature: Some(0.7),
        top_k: Some(20),
        top_p: Some(0.9),
        min_p: Some(0.05),
        seed: Some(123),
        thinking_temperature: None,
    };
    engine
        .submit_polling(Submission {
            tokens: &[7],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                sampling: valid,
                ..TextSubmit::default()
            }),
        })
        .expect("valid sampling admitted");
}

#[test]
fn argmax_only_sampler_refuses_sampled_requests_but_serves_greedy() {
    let mut engine = test_engine();
    let (mut fake, _) = FakeExecutor::new();
    fake.capabilities.sampling_params = false;
    engine.initialize(Some(Box::new(fake)), None);

    let sampled = engine_core::SamplerOverrides {
        temperature: Some(0.7),
        ..Default::default()
    };
    let err = engine
        .submit_polling(Submission {
            tokens: &[7],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                sampling: sampled,
                ..TextSubmit::default()
            }),
        })
        .expect_err("a sampled request must not be served greedily");
    assert!(
        matches!(err, engine_core::EngineError::SamplingUnsupported),
        "expected SamplingUnsupported, got {err:?}"
    );

    // Explicit greedy, and the plain submit path, both still work.
    let greedy = engine_core::SamplerOverrides {
        temperature: Some(0.0),
        ..Default::default()
    };
    engine
        .submit_polling(Submission {
            tokens: &[7],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                sampling: greedy,
                ..TextSubmit::default()
            }),
        })
        .expect("greedy is what argmax already does");
    engine
        .submit_polling(Submission::text(&[7], 1, true))
        .expect("default (greedy) submit still admitted");
}

#[test]
fn poll_returns_none_for_unknown_id() {
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    assert!(engine.poll(RequestId(999)).expect("poll").is_none());
}

#[test]
fn cancel_terminates_request_and_fails_stream() {
    // DISTINF-199: cancelling a submitted request stops it and marks the stream
    // terminal with `Cancelled`, and its resources are freed.
    use engine_core::{EngineHandle, StreamError};
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);

    let stream = engine
        .submit(Submission::text(&[1, 2, 3], 128, false))
        .expect("submit");
    engine.cancel(stream.id());

    let mut steps = 0_usize;
    while engine.step() {
        steps += 1;
        assert!(steps < 32, "step looped too many times, got {steps}");
    }

    assert!(stream.is_done(), "cancelled stream is terminal");
    assert_eq!(stream.error(), Some(&StreamError::Cancelled));
    // No pollable result retained and no active work left.
    assert!(engine.poll(stream.id()).expect("poll").is_none());
}

#[test]
fn streaming_submit_retains_no_pollable_result() {
    // DISTINF-198: a request submitted via `submit()` (streaming) delivers its
    // output through the returned stream and must NOT retain a pollable result
    // — the production gRPC path never polls, so retaining would grow
    // completed storage without bound. Complete several streaming requests,
    // drain each stream, and assert `poll()` returns None for every one.
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);

    const N: usize = 8;
    let streams: Vec<_> = (0..N)
        .map(|i| {
            engine
                .submit(Submission::text(&[i as i64 + 1], 1, true))
                .expect("submit")
        })
        .collect();

    let mut steps = 0_usize;
    while engine.step() {
        steps += 1;
        assert!(steps < 64, "step looped too many times, got {steps}");
    }

    for s in &streams {
        // Stream delivered the one generated token (max_new_tokens = 1).
        assert_eq!(
            s.drain_all().len(),
            1,
            "stream {:?} delivered its token",
            s.id()
        );
        // ...and the request retained nothing pollable.
        assert!(
            engine.poll(s.id()).expect("poll").is_none(),
            "streaming request {:?} must not retain a completed result",
            s.id(),
        );
    }
}

#[test]
fn shutdown_after_executor_panic_recovers_poisoned_mutex() {
    // A panic inside `Executor::execute()` propagates up through the
    // loop thread, poisoning the shared
    // `Arc<Mutex<Option<Box<dyn Executor>>>>`. Pre-fix, `shutdown`
    // would double-panic on the `expect("executor mutex poisoned")`
    // and leak GPU sub-components; the fix uses
    // `unwrap_or_else(PoisonError::into_inner)` so cleanup still runs.
    let mut engine = test_engine();
    let (fake, panicked, shutdown_calls) = PanickingExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    engine.run();

    // Submitting a request triggers the loop to pick it up and panic
    // inside `execute`.
    let _stream = engine
        .submit(Submission::text(&[7], 1, true))
        .expect("submit");

    // Wait deterministically for the panic — `panicked` is set
    // immediately before the panic. Bounded so a regression that
    // never reaches execute fails fast instead of hanging.
    let deadline = Instant::now() + Duration::from_secs(2);
    while !panicked.load(Ordering::Acquire) {
        assert!(
            Instant::now() < deadline,
            "loop thread never reached execute()/panic"
        );
        std::thread::sleep(Duration::from_millis(2));
    }

    // Must not panic — this is the regression guard. Pre-fix, this
    // line panicked on `.expect("executor mutex poisoned")`.
    engine.shutdown();

    // The whole point of the fix is that cleanup still runs after a
    // poisoned mutex. Without the recovery, `exec.shutdown()` would
    // be skipped and `shutdown_calls` would stay at 0.
    assert_eq!(
        shutdown_calls.load(Ordering::Relaxed),
        1,
        "Engine::shutdown must still call exec.shutdown() after the executor mutex was poisoned",
    );
}

#[test]
fn run_then_shutdown_joins_the_loop_thread_cleanly() {
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    engine.run();
    // Give the loop a moment to settle on its park.
    std::thread::sleep(Duration::from_millis(20));
    engine.shutdown();
    // shutdown must have joined the loop thread; calling again is safe.
    engine.shutdown();
}

#[test]
fn run_submits_and_completes_a_request() {
    // Two-step request: prompt has one token, request asks for one
    // generated token. The fake executor returns token 0 every step,
    // so the request completes after the prompt-prefill step plus
    // one decode step.
    let mut engine = test_engine();
    let (fake, calls) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    engine.run();

    let id = engine
        .submit_polling(Submission::text(&[42], 1, true))
        .expect("submit");

    // Wait up to 1s for the request to complete (poll returns Some).
    let deadline = Instant::now() + Duration::from_secs(1);
    let mut result = None;
    while Instant::now() < deadline {
        if let Some(tokens) = engine.poll(id).expect("poll") {
            result = Some(tokens);
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    engine.shutdown();

    let tokens = result.expect("request did not complete within 1s");
    // `max_new_tokens = 1` + `ignore_eos = true` + FakeExecutor that
    // always returns token 0 → exactly one generated token. Exact
    // assertion catches a regression where the lockstep accidentally
    // double-advances.
    assert_eq!(tokens, vec![0_i64], "got {tokens:?}");
    assert!(
        calls.load(Ordering::Relaxed) >= 1,
        "executor should have been called at least once"
    );
}

/// An engine built from parts holds no legacy `Config` or `ModelParams`: the
/// request path, the loop and shutdown read only its own settings.
#[test]
fn an_engine_from_parts_runs_a_request_to_completion() {
    let (config, model) = (small_config(), small_model());
    let kv = Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &config, &model, 64,
    ));
    let (fake, calls) = FakeExecutor::new();
    let mut engine = Engine::from_parts(engine_driver::EngineParts {
        settings: engine_driver::EngineSettings {
            max_batch_size: config.max_batch_size,
            max_seq_len: config.max_seq_len,
            max_queue_size: 0,
            sampler: engine_core::SamplerConfig::default(),
            min_new_tokens: 0,
            media: false,
            overlap: false,
            ep_idle_step: false,
            block_diffusion: false,
            block_diffusion_canvas_length: 0,
            reasoning_token_ids: None,
        },
        rt: Box::new(FakeRuntimeBridge::default()),
        executor: Box::new(fake),
        scheduler: engine_sched::Scheduler::new(config, &model, kv.clone(), None),
        kv,
        eos_token_ids: SmallVec::new(),
        vocab_size: model.vocab_size,
        speculation: engine_core::config::Speculation::default(),
        device_ordinals: vec![0],
        host_tier: None,
        transfer: None,
        dkv: None,
    })
    .expect("no tier to bring up");
    engine.run();
    let id = engine
        .submit_polling(Submission::text(&[42], 1, true))
        .expect("submit");
    let deadline = Instant::now() + Duration::from_secs(1);
    let mut result = None;
    while result.is_none() && Instant::now() < deadline {
        result = engine.poll(id).expect("poll");
        std::thread::sleep(Duration::from_millis(2));
    }
    engine.shutdown();
    assert_eq!(
        result.expect("the request completes within 1s"),
        vec![0_i64]
    );
    assert!(calls.load(Ordering::Relaxed) >= 1);
}

#[test]
fn an_ep_idle_engine_steps_instead_of_parking() {
    let (config, model) = (small_config(), small_model());
    let kv = Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &config, &model, 64,
    ));
    let (fake, _) = FakeExecutor::new();
    let idle_calls = Arc::clone(&fake.idle_calls);
    let mut engine = Engine::from_parts(engine_driver::EngineParts {
        settings: engine_driver::EngineSettings {
            max_batch_size: config.max_batch_size,
            max_seq_len: config.max_seq_len,
            max_queue_size: 0,
            sampler: engine_core::SamplerConfig::default(),
            min_new_tokens: 0,
            media: false,
            overlap: false,
            ep_idle_step: true,
            block_diffusion: false,
            block_diffusion_canvas_length: 0,
            reasoning_token_ids: None,
        },
        rt: Box::new(FakeRuntimeBridge::default()),
        executor: Box::new(fake),
        scheduler: engine_sched::Scheduler::new(config, &model, kv.clone(), None),
        kv,
        eos_token_ids: SmallVec::new(),
        vocab_size: model.vocab_size,
        speculation: engine_core::config::Speculation::default(),
        device_ordinals: vec![0],
        host_tier: None,
        transfer: None,
        dkv: None,
    })
    .expect("no tier to bring up");
    engine.run();
    let deadline = Instant::now() + Duration::from_secs(1);
    while idle_calls.load(Ordering::Relaxed) == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    engine.shutdown();
    assert!(
        idle_calls.load(Ordering::Relaxed) > 0,
        "an idle EP engine must step rather than park"
    );
}

/// Parts for an engine over `config` that asks for a dKV tier, with overlap
/// asked for as `overlap` says.
fn parts_with_dkv(config: Config, overlap: bool) -> engine_driver::EngineParts {
    let model = small_model();
    let kv = Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &config, &model, 64,
    ));
    let (fake, _) = FakeExecutor::new();
    engine_driver::EngineParts {
        settings: engine_driver::EngineSettings {
            max_batch_size: config.max_batch_size,
            max_seq_len: config.max_seq_len,
            max_queue_size: 0,
            sampler: engine_core::SamplerConfig::default(),
            min_new_tokens: 0,
            media: false,
            overlap,
            ep_idle_step: false,
            block_diffusion: false,
            block_diffusion_canvas_length: 0,
            reasoning_token_ids: None,
        },
        rt: Box::new(FakeRuntimeBridge::default()),
        executor: Box::new(fake),
        scheduler: engine_sched::Scheduler::new(config, &model, kv.clone(), None),
        kv,
        eos_token_ids: SmallVec::new(),
        vocab_size: model.vocab_size,
        speculation: engine_core::config::Speculation::default(),
        device_ordinals: vec![0],
        host_tier: None,
        transfer: None,
        dkv: Some(engine_driver::DkvParts {
            settings: engine_driver::DkvSettings {
                endpoint: "ipc:///tmp/mach-from-parts-dkv.sock".to_owned(),
                load_bounds: engine_core::DkvLoadBounds::default(),
                plan_ttl_ms: None,
                overlap_peer_lookups: false,
                offload_peer_loads: true,
                sequence_major_striping: false,
                recurrent_state: false,
            },
            model_id: "m".to_owned(),
            export_digest: "0".repeat(64),
            images: false,
        }),
    }
}

/// A build without the `dkv` feature has no tier to attach, so an engine
/// from parts that asks for one is refused rather than served without it.
#[test]
#[cfg(not(feature = "dkv"))]
fn an_engine_from_parts_without_the_dkv_feature_refuses_a_dkv_tier() {
    let error = Engine::from_parts(parts_with_dkv(small_config(), false))
        .err()
        .expect("no dKV in this build");
    assert!(error.contains("without the `dkv` feature"), "{error}");
}

/// Where the legacy boot skips the tier, an engine from parts skips it too,
/// naming why, and serves without it: the bring-up is best effort on both.
#[test]
#[cfg(feature = "dkv")]
fn an_engine_from_parts_skips_a_dkv_tier_the_legacy_boot_would_skip() {
    let config = Config {
        enable_prefix_caching: false,
        ..small_config()
    };
    let mut engine = None;
    let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
        engine = Some(
            Engine::from_parts(parts_with_dkv(config, false)).expect("served without the tier"),
        );
    });
    assert!(logs.contains("prefix caching is disabled"), "{logs}");
    engine.expect("built").shutdown();
}

#[test]
fn run_stops_on_a_later_eos_token() {
    let model = engine_core::test_models::windowed_full_hybrid();
    let eos = model.eos_token_ids[1];
    let mut engine = engine_with(
        small_config(),
        model,
        Box::new(FakeRuntimeBridge::default()),
    );
    let (fake, calls) = FakeExecutor::with_sampled_token(eos);
    engine.initialize(Some(Box::new(fake)), None);
    engine.run();

    let id = engine
        .submit_polling(Submission::text(&[42], 8, false))
        .expect("submit");

    let deadline = Instant::now() + Duration::from_secs(1);
    let mut result = None;
    while Instant::now() < deadline {
        if let Some(tokens) = engine.poll(id).expect("poll") {
            result = Some(tokens);
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    engine.shutdown();

    let tokens = result.expect("request did not stop on the second EOS id within 1s");
    assert_eq!(tokens, vec![eos], "got {tokens:?}");
    assert!(
        calls.load(Ordering::Relaxed) >= 1,
        "executor should have been called at least once"
    );
}

#[test]
fn graph_captured_count_zero_before_run() {
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    assert_eq!(engine.graph_captured_count(), 0);
}

#[test]
fn shutdown_after_run_releases_executor_subcomponents() {
    // FakeExecutor records `shutdown` calls so we can assert that
    // `Engine::shutdown` reaches `Executor::shutdown` even after
    // `run()` moved everything else into the loop thread.
    struct CountingExecutor {
        shutdowns: Arc<AtomicUsize>,
    }
    impl ExecutorTrait for CountingExecutor {
        fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}
        fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
            let mut sampled: SmallVec<[SmallVec<[SampledToken; 4]>; 32]> =
                SmallVec::with_capacity(batch.batch_size());
            for _ in 0..batch.batch_size() {
                let mut row: SmallVec<[SampledToken; 4]> = SmallVec::new();
                row.push(SampledToken::new(0));
                sampled.push(row);
            }
            ExecutionResult {
                batch,
                sampled_tokens: sampled,
                ..Default::default()
            }
        }
        fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}
        fn shutdown(&mut self) {
            self.shutdowns.fetch_add(1, Ordering::Relaxed);
        }
        fn graph_captured_count(&self) -> usize {
            0
        }
    }

    let shutdowns = Arc::new(AtomicUsize::new(0));
    let exec: Box<dyn ExecutorTrait> = Box::new(CountingExecutor {
        shutdowns: Arc::clone(&shutdowns),
    });

    let mut engine = test_engine();
    engine.initialize(Some(exec), None);
    engine.run();
    std::thread::sleep(Duration::from_millis(20));
    engine.shutdown();

    assert!(
        shutdowns.load(Ordering::Relaxed) >= 1,
        "Engine::shutdown must call Executor::shutdown after threads join",
    );
}

#[test]
fn engine_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Engine>();
}

// ---- State-machine guard tests ---------------------------------------------
//
// `initialize`, `run`, and `step` assert on the engine state and panic
// on misuse. The asserts are cheap insurance; these tests pin them so a
// regression that weakens a guard surfaces here.

#[test]
#[should_panic(expected = "already-initialized engine")]
fn double_initialize_panics() {
    let mut engine = test_engine();
    let (fake1, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake1)), None);
    let (fake2, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake2)), None);
}

#[test]
#[should_panic(expected = "not already running")]
fn double_run_panics() {
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    engine.run();
    engine.run();
}

#[test]
#[should_panic(expected = "step()")]
fn step_after_run_panics() {
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    engine.run();
    // step() requires Initialized, not Running.
    engine.step();
}

#[test]
#[should_panic(expected = "submit()")]
fn submit_before_initialize_panics() {
    let engine = test_engine();
    let _ = engine.submit(Submission::text(&[1, 2, 3], 4, false));
}

#[test]
fn poll_after_shutdown_returns_engine_shutting_down() {
    use engine_core::EngineError;
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    engine.shutdown();
    assert_eq!(
        engine.poll(RequestId(1)),
        Err(EngineError::EngineShuttingDown)
    );
}

#[test]
fn submit_after_shutdown_returns_engine_shutting_down() {
    use engine_core::EngineError;
    let mut engine = test_engine();
    let (fake, _) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    engine.shutdown();
    assert_eq!(
        engine.submit(Submission::text(&[1], 1, true)).map(|_| ()),
        Err(EngineError::EngineShuttingDown),
    );
}

#[test]
fn run_does_not_construct_ahead_of_a_synchronous_forward() {
    // Without operational overlap the loop must stay serial: a second batch
    // constructed while batch N's forward is outstanding would claim KV and
    // decode from tokens N has not committed yet.
    //
    // Observed through KV claims rather than `execute()` arrivals, because an
    // arrival count cannot tell the two designs apart: the deleted two-thread
    // loop *did* build the second batch here, it just parked it in the dispatch
    // queue behind the blocked executor. A claim is the admission itself.
    //
    // Not a vacuous absence check either — both requests must still complete
    // once released, which rules out passing because the loop wedged.
    let config = Config {
        max_batch_size: 1,
        max_seq_len: 32,
        ..Config::default()
    };
    let mut engine = engine_with(
        config,
        small_model(),
        Box::new(FakeRuntimeBridge::default()),
    );
    let gated = GatedExecutor::new();
    let received = Arc::clone(&gated.received);
    let release_handle = gated.clone();
    engine.initialize(Some(Box::new(gated)), None);
    engine.run();

    let s1 = engine
        .submit_polling(Submission::text(&[1], 1, true))
        .expect("submit");
    let s2 = engine
        .submit_polling(Submission::text(&[2], 1, true))
        .expect("submit");

    // Wait until the loop has entered execute() for batch 1.
    let deadline = Instant::now() + Duration::from_secs(1);
    while received.load(Ordering::Acquire) < 1 {
        if Instant::now() >= deadline {
            engine.shutdown();
            panic!("loop never reached execute() for batch 1");
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    // Batch 1 is parked in execute(). Both requests are admissible and
    // `max_batch_size` is 1, so a loop that ran ahead would admit the second one
    // now — give it the chance to.
    std::thread::sleep(Duration::from_millis(100));
    let received_while_parked = received.load(Ordering::Acquire);

    // Release before asserting so a failure cannot hang the test: a parked
    // `GatedExecutor::execute()` would otherwise block `shutdown` on unwind.
    release_handle.release_one();
    release_handle.release_one();

    assert_eq!(
        received_while_parked, 1,
        "and it must not have executed a second batch either",
    );

    let deadline = Instant::now() + Duration::from_secs(1);
    let mut t1 = None;
    let mut t2 = None;
    while Instant::now() < deadline && (t1.is_none() || t2.is_none()) {
        if t1.is_none() {
            t1 = engine.poll(s1).expect("poll");
        }
        if t2.is_none() {
            t2 = engine.poll(s2).expect("poll");
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    engine.shutdown();

    assert_eq!(t1, Some(vec![0_i64]), "request 1 outputs");
    assert_eq!(t2, Some(vec![0_i64]), "request 2 outputs");
}

#[test]
fn run_completes_a_multi_request_workload() {
    // Several requests through one loop: the `Scheduler.in_flight` filter must
    // keep any single request out of two consecutive batches, and every request
    // must still get its own token.
    const N: usize = 5;

    let config = Config {
        max_batch_size: 4,
        max_seq_len: 32,
        ..Config::default()
    };
    let mut engine = engine_with(
        config,
        small_model(),
        Box::new(FakeRuntimeBridge::default()),
    );
    let (fake, calls) = FakeExecutor::new();
    engine.initialize(Some(Box::new(fake)), None);
    engine.run();

    let ids: Vec<_> = (0..N)
        .map(|i| {
            engine
                .submit_polling(Submission::text(&[i as i64 + 1], 1, true))
                .expect("submit")
        })
        .collect();

    let deadline = Instant::now() + Duration::from_secs(2);
    let mut completed = vec![None; N];
    while Instant::now() < deadline {
        let mut all = true;
        for (i, s) in ids.iter().enumerate() {
            if completed[i].is_none() {
                if let Some(tokens) = engine.poll(*s).expect("poll") {
                    completed[i] = Some(tokens);
                } else {
                    all = false;
                }
            }
        }
        if all {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    engine.shutdown();

    for (i, tokens) in completed.iter().enumerate() {
        let got = tokens
            .as_ref()
            .unwrap_or_else(|| panic!("request {i} did not complete within 2s"));
        assert_eq!(got, &vec![0_i64], "request {i} got {got:?}");
    }
    assert!(
        calls.load(Ordering::Relaxed) >= 1,
        "executor should have been called at least once"
    );
}

/// An engine over a fake bridge with a ready unified KV cache sized for the
/// config and model (the cache is neither sized nor allocated by `initialize`).
fn engine_with(
    config: engine_core::Config,
    model: engine_core::ModelParams,
    rt: Box<dyn engine_core::RuntimeBridge>,
) -> engine_driver::Engine {
    let kv = std::sync::Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &config, &model, 64,
    ));
    engine_driver::Engine::with_components(config, model, rt, kv)
}
