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
//! Smoke tests for the [`Engine`] driver. The full execute path goes through
//! `RuntimeBridge`'s GPU C API, which we can't drive from a fake. These tests
//! inject a `FakeExecutor` whose `execute` short-circuits the GPU path
//! entirely, so we can verify the scheduler↔executor wiring, lifecycle, and
//! submit surface without touching real GPU resources.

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
    CompiledModelHandle, Dtype, LaunchedBatch, ModelHandle, OverlapError, SampledToken,
    SamplerCapabilities, Submission, SubmitKind, TensorHandle, TensorMapHandle, TextSubmit,
    ready_batch::{ExecutionResult, ReadyBatch, SpecStepPlan},
    traits::{Executor as ExecutorTrait, RuntimeBridge},
};
use engine_driver::Engine;
use smallvec::{SmallVec, smallvec};

// Each test module uses a subset of the shared helpers.
#[allow(dead_code, clippy::duplicate_mod)]
#[path = "parts/mod.rs"]
mod parts;

// ---- FakeExecutor -----------------------------------------------------------

/// Minimal `Executor` impl that records every `execute` call and
/// returns a synthetic result. Bypasses the real `engine_rt::Executor`
/// so tests don't need a working `RuntimeBridge`.
struct FakeExecutor {
    execute_calls: Arc<AtomicUsize>,
    idle_calls: Arc<AtomicUsize>,
    sampled_token: i64,
    capabilities: SamplerCapabilities,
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
            },
            counter,
        )
    }
}

impl ExecutorTrait for FakeExecutor {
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

    fn shutdown(&mut self) {}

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

    fn shutdown(&mut self) {}
}

// ---- PanickingExecutor ------------------------------------------------------

/// Panics on first `execute` call. Used to exercise the post-poison
/// shutdown path: when the loop thread panics mid-`execute`, the
/// shared `Arc<Mutex<Option<Box<dyn Executor>>>>` ends up poisoned,
/// and `Engine::shutdown` must recover instead of double-panicking
/// and skipping `exec.shutdown()`.
///
/// Both `panicked` (set just before the panic) and `shutdown_calls`
/// (incremented in `shutdown`) are observable from the test driver, so the
/// regression guard can wait for the panic deterministically and assert that
/// `exec.shutdown()` actually ran after recovery.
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
    fn execute(&mut self, _: &mut dyn RuntimeBridge, _: ReadyBatch) -> ExecutionResult {
        // Signal *before* panicking so the test driver can observe
        // the panic deterministically instead of guessing with sleep.
        self.panicked.store(true, Ordering::Release);
        panic!("PanickingExecutor: simulated worker-thread panic");
    }

    fn shutdown(&mut self) {
        self.shutdown_calls.fetch_add(1, Ordering::Relaxed);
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
}

unsafe impl Sync for FakeRuntimeBridge {}

impl RuntimeBridge for FakeRuntimeBridge {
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
    fn execute_model_with(
        &mut self,
        _: u64,
        _: &ModelHandle,
        _: &mut TensorMapHandle,
    ) -> TensorMapHandle {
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
    fn free_gpu_memory_bytes_on(&self, _index: usize) -> usize {
        self.free_bytes
    }
    fn total_gpu_memory_bytes_on(&self, _index: usize) -> usize {
        self.total_bytes
    }
}

// ---- FakeKVCache ------------------------------------------------------------

// ---- Fixtures ---------------------------------------------------------------

fn test_engine(
    executor: Box<dyn engine_core::Executor>,
    policy: Option<engine_sched::DefaultSchedulingPolicy>,
) -> Engine {
    engine_with(parts::plain_parts(
        4,
        32,
        policy,
        Box::new(FakeRuntimeBridge::default()),
        executor,
    ))
}

// ---- Tests ------------------------------------------------------------------

#[test]
fn initialize_then_shutdown_is_clean() {
    let (fake, _) = FakeExecutor::new();
    let mut engine = test_engine(Box::new(fake), None);
    engine.shutdown();
    // Second shutdown should be a no-op.
    engine.shutdown();
}

/// A downgrade wakes a parked loop, whose next construct takes it: an idle
/// decoder reports `full` without waiting for a request.
#[test]
fn a_downgrade_wakes_an_idle_loop() {
    let (fake, _) = FakeExecutor::new();
    let mut engine = test_engine(Box::new(fake), None);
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
    let (fake, _) = FakeExecutor::new();
    let mut parts = parts::plain_parts(
        4,
        32,
        None,
        Box::new(FakeRuntimeBridge::default()),
        Box::new(fake),
    );
    parts.settings.max_queue_size = 2;
    let mut engine = engine_with(parts);

    let first = engine
        .submit(Submission::text(&[7], 1, true))
        .expect("under the cap");
    let second = engine
        .submit(Submission::text(&[8], 1, true))
        .expect("under the cap");
    let err = engine
        .submit(Submission::text(&[9], 1, true))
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
    assert_eq!(finished_tokens(&first), Some(vec![0_i64]));
    assert_eq!(finished_tokens(&second), Some(vec![0_i64]));

    let third = engine
        .submit(Submission::text(&[9], 1, true))
        .expect("the queue drained, so there is room again");
    while engine.step() {}
    assert_eq!(finished_tokens(&third), Some(vec![0_i64]));
}

#[test]
fn unset_max_queue_size_never_sheds() {
    let (fake, _) = FakeExecutor::new();
    let engine = test_engine(Box::new(fake), None);
    for token in 0..64 {
        engine
            .submit(Submission::text(&[token], 1, true))
            .expect("unbounded by default");
    }
}

#[test]
fn step_returns_false_when_no_work() {
    let (fake, calls) = FakeExecutor::new();
    let mut engine = test_engine(Box::new(fake), None);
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
    let (fake, calls) = FakeExecutor::new();
    let mut engine = test_engine(Box::new(fake), None);

    let stream = engine
        .submit(Submission::text(&[7], 1, true))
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

    assert_eq!(finished_tokens(&stream), Some(vec![0_i64]));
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

    fn shutdown(&mut self) {}

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            captured_verify_costs: [(1_usize, 0.1_f64), (7, 1.0)]
                .iter()
                .map(|&(width, time)| engine_core::CapturedVerifyCost {
                    width,
                    rows: 1,
                    cache_length: 64,
                    step_time_s: Some(time),
                })
                .collect(),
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
/// `facts().captured_verify_costs` is the only source the width choice
/// reads, so a dropped hand-off leaves the choice at K with no error.
#[test]
fn the_boot_cost_table_reaches_the_scheduler_and_narrows_the_choice() {
    use engine_core::config::{SpecCapabilities, Speculation};
    use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, SchedulerConfig};

    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 64,
        ..DefaultSchedulingConfig::default()
    });
    let speculation = Speculation {
        enabled: true,
        k: 7,
        mixed_width: 7,
        capabilities: SpecCapabilities {
            penalty_rows: true,
            ..SpecCapabilities::default()
        },
        ..Speculation::default()
    };
    let settings = parts::settings(4, 256);
    let schedule = SchedulerConfig {
        speculation,
        adaptive_verify_widths: Some(vec![1, 7]),
        ..parts::schedule(&settings)
    };
    let (exec, plans) = AdaptiveWidthExecutor::new();
    let mut engine = Engine::from_parts(parts::parts(
        settings,
        schedule,
        &engine_core::pipeline_artifact::test_support::kv_layout(128, &[(1, None)]),
        &[],
        Some(policy),
        Box::new(FakeRuntimeBridge::default()),
        Box::new(exec),
    ))
    .expect("no tier to bring up");

    engine
        .submit(Submission::text(&[7, 8, 9], 64, true))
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

/// An executor whose sampler scores labels, as the artifact's scorer does:
/// every row carrying a handle gets one log-probability of `-1` per candidate,
/// and no row samples a token.
struct ScoringExecutor {
    scored_rows: Arc<AtomicUsize>,
}

impl ScoringExecutor {
    fn new() -> (Self, Arc<AtomicUsize>) {
        let scored_rows = Arc::new(AtomicUsize::new(0));
        (
            Self {
                scored_rows: Arc::clone(&scored_rows),
            },
            scored_rows,
        )
    }
}

impl ExecutorTrait for ScoringExecutor {
    fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        for scoring in batch
            .sequences
            .iter()
            .filter_map(|s| s.label_scoring.as_ref())
        {
            scoring.publish(Ok(vec![-1.0; scoring.token_ids().len()]));
            self.scored_rows.fetch_add(1, Ordering::Relaxed);
        }
        let rows = batch.batch_size();
        ExecutionResult {
            batch,
            sampled_tokens: std::iter::repeat_with(SmallVec::new).take(rows).collect(),
            ..ExecutionResult::default()
        }
    }

    fn shutdown(&mut self) {}

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            label_scoring: true,
            ..engine_core::ExecutorFacts::default()
        }
    }
}

#[test]
fn a_label_scoring_request_publishes_through_the_executor_to_its_stream() {
    let (executor, scored_rows) = ScoringExecutor::new();
    let mut parts = parts::plain_parts(
        4,
        32,
        None,
        Box::new(FakeRuntimeBridge::default()),
        Box::new(executor),
    );
    // The default an artifact records for a checkpoint that names no
    // temperature. A scoring request samples nothing, so it is still served.
    parts.settings.sampler.temperature = 1.0;
    let mut engine = engine_with(parts);
    assert!(engine.supports_label_scoring());

    let scoring = Arc::new(engine_core::LabelScoring::new(vec![3, 5]));
    let stream = engine
        .submit(Submission {
            tokens: &[7, 8, 9],
            tracker: None,
            kind: SubmitKind::LabelScoring(Arc::clone(&scoring)),
        })
        .expect("submit");
    // A scoring engine samples no token, so it serves no generation.
    assert!(matches!(
        engine.submit(Submission::text(&[7, 8], 1, true)),
        Err(engine_core::EngineError::FeatureNotSupported(_))
    ));
    while engine.step() {}

    assert_eq!(scoring.result(), Some(&Ok(vec![-1.0, -1.0])));
    assert_eq!(
        finished_tokens(&stream),
        Some(Vec::new()),
        "the request ends at its prompt, with no token"
    );
    assert_eq!(scored_rows.load(Ordering::Relaxed), 1);
}

#[test]
fn label_scoring_is_refused_unless_the_executor_scores_without_speculation() {
    use engine_core::EngineError;

    let handle = || Arc::new(engine_core::LabelScoring::new(vec![1]));

    let plain = test_engine(Box::new(FakeExecutor::new().0), None);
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
    let scoring = test_engine(Box::new(ScoringExecutor::new().0), None);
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
    let mut parts = parts::parts(
        parts::settings(4, 32),
        parts::schedule(&parts::settings(4, 32)),
        &engine_core::pipeline_artifact::test_support::kv_layout(128, &[(1, None), (1, None)]),
        &parts::LLAMA3_EOS,
        None,
        Box::new(FakeRuntimeBridge::default()),
        Box::new(ScoringExecutor::new().0),
    );
    parts.speculation = engine_core::config::Speculation {
        enabled: true,
        k: 1,
        ..engine_core::config::Speculation::default()
    };
    let speculative = engine_with(parts);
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
    fn execute(&mut self, rt: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        if batch.vision.is_some() {
            self.saw_vision.store(true, Ordering::Release);
        }
        self.inner.execute(rt, batch)
    }

    fn shutdown(&mut self) {}
}

// ---- OverlapVisionSpyExecutor -------------------------------------------------

/// Overlap-capable [`FakeExecutor`] wrapper: every step reaches `launch`, as
/// on the production executor, which counts the decode steps in
/// `overlap_launches` and records whether a prefill arrived with its vision
/// inputs intact.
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
        Ok(engine_core::test_util::launched_with_result(
            launched, result,
        ))
    }

    fn retire(
        &mut self,
        _: &mut dyn RuntimeBridge,
        launched: LaunchedBatch,
    ) -> engine_core::overlap::RetireResult {
        engine_core::test_util::retired_result(launched)
    }

    fn shutdown(&mut self) {}

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            sampler: self.inner.facts().sampler,
            ..engine_core::ExecutorFacts::default()
        }
    }
}

#[test]
fn disaggregated_media_requires_a_vision_mef() {
    let (fake, _) = FakeExecutor::new();
    let engine = test_engine(Box::new(fake), None);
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
    let (fake, _) = FakeExecutor::new();
    let engine = test_engine(Box::new(fake), None);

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
    let (spy, saw_vision) = VisionSpyExecutor::new();
    let mut engine = engine_with(vision_parts(Box::new(spy)));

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
fn overlap_launches_a_vision_prefill_and_its_decodes() {
    // Vision + overlap on one boot: the vision prefill must reach the
    // launch with its vision inputs intact, and the decode steps after it
    // launch too.
    let (spy, saw_vision_prefill, overlap_launches) = OverlapVisionSpyExecutor::new();
    let mut parts = vision_parts(Box::new(spy));
    parts.settings.overlap = true;
    let mut engine = engine_with(parts);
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
        "the vision prefill must launch with its vision inputs intact"
    );
    assert!(
        overlap_launches.load(Ordering::Relaxed) > 0,
        "decode steps after the vision prefill must launch"
    );
}

#[test]
fn submit_assigns_unique_request_ids() {
    let (fake, _) = FakeExecutor::new();
    let engine = test_engine(Box::new(fake), None);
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
    let (fake, _) = FakeExecutor::new();
    let engine = test_engine(Box::new(fake), None);

    // `top_p` outside (0, 1] must be rejected at admission with a typed error,
    // not fault deeper in the sampler.
    let invalid = engine_core::SamplerOverrides {
        top_p: Some(2.0),
        ..Default::default()
    };
    let err = engine
        .submit(Submission {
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
        .submit(Submission {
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
    let (mut fake, _) = FakeExecutor::new();
    fake.capabilities.sampling_params = false;
    let engine = test_engine(Box::new(fake), None);

    let sampled = engine_core::SamplerOverrides {
        temperature: Some(0.7),
        ..Default::default()
    };
    let err = engine
        .submit(Submission {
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
        .submit(Submission {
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
        .submit(Submission::text(&[7], 1, true))
        .expect("default (greedy) submit still admitted");
}

#[test]
fn cancel_terminates_request_and_fails_stream() {
    // DISTINF-199: cancelling a submitted request stops it and marks the stream
    // terminal with `Cancelled`, and its resources are freed.
    use engine_core::{EngineHandle, StreamError};
    let (fake, _) = FakeExecutor::new();
    let mut engine = test_engine(Box::new(fake), None);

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
}

#[test]
fn shutdown_after_executor_panic_recovers_poisoned_mutex() {
    // A panic inside `Executor::execute()` propagates up through the
    // loop thread, poisoning the shared
    // `Arc<Mutex<Option<Box<dyn Executor>>>>`. `shutdown` must recover the
    // guard (`unwrap_or_else(PoisonError::into_inner)`) rather than
    // double-panic and leak GPU sub-components.
    let (fake, panicked, shutdown_calls) = PanickingExecutor::new();
    let mut engine = test_engine(Box::new(fake), None);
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

    // Must not panic: this is the regression guard.
    engine.shutdown();

    // Cleanup must still run after a poisoned mutex, so `exec.shutdown()` is
    // not skipped.
    assert_eq!(
        shutdown_calls.load(Ordering::Relaxed),
        1,
        "Engine::shutdown must still call exec.shutdown() after the executor mutex was poisoned",
    );
}

#[test]
fn run_then_shutdown_joins_the_loop_thread_cleanly() {
    let (fake, _) = FakeExecutor::new();
    let mut engine = test_engine(Box::new(fake), None);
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
    let (fake, calls) = FakeExecutor::new();
    let mut engine = test_engine(Box::new(fake), None);
    engine.run();

    let stream = engine
        .submit(Submission::text(&[42], 1, true))
        .expect("submit");

    // Wait up to 1s for the request to complete.
    let result = wait_for_tokens(&stream, Duration::from_secs(1));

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

/// An engine built from parts runs a request: the request path, the loop and
/// shutdown read only its own settings.
#[test]
fn an_engine_from_parts_runs_a_request_to_completion() {
    let (fake, calls) = FakeExecutor::new();
    let mut parts = parts::plain_parts(
        4,
        32,
        None,
        Box::new(FakeRuntimeBridge::default()),
        Box::new(fake),
    );
    parts.eos_token_ids = SmallVec::new();
    let mut engine = Engine::from_parts(parts).expect("no tier to bring up");
    engine.run();
    let stream = engine
        .submit(Submission::text(&[42], 1, true))
        .expect("submit");
    let result = wait_for_tokens(&stream, Duration::from_secs(1));
    engine.shutdown();
    assert_eq!(
        result.expect("the request completes within 1s"),
        vec![0_i64]
    );
    assert!(calls.load(Ordering::Relaxed) >= 1);
}

#[test]
fn an_ep_idle_engine_steps_instead_of_parking() {
    let (fake, _) = FakeExecutor::new();
    let idle_calls = Arc::clone(&fake.idle_calls);
    let mut parts = parts::plain_parts(
        4,
        32,
        None,
        Box::new(FakeRuntimeBridge::default()),
        Box::new(fake),
    );
    parts.settings.ep_idle_step = true;
    let mut engine = Engine::from_parts(parts).expect("no tier to bring up");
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

/// Parts for an engine that asks for a dKV tier, prefix caching on as
/// `prefix_caching` says.
fn parts_with_dkv(prefix_caching: bool) -> engine_driver::EngineParts {
    let (fake, _) = FakeExecutor::new();
    let settings = parts::settings(4, 32);
    let schedule = engine_sched::SchedulerConfig {
        enable_prefix_caching: prefix_caching,
        ..parts::schedule(&settings)
    };
    engine_driver::EngineParts {
        dkv: Some(engine_driver::DkvParts {
            settings: engine_driver::DkvSettings {
                endpoint: "ipc:///tmp/mach-from-parts-dkv.sock".to_owned(),
                load_bounds: engine_core::DkvLoadBounds::default(),
                plan_ttl_ms: None,
                overlap_peer_lookups: false,
                offload_peer_loads: true,
                sequence_major_striping: false,
                recurrent_state: false,
                stage_shares: false,
            },
            model_id: "m".to_owned(),
            kv_share_digest: "0".repeat(64),
            images: false,
        }),
        ..parts::parts(
            settings,
            schedule,
            &parts::no_kv(),
            &[],
            None,
            Box::new(FakeRuntimeBridge::default()),
            Box::new(fake),
        )
    }
}

/// A build without the `dkv` feature has no tier to attach, so an engine
/// from parts that asks for one is refused rather than served without it.
#[test]
#[cfg(not(feature = "dkv"))]
fn an_engine_from_parts_without_the_dkv_feature_refuses_a_dkv_tier() {
    let error = Engine::from_parts(parts_with_dkv(false))
        .err()
        .expect("no dKV in this build");
    assert!(error.contains("without the `dkv` feature"), "{error}");
}

/// Without prefix caching an engine from parts skips the dKV tier, naming
/// why, and serves without it: the bring-up is best effort.
#[test]
#[cfg(feature = "dkv")]
fn an_engine_from_parts_skips_a_dkv_tier_without_prefix_caching() {
    let mut engine = None;
    let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
        engine = Some(Engine::from_parts(parts_with_dkv(false)).expect("served without the tier"));
    });
    assert!(logs.contains("prefix caching is disabled"), "{logs}");
    engine.expect("built").shutdown();
}

/// An engine from parts reads every dKV knob from the boot's settings. Over a
/// fake runtime the tier cannot attach, so this checks
/// only that the engine still serves and shuts down, with
/// `--dkv-stage-shares` or without; the gather itself is covered by the
/// stage gather's own tests.
#[test]
#[cfg(feature = "dkv")]
fn an_engine_from_parts_serves_when_its_dkv_tier_cannot_attach_with_or_without_stage_shares() {
    for stage_shares in [false, true] {
        let mut parts = parts_with_dkv(false);
        parts.dkv.as_mut().expect("a tier").settings.stage_shares = stage_shares;
        let mut engine = Engine::from_parts(parts).expect("served, the tier best effort");
        engine.shutdown();
    }
}

#[test]
fn run_stops_on_a_later_eos_token() {
    let eos_token_ids = [2, 24];
    let eos = eos_token_ids[1];
    let (fake, calls) = FakeExecutor::with_sampled_token(eos);
    let settings = parts::settings(4, 32);
    let schedule = parts::schedule(&settings);
    let mut engine = engine_with(parts::parts(
        settings,
        schedule,
        &engine_core::pipeline_artifact::test_support::windowed_full_hybrid(),
        &eos_token_ids,
        None,
        Box::new(FakeRuntimeBridge::default()),
        Box::new(fake),
    ));
    engine.run();

    let stream = engine
        .submit(Submission::text(&[42], 8, false))
        .expect("submit");

    let result = wait_for_tokens(&stream, Duration::from_secs(1));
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
    let (fake, _) = FakeExecutor::new();
    let engine = test_engine(Box::new(fake), None);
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
        fn shutdown(&mut self) {
            self.shutdowns.fetch_add(1, Ordering::Relaxed);
        }
    }

    let shutdowns = Arc::new(AtomicUsize::new(0));
    let exec: Box<dyn ExecutorTrait> = Box::new(CountingExecutor {
        shutdowns: Arc::clone(&shutdowns),
    });

    let mut engine = test_engine(exec, None);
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
// `run` and `step` assert on the engine state and panic
// on misuse. The asserts are cheap insurance; these tests pin them so a
// regression that weakens a guard surfaces here.

#[test]
#[should_panic(expected = "not already running")]
fn double_run_panics() {
    let (fake, _) = FakeExecutor::new();
    let mut engine = test_engine(Box::new(fake), None);
    engine.run();
    engine.run();
}

#[test]
#[should_panic(expected = "step()")]
fn step_after_run_panics() {
    let (fake, _) = FakeExecutor::new();
    let mut engine = test_engine(Box::new(fake), None);
    engine.run();
    // step() requires Initialized, not Running.
    engine.step();
}

#[test]
fn submit_after_shutdown_returns_engine_shutting_down() {
    use engine_core::EngineError;
    let (fake, _) = FakeExecutor::new();
    let mut engine = test_engine(Box::new(fake), None);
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
    // Observed through KV claims rather than `execute()` arrivals: a batch
    // built ahead could wait behind the blocked executor without arriving, so
    // an arrival count cannot tell the two apart. A claim is the admission
    // itself.
    //
    // Not a vacuous absence check either — both requests must still complete
    // once released, which rules out passing because the loop wedged.
    let gated = GatedExecutor::new();
    let received = Arc::clone(&gated.received);
    let release_handle = gated.clone();
    let mut engine = engine_with(parts::plain_parts(
        1,
        32,
        None,
        Box::new(FakeRuntimeBridge::default()),
        Box::new(gated),
    ));
    engine.run();

    let s1 = engine
        .submit(Submission::text(&[1], 1, true))
        .expect("submit");
    let s2 = engine
        .submit(Submission::text(&[2], 1, true))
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

    let t1 = wait_for_tokens(&s1, Duration::from_secs(1));
    let t2 = wait_for_tokens(&s2, Duration::from_secs(1));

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

    let (fake, calls) = FakeExecutor::new();
    let mut engine = engine_with(parts::plain_parts(
        4,
        32,
        None,
        Box::new(FakeRuntimeBridge::default()),
        Box::new(fake),
    ));
    engine.run();

    let streams: Vec<_> = (0..N)
        .map(|i| {
            engine
                .submit(Submission::text(&[i as i64 + 1], 1, true))
                .expect("submit")
        })
        .collect();

    let deadline = Instant::now() + Duration::from_secs(2);
    let completed: Vec<_> = streams
        .iter()
        .map(|stream| wait_for_tokens(stream, deadline.saturating_duration_since(Instant::now())))
        .collect();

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

/// What `stream` delivered once its request finished normally, `None` while it
/// runs or if it ended in an error.
fn finished_tokens(stream: &engine_core::AsyncTokenStream) -> Option<Vec<i64>> {
    (stream.is_done() && stream.error().is_none()).then(|| stream.drain_all())
}

/// What `stream` delivers, waiting up to `limit` for its request to finish
/// normally.
fn wait_for_tokens(stream: &engine_core::AsyncTokenStream, limit: Duration) -> Option<Vec<i64>> {
    let deadline = Instant::now() + limit;
    loop {
        if let Some(tokens) = finished_tokens(stream) {
            return Some(tokens);
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// An engine booted from `parts`.
fn engine_with(parts: engine_driver::EngineParts) -> engine_driver::Engine {
    engine_driver::Engine::from_parts(parts).expect("the engine boots from its parts")
}

/// The parts of a vision engine: images on, 64 embedding rows a chunk.
fn vision_parts(executor: Box<dyn engine_core::Executor>) -> engine_driver::EngineParts {
    let mut settings = parts::settings(4, 32);
    settings.media = true;
    let schedule = engine_sched::SchedulerConfig {
        max_image_embedding_rows: 64,
        ..parts::schedule(&settings)
    };
    parts::parts(
        settings,
        schedule,
        &parts::no_kv(),
        &parts::LLAMA3_EOS,
        None,
        Box::new(FakeRuntimeBridge::default()),
        executor,
    )
}
