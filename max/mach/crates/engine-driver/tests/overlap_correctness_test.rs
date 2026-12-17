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
//! Overlap-scheduling correctness tests for the driver loop.
//!
//! These drive the real dispatch-before-commit loop on the CPU, with no GPU and
//! no helper MEFs: the driver asks the `Executor` trait whether overlap is
//! available rather than building device state itself, so [`FakeOverlapExecutor`]
//! can claim capability and record the call order the tests assert on.
//!
//! Device behavior cannot be asserted against a fake. Greedy parity, prefix-cache
//! page commit, and the prefill-to-decode scatter are `#[ignore]`d
//! `unimplemented!()` bodies at the bottom, so `cargo test -- --ignored` reports
//! them as unported rather than passing vacuously.

#![allow(clippy::disallowed_methods, reason = "registry fixtures")]
#![allow(clippy::disallowed_types, reason = "registry boot fixtures")]
#![allow(clippy::items_after_statements)]

use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::{
    CompiledModelHandle, Config, ContextStepMode, Dtype, EngineHandle, GrammarSpec, KvExport,
    KvLease, LaunchedBatch, ModelHandle, ModelParams, OverlapError, RequestId, RetireResult,
    SampledToken, SamplerCapabilities, SchedulingDecision, SchedulingState, SpecAlgorithm,
    StepOverlap, StreamError, Submission, SubmitKind, TensorHandle, TensorMapHandle, TextSubmit,
    disagg::{DisaggCapabilities, Disaggregation, ImportOutcome, KvImport, KvTransferError},
    ready_batch::{ExecutionResult, ReadyBatch, SpecStepPlan},
    traits::{Executor as ExecutorTrait, RuntimeBridge},
};
use engine_driver::Engine;
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy};
use smallvec::SmallVec;

//
// TODO(DISTINF-139): `FakeRuntimeBridge` / `FakeKVCache` are near-copies of the
// ones in `engine_test.rs`, and eight `impl KVCache for Fake*` exist across the
// workspace. Consolidating them into `engine_core::test_util` is its own change;
// duplicating here keeps this one about coverage.

/// One observed call into the executor, in the order the loop made it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Call {
    /// `launch(batch)`, carrying the batch's row ids.
    Launch(Vec<u64>),
    /// `launch(batch)` on a spec engine for a host context/prefill or a decode
    /// batch without drafts, run as the synchronous eager forward.
    LaunchEager(Vec<u64>),
    /// `launch(batch)` of a mixed batch on a spec engine, which runs it synchronously. The flag
    /// is true for a planned verify with drafts.
    LaunchMixed(Vec<u64>, bool),
    /// `retire(launched)`, carrying the retired batch's row ids.
    Retire(Vec<u64>),
    /// A synchronous `execute(batch)` — the loop's non-overlap fallback.
    Execute(Vec<u64>),
    /// `prestage_kv_ops(batch)`: the KV ops of a synchronous step, enqueued
    /// before the step in flight is drained.
    Prestage(Vec<u64>),
    /// `sample_after_masks(launched)` of a step waiting for its gated grammar masks,
    /// carrying its row ids and whether its masks had been published.
    SampleAfterMasks(Vec<u64>, bool),
    /// The transfer connector posted a KV import read for `id` — recorded
    /// into the same log so tests can order posting against the driver's
    /// launches and retires.
    ImportPosted(u64),
}

/// A one-shot gate the test opens. A gated fake's `launch` records the call,
/// then blocks until the gate opens, so a test can observe a step and land a
/// cancel while that step is provably still in flight – no thread-scheduling
/// race, whatever the machine's load average.
type LaunchGate = Arc<(Mutex<bool>, Condvar)>;

/// Each launch's predecessor rows, in launch order (`None` when the launch was
/// not device-fed).
type LaunchPrevLog = Arc<Mutex<Vec<Option<Vec<u64>>>>>;

fn closed_gate() -> LaunchGate {
    Arc::new((Mutex::new(false), Condvar::new()))
}

fn open_gate(gate: &LaunchGate) {
    let mut opened = gate.0.lock().expect("gate mutex poisoned");
    *opened = true;
    gate.1.notify_all();
}

fn close_gate(gate: &LaunchGate) {
    *gate.0.lock().expect("gate mutex poisoned") = false;
}

/// Opens the gate when dropped, so a failing test does not leave the loop
/// blocked in a launch that the engine's shutdown then joins.
struct OpenOnDrop(LaunchGate);

impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        open_gate(&self.0);
    }
}

fn wait_gate(gate: &LaunchGate) {
    let mut opened = gate.0.lock().expect("gate mutex poisoned");
    while !*opened {
        opened = gate.1.wait(opened).expect("gate mutex poisoned");
    }
}

/// An `Executor` that claims overlap capability and records its call order.
///
/// Synchronous by design: these tests assert the *driver's* ordering, so
/// deferring results would add machinery no assertion reads.
struct FakeOverlapExecutor {
    calls: Arc<Mutex<Vec<Call>>>,
    /// Whether each launch, in launch order, was handed a predecessor to feed
    /// from (`prev` was `Some`) — the device-fed pipeline's engagement proof.
    launch_prevs: LaunchPrevLog,
    /// When set, `launch` blocks on this gate after recording the call —
    /// see [`LaunchGate`].
    gate: Option<LaunchGate>,
    /// Launches that pass the gate before it applies.
    ungated_launches: usize,
    launches: usize,
    /// Decode retires still to fail, after the forward ran, as a lost result
    /// would.
    failing_decode_retires: Arc<Mutex<usize>>,
    /// Samples each row's next position (offset by 1000) instead of 0, so a
    /// stream that skips or repeats a position shows in its tokens.
    position_tokens: bool,
    /// When set, `retire` blocks on the gate after this many retires, so a
    /// test can act while a step is launched and not yet retired.
    retire_gate: Option<(LaunchGate, usize)>,
    retires: usize,
    /// Reports gated grammar masks, as the plain chain does.
    late_masks: bool,
    /// Overrides [`ExecutorTrait::step_overlap`] when set.
    overlap: Option<StepOverlap>,
    /// Samples each grammar row's lowest allowed token from the masks it
    /// carries at launch or takes late, and `<pad>` elsewhere, so a row run
    /// without its live masks commits a token its grammar rejects.
    mask_sampling: bool,
    /// The gated masks each step took, by batch id, applied at its retire.
    gated_taken: HashMap<u64, engine_core::SpecBitmaskRows>,
}

/// The lowest token `mask` allows.
fn lowest_allowed(mask: &[u32]) -> i64 {
    let token = (0..mask.len() * 32)
        .find(|&t| mask[t / 32] >> (t % 32) & 1 == 1)
        .expect("a mask allows some token");
    i64::try_from(token).unwrap()
}

impl FakeOverlapExecutor {
    fn new() -> (Self, Arc<Mutex<Vec<Call>>>) {
        Self::with_gate(None)
    }

    /// [`FakeOverlapExecutor::with_gate`], also handing back the
    /// launch-order `prev` log.
    fn tracked_with_gate(gate: Option<LaunchGate>) -> (Self, Arc<Mutex<Vec<Call>>>, LaunchPrevLog) {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let launch_prevs = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                calls: Arc::clone(&calls),
                launch_prevs: Arc::clone(&launch_prevs),
                gate,
                ungated_launches: 0,
                launches: 0,
                failing_decode_retires: Arc::default(),
                position_tokens: false,
                retire_gate: None,
                retires: 0,
                late_masks: false,
                overlap: None,
                mask_sampling: false,
                gated_taken: HashMap::new(),
            },
            calls,
            launch_prevs,
        )
    }

    fn with_gate(gate: Option<LaunchGate>) -> (Self, Arc<Mutex<Vec<Call>>>) {
        let (this, calls, _) = Self::tracked_with_gate(gate);
        (this, calls)
    }

    fn record(&self, call: Call) {
        self.calls.lock().expect("call log poisoned").push(call);
    }

    fn result_for(&self, batch: ReadyBatch) -> ExecutionResult {
        let mut sampled: SmallVec<[SmallVec<[SampledToken; 4]>; 32]> =
            SmallVec::with_capacity(batch.batch_size());
        for (row, seq) in batch.sequences.iter().enumerate() {
            let staged = seq.token_mask.as_deref().or_else(|| {
                batch
                    .spec_bitmasks
                    .as_ref()
                    .and_then(|rows| rows[row].first()?.as_deref())
            });
            let token = if self.position_tokens {
                let position = seq.cached_token_count + seq.active_tokens.len();
                1000 + i64::try_from(position).unwrap()
            } else if self.mask_sampling
                && let Some(mask) = staged
            {
                lowest_allowed(mask)
            } else {
                0
            };
            let mut row: SmallVec<[SampledToken; 4]> = SmallVec::new();
            row.push(SampledToken::new(token));
            sampled.push(row);
        }
        ExecutionResult {
            batch,
            sampled_tokens: sampled,
            ..Default::default()
        }
    }
}

fn row_ids(batch: &ReadyBatch) -> Vec<u64> {
    batch.sequences.iter().map(|s| s.id.0).collect()
}

impl ExecutorTrait for FakeOverlapExecutor {
    fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

    fn sample_after_masks(
        &mut self,
        _: &mut dyn RuntimeBridge,
        launched: &mut LaunchedBatch,
    ) -> Result<(), OverlapError> {
        if let Some(late) = &launched.batch.grammar_mask_gate {
            let masks = late.take(Duration::ZERO);
            self.record(Call::SampleAfterMasks(
                row_ids(&launched.batch),
                masks.is_some(),
            ));
            if let Some(masks) = masks {
                self.gated_taken.insert(launched.batch.batch_id, masks);
            }
        }
        Ok(())
    }

    fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        self.record(Call::Execute(row_ids(&batch)));
        self.result_for(batch)
    }

    fn prestage_kv_ops(&mut self, _: &mut dyn RuntimeBridge, batch: &mut ReadyBatch) {
        self.record(Call::Prestage(row_ids(batch)));
    }

    fn launch(
        &mut self,
        _: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
        prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        self.record(Call::Launch(row_ids(&batch)));
        self.launch_prevs
            .lock()
            .expect("prev log poisoned")
            .push(prev.map(|p| row_ids(&p.batch)));
        self.launches += 1;
        if let Some(gate) = &self.gate
            && self.launches > self.ungated_launches
        {
            wait_gate(gate);
        }
        let launched = batch.clone();
        let result = self.result_for(batch);
        Ok(LaunchedBatch::new(launched).__retire_result(result))
    }

    fn retire(&mut self, _: &mut dyn RuntimeBridge, launched: LaunchedBatch) -> RetireResult {
        self.record(Call::Retire(row_ids(&launched.batch)));
        self.retires += 1;
        if let Some((gate, ungated)) = &self.retire_gate
            && self.retires > *ungated
        {
            wait_gate(gate);
        }
        let mut failing = self.failing_decode_retires.lock().expect("poisoned");
        if launched.batch.is_decode() && *failing > 0 {
            *failing -= 1;
            return Err(OverlapError("injected retire failure".into()));
        }
        drop(failing);
        let late = self.gated_taken.remove(&launched.batch.batch_id);
        let mut result = launched
            .__take_retire_result()
            .ok_or_else(|| OverlapError("retire: nothing launched to retire".into()))?;
        if self.mask_sampling
            && let Some(masks) = late
        {
            for (row, mask) in masks.iter().enumerate() {
                if let Some(mask) = mask.first().and_then(Option::as_deref) {
                    result.sampled_tokens[row][0] = SampledToken::new(lowest_allowed(mask));
                }
            }
        }
        Ok(result)
    }

    fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}

    fn shutdown(&mut self) {}

    fn graph_captured_count(&self) -> usize {
        0
    }

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            step_overlap: self.overlap.unwrap_or(StepOverlap::Spec {
                context_steps: ContextStepMode::Sync,
                mixed_batches: false,
                grammar_mask_gate: self.late_masks,
            }),
            sampler: SamplerCapabilities {
                grammar_masks: true,
                sampling_params: true,
                min_tokens_mask: false,
            },
            ..engine_core::ExecutorFacts::default()
        }
    }
}

const DSPARK_K: usize = 7;
/// The registered `DSpark` pair whose overlap support
/// [`DsparkBoundaryExecutor`] claims.
const DSPARK_MODEL: &str = "modular/MiniMax-M3.1-preview-tp";

#[derive(Clone, Debug)]
struct DsparkBoundaryStep {
    rows: Vec<u64>,
    plan: SpecStepPlan,
    widths: Vec<usize>,
}

/// Device-fed execution is simulated by a request-local cursor, independent of
/// the host's uncommitted anchor. Only the driver lifecycle is under test here.
struct DsparkBoundaryExecutor {
    recorder: FakeOverlapExecutor,
    cursors: HashMap<RequestId, (i64, usize)>,
    steps: Arc<Mutex<Vec<DsparkBoundaryStep>>>,
    first_verify_gate: Option<LaunchGate>,
    /// The overlap support of the adapter the model loads.
    spec_overlap_capable: bool,
}

impl DsparkBoundaryExecutor {
    fn result_for(&mut self, batch: ReadyBatch) -> ExecutionResult {
        let verify = matches!(batch.spec_plan, SpecStepPlan::Verify { k: DSPARK_K });
        let mut sampled_tokens = SmallVec::new();
        let mut next_draft = SmallVec::new();
        let mut widths = Vec::new();
        for seq in &batch.sequences {
            let cursor = self.cursors.entry(seq.id).or_insert((100, 0));
            let width = if verify {
                let width = [DSPARK_K + 1, 1, 3][cursor.1 % 3];
                cursor.1 += 1;
                width
            } else {
                1
            };
            let end = cursor.0 + i64::try_from(width).unwrap();
            sampled_tokens.push((cursor.0..end).map(SampledToken::new).collect());
            cursor.0 = end;
            next_draft.push((end..end + i64::try_from(DSPARK_K).unwrap()).collect());
            widths.push(width);
        }
        self.steps
            .lock()
            .expect("step log poisoned")
            .push(DsparkBoundaryStep {
                rows: row_ids(&batch),
                plan: batch.spec_plan,
                widths,
            });
        ExecutionResult {
            batch,
            sampled_tokens,
            request_errors: Vec::new(),
            spec_next_draft_tokens: Some(next_draft),
            spec_next_draft_scores: None,
            spec_verify_lengths: None,
            step_timing: None,
        }
    }
}

impl ExecutorTrait for DsparkBoundaryExecutor {
    fn initialize(&mut self, rt: &mut dyn RuntimeBridge) {
        self.recorder.initialize(rt);
    }

    fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        self.recorder.record(Call::Execute(row_ids(&batch)));
        self.result_for(batch)
    }

    fn launch(
        &mut self,
        _: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
        _prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        let verify = matches!(batch.spec_plan, SpecStepPlan::Verify { k: DSPARK_K });
        self.recorder.record(if verify {
            Call::Launch(row_ids(&batch))
        } else {
            Call::LaunchEager(row_ids(&batch))
        });
        if verify && let Some(gate) = self.first_verify_gate.take() {
            wait_gate(&gate);
        }
        let launched = batch.clone();
        let result = self.result_for(batch);
        Ok(LaunchedBatch::new(launched).__retire_result(result))
    }

    fn retire(&mut self, rt: &mut dyn RuntimeBridge, launched: LaunchedBatch) -> RetireResult {
        self.recorder.retire(rt, launched)
    }

    fn warmup_graph_capture(&mut self, rt: &mut dyn RuntimeBridge) {
        self.recorder.warmup_graph_capture(rt);
    }

    fn shutdown(&mut self) {
        self.recorder.shutdown();
    }

    fn graph_captured_count(&self) -> usize {
        0
    }

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            step_overlap: if self.spec_overlap_capable {
                StepOverlap::Spec {
                    context_steps: ContextStepMode::Sync,
                    mixed_batches: false,
                    grammar_mask_gate: false,
                }
            } else {
                StepOverlap::Plain {
                    grammar_mask_gate: false,
                }
            },
            sampler: self.recorder.facts().sampler,
            ..engine_core::ExecutorFacts::default()
        }
    }
}

struct FakeRuntimeBridge;

unsafe impl Sync for FakeRuntimeBridge {}

impl RuntimeBridge for FakeRuntimeBridge {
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
        0
    }
}

fn overlap_config(max_batch_size: usize) -> Config {
    Config {
        max_batch_size,
        max_seq_len: 128,
        overlap_enabled: true,
        ..Config::default()
    }
}

/// [`running_overlap_engine`] whose decode retires fail while `failing`, the
/// count still to fail, is above zero.
fn running_failing_retire_engine(
    config: Config,
    failing: &Arc<Mutex<usize>>,
) -> (Engine, Arc<Mutex<Vec<Call>>>) {
    let mut engine = engine_with(config, ModelParams::default(), Box::new(FakeRuntimeBridge));
    let (mut fake, log) = FakeOverlapExecutor::new();
    fake.failing_decode_retires = Arc::clone(failing);
    engine.initialize(Some(Box::new(fake)), None);
    engine.run();
    (engine, log)
}

/// An engine wired for the overlap loop, already running.
fn running_overlap_engine(config: Config) -> (Engine, Arc<Mutex<Vec<Call>>>) {
    running_gated_overlap_engine(config, None)
}

/// [`running_overlap_engine`], with the fake's `launch` optionally blocked
/// on a gate the test holds (`None` keeps every launch ungated). The test keeps
/// its own `Arc` clone of the gate, so nothing is returned back.
fn running_gated_overlap_engine(
    config: Config,
    gate: Option<LaunchGate>,
) -> (Engine, Arc<Mutex<Vec<Call>>>) {
    running_gated_engine(config, ModelParams::default(), gate, 0)
}

/// [`running_gated_overlap_engine`] over `model`, with the first `ungated`
/// launches let through the gate.
fn running_gated_engine(
    config: Config,
    model: ModelParams,
    gate: Option<LaunchGate>,
    ungated: usize,
) -> (Engine, Arc<Mutex<Vec<Call>>>) {
    let mut engine = engine_with(config, model, Box::new(FakeRuntimeBridge));
    let (mut fake, log) = FakeOverlapExecutor::with_gate(gate);
    fake.ungated_launches = ungated;
    engine.initialize(Some(Box::new(fake)), None);
    engine.run();
    (engine, log)
}

/// An engine over `model` whose retires after the first `ungated` block on
/// `gate`, and its executor's call log.
fn running_retire_gated_engine(
    config: Config,
    model: ModelParams,
    gate: &LaunchGate,
    ungated: usize,
) -> (Engine, Arc<Mutex<Vec<Call>>>) {
    let mut engine = engine_with(config, model, Box::new(FakeRuntimeBridge));
    let (mut fake, log) = FakeOverlapExecutor::new();
    fake.retire_gate = Some((Arc::clone(gate), ungated));
    engine.initialize(Some(Box::new(fake)), None);
    engine.run();
    (engine, log)
}

type DsparkBoundaryLog = Arc<Mutex<Vec<DsparkBoundaryStep>>>;

/// The boundary engine over M3.1 `DSpark`. `tag` names the caller: the spec
/// artifacts land in a per-tag temp dir, so two of these engines booting
/// concurrently never rewrite each other's MEF.
fn running_dspark_boundary_engine(
    tag: &str,
    gate: Option<LaunchGate>,
) -> (Engine, Arc<Mutex<Vec<Call>>>, DsparkBoundaryLog) {
    running_spec_boundary_engine(
        DSPARK_MODEL,
        Vec::new(),
        dspark_spec_artifacts(tag),
        <engine_rt::MiniMaxM3DsparkSpecStepExecutor as engine_rt::RuntimeSpecStepExecutor>::supports_overlap(),
        gate,
    )
}

/// A greedy spec export stand-in: a spec MEF whose sidecar declares bitmask
/// acceptance and records the drafter files beside it, which a recording
/// drafter's boot re-hashes. Returns the MEF and drafter paths.
fn spec_artifacts(tag: &str, files: &[&str]) -> (String, String) {
    let dir = std::env::temp_dir().join(format!("mach-overlap-{tag}-{}", std::process::id()));
    let draft = dir.join("drafter");
    std::fs::create_dir_all(&draft).expect("temp dir");
    let mut recorded = Vec::new();
    for name in files {
        let path = draft.join(name);
        std::fs::write(&path, name.as_bytes()).expect("drafter file");
        let sha = engine_core::mef_hash::mef_sha256(&path.to_string_lossy()).expect("hash");
        recorded.push(format!(r#""{name}":"{sha}""#));
    }
    let mef = dir.join("spec.mef");
    std::fs::write(&mef, tag.as_bytes()).expect("mef");
    let path = mef.to_string_lossy().into_owned();
    let sha = engine_core::mef_hash::mef_sha256(&path).expect("hash");
    std::fs::write(
        mef.with_extension("input-spec.json"),
        format!(
            r#"{{"mef_sha256":"{sha}","acceptance_mode":"greedy","bitmask_acceptance":true,
                "drafter":{{"files":{{{}}},"target_layer_ids":[0]}}}}"#,
            recorded.join(",")
        ),
    )
    .expect("sidecar");
    (path, draft.to_string_lossy().into_owned())
}

/// The M3.1 `DSpark` export stand-in: the config every such drafter's record
/// must name, its weights being shard-named.
fn dspark_spec_artifacts(tag: &str) -> (String, String) {
    spec_artifacts(
        tag,
        engine_core::drafter_provenance::MINIMAX_M3_DSPARK_DRAFTER_FILES,
    )
}

/// The boundary engine over `model` with its registered drafter, on
/// `devices`, claiming the overlap support its adapter declares.
fn running_spec_boundary_engine(
    model_id: &str,
    devices: Vec<usize>,
    (spec_mef_path, spec_model_path): (String, String),
    spec_overlap_capable: bool,
    gate: Option<LaunchGate>,
) -> (Engine, Arc<Mutex<Vec<Call>>>, DsparkBoundaryLog) {
    let mut config = overlap_config(2);
    config.device_ordinals = devices;
    config.spec.enabled = true;
    config.spec.k = DSPARK_K;
    config.spec.algorithm = SpecAlgorithm::Dflash;
    config.spec.spec_model_path = spec_model_path;
    config.spec.spec_mef_path = spec_mef_path;
    let mut model = engine_core::model_registry::params_for_id(model_id).expect("registered");
    model.kv_cache_configs.push(
        engine_core::model_registry::spec_draft_kv_group(model_id, SpecAlgorithm::Dflash)
            .expect("declared"),
    );
    let mut engine = engine_with(config, model, Box::new(FakeRuntimeBridge));
    let (recorder, calls) = FakeOverlapExecutor::new();
    let steps = Arc::new(Mutex::new(Vec::new()));
    engine.initialize(
        Some(Box::new(DsparkBoundaryExecutor {
            recorder,
            cursors: HashMap::new(),
            steps: Arc::clone(&steps),
            first_verify_gate: gate,
            spec_overlap_capable,
        })),
        None,
    );
    engine.run();
    (engine, calls, steps)
}

fn await_dspark_verify_launch(log: &Arc<Mutex<Vec<Call>>>, id: RequestId) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if calls_of(log)
            .iter()
            .any(|call| matches!(call, Call::Launch(rows) if rows.contains(&id.0)))
        {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    false
}

fn assert_dspark_launches_retired(calls: &[Call]) {
    let launched: Vec<_> = calls
        .iter()
        .filter_map(|call| match call {
            Call::Launch(rows) | Call::LaunchEager(rows) | Call::LaunchMixed(rows, _) => Some(rows),
            _ => None,
        })
        .collect();
    let retired: Vec<_> = calls
        .iter()
        .filter_map(|call| match call {
            Call::Retire(rows) => Some(rows),
            _ => None,
        })
        .collect();
    assert!(
        !launched.is_empty(),
        "DSpark overlap never launched: {calls:?}"
    );
    assert_eq!(
        launched, retired,
        "every spec launch must retire once, in order: {calls:?}"
    );
    let depths = un_retired_depths(calls);
    assert!(
        depths.iter().all(|&depth| (0..=2).contains(&depth)),
        "invalid overlap depth: {calls:?}"
    );
    assert_eq!(
        depths.last(),
        Some(&0),
        "spec work left in flight: {calls:?}"
    );
    assert!(
        !calls.iter().any(|call| matches!(call, Call::Execute(_))),
        "spec overlap fell back to the serial loop: {calls:?}"
    );
}

fn await_completion(engine: &Engine, id: RequestId, within: Duration) -> Option<Vec<i64>> {
    let deadline = Instant::now() + within;
    while Instant::now() < deadline {
        if let Some(tokens) = engine.poll(id).expect("poll") {
            return Some(tokens);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    None
}

/// Wait until the loop has retired every batch it launched and at least one
/// retire happened, i.e. the log reached its terminal shape. Unlike a
/// log-growth stability heuristic this cannot fire early on a descheduled loop
/// thread: it proceeds only on the end state itself. Returns `false` if the
/// terminal shape had not been reached by `within`.
fn await_retire_balance(log: &Arc<Mutex<Vec<Call>>>, within: Duration) -> bool {
    let deadline = Instant::now() + within;
    while Instant::now() < deadline {
        let calls = calls_of(log);
        let balanced = un_retired_depths(&calls).last().is_some_and(|d| *d == 0)
            && calls.iter().any(|c| matches!(c, Call::Retire(_)));
        if balanced {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    false
}

fn calls_of(log: &Arc<Mutex<Vec<Call>>>) -> Vec<Call> {
    log.lock().expect("call log poisoned").clone()
}

/// How many batches were launched but not yet retired, after each call. The
/// dispatch-before-commit shape drives this to 2 (batch N launched while N-1
/// still awaits retire); a value of 3 would mean the loop admitted a third
/// batch's KV, and a value that never exceeds 1 means it never pipelined.
fn un_retired_depths(calls: &[Call]) -> Vec<i32> {
    let mut depth = 0;
    let mut seen = Vec::new();
    for call in calls {
        match call {
            Call::Launch(_) | Call::LaunchEager(_) | Call::LaunchMixed(..) => depth += 1,
            Call::Retire(_) => depth -= 1,
            Call::Execute(_)
            | Call::ImportPosted(_)
            | Call::SampleAfterMasks(..)
            | Call::Prestage(_) => {}
        }
        seen.push(depth);
    }
    seen
}

// The loop under overlap

/// The loop runs under overlap, and it goes through `launch`/`retire` rather
/// than falling back to the synchronous `execute`.
#[test]
fn the_overlap_loop_completes_a_request_through_launch_and_retire() {
    let (mut engine, log) = running_overlap_engine(overlap_config(2));

    let id = engine
        .submit_polling(Submission::text(&[7], 2, true))
        .expect("submit");
    let tokens = await_completion(&engine, id, Duration::from_secs(5));
    engine.shutdown();

    let tokens = tokens.expect("the overlap loop did not complete the request");
    assert_eq!(tokens.len(), 2, "got {tokens:?}");

    let calls = calls_of(&log);
    assert!(
        calls.iter().any(|c| matches!(c, Call::Launch(_))),
        "the loop must reach launch() under overlap, saw {calls:?}"
    );
    assert!(
        calls.iter().any(|c| matches!(c, Call::Retire(_))),
        "a launched batch must be retired, saw {calls:?}"
    );
}

/// A failed retire has no `advance`, so the loop must tell the scheduler the
/// launch is over (`fail_retire` retires the step). A launch left on the books
/// would hold its leases, and the next request's pipelined launches would
/// overrun the depth-1 bound.
#[test]
fn a_failed_retire_does_not_leave_its_launch_unretired() {
    let remaining = Arc::new(Mutex::new(1));
    let (mut engine, log) = running_failing_retire_engine(overlap_config(2), &remaining);
    let first = engine
        .submit_polling(Submission::text(&[7], 4, true))
        .expect("submit");
    let deadline = Instant::now() + Duration::from_secs(5);
    while *remaining.lock().expect("poisoned") > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(*remaining.lock().expect("poisoned"), 0, "no decode retired");
    assert!(await_retire_balance(&log, Duration::from_secs(5)));
    let _ = engine.poll(first);

    let second = engine
        .submit_polling(Submission::text(&[7], 4, true))
        .expect("submit");
    let tokens = await_completion(&engine, second, Duration::from_secs(5));
    engine.shutdown();
    assert_eq!(tokens.map(|t| t.len()), Some(4));
}

/// Every launched batch is retired exactly once, in launch order.
///
/// A launch whose rows are never retired leaves them in `in_flight` forever:
/// they are filtered out of every later batch, hold their KV, and never wake
/// their client. That is the failure this loop's error paths exist to prevent,
/// and it is invisible to a test that only checks tokens came back.
#[test]
fn every_launched_batch_is_retired_exactly_once_in_order() {
    let (mut engine, log) = running_overlap_engine(overlap_config(2));

    let a = engine
        .submit_polling(Submission::text(&[1], 3, true))
        .expect("submit a");
    let b = engine
        .submit_polling(Submission::text(&[2], 3, true))
        .expect("submit b");
    assert!(await_completion(&engine, a, Duration::from_secs(5)).is_some());
    assert!(await_completion(&engine, b, Duration::from_secs(5)).is_some());
    engine.shutdown();

    let calls = calls_of(&log);
    let launched: Vec<&Vec<u64>> = calls
        .iter()
        .filter_map(|c| match c {
            Call::Launch(rows) => Some(rows),
            _ => None,
        })
        .collect();
    let retired: Vec<&Vec<u64>> = calls
        .iter()
        .filter_map(|c| match c {
            Call::Retire(rows) => Some(rows),
            _ => None,
        })
        .collect();
    assert_eq!(
        launched, retired,
        "launch and retire must pair up in order, saw {calls:?}"
    );
}

/// The loop never holds more than two batches un-retired.
///
/// Two is the dispatch-before-commit depth: batch N is launched while N-1 still
/// awaits its retire. Three would mean a third batch's KV was admitted before
/// the first was released, which is over-admission the KV sizing does not budget
/// for.
#[test]
fn the_loop_never_admits_a_third_un_retired_batch() {
    let (mut engine, log) = running_overlap_engine(overlap_config(2));

    let a = engine
        .submit_polling(Submission::text(&[1], 4, true))
        .expect("submit a");
    let b = engine
        .submit_polling(Submission::text(&[2], 4, true))
        .expect("submit b");
    assert!(await_completion(&engine, a, Duration::from_secs(5)).is_some());
    assert!(await_completion(&engine, b, Duration::from_secs(5)).is_some());
    engine.shutdown();

    let calls = calls_of(&log);
    let depths = un_retired_depths(&calls);
    let peak = depths.iter().copied().max().unwrap_or(0);
    assert_eq!(
        peak, 2,
        "the peak un-retired depth pins the loop from both sides: 1 would mean it \
         stopped pipelining and became serial, 3 would mean it admitted a third \
         batch's KV before releasing the first. Saw {calls:?}"
    );
    assert!(
        depths.iter().all(|d| *d >= 0),
        "a retire preceded its launch, saw {calls:?}"
    );
    assert_eq!(
        depths.last().copied().unwrap_or(0),
        0,
        "shutdown left a batch un-retired, saw {calls:?}"
    );
}

/// Shutdown drains the in-flight batch rather than abandoning its rows.
#[test]
fn shutdown_retires_the_in_flight_batch() {
    let (mut engine, log) = running_overlap_engine(overlap_config(1));

    let _id = engine
        .submit_polling(Submission::text(&[7], 64, true))
        .expect("submit");
    // Let the loop get several steps in, then shut down mid-request.
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        if calls_of(&log).len() >= 4 {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    engine.shutdown();

    let calls = calls_of(&log);
    let launches = calls
        .iter()
        .filter(|c| matches!(c, Call::Launch(_)))
        .count();
    let retires = calls
        .iter()
        .filter(|c| matches!(c, Call::Retire(_)))
        .count();
    assert!(launches > 0, "the loop never launched, saw {calls:?}");
    assert_eq!(
        launches, retires,
        "shutdown left a batch un-retired, saw {calls:?}"
    );
}

/// `max_new_tokens` is never overrun.
///
/// The loop launches step N+1 before N commits, so without the overrun guard a
/// request would receive one token past its budget. A budget of 1 is the sharp
/// case: the very first decode step is already the last.
#[test]
fn max_new_tokens_is_never_overrun_under_overlap() {
    for budget in [1_usize, 2, 5] {
        let (mut engine, _log) = running_overlap_engine(overlap_config(1));
        let id = engine
            .submit_polling(Submission::text(&[7], budget, true))
            .expect("submit");
        let tokens = await_completion(&engine, id, Duration::from_secs(5));
        engine.shutdown();

        let tokens = tokens.unwrap_or_else(|| panic!("budget {budget} did not complete"));
        assert_eq!(tokens.len(), budget, "budget {budget} produced {tokens:?}");
    }
}

/// A cancelled request stops early and its rows are released.
///
/// Under overlap the step already launched still completes, so `advance` has to
/// discard that output instead of streaming it past the cancel.
///
/// Determinism: the fake's `launch` blocks on a gate the test holds, so once
/// the first `Launch` is observable the loop is provably blocked inside it — it
/// cannot return from that step until the test opens the gate, whatever the
/// machine's load. The cancel is therefore enqueued while step 1 is in flight,
/// and the bound below — at most k + 1 launches for the k = 1 in-flight step,
/// the slack covering a decode-ahead already dispatched before the cancel
/// drained — is a property of the schedule, not of thread timing. Waiting on "the loop has gone quiet" cannot
/// do this: a near-instant fake lets the loop run tens of steps before a
/// loaded test thread ever observes the first one.
#[test]
fn a_cancelled_request_does_not_deliver_its_whole_budget() {
    let gate = closed_gate();
    let (mut engine, log) =
        running_gated_overlap_engine(overlap_config(1), Some(Arc::clone(&gate)));

    // Budget under `overlap_config`'s `max_seq_len`, so running to it is a real
    // outcome the cancel has to prevent rather than one capacity rules out.
    const BUDGET: usize = 64;
    let id = engine
        .submit_polling(Submission::text(&[7], BUDGET, true))
        .expect("submit");
    // Wait until the first launch is recorded; the fake then blocks inside it
    // until the gate opens, so the cancel below lands mid-step by construction.
    let deadline = Instant::now() + Duration::from_secs(5);
    while calls_of(&log).is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    let started = !calls_of(&log).is_empty();
    engine.cancel(id);
    // Open the gate only after the cancel is enqueued: the loop finishes the
    // in-flight step, drains the cancel at the next `construct_batch`, and —
    // because a cancelled row is excluded from the overlap re-dispatch
    // allow-set and terminates at its own retirement — never launches again.
    // Opening before any failure path also keeps `shutdown` from joining a
    // loop still parked at the gate.
    open_gate(&gate);

    // A cancelled polling request publishes no terminal result, so waiting on
    // `poll` would always burn the full deadline. Wait for the terminal log
    // shape instead: every launch retired, which the loop reaches in
    // milliseconds once the cancel lands — and never reaches if it does not,
    // because then the request runs out its whole budget first.
    let settled = await_retire_balance(&log, Duration::from_secs(5));
    let tokens = engine.poll(id).expect("poll");
    engine.shutdown();

    assert!(started, "the loop never launched within 5s");
    assert!(settled, "the loop never settled after the cancel");

    // The launch count is the assertion, not the delivered tokens: a cancelled
    // request may never poll terminal, so asserting only on `tokens` skips the
    // check on exactly the path under test. One launch per decode step means an
    // ignored cancel spends the whole budget — 64 launches, not the ≤ 2 a
    // cancel drained at the next scheduler iteration permits.
    let launches = calls_of(&log)
        .iter()
        .filter(|c| matches!(c, Call::Launch(_)))
        .count();
    assert!(
        launches <= 2,
        "cancel did not stop generation: {launches} launches against a {BUDGET}-token budget"
    );
    if let Some(tokens) = tokens {
        assert!(
            tokens.len() < BUDGET,
            "a cancelled request must not deliver its whole budget, got {}",
            tokens.len()
        );
    }
    // Whether or not the client saw a terminal poll, the loop must have balanced
    // its launches: a cancel mid-flight is the classic leaked-row path.
    let calls = calls_of(&log);
    assert_eq!(
        un_retired_depths(&calls).last().copied().unwrap_or(0),
        0,
        "cancel left a batch un-retired, saw {calls:?}"
    );
}

/// Holds the first launch `hold` picks on a gate, then fails that launch's
/// retire.
struct RetireFailingExecutor {
    recorder: FakeOverlapExecutor,
    gate: LaunchGate,
    held: Arc<AtomicBool>,
    hold: fn(&ReadyBatch, Option<&LaunchedBatch>) -> bool,
    fail_batch: Option<u64>,
}

/// Whether `batch` re-dispatches a row of the batch still in flight.
fn redispatches_a_row(batch: &ReadyBatch, prev: Option<&LaunchedBatch>) -> bool {
    prev.is_some_and(|p| {
        p.batch
            .sequences
            .iter()
            .any(|ps| batch.sequences.iter().any(|s| s.id == ps.id))
    })
}

fn is_decode(batch: &ReadyBatch, _prev: Option<&LaunchedBatch>) -> bool {
    batch.is_decode()
}

impl ExecutorTrait for RetireFailingExecutor {
    fn initialize(&mut self, rt: &mut dyn RuntimeBridge) {
        self.recorder.initialize(rt);
    }

    fn execute(&mut self, rt: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        self.recorder.execute(rt, batch)
    }

    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
        prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        let hold = self.fail_batch.is_none() && (self.hold)(&batch, prev);
        if hold {
            self.fail_batch = Some(batch.batch_id);
        }
        let launched = self.recorder.launch(rt, batch, prev);
        if hold {
            self.held.store(true, Ordering::Release);
            wait_gate(&self.gate);
        }
        launched
    }

    fn retire(&mut self, rt: &mut dyn RuntimeBridge, launched: LaunchedBatch) -> RetireResult {
        if Some(launched.batch.batch_id) == self.fail_batch {
            self.recorder.record(Call::Retire(row_ids(&launched.batch)));
            return Err(OverlapError("injected retire failure".into()));
        }
        self.recorder.retire(rt, launched)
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
            sampler: self.recorder.facts().sampler,
            ..engine_core::ExecutorFacts::default()
        }
    }
}

fn await_done(stream: &engine_core::async_token_stream::AsyncTokenStream, within: Duration) {
    let deadline = Instant::now() + within;
    while !stream.is_done() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// DISTINF-755. The lost batch re-dispatched a row whose previous step then
/// committed, which took the row out of `in_flight` while the lost step was
/// still outstanding. A prefill makes the loop retire that batch before
/// launching, and the retire fails. The row must fail: left running, it kept
/// the lost step in its cache length and streamed every later token one
/// position ahead, then finished as if nothing had happened.
///
/// Determinism: the re-dispatch launch blocks on the gate until the prefill is
/// queued, so the next construct is that prefill.
#[test]
fn a_failed_retire_before_a_prefill_drain_fails_every_live_row() {
    let config = overlap_config(2);
    let mut engine = engine_with(config, ModelParams::default(), Box::new(FakeRuntimeBridge));
    let (recorder, log) = FakeOverlapExecutor::new();
    let gate = closed_gate();
    let held = Arc::new(AtomicBool::new(false));
    engine.initialize(
        Some(Box::new(RetireFailingExecutor {
            recorder,
            gate: Arc::clone(&gate),
            held: Arc::clone(&held),
            hold: redispatches_a_row,
            fail_batch: None,
        })),
        None,
    );
    engine.run();

    let decoding = engine
        .submit(Submission::text(&[7], 40, true))
        .expect("submit");
    let deadline = Instant::now() + Duration::from_secs(5);
    while !held.load(Ordering::Acquire) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    let reached = held.load(Ordering::Acquire);
    let prefill = engine
        .submit(Submission::text(&[8], 2, true))
        .expect("submit");
    open_gate(&gate);
    await_done(&decoding, Duration::from_secs(5));
    await_done(&prefill, Duration::from_secs(5));
    let settled = await_retire_balance(&log, Duration::from_secs(5));
    engine.shutdown();

    assert!(reached, "the loop never re-dispatched a row");
    assert!(settled, "the loop left a batch un-retired");
    let calls = calls_of(&log);
    let prefill_launch = calls
        .iter()
        .position(|c| c == &Call::Launch(vec![prefill.id().0]))
        .expect("the prefill launched");
    assert_eq!(
        calls[prefill_launch - 1],
        Call::Retire(vec![decoding.id().0]),
        "the failed retire must be the drain before the prefill launch: {calls:?}",
    );
    assert!(
        matches!(decoding.error(), Some(StreamError::ExecutionFailed(_))),
        "a row of the lost batch must fail, not keep streaming: {:?}, {} tokens",
        decoding.error(),
        decoding.drain_all().len(),
    );
    assert!(prefill.is_done() && prefill.error().is_none());
}

/// Marks every launch as having submitted all of its kernels, as the real
/// plain-decode chain does, and holds the first decode launch that
/// re-dispatches a row until the test opens the gate. `async_prefill` is what
/// it answers to `launches_prefill_async`.
struct InputReleasingExecutor {
    recorder: FakeOverlapExecutor,
    gate: LaunchGate,
    held: Arc<AtomicBool>,
    async_prefill: bool,
}

impl ExecutorTrait for InputReleasingExecutor {
    fn initialize(&mut self, rt: &mut dyn RuntimeBridge) {
        self.recorder.initialize(rt);
    }

    fn execute(&mut self, rt: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        self.recorder.execute(rt, batch)
    }

    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
        prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        let hold = !self.held.load(Ordering::Acquire) && redispatches_a_row(&batch, prev);
        let launched = self.recorder.launch(rt, batch, prev);
        if hold {
            self.held.store(true, Ordering::Release);
            wait_gate(&self.gate);
        }
        launched.map(LaunchedBatch::with_inputs_released)
    }

    fn retire(&mut self, rt: &mut dyn RuntimeBridge, launched: LaunchedBatch) -> RetireResult {
        self.recorder.retire(rt, launched)
    }

    fn prestage_kv_ops(&mut self, rt: &mut dyn RuntimeBridge, batch: &mut ReadyBatch) {
        self.recorder.prestage_kv_ops(rt, batch);
    }

    fn launches_prefill_async(&self, batch: &ReadyBatch) -> bool {
        self.async_prefill && !batch.is_decode()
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
            sampler: self.recorder.facts().sampler,
            ..engine_core::ExecutorFacts::default()
        }
    }
}

/// Runs a decode, holds its first re-dispatch until a prefill is queued, and
/// returns the call log with the decode's and the prefill's ids. The held
/// launch is what makes the next construct that prefill, beside the decode's
/// row when `in_flight` turns on in-flight batching.
fn prefill_behind_a_released_decode(async_prefill: bool, in_flight: bool) -> (Vec<Call>, u64, u64) {
    let config = overlap_config(2);
    let mut engine = engine_with(config, ModelParams::default(), Box::new(FakeRuntimeBridge));
    let (mut recorder, log) = FakeOverlapExecutor::new();
    recorder.position_tokens = true;
    let gate = closed_gate();
    let held = Arc::new(AtomicBool::new(false));
    engine.initialize(
        Some(Box::new(InputReleasingExecutor {
            recorder,
            gate: Arc::clone(&gate),
            held: Arc::clone(&held),
            async_prefill,
        })),
        in_flight.then(|| DefaultSchedulingPolicy::new(in_flight_scheduling_config())),
    );
    engine.run();

    let decoding = engine
        .submit(Submission::text(&[7], 40, true))
        .expect("submit");
    let deadline = Instant::now() + Duration::from_secs(5);
    while !held.load(Ordering::Acquire) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(
        held.load(Ordering::Acquire),
        "the loop never re-dispatched a row"
    );
    let prefill = engine
        .submit(Submission::text(&[8], 2, true))
        .expect("submit");
    open_gate(&gate);
    await_done(&decoding, Duration::from_secs(5));
    await_done(&prefill, Duration::from_secs(5));
    let settled = await_retire_balance(&log, Duration::from_secs(5));
    engine.shutdown();

    assert!(settled, "the loop left a batch un-retired");
    assert!(decoding.is_done() && decoding.error().is_none());
    assert!(prefill.is_done() && prefill.error().is_none());
    // Each token is its position, so a row fed from the wrong place or
    // started at the wrong cache length shows in its stream.
    assert_eq!(decoding.drain_all(), (1001..=1040).collect::<Vec<i64>>());
    assert_eq!(prefill.drain_all(), [1001, 1002]);
    let calls = calls_of(&log);
    assert!(un_retired_depths(&calls).iter().all(|&d| d <= 2));
    (calls, decoding.id().0, prefill.id().0)
}

/// The retires between the decode's last launch before the prefill and the
/// prefill's launch, and the call right after the prefill's launch.
fn around_the_prefill_launch(calls: &[Call], decoding: u64, prefill: u64) -> (Vec<Call>, Call) {
    let prefill_launch = calls
        .iter()
        .position(|c| c == &Call::Launch(vec![prefill]))
        .expect("the prefill launched");
    let decode_launch = calls[..prefill_launch]
        .iter()
        .rposition(|c| c == &Call::Launch(vec![decoding]))
        .expect("the decode launched before the prefill");
    (
        calls[decode_launch + 1..prefill_launch].to_vec(),
        calls[prefill_launch + 1].clone(),
    )
}

/// An asynchronous prefill launches straight behind a decode that released
/// its inputs, and the decode retires, commits and frees its rows while the
/// prefill runs.
#[test]
fn an_async_prefill_launches_behind_a_released_decode() {
    let (calls, decoding, prefill) = prefill_behind_a_released_decode(true, false);
    let (before, after) = around_the_prefill_launch(&calls, decoding, prefill);
    assert_eq!(
        before,
        [Call::Retire(vec![decoding])],
        "only the pipelined retire of the step before, no drain: {calls:?}",
    );
    assert_eq!(
        after,
        Call::Retire(vec![decoding]),
        "the decode retires right behind the prefill launch: {calls:?}",
    );
}

/// The next decode launches behind the asynchronous prefill rather than
/// waiting for its commit: no drain of the prefill sits between them, and the
/// prefill's row joins that decode, fed the token the prefill samples.
#[test]
fn a_decode_launches_behind_an_async_prefill() {
    let (calls, decoding, prefill) = prefill_behind_a_released_decode(true, false);
    let prefill_launch = calls
        .iter()
        .position(|c| c == &Call::Launch(vec![prefill]))
        .expect("the prefill launched");
    let prefill_retire = prefill_launch
        + calls[prefill_launch..]
            .iter()
            .position(|c| c == &Call::Retire(vec![prefill]))
            .expect("the prefill retired");
    assert_eq!(
        calls[prefill_launch + 1..prefill_retire],
        [
            Call::Retire(vec![decoding]),
            Call::Launch(vec![decoding, prefill])
        ],
        "the decode, with the prefill's row, launches while the prefill is in flight: {calls:?}",
    );
}

/// With in-flight batching, the prompt that arrives while a decode runs rides
/// a mixed step beside the decode's row, which launches straight behind the
/// decode: no drain sits between them. The streams are each row's positions,
/// so the row fed on device kept its token and cache length.
#[test]
fn a_mixed_step_launches_behind_a_released_decode() {
    let (calls, decoding, prefill) = prefill_behind_a_released_decode(true, true);
    let mixed = calls
        .iter()
        .position(|c| c == &Call::Launch(vec![prefill, decoding]))
        .expect("the mixed step launched");
    let decode_launch = calls[..mixed]
        .iter()
        .rposition(|c| c == &Call::Launch(vec![decoding]))
        .expect("the decode launched before the mixed step");
    assert_eq!(
        calls[decode_launch + 1..mixed],
        [Call::Retire(vec![decoding])],
        "only the pipelined retire of the step before, no drain: {calls:?}",
    );
    assert_eq!(
        calls[mixed + 1],
        Call::Retire(vec![decoding]),
        "the decode retires right behind the mixed step's launch: {calls:?}",
    );
}

/// A decode whose launch released its inputs still retires before a
/// synchronous prefill: launching first would only defer its commit, since the
/// stream runs the decode first either way. The prefill's KV ops go out before
/// that drain, so their host cost runs while the decode does.
#[test]
fn a_prefill_retires_a_released_decode_first() {
    let (calls, decoding, prefill) = prefill_behind_a_released_decode(false, false);
    let (before, _) = around_the_prefill_launch(&calls, decoding, prefill);
    assert_eq!(
        before,
        [
            Call::Retire(vec![decoding]),
            Call::Prestage(vec![prefill]),
            Call::Retire(vec![decoding]),
        ],
        "the pipelined retire of the step before, the prefill's KV ops, then the drain: {calls:?}",
    );
}

/// DISTINF-755, behind a mixed step. With in-flight batching on, a prefill
/// that arrives while the first decode batch runs makes the next construct a
/// mixed batch that re-dispatches that batch's rows, fed on device, and it
/// launches behind the batch. That batch's pipelined retire fails. Every row
/// must fail, including in the mixed step still in flight: left running, each
/// kept the lost step in its in-flight count and streamed one position ahead.
/// The prompt beside them is unaffected.
///
/// Determinism: the decode launch blocks on the gate until the prefill is
/// queued, so the next construct holds both the prefill and the decode rows.
#[test]
fn a_failed_retire_behind_a_mixed_step_fails_every_live_row() {
    let config = overlap_config(4);
    let mut engine = engine_with(config, ModelParams::default(), Box::new(FakeRuntimeBridge));
    let (mut recorder, calls) = FakeOverlapExecutor::new();
    recorder.position_tokens = true;
    let gate = closed_gate();
    let held = Arc::new(AtomicBool::new(false));
    let policy = DefaultSchedulingPolicy::new(in_flight_scheduling_config());
    engine.initialize(
        Some(Box::new(RetireFailingExecutor {
            recorder,
            gate: Arc::clone(&gate),
            held: Arc::clone(&held),
            hold: is_decode,
            fail_batch: None,
        })),
        Some(policy),
    );
    // Queued before the loop starts, so one prefill seats both.
    let decoding = [
        engine
            .submit(Submission::text(&[7], 40, true))
            .expect("submit"),
        engine
            .submit(Submission::text(&[8], 40, true))
            .expect("submit"),
    ];
    engine.run();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !held.load(Ordering::Acquire) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    let reached = held.load(Ordering::Acquire);
    let prefill = engine
        .submit(Submission::text(&[9], 2, true))
        .expect("submit");
    open_gate(&gate);
    for stream in decoding.iter().chain([&prefill]) {
        await_done(stream, Duration::from_secs(5));
    }
    let settled = await_retire_balance(&calls, Duration::from_secs(5));
    engine.shutdown();

    assert!(reached, "the loop never launched a decode batch");
    assert!(settled, "the loop left a batch un-retired");
    for stream in &decoding {
        let tokens = stream.drain_all();
        assert!(
            matches!(stream.error(), Some(StreamError::ExecutionFailed(_))),
            "a row of the lost batch must fail, not keep streaming: {:?}, tokens {tokens:?}",
            stream.error(),
        );
        assert_eq!(tokens, [1001], "only the prefill's token may stream");
    }
    let ids: Vec<u64> = decoding.iter().map(|s| s.id().0).collect();
    let calls = calls_of(&calls);
    // The rows' last decode-only launch: the prefill seated them, and the
    // decode batch, launched behind it, failed. The prefill's pipelined retire
    // comes first, then the mixed step launches behind the decode batch.
    let decode_launch = calls
        .iter()
        .rposition(|c| c == &Call::Launch(ids.clone()))
        .expect("the decode batch launched");
    let mixed: Vec<u64> = std::iter::once(prefill.id().0)
        .chain(ids.iter().copied())
        .collect();
    assert_eq!(
        calls[decode_launch..decode_launch + 4],
        [
            Call::Launch(ids.clone()),
            Call::Retire(ids.clone()),
            Call::Launch(mixed),
            Call::Retire(ids),
        ],
        "the mixed step launches behind the decode batch, whose retire fails: {calls:?}",
    );
    assert!(prefill.is_done() && prefill.error().is_none());
}

/// The terminal window is followed by one discarded decode-ahead when the
/// window could have left the request running. At budget 11 the step in
/// flight is certain to end it, one token of budget being left, so no step is
/// launched behind it.
#[test]
fn dspark_acceptance_shortens_rows_and_finish_discards_decode_ahead() {
    for (budget, want) in [
        (11_usize, &[8, 1, 3][..]),
        (12, &[8, 1, 3, 8]),
        (13, &[8, 1, 3, 8]),
    ] {
        let (mut engine, log, steps) =
            running_dspark_boundary_engine(&format!("dspark-accept-{budget}"), None);
        let id = engine
            .submit_polling(Submission::text(&[7], budget, true))
            .expect("submit");
        let tokens = await_completion(&engine, id, Duration::from_secs(5));
        let settled = await_retire_balance(&log, Duration::from_secs(5));
        engine.shutdown();
        assert!(settled, "finished spec request left work in flight");
        assert_eq!(
            tokens.unwrap(),
            (100..100 + i64::try_from(budget).unwrap()).collect::<Vec<_>>(),
            "accepted tokens must stay ordered and respect the terminal budget"
        );
        let calls = calls_of(&log);
        assert_dspark_launches_retired(&calls);
        assert_eq!(
            un_retired_depths(&calls).into_iter().max(),
            Some(2),
            "spec decode never pipelined: {calls:?}"
        );
        let widths: Vec<_> = steps
            .lock()
            .expect("step log poisoned")
            .iter()
            .filter(|step| matches!(step.plan, SpecStepPlan::Verify { k: DSPARK_K }))
            .flat_map(|step| step.rows.iter().zip(&step.widths))
            .filter_map(|(&row, &width)| (row == id.0).then_some(width))
            .collect();
        assert_eq!(
            widths, want,
            "budget {budget}: only a window that may leave the request running is \
             followed by a decode-ahead"
        );
    }
}

/// A spec adapter's context steps on the executor's path: each launches
/// behind the step in flight and retires after it. It reports
/// [`ContextStepMode::Async`], as the executor does. With
/// `synchronous_verify`, its verify steps run synchronously, as an engine
/// that overlaps its context steps only runs them.
struct AsyncContextExecutor {
    boundary: DsparkBoundaryExecutor,
    synchronous_verify: bool,
}

impl ExecutorTrait for AsyncContextExecutor {
    fn initialize(&mut self, rt: &mut dyn RuntimeBridge) {
        self.boundary.initialize(rt);
    }

    fn execute(&mut self, rt: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        self.boundary.execute(rt, batch)
    }

    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
        prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        let verify = matches!(batch.spec_plan, SpecStepPlan::Verify { .. });
        let launched = self
            .boundary
            .launch(rt, batch, prev)?
            .with_inputs_released();
        Ok(if verify && self.synchronous_verify {
            launched.mark_synchronous()
        } else {
            launched
        })
    }

    fn retire(&mut self, rt: &mut dyn RuntimeBridge, launched: LaunchedBatch) -> RetireResult {
        self.boundary.retire(rt, launched)
    }

    fn launches_prefill_async(&self, batch: &ReadyBatch) -> bool {
        matches!(batch.spec_plan, SpecStepPlan::Context)
    }

    fn warmup_graph_capture(&mut self, rt: &mut dyn RuntimeBridge) {
        self.boundary.warmup_graph_capture(rt);
    }

    fn shutdown(&mut self) {
        self.boundary.shutdown();
    }

    fn graph_captured_count(&self) -> usize {
        0
    }

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            step_overlap: StepOverlap::Spec {
                context_steps: ContextStepMode::Async,
                mixed_batches: false,
                grammar_mask_gate: false,
            },
            sampler: self.boundary.facts().sampler,
            ..engine_core::ExecutorFacts::default()
        }
    }
}

/// The `DSpark` engine over [`AsyncContextExecutor`], its first verify launch
/// held on `gate`. `tag` names the caller's spec artifacts.
fn running_async_context_engine(
    tag: &str,
    gate: &LaunchGate,
    policy: Option<DefaultSchedulingPolicy>,
    synchronous_verify: bool,
) -> (Engine, Arc<Mutex<Vec<Call>>>) {
    let mut config = overlap_config(4);
    config.spec.enabled = true;
    config.spec.k = DSPARK_K;
    config.spec.algorithm = SpecAlgorithm::Dflash;
    (config.spec.spec_mef_path, config.spec.spec_model_path) = dspark_spec_artifacts(tag);
    let mut model = engine_core::model_registry::params_for_id(DSPARK_MODEL).expect("registered");
    model.kv_cache_configs.push(
        engine_core::model_registry::spec_draft_kv_group(DSPARK_MODEL, SpecAlgorithm::Dflash)
            .expect("declared"),
    );
    let mut engine = engine_with(config, model, Box::new(FakeRuntimeBridge));
    let (recorder, log) = FakeOverlapExecutor::new();
    engine.initialize(
        Some(Box::new(AsyncContextExecutor {
            boundary: DsparkBoundaryExecutor {
                recorder,
                cursors: HashMap::new(),
                steps: Arc::default(),
                first_verify_gate: Some(Arc::clone(gate)),
                spec_overlap_capable: true,
            },
            synchronous_verify,
        })),
        policy,
    );
    engine.run();
    (engine, log)
}

/// With nothing queued, a verify step of the other rows still launches
/// behind a context step in flight, without its row: launch C, retire V,
/// launch V', retire C, then one verify step carries both rows. Both
/// requests get their tokens. The decoding request outlives the verify steps
/// the prompt waits behind before its context step.
#[test]
fn a_verify_step_launches_behind_a_context_step_the_queue_cannot_follow() {
    let gate = closed_gate();
    let _open = OpenOnDrop(Arc::clone(&gate));
    let (mut engine, log) =
        running_async_context_engine("verify-behind-context", &gate, None, false);
    let decoding = engine
        .submit_polling(Submission::text(&[7], 40, true))
        .expect("submit");
    let started = await_dspark_verify_launch(&log, decoding);
    let prompt = engine
        .submit_polling(Submission::text(&[8, 9], 4, true))
        .expect("submit");
    open_gate(&gate);
    let tokens = [decoding, prompt].map(|id| await_completion(&engine, id, Duration::from_secs(5)));
    let settled = await_retire_balance(&log, Duration::from_secs(5));
    engine.shutdown();
    assert!(started, "the verify step never launched");
    assert!(settled, "the loop left a batch un-retired");
    assert_eq!(
        tokens,
        [Some((100..140).collect()), Some((100..104).collect())]
    );
    let calls = calls_of(&log);
    assert_dspark_launches_retired(&calls);
    let context = calls
        .iter()
        .position(|call| call == &Call::LaunchEager(vec![prompt.0]))
        .expect("the prompt's context step launched");
    assert_eq!(
        calls[context..context + 5],
        [
            Call::LaunchEager(vec![prompt.0]),
            Call::Retire(vec![decoding.0]),
            Call::Launch(vec![decoding.0]),
            Call::Retire(vec![prompt.0]),
            Call::Launch(vec![decoding.0, prompt.0]),
        ],
        "{calls:?}"
    );
}

/// A verify step that ran synchronously has finished on the device, so it
/// commits before the next step is built: the context step behind it launches
/// only after its retire, rather than hold its tokens for that launch.
#[test]
fn a_synchronous_verify_step_commits_before_the_next_step_launches() {
    let gate = closed_gate();
    let _open = OpenOnDrop(Arc::clone(&gate));
    let (mut engine, log) =
        running_async_context_engine("context-behind-sync-verify", &gate, None, true);
    let decoding = engine
        .submit_polling(Submission::text(&[7], 13, true))
        .expect("submit");
    let started = await_dspark_verify_launch(&log, decoding);
    let prompt = engine
        .submit_polling(Submission::text(&[8, 9], 4, true))
        .expect("submit");
    open_gate(&gate);
    let tokens = [decoding, prompt].map(|id| await_completion(&engine, id, Duration::from_secs(5)));
    let settled = await_retire_balance(&log, Duration::from_secs(5));
    engine.shutdown();
    assert!(started, "the verify step never launched");
    assert!(settled, "the loop left a batch un-retired");
    assert_eq!(
        tokens,
        [Some((100..113).collect()), Some((100..104).collect())]
    );
    let calls = calls_of(&log);
    assert_dspark_launches_retired(&calls);
    let verify = calls
        .iter()
        .position(|call| call == &Call::Launch(vec![decoding.0]))
        .expect("the verify step launched");
    assert_eq!(
        calls[verify..verify + 3],
        [
            Call::Launch(vec![decoding.0]),
            Call::Retire(vec![decoding.0]),
            Call::LaunchEager(vec![prompt.0]),
        ],
        "{calls:?}"
    );
}

#[test]
fn dspark_cancellation_during_verify_retires_without_delivering_accepted_tokens() {
    let gate = closed_gate();
    let (mut engine, log, _) =
        running_dspark_boundary_engine("dspark-cancel", Some(Arc::clone(&gate)));
    let stream = engine
        .submit(Submission::text(&[7], 64, true))
        .expect("submit");
    let started = await_dspark_verify_launch(&log, stream.id());
    engine.cancel(stream.id());
    open_gate(&gate);
    let settled = await_retire_balance(&log, Duration::from_secs(5));
    engine.shutdown();
    assert!(started, "DSpark never entered its gated Verify launch");
    assert!(settled, "cancelled spec request left a launch un-retired");
    assert!(stream.is_done());
    assert_eq!(stream.error(), Some(&StreamError::Cancelled));
    assert_eq!(
        stream.drain_all(),
        [100],
        "cancelled Verify outputs must not reach the client"
    );
    let calls = calls_of(&log);
    assert_dspark_launches_retired(&calls);
    let launches = calls
        .iter()
        .filter(|call| matches!(call, Call::Launch(_)))
        .count();
    assert!(
        (1..=2).contains(&launches),
        "cancel allowed more than one extra Verify launch: {calls:?}"
    );
}

#[test]
fn dspark_prefill_arrival_drains_verify_before_host_context_work() {
    let gate = closed_gate();
    let (mut engine, log, _) =
        running_dspark_boundary_engine("dspark-prefill", Some(Arc::clone(&gate)));
    let first = engine
        .submit_polling(Submission::text(&[7], 13, true))
        .expect("submit first");
    let started = await_dspark_verify_launch(&log, first);
    let second = engine
        .submit_polling(Submission::text(&[8, 9], 12, true))
        .expect("submit second");
    open_gate(&gate);
    let first_tokens = await_completion(&engine, first, Duration::from_secs(5));
    let second_tokens = await_completion(&engine, second, Duration::from_secs(5));
    let settled = await_retire_balance(&log, Duration::from_secs(5));
    engine.shutdown();
    assert!(
        started,
        "DSpark never entered Verify before the prefill arrival"
    );
    assert!(settled, "context boundary left spec work in flight");
    assert_eq!(first_tokens.unwrap(), (100..113).collect::<Vec<_>>());
    assert_eq!(second_tokens.unwrap(), (100..112).collect::<Vec<_>>());
    let calls = calls_of(&log);
    assert_dspark_launches_retired(&calls);
    let depths = un_retired_depths(&calls);
    let new_prefill = calls
        .iter()
        .position(|call| matches!(call, Call::LaunchEager(rows) if rows.contains(&second.0)))
        .expect("new request prefills");
    assert_eq!(
        depths[new_prefill - 1],
        0,
        "prefill wrote host inputs while Verify was in flight: {calls:?}"
    );
    assert!(
        matches!(&calls[new_prefill - 1], Call::Retire(rows) if rows.contains(&first.0)),
        "the pending Verify must drain before the new prefill: {calls:?}"
    );
    let prefill_retire = calls
        .iter()
        .position(|call| matches!(call, Call::Retire(rows) if rows.contains(&second.0)))
        .unwrap();
    let second_verify = calls
        .iter()
        .position(|call| matches!(call, Call::Launch(rows) if rows.contains(&second.0)))
        .expect("prefill seeds Verify drafts");
    assert!(
        prefill_retire < second_verify,
        "the request verified before its prefill retired: {calls:?}"
    );
}

/// What the executor reports for a spec adapter that launches context steps
/// but no verify step, as an uncaptured shared-path adapter does: on an
/// export engine the chain runs, and each context step launches with every
/// kernel submitted; on any other role the chain is off. Holds the first step
/// until the test opens the gate, so the steps behind it are queued.
struct ContextOnlyExecutor {
    recorder: FakeOverlapExecutor,
    export: bool,
    gate: Option<LaunchGate>,
}

impl ContextOnlyExecutor {
    fn result_for(&mut self, batch: ReadyBatch) -> ExecutionResult {
        if let Some(gate) = self.gate.take() {
            wait_gate(&gate);
        }
        let drafts = batch
            .sequences
            .iter()
            .map(|_| (0..i64::try_from(DSPARK_K).unwrap()).collect())
            .collect();
        ExecutionResult {
            request_errors: Vec::new(),
            spec_next_draft_tokens: Some(drafts),
            ..self.recorder.result_for(batch)
        }
    }
}

impl ExecutorTrait for ContextOnlyExecutor {
    fn initialize(&mut self, rt: &mut dyn RuntimeBridge) {
        self.recorder.initialize(rt);
    }

    fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        self.recorder.record(Call::Execute(row_ids(&batch)));
        self.result_for(batch)
    }

    fn launch(
        &mut self,
        _: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
        _: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        assert!(
            self.export && batch.spec_plan == SpecStepPlan::Context,
            "only an export engine launches, and only context steps"
        );
        self.recorder.record(Call::Launch(row_ids(&batch)));
        let launched = batch.clone();
        let result = self.result_for(batch);
        Ok(LaunchedBatch::new(launched)
            .__retire_result(result)
            .with_inputs_released())
    }

    fn retire(&mut self, rt: &mut dyn RuntimeBridge, launched: LaunchedBatch) -> RetireResult {
        self.recorder.retire(rt, launched)
    }

    fn launches_prefill_async(&self, batch: &ReadyBatch) -> bool {
        self.export && batch.spec_plan == SpecStepPlan::Context
    }

    fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}

    fn shutdown(&mut self) {}

    fn graph_captured_count(&self) -> usize {
        0
    }

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            step_overlap: if self.export {
                StepOverlap::Spec {
                    context_steps: ContextStepMode::Sync,
                    mixed_batches: false,
                    grammar_mask_gate: false,
                }
            } else {
                StepOverlap::Plain {
                    grammar_mask_gate: false,
                }
            },
            sampler: self.recorder.facts().sampler,
            ..engine_core::ExecutorFacts::default()
        }
    }
}

/// Five one-token requests on a spec engine whose adapter launches context
/// steps only, the prefill-only load an export engine serves. The first step
/// holds until the rest are queued. Returns the call log and each request's
/// tokens. `tag` names the test's artifact directory: tests run in parallel
/// in one process, and two writing one directory race on its MEF.
fn prefill_only_spec_load(
    tag: &str,
    export: bool,
    policy: Option<DefaultSchedulingPolicy>,
) -> (Vec<Call>, Vec<Vec<i64>>) {
    let (spec_mef_path, spec_model_path) = dspark_spec_artifacts(&format!("context-only-{tag}"));
    let mut config = overlap_config(2);
    config.spec.enabled = true;
    config.spec.k = DSPARK_K;
    config.spec.algorithm = SpecAlgorithm::Dspark;
    config.spec.spec_model_path = spec_model_path;
    config.spec.spec_mef_path = spec_mef_path;
    let mut model = engine_core::model_registry::params_for_id(DSPARK_MODEL).expect("registered");
    model.kv_cache_configs.push(
        engine_core::model_registry::spec_draft_kv_group(DSPARK_MODEL, SpecAlgorithm::Dspark)
            .expect("declared"),
    );
    let mut engine = engine_with(config, model, Box::new(FakeRuntimeBridge));
    let (mut recorder, log) = FakeOverlapExecutor::new();
    recorder.position_tokens = true;
    let gate = closed_gate();
    let _open = OpenOnDrop(Arc::clone(&gate));
    engine.initialize(
        Some(Box::new(ContextOnlyExecutor {
            recorder,
            export,
            gate: Some(Arc::clone(&gate)),
        })),
        policy,
    );
    engine.run();
    let first = engine
        .submit(Submission::text(&[7], 1, true))
        .expect("submit");
    let deadline = Instant::now() + Duration::from_secs(5);
    while calls_of(&log).is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    let mut streams = vec![first];
    for prompt in 8..12 {
        streams.push(
            engine
                .submit(Submission::text(&[prompt], 1, true))
                .expect("submit"),
        );
    }
    open_gate(&gate);
    for stream in &streams {
        await_done(stream, Duration::from_secs(5));
    }
    let settled = !export || await_retire_balance(&log, Duration::from_secs(5));
    engine.shutdown();
    assert!(settled, "the loop left a step un-retired");
    let tokens = streams
        .iter()
        .map(|stream| {
            assert!(stream.error().is_none());
            stream.drain_all()
        })
        .collect();
    (calls_of(&log), tokens)
}

/// On an export engine each context step launches behind the one in flight
/// and retires behind the next launch, with no drain between them, while the
/// queue fills a step: here a one-token prefill budget, so each launch seats
/// one prompt.
#[test]
fn an_export_engine_launches_context_steps_behind_each_other() {
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 1,
        ..DefaultSchedulingConfig::default()
    });
    let (calls, tokens) = prefill_only_spec_load("export-filled", true, Some(policy));
    assert_eq!(tokens, vec![vec![1001]; 5]);
    let mut expected = vec![Call::Launch(vec![1])];
    for id in 2..=5 {
        expected.extend([Call::Launch(vec![id]), Call::Retire(vec![id - 1])]);
    }
    expected.push(Call::Retire(vec![5]));
    assert_eq!(calls, expected);
}

/// On any other role the same adapter keeps the loop synchronous: every
/// context step runs the plain step, nothing launches.
#[test]
fn a_non_export_engine_runs_context_steps_synchronously() {
    let (calls, tokens) = prefill_only_spec_load("colocated", false, None);
    assert_eq!(tokens, vec![vec![1001]; 5]);
    assert_eq!(
        calls,
        [
            Call::Execute(vec![1]),
            Call::Execute(vec![2, 3]),
            Call::Execute(vec![4, 5]),
        ],
    );
}

// Prefix-cache reset

const RESET_PAGE: usize = 16;
const RESET_PROMPT_PAGES: usize = 3;

fn reset_prompt() -> Vec<i64> {
    (1..=i64::try_from(RESET_PROMPT_PAGES * RESET_PAGE).unwrap()).collect()
}

/// A prompt that shares no page with [`reset_prompt`].
fn other_reset_prompt() -> Vec<i64> {
    reset_prompt().iter().map(|t| t + 1000).collect()
}

/// One full-attention KV group, so committed prompt pages enter the prefix
/// cache.
fn reset_model() -> ModelParams {
    ModelParams {
        kv_cache_configs: smallvec::smallvec![engine_core::KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 8,
            ..Default::default()
        }],
        page_size: RESET_PAGE,
        ..ModelParams::default()
    }
}

/// One seat, so a request's last decode step is followed by an overrun
/// launch.
fn reset_config(overlap: bool) -> Config {
    Config {
        enable_prefix_caching: true,
        overlap_enabled: overlap,
        ..overlap_config(1)
    }
}

fn submit_reset_prompt(
    engine: &Engine,
    max_new: usize,
) -> (RequestId, Arc<engine_core::RequestTracker>) {
    let tracker = Arc::new(engine_core::RequestTracker::new());
    let id = engine
        .submit_polling(Submission {
            tracker: Some(Arc::clone(&tracker)),
            ..Submission::text(&reset_prompt(), max_new, true)
        })
        .expect("submit");
    (id, tracker)
}

/// Run the reset prompt to completion; returns the prompt tokens its
/// admission found cached.
fn run_reset_prompt(engine: &Engine, max_new: usize) -> usize {
    let (id, tracker) = submit_reset_prompt(engine, max_new);
    let tokens = await_completion(engine, id, Duration::from_secs(5)).expect("completes");
    assert_eq!(tokens.len(), max_new);
    tracker.cached_prompt_tokens().expect("admitted")
}

/// Wait until the loop has recorded `launches` launches.
fn await_launches(log: &Arc<Mutex<Vec<Call>>>, launches: usize) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while calls_of(log)
        .iter()
        .filter(|c| matches!(c, Call::Launch(_)))
        .count()
        < launches
    {
        assert!(Instant::now() < deadline, "launch {launches} never came");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Wait until the loop has entered its `retires`th retire, which a gated
/// executor records before it blocks.
fn await_retires(log: &Arc<Mutex<Vec<Call>>>, retires: usize) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while calls_of(log)
        .iter()
        .filter(|c| matches!(c, Call::Retire(_)))
        .count()
        < retires
    {
        assert!(Instant::now() < deadline, "retire {retires} never came");
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn await_reset(reply: tokio::sync::oneshot::Receiver<usize>) -> usize {
    await_reset_within(reply, Duration::from_secs(5))
}

fn await_reset_within(mut reply: tokio::sync::oneshot::Receiver<usize>, within: Duration) -> usize {
    let deadline = Instant::now() + within;
    loop {
        match reply.try_recv() {
            Ok(dropped) => return dropped,
            Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {
                panic!("the loop dropped the reset")
            }
            Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {
                assert!(Instant::now() < deadline, "the reset was never answered");
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }
}

/// A request whose last token commits while its overrun step is in flight
/// leases its pages until that step retires. A reset that arrives in that
/// window waits for the retire, so it drops the finished prompt and the same
/// prompt then hits nothing.
#[test]
fn a_prefix_cache_reset_waits_for_the_overrun_step_of_a_finished_request() {
    let gate = closed_gate();
    // The prefill and the last decode retire; the overrun decode's retire
    // parks.
    let (mut engine, _) = running_retire_gated_engine(reset_config(true), reset_model(), &gate, 2);
    let (id, tracker) = submit_reset_prompt(&engine, 2);
    assert!(await_completion(&engine, id, Duration::from_secs(5)).is_some());
    let mut reply = EngineHandle::reset_prefix_cache(&engine).expect("a prefix cache");
    std::thread::sleep(Duration::from_millis(20));
    assert!(
        matches!(
            reply.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Empty)
        ),
        "the reset did not wait for the overrun step"
    );
    open_gate(&gate);

    let dropped = await_reset(reply);
    assert_eq!(tracker.cached_prompt_tokens(), Some(0));
    let cached = run_reset_prompt(&engine, 1);
    engine.shutdown();

    assert!(
        dropped >= RESET_PROMPT_PAGES - 1 && cached == 0,
        "{dropped} pages dropped, then the same prompt hit {cached} cached tokens"
    );
}

/// With no finished request on a lease a reset has nothing to wait for, so it
/// answers while a synchronous prefill still runs.
#[test]
fn a_prefix_cache_reset_answers_during_a_synchronous_prefill() {
    let gate = closed_gate();
    open_gate(&gate);
    let (mut engine, log) = running_gated_engine(
        reset_config(true),
        reset_model(),
        Some(Arc::clone(&gate)),
        0,
    );
    let _open = OpenOnDrop(Arc::clone(&gate));
    assert_eq!(run_reset_prompt(&engine, 1), 0);
    let launched = calls_of(&log)
        .iter()
        .filter(|c| matches!(c, Call::Launch(_)))
        .count();
    close_gate(&gate);
    let prefilling = engine
        .submit_polling(Submission::text(&other_reset_prompt(), 1, true))
        .expect("submit");
    await_launches(&log, launched + 1);

    let dropped = await_reset_within(
        EngineHandle::reset_prefix_cache(&engine).expect("a prefix cache"),
        Duration::from_secs(1),
    );
    open_gate(&gate);
    assert!(await_completion(&engine, prefilling, Duration::from_secs(5)).is_some());
    engine.shutdown();

    assert!(dropped >= RESET_PROMPT_PAGES - 1, "{dropped} pages dropped");
}

/// Without overlap scheduling the loop serves the reset at the top of its
/// iteration.
#[test]
fn the_plain_loop_answers_a_prefix_cache_reset() {
    let (mut engine, _log) = running_gated_engine(reset_config(false), reset_model(), None, 0);
    assert_eq!(run_reset_prompt(&engine, 2), 0);
    assert!(run_reset_prompt(&engine, 1) > 0, "the prompt is cached");

    let dropped = await_reset(EngineHandle::reset_prefix_cache(&engine).expect("a prefix cache"));
    let cached = run_reset_prompt(&engine, 1);
    engine.shutdown();

    assert!(dropped > 0);
    assert_eq!(cached, 0, "the reset left the prompt cached");
}

/// With prefix caching off the pool keeps no cache, so the engine has none to
/// reset.
#[test]
fn an_engine_without_prefix_caching_has_none_to_reset() {
    let config = Config {
        enable_prefix_caching: false,
        ..reset_config(false)
    };
    // A boot plans the pool from the served flag; the scheduler-test pool
    // keeps a prefix cache whatever the config says.
    let pool = engine_kv::pool::testing::TestSpec::new()
        .page_size(u32::try_from(RESET_PAGE).expect("page size"))
        .max_seq_len(u32::try_from(config.max_seq_len).expect("context bound"))
        .max_batch(u32::try_from(config.max_batch_size).expect("seat cap"))
        .full("kv0", 1)
        .prefix_caching(false);
    let kv = engine_kv::UnifiedKvCache::for_test(pool.spec(), pool.pool_bytes(64));
    let engine = Engine::with_components(
        config,
        reset_model(),
        Box::new(FakeRuntimeBridge),
        Arc::new(kv),
    );

    assert!(EngineHandle::reset_prefix_cache(&engine).is_none());
}

/// A reset still queued when the loop exits is closed, not left to wait.
#[test]
fn a_prefix_cache_reset_queued_at_shutdown_does_not_hang() {
    let gate = closed_gate();
    let (mut engine, log) =
        running_retire_gated_engine(reset_config(true), reset_model(), &gate, 2);
    let (id, _) = submit_reset_prompt(&engine, 2);
    assert!(await_completion(&engine, id, Duration::from_secs(5)).is_some());
    // Queued only once the loop is parked in the overrun step's retire, the
    // third: a reset sent earlier can reach the top of the loop first, which
    // drains that step itself and answers the reset when the gate opens.
    await_retires(&log, 3);
    let mut reply = EngineHandle::reset_prefix_cache(&engine).expect("a prefix cache");
    // Shutdown from another thread, releasing the gate only once the loop has
    // provably been signalled to stop (running=false), so it exits with the
    // reset still queued. The wait is bounded so a broken shutdown cannot
    // wedge the test at the gate.
    let loop_running = engine.loop_running_for_test();
    let shutting_down = std::thread::spawn(move || engine.shutdown());
    let deadline = Instant::now() + Duration::from_secs(5);
    while loop_running.load(std::sync::atomic::Ordering::Acquire) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    let shutdown_observed = !loop_running.load(std::sync::atomic::Ordering::Acquire);
    open_gate(&gate);
    shutting_down.join().expect("the shutdown thread");
    assert!(
        shutdown_observed,
        "shutdown never signalled the loop before the gate opened"
    );

    assert!(
        matches!(
            reply.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Closed)
        ),
        "the reset outlived the loop unanswered"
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

const MIXED_K: usize = 2;

/// Spec executor for mixed verify: each row commits one token and flows back K drafts.
/// Its first decode verify launch blocks on `first_verify_gate`, and the first mixed launch after
/// it on `next_mixed_gate`.
struct MixedVerifyExecutor {
    recorder: FakeOverlapExecutor,
    first_verify_gate: Option<LaunchGate>,
    next_mixed_gate: Option<LaunchGate>,
    launches: LaunchLog,
    observed_launches: Option<Arc<Mutex<Vec<SpecContinuationLaunch>>>>,
    mixed_feed: bool,
    /// Reports what the pipeline artifact's executor does: every step,
    /// prompt and context steps included, launches on its chain, fed from
    /// the step in flight, and it takes a prompt's next chunk behind its
    /// chunk in flight.
    artifact: bool,
}

/// Each launch's row ids with the row ids of the `prev` it was handed.
type LaunchLog = Arc<Mutex<Vec<(Vec<u64>, Option<Vec<u64>>)>>>;

/// A decode-only step waits for `decoders` decoding requests, so the first decode verify holds
/// them all however the submits interleave with the loop. With `leave_one_out`, the last decode
/// row stays out of a step that admits a prompt: the default policy carries every selectable
/// decode row, so a mixed step would never leave one behind.
fn gathered_decode_policy(decoders: usize, leave_one_out: bool) -> DefaultSchedulingPolicy {
    let mut policy = DefaultSchedulingPolicy::new(in_flight_scheduling_config());
    policy.edit = Some(Box::new(
        move |state: &SchedulingState, decision: Option<SchedulingDecision>| {
            let mut decision = decision?;
            if decision.prefill_requests.is_empty() {
                // Counts held-out rows too, so a row a mixed step left out is
                // not held back once every request decodes.
                if state.total_active_decode_count < decoders {
                    return None;
                }
            } else if leave_one_out && decision.decode_requests.len() > 1 {
                decision.decode_requests.pop();
            }
            Some(decision)
        },
    ));
    policy
}

#[derive(Clone, Debug)]
struct SpecContinuationLaunch {
    rows: Vec<u64>,
    splits: Vec<usize>,
    plan: SpecStepPlan,
    draft_widths: Vec<usize>,
    masked_rows: Vec<bool>,
    previous: Option<(Vec<u64>, Vec<usize>)>,
}

impl MixedVerifyExecutor {
    fn result_for(batch: ReadyBatch) -> ExecutionResult {
        let rows = batch.batch_size();
        ExecutionResult {
            sampled_tokens: (0..rows)
                .map(|_| SmallVec::from_elem(SampledToken::new(0), 1))
                .collect(),
            request_errors: Vec::new(),
            spec_next_draft_tokens: Some(
                (0..rows).map(|_| SmallVec::from_elem(0, MIXED_K)).collect(),
            ),
            spec_next_draft_scores: None,
            spec_verify_lengths: None,
            step_timing: None,
            batch,
        }
    }
}

impl ExecutorTrait for MixedVerifyExecutor {
    fn initialize(&mut self, rt: &mut dyn RuntimeBridge) {
        self.recorder.initialize(rt);
    }

    fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        self.recorder.record(Call::Execute(row_ids(&batch)));
        Self::result_for(batch)
    }

    fn launch(
        &mut self,
        _: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
        prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        let verify = matches!(batch.spec_plan, SpecStepPlan::Verify { .. })
            && batch.spec_draft_tokens.is_some();
        self.launches
            .lock()
            .expect("launch log poisoned")
            .push((row_ids(&batch), prev.map(|p| row_ids(&p.batch))));
        if let Some(observed) = &self.observed_launches {
            observed.lock().unwrap().push(SpecContinuationLaunch {
                rows: row_ids(&batch),
                splits: batch.data_parallel_splits.to_vec(),
                plan: batch.spec_plan,
                draft_widths: batch
                    .spec_draft_tokens
                    .as_ref()
                    .map_or_else(Vec::new, |rows| rows.iter().map(SmallVec::len).collect()),
                masked_rows: batch
                    .sequences
                    .iter()
                    .map(|s| s.token_mask.is_some())
                    .collect(),
                previous: prev.map(|p| (row_ids(&p.batch), p.batch.data_parallel_splits.to_vec())),
            });
        }
        self.recorder.record(if batch.is_mixed() {
            Call::LaunchMixed(row_ids(&batch), verify)
        } else if verify {
            Call::Launch(row_ids(&batch))
        } else {
            Call::LaunchEager(row_ids(&batch))
        });
        if verify
            && batch.is_decode()
            && let Some(gate) = self.first_verify_gate.take()
        {
            wait_gate(&gate);
        }
        if batch.is_mixed()
            && self.first_verify_gate.is_none()
            && let Some(gate) = self.next_mixed_gate.take()
        {
            wait_gate(&gate);
        }
        let launched = batch.clone();
        let result = Self::result_for(batch);
        Ok(LaunchedBatch::new(launched).__retire_result(result))
    }

    fn retire(&mut self, rt: &mut dyn RuntimeBridge, launched: LaunchedBatch) -> RetireResult {
        self.recorder.retire(rt, launched)
    }

    fn launches_prefill_async(&self, _: &ReadyBatch) -> bool {
        self.artifact
    }

    fn warmup_graph_capture(&mut self, rt: &mut dyn RuntimeBridge) {
        self.recorder.warmup_graph_capture(rt);
    }

    fn shutdown(&mut self) {
        self.recorder.shutdown();
    }

    fn graph_captured_count(&self) -> usize {
        0
    }

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            step_overlap: StepOverlap::Spec {
                context_steps: if self.artifact {
                    ContextStepMode::FeedsVerifyMixed
                } else {
                    ContextStepMode::Sync
                },
                mixed_batches: self.mixed_feed || self.artifact,
                grammar_mask_gate: false,
            },
            takes_prompt_continuations: self.artifact,
            sampler: self.recorder.facts().sampler,
            ..engine_core::ExecutorFacts::default()
        }
    }
}

fn in_flight_scheduling_config() -> DefaultSchedulingConfig {
    DefaultSchedulingConfig {
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    }
}

/// An overlap scheduling engine on an entry that declares mixed verify, with the flag on, at
/// `max_batch_size`, scheduling through `policy`. The first decode verify launch blocks on
/// `gate`, and the first mixed launch after it on `mixed_gate`. Also returns each launch's rows
/// and `prev` rows.
fn running_mixed_verify_overlap_engine(
    gate: LaunchGate,
    mixed_gate: Option<LaunchGate>,
    max_batch_size: usize,
    policy: DefaultSchedulingPolicy,
    mixed_feed: bool,
) -> (Engine, Arc<Mutex<Vec<Call>>>, LaunchLog) {
    let mut config = overlap_config(max_batch_size);
    config.spec.enabled = true;
    config.spec.k = MIXED_K;
    config.spec.spec_model_path = "draft".into();
    config.spec.spec_mef_path = "spec.mef".into();
    config.enable_spec_decode_mixed_batches = true;
    let model = ModelParams {
        mtp_drafter: engine_core::model_registry::MtpDrafter::Generic,
        spec_mixed_verify: &[SpecAlgorithm::Mtp],
        ..engine_core::test_models::windowed_full_hybrid()
    };
    let mut engine = engine_with(config, model, Box::new(FakeRuntimeBridge));
    let (recorder, log) = FakeOverlapExecutor::new();
    let launches = Arc::new(Mutex::new(Vec::new()));
    engine.initialize(
        Some(Box::new(MixedVerifyExecutor {
            recorder,
            first_verify_gate: Some(gate),
            next_mixed_gate: mixed_gate,
            launches: Arc::clone(&launches),
            observed_launches: None,
            mixed_feed,
            artifact: false,
        })),
        Some(policy),
    );
    engine.run();
    (engine, log, launches)
}

/// The device feed cannot build a mixed verify step, so under overlap scheduling it launches
/// only after a drain, while decode-only verify steps keep pipelining.
#[test]
fn a_mixed_verify_step_launches_only_after_a_drain() {
    let gate = closed_gate();
    let policy = DefaultSchedulingPolicy::new(in_flight_scheduling_config());
    let (mut engine, log, _) =
        running_mixed_verify_overlap_engine(Arc::clone(&gate), None, 4, policy, false);
    let first = engine
        .submit_polling(Submission::text(&[1], 24, true))
        .expect("submit first");
    // The fake parks inside request 1's first decode verify, so the prompts
    // arrive while that step is in flight; the gate, not timing, orders them.
    let parked = await_dspark_verify_launch(&log, first);
    let gated = calls_of(&log).len().checked_sub(1);
    let second = engine
        .submit_polling(Submission::text(&[2, 3, 4, 5], 8, true))
        .expect("submit second");
    let third = engine
        .submit_polling(Submission::text(&[6, 7, 8], 8, true))
        .expect("submit third");
    open_gate(&gate);
    assert!(parked, "request 1 never reached its first decode verify");
    for id in [first, second, third] {
        assert!(
            await_completion(&engine, id, Duration::from_secs(5)).is_some(),
            "{id:?} did not finish"
        );
    }
    assert!(await_retire_balance(&log, Duration::from_secs(5)));
    engine.shutdown();

    let calls = calls_of(&log);
    let gated = gated.expect("the gated launch was recorded");
    assert_eq!(
        calls[gated],
        Call::Launch(vec![first.0]),
        "the gated call is request 1's decode verify: {calls:?}"
    );
    let first_mixed = calls
        .iter()
        .position(|call| matches!(call, Call::LaunchMixed(..)))
        .expect("a mixed verify step ran");
    let Call::LaunchMixed(rows, verify) = &calls[first_mixed] else {
        unreachable!()
    };
    let mut rows = rows.clone();
    rows.sort_unstable();
    assert_eq!(rows, [first.0, second.0, third.0], "{calls:?}");
    assert!(verify, "the first mixed launch is a verify: {calls:?}");
    assert!(
        calls[gated + 1..first_mixed]
            .iter()
            .any(|call| matches!(call, Call::Retire(rows) if rows.contains(&first.0))),
        "request 1's verify must retire before the mixed launch: {calls:?}"
    );

    let depths = un_retired_depths(&calls);
    let before = |i: usize| if i == 0 { 0 } else { depths[i - 1] };
    let mut pipelined = 0;
    for (i, call) in calls.iter().enumerate() {
        match call {
            Call::LaunchMixed(rows, verify) => {
                assert!(
                    verify,
                    "mixed launch {i} of {rows:?} was not a verify: {calls:?}"
                );
                assert_eq!(
                    before(i),
                    0,
                    "mixed launch {i} of {rows:?} ran beside an un-retired step: {calls:?}"
                );
            }
            Call::Launch(_) if before(i) > 0 => pipelined += 1,
            Call::Execute(rows) => panic!("fell back to execute for {rows:?}: {calls:?}"),
            _ => {}
        }
    }
    assert!(pipelined >= 1, "decode verify never pipelined: {calls:?}");
}

/// The workload of [`a_mixed_verify_step_launches_only_after_a_drain`], run on an engine whose
/// executor reports `mixed_feed`, returning each request's committed tokens and the call log.
fn run_mixed_workload(mixed_feed: bool) -> (Vec<(u64, Vec<i64>)>, Vec<Call>) {
    let gate = closed_gate();
    let policy = DefaultSchedulingPolicy::new(in_flight_scheduling_config());
    let (mut engine, log, _) =
        running_mixed_verify_overlap_engine(Arc::clone(&gate), None, 4, policy, mixed_feed);
    let first = engine
        .submit_polling(Submission::text(&[1], 24, true))
        .expect("submit first");
    // The fake parks inside request 1's first decode verify, so the prompts
    // arrive while that step is in flight; the gate, not timing, orders them.
    let parked = await_dspark_verify_launch(&log, first);
    let second = engine
        .submit_polling(Submission::text(&[2, 3, 4, 5], 8, true))
        .expect("submit second");
    let third = engine
        .submit_polling(Submission::text(&[6, 7, 8], 8, true))
        .expect("submit third");
    open_gate(&gate);
    assert!(parked, "request 1 never reached its first decode verify");
    let mut streams = Vec::new();
    for id in [first, second, third] {
        let tokens = await_completion(&engine, id, Duration::from_secs(5))
            .unwrap_or_else(|| panic!("{id:?} did not finish"));
        streams.push((id.0, tokens));
    }
    assert!(await_retire_balance(&log, Duration::from_secs(5)));
    engine.shutdown();
    (streams, calls_of(&log))
}

/// On an executor that launches every step on its chain, as the pipeline
/// artifact's does, a workload mixing short and chunked prompts, mixed
/// steps, context steps and verify steps launches every step behind the one
/// in flight: the loop never drains to build or launch one. Every request is
/// queued before the loop starts, so the queue never runs dry before the
/// last step.
#[test]
fn an_artifact_executor_takes_only_pipelined_retires() {
    let mut config = overlap_config(4);
    config.spec.enabled = true;
    config.spec.k = MIXED_K;
    config.spec.spec_model_path = "draft".into();
    config.spec.spec_mef_path = "spec.mef".into();
    config.enable_spec_decode_mixed_batches = true;
    let model = ModelParams {
        mtp_drafter: engine_core::model_registry::MtpDrafter::Generic,
        spec_mixed_verify: &[SpecAlgorithm::Mtp],
        ..engine_core::test_models::windowed_full_hybrid()
    };
    let mut engine = engine_with(config, model, Box::new(FakeRuntimeBridge));
    let (recorder, log) = FakeOverlapExecutor::new();
    let launches: LaunchLog = Arc::default();
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 8,
        ..in_flight_scheduling_config()
    });
    engine.initialize(
        Some(Box::new(MixedVerifyExecutor {
            recorder,
            first_verify_gate: None,
            next_mixed_gate: None,
            launches: Arc::clone(&launches),
            observed_launches: None,
            mixed_feed: true,
            artifact: true,
        })),
        Some(policy),
    );
    let chunked: Vec<i64> = (1..=30).collect();
    let mut ids = Vec::new();
    for prompt in [&[1][..], &chunked[..], &[2, 3, 4], &chunked[..20], &[5]] {
        ids.push(
            engine
                .submit_polling(Submission::text(prompt, 12, true))
                .expect("submit"),
        );
    }
    engine.run();
    for id in &ids {
        assert!(
            await_completion(&engine, *id, Duration::from_secs(10)).is_some(),
            "{id:?} did not finish"
        );
    }
    assert!(await_retire_balance(&log, Duration::from_secs(5)));
    engine.shutdown();

    let calls = calls_of(&log);
    let launches = launches.lock().unwrap().clone();
    assert!(
        calls.iter().any(|c| matches!(c, Call::LaunchMixed(..))),
        "no mixed step ran: {calls:?}"
    );
    assert!(
        calls.iter().any(|c| matches!(c, Call::LaunchEager(..))),
        "no context step ran: {calls:?}"
    );
    assert!(
        calls.iter().any(|c| matches!(c, Call::Launch(..))),
        "no verify step ran: {calls:?}"
    );
    assert!(
        !calls.iter().any(|c| matches!(c, Call::Execute(_))),
        "a step ran synchronously: {calls:?}"
    );
    let unfed: Vec<usize> = launches
        .iter()
        .enumerate()
        .filter(|(_, (_, prev))| prev.is_none())
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        unfed,
        [0],
        "only the first step launches with nothing in flight: {launches:?}"
    );
}

/// How many mixed steps launched with an earlier launch still un-retired.
fn mixed_launches_beside_an_un_retired_step(calls: &[Call]) -> usize {
    let depths = un_retired_depths(calls);
    calls
        .iter()
        .enumerate()
        .filter(|(i, call)| matches!(call, Call::LaunchMixed(..)) && *i > 0 && depths[i - 1] > 0)
        .count()
}

/// `--overlap-mixed-batches` on: the mixed verify step launches behind the step in flight instead
/// of draining it, and every request commits exactly what it committed with the flag off.
#[test]
fn a_mixed_verify_step_pipelines_when_the_mixed_feed_is_armed() {
    let (off_streams, off_calls) = run_mixed_workload(false);
    let (on_streams, on_calls) = run_mixed_workload(true);

    // Both runs mix prompt rows into verify steps; only when differs.
    for (feed, calls) in [("off", &off_calls), ("on", &on_calls)] {
        assert!(
            calls
                .iter()
                .any(|call| matches!(call, Call::LaunchMixed(..))),
            "feed {feed}: no mixed step ran: {calls:?}"
        );
        assert!(
            !calls.iter().any(|call| matches!(call, Call::Execute(_))),
            "feed {feed}: fell back to a synchronous execute: {calls:?}"
        );
    }
    assert_eq!(
        mixed_launches_beside_an_un_retired_step(&off_calls),
        0,
        "the flag-off chain drains before every mixed step: {off_calls:?}"
    );
    assert!(
        mixed_launches_beside_an_un_retired_step(&on_calls) >= 1,
        "the armed chain launches a mixed step beside the step in flight: {on_calls:?}"
    );
    let depths = un_retired_depths(&on_calls);
    assert!(
        depths.iter().all(|depth| *depth <= 2),
        "the loop never admits a third batch: {on_calls:?}"
    );
    assert_eq!(depths.last().copied(), Some(0), "every step retires");
    assert_eq!(
        on_streams, off_streams,
        "the armed chain commits the same tokens per request"
    );
}

/// A cancellation mid-flight of a mixed step: the loop stops advancing that row, the mixed step and
/// the steps behind it still retire, and the other requests finish.
#[test]
fn a_cancelled_row_survives_a_mixed_step_in_flight() {
    let gate = closed_gate();
    let mixed_gate = closed_gate();
    let policy = DefaultSchedulingPolicy::new(in_flight_scheduling_config());
    let (mut engine, log, _) = running_mixed_verify_overlap_engine(
        Arc::clone(&gate),
        Some(Arc::clone(&mixed_gate)),
        4,
        policy,
        true,
    );
    let first = engine
        .submit_polling(Submission::text(&[1], 24, true))
        .expect("submit first");
    let parked = await_dspark_verify_launch(&log, first);
    let second = engine
        .submit_polling(Submission::text(&[2, 3, 4, 5], 8, true))
        .expect("submit second");
    // Release the decode verify and wait for the mixed step to park mid-flight,
    // so the cancel lands while it is on the device.
    open_gate(&gate);
    assert!(parked, "request 1 never reached its first decode verify");
    assert!(
        await_mixed_launch(&log, second),
        "no mixed step carrying the second request reached the device: {:?}",
        calls_of(&log)
    );
    engine.cancel(second);
    open_gate(&mixed_gate);
    assert!(
        await_completion(&engine, first, Duration::from_secs(5)).is_some(),
        "the uncancelled request did not finish"
    );
    assert!(await_retire_balance(&log, Duration::from_secs(5)));
    // A cancelled polling request publishes no terminal result.
    assert_eq!(
        engine.poll(second).expect("poll"),
        None,
        "the cancelled request published output"
    );
    engine.shutdown();
    let calls = calls_of(&log);
    assert_dspark_launches_retired(&calls);
}

// ---- Canonical-first grammar scheduling -----------------------------------
//
// A grammar row cannot redispatch before its canonical commit. A mixed
// predecessor may feed one plain-only continuation, then ordinary selection
// sees its whole committed cohort again.

/// Byte-level `tokenizer.json` spelling the vocabulary the grammar tests mask
/// over: `<pad>` at 0, `<eos>` at 1, then one byte token from 2 up. Written
/// into a fresh temp dir because the engine builds its grammar cache from the
/// weights directory's tokenizer.
fn byte_vocab_weights_dir(tag: &str) -> std::path::PathBuf {
    // Unique per call: parallel tests in one binary share the pid, and
    // rewriting one tokenizer.json under another engine's read races.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "mach-overlap-grammar-{tag}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let tokenizer = serde_json::json!({
        "model": {"type": "BPE", "vocab": {"<pad>": 0, "<eos>": 1, "a": 2, "b": 3, "c": 4}},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": true},
            {"id": 1, "content": "<eos>", "special": true},
        ],
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).expect("tokenizer");
    dir
}

/// The wire frame for a grammar forcing `tokens` in order — the same
/// `token_seq_spec` payload the engine-sched grammar fixtures use, spelled
/// inline because the driver's test deps do not include `formatspec-engine`.
fn seq_grammar(tokens: &[u32]) -> GrammarSpec {
    let elements: Vec<String> = tokens
        .iter()
        .map(|&token| format!(r#"{{"type":"token","token":{token}}}"#))
        .collect();
    GrammarSpec {
        grammar: format!(
            r#"{{"xgrammar":{{"schema_version":1,"tag":{{"type":"structural_tag","format":{{"type":"sequence","elements":[{}]}}}}}}}}"#,
            elements.join(",")
        ),
    }
}

/// A text request constrained by [`pad_grammar`]`(steps)`.
fn padded(tokens: &[i64], max_new_tokens: usize, steps: usize) -> Submission<'_> {
    Submission {
        tokens,
        tracker: None,
        kind: SubmitKind::Text(TextSubmit {
            max_new_tokens,
            ignore_eos: true,
            grammar: Some(pad_grammar(steps)),
            ..TextSubmit::default()
        }),
    }
}

/// A grammar the fake's always-`<pad>` samples satisfy: `<pad>` forced for
/// `steps` steps, so a request with a smaller budget never reaches the
/// accepting state where only EOS is allowed.
fn pad_grammar(steps: usize) -> GrammarSpec {
    seq_grammar(&vec![0_u32; steps])
}

/// A grammar-capable overlap engine: the config's weights dir carries the
/// fixture tokenizer, so the scheduler's grammar cache is real and a
/// [`GrammarSpec`] request compiles against it. Also returns each launch's
/// predecessor rows, in launch order (`None` when the launch was not
/// device-fed).
fn running_grammar_overlap_engine(
    max_batch_size: usize,
    gate: Option<LaunchGate>,
) -> (Engine, Arc<Mutex<Vec<Call>>>, LaunchPrevLog) {
    running_grammar_overlap_engine_on(max_batch_size, gate, false)
}

/// [`running_grammar_overlap_engine`] with the fake reporting that it takes
/// gated grammar masks, as the plain chain does.
fn running_late_grammar_overlap_engine(
    max_batch_size: usize,
) -> (Engine, Arc<Mutex<Vec<Call>>>, LaunchPrevLog) {
    running_grammar_overlap_engine_on(max_batch_size, None, true)
}

fn running_grammar_overlap_engine_on(
    max_batch_size: usize,
    gate: Option<LaunchGate>,
    late_masks: bool,
) -> (Engine, Arc<Mutex<Vec<Call>>>, LaunchPrevLog) {
    let mut config = overlap_config(max_batch_size);
    config.weights_path = byte_vocab_weights_dir("canonical")
        .to_string_lossy()
        .into_owned();
    // A non-empty, non-built-in name: the grammar vocabulary loader answers
    // by model name first and an empty name means "no vocabulary", weights
    // directory notwithstanding.
    let mut model = ModelParams {
        name: "test/overlap-grammar-canonical".into(),
        ..ModelParams::default()
    };
    model.eos_token_ids = vec![1].into();
    let mut engine = engine_with(config, model, Box::new(FakeRuntimeBridge));
    let (mut fake, log, prevs) = FakeOverlapExecutor::tracked_with_gate(gate);
    fake.late_masks = late_masks;
    engine.initialize(Some(Box::new(fake)), None);
    assert!(
        engine
            .scheduler_mut()
            .expect("initialized")
            .grammar_backend_loaded(),
        "the fixture engine must load its grammar backend"
    );
    engine.run();
    (engine, log, prevs)
}

/// With gated grammar masks on a plain engine, a grammar row joins the
/// step behind its own: the loop launches that step, retires and commits the
/// one before, publishes the row's mask, and only then samples it. A step
/// launched with nothing in flight samples right after its launch.
#[test]
fn a_plain_grammar_row_rides_every_step_with_late_masks() {
    let (mut engine, log, prevs) = running_late_grammar_overlap_engine(4);
    let grammar = engine.submit(padded(&[7], 6, 16)).expect("grammar submit");
    assert!(
        await_stream_done(&grammar, Duration::from_secs(10)),
        "the grammar request never completed: {:?}",
        grammar.error()
    );
    let settled = await_retire_balance(&log, Duration::from_secs(5));
    engine.shutdown();
    assert!(settled, "the loop left a step in flight");
    let tokens = grammar.drain_all();
    assert!(grammar.error().is_none(), "{:?}", grammar.error());
    assert_eq!(tokens, [0; 6]);

    let id = grammar.id().0;
    let calls = calls_of(&log);
    let late: Vec<usize> = calls
        .iter()
        .enumerate()
        .filter_map(|(i, call)| matches!(call, Call::SampleAfterMasks(..)).then_some(i))
        .collect();
    assert!(
        !late.is_empty(),
        "no step waited for gated masks: {calls:?}"
    );
    // The step behind another waits for that step's commit; one launched
    // with nothing in flight takes its mask right after launch.
    let mut alone = 0;
    for &i in &late {
        assert_eq!(
            calls[i],
            Call::SampleAfterMasks(vec![id], true),
            "{calls:?}"
        );
        if calls[i - 1] == Call::Launch(vec![id]) {
            alone += 1;
            continue;
        }
        assert_eq!(
            calls[i - 2..i],
            [Call::Launch(vec![id]), Call::Retire(vec![id])],
            "launch, commit the step before, then sample with its mask: {calls:?}",
        );
    }
    assert!(alone < late.len(), "no step rode behind its own: {calls:?}");
    let prevs = prevs.lock().expect("prev log poisoned").clone();
    assert!(
        prevs
            .iter()
            .any(|prev| prev.as_ref().is_some_and(|rows| rows.contains(&id))),
        "the grammar row never launched behind its own step: {calls:?}",
    );
}

/// A grammar engine whose fake samples from the masks each step carries
/// ([`FakeOverlapExecutor::mask_sampling`]), reporting `overlap`; `None`
/// runs the synchronous loop.
fn running_mask_sampling_engine(
    overlap: Option<StepOverlap>,
) -> (Engine, Arc<Mutex<Vec<Call>>>, LaunchPrevLog) {
    let mut config = overlap_config(4);
    config.overlap_enabled = overlap.is_some();
    config.weights_path = byte_vocab_weights_dir("mask-sampling")
        .to_string_lossy()
        .into_owned();
    let mut model = ModelParams {
        name: "test/overlap-grammar-mask-sampling".into(),
        ..ModelParams::default()
    };
    model.eos_token_ids = vec![1].into();
    let mut engine = engine_with(config, model, Box::new(FakeRuntimeBridge));
    let (mut fake, log, prevs) = FakeOverlapExecutor::tracked_with_gate(None);
    fake.overlap = Some(overlap.unwrap_or(StepOverlap::Off));
    fake.mask_sampling = true;
    engine.initialize(Some(Box::new(fake)), None);
    engine.run();
    (engine, log, prevs)
}

const FORCED_A: [i64; 8] = [2, 3, 4, 2, 3, 4, 2, 3];
const FORCED_B: [i64; 8] = [4, 4, 3, 3, 2, 2, 4, 3];

/// The streams, grammar ids, call log and launch predecessors of a run.
type MaskSamplingRun = ([Vec<i64>; 3], [u64; 2], Vec<Call>, Vec<Option<Vec<u64>>>);

/// Two grammar rows and a plain one, each committing 8 tokens: returns the
/// committed streams, the call log and each launch's predecessor rows.
fn run_mask_sampling_workload(overlap: Option<StepOverlap>) -> MaskSamplingRun {
    let (mut engine, log, prevs) = running_mask_sampling_engine(overlap);
    let forced = |tokens: &[i64]| {
        let tokens: Vec<u32> = tokens.iter().map(|&t| u32::try_from(t).unwrap()).collect();
        seq_grammar(&tokens)
    };
    let grammar = |prompt: &'static [i64], tokens: &[i64]| Submission {
        tokens: prompt,
        tracker: None,
        kind: SubmitKind::Text(TextSubmit {
            max_new_tokens: 8,
            ignore_eos: true,
            grammar: Some(forced(tokens)),
            ..TextSubmit::default()
        }),
    };
    let a = engine.submit(grammar(&[7], &FORCED_A)).expect("submit a");
    let b = engine
        .submit(grammar(&[8, 9], &FORCED_B))
        .expect("submit b");
    let plain = engine
        .submit(Submission::text(&[5], 8, true))
        .expect("submit plain");
    for stream in [&a, &b, &plain] {
        assert!(
            await_stream_done(stream, Duration::from_secs(10)),
            "{overlap:?}: a request never completed: {:?}",
            stream.error()
        );
        assert!(
            stream.error().is_none(),
            "{overlap:?}: {:?}",
            stream.error()
        );
    }
    let settled = overlap.is_none() || await_retire_balance(&log, Duration::from_secs(5));
    engine.shutdown();
    assert!(settled, "{overlap:?}: the loop left a step in flight");
    let ids = [a.id().0, b.id().0];
    let prevs = prevs.lock().expect("prev log poisoned").clone();
    (
        [a.drain_all(), b.drain_all(), plain.drain_all()],
        ids,
        calls_of(&log),
        prevs,
    )
}

/// Under gated masks on either chain, grammar rows commit exactly the
/// synchronous loop's tokens, and every grammar step after a row's first
/// launches behind the step in flight: its masks wait for that step's
/// commit instead of a drain.
#[test]
fn grammar_rows_commit_the_synchronous_tokens_with_every_step_pipelined() {
    let (sync_streams, ..) = run_mask_sampling_workload(None);
    assert_eq!(sync_streams[0], FORCED_A);
    assert_eq!(sync_streams[1], FORCED_B);
    assert_eq!(sync_streams[2], [0; 8]);
    for overlap in [
        StepOverlap::Plain {
            grammar_mask_gate: true,
        },
        StepOverlap::Spec {
            context_steps: ContextStepMode::FeedsVerifyMixed,
            mixed_batches: true,
            grammar_mask_gate: true,
        },
    ] {
        let (streams, ids, calls, prevs) = run_mask_sampling_workload(Some(overlap));
        assert_eq!(streams, sync_streams, "{overlap:?}: {calls:?}");
        let launches = launch_positions(&calls);
        assert_eq!(launches.len(), prevs.len(), "{overlap:?}: {calls:?}");
        for id in ids {
            let fed: Vec<bool> = launches
                .iter()
                .zip(&prevs)
                .filter(|((_, rows), _)| rows.contains(&id))
                .map(|(_, prev)| prev.is_some())
                .collect();
            assert!(fed.len() >= 8, "{overlap:?}: {id} launched {fed:?}");
            assert!(
                fed[1..].iter().all(|&f| f),
                "{overlap:?}: a grammar step of {id} drained before launching: {calls:?}"
            );
        }
        assert!(
            calls
                .iter()
                .any(|c| matches!(c, Call::SampleAfterMasks(_, true))),
            "{overlap:?}: no step took gated masks: {calls:?}"
        );
        assert!(
            !calls
                .iter()
                .any(|c| matches!(c, Call::SampleAfterMasks(_, false))),
            "{overlap:?}: a step sampled without its masks: {calls:?}"
        );
    }
}

/// Wait for a streaming request's terminal state, bounded.
fn await_stream_done(stream: &engine_core::AsyncTokenStream, within: Duration) -> bool {
    let deadline = Instant::now() + within;
    while !stream.is_done() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    stream.is_done()
}

/// Wait until the loop has recorded its first launch — a gated fake is then
/// provably parked inside it, so anything the test submits next is queued
/// behind a step that cannot return until the gate opens.
fn await_first_launch(log: &Arc<Mutex<Vec<Call>>>) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while calls_of(log).is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    !calls_of(log).is_empty()
}

/// `(call index, rows)` of every `Call::Launch`, in order.
fn launch_positions(calls: &[Call]) -> Vec<(usize, Vec<u64>)> {
    calls
        .iter()
        .enumerate()
        .filter_map(|(i, call)| match call {
            Call::Launch(rows) => Some((i, rows.clone())),
            _ => None,
        })
        .collect()
}

/// A grammar row never occurs in both sides of a device-fed dependency.
fn assert_no_grammar_row_redispatch(
    calls: &[Call],
    prevs: &[Option<Vec<u64>>],
    grammar_ids: &[u64],
) {
    let launches = launch_positions(calls);
    assert_eq!(
        launches.len(),
        prevs.len(),
        "the prev log must track every launch: {calls:?}"
    );
    for (prev_rows, (_, rows)) in prevs.iter().zip(&launches) {
        if let Some(prev_rows) = prev_rows {
            assert!(
                rows.iter()
                    .all(|r| !grammar_ids.contains(r) || !prev_rows.contains(r)),
                "grammar row redispatched from {prev_rows:?} into {rows:?}: {calls:?}"
            );
        }
    }
}

/// One grammar and one plain request. The plain request is submitted while the
/// loop is provably parked inside the grammar request's first launch, so the
/// timeline is deterministic: the grammar prefill commits (canonical drain),
/// the plain prefill runs, one pipelined grammar decode rides behind the
/// plain prefill, then a mixed decode feeds one plain-only continuation before
/// retiring whole. The following ordinary opportunity includes grammar again.
#[test]
fn plain_continuation_pipelines_before_mixed_retire_then_rejoins_grammar() {
    let gate = closed_gate();
    let (mut engine, log, prevs) = running_grammar_overlap_engine(4, Some(Arc::clone(&gate)));
    let grammar = engine.submit(padded(&[7], 6, 16)).expect("grammar submit");
    let started = await_first_launch(&log);
    assert!(
        started,
        "the grammar request never launched: error={:?} done={}",
        grammar.error(),
        grammar.is_done()
    );
    let plain = engine
        .submit(Submission::text(&[8], 20, true))
        .expect("plain submit");
    open_gate(&gate);
    assert!(
        await_stream_done(&grammar, Duration::from_secs(10)),
        "the grammar request never completed: {:?}",
        grammar.error()
    );
    assert!(
        await_stream_done(&plain, Duration::from_secs(10)),
        "the plain request never completed: {:?}",
        plain.error()
    );
    let settled = await_retire_balance(&log, Duration::from_secs(5));
    engine.shutdown();
    assert!(settled, "the mixed cohort left work in flight");

    // Exactly one append per committed step: full budgets, all-`<pad>` rows.
    let grammar_tokens = grammar.drain_all();
    let plain_tokens = plain.drain_all();
    assert!(grammar.error().is_none(), "{:?}", grammar.error());
    assert!(plain.error().is_none(), "{:?}", plain.error());
    assert_eq!(grammar_tokens.len(), 6, "{grammar_tokens:?}");
    assert_eq!(plain_tokens.len(), 20, "{plain_tokens:?}");
    assert!(grammar_tokens.iter().all(|&t| t == 0));
    assert!(plain_tokens.iter().all(|&t| t == 0));

    let calls = calls_of(&log);
    let prevs = prevs.lock().expect("prev log poisoned").clone();
    assert_no_grammar_row_redispatch(&calls, &prevs, &[grammar.id().0]);
    let launches = launch_positions(&calls);
    let mixed = |rows: &[u64]| rows.contains(&grammar.id().0) && rows.contains(&plain.id().0);
    let witness = launches
        .windows(3)
        .find(|steps| mixed(&steps[0].1) && steps[1].1 == [plain.id().0] && mixed(&steps[2].1))
        .expect("mixed -> plain continuation -> ordinary mixed selection");
    assert!(
        calls[witness[1].0 + 1..witness[2].0]
            .iter()
            .any(|call| { matches!(call, Call::Retire(rows) if mixed(rows)) }),
        "the whole mixed predecessor retires after the plain launch: {calls:?}"
    );
    assert!(
        prevs.iter().zip(&launches).any(|(prev, (_, rows))| {
            rows == &[plain.id().0] && prev.as_ref().is_some_and(|rows| mixed(rows))
        }),
        "the continuation must receive the whole mixed predecessor: {calls:?}"
    );
    for (index, (prev, (_, rows))) in prevs.iter().zip(&launches).enumerate() {
        if rows == &[plain.id().0] && prev.as_ref().is_some_and(|rows| mixed(rows)) {
            let later_grammar = launches[index + 1..]
                .iter()
                .any(|(_, rows)| rows.contains(&grammar.id().0));
            if later_grammar {
                assert!(
                    mixed(&launches[index + 1].1),
                    "ordinary selection must precede another exception: {calls:?}"
                );
            }
        }
    }
    let co_selected = launch_positions(&calls)
        .into_iter()
        .filter(|(_, rows)| rows.contains(&grammar.id().0) && rows.contains(&plain.id().0))
        .count();
    assert!(
        co_selected >= 1,
        "grammar and plain rows must be co-selected: {calls:?}"
    );
    // Plain-only pipelining resumes after the grammar request ends: some
    // plain-only successor is device-fed off a plain predecessor.
    let plain_tail_fed =
        prevs
            .iter()
            .zip(launch_positions(&calls))
            .any(|(prev_rows, (_, rows))| {
                rows.contains(&plain.id().0)
                    && !rows.contains(&grammar.id().0)
                    && prev_rows
                        .as_ref()
                        .is_some_and(|p| p.contains(&plain.id().0) && !p.contains(&grammar.id().0))
            });
    assert!(
        plain_tail_fed,
        "a plain-only successor must be device-fed again: {calls:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)] // keeps the launched DP dependency and its retirement together
fn spec_dp_plain_continuation_launches_with_an_empty_replica_and_rejoins_grammar() {
    let weights = byte_vocab_weights_dir("spec-dp-continuation");
    let (spec_mef, spec_model) = dspark_spec_artifacts("spec-dp-continuation");
    let mut config = overlap_config(4);
    config.max_seq_len = 4096;
    config.enable_prefix_caching = false;
    config.enable_graph_capture = false;
    config.weights_path = weights.to_string_lossy().into_owned();
    config.device_ordinals = (0..8).collect();
    config.ep_enabled = true;
    config.ep_init_mef_path = "ep-init.mef".into();
    config.spec.enabled = true;
    config.spec.algorithm = SpecAlgorithm::Dspark;
    config.spec.k = MIXED_K;
    config.spec.spec_model_path = spec_model;
    config.spec.spec_mef_path = spec_mef;
    let model_id = "modular/MiniMax-M3.1-preview-ep8-dp8";
    let mut model = engine_core::model_registry::params_for_id(model_id).unwrap();
    model.data_parallel = 2;
    model.eos_token_ids = smallvec::smallvec![1];
    model.kv_cache_configs.push(
        engine_core::model_registry::spec_draft_kv_group(model_id, SpecAlgorithm::Dspark).unwrap(),
    );
    assert_eq!(model.data_parallel_degree(), 2);
    // Three full KV leaves (sparse, indexer, DSpark draft) at page 128 make
    // one maximum-length request cost `3 * max_seq_len / 128` huge pages — 96
    // at this context — which the shared helper's 64-page pool cannot boot
    // (boot check B), so this test sizes its own pool.
    let kv = std::sync::Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &config, &model, 128,
    ));
    let mut engine =
        engine_driver::Engine::with_components(config, model, Box::new(FakeRuntimeBridge), kv);
    let observed = Arc::new(Mutex::new(Vec::new()));
    let (recorder, log) = FakeOverlapExecutor::new();
    let gate = closed_gate();
    engine.initialize(
        Some(Box::new(MixedVerifyExecutor {
            recorder,
            first_verify_gate: Some(Arc::clone(&gate)),
            next_mixed_gate: None,
            launches: Arc::default(),
            observed_launches: Some(Arc::clone(&observed)),
            mixed_feed: false,
            artifact: false,
        })),
        None,
    );
    assert!(engine.scheduler_mut().unwrap().grammar_backend_loaded());
    engine.run();
    let grammar = engine.submit(padded(&[7], 6, 16)).unwrap();
    let reached_verify = await_dspark_verify_launch(&log, grammar.id());
    let plain = engine.submit(Submission::text(&[8], 24, true)).unwrap();
    open_gate(&gate);
    assert!(
        reached_verify,
        "spec grammar never reached the gated Verify launch"
    );
    for stream in [&grammar, &plain] {
        assert!(
            await_stream_done(stream, Duration::from_secs(10)),
            "{:?}",
            stream.error()
        );
        assert!(stream.error().is_none(), "{:?}", stream.error());
    }
    assert!(await_retire_balance(&log, Duration::from_secs(5)));
    engine.shutdown();
    assert_eq!(grammar.drain_all(), vec![0; 6]);
    assert_eq!(plain.drain_all(), vec![0; 24]);
    let observed = observed.lock().unwrap().clone();
    let mixed = |rows: &[u64]| rows == [grammar.id().0, plain.id().0];
    let steps = observed
        .windows(3)
        .find(|steps| {
            mixed(&steps[0].rows) && steps[1].rows == [plain.id().0] && mixed(&steps[2].rows)
        })
        .expect("Verify mixed -> launched empty-replica plain -> ordinary mixed");
    for step in steps {
        assert_eq!(step.plan, SpecStepPlan::Verify { k: MIXED_K });
        assert_eq!(step.draft_widths, vec![MIXED_K; step.rows.len()]);
    }
    assert_eq!(steps[0].splits, [0, 1, 2]);
    assert_eq!(steps[0].masked_rows, [true, false]);
    assert_eq!(
        steps[1].splits,
        [0, 0, 1],
        "replica 0 is empty at Executor::launch"
    );
    assert_eq!(steps[1].masked_rows, [false]);
    assert_eq!(
        steps[1].previous,
        Some((steps[0].rows.clone(), vec![0, 1, 2])),
        "whole predecessor is available to device feedback"
    );
    assert_eq!(steps[2].splits, [0, 1, 2]);
    assert_eq!(steps[2].previous, Some((vec![plain.id().0], vec![0, 0, 1])));
    for step in &observed {
        if let Some((previous, _)) = &step.previous {
            assert!(!(step.rows.contains(&grammar.id().0) && previous.contains(&grammar.id().0)));
        }
    }
    let calls = calls_of(&log);
    assert_dspark_launches_retired(&calls);
    let launches = launch_positions(&calls);
    let witness = launches
        .windows(3)
        .find(|steps| mixed(&steps[0].1) && steps[1].1 == [plain.id().0] && mixed(&steps[2].1))
        .unwrap();
    assert!(
        calls[witness[1].0 + 1..witness[2].0]
            .iter()
            .any(|call| matches!(call, Call::Retire(rows) if mixed(rows)))
    );
}

/// All-grammar traffic without gated masks: no grammar row rides the step
/// behind its own, and every request completes.
#[test]
fn an_all_grammar_cohort_never_chains_without_late_masks() {
    let gate = closed_gate();
    let (mut engine, log, prevs) = running_grammar_overlap_engine(4, Some(Arc::clone(&gate)));
    let first = engine.submit(padded(&[7], 3, 8)).expect("first submit");
    let started = await_first_launch(&log);
    assert!(
        started,
        "the first grammar request never launched: error={:?} done={}",
        first.error(),
        first.is_done()
    );
    let second = engine.submit(padded(&[8], 3, 8)).expect("second submit");
    open_gate(&gate);
    for stream in [&first, &second] {
        assert!(
            await_stream_done(stream, Duration::from_secs(10)),
            "an all-grammar request never completed: {:?} / {:?}",
            first.error(),
            second.error()
        );
    }
    let settled = await_retire_balance(&log, Duration::from_secs(5));
    engine.shutdown();
    assert!(settled, "the all-grammar cohort left work in flight");
    assert!(first.error().is_none(), "{:?}", first.error());
    assert!(second.error().is_none(), "{:?}", second.error());

    let calls = calls_of(&log);
    let prevs = prevs.lock().expect("prev log poisoned").clone();
    assert_no_grammar_row_redispatch(&calls, &prevs, &[first.id().0, second.id().0]);
}

/// A cancel lands while the grammar request's step is provably in flight (the
/// fake is parked inside its launch). The in-flight step still retires and
/// commits once — that is where the cancel is drained — the request reaches an
/// observable cancelled terminal state before shutdown, and it is never
/// relaunched.
#[test]
fn a_cancelled_grammar_request_stops_at_its_own_retirement() {
    let gate = closed_gate();
    let (mut engine, log, _prevs) = running_grammar_overlap_engine(1, Some(Arc::clone(&gate)));
    let stream = engine.submit(padded(&[7], 64, 80)).expect("submit");
    let started = await_first_launch(&log);
    assert!(
        started,
        "the grammar request never launched: error={:?} done={}",
        stream.error(),
        stream.is_done()
    );
    engine.cancel(stream.id());
    open_gate(&gate);

    assert!(
        await_stream_done(&stream, Duration::from_secs(5)),
        "the cancelled request never ended: {:?}",
        stream.error()
    );
    assert_eq!(
        stream.error(),
        Some(&StreamError::Cancelled),
        "{:?}",
        stream.error()
    );
    let delivered = stream.drain_all();
    // The grammar branch drains queued cancellations before it commits, so
    // the cancelled row's in-flight output must not stream at all.
    assert!(
        delivered.is_empty(),
        "the cancelled in-flight step's output must not stream: {delivered:?}"
    );
    assert!(await_retire_balance(&log, Duration::from_secs(5)));
    engine.shutdown();

    let calls = calls_of(&log);
    let launches = calls
        .iter()
        .filter(|c| matches!(c, Call::Launch(_)))
        .count();
    assert!(
        launches <= 2,
        "cancel allowed more than one extra launch: {calls:?}"
    );
    assert!(
        matches!(calls.last(), Some(Call::Retire(_))),
        "the cancelled request relaunched after its retirement: {calls:?}"
    );
    assert_eq!(
        un_retired_depths(&calls).last().copied().unwrap_or(0),
        0,
        "cancel left a batch un-retired: {calls:?}"
    );
}

/// Shutdown lands while the loop is provably parked inside a grammar
/// predecessor's launch (the gate holds it there), so the in-flight batch is
/// real: after the loop is signalled to stop, the final drain must retire
/// that pending batch before the loop exits, and the request must not run on
/// to its budget behind the shutdown.
#[test]
fn shutdown_drains_a_pending_grammar_predecessor() {
    let gate = closed_gate();
    let (mut engine, log, _prevs) = running_grammar_overlap_engine(1, Some(Arc::clone(&gate)));
    let stream = engine.submit(padded(&[7], 64, 80)).expect("submit");
    let started = await_first_launch(&log);
    assert!(
        started,
        "the grammar request never launched: error={:?} done={}",
        stream.error(),
        stream.is_done()
    );
    // Shutdown from another thread, releasing the gated launch only once the
    // loop has provably been signalled to stop (running=false): the loop then
    // finishes this iteration, exits at the `while running()` check, and the
    // final drain retires the batch it holds. The wait is bounded so a broken
    // shutdown cannot wedge the test at the gate.
    let loop_running = engine.loop_running_for_test();
    let shutting_down = std::thread::spawn(move || engine.shutdown());
    let deadline = Instant::now() + Duration::from_secs(5);
    while loop_running.load(std::sync::atomic::Ordering::Acquire) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    // Release the gate either way so shutdown can always join; the proof is
    // that the loop had already been signalled before the release.
    let shutdown_observed = !loop_running.load(std::sync::atomic::Ordering::Acquire);
    open_gate(&gate);
    shutting_down.join().expect("the shutdown thread");
    assert!(
        shutdown_observed,
        "shutdown never signalled the loop before the gate opened"
    );

    assert!(!stream.is_done(), "the request must not run to its budget");
    let calls = calls_of(&log);
    let id = stream.id().0;
    assert_eq!(
        calls,
        vec![Call::Launch(vec![id]), Call::Retire(vec![id])],
        "shutdown must drain exactly the in-flight grammar batch: {calls:?}"
    );
}

/// A transfer connector that records each posted import read into the same
/// call log the executor records launches and retires into, and reports an
/// import landed on the first poll after its posting — the compact timing of
/// a real connector, so the ordering test can place the post against the
/// driver's retires without a clock.
struct PostingTransfer {
    calls: Arc<Mutex<Vec<Call>>>,
    posted: Mutex<HashSet<u64>>,
    reported: Mutex<HashSet<u64>>,
}

impl engine_kv::LeafTransfer for PostingTransfer {
    fn capabilities(&self) -> DisaggCapabilities {
        DisaggCapabilities {
            kv_import: true,
            ..DisaggCapabilities::default()
        }
    }

    fn export(
        &self,
        _id: RequestId,
        _export: KvExport,
        _tokens: &[i64],
        _lease: Option<Duration>,
        _images: &[engine_core::request::RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError> {
        Err(KvTransferError::Unsupported)
    }

    fn on_release(&self, _id: RequestId, _lease: KvLease) {}

    fn release_export(&self, _handle: &[u8]) -> bool {
        false
    }

    fn plan_import(
        &self,
        _id: RequestId,
        _handle: &[u8],
        tokens: &[i64],
        _images: &[engine_core::request::RequestImage],
    ) -> Result<usize, KvTransferError> {
        Ok(tokens.len() - 1)
    }

    fn start_import(
        &self,
        id: RequestId,
        _targets: &engine_kv::transfer::ImportTargets,
    ) -> Result<(), KvTransferError> {
        self.calls
            .lock()
            .expect("call log poisoned")
            .push(Call::ImportPosted(id.0));
        self.posted.lock().expect("poisoned").insert(id.0);
        Ok(())
    }

    fn abort_import(&self, _id: RequestId) {}

    fn poll(&self) -> Vec<(RequestId, ImportOutcome)> {
        let posted = self.posted.lock().expect("poisoned").clone();
        let mut reported = self.reported.lock().expect("poisoned");
        posted
            .iter()
            .filter(|id| reported.insert(**id))
            .map(|&id| (RequestId(id), ImportOutcome::Landed))
            .collect()
    }

    fn imports_in_flight(&self) -> bool {
        false
    }

    fn pending(&self) -> bool {
        false
    }
}

/// A KV import must post while the grammar predecessor it shares a turn with
/// is still in flight, and the landed import then joins the grammar row's
/// batches after that predecessor's commit. Reference v6 drained before any
/// construction ran, so the posting followed the retire; the split prefix
/// restores the plain loop's posting-behind-the-forward overlap.
// One scenario, one engine setup: splitting it to fit the line budget would
// hide the ordering the test exists to prove.
#[allow(clippy::too_many_lines)]
#[test]
fn an_import_posts_behind_the_grammar_predecessors_forward() {
    let gate = closed_gate();
    let (fake, log, _prevs) = FakeOverlapExecutor::tracked_with_gate(Some(Arc::clone(&gate)));
    let mut config = overlap_config(4);
    config.weights_path = byte_vocab_weights_dir("canonical-import")
        .to_string_lossy()
        .into_owned();
    let mut model = ModelParams {
        name: "test/overlap-grammar-canonical".into(),
        ..ModelParams::default()
    };
    model.eos_token_ids = vec![1].into();
    let kv = std::sync::Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &config, &model, 64,
    ));
    let mut engine = engine_driver::Engine::with_components(
        config,
        model,
        Box::new(FakeRuntimeBridge),
        std::sync::Arc::clone(&kv),
    );
    engine.initialize(Some(Box::new(fake)), None);
    assert!(
        engine
            .scheduler_mut()
            .expect("initialized")
            .grammar_backend_loaded(),
        "the fixture engine must load its grammar backend"
    );
    // No disagg role is configured, so the engine's own bring-up never
    // attaches a connector over this one.
    kv.attach_transfer(Arc::new(PostingTransfer {
        calls: Arc::clone(&log),
        posted: Mutex::new(HashSet::new()),
        reported: Mutex::new(HashSet::new()),
    }));
    engine.run();

    let grammar = engine.submit(padded(&[7], 3, 8)).expect("grammar submit");
    let started = await_first_launch(&log);
    assert!(
        started,
        "the grammar request never launched: error={:?} done={}",
        grammar.error(),
        grammar.is_done()
    );
    // The loop is parked inside the grammar request's prefill launch, so the
    // import is queued behind a step that provably cannot finish first.
    let import = engine
        .submit(Submission {
            tokens: &[20; 8],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 3,
                ignore_eos: true,
                disaggregation: Some(Disaggregation::Import(Arc::new(KvImport::new(Arc::from(
                    &b"handle"[..],
                ))))),
                ..TextSubmit::default()
            }),
        })
        .expect("import submit");
    open_gate(&gate);
    assert!(
        await_stream_done(&grammar, Duration::from_secs(10)),
        "the grammar request never completed: {:?}",
        grammar.error()
    );
    assert!(
        await_stream_done(&import, Duration::from_secs(10)),
        "the imported request never completed: {:?}",
        import.error()
    );
    let settled = await_retire_balance(&log, Duration::from_secs(5));
    engine.shutdown();
    assert!(settled, "the import turn left work in flight");
    assert!(grammar.error().is_none(), "{:?}", grammar.error());
    assert!(import.error().is_none(), "{:?}", import.error());
    assert_eq!(grammar.drain_all().len(), 3);
    assert_eq!(import.drain_all().len(), 3);

    let calls = calls_of(&log);
    let position = |want: &Call| {
        calls
            .iter()
            .position(|call| call == want)
            .unwrap_or_else(|| panic!("missing {want:?} in {calls:?}"))
    };
    let launch = position(&Call::Launch(vec![grammar.id().0]));
    let posted = position(&Call::ImportPosted(import.id().0));
    let retire = position(&Call::Retire(vec![grammar.id().0]));
    assert!(
        launch < posted && posted < retire,
        "the import post must land while the grammar predecessor is still \
         in flight, not behind its retire: {calls:?}"
    );
    // Exactly one post across the split turn: the prefix ran once, so the
    // drain-and-finish around it did not re-post or double-bookkeep.
    let post_count = calls
        .iter()
        .filter(|c| matches!(c, Call::ImportPosted(id) if *id == import.id().0))
        .count();
    assert_eq!(
        post_count, 1,
        "the import must post exactly once: {calls:?}"
    );
    // After the predecessor's commit the landed import joins the grammar row.
    assert!(
        launch_positions(&calls)
            .into_iter()
            .any(|(_, rows)| rows.contains(&grammar.id().0) && rows.contains(&import.id().0)),
        "the landed import must ride beside the grammar row: {calls:?}"
    );
}

/// A decode row that a mixed verify step leaves out waits for that step's commit: its launch
/// comes after the mixed step's retire and gets no `prev`, so the device feed never meets a
/// synchronous step.
#[test]
fn a_decode_row_left_out_of_a_mixed_verify_launches_after_its_commit() {
    let gate = closed_gate();
    let policy = gathered_decode_policy(4, true);
    let (mut engine, log, launches) =
        running_mixed_verify_overlap_engine(Arc::clone(&gate), None, 8, policy, false);
    let decoding: Vec<RequestId> = (1..=4)
        .map(|token| {
            engine
                .submit_polling(Submission::text(&[token], 24, true))
                .expect("submit a decoding request")
        })
        .collect();
    // The fake parks inside the first decode verify, so the prompt arrives
    // while that step is in flight; the gate, not timing, orders them.
    let parked = await_dspark_verify_launch(&log, decoding[0]);
    let prompt = engine
        .submit_polling(Submission::text(&[6, 7, 8], 8, true))
        .expect("submit the prompt");
    open_gate(&gate);
    assert!(
        parked,
        "the decoding rows never reached their first decode verify"
    );
    for id in decoding.iter().chain([&prompt]) {
        assert!(
            await_completion(&engine, *id, Duration::from_secs(5)).is_some(),
            "{id:?} did not finish"
        );
    }
    assert!(await_retire_balance(&log, Duration::from_secs(5)));
    engine.shutdown();

    let calls = calls_of(&log);
    let launches = launches.lock().expect("launch log poisoned").clone();
    // The prompt's first launch is the mixed verify step.
    let mixed = launches
        .iter()
        .position(|(rows, _)| rows.contains(&prompt.0))
        .expect("a mixed verify step ran");
    let mixed_rows = &launches[mixed].0;
    let left_out: Vec<u64> = decoding
        .iter()
        .map(|id| id.0)
        .filter(|id| !mixed_rows.contains(id))
        .collect();
    assert_eq!(
        left_out.len(),
        1,
        "the policy leaves one decode row out of {mixed_rows:?}"
    );
    let (next_rows, next_prev) = &launches[mixed + 1];
    assert!(
        next_rows.contains(&left_out[0]),
        "the left-out row launches next: {launches:?}"
    );
    assert!(
        next_prev.is_none(),
        "a launch after a mixed verify step has no prev: {launches:?}"
    );
    let first_mixed = calls
        .iter()
        .position(|call| matches!(call, Call::LaunchMixed(rows, true) if rows.contains(&prompt.0)))
        .expect("the mixed launch is recorded");
    let next_launch = calls[first_mixed + 1..]
        .iter()
        .position(|call| {
            matches!(
                call,
                Call::Launch(_) | Call::LaunchEager(_) | Call::LaunchMixed(..)
            )
        })
        .map(|offset| first_mixed + 1 + offset)
        .expect("a launch follows the mixed step");
    assert!(
        calls[first_mixed + 1..next_launch]
            .iter()
            .any(|call| matches!(call, Call::Retire(rows) if rows.contains(&prompt.0))),
        "the mixed step retires before the next launch: {calls:?}"
    );
    assert!(
        !calls.iter().any(|call| matches!(call, Call::Execute(_))),
        "no synchronous fallback: {calls:?}"
    );
}

fn await_mixed_launch(log: &Arc<Mutex<Vec<Call>>>, id: RequestId) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if calls_of(log)
            .iter()
            .any(|call| matches!(call, Call::LaunchMixed(rows, _) if rows.contains(&id.0)))
        {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    false
}

/// A prompt that arrives while a mixed verify step is in flight launches, once that step
/// commits, in a mixed verify step with every decode row, not in a prefill-only step beside
/// them.
#[test]
fn a_prompt_during_a_mixed_verify_launches_mixed_with_every_decode_row() {
    let gate = closed_gate();
    let mixed_gate = closed_gate();
    let policy = gathered_decode_policy(4, false);
    let (mut engine, log, _) = running_mixed_verify_overlap_engine(
        Arc::clone(&gate),
        Some(Arc::clone(&mixed_gate)),
        8,
        policy,
        false,
    );
    let decoding: Vec<RequestId> = (1..=4)
        .map(|token| {
            engine
                .submit_polling(Submission::text(&[token], 24, true))
                .expect("submit a decoding request")
        })
        .collect();
    // Each prompt arrives while a gated step is in flight; the gates, not
    // timing, order them.
    let parked = await_dspark_verify_launch(&log, decoding[0]);
    let first = engine
        .submit_polling(Submission::text(&[6, 7, 8], 8, true))
        .expect("submit the first prompt");
    open_gate(&gate);
    assert!(
        parked,
        "the decoding rows never reached their first decode verify"
    );
    let mixed_parked = await_mixed_launch(&log, first);
    let second = engine
        .submit_polling(Submission::text(&[9, 10, 11], 8, true))
        .expect("submit the second prompt");
    open_gate(&mixed_gate);
    assert!(mixed_parked, "the first prompt never reached a mixed step");
    for id in decoding.iter().chain([&first, &second]) {
        assert!(
            await_completion(&engine, *id, Duration::from_secs(5)).is_some(),
            "{id:?} did not finish"
        );
    }
    assert!(await_retire_balance(&log, Duration::from_secs(5)));
    engine.shutdown();

    let calls = calls_of(&log);
    let launch = calls
        .iter()
        .find(|call| match call {
            Call::Launch(rows) | Call::LaunchEager(rows) | Call::LaunchMixed(rows, _) => {
                rows.contains(&second.0)
            }
            _ => false,
        })
        .expect("the second prompt launched");
    let Call::LaunchMixed(rows, verify) = launch else {
        panic!("the second prompt launched unmixed: {calls:?}");
    };
    assert!(verify, "the mixed launch is a verify: {calls:?}");
    let mut rows = rows.clone();
    rows.sort_unstable();
    let mut expected: Vec<u64> = decoding
        .iter()
        .chain([&first, &second])
        .map(|id| id.0)
        .collect();
    expected.sort_unstable();
    assert_eq!(rows, expected, "{calls:?}");
}
