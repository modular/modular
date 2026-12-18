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
//! no overlap feed: the driver asks the `Executor` trait whether overlap is
//! available rather than building device state itself, so [`FakeOverlapExecutor`]
//! can claim capability and record the call order the tests assert on.
//!
//! Device behavior cannot be asserted against a fake. Greedy parity, prefix-cache
//! page commit, and the prefill-to-decode scatter are not covered here.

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
    CompiledModelHandle, Dtype, EngineHandle, GrammarSpec, LaunchedBatch, ModelHandle,
    OverlapError, RequestId, RetireResult, SampledToken, SamplerCapabilities, SchedulingDecision,
    SchedulingState, StreamError, Submission, SubmitKind, TensorHandle, TensorMapHandle,
    TextSubmit,
    config::{SpecCapabilities, Speculation},
    disagg::{DisaggCapabilities, Disaggregation, ImportOutcome, KvImport, KvTransferError},
    ready_batch::{ExecutionResult, ReadyBatch, SpecStepPlan},
    traits::{Executor as ExecutorTrait, RuntimeBridge},
};
use engine_driver::Engine;
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy};
use smallvec::SmallVec;

// Each test module uses a subset of the shared helpers.
#[allow(dead_code, clippy::duplicate_mod)]
#[path = "parts/mod.rs"]
mod parts;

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
        for seq in &batch.sequences {
            let staged = seq.token_mask.as_deref();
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

    fn execute(&mut self, _: &mut dyn RuntimeBridge, mut batch: ReadyBatch) -> ExecutionResult {
        self.record(Call::Execute(row_ids(&batch)));
        batch.take_published_token_masks();
        self.result_for(batch)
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
        Ok(engine_core::test_util::launched_with_result(
            launched, result,
        ))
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
        let mut result = engine_core::test_util::retired_result(launched)?;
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

    fn shutdown(&mut self) {}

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

struct FakeRuntimeBridge;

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
        0
    }
}

/// Builds an engine's parts around the executor a test hands it.
type Build = Box<dyn FnOnce(Box<dyn ExecutorTrait>) -> engine_driver::EngineParts>;

/// An overlap engine with `max_batch_size` rows of 128 tokens and no KV
/// cache, scheduling under `policy`.
fn overlap_parts(max_batch_size: usize, policy: Option<DefaultSchedulingPolicy>) -> Build {
    Box::new(move |executor| {
        let mut parts = parts::plain_parts(
            max_batch_size,
            128,
            policy,
            Box::new(FakeRuntimeBridge),
            executor,
        );
        parts.settings.overlap = true;
        parts
    })
}

/// [`running_overlap_engine`] whose decode retires fail while `failing`, the
/// count still to fail, is above zero.
fn running_failing_retire_engine(
    build: Build,
    failing: &Arc<Mutex<usize>>,
) -> (Engine, Arc<Mutex<Vec<Call>>>) {
    let (mut fake, log) = FakeOverlapExecutor::new();
    fake.failing_decode_retires = Arc::clone(failing);
    let mut engine = engine_with(build(Box::new(fake)));
    engine.run();
    (engine, log)
}

/// An engine wired for the overlap loop, already running.
fn running_overlap_engine(build: Build) -> (Engine, Arc<Mutex<Vec<Call>>>) {
    running_gated_overlap_engine(build, None)
}

/// [`running_overlap_engine`], with the fake's `launch` optionally blocked
/// on a gate the test holds (`None` keeps every launch ungated). The test keeps
/// its own `Arc` clone of the gate, so nothing is returned back.
fn running_gated_overlap_engine(
    build: Build,
    gate: Option<LaunchGate>,
) -> (Engine, Arc<Mutex<Vec<Call>>>) {
    running_gated_engine(build, gate, 0, true)
}

/// [`running_gated_overlap_engine`] with the first `ungated` launches let
/// through the gate; `overlap` off runs the synchronous loop.
fn running_gated_engine(
    build: Build,
    gate: Option<LaunchGate>,
    ungated: usize,
    overlap: bool,
) -> (Engine, Arc<Mutex<Vec<Call>>>) {
    let (mut fake, log) = FakeOverlapExecutor::with_gate(gate);
    fake.ungated_launches = ungated;
    let mut parts = build(Box::new(fake));
    parts.settings.overlap = overlap;
    let mut engine = engine_with(parts);
    engine.run();
    (engine, log)
}

/// An engine whose retires after the first `ungated` block on `gate`, and
/// its executor's call log.
fn running_retire_gated_engine(
    build: Build,
    gate: &LaunchGate,
    ungated: usize,
) -> (Engine, Arc<Mutex<Vec<Call>>>) {
    let (mut fake, log) = FakeOverlapExecutor::new();
    fake.retire_gate = Some((Arc::clone(gate), ungated));
    let mut engine = engine_with(build(Box::new(fake)));
    engine.run();
    (engine, log)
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

/// What `stream` delivers once its request finishes normally, `None` if that
/// takes longer than `within` or the request ends in an error.
fn await_completion(stream: &engine_core::AsyncTokenStream, within: Duration) -> Option<Vec<i64>> {
    let deadline = Instant::now() + within;
    while Instant::now() < deadline {
        if stream.is_done() {
            return stream.error().is_none().then(|| stream.drain_all());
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
            Call::Execute(_) | Call::ImportPosted(_) | Call::SampleAfterMasks(..) => {}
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
    let (mut engine, log) = running_overlap_engine(overlap_parts(2, None));

    let stream = engine
        .submit(Submission::text(&[7], 2, true))
        .expect("submit");
    let tokens = await_completion(&stream, Duration::from_secs(5));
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
    let (mut engine, log) = running_failing_retire_engine(overlap_parts(2, None), &remaining);
    engine
        .submit(Submission::text(&[7], 4, true))
        .expect("submit");
    let deadline = Instant::now() + Duration::from_secs(5);
    while *remaining.lock().expect("poisoned") > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(*remaining.lock().expect("poisoned"), 0, "no decode retired");
    assert!(await_retire_balance(&log, Duration::from_secs(5)));

    let second = engine
        .submit(Submission::text(&[7], 4, true))
        .expect("submit");
    let tokens = await_completion(&second, Duration::from_secs(5));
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
    let (mut engine, log) = running_overlap_engine(overlap_parts(2, None));

    let a = engine
        .submit(Submission::text(&[1], 3, true))
        .expect("submit a");
    let b = engine
        .submit(Submission::text(&[2], 3, true))
        .expect("submit b");
    assert!(await_completion(&a, Duration::from_secs(5)).is_some());
    assert!(await_completion(&b, Duration::from_secs(5)).is_some());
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
    let (mut engine, log) = running_overlap_engine(overlap_parts(2, None));

    let a = engine
        .submit(Submission::text(&[1], 4, true))
        .expect("submit a");
    let b = engine
        .submit(Submission::text(&[2], 4, true))
        .expect("submit b");
    assert!(await_completion(&a, Duration::from_secs(5)).is_some());
    assert!(await_completion(&b, Duration::from_secs(5)).is_some());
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
    let (mut engine, log) = running_overlap_engine(overlap_parts(1, None));

    let _id = engine
        .submit(Submission::text(&[7], 64, true))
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
        let (mut engine, _log) = running_overlap_engine(overlap_parts(1, None));
        let stream = engine
            .submit(Submission::text(&[7], budget, true))
            .expect("submit");
        let tokens = await_completion(&stream, Duration::from_secs(5));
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
        running_gated_overlap_engine(overlap_parts(1, None), Some(Arc::clone(&gate)));

    // Budget under `overlap_parts`'s `max_seq_len`, so running to it is a real
    // outcome the cancel has to prevent rather than one capacity rules out.
    const BUDGET: usize = 64;
    let stream = engine
        .submit(Submission::text(&[7], BUDGET, true))
        .expect("submit");
    // Wait until the first launch is recorded; the fake then blocks inside it
    // until the gate opens, so the cancel below lands mid-step by construction.
    let deadline = Instant::now() + Duration::from_secs(5);
    while calls_of(&log).is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    let started = !calls_of(&log).is_empty();
    engine.cancel(stream.id());
    // Open the gate only after the cancel is enqueued: the loop finishes the
    // in-flight step, drains the cancel at the next `construct_batch`, and —
    // because a cancelled row is excluded from the overlap re-dispatch
    // allow-set and terminates at its own retirement — never launches again.
    // Opening before any failure path also keeps `shutdown` from joining a
    // loop still parked at the gate.
    open_gate(&gate);

    // Wait for the terminal log shape: every launch retired, which the loop
    // reaches in milliseconds once the cancel lands — and never reaches if it
    // does not, because then the request runs out its whole budget first.
    let settled = await_retire_balance(&log, Duration::from_secs(5));
    let tokens = stream.drain_all();
    engine.shutdown();

    assert!(started, "the loop never launched within 5s");
    assert!(settled, "the loop never settled after the cancel");

    // The launch count is the assertion, not the delivered tokens: asserting
    // only on `tokens` skips the check on exactly the path under test. One
    // launch per decode step means an ignored cancel spends the whole budget —
    // 64 launches, not the ≤ 2 a cancel drained at the next scheduler
    // iteration permits.
    let launches = calls_of(&log)
        .iter()
        .filter(|c| matches!(c, Call::Launch(_)))
        .count();
    assert!(
        launches <= 2,
        "cancel did not stop generation: {launches} launches against a {BUDGET}-token budget"
    );
    assert!(
        tokens.len() < BUDGET,
        "a cancelled request must not deliver its whole budget, got {}",
        tokens.len()
    );
    // However much the client saw, the loop must have balanced its launches:
    // a cancel mid-flight is the classic leaked-row path.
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

    fn shutdown(&mut self) {}

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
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
    let (recorder, log) = FakeOverlapExecutor::new();
    let gate = closed_gate();
    let held = Arc::new(AtomicBool::new(false));
    let mut engine = engine_with(overlap_parts(2, None)(Box::new(RetireFailingExecutor {
        recorder,
        gate: Arc::clone(&gate),
        held: Arc::clone(&held),
        hold: redispatches_a_row,
        fail_batch: None,
    })));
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

/// Holds the first decode launch that re-dispatches a row until the test
/// opens the gate.
struct RedispatchHoldingExecutor {
    recorder: FakeOverlapExecutor,
    gate: LaunchGate,
    held: Arc<AtomicBool>,
}

impl ExecutorTrait for RedispatchHoldingExecutor {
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
        launched
    }

    fn retire(&mut self, rt: &mut dyn RuntimeBridge, launched: LaunchedBatch) -> RetireResult {
        self.recorder.retire(rt, launched)
    }

    fn shutdown(&mut self) {}

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            sampler: self.recorder.facts().sampler,
            ..engine_core::ExecutorFacts::default()
        }
    }
}

/// Runs a decode, holds its first re-dispatch until a prefill is queued, and
/// returns the call log with the decode's and the prefill's ids. The held
/// launch is what makes the next construct that prefill, beside the decode's
/// row when `in_flight` turns on in-flight batching.
fn prefill_behind_a_held_decode(in_flight: bool) -> (Vec<Call>, u64, u64) {
    let (mut recorder, log) = FakeOverlapExecutor::new();
    recorder.position_tokens = true;
    let gate = closed_gate();
    let held = Arc::new(AtomicBool::new(false));
    let policy = in_flight.then(|| DefaultSchedulingPolicy::new(in_flight_scheduling_config()));
    let mut engine = engine_with(overlap_parts(2, policy)(Box::new(
        RedispatchHoldingExecutor {
            recorder,
            gate: Arc::clone(&gate),
            held: Arc::clone(&held),
        },
    )));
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

/// A prefill launches straight behind a decode, and the decode retires,
/// commits and frees its rows while the prefill runs.
#[test]
fn a_prefill_launches_behind_a_decode() {
    let (calls, decoding, prefill) = prefill_behind_a_held_decode(false);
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

/// The next decode launches behind the prefill rather than waiting for its
/// commit: no drain of the prefill sits between them, and the
/// prefill's row joins that decode, fed the token the prefill samples.
#[test]
fn a_decode_launches_behind_a_prefill() {
    let (calls, decoding, prefill) = prefill_behind_a_held_decode(false);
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
fn a_mixed_step_launches_behind_a_decode() {
    let (calls, decoding, prefill) = prefill_behind_a_held_decode(true);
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
    let (mut recorder, calls) = FakeOverlapExecutor::new();
    recorder.position_tokens = true;
    let gate = closed_gate();
    let held = Arc::new(AtomicBool::new(false));
    let policy = DefaultSchedulingPolicy::new(in_flight_scheduling_config());
    let mut engine = engine_with(overlap_parts(4, Some(policy))(Box::new(
        RetireFailingExecutor {
            recorder,
            gate: Arc::clone(&gate),
            held: Arc::clone(&held),
            hold: is_decode,
            fail_batch: None,
        },
    )));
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

/// One seat over one full-attention cache of [`RESET_PAGE`]-token pages
/// with prefix caching on, so committed prompt pages enter the prefix cache
/// and a request's last decode step is followed by an overrun launch.
fn reset_parts() -> Build {
    Box::new(|executor| {
        let mut settings = parts::settings(1, 128);
        settings.overlap = true;
        let schedule = engine_sched::SchedulerConfig {
            enable_prefix_caching: true,
            ..parts::schedule(&settings)
        };
        parts::parts(
            settings,
            schedule,
            &reset_layout(),
            &parts::LLAMA3_EOS,
            None,
            Box::new(FakeRuntimeBridge),
            executor,
        )
    })
}

/// [`reset_parts`]'s cache: one full-attention cache of two layers.
fn reset_layout() -> engine_core::pipeline_artifact::KVCacheLayout {
    engine_core::pipeline_artifact::test_support::kv_layout(RESET_PAGE, &[(2, None)])
}

fn submit_reset_prompt(
    engine: &Engine,
    max_new: usize,
) -> (
    Arc<engine_core::AsyncTokenStream>,
    Arc<engine_core::RequestTracker>,
) {
    let tracker = Arc::new(engine_core::RequestTracker::new());
    let stream = engine
        .submit(Submission {
            tracker: Some(Arc::clone(&tracker)),
            ..Submission::text(&reset_prompt(), max_new, true)
        })
        .expect("submit");
    (stream, tracker)
}

/// Run the reset prompt to completion; returns the prompt tokens its
/// admission found cached.
fn run_reset_prompt(engine: &Engine, max_new: usize) -> usize {
    let (stream, tracker) = submit_reset_prompt(engine, max_new);
    let tokens = await_completion(&stream, Duration::from_secs(5)).expect("completes");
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
    let (mut engine, _) = running_retire_gated_engine(reset_parts(), &gate, 2);
    let (stream, tracker) = submit_reset_prompt(&engine, 2);
    assert!(await_completion(&stream, Duration::from_secs(5)).is_some());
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
    let (mut engine, log) = running_gated_engine(reset_parts(), Some(Arc::clone(&gate)), 0, true);
    let _open = OpenOnDrop(Arc::clone(&gate));
    assert_eq!(run_reset_prompt(&engine, 1), 0);
    let launched = calls_of(&log)
        .iter()
        .filter(|c| matches!(c, Call::Launch(_)))
        .count();
    close_gate(&gate);
    let prefilling = engine
        .submit(Submission::text(&other_reset_prompt(), 1, true))
        .expect("submit");
    await_launches(&log, launched + 1);

    let dropped = await_reset_within(
        EngineHandle::reset_prefix_cache(&engine).expect("a prefix cache"),
        Duration::from_secs(1),
    );
    open_gate(&gate);
    assert!(await_completion(&prefilling, Duration::from_secs(5)).is_some());
    engine.shutdown();

    assert!(dropped >= RESET_PROMPT_PAGES - 1, "{dropped} pages dropped");
}

/// Without overlap scheduling the loop serves the reset at the top of its
/// iteration.
#[test]
fn the_plain_loop_answers_a_prefix_cache_reset() {
    let (mut engine, _log) = running_gated_engine(reset_parts(), None, 0, false);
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
    // Planned from the layout, as a boot plans it: the scheduler-test pool
    // keeps a prefix cache whatever the schedule says.
    let bounds = engine_kv::LayoutBounds::for_test(128, 1);
    let kv = Arc::new(
        engine_kv::UnifiedKvCache::from_layout(&reset_layout(), &bounds, 64 << 20, 1)
            .expect("the pool plans"),
    );
    let mut parts = reset_parts()(Box::new(FakeOverlapExecutor::new().0));
    parts.scheduler = engine_sched::Scheduler::for_test(
        parts::schedule(&parts.settings),
        Arc::clone(&kv),
        None,
        parts::VOCAB,
    );
    parts.kv = kv;
    let engine = Engine::from_parts(parts).expect("the engine boots from its parts");

    assert!(EngineHandle::reset_prefix_cache(&engine).is_none());
}

/// A reset still queued when the loop exits is closed, not left to wait.
#[test]
fn a_prefix_cache_reset_queued_at_shutdown_does_not_hang() {
    let gate = closed_gate();
    let (mut engine, log) = running_retire_gated_engine(reset_parts(), &gate, 2);
    let (stream, _) = submit_reset_prompt(&engine, 2);
    assert!(await_completion(&stream, Duration::from_secs(5)).is_some());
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

/// An engine booted from `parts`.
fn engine_with(parts: engine_driver::EngineParts) -> engine_driver::Engine {
    engine_driver::Engine::from_parts(parts).expect("the engine boots from its parts")
}

/// An overlap engine serving [`mixed_speculation`] over the windowed-plus-full
/// hybrid's cache with `max_batch_size` rows of 128 tokens, scheduling under
/// `policy`.
fn mixed_parts(
    max_batch_size: usize,
    policy: DefaultSchedulingPolicy,
    executor: Box<dyn ExecutorTrait>,
) -> engine_driver::EngineParts {
    let mut settings = parts::settings(max_batch_size, 128);
    settings.overlap = true;
    let schedule = engine_sched::SchedulerConfig {
        speculation: mixed_speculation(),
        ..parts::schedule(&settings)
    };
    parts::parts(
        settings,
        schedule,
        &engine_core::pipeline_artifact::test_support::windowed_full_hybrid(),
        &[2, 24],
        Some(policy),
        Box::new(FakeRuntimeBridge),
        executor,
    )
}

/// An overlap engine with `max_batch_size` rows of 128 tokens whose grammar
/// backend loads `model_id`'s byte vocabulary from the weights directory
/// tagged `tag`, stopping on token 1.
fn grammar_parts(
    max_batch_size: usize,
    tag: &str,
    model_id: &str,
    executor: Box<dyn ExecutorTrait>,
) -> engine_driver::EngineParts {
    let weights = byte_vocab_weights_dir(tag).to_string_lossy().into_owned();
    let mut parts = parts::plain_parts(
        max_batch_size,
        128,
        None,
        Box::new(FakeRuntimeBridge),
        executor,
    );
    parts.settings.overlap = true;
    parts.eos_token_ids = SmallVec::from_slice(&[1]);
    parts.scheduler = engine_sched::Scheduler::serving(
        parts::schedule(&parts.settings),
        Arc::clone(&parts.kv),
        engine_sched::Grammar::load(
            model_id,
            &weights,
            &[1],
            engine_core::config::DEFAULT_GRAMMAR_CACHE_MAX_BYTES,
        ),
        engine_sched::Decoder {
            position_ids: false,
            lookback: false,
            successor_replay: false,
            sampleable_vocab: parts::VOCAB,
        },
        None,
        Arc::new(engine_sched::SystemClock),
    );
    parts
}

/// The mixed-verify drafter the spec fixtures serve: `MIXED_K` drafts, prompt
/// rows allowed beside a verify, image rows on the fused graph.
fn mixed_speculation() -> Speculation {
    Speculation {
        enabled: true,
        k: MIXED_K,
        mixed_width: MIXED_K,
        capabilities: SpecCapabilities {
            vision_rows: true,
            mixed_verify: true,
            penalty_rows: true,
            ..SpecCapabilities::default()
        },
        ..Speculation::default()
    }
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
}

/// Each launch's row ids with the row ids of the `prev` it was handed.
type LaunchLog = Arc<Mutex<Vec<(Vec<u64>, Option<Vec<u64>>)>>>;

/// A decode-only step waits for `decoders` decoding requests, so the first decode verify holds
/// them all however the submits interleave with the loop.
fn gathered_decode_policy(decoders: usize) -> DefaultSchedulingPolicy {
    let mut policy = DefaultSchedulingPolicy::new(in_flight_scheduling_config());
    policy.edit = Some(Box::new(
        move |state: &SchedulingState, decision: Option<SchedulingDecision>| {
            let decision = decision?;
            if decision.prefill_requests.is_empty() && state.total_active_decode_count < decoders {
                return None;
            }
            Some(decision)
        },
    ));
    policy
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
        Ok(engine_core::test_util::launched_with_result(
            launched, result,
        ))
    }

    fn retire(&mut self, rt: &mut dyn RuntimeBridge, launched: LaunchedBatch) -> RetireResult {
        self.recorder.retire(rt, launched)
    }

    fn shutdown(&mut self) {
        self.recorder.shutdown();
    }

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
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
) -> (Engine, Arc<Mutex<Vec<Call>>>, LaunchLog) {
    let (recorder, log) = FakeOverlapExecutor::new();
    let launches = Arc::new(Mutex::new(Vec::new()));
    let mut engine = engine_with(mixed_parts(
        max_batch_size,
        policy,
        Box::new(MixedVerifyExecutor {
            recorder,
            first_verify_gate: Some(gate),
            next_mixed_gate: mixed_gate,
            launches: Arc::clone(&launches),
        }),
    ));
    engine.run();
    (engine, log, launches)
}

/// One long decode, then two prompts that arrive while its first verify step is in flight.
/// Returns the call log.
fn run_mixed_workload() -> Vec<Call> {
    let gate = closed_gate();
    let policy = DefaultSchedulingPolicy::new(in_flight_scheduling_config());
    let (mut engine, log, _) =
        running_mixed_verify_overlap_engine(Arc::clone(&gate), None, 4, policy);
    let first = engine
        .submit(Submission::text(&[1], 24, true))
        .expect("submit first");
    // The fake parks inside request 1's first decode verify, so the prompts
    // arrive while that step is in flight; the gate, not timing, orders them.
    let parked = await_dspark_verify_launch(&log, first.id());
    let second = engine
        .submit(Submission::text(&[2, 3, 4, 5], 8, true))
        .expect("submit second");
    let third = engine
        .submit(Submission::text(&[6, 7, 8], 8, true))
        .expect("submit third");
    open_gate(&gate);
    assert!(parked, "request 1 never reached its first decode verify");
    for stream in [first, second, third] {
        assert!(
            await_completion(&stream, Duration::from_secs(5)).is_some(),
            "{:?} did not finish",
            stream.id()
        );
    }
    assert!(await_retire_balance(&log, Duration::from_secs(5)));
    engine.shutdown();
    calls_of(&log)
}

/// On an executor that launches every step on its chain, as the pipeline
/// artifact's does, a workload mixing short and chunked prompts, mixed
/// steps, context steps and verify steps launches every step behind the one
/// in flight: the loop never drains to build or launch one. Every request is
/// queued before the loop starts, so the queue never runs dry before the
/// last step.
#[test]
fn an_artifact_executor_takes_only_pipelined_retires() {
    let (recorder, log) = FakeOverlapExecutor::new();
    let launches: LaunchLog = Arc::default();
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 8,
        ..in_flight_scheduling_config()
    });
    let mut engine = engine_with(mixed_parts(
        4,
        policy,
        Box::new(MixedVerifyExecutor {
            recorder,
            first_verify_gate: None,
            next_mixed_gate: None,
            launches: Arc::clone(&launches),
        }),
    ));
    let chunked: Vec<i64> = (1..=30).collect();
    let mut streams = Vec::new();
    for prompt in [&[1][..], &chunked[..], &[2, 3, 4], &chunked[..20], &[5]] {
        streams.push(
            engine
                .submit(Submission::text(prompt, 12, true))
                .expect("submit"),
        );
    }
    engine.run();
    for stream in &streams {
        assert!(
            await_completion(stream, Duration::from_secs(10)).is_some(),
            "{:?} did not finish",
            stream.id()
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

/// The mixed verify step launches behind the step in flight instead of draining it.
#[test]
fn a_mixed_verify_step_launches_behind_the_step_in_flight() {
    let calls = run_mixed_workload();
    assert!(
        calls
            .iter()
            .any(|call| matches!(call, Call::LaunchMixed(..))),
        "no mixed step ran: {calls:?}"
    );
    assert!(
        !calls.iter().any(|call| matches!(call, Call::Execute(_))),
        "fell back to a synchronous execute: {calls:?}"
    );
    assert!(
        mixed_launches_beside_an_un_retired_step(&calls) >= 1,
        "the chain launches a mixed step beside the step in flight: {calls:?}"
    );
    let depths = un_retired_depths(&calls);
    assert!(
        depths.iter().all(|depth| *depth <= 2),
        "the loop never admits a third batch: {calls:?}"
    );
    assert_eq!(depths.last().copied(), Some(0), "every step retires");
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
    );
    let first = engine
        .submit(Submission::text(&[1], 24, true))
        .expect("submit first");
    let parked = await_dspark_verify_launch(&log, first.id());
    let second = engine
        .submit(Submission::text(&[2, 3, 4, 5], 8, true))
        .expect("submit second");
    // Release the decode verify and wait for the mixed step to park mid-flight,
    // so the cancel lands while it is on the device.
    open_gate(&gate);
    assert!(parked, "request 1 never reached its first decode verify");
    assert!(
        await_mixed_launch(&log, second.id()),
        "no mixed step carrying the second request reached the device: {:?}",
        calls_of(&log)
    );
    engine.cancel(second.id());
    open_gate(&mixed_gate);
    assert!(
        await_completion(&first, Duration::from_secs(5)).is_some(),
        "the uncancelled request did not finish"
    );
    assert!(await_retire_balance(&log, Duration::from_secs(5)));
    assert_eq!(
        second.error(),
        Some(&engine_core::StreamError::Cancelled),
        "the cancelled request did not end as cancelled"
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
    let (fake, log, prevs) = FakeOverlapExecutor::tracked_with_gate(gate);
    // A non-empty, non-built-in name: the grammar vocabulary loader answers
    // by model name first and an empty name means "no vocabulary", weights
    // directory notwithstanding.
    let mut engine = engine_with(grammar_parts(
        max_batch_size,
        "canonical",
        "test/overlap-grammar-canonical",
        Box::new(fake),
    ));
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

/// With gated grammar masks, a grammar row joins the
/// step behind its own: the loop launches that step, retires and commits the
/// one before, publishes the row's mask, and only then samples it. A step
/// launched with nothing in flight samples right after its launch.
#[test]
fn a_grammar_row_rides_every_step_with_late_masks() {
    let (mut engine, log, prevs) = running_grammar_overlap_engine(4, None);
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
/// ([`FakeOverlapExecutor::mask_sampling`]); `overlap` off runs the
/// synchronous loop.
fn running_mask_sampling_engine(overlap: bool) -> (Engine, Arc<Mutex<Vec<Call>>>, LaunchPrevLog) {
    let (mut fake, log, prevs) = FakeOverlapExecutor::tracked_with_gate(None);
    fake.mask_sampling = true;
    let mut parts = grammar_parts(
        4,
        "mask-sampling",
        "test/overlap-grammar-mask-sampling",
        Box::new(fake),
    );
    parts.settings.overlap = overlap;
    let mut engine = engine_with(parts);
    engine.run();
    (engine, log, prevs)
}

const FORCED_A: [i64; 8] = [2, 3, 4, 2, 3, 4, 2, 3];
const FORCED_B: [i64; 8] = [4, 4, 3, 3, 2, 2, 4, 3];

/// The streams, grammar ids, call log and launch predecessors of a run.
type MaskSamplingRun = ([Vec<i64>; 3], [u64; 2], Vec<Call>, Vec<Option<Vec<u64>>>);

/// Two grammar rows and a plain one, each committing 8 tokens: returns the
/// committed streams, the call log and each launch's predecessor rows.
fn run_mask_sampling_workload(overlap: bool) -> MaskSamplingRun {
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
    let settled = !overlap || await_retire_balance(&log, Duration::from_secs(5));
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

/// Under gated masks, grammar rows commit exactly the synchronous loop's
/// tokens, and every grammar step after a row's first launches behind the
/// step in flight: its masks wait for that step's commit instead of a drain.
#[test]
fn grammar_rows_commit_the_synchronous_tokens_with_every_step_pipelined() {
    let (sync_streams, ..) = run_mask_sampling_workload(false);
    assert_eq!(sync_streams[0], FORCED_A);
    assert_eq!(sync_streams[1], FORCED_B);
    assert_eq!(sync_streams[2], [0; 8]);
    let (streams, ids, calls, prevs) = run_mask_sampling_workload(true);
    assert_eq!(streams, sync_streams, "{calls:?}");
    let launches = launch_positions(&calls);
    assert_eq!(launches.len(), prevs.len(), "{calls:?}");
    for id in ids {
        let fed: Vec<bool> = launches
            .iter()
            .zip(&prevs)
            .filter(|((_, rows), _)| rows.contains(&id))
            .map(|(_, prev)| prev.is_some())
            .collect();
        assert!(fed.len() >= 8, "{id} launched {fed:?}");
        assert!(
            fed[1..].iter().all(|&f| f),
            "a grammar step of {id} drained before launching: {calls:?}"
        );
    }
    assert!(
        calls
            .iter()
            .any(|c| matches!(c, Call::SampleAfterMasks(_, true))),
        "no step took gated masks: {calls:?}"
    );
    assert!(
        !calls
            .iter()
            .any(|c| matches!(c, Call::SampleAfterMasks(_, false))),
        "a step sampled without its masks: {calls:?}"
    );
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
        vec![
            Call::Launch(vec![id]),
            Call::SampleAfterMasks(vec![id], true),
            Call::Retire(vec![id]),
        ],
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

impl engine_kv::KvTransferConnector for PostingTransfer {
    fn capabilities(&self) -> DisaggCapabilities {
        DisaggCapabilities {
            kv_import: true,
            ..DisaggCapabilities::default()
        }
    }

    fn export(
        &self,
        _id: RequestId,
        _snapshot: &engine_kv::ExportSnapshot,
        _tokens: &[i64],
        _lease: Option<Duration>,
        _images: &[engine_core::request::RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError> {
        Err(KvTransferError::Unsupported)
    }

    fn on_release(&self, _id: RequestId) -> bool {
        false
    }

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

    fn import_origins(&self, _id: RequestId) -> Vec<engine_kv::GroupPages> {
        Vec::new()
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

    fn poll(&self) -> engine_kv::TransferPoll {
        let posted = self.posted.lock().expect("poisoned").clone();
        let mut reported = self.reported.lock().expect("poisoned");
        engine_kv::TransferPoll {
            imports: posted
                .iter()
                .filter(|id| reported.insert(**id))
                .map(|&id| (RequestId(id), ImportOutcome::Landed))
                .collect(),
            ..engine_kv::TransferPoll::default()
        }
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
/// batches after that predecessor's commit, as in the plain loop where the
/// import posts behind the forward.
// One scenario, one engine setup: splitting it to fit the line budget would
// hide the ordering the test exists to prove.
#[allow(clippy::too_many_lines)]
#[test]
fn an_import_posts_behind_the_grammar_predecessors_forward() {
    let gate = closed_gate();
    let (fake, log, _prevs) = FakeOverlapExecutor::tracked_with_gate(Some(Arc::clone(&gate)));
    let parts = grammar_parts(
        4,
        "canonical-import",
        "test/overlap-grammar-canonical",
        Box::new(fake),
    );
    let kv = Arc::clone(&parts.kv);
    let mut engine = engine_with(parts);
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
    let policy = gathered_decode_policy(4);
    let (mut engine, log, _) = running_mixed_verify_overlap_engine(
        Arc::clone(&gate),
        Some(Arc::clone(&mixed_gate)),
        8,
        policy,
    );
    let decoding: Vec<_> = (1..=4)
        .map(|token| {
            engine
                .submit(Submission::text(&[token], 24, true))
                .expect("submit a decoding request")
        })
        .collect();
    // Each prompt arrives while a gated step is in flight; the gates, not
    // timing, order them.
    let parked = await_dspark_verify_launch(&log, decoding[0].id());
    let first = engine
        .submit(Submission::text(&[6, 7, 8], 8, true))
        .expect("submit the first prompt");
    open_gate(&gate);
    assert!(
        parked,
        "the decoding rows never reached their first decode verify"
    );
    let mixed_parked = await_mixed_launch(&log, first.id());
    let second = engine
        .submit(Submission::text(&[9, 10, 11], 8, true))
        .expect("submit the second prompt");
    open_gate(&mixed_gate);
    assert!(mixed_parked, "the first prompt never reached a mixed step");
    for stream in decoding.iter().chain([&first, &second]) {
        assert!(
            await_completion(stream, Duration::from_secs(5)).is_some(),
            "{:?} did not finish",
            stream.id()
        );
    }
    assert!(await_retire_balance(&log, Duration::from_secs(5)));
    engine.shutdown();

    let calls = calls_of(&log);
    let launch = calls
        .iter()
        .find(|call| match call {
            Call::Launch(rows) | Call::LaunchEager(rows) | Call::LaunchMixed(rows, _) => {
                rows.contains(&second.id().0)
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
        .map(|stream| stream.id().0)
        .collect();
    expected.sort_unstable();
    assert_eq!(rows, expected, "{calls:?}");
}
