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
//! The overlap loop's retire error paths, and its fatal launch error, on the
//! real loop and the real unified pool, against a fake device that knows which pages each
//! forward reads.
//!
//! The fake executor runs each batch inside `launch`, so to stand in for a
//! forward still running it records, for each submitted batch, the pages its
//! rows hold, until the "device" is done with it: an Ok retire finishes only its
//! own batch, and the
//! bridge's `synchronize_devices` finishes every batch on a stream. An Ok
//! launch can return before its forward reaches a stream, as Gemma MTP's eager
//! launch does, and a sync then misses it until its retire awaits it. A page a
//! running batch reads that is no longer held, or that another request now
//! holds, is a violation: an allocation could hand it to a writer on another
//! stream. So is a sync that comes after the error path released a row of a
//! batch it finishes.

#![allow(clippy::disallowed_types, reason = "registry boot fixtures")]

use std::{
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

use engine_core::{
    AsyncTokenStream, CompiledModelHandle, Config, Dtype, ExecutionResult, GrammarSpec,
    KVCacheConfig, LaunchedBatch, ModelHandle, ModelParams, OverlapError, ReadyBatch, RetireResult,
    SampledToken, SamplerCapabilities, StepOverlap, StreamError, Submission, SubmitKind,
    TensorHandle, TensorMapHandle, TextSubmit,
    traits::{Executor as ExecutorTrait, RuntimeBridge},
};
use engine_driver::Engine;
use engine_kv::{
    UnifiedKvCache,
    pool::{
        LeafId as PoolLeaf, LittleId, ReqId,
        testing::{active_pages, holders, is_active},
    },
};
use smallvec::smallvec;

const EOS: i64 = 2;
const TOKEN: i64 = 100;
/// `<pad>` in the grammar fixture vocabulary (see [`byte_vocab_weights_dir`]).
const PAD: i64 = 0;

/// A page a batch reads, with the request that held it at launch.
type Read = (u64, PoolLeaf, LittleId);

/// What the fake device is still working on.
#[derive(Default)]
struct Device {
    kv: OnceLock<Arc<UnifiedKvCache>>,
    /// Each running batch, whether its forward is on a stream, and what it
    /// reads.
    running: Mutex<Vec<(u64, bool, Vec<Read>)>>,
    syncs: Mutex<usize>,
    violations: Mutex<Vec<String>>,
}

impl Device {
    fn kv(&self) -> &UnifiedKvCache {
        self.kv.get().expect("installed before run")
    }

    fn submit(&self, batch: &ReadyBatch, on_stream: bool) {
        self.check();
        let reads = self.kv().with_engine(0, |e| {
            batch
                .sequences
                .iter()
                .flat_map(|seq| {
                    active_pages(e, ReqId(seq.id.0))
                        .into_iter()
                        .map(move |(leaf, _, page)| (seq.id.0, leaf, page))
                })
                .collect()
        });
        lock(&self.running).push((batch.batch_id, on_stream, reads));
    }

    /// The executor awaits `batch_id`'s submission.
    fn reach_stream(&self, batch_id: u64) {
        for (id, on_stream, _) in lock(&self.running).iter_mut() {
            *on_stream |= *id == batch_id;
        }
    }

    fn finish(&self, batch_id: u64) {
        self.check();
        lock(&self.running).retain(|(id, ..)| *id != batch_id);
    }

    /// Finishes every batch on a stream. Also records such a batch's row that
    /// left its seat before the sync: the error path abandoned it first,
    /// while its forward may still have been running.
    fn synchronize(&self) {
        self.check();
        let running = lock(&self.running).clone();
        let early: Vec<String> = self.kv().with_engine(0, |e| {
            running
                .iter()
                .filter(|(_, on_stream, _)| *on_stream)
                .flat_map(|(batch_id, _, reads)| {
                    reads
                        .iter()
                        .filter(|(owner, ..)| e.request(ReqId(*owner)).is_none())
                        .map(move |(owner, ..)| {
                            format!(
                                "request {owner} of batch {batch_id} left its seat before the sync"
                            )
                        })
                })
                .collect()
        });
        self.record(early);
        lock(&self.running).retain(|(_, on_stream, _)| !on_stream);
        *lock(&self.syncs) += 1;
    }

    fn syncs(&self) -> usize {
        *lock(&self.syncs)
    }

    /// Record every page a running batch reads that is free, cached, or held
    /// by a request other than the one that held it at launch.
    fn check(&self) {
        let running = lock(&self.running).clone();
        let found: Vec<String> = self.kv().with_engine(0, |e| {
            let mut found = Vec::new();
            for (batch_id, _, reads) in &running {
                for &(owner, leaf, page) in reads {
                    let taken = holders(e, leaf, page)
                        .into_iter()
                        .find(|&id| id != ReqId(owner));
                    if !is_active(e, leaf, page) || taken.is_some() {
                        found.push(format!(
                            "batch {batch_id} reads {leaf:?}/{page:?} of request {owner}: \
                             {:?}, held by {taken:?}",
                            e.pool().meta(leaf, page).state
                        ));
                    }
                }
            }
            found
        });
        self.record(found);
    }

    fn record(&self, found: Vec<String>) {
        let mut violations = lock(&self.violations);
        for v in found {
            if !violations.contains(&v) {
                violations.push(v);
            }
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().expect("poisoned")
}

/// Which launches and retires fail, by launch ordinal from 1 (a request's
/// first prefill is launch 1).
#[derive(Clone, Default)]
struct Script {
    /// Every row samples EOS in this batch.
    eos_at: Option<u64>,
    /// These launches fail after submitting their forward (fatal).
    failed_launches: Vec<u64>,
    /// This batch's retire fails with its forward still running.
    failed_retire: Option<u64>,
    /// Every prefill batch's retire fails with its forward still running.
    failed_prefill_retires: bool,
    /// An Ok launch returns before its forward reaches a stream.
    unsubmitted_launches: bool,
    /// Sample this token instead of [`TOKEN`] (a grammar row must sample a
    /// token its grammar admits).
    sample_token: Option<i64>,
    /// Every launch runs synchronously and says so, as the executor's
    /// fallback does for a batch its async path declines. Prefills too: an
    /// async prefill discovers the logits output the decode chain waits on,
    /// so an executor that declines decodes never chains a prefill either.
    synchronous_launches: bool,
}

struct ScriptedExecutor {
    device: Arc<Device>,
    script: Script,
    launches: u64,
    /// Ordinal of each launched batch, by batch id.
    ordinals: Vec<(u64, u64)>,
    /// Launch ordinal of every retire ATTEMPT, success or failure — a
    /// double retire or a retire of a failed launch shows here.
    retire_log: Arc<Mutex<Vec<u64>>>,
}

impl ScriptedExecutor {
    fn result(batch: &ReadyBatch, token: i64) -> ExecutionResult {
        ExecutionResult {
            sampled_tokens: batch
                .sequences
                .iter()
                .map(|_| smallvec![SampledToken::new(token)])
                .collect(),
            batch: batch.clone(),
            ..Default::default()
        }
    }

    fn ordinal(&self, batch_id: u64) -> Option<u64> {
        self.ordinals
            .iter()
            .find(|(id, _)| *id == batch_id)
            .map(|(_, ordinal)| *ordinal)
    }
}

impl ExecutorTrait for ScriptedExecutor {
    fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

    fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        Self::result(&batch, TOKEN)
    }

    fn launch(
        &mut self,
        _: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
        prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        self.launches += 1;
        let ordinal = self.launches;
        if self.script.failed_launches.contains(&ordinal) {
            self.device.submit(&batch, true);
            return Err(OverlapError("injected after submit".into()));
        }
        self.device
            .submit(&batch, !self.script.unsubmitted_launches);
        self.ordinals.push((batch.batch_id, ordinal));
        let token = match self.script.sample_token {
            Some(token) => token,
            None if self.script.eos_at == Some(ordinal) => EOS,
            None => TOKEN,
        };
        let result = Self::result(&batch, token);
        if self.script.synchronous_launches {
            // A synchronous forward builds each row from host state, a step
            // behind for a row whose step is still in flight.
            if let Some(prev) = prev {
                let carried: Vec<String> = batch
                    .sequences
                    .iter()
                    .filter(|seq| prev.batch.sequences.iter().any(|p| p.id == seq.id))
                    .map(|seq| {
                        format!(
                            "synchronous batch {} carries request {} of in-flight batch {}",
                            batch.batch_id, seq.id.0, prev.batch.batch_id
                        )
                    })
                    .collect();
                self.device.record(carried);
            }
            return Ok(LaunchedBatch::new(batch)
                .__retire_result(result)
                .mark_synchronous());
        }
        Ok(LaunchedBatch::new(batch).__retire_result(result))
    }

    fn retire(&mut self, _: &mut dyn RuntimeBridge, launched: LaunchedBatch) -> RetireResult {
        let batch_id = launched.batch.batch_id;
        if let Some(ordinal) = self.ordinal(batch_id) {
            lock(&self.retire_log).push(ordinal);
        }
        let failed = (self.script.failed_prefill_retires && !launched.batch.is_decode())
            || (self.script.failed_retire.is_some()
                && self.ordinal(batch_id) == self.script.failed_retire);
        if failed {
            self.device.reach_stream(batch_id);
            return Err(OverlapError("injected while running".into()));
        }
        self.device.finish(batch_id);
        launched
            .__take_retire_result()
            .ok_or_else(|| OverlapError("retire: nothing launched to retire".into()))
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
            sampler: SamplerCapabilities {
                grammar_masks: true,
                sampling_params: true,
                min_tokens_mask: false,
            },
            ..engine_core::ExecutorFacts::default()
        }
    }
}

struct DeviceBridge {
    device: Arc<Device>,
}

impl RuntimeBridge for DeviceBridge {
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
        TensorHandle::null()
    }
    fn create_view_at(&self, _: &TensorHandle, _: usize, _: &[i64], _: Dtype) -> TensorHandle {
        TensorHandle::null()
    }
    fn zero_tensor_range(&mut self, _: &TensorHandle, _: usize, _: usize) {}
    fn copy_tensor_range(
        &mut self,
        _: &TensorHandle,
        _: usize,
        _: &TensorHandle,
        _: usize,
        _: usize,
    ) {
    }
    fn copy_to_tensor(&mut self, _: &TensorHandle, _: &[u8]) {}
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
    fn synchronize_devices(&mut self) {
        self.device.synchronize();
    }
}

struct Run {
    engine: Engine,
    kv: Arc<UnifiedKvCache>,
    device: Arc<Device>,
    retire_log: Arc<Mutex<Vec<u64>>>,
}

/// Byte-level `tokenizer.json` spelling the vocabulary the grammar tests mask
/// over: `<pad>` at 0, `<eos>` at 1, then one byte token from 2 up. The engine
/// builds its grammar cache from the weights directory's tokenizer.
fn byte_vocab_weights_dir(tag: &str) -> std::path::PathBuf {
    // Unique per call: parallel tests in one binary share the pid, and
    // rewriting one tokenizer.json under another engine's read races.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "mach-overlap-error-grammar-{tag}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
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

/// A grammar forcing `PAD` for `steps` steps, so a request with a smaller
/// budget never reaches the accepting state where only EOS is allowed. The
/// wire frame `token_seq_spec` produces, spelled inline because the driver's
/// test deps do not include `formatspec-engine`.
fn pad_grammar(steps: usize) -> GrammarSpec {
    let elements: Vec<String> = (0..steps)
        .map(|_| r#"{"type":"token","token":0}"#.to_owned())
        .collect();
    GrammarSpec {
        grammar: format!(
            r#"{{"xgrammar":{{"schema_version":1,"tag":{{"type":"structural_tag","format":{{"type":"sequence","elements":[{}]}}}}}}}}"#,
            elements.join(",")
        ),
    }
}

impl Run {
    fn start(script: Script) -> Self {
        let model = ModelParams {
            name: "test/overlap-error-path".into(),
            kv_cache_configs: smallvec![KVCacheConfig {
                num_layers: 1,
                num_kv_heads: 1,
                head_dim: 64,
                ..Default::default()
            }],
            page_size: 16,
            vocab_size: 256,
            eos_token_ids: smallvec![EOS],
            ..Default::default()
        };
        let mut config = Config {
            max_batch_size: 4,
            max_seq_len: 256,
            overlap_enabled: true,
            ..Config::default()
        };
        config.weights_path = byte_vocab_weights_dir("error-path")
            .to_string_lossy()
            .into_owned();
        let kv = Arc::new(UnifiedKvCache::for_scheduler_test(&config, &model, 64));
        let device = Arc::new(Device::default());
        assert!(device.kv.set(Arc::clone(&kv)).is_ok());
        let retire_log = Arc::new(Mutex::new(Vec::new()));
        let mut engine = Engine::with_components(
            config,
            model,
            Box::new(DeviceBridge {
                device: Arc::clone(&device),
            }),
            Arc::clone(&kv),
        );
        engine.initialize(
            Some(Box::new(ScriptedExecutor {
                device: Arc::clone(&device),
                script,
                launches: 0,
                ordinals: Vec::new(),
                retire_log: Arc::clone(&retire_log),
            })),
            None,
        );
        assert!(
            engine
                .scheduler_mut()
                .expect("initialized")
                .grammar_backend_loaded(),
            "the fixture engine must load its grammar backend"
        );
        engine.run();
        Self {
            engine,
            kv,
            device,
            retire_log,
        }
    }

    fn submit(&self, max_new_tokens: usize) -> Arc<AsyncTokenStream> {
        self.engine
            .submit(Submission::text(&[7; 20], max_new_tokens, false))
            .expect("submit")
    }

    /// A grammar request whose forced tokens admit the scripted `PAD` samples.
    fn submit_grammar(&self, max_new_tokens: usize) -> Arc<AsyncTokenStream> {
        self.engine
            .submit(Submission {
                tokens: &[7; 20],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens,
                    ignore_eos: false,
                    grammar: Some(pad_grammar(max_new_tokens + 2)),
                    ..TextSubmit::default()
                }),
            })
            .expect("grammar submit")
    }

    /// How many retire attempts a launch ordinal saw.
    fn retire_attempts(&self, ordinal: u64) -> usize {
        lock(&self.retire_log)
            .iter()
            .filter(|&&o| o == ordinal)
            .count()
    }

    /// Stops the loop once `stream` ends and the pool holds nothing, as it
    /// should once the loop goes idle, and returns the violations the device
    /// saw and its syncs.
    fn finish(mut self, stream: &AsyncTokenStream) -> (Vec<String>, usize) {
        await_done(stream);
        assert!(
            self.await_released(),
            "{} pages stay held on an idle engine",
            self.held()
        );
        self.device.check();
        self.engine.shutdown();
        let violations = lock(&self.device.violations).clone();
        (violations, self.device.syncs())
    }

    /// Pages requests or leases hold.
    fn held(&self) -> u64 {
        self.kv.stats().leaves.iter().map(|l| l.active).sum()
    }

    fn await_released(&self) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while self.held() > 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        self.held() == 0
    }
}

fn await_done(stream: &AsyncTokenStream) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !stream.is_done() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(stream.is_done(), "the request never ended");
}

/// A prefill's retire fails on the tail drain: the row cannot decode while its
/// prefill is in flight, so nothing launched behind it. With nothing left in
/// flight, the next construct frees the abandoned row's leased pages, but only
/// if the loop forgot the failed launch: left on the books, it holds the
/// leases until some later batch retires, which an idle engine never runs.
#[test]
fn a_failed_tail_drain_returns_the_abandoned_pages_to_the_pool() {
    let run = Run::start(Script {
        failed_prefill_retires: true,
        ..Script::default()
    });
    let stream = run.submit(16);
    let (violations, syncs) = run.finish(&stream);
    assert!(
        matches!(stream.error(), Some(StreamError::ExecutionFailed(_))),
        "{:?}",
        stream.error(),
    );
    assert_eq!(violations, Vec::<String>::new());
    assert_eq!(syncs, 1);
}

/// A healthy run never syncs: the syncs are on error paths only.
#[test]
fn a_healthy_run_adds_no_device_sync() {
    let run = Run::start(Script::default());
    let stream = run.submit(6);
    let (violations, syncs) = run.finish(&stream);
    assert_eq!(stream.error(), None);
    assert_eq!(violations, Vec::<String>::new());
    assert_eq!(syncs, 0);
}

/// N's retire fails with its forward still running. Abandoning R leases its
/// pages and forgetting N lets the next flush free them, so the sync must come
/// before both.
#[test]
fn a_retire_that_fails_while_its_forward_runs_frees_nothing_it_reads() {
    let run = Run::start(Script {
        failed_retire: Some(2),
        ..Script::default()
    });
    let stream = run.submit(16);
    let (violations, syncs) = run.finish(&stream);
    assert!(
        matches!(stream.error(), Some(StreamError::ExecutionFailed(_))),
        "{:?}",
        stream.error(),
    );
    assert_eq!(violations, Vec::<String>::new());
    assert_eq!(syncs, 1);
}

/// N's retire fails while N+1, which re-dispatched R, has not reached a
/// stream, so the sync does not cover N+1. R's pages stay safe only if
/// failing N retires N's step alone: N+1 then keeps them leased until it
/// retires.
#[test]
fn a_failed_retire_keeps_what_an_unsubmitted_launch_reads_leased() {
    let run = Run::start(Script {
        failed_retire: Some(2),
        unsubmitted_launches: true,
        ..Script::default()
    });
    let stream = run.submit(16);
    let (violations, syncs) = run.finish(&stream);
    assert!(
        matches!(stream.error(), Some(StreamError::ExecutionFailed(_))),
        "{:?}",
        stream.error(),
    );
    assert_eq!(violations, Vec::<String>::new());
    assert_eq!(syncs, 1);
}

/// A step the executor runs synchronously (`mark_synchronous`) leaves no
/// device output to feed its rows from. The driver tells the scheduler, which
/// holds those rows for the commit, so no launch carries a row of the
/// synchronous step still in flight, and the run completes.
#[test]
fn a_synchronous_launch_holds_its_rows_for_the_commit() {
    let run = Run::start(Script {
        synchronous_launches: true,
        ..Script::default()
    });
    let streams: Vec<_> = (0..2).map(|_| run.submit(6)).collect();
    await_done(&streams[0]);
    let (violations, syncs) = run.finish(&streams[1]);
    for stream in &streams {
        assert_eq!(stream.error(), None);
        assert_eq!(stream.drain_all().len(), 6);
    }
    assert_eq!(violations, Vec::<String>::new());
    assert_eq!(syncs, 0);
}

// ---- Canonical-first grammar error paths ----------------------------------

/// A grammar row's decode retire fails AT the canonical drain (the grammar
/// turn's own retire, not a pipelined one behind a successor). The row must
/// fail once — one retire attempt, no advance, the prefill's committed token
/// delivered and nothing after — and the loop must keep serving later plain
/// requests, so the failed drain left nothing in flight.
#[test]
fn a_failed_retire_on_the_grammar_drain_fails_the_row_once() {
    let run = Run::start(Script {
        sample_token: Some(PAD),
        failed_retire: Some(2),
        ..Script::default()
    });
    let stream = run.submit_grammar(6);
    await_done(&stream);
    let next = run.submit(4);
    let failed_drain_retires = run.retire_attempts(2);
    let prefill_retires = run.retire_attempts(1);
    let (violations, syncs) = run.finish(&next);

    assert!(
        matches!(stream.error(), Some(StreamError::ExecutionFailed(_))),
        "{:?}",
        stream.error(),
    );
    // Only the prefill's token was committed before the failed decode retire.
    assert_eq!(stream.drain_all(), [PAD]);
    assert_eq!(next.error(), None, "a later plain request must still serve");
    assert_eq!(violations, Vec::<String>::new());
    assert_eq!(syncs, 1);
    assert_eq!(
        failed_drain_retires, 1,
        "the failed drain retire must be attempted exactly once"
    );
    assert_eq!(
        prefill_retires, 1,
        "the prefill's canonical commit must not retire twice"
    );
}

/// A launch error is fatal: the loop logs it and exits the process, as the
/// runtime bridge does for every CUDA and runtime failure, with nothing rolled
/// back or retried. The engine runs in a child process, since the exit takes
/// the test binary with it; the parent reads the child's log to tell this exit
/// from any other.
#[test]
fn a_launch_error_exits_the_process() {
    const CHILD: &str = "MACH_FATAL_LAUNCH_CHILD";
    if std::env::var_os(CHILD).is_some() {
        tracing_subscriber::fmt()
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .init();
        let run = Run::start(Script {
            failed_launches: vec![3],
            ..Script::default()
        });
        let stream = run.submit(16);
        await_done(&stream);
        panic!("the failed launch did not exit the process");
    }
    let child = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args(["--exact", "a_launch_error_exits_the_process", "--nocapture"])
        .env(CHILD, "1")
        .output()
        .expect("spawn the child test");
    let log = String::from_utf8_lossy(&child.stderr);
    assert_eq!(child.status.code(), Some(1), "{}\n{log}", child.status);
    assert!(
        log.contains("overlap launch error: injected after submit"),
        "{log}"
    );
}
