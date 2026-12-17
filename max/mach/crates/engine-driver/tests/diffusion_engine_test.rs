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
//! Engine-level diffusion wiring, no GPU and no MEF: boot validation, the
//! `submit_image` admission wall, step-index streaming through the plain
//! loop, and image pickup through the executor's output store.

#![allow(clippy::disallowed_types, reason = "registry boot fixtures")]

use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
    sync::{Arc, Mutex},
};

use engine_core::{
    BundleDeviceApi, BundleDevices, BundleEncoding, BundleGeometry, BundleManifest, BundleSchedule,
    Config, DiffusionOutputStore, DiffusionParams, DiffusionRequestError, Dtype, EngineError,
    GeneratedImage, ModelParams, RequestId, SampledToken, SamplerCapabilities, Submission,
    SubmitKind,
    capi_handle::{CompiledModelHandle, ModelHandle, TensorHandle, TensorMapHandle},
    ready_batch::{ExecutionResult, ReadyBatch},
    traits::{Executor as ExecutorTrait, RuntimeBridge},
};
use engine_driver::Engine;
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy};
use smallvec::{SmallVec, smallvec};

/// `(seed, guidance)` per job the fake executor observed.
type JobsSeen = Arc<Mutex<Vec<(u64, f32)>>>;

// ---- Fakes ------------------------------------------------------------------

/// Bridge stub: diffusion boots touch no GPU in these tests, so only the
/// initialize path and the trivially-answerable queries are wired.
struct FakeRuntimeBridge;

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
        unimplemented!()
    }
    fn copy_tensor_range(
        &mut self,
        _: &TensorHandle,
        _: usize,
        _: &TensorHandle,
        _: usize,
        _: usize,
    ) {
        unimplemented!()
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
        0
    }
    fn free_gpu_memory_bytes(&self) -> usize {
        0
    }
}

/// Executor standing in for the diffusion interpreter: each `execute` row
/// answers the row's next step index, and the final step inserts the finished
/// image into the shared output store — the same observable contract the real
/// stage interpreter honors.
struct FakeDiffusionExecutor {
    store: Arc<DiffusionOutputStore>,
    step_counters: HashMap<RequestId, u32>,
    jobs_seen: JobsSeen,
}

impl FakeDiffusionExecutor {
    fn new() -> (Self, Arc<DiffusionOutputStore>, JobsSeen) {
        let store = Arc::new(DiffusionOutputStore::new(1));
        let jobs_seen = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                store: Arc::clone(&store),
                step_counters: HashMap::new(),
                jobs_seen: Arc::clone(&jobs_seen),
            },
            store,
            jobs_seen,
        )
    }
}

impl ExecutorTrait for FakeDiffusionExecutor {
    fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

    fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        let mut sampled: SmallVec<[SmallVec<[SampledToken; 4]>; 32]> = SmallVec::new();
        for seq in &batch.sequences {
            let job = seq
                .diffusion
                .as_ref()
                .expect("every row of a diffusion engine carries a job");
            let step = self.step_counters.entry(seq.id).or_insert(0);
            if *step == 0 {
                self.jobs_seen
                    .lock()
                    .expect("jobs_seen poisoned")
                    .push((job.seed, job.guidance));
            }
            sampled.push(smallvec![SampledToken::from_index(*step as usize)]);
            *step += 1;
            if *step == job.num_denoise_steps {
                self.store.insert(
                    seq.id,
                    GeneratedImage {
                        rgb8: vec![0xAB; 12],
                        width: 2,
                        height: 2,
                        seed: job.seed,
                    },
                );
            }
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
            sampler: SamplerCapabilities::none(),
            diffusion_outputs: Some(Arc::clone(&self.store)),
            ..engine_core::ExecutorFacts::default()
        }
    }
}

// ---- Fixtures ---------------------------------------------------------------

const WIDTH: u32 = 512;
const HEIGHT: u32 = 512;
const MAX_PROMPT: u32 = 64;
const DEFAULT_GUIDANCE: f32 = 3.5;

fn bundle_params() -> DiffusionParams {
    DiffusionParams {
        bundle_dir: PathBuf::from("/bundles/test"),
        manifest: BundleManifest {
            schema_version: 1,
            model_id: "flux2-klein-test".into(),
            stages: vec![],
            geometry: BundleGeometry {
                width: WIDTH,
                height: HEIGHT,
                batch_size: 1,
                max_prompt_tokens: MAX_PROMPT,
                latent_shape: Some(vec![1, 16, 32, 32]),
                pad_token_id: 0,
                vocab_size: 1000,
                audio_video: None,
            },
            schedule: BundleSchedule {
                default_steps: 4,
                min_steps: 1,
                max_steps: 8,
                default_guidance: DEFAULT_GUIDANCE,
                use_empirical_mu: true,
                shift_terminal: None,
                shift_streams: None,
            },
            output: None,
            host_plan: None,
            image_presentation: None,
            image_preprocess: None,
            encoding: BundleEncoding::Bf16,
            devices: BundleDevices {
                api: BundleDeviceApi::host(),
                ordinals: vec![0],
            },
        },
    }
}

/// An empty stage list would fail `DiffusionParams::validate`; these tests
/// exercise the driver seam, so give the manifest one well-formed stage.
fn bundle_params_with_stage() -> DiffusionParams {
    let mut p = bundle_params();
    p.manifest.stages = vec![engine_core::StageManifest {
        name: "denoise".into(),
        placement: engine_core::StagePlacement::Primary,
        mef: Some("denoise.mef".into()),
        mef_sha256: Some("0".repeat(64)),
        weights: Some("denoise.safetensors".into()),
        external_weights: vec![],
        inputs: vec![],
        outputs: vec!["latents".into()],
        output_streams: BTreeMap::new(),
    }];
    p
}

fn diffusion_config() -> Config {
    let params = bundle_params_with_stage();
    let g = &params.manifest.geometry;
    let s = &params.manifest.schedule;
    Config {
        max_batch_size: 1,
        max_seq_len: (g.max_prompt_tokens + s.max_steps + 1) as usize,
        device_memory_utilization: 0.0,
        diffusion: Some(params),
        ..Config::default()
    }
}

fn kvless_model() -> ModelParams {
    ModelParams {
        name: "flux2-klein-test".into(),
        kv_cache_configs: smallvec![],
        vocab_size: 1000,
        eos_token_ids: smallvec![],
        ..ModelParams::default()
    }
}

fn diffusion_policy() -> DefaultSchedulingPolicy {
    DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: false,
        enable_in_flight_batching: false,
        ring_prefill_width: 0,
        ..Default::default()
    })
}

fn diffusion_engine() -> (Engine, JobsSeen) {
    let mut engine = engine_with(
        diffusion_config(),
        kvless_model(),
        Box::new(FakeRuntimeBridge),
    );
    let (exec, _store, jobs_seen) = FakeDiffusionExecutor::new();
    engine.initialize(Some(Box::new(exec)), Some(diffusion_policy()));
    (engine, jobs_seen)
}

/// Drive `step()` until `stream` completes, bounded so a stall fails loudly.
fn run_to_done(engine: &mut Engine, stream: &engine_core::AsyncTokenStream) -> Vec<i64> {
    let mut tokens = Vec::new();
    for _ in 0..64 {
        engine.step();
        while let Some(tok) = stream.try_pop() {
            tokens.push(tok);
        }
        if stream.is_done() {
            return tokens;
        }
    }
    panic!("stream did not complete within the step bound");
}

// ---- Tests ------------------------------------------------------------------

/// A text-to-image submission with no tracker or conditioning.
fn image(
    tokens: &[i64],
    width: u32,
    height: u32,
    num_denoise_steps: u32,
    seed: Option<u64>,
    guidance: Option<f32>,
) -> Submission<'_> {
    Submission {
        tokens,
        tracker: None,
        kind: SubmitKind::Image {
            width,
            height,
            num_denoise_steps,
            seed,
            guidance,
            conditioning_images: Arc::default(),
        },
    }
}

#[test]
fn submit_image_streams_steps_and_lands_the_image() {
    let (mut engine, _) = diffusion_engine();
    let stream = engine
        .submit(Submission {
            tokens: &[1, 2, 3],
            tracker: None,
            kind: SubmitKind::Image {
                width: WIDTH,
                height: HEIGHT,
                num_denoise_steps: 4,
                seed: Some(99),
                guidance: Some(5.0),
                conditioning_images: Arc::default(),
            },
        })
        .expect("in-bounds image request admits");
    let id = stream.id();

    let tokens = run_to_done(&mut engine, &stream);
    assert_eq!(tokens, vec![0, 1, 2, 3], "one step index per denoise step");
    assert!(stream.error().is_none());

    let image = engine
        .take_generated_image(id)
        .expect("finished image awaits pickup");
    assert_eq!((image.width, image.height), (2, 2));
    assert_eq!(image.seed, 99, "the request's seed is reported back");
    assert!(
        engine.take_generated_image(id).is_none(),
        "take removes the entry",
    );
    assert_eq!(engine.free_kv_pages(), 0, "KV-less end to end");
}

#[test]
fn omitted_seed_and_guidance_resolve_to_engine_and_bundle_defaults() {
    let (mut engine, jobs_seen) = diffusion_engine();
    let stream = engine
        .submit(image(&[1], WIDTH, HEIGHT, 2, None, None))
        .expect("defaults admit");
    let id = stream.id();
    run_to_done(&mut engine, &stream);

    let recorded = jobs_seen.lock().expect("jobs_seen poisoned");
    assert_eq!(recorded.len(), 1);
    let (seed, guidance) = recorded[0];
    assert!(guidance == DEFAULT_GUIDANCE, "bundle default guidance");
    assert_eq!(
        engine.take_generated_image(id).expect("image landed").seed,
        seed,
        "whatever default the engine picked is the one reported back",
    );
}

#[test]
fn out_of_bounds_image_requests_are_rejected_before_admission() {
    let (engine, _) = diffusion_engine();
    assert_eq!(
        engine
            .submit(image(&[1], 1024, 768, 4, None, None))
            .unwrap_err(),
        EngineError::InvalidDiffusion(DiffusionRequestError::GeometryMismatch {
            requested_width: 1024,
            requested_height: 768,
            bundle_width: WIDTH,
            bundle_height: HEIGHT,
        }),
    );
    assert_eq!(
        engine
            .submit(image(&[1], WIDTH, HEIGHT, 9, None, None))
            .unwrap_err(),
        EngineError::InvalidDiffusion(DiffusionRequestError::StepsOutOfBounds {
            num_denoise_steps: 9,
            min_steps: 1,
            max_steps: 8,
        }),
    );
    let long_prompt = vec![1i64; MAX_PROMPT as usize + 1];
    assert_eq!(
        engine
            .submit(image(&long_prompt, WIDTH, HEIGHT, 4, None, None))
            .unwrap_err(),
        EngineError::InvalidDiffusion(DiffusionRequestError::PromptTooLong {
            prompt_tokens: MAX_PROMPT as usize + 1,
            max_prompt_tokens: MAX_PROMPT,
            image_block_rows: 0,
        }),
    );
    // Protobuf floats admit NaN/inf; forwarded, they would poison the
    // guidance scalar under a green status.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            engine
                .submit(image(&[1], WIDTH, HEIGHT, 4, None, Some(bad)))
                .unwrap_err(),
            EngineError::InvalidDiffusion(DiffusionRequestError::NonFiniteGuidance),
        );
    }
}

#[test]
fn token_engine_rejects_image_requests() {
    let mut engine = engine_with(
        Config {
            max_batch_size: 1,
            max_seq_len: 64,
            ..Config::default()
        },
        ModelParams::default(),
        Box::new(FakeRuntimeBridge),
    );
    let (exec, _, _) = FakeDiffusionExecutor::new();
    engine.initialize(Some(Box::new(exec)), None);
    assert_eq!(
        engine
            .submit(image(&[1], WIDTH, HEIGHT, 4, None, None))
            .unwrap_err(),
        EngineError::DiffusionNotSupported,
    );
}

#[test]
#[should_panic(expected = "diffusion output store")]
fn diffusion_mode_without_a_store_fails_initialize() {
    /// An executor that forgot the store: the boot must fail rather than
    /// serve requests whose images could never be collected.
    struct StorelessExecutor;
    impl ExecutorTrait for StorelessExecutor {
        fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}
        fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
            ExecutionResult {
                batch,
                ..Default::default()
            }
        }
        fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}
        fn shutdown(&mut self) {}
        fn graph_captured_count(&self) -> usize {
            0
        }
    }

    let mut engine = engine_with(
        diffusion_config(),
        kvless_model(),
        Box::new(FakeRuntimeBridge),
    );
    engine.initialize(Some(Box::new(StorelessExecutor)), Some(diffusion_policy()));
}

#[test]
#[should_panic(expected = "without chunked prefill")]
fn diffusion_mode_rejects_a_chunking_policy() {
    let mut engine = engine_with(
        diffusion_config(),
        kvless_model(),
        Box::new(FakeRuntimeBridge),
    );
    let (exec, _, _) = FakeDiffusionExecutor::new();
    // The stock default policy chunks prefills; the diffusion boot
    // must refuse it rather than split a text encode across steps.
    engine.initialize(Some(Box::new(exec)), None);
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
