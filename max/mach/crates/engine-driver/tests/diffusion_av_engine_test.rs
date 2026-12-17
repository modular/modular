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
//! Engine-level audio-video (schema v2) serving over the fake bridge:
//! `submit_audio_video` admission, one clip through the engine loop and the
//! real `AvDiffusionExecutor`, and `take_generated_audio_video` pickup.
//! Run with Cargo or the Bazel `diffusion_av_engine_test` target.

#![allow(clippy::cast_precision_loss)]
#![allow(clippy::disallowed_types, reason = "registry boot fixtures")]

use std::{
    collections::BTreeMap,
    fs,
    sync::{Arc, Mutex},
};

use engine_core::{
    AudioVideoOutputStore, BundleManifest, ConditionError, ConditionKind, ConditionRole, Config,
    DiffusionCondition, DiffusionParams, DiffusionRequestError, Dtype, EngineError, EngineHandle,
    ExecutionResult, Executor, ImagePresentation, ModelParams, ReadyBatch, RuntimeBridge,
    StreamError, Submission, SubmitKind,
    test_util::{FakeBridge, FakeTensorMeta},
};
use engine_driver::Engine;
use engine_rt::{AvDiffusionExecutor, AvEncodeInput, AvEncoder};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy};
use smallvec::smallvec;

const NUM_STEPS: u32 = 3;
const DURATION_S: f64 = 4.0;
/// 4 s: 107 frames, 32 video latents, 178 audio latents.
const FRAMES: usize = 107;
const LATENT_T: usize = 32;
const AUDIO_T: usize = 178;
const SAMPLES_PER_LATENT: usize = 4;
const VIDEO_ROWS: usize = LATENT_T;
const VIDEO_COLS: usize = 4;
const AUDIO_ROWS: usize = 2 * AUDIO_T;
const AUDIO_COLS: usize = 2;
/// 2 latents at stride 16: one 32x32 tile.
const SIDE: usize = 32;
const PIXELS: usize = SIDE * SIDE;
const MAX_PROMPT: u32 = 16;
const PROMPT: [i64; 5] = [11, 12, 13, 14, 15];

// Sentinel ids the fake answers `get_tensor_from_map` with.
const ENCODER_OUT: u32 = 50_000;
const PRED_VIDEO: u32 = 50_100;
const PRED_AUDIO: u32 = 50_200;
const NEXT_VIDEO: u32 = 50_300;
const NEXT_AUDIO: u32 = 50_400;
const PCM: u32 = 50_500;
const FRAMES_OUT: u32 = 50_600;
const TAIL_OUT: u32 = 50_601;
const TAIL_FRAMES_OUT: u32 = 50_602;

// The tiny schema v2 bundle of engine-rt's
// `diffusion_av_executor_fake_bridge_test`.
#[allow(
    clippy::too_many_lines,
    reason = "one literal schema v2 manifest: five stages and the host plan"
)]
fn manifest_json(vae_placeholder: bool) -> String {
    let vae_artifact = if vae_placeholder {
        String::new()
    } else {
        r#""mef": "vae_decode.mef", "mef_sha256": "HASH", "weights": "vae_decode.weights.safetensors","#
            .to_string()
    };
    r#"{
  "schema_version": 2,
  "model_id": "mach-tiny-av",
  "stages": [
    {
      "name": "h3_text_encoder",
      "placement": "primary",
      "mef": "h3_text_encoder.mef", "mef_sha256": "HASH", "weights": "h3_text_encoder.weights.safetensors",
      "inputs": [
        {"name": "token_ids", "kind": "token_ids", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "attention_bias", "kind": "attention_mask", "dtype": "float32", "shape": [1, 1, -1, -1], "host": false},
        {"name": "position_ids", "kind": "mrope_position_ids", "dtype": "int64", "shape": [3, -1], "host": true},
        {"name": "image_embeds", "kind": "image_embeds", "dtype": "float32", "shape": [-1, 8], "host": false},
        {"name": "image_token_indices", "kind": "image_token_index", "dtype": "int32", "shape": [-1], "host": false},
        {"name": "deepstack_embeds_0", "kind": "deepstack_embeds", "dtype": "float32", "shape": [-1, 8], "host": false}
      ],
      "outputs": ["output0"]
    },
    {
      "name": "denoise_compute",
      "placement": "primary",
      "mef": "denoise_compute.mef", "mef_sha256": "HASH", "weights": "denoise_compute.weights.safetensors",
      "inputs": [
        {"name": "video_rows", "kind": "video_img_rows", "dtype": "float32", "shape": [-1, 4], "host": false},
        {"name": "audio_rows", "kind": "audio_latents", "dtype": "float32", "shape": [-1, 2], "host": false},
        {"name": "prompt_embeds", "kind": "text_embeds", "dtype": "float32", "shape": [-1, 8], "host": false},
        {"name": "row_source", "kind": "row_source", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "rope_cos", "kind": "rope_cos", "dtype": "float32", "shape": [-1, 48], "host": false},
        {"name": "rope_sin", "kind": "rope_sin", "dtype": "float32", "shape": [-1, 48], "host": false},
        {"name": "combined_indices", "kind": "adaln_index", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "inverse_indices", "kind": "timestep_index", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "timesteps", "kind": "timestep_table", "dtype": "float32", "shape": [-1], "host": false},
        {"name": "cu_seqlens", "kind": "cu_seqlens", "dtype": "uint32", "shape": [-1], "host": false},
        {"name": "max_seq_len", "kind": "max_seq_len", "dtype": "uint32", "shape": [1], "host": true},
        {"name": "video_target_rows", "kind": "video_target_rows", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "audio_rows_index", "kind": "audio_row_index", "dtype": "int64", "shape": [-1], "host": false}
      ],
      "outputs": ["output0", "output1"]
    },
    {
      "name": "denoise_predict",
      "placement": "primary",
      "mef": "denoise_predict.mef", "mef_sha256": "HASH", "weights": "denoise_predict.weights.safetensors",
      "inputs": [
        {"name": "latents_video", "kind": "video_latents", "dtype": "float32", "shape": [-1, 4], "host": false},
        {"name": "latents_audio", "kind": "audio_latents", "dtype": "float32", "shape": [-1, 2], "host": false},
        {"name": "pred_video", "kind": "prev_output", "dtype": "float32", "shape": [-1, 4], "host": false,
         "source": {"stage": "denoise_compute", "output": "output0"}},
        {"name": "pred_audio", "kind": "prev_output", "dtype": "float32", "shape": [-1, 2], "host": false,
         "source": {"stage": "denoise_compute", "output": "output1"}},
        {"name": "timestep_video", "kind": "video_timestep", "dtype": "float32", "shape": [1], "host": false},
        {"name": "timestep_audio", "kind": "audio_timestep", "dtype": "float32", "shape": [1], "host": false},
        {"name": "sigma_ratio_video", "kind": "video_sigma_ratio", "dtype": "float32", "shape": [1], "host": false},
        {"name": "sigma_ratio_audio", "kind": "audio_sigma_ratio", "dtype": "float32", "shape": [1], "host": false}
      ],
      "outputs": ["output0", "output1"],
      "output_streams": {"output0": "video", "output1": "audio"}
    },
    {
      "name": "vae_decode",
      "placement": "primary",
      VAE_ARTIFACT
      "inputs": [
        {"name": "latents", "kind": "video_latents", "dtype": "float32", "shape": [1, 1, 7, -1, -1], "host": false},
        {"name": "tile_rows", "kind": "vae_tile_rows", "dtype": "int64", "shape": [-1, -1], "host": false},
        {"name": "tile_cols", "kind": "vae_tile_cols", "dtype": "int64", "shape": [-1, -1], "host": false},
        {"name": "rope_cos", "kind": "vae_rope_cos", "dtype": "float32", "shape": [-1, 6], "host": false},
        {"name": "rope_sin", "kind": "vae_rope_sin", "dtype": "float32", "shape": [-1, 6], "host": false},
        {"name": "row_c", "kind": "vae_row_c", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "row_u", "kind": "vae_row_u", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "col_c", "kind": "vae_col_c", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "col_l", "kind": "vae_col_l", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "wy", "kind": "vae_wy", "dtype": "float32", "shape": [-1], "host": false},
        {"name": "wx", "kind": "vae_wx", "dtype": "float32", "shape": [-1], "host": false},
        {"name": "prev_tail", "kind": "vae_prev_tail", "dtype": "float32", "shape": [1, 3, 5, -1, -1], "host": false},
        {"name": "temporal_ramp", "kind": "vae_temporal_ramp", "dtype": "float32", "shape": [5], "host": false}
      ],
      "outputs": ["output0", "output1", "output2"],
      "output_streams": {"output0": "video"}
    },
    {
      "name": "audio_vae_decode",
      "placement": "primary",
      "mef": "audio_vae_decode.mef", "mef_sha256": "HASH", "weights": "audio_vae_decode.weights.safetensors",
      "inputs": [
        {"name": "latents", "kind": "audio_latents", "dtype": "float32", "shape": [2, 2, -1], "host": false}
      ],
      "outputs": ["output0"],
      "output_streams": {"output0": "audio"}
    }
  ],
  "geometry": {
    "width": 32, "height": 32, "batch_size": 1, "max_prompt_tokens": 16,
    "pad_token_id": 0, "vocab_size": 100,
    "audio_video": {
      "min_duration_s": 4.0, "max_duration_s": 15.0,
      "video": {"dtype": "float32", "latent_shape": [1, -1, 2, 2], "state_shape": [-1, 4],
                "next_state": {"stage": "denoise_predict", "output": "output0"}},
      "audio": {"dtype": "float32", "latent_shape": [2, 2, -1], "state_shape": [-1, 2],
                "next_state": {"stage": "denoise_predict", "output": "output1"}}
    }
  },
  "schedule": {
    "default_steps": 3, "min_steps": 1, "max_steps": 8, "default_guidance": 0.0,
    "use_empirical_mu": false, "shift_terminal": null,
    "shift_streams": [{"name": "video", "shift": 12.0}, {"name": "audio", "shift": 3.0}]
  },
  "output": {
    "video": {"source": {"stage": "vae_decode", "output": "output0"}, "format": "f32_unit_bcthw", "fps": 24},
    "audio": {"source": {"stage": "audio_vae_decode", "output": "output0"}, "format": "f32_planar",
              "sample_rate": 160, "samples_per_latent": 4},
    "container": "mp4"
  },
  "host_plan": {
    "dit_rope_theta": 10000.0,
    "imgvid_cond_noise_aug": 0.999,
    "vae": {"clip_frames": 17, "token_drop": 3, "temporal_stride": 4, "spatial_stride": 16,
            "tile_px": 256, "tile_overlap_min_px": 64, "rope_dim": 6, "rope_theta": 100.0,
            "suffix_tokens": 5}
  },
  "encoding": "bf16",
  "devices": {"api": "cuda", "ordinals": [0]}
}"#
    .replace("VAE_ARTIFACT", &vae_artifact)
    .replace("HASH", &"0".repeat(64))
}

const STAGES: [&str; 5] = [
    "h3_text_encoder",
    "denoise_compute",
    "denoise_predict",
    "vae_decode",
    "audio_vae_decode",
];

fn params(tag: &str, vae_placeholder: bool) -> DiffusionParams {
    let dir =
        std::env::temp_dir().join(format!("mach-av-engine-test-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create bundle dir");
    let mut empty = Vec::new();
    empty.extend_from_slice(&2u64.to_le_bytes());
    empty.extend_from_slice(b"{}");
    for stage in STAGES {
        fs::write(dir.join(format!("{stage}.weights.safetensors")), &empty)
            .expect("write empty weights");
    }
    let manifest: BundleManifest =
        serde_json::from_str(&manifest_json(vae_placeholder)).expect("tiny v2 manifest parses");
    DiffusionParams {
        bundle_dir: dir,
        manifest,
    }
}

fn f32_meta(bridge: &FakeBridge, id: u32, values: &[f32]) {
    bridge.set_tensor_meta(
        id,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: values.len(),
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        },
    );
}

fn ramp(n: usize) -> Vec<f32> {
    (0..n).map(|i| i as f32).collect()
}

/// Queues the map answers in dispatch order and the host readbacks: the
/// last step's next states, the PCM, and one frame block every window shares.
fn scripted_bridge(skip_video: bool) -> FakeBridge {
    let bridge = FakeBridge::new().with_execute_recording();
    queue_clip(&bridge, skip_video);
    bridge
}

fn queue_clip(bridge: &FakeBridge, skip_video: bool) {
    bridge.queue_map_lookup("output0", ENCODER_OUT);
    for step in 0..NUM_STEPS {
        bridge.queue_map_lookup("output0", PRED_VIDEO + step);
        bridge.queue_map_lookup("output1", PRED_AUDIO + step);
        bridge.queue_map_lookup("output0", NEXT_VIDEO + step);
        bridge.queue_map_lookup("output1", NEXT_AUDIO + step);
    }
    bridge.queue_map_lookup("output0", PCM);
    let last = NEXT_VIDEO + NUM_STEPS - 1;
    f32_meta(bridge, last, &ramp(VIDEO_ROWS * VIDEO_COLS));
    let last = NEXT_AUDIO + NUM_STEPS - 1;
    f32_meta(bridge, last, &ramp(AUDIO_ROWS * AUDIO_COLS));
    f32_meta(bridge, PCM, &ramp(2 * AUDIO_T * SAMPLES_PER_LATENT));
    if !skip_video {
        // The fixture's 32 latents decode in six temporal windows.
        for _ in 0..6 {
            bridge.queue_map_lookup("output0", FRAMES_OUT);
            bridge.queue_map_lookup("output1", TAIL_OUT);
            bridge.queue_map_lookup("output2", TAIL_FRAMES_OUT);
        }
        let block: Vec<f32> = (0..3)
            .flat_map(|c| std::iter::repeat_n(c as f32 / 2.0, 17 * PIXELS))
            .collect();
        f32_meta(bridge, FRAMES_OUT, &block);
        f32_meta(bridge, TAIL_FRAMES_OUT, &vec![1.0; 3 * 5 * PIXELS]);
    }
}

type Recorded = Arc<Mutex<Vec<AvEncodeInput>>>;

fn recorder() -> (AvEncoder, Recorded) {
    let seen: Recorded = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let encoder: AvEncoder = Box::new(move |input| {
        sink.lock().expect("recorder").push(input);
        Ok(b"MP4".to_vec())
    });
    (encoder, seen)
}

/// The config `h3_av_e2e` boots a bundle with.
fn av_config(params: DiffusionParams) -> Config {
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
        name: "mach-tiny-av".into(),
        kv_cache_configs: smallvec![],
        vocab_size: 100,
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

fn engine_with(config: Config, model: ModelParams, rt: FakeBridge) -> Engine {
    let kv = Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &config, &model, 64,
    ));
    Engine::with_components(config, model, Box::new(rt), kv)
}

/// An engine serving the tiny bundle through the real executor.
fn av_engine(tag: &str, vae_placeholder: bool, skip_video: bool) -> (Engine, Recorded) {
    let params = params(tag, vae_placeholder);
    let (encoder, seen) = recorder();
    let exec = AvDiffusionExecutor::new(params.clone(), encoder).expect("tiny bundle boots");
    let mut engine = engine_with(
        av_config(params),
        kvless_model(),
        scripted_bridge(skip_video),
    );
    engine.initialize(Some(Box::new(exec)), Some(diffusion_policy()));
    (engine, seen)
}

/// Drive `step()` until `stream` completes, bounded so a stall fails loudly.
/// An audio-video submission with no tracker.
fn clip(
    tokens: &[i64],
    duration_s: f64,
    num_denoise_steps: u32,
    seed: Option<u64>,
    conditions: Vec<DiffusionCondition>,
    skip_video: bool,
) -> Submission<'_> {
    Submission {
        tokens,
        tracker: None,
        kind: SubmitKind::AudioVideo {
            duration_s,
            num_denoise_steps,
            seed,
            conditions,
            skip_video,
        },
    }
}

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

#[test]
fn a_clip_streams_its_steps_and_lands_frames_and_pcm() {
    let (mut engine, seen) = av_engine("clip", false, false);
    let stream = engine
        .submit(clip(
            &PROMPT,
            DURATION_S,
            NUM_STEPS,
            Some(7),
            Vec::new(),
            false,
        ))
        .expect("in-bounds request admits");
    let id = stream.id();
    assert_eq!(
        run_to_done(&mut engine, &stream),
        [0, 1, 2],
        "one step index per denoise step"
    );
    assert!(stream.error().is_none());

    let clip = engine
        .take_generated_audio_video(id)
        .expect("the finished clip awaits pickup");
    assert_eq!(clip.container.as_deref(), Some(&b"MP4"[..]));
    assert_eq!(clip.frames as usize, FRAMES);
    assert_eq!((clip.width, clip.height, clip.fps), (32, 32, 24));
    assert_eq!((clip.audio_sample_rate, clip.audio_channels), (160, 2));
    assert_eq!(clip.pcm_planar.len(), 2 * AUDIO_T * SAMPLES_PER_LATENT);
    assert_eq!(clip.seed, 7);
    assert!(
        engine.take_generated_audio_video(id).is_none(),
        "take removes the entry"
    );

    let seen = seen.lock().expect("recorder");
    assert_eq!(seen.len(), 1, "the encoder muxes the clip once");
    let input = &seen[0];
    assert_eq!(input.frames.len(), FRAMES);
    assert!(input.frames.iter().all(|f| f.len() == 3 * PIXELS));
    assert_eq!(
        input.pcm_interleaved.len(),
        2 * AUDIO_T * SAMPLES_PER_LATENT
    );
    assert_eq!((input.width, input.height, input.fps), (32, 32, 24));
    assert_eq!((input.sample_rate, input.channels), (160, 2));
}

#[test]
fn skip_video_serves_the_audio_on_a_placeholder_video_decode() {
    let (mut engine, seen) = av_engine("skip", true, true);
    let stream = engine
        .submit(clip(
            &PROMPT,
            DURATION_S,
            NUM_STEPS,
            Some(3),
            Vec::new(),
            true,
        ))
        .expect("an audio-only request admits");
    let id = stream.id();
    assert_eq!(run_to_done(&mut engine, &stream), [0, 1, 2]);
    let clip = engine
        .take_generated_audio_video(id)
        .expect("the audio lands");
    assert!(clip.container.is_none(), "no container without video");
    assert_eq!(clip.pcm_planar.len(), 2 * AUDIO_T * SAMPLES_PER_LATENT);
    assert!(seen.lock().expect("recorder").is_empty(), "no mux");
}

#[test]
fn out_of_bounds_requests_are_rejected_before_admission() {
    let (engine, _) = av_engine("bounds", true, true);
    let invalid = EngineError::InvalidDiffusion;
    let too_long = vec![1; MAX_PROMPT as usize + 1];
    assert_eq!(
        engine
            .submit(clip(&too_long, DURATION_S, 3, None, Vec::new(), true))
            .unwrap_err(),
        invalid(DiffusionRequestError::PromptTooLong {
            prompt_tokens: MAX_PROMPT as usize + 1,
            max_prompt_tokens: MAX_PROMPT,
            image_block_rows: 0,
        }),
    );
    assert_eq!(
        engine
            .submit(clip(&[], DURATION_S, 3, None, Vec::new(), true))
            .unwrap_err(),
        invalid(DiffusionRequestError::EmptyPrompt),
    );
    assert_eq!(
        engine
            .submit(clip(&PROMPT, DURATION_S, 9, None, Vec::new(), true))
            .unwrap_err(),
        invalid(DiffusionRequestError::StepsOutOfBounds {
            num_denoise_steps: 9,
            min_steps: 1,
            max_steps: 8,
        }),
    );
    for bad in [3.9, 15.1, f64::NAN] {
        assert!(
            matches!(
                engine.submit(clip(&PROMPT, bad, 3, None, Vec::new(), true)),
                Err(EngineError::InvalidDiffusion(
                    DiffusionRequestError::DurationOutOfBounds { .. }
                ))
            ),
            "duration {bad} must be refused",
        );
    }
    assert!(
        matches!(
            engine.submit(clip(&PROMPT, DURATION_S, 3, None, Vec::new(), false)),
            Err(EngineError::FeatureNotSupported(_))
        ),
        "video from a placeholder video decode must be refused",
    );
}

/// The tiny bundle declares no vision or keyframe stage, so a keyframe
/// request is refused by name at submit, and nothing is queued.
#[test]
fn keyframes_on_an_engine_without_keyframe_support_are_rejected_before_admission() {
    let (mut engine, _) = av_engine("no-keyframes", true, true);
    assert_eq!(
        EngineHandle::keyframe_presentation(&engine),
        Err(ConditionError::KeyframesUnsupported)
    );
    let keyframe = DiffusionCondition {
        kind: ConditionKind::Image,
        media_type: "image/png".to_string(),
        role: ConditionRole::Keyframe,
        frame_index: Some(0),
        data: Arc::from(&b"\x89PNG\r\n\x1a\n"[..]),
        params: BTreeMap::new(),
    };
    let err = engine
        .submit(clip(&PROMPT, DURATION_S, 3, None, vec![keyframe], true))
        .unwrap_err();
    assert_eq!(
        err,
        EngineError::InvalidCondition(ConditionError::KeyframesUnsupported)
    );
    assert!(err.to_string().contains("serves no keyframe conditions"));
    assert!(!engine.step(), "the refusal queues no work");
}

/// Reports `presentation`, and records each prefill row's prompt and
/// keyframe count before refusing it: what reaches the executor is what the
/// admission tests below read.
struct PresentingExecutor {
    presentation: Result<ImagePresentation, ConditionError>,
    seen: Seen,
}

impl Executor for PresentingExecutor {
    fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

    fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        let mut result = ExecutionResult::default();
        for seq in &batch.sequences {
            let keyframes = seq.diffusion.as_ref().map_or(0, |job| job.conditions.len());
            self.seen
                .lock()
                .expect("seen")
                .push((seq.active_tokens.to_vec(), keyframes));
            result
                .request_errors
                .push((seq.id, StreamError::ExecutionFailed("recorded".to_string())));
            result.sampled_tokens.push(smallvec![]);
        }
        result.batch = batch;
        result
    }

    fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}

    fn shutdown(&mut self) {}

    fn graph_captured_count(&self) -> usize {
        0
    }

    // The engine boots a diffusion config only on an executor with a store.
    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            keyframe_presentation: self.presentation.clone(),
            audio_video_outputs: Some(Arc::new(AudioVideoOutputStore::new(1))),
            ..engine_core::ExecutorFacts::default()
        }
    }
}

/// Two images of two placeholders, labelled `[70]` and `[72]`: each
/// keyframe adds five prompt rows.
fn presentation() -> ImagePresentation {
    ImagePresentation {
        block_start_id: 90,
        pad_id: 92,
        block_end_id: 91,
        labels: vec![vec![70], vec![72]],
        pads_per_image: 2,
    }
}

type Seen = Arc<Mutex<Vec<(Vec<i64>, usize)>>>;

/// The tiny bundle's engine on an executor that reports `presentation`.
fn presenting_engine(
    tag: &str,
    presentation: Result<ImagePresentation, ConditionError>,
) -> (Engine, Seen) {
    let seen = Seen::default();
    let exec = PresentingExecutor {
        presentation,
        seen: Arc::clone(&seen),
    };
    let mut engine = engine_with(
        av_config(params(tag, true)),
        kvless_model(),
        FakeBridge::new(),
    );
    engine.initialize(Some(Box::new(exec)), Some(diffusion_policy()));
    (engine, seen)
}

/// A PNG header the admission's media-type and dimension reads accept.
fn png(tag: u8) -> Vec<u8> {
    let mut bytes = vec![
        0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, b'I', b'H', b'D', b'R', 0, 0,
        0, 4, 0, 0, 0, 4, 8, 2, 0, 0, 0, 0, 0, 0, 0,
    ];
    bytes.push(tag);
    bytes
}

fn keyframe(frame_index: i32) -> DiffusionCondition {
    DiffusionCondition {
        kind: ConditionKind::Image,
        media_type: "image/png".to_string(),
        role: ConditionRole::Keyframe,
        frame_index: Some(frame_index),
        data: Arc::from(png(u8::try_from(frame_index + 2).expect("0 or -1"))),
        params: BTreeMap::new(),
    }
}

/// The engine builds one label and image block per keyframe, first then
/// last, ahead of the plain prompt, and the executor gets the built prompt;
/// a text-only prompt reaches it unchanged.
#[test]
fn the_engine_builds_the_image_blocks_the_executor_receives() {
    let (mut engine, seen) = presenting_engine("built", Ok(presentation()));
    for conditions in [
        vec![keyframe(-1), keyframe(0)],
        vec![keyframe(-1)],
        Vec::new(),
    ] {
        engine
            .submit(clip(&PROMPT, DURATION_S, 3, None, conditions, true))
            .expect("admitted");
        assert!(engine.step(), "the request is queued");
    }
    let first = [70, 90, 92, 92, 91];
    let last = [72, 90, 92, 92, 91];
    assert_eq!(
        *seen.lock().expect("seen"),
        [
            ([&first[..], &last[..], &PROMPT[..]].concat(), 2),
            ([&first[..], &PROMPT[..]].concat(), 1),
            (PROMPT.to_vec(), 0),
        ],
        "both keyframes, a lone last keyframe as image 1, and no keyframes"
    );
}

/// Each count or layout problem is refused by name at submit, and nothing is
/// queued; a text-only request on the same engine is unaffected.
#[test]
fn keyframe_prompt_refusals_are_named_before_enqueue() {
    let (mut engine, _) = presenting_engine(
        "no-presentation",
        Err(ConditionError::KeyframesNeedImagePresentation),
    );
    let err = engine
        .submit(clip(&PROMPT, DURATION_S, 3, None, vec![keyframe(0)], true))
        .unwrap_err();
    assert_eq!(
        err,
        EngineError::InvalidCondition(ConditionError::KeyframesNeedImagePresentation)
    );
    assert!(err.to_string().contains("no image_presentation"), "{err}");
    assert!(!engine.step(), "the refusal queues no work");

    let mut one_label = presentation();
    one_label.labels.truncate(1);
    let (mut engine, _) = presenting_engine("one-label", Ok(one_label));
    assert_eq!(
        engine
            .submit(clip(
                &PROMPT,
                DURATION_S,
                3,
                None,
                vec![keyframe(0), keyframe(-1)],
                true
            ))
            .unwrap_err(),
        EngineError::InvalidCondition(ConditionError::TooManyImages {
            images: 2,
            labels: 1
        }),
    );
    assert!(!engine.step(), "the refusal queues no work");

    // 7 plain tokens: 12 with one keyframe, 17 with two, against a cap of 16.
    let plain: Vec<i64> = (11..18).collect();
    let (mut engine, seen) = presenting_engine("cap", Ok(presentation()));
    assert_eq!(
        engine
            .submit(clip(
                &plain,
                DURATION_S,
                3,
                None,
                vec![keyframe(0), keyframe(-1)],
                true
            ))
            .unwrap_err(),
        EngineError::InvalidDiffusion(DiffusionRequestError::PromptTooLong {
            prompt_tokens: 17,
            max_prompt_tokens: MAX_PROMPT,
            image_block_rows: 10,
        }),
    );
    let mut spliced = PROMPT.to_vec();
    spliced[2] = 92;
    assert_eq!(
        engine
            .submit(clip(&spliced, DURATION_S, 3, None, vec![keyframe(0)], true))
            .unwrap_err(),
        EngineError::InvalidCondition(ConditionError::PromptHoldsImageToken { row: 2, token: 92 }),
    );
    assert!(!engine.step(), "neither refusal queues work");
    for conditions in [vec![keyframe(0)], vec![keyframe(0), keyframe(-1)]] {
        assert_eq!(
            engine
                .submit(clip(&[], DURATION_S, 3, None, conditions, true))
                .unwrap_err(),
            EngineError::InvalidDiffusion(DiffusionRequestError::EmptyPrompt),
        );
    }
    assert!(!engine.step(), "an empty plain prompt queues no work");
    for conditions in [vec![keyframe(0)], Vec::new()] {
        engine
            .submit(clip(&plain, DURATION_S, 3, None, conditions, true))
            .expect("under the cap once built");
        assert!(engine.step());
    }
    let seen = seen.lock().expect("seen");
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].0.len(), 12);
    assert_eq!(seen[1], (plain, 0), "text-only requests are unaffected");
}

#[test]
fn a_token_engine_rejects_audio_video_requests() {
    let mut engine = engine_with(
        Config {
            max_batch_size: 1,
            max_seq_len: 64,
            ..Config::default()
        },
        ModelParams::default(),
        FakeBridge::new(),
    );
    let (encoder, _) = recorder();
    let exec = AvDiffusionExecutor::new(params("token", true), encoder).expect("tiny bundle boots");
    engine.initialize(Some(Box::new(exec)), None);
    assert_eq!(
        engine
            .submit(clip(&PROMPT, DURATION_S, 3, None, Vec::new(), true))
            .unwrap_err(),
        EngineError::AudioVideoNotSupported,
    );
}

#[test]
fn an_av_engine_rejects_non_av_submissions_before_enqueue() {
    let (mut engine, _) = av_engine("non-av", true, true);
    assert_eq!(
        engine
            .submit(Submission {
                tokens: &PROMPT,
                tracker: None,
                kind: SubmitKind::Image {
                    width: 32,
                    height: 32,
                    num_denoise_steps: NUM_STEPS,
                    seed: None,
                    guidance: None,
                    conditioning_images: Arc::default()
                }
            })
            .unwrap_err(),
        EngineError::DiffusionNotSupported,
    );
    assert_eq!(
        engine
            .submit(Submission::text(&PROMPT, 3, true))
            .unwrap_err(),
        EngineError::DiffusionNotSupported,
    );
    assert!(!engine.step(), "neither refusal queues work");
    let stream = engine
        .submit(clip(&PROMPT, DURATION_S, NUM_STEPS, None, Vec::new(), true))
        .unwrap();
    assert_eq!(run_to_done(&mut engine, &stream), [0, 1, 2]);
    assert!(stream.error().is_none());
}

#[test]
fn an_encoder_error_fails_only_its_request_and_releases_the_seat() {
    let params = params("encoder-error", false);
    let mut attempts = 0;
    let encoder: AvEncoder = Box::new(move |_| {
        attempts += 1;
        if attempts == 1 {
            Err("injected mux failure".to_string())
        } else {
            Ok(b"MP4".to_vec())
        }
    });
    let exec = AvDiffusionExecutor::new(params.clone(), encoder).unwrap();
    let rt = scripted_bridge(false);
    queue_clip(&rt, false);
    let mut engine = engine_with(av_config(params), kvless_model(), rt);
    engine.initialize(Some(Box::new(exec)), Some(diffusion_policy()));
    let failed = engine
        .submit(clip(
            &PROMPT,
            DURATION_S,
            NUM_STEPS,
            None,
            Vec::new(),
            false,
        ))
        .unwrap();
    assert_eq!(run_to_done(&mut engine, &failed), [0, 1]);
    assert!(matches!(
        failed.error(),
        Some(engine_core::StreamError::ExecutionFailed(message)) if message.contains("injected mux failure")
    ));
    assert!(engine.take_generated_audio_video(failed.id()).is_none());
    let next = engine
        .submit(clip(
            &PROMPT,
            DURATION_S,
            NUM_STEPS,
            None,
            Vec::new(),
            false,
        ))
        .unwrap();
    assert_eq!(run_to_done(&mut engine, &next), [0, 1, 2]);
    assert!(next.error().is_none());
    assert!(engine.take_generated_audio_video(next.id()).is_some());
}
