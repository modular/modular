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
//! [`AvDiffusionExecutor`] coverage over the shared [`FakeBridge`] (no GPU,
//! no MEF): a tiny schema v2 bundle with the H3 stage topology, driven
//! through prefill, the denoise steps and both decode tails. Checks the
//! dispatch order and counts, the wired shapes per input kind, the
//! next-state handoff by named output, the per-window `prev_tail` handoff,
//! and what the injected encoder and the store receive.
//!
//! The bundle also declares the `h3_vision_encoder` and
//! `h3_keyframe_vae_encoder` prefill stages. A request without keyframe
//! images does not dispatch either (the text-to-video path, checked here); a
//! request with images dispatches the vision stage before the text encoder
//! with the host preprocessor's arrays, then the keyframe stage once per
//! keyframe, whose clean rows the host blends with its condition noise. The
//! last tests run on a 256x256 fixture (the `qwen3_5` area budget's smallest
//! `smart_resize` fixed point).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::float_cmp
)]

use std::{
    fs,
    sync::{Arc, Mutex},
};

use engine_core::{
    ConditionError, ConditionKind, ConditionRole, DiffusionCondition, Dtype, ImagePresentation,
    ReadyBatch, RequestId, SequenceInfo, StreamError, admit_keyframes,
    diffusion::{BundleManifest, DiffusionJob, DiffusionParams, StagePlacement},
    minimax_h3_packing::patchify_video,
    test_util::{FakeBridge, FakeTensorMeta},
    traits::{DeclaredTensor, Executor as ExecutorTrait, TensorSide},
};
use engine_rt::{
    AvCapabilities, AvDiffusionExecutor, AvDumpTensor, AvEncodeInput, AvEncoder, AvHooks,
    AvKeyframes, AvRequestError, AvStateRows, AvTensorBytes,
};

const NUM_STEPS: u32 = 3;
const DURATION_S: f64 = 4.0;
/// 4 s: 107 frames, 32 video latents, 178 audio latents (see
/// `engine_core::minimax_h3_packing::RequestShape`).
const FRAMES: usize = 107;
const LATENT_T: usize = 32;
const AUDIO_T: usize = 178;
const SAMPLES_PER_LATENT: usize = 4;
/// Video latents are `[1, T, 2, 2]`: one 2x2 patch per frame, 4 columns.
const VIDEO_ROWS: usize = LATENT_T;
const VIDEO_COLS: usize = 4;
const AUDIO_ROWS: usize = 2 * AUDIO_T;
const AUDIO_COLS: usize = 2;
/// 2 latents at stride 16: one 32x32 tile.
const SIDE: usize = 32;
const PIXELS: usize = SIDE * SIDE;
/// 32 latents decode as 6 windows of 7.
const WINDOWS: usize = 6;
const PROMPT: [i64; 5] = [11, 12, 13, 14, 15];

// Sentinel ids the fake answers `get_tensor_from_map` with.
const VISION_EMBEDS: u32 = 49_900;
const VISION_DEEPSTACK: u32 = 49_901;
const ENCODER_OUT: u32 = 50_000;
const PRED_VIDEO: u32 = 50_100;
const PRED_AUDIO: u32 = 50_200;
const NEXT_VIDEO: u32 = 50_300;
const NEXT_AUDIO: u32 = 50_400;
const PCM: u32 = 50_500;
const FRAMES_OUT: u32 = 50_600;
const TAIL_OUT: u32 = 50_601;
const TAIL_FRAMES_OUT: u32 = 50_602;

#[allow(
    clippy::too_many_lines,
    reason = "one literal schema v2 manifest: seven stages and the host plan"
)]
fn manifest_json(vae_placeholder: bool, side: usize, max_prompt: usize, aug: f64) -> String {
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
      "name": "h3_vision_encoder",
      "placement": "primary",
      "mef": "h3_vision_encoder.mef", "mef_sha256": "HASH", "weights": "h3_vision_encoder.weights.safetensors",
      "inputs": [
        {"name": "pixel_values", "kind": "pixel_values", "dtype": "float32", "shape": [-1, 1536], "host": false},
        {"name": "pos_weights", "kind": "vision_pos_weights", "dtype": "float32", "shape": [4, -1, 1], "host": false},
        {"name": "pos_indices", "kind": "vision_pos_indices", "dtype": "int64", "shape": [4, -1], "host": false},
        {"name": "rot_pos_ids", "kind": "vision_rot_pos_ids", "dtype": "int32", "shape": [-1, 2], "host": false},
        {"name": "max_grid_size", "kind": "vision_max_grid_size", "dtype": "int32", "shape": [], "host": true},
        {"name": "grid_thw", "kind": "image_grid_thw", "dtype": "int64", "shape": [-1, 3], "host": false},
        {"name": "cu_seqlens", "kind": "vision_cu_seqlens", "dtype": "uint32", "shape": [-1], "host": false},
        {"name": "max_seqlen", "kind": "vision_max_seqlen", "dtype": "uint32", "shape": [1], "host": true}
      ],
      "outputs": ["output0", "output1"]
    },
    {
      "name": "h3_text_encoder",
      "placement": "primary",
      "mef": "h3_text_encoder.mef", "mef_sha256": "HASH", "weights": "h3_text_encoder.weights.safetensors",
      "inputs": [
        {"name": "token_ids", "kind": "token_ids", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "attention_bias", "kind": "attention_mask", "dtype": "float32", "shape": [1, 1, -1, -1], "host": false},
        {"name": "position_ids", "kind": "mrope_position_ids", "dtype": "int64", "shape": [3, -1], "host": true},
        {"name": "image_embeds", "kind": "image_embeds", "dtype": "float32", "shape": [-1, 8], "host": false,
         "source": {"stage": "h3_vision_encoder", "output": "output0"}},
        {"name": "image_token_indices", "kind": "image_token_index", "dtype": "int32", "shape": [-1], "host": false},
        {"name": "deepstack_embeds_0", "kind": "deepstack_embeds", "dtype": "float32", "shape": [-1, 8], "host": false,
         "source": {"stage": "h3_vision_encoder", "output": "output1"}}
      ],
      "outputs": ["output0"]
    },
    {
      "name": "h3_keyframe_vae_encoder",
      "placement": "primary",
      "mef": "h3_keyframe_vae_encoder.mef", "mef_sha256": "HASH", "weights": "h3_keyframe_vae_encoder.weights.safetensors",
      "inputs": [
        {"name": "image", "kind": "keyframe_image", "dtype": "uint8", "shape": [SIDE, SIDE, 3], "host": false},
        {"name": "eps", "kind": "keyframe_eps", "dtype": "float32", "shape": [1, LATENT_H, LATENT_W], "host": false}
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
    "width": SIDE, "height": SIDE, "batch_size": 1, "max_prompt_tokens": MAX_PROMPT,
    "pad_token_id": 0, "vocab_size": 100,
    "audio_video": {
      "min_duration_s": 4.0, "max_duration_s": 15.0,
      "video": {"dtype": "float32", "latent_shape": [1, -1, LATENT_H, LATENT_W], "state_shape": [-1, 4],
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
    "imgvid_cond_noise_aug": AUG,
    "vae": {"clip_frames": 17, "token_drop": 3, "temporal_stride": 4, "spatial_stride": 16,
            "tile_px": 256, "tile_overlap_min_px": 64, "rope_dim": 6, "rope_theta": 100.0,
            "suffix_tokens": 5}
  },
  "image_presentation": {
    "block_start_id": 90, "pad_id": 92, "block_end_id": 91, "labels": [[70], [72]],
    "pads_per_image": PADS
  },
  "image_preprocess": {
    "profile": "minimax_h3", "patch_size": 16, "merge_size": 2, "temporal_patch_size": 2,
    "min_pixels": 65536, "max_pixels": 16777216, "num_position_embeddings": 2304,
    "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
    "rescale_factor": 0.00392156862745098
  },
  "encoding": "bf16",
  "devices": {"api": "cuda", "ordinals": [0]}
}"#
    .replace("VAE_ARTIFACT", &vae_artifact)
    .replace("HASH", &"0".repeat(64))
    .replace("SIDE", &side.to_string())
    .replace("MAX_PROMPT", &max_prompt.to_string())
    .replace("LATENT_H", &(side / 16).to_string())
    .replace("LATENT_W", &(side / 16).to_string())
    .replace("AUG", &aug.to_string())
    .replace("PADS", &((side / 32) * (side / 32)).to_string())
}

const STAGES: [&str; 7] = [
    "h3_vision_encoder",
    "h3_text_encoder",
    "h3_keyframe_vae_encoder",
    "denoise_compute",
    "denoise_predict",
    "vae_decode",
    "audio_vae_decode",
];

/// The tiny 32x32 bundle (2 x 2 patch latents, a 16-token prompt cap). The
/// vision tower would resize its canvas, so it carries no image sections, as
/// the exporter writes such a bundle.
fn params(tag: &str, vae_placeholder: bool) -> DiffusionParams {
    let mut p = tiny_with_image_sections(tag, vae_placeholder);
    p.manifest.image_presentation = None;
    p.manifest.image_preprocess = None;
    p
}

/// The tiny bundle with the image sections the fixture manifest declares.
fn tiny_with_image_sections(tag: &str, vae_placeholder: bool) -> DiffusionParams {
    params_at(tag, 32, 16, vae_placeholder, 0.999)
}

fn params_at(
    tag: &str,
    side: usize,
    max_prompt: usize,
    vae_placeholder: bool,
    aug: f64,
) -> DiffusionParams {
    let dir = std::env::temp_dir().join(format!("mach-av-exec-test-{}-{tag}", std::process::id()));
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
        serde_json::from_str(&manifest_json(vae_placeholder, side, max_prompt, aug))
            .expect("tiny v2 manifest parses");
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

#[allow(clippy::cast_precision_loss)]
fn ramp(n: usize) -> Vec<f32> {
    (0..n).map(|i| i as f32).collect()
}

/// Queues the map answers in dispatch order and installs the host
/// readbacks: the last step's next states, the PCM, and one frame block
/// (channel `c` constant at `c / 2`) shared by every window.
fn script(bridge: &FakeBridge, skip_video: bool) {
    bridge.queue_map_lookup("output0", ENCODER_OUT);
    for step in 0..NUM_STEPS {
        bridge.queue_map_lookup("output0", PRED_VIDEO + step);
        bridge.queue_map_lookup("output1", PRED_AUDIO + step);
        bridge.queue_map_lookup("output0", NEXT_VIDEO + step);
        bridge.queue_map_lookup("output1", NEXT_AUDIO + step);
    }
    bridge.queue_map_lookup("output0", PCM);
    f32_meta(
        bridge,
        NEXT_VIDEO + NUM_STEPS - 1,
        &ramp(VIDEO_ROWS * VIDEO_COLS),
    );
    f32_meta(
        bridge,
        NEXT_AUDIO + NUM_STEPS - 1,
        &ramp(AUDIO_ROWS * AUDIO_COLS),
    );
    f32_meta(bridge, PCM, &ramp(2 * AUDIO_T * SAMPLES_PER_LATENT));
    if !skip_video {
        bridge.set_map_lookup("output0", FRAMES_OUT);
        bridge.set_map_lookup("output1", TAIL_OUT);
        bridge.set_map_lookup("output2", TAIL_FRAMES_OUT);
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

fn batch(
    batch_id: u64,
    prompt: Option<&[i64]>,
    skip_video: bool,
    conditions: &[DiffusionCondition],
) -> ReadyBatch {
    let job = Arc::new(DiffusionJob {
        num_denoise_steps: NUM_STEPS,
        seed: 7,
        guidance: 0.0,
        duration_s: Some(DURATION_S),
        skip_video,
        conditions: conditions.to_vec(),
        conditioning_images: Arc::default(),
        video: None,
    });
    let tokens: &[i64] = prompt.unwrap_or(&[]);
    let mut b = ReadyBatch {
        batch_id,
        ..ReadyBatch::default()
    };
    b.sequences.push(SequenceInfo {
        id: RequestId(1),
        is_prefilling: prompt.is_some(),
        active_tokens: tokens.iter().copied().collect(),
        diffusion: Some(job),
        ..SequenceInfo::default()
    });
    b
}

fn run_with(
    bridge: &mut FakeBridge,
    exec: &mut AvDiffusionExecutor,
    prompt: &[i64],
    skip_video: bool,
    conditions: &[DiffusionCondition],
) -> Vec<usize> {
    let mut emitted = Vec::new();
    for step in 0..u64::from(NUM_STEPS) {
        let served = (step == 0).then_some(prompt);
        let result = exec.execute(bridge, batch(1 + step, served, skip_video, conditions));
        let token = result.sampled_tokens[0][0].get().expect("usable token");
        emitted.push(usize::try_from(token).expect("step index"));
    }
    emitted
}

fn run(bridge: &mut FakeBridge, exec: &mut AvDiffusionExecutor, skip_video: bool) -> Vec<usize> {
    run_with(bridge, exec, &PROMPT, skip_video, &[])
}

/// The stage each dispatch ran, by the model handle it executed.
fn dispatched_stages(bridge: &FakeBridge, loaded: &[&str]) -> Vec<String> {
    let calls = bridge.execute_model_with_calls();
    let mut models: Vec<Option<u32>> = Vec::new();
    for call in &calls {
        if !models.contains(&call.model_id) {
            models.push(call.model_id);
        }
    }
    // Stages first dispatch in manifest order, except the audio decode,
    // which runs before the video decode.
    let first_use: Vec<&str> = loaded.to_vec();
    calls
        .iter()
        .map(|c| {
            let pos = models.iter().position(|m| *m == c.model_id).expect("seen");
            first_use[pos].to_string()
        })
        .collect()
}

fn wired(bridge: &FakeBridge, slot: usize, id: u32) -> bool {
    bridge
        .wire_slot_calls()
        .iter()
        .any(|c| c.slot_idx == slot && c.tensor_id == Some(id))
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one request end to end: every stage's calls are checked in order"
)]
fn a_request_runs_encoder_steps_both_tails_and_the_encoder() {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let (encoder, seen) = recorder();
    let mut exec = AvDiffusionExecutor::new(params("full", false), encoder).expect("v2 bundle");
    exec.initialize(&mut bridge);
    assert_eq!(bridge.load_mef_calls().len(), STAGES.len());
    script(&bridge, false);

    let store = exec
        .facts()
        .audio_video_outputs
        .expect("v2 exposes its store");
    assert_eq!(run(&mut bridge, &mut exec, false), [0, 1, 2]);

    let order = dispatched_stages(
        &bridge,
        &[
            "h3_text_encoder",
            "denoise_compute",
            "denoise_predict",
            "audio_vae_decode",
            "vae_decode",
        ],
    );
    let mut expected = vec!["h3_text_encoder".to_string()];
    for _ in 0..NUM_STEPS {
        expected.push("denoise_compute".into());
        expected.push("denoise_predict".into());
    }
    expected.push("audio_vae_decode".into());
    expected.extend(std::iter::repeat_n("vae_decode".to_string(), WINDOWS));
    assert_eq!(order, expected);

    // Next-state handoff by named output: step k+1 reads step k's
    // denoise_predict outputs; denoise_predict chains denoise_compute's.
    for step in 0..NUM_STEPS {
        assert!(
            wired(&bridge, 2, PRED_VIDEO + step),
            "pred_video of step {step}"
        );
        assert!(
            wired(&bridge, 3, PRED_AUDIO + step),
            "pred_audio of step {step}"
        );
    }
    for step in 0..NUM_STEPS - 1 {
        assert!(
            wired(&bridge, 0, NEXT_VIDEO + step),
            "video state after step {step}"
        );
        assert!(
            wired(&bridge, 1, NEXT_AUDIO + step),
            "audio state after step {step}"
        );
    }
    // Windows after the first blend with the previous window's tail.
    let prev_tail_wires = bridge
        .wire_slot_calls()
        .iter()
        .filter(|c| c.slot_idx == 11 && c.tensor_id == Some(TAIL_OUT))
        .count();
    assert_eq!(prev_tail_wires, WINDOWS - 1);

    // Wired shapes per kind, from what the executor uploaded.
    let uploads = bridge.upload_to_gpu_calls();
    let shapes: Vec<(Vec<i64>, Dtype)> =
        uploads.iter().map(|u| (u.shape.clone(), u.dtype)).collect();
    let s = PROMPT.len() as i64;
    for want in [
        (vec![s], Dtype::Int64),
        (vec![1, 1, s, s], Dtype::Float32),
        (vec![0, 8], Dtype::Float32),
        (vec![0], Dtype::Int32),
        (vec![VIDEO_ROWS as i64, 4], Dtype::Float32),
        (vec![AUDIO_ROWS as i64, 2], Dtype::Float32),
        (vec![3], Dtype::Uint32),
        (vec![VIDEO_ROWS as i64], Dtype::Int64),
        (vec![AUDIO_ROWS as i64], Dtype::Int64),
        (vec![1], Dtype::Float32),
        (vec![2, 2, AUDIO_T as i64], Dtype::Float32),
        (vec![1, 1, 7, 2, 2], Dtype::Float32),
        (vec![1, 3, 5, SIDE as i64, SIDE as i64], Dtype::Float32),
        (vec![5], Dtype::Float32),
        (vec![1, 2], Dtype::Int64),
        (vec![SIDE as i64], Dtype::Int64),
    ] {
        assert!(
            shapes.contains(&want),
            "no upload of {want:?}; saw {shapes:?}"
        );
    }
    // Step 0 has one unique timestep (both streams at t = 0), later steps two.
    let tables: Vec<i64> = uploads
        .iter()
        .filter(|u| u.dtype == Dtype::Float32 && u.shape.len() == 1 && u.shape[0] <= 2)
        .map(|u| u.shape[0])
        .collect();
    assert!(
        tables.contains(&2),
        "a two-entry timestep table after step 0"
    );
    // Host-resident inputs wire as borrowed cells.
    let host: Vec<(Vec<i64>, Dtype)> = bridge
        .wire_scalar_slot_calls()
        .iter()
        .map(|c| (c.shape.clone(), c.dtype))
        .collect();
    assert!(host.contains(&(vec![3, s], Dtype::Int64)), "{host:?}");
    assert!(host.contains(&(vec![1], Dtype::Uint32)), "{host:?}");

    // The audio decode reads the last step's audio state, as [2, 2, T].
    let audio_latents = uploads
        .iter()
        .find(|u| u.shape == [2, 2, AUDIO_T as i64])
        .expect("audio latents upload");
    let first: Vec<f32> = audio_latents.src[..8]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    // Rows are [2T, 2] channel-major: latent[0][0][0] = row 0 col 0, then
    // latent[0][0][1] = row 1 col 0.
    assert_eq!(first, [0.0, 2.0]);

    let seen = seen.lock().expect("recorder");
    assert_eq!(seen.len(), 1);
    let input = &seen[0];
    assert_eq!(input.frames.len(), FRAMES);
    assert!(input.frames.iter().all(|f| f.len() == 3 * PIXELS));
    assert_eq!(
        &input.frames[0][..3],
        [0, 127, 255],
        "HWC from [3, F, H, W], truncated as the reference does"
    );
    assert_eq!(
        &input.frames[FRAMES - 1][..3],
        [255, 255, 255],
        "tail_frames close the video"
    );
    assert_eq!(
        input.pcm_interleaved.len(),
        2 * AUDIO_T * SAMPLES_PER_LATENT
    );
    assert_eq!((input.width, input.height, input.fps), (32, 32, 24));
    assert_eq!((input.sample_rate, input.channels), (160, 2));

    let clip = store
        .take(RequestId(1))
        .expect("the clip lands in the store");
    assert_eq!(clip.container.as_deref(), Some(&b"MP4"[..]));
    assert_eq!(clip.frames, FRAMES as u32);
    assert_eq!(clip.pcm_planar.len(), 2 * AUDIO_T * SAMPLES_PER_LATENT);
    assert_eq!(clip.seed, 7);
}

#[test]
fn skip_video_serves_audio_on_a_placeholder_video_decode() {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let (encoder, seen) = recorder();
    let mut exec =
        AvDiffusionExecutor::new(params("skip", true), encoder).expect("placeholder vae boots");
    exec.initialize(&mut bridge);
    assert_eq!(
        bridge.load_mef_calls().len(),
        STAGES.len() - 1,
        "the placeholder is not loaded"
    );
    script(&bridge, true);
    let store = exec.facts().audio_video_outputs.expect("store");
    assert_eq!(run(&mut bridge, &mut exec, true), [0, 1, 2]);

    assert_eq!(
        bridge.execute_model_with_calls().len(),
        1 + 2 * NUM_STEPS as usize + 1,
        "encoder, the steps, and the audio decode only",
    );
    assert!(
        seen.lock().expect("recorder").is_empty(),
        "no mux without video"
    );
    let clip = store.take(RequestId(1)).expect("the audio lands");
    assert!(clip.container.is_none());
    assert_eq!(clip.pcm_planar.len(), 2 * AUDIO_T * SAMPLES_PER_LATENT);
}

type Dumped = Arc<Mutex<Vec<AvDumpTensor>>>;

fn injected() -> AvStateRows {
    AvStateRows {
        video: ramp(VIDEO_ROWS * VIDEO_COLS)
            .iter()
            .map(|v| v + 0.5)
            .collect(),
        audio: ramp(AUDIO_ROWS * AUDIO_COLS).iter().map(|v| -v).collect(),
    }
}

/// The tiny bundle's text dtype is f32 and its text width 8.
fn injected_encoder() -> AvTensorBytes {
    AvTensorBytes {
        dtype: Dtype::Float32,
        shape: vec![1, PROMPT.len(), 8],
        bytes: f32_le(&vec![0.25; PROMPT.len() * 8]),
    }
}

fn f32_le(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn injected_state_is_uploaded_and_every_dump_point_is_reported() {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let (encoder, _) = recorder();
    let dumped = Dumped::default();
    let sink = Arc::clone(&dumped);
    let hooks = AvHooks {
        initial_state: Some(injected()),
        encoder_output: Some(injected_encoder()),
        dump: Some(Box::new(move |t| sink.lock().expect("dump sink").push(t))),
        ..AvHooks::default()
    };
    let mut exec = AvDiffusionExecutor::new(params("hooks", true), encoder)
        .expect("placeholder vae boots")
        .with_hooks(hooks);
    exec.initialize(&mut bridge);
    script(&bridge, true);
    let encoder_out = ramp(PROMPT.len() * 8);
    f32_meta(&bridge, ENCODER_OUT, &encoder_out);
    for step in 0..NUM_STEPS - 1 {
        f32_meta(
            &bridge,
            NEXT_VIDEO + step,
            &vec![step as f32; VIDEO_ROWS * VIDEO_COLS],
        );
        f32_meta(
            &bridge,
            NEXT_AUDIO + step,
            &vec![step as f32; AUDIO_ROWS * AUDIO_COLS],
        );
    }
    assert_eq!(run(&mut bridge, &mut exec, true), [0, 1, 2]);

    // The injected rows replace the seeded draw on the device.
    let init = injected();
    let uploads = bridge.upload_to_gpu_calls();
    assert!(uploads.iter().any(|u| u.src == f32_le(&init.video)));
    assert!(uploads.iter().any(|u| u.src == f32_le(&init.audio)));
    let injected_out = uploads
        .iter()
        .find(|u| u.src == injected_encoder().bytes)
        .expect("the injected encoder output is uploaded");
    assert_eq!(injected_out.shape, [1, PROMPT.len() as i64, 8]);

    let dumped = dumped.lock().expect("dump sink");
    let got = |file: &str, key: &str| {
        dumped
            .iter()
            .find(|t| t.file == file && t.key == key)
            .unwrap_or_else(|| panic!("no dump {file}/{key}"))
    };
    let names: Vec<(&str, &str)> = dumped
        .iter()
        .map(|t| (t.file.as_str(), t.key.as_str()))
        .collect();
    assert_eq!(
        names,
        [
            ("encoder", "hidden_states_tap"),
            ("denoise_loop", "initial_video_rows"),
            ("denoise_loop", "initial_audio_rows"),
            ("denoise_step01", "in.video_rows"),
            ("denoise_step01", "in.audio_rows"),
            ("denoise_step02", "in.video_rows"),
            ("denoise_step02", "in.audio_rows"),
            ("denoise_loop", "final_video_rows"),
            ("denoise_loop", "final_audio_rows"),
            ("audio_vae_decode", "input_normalized"),
            ("audio_vae_decode", "output"),
        ],
    );
    let tap = got("encoder", "hidden_states_tap");
    assert_eq!(tap.shape, [1, PROMPT.len(), 8]);
    // The dump holds what the steps consume: the injected output.
    assert_eq!(tap.bytes, injected_encoder().bytes);
    let video = got("denoise_loop", "initial_video_rows");
    assert_eq!(video.shape, [VIDEO_ROWS, VIDEO_COLS]);
    assert_eq!(video.bytes, f32_le(&init.video));
    assert_eq!(
        got("denoise_loop", "initial_audio_rows").bytes,
        f32_le(&init.audio)
    );
    // The state entering step k is step k-1's next state.
    assert_eq!(
        got("denoise_step02", "in.video_rows").bytes,
        f32_le(&vec![1.0; VIDEO_ROWS * VIDEO_COLS])
    );
    assert_eq!(
        got("denoise_loop", "final_audio_rows").bytes,
        f32_le(&ramp(AUDIO_ROWS * AUDIO_COLS))
    );
    let pcm = got("audio_vae_decode", "output");
    assert_eq!(pcm.shape, [2, 1, AUDIO_T * SAMPLES_PER_LATENT]);
    assert_eq!(pcm.bytes, f32_le(&ramp(2 * AUDIO_T * SAMPLES_PER_LATENT)));
    assert_eq!(
        got("audio_vae_decode", "input_normalized").shape,
        [2, AUDIO_COLS, AUDIO_T]
    );
}

#[test]
#[should_panic(expected = "injected initial state has")]
fn an_injected_state_of_the_wrong_size_is_refused() {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let (encoder, _) = recorder();
    let mut state = injected();
    state.audio.pop();
    let mut exec = AvDiffusionExecutor::new(params("badinit", true), encoder)
        .expect("placeholder vae boots")
        .with_hooks(AvHooks {
            initial_state: Some(state),
            ..AvHooks::default()
        });
    exec.initialize(&mut bridge);
    script(&bridge, true);
    run(&mut bridge, &mut exec, true);
}

#[test]
#[should_panic(expected = "injected encoder output is")]
fn an_injected_encoder_output_of_the_wrong_shape_is_refused() {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let (encoder, _) = recorder();
    let mut out = injected_encoder();
    out.shape[1] += 1;
    let mut exec = AvDiffusionExecutor::new(params("badenc", true), encoder)
        .expect("placeholder vae boots")
        .with_hooks(AvHooks {
            encoder_output: Some(out),
            ..AvHooks::default()
        });
    exec.initialize(&mut bridge);
    script(&bridge, true);
    run(&mut bridge, &mut exec, true);
}

/// A keyframe condition as the engine admits it.
fn keyframe(frame_index: i32, data: Vec<u8>) -> DiffusionCondition {
    DiffusionCondition {
        kind: ConditionKind::Image,
        media_type: "image/png".to_string(),
        role: ConditionRole::Keyframe,
        frame_index: Some(frame_index),
        data: Arc::from(data),
        params: std::collections::BTreeMap::new(),
    }
}

/// Runs one prefill row and returns its request errors.
fn prefill_refusals(
    bridge: &mut FakeBridge,
    exec: &mut AvDiffusionExecutor,
    prompt: &[i64],
    conditions: &[DiffusionCondition],
) -> Vec<StreamError> {
    let result = exec.execute(bridge, batch(1, Some(prompt), true, conditions));
    assert!(
        result.sampled_tokens[0].is_empty(),
        "a refused row samples nothing"
    );
    result
        .request_errors
        .into_iter()
        .map(|(id, error)| {
            assert_eq!(id, RequestId(1));
            error
        })
        .collect()
}

/// [`prefill_refusals`], each a client error (`InvalidRequest`).
fn prefill_errors(
    bridge: &mut FakeBridge,
    exec: &mut AvDiffusionExecutor,
    prompt: &[i64],
    conditions: &[DiffusionCondition],
) -> Vec<String> {
    prefill_refusals(bridge, exec, prompt, conditions)
        .into_iter()
        .map(|error| match error {
            StreamError::InvalidRequest(message) => message,
            other => panic!("a prefill refusal is a client error, got {other:?}"),
        })
        .collect()
}

fn i64_le(bytes: &[u8]) -> Vec<i64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b))
        .collect()
}

/// The prompt holds one image block but the job two keyframes. The engine
/// builds one block per keyframe, so only a job that bypasses it gets here;
/// it is refused by name at prefill, before any stage dispatches, instead of
/// panicking.
#[test]
fn keyframes_without_an_image_block_each_are_refused() {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let (encoder, _) = recorder();
    let p = params_at("kfblocks", IMAGES_SIDE, 512, true, 0.5);
    let mut exec = AvDiffusionExecutor::new(p, encoder)
        .expect("placeholder vae boots")
        .with_hooks(AvHooks {
            keyframes: Some(images_keyframes()),
            ..AvHooks::default()
        });
    exec.initialize(&mut bridge);
    let one_block = images_presentation()
        .build_prompt(&IMAGES_PLAIN, 1)
        .expect("one image");
    let errors = prefill_errors(&mut bridge, &mut exec, &one_block, &image_conditions());
    assert_eq!(errors, ["the prompt holds 1 image blocks for 2 keyframes"]);
    assert!(
        bridge.execute_model_with_calls().is_empty(),
        "no stage dispatched"
    );
}

/// A keyframe request on a bundle that serves none (the tiny bundle has no
/// image sections) is refused by name at prefill; a text-only request on it
/// still runs.
#[test]
fn keyframes_on_a_bundle_that_serves_none_are_refused() {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let (encoder, _) = recorder();
    let mut exec =
        AvDiffusionExecutor::new(params("kfnocfg", true), encoder).expect("placeholder vae boots");
    assert_eq!(
        exec.keyframe_presentation(),
        Err(ConditionError::KeyframesNeedImagePresentation)
    );
    exec.initialize(&mut bridge);
    // The engine refuses this before enqueue, so reaching the executor is the
    // engine's fault, not the client's.
    let errors = prefill_refusals(&mut bridge, &mut exec, &PROMPT, &image_conditions());
    assert_eq!(
        errors,
        [StreamError::ExecutionFailed(
            AvRequestError::KeyframesNeedImagePresentation.to_string()
        )]
    );
    assert!(bridge.execute_model_with_calls().is_empty());
    script(&bridge, true);
    assert_eq!(run(&mut bridge, &mut exec, true), [0, 1, 2]);
}

/// Image bytes that do not decode, and an image block whose placeholder count
/// is not the image's soft-token count, are refused by name at prefill
/// before any stage dispatches.
#[test]
fn undecodable_images_and_short_image_blocks_are_refused_by_name() {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let (encoder, _) = recorder();
    let bundle = params_at("kfplan", IMAGES_SIDE, 512, true, 0.5);
    let mut exec = AvDiffusionExecutor::new(bundle, encoder)
        .expect("placeholder vae boots")
        .with_hooks(AvHooks {
            keyframes: Some(images_keyframes()),
            ..AvHooks::default()
        });
    exec.initialize(&mut bridge);
    assert_eq!(exec.keyframe_presentation(), Ok(images_presentation()));

    let mut truncated = image_conditions();
    let mut bytes = truncated[1].data.to_vec();
    bytes.truncate(64);
    truncated[1].data = Arc::from(bytes);
    let errors = prefill_errors(&mut bridge, &mut exec, &images_prompt(), &truncated);
    assert_eq!(errors.len(), 1);
    assert!(errors[0].starts_with("keyframe images:"), "{}", errors[0]);

    let mut short = images_prompt();
    let pad = short
        .iter()
        .position(|&t| t == IMAGE_PAD)
        .expect("a placeholder");
    short.remove(pad);
    let errors = prefill_errors(&mut bridge, &mut exec, &short, &image_conditions());
    assert_eq!(errors.len(), 1);
    assert!(
        errors[0].contains(&format!(
            "keyframe 0: the image expands to {IMAGES_SOFT} soft tokens on the \
             {IMAGES_SIDE}x{IMAGES_SIDE} canvas, but its vision block holds {} placeholders",
            IMAGES_SOFT - 1
        )),
        "{}",
        errors[0]
    );
    assert!(
        bridge.execute_model_with_calls().is_empty(),
        "no stage dispatched"
    );
}

/// The executor finds the prompt's image blocks with the manifest's ids: a
/// manifest whose markers are the prompt's first and last token sees one
/// block where the prompt has two.
#[test]
fn vision_blocks_are_found_with_the_manifest_ids() {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let (encoder, _) = recorder();
    let mut bundle = params_at("manifest-ids", IMAGES_SIDE, 512, true, 0.5);
    let prompt = images_prompt();
    let presentation = bundle
        .manifest
        .image_presentation
        .as_mut()
        .expect("the fixture presents images");
    presentation.block_start_id = prompt[0];
    presentation.block_end_id = prompt[prompt.len() - 1];
    let mut exec = AvDiffusionExecutor::new(bundle, encoder)
        .expect("placeholder vae boots")
        .with_hooks(AvHooks {
            keyframes: Some(images_keyframes()),
            ..AvHooks::default()
        });
    exec.initialize(&mut bridge);
    let errors = prefill_errors(&mut bridge, &mut exec, &prompt, &image_conditions());
    assert_eq!(errors, ["the prompt holds 1 image blocks for 2 keyframes"]);
}

/// The image prefill fixture: a 256x256 canvas, which is the `qwen3_5` area
/// budget's smallest `smart_resize` fixed point (65536 px, 16 patches a
/// side). Each keyframe is 256x256 too, so the canvas step resamples nothing.
const IMAGES_SIDE: usize = 256;
const IMAGES_PATCHES: usize = (IMAGES_SIDE / 16) * (IMAGES_SIDE / 16);
const IMAGES_SOFT: usize = IMAGES_PATCHES / 4;
/// The state's 8x8 merged patch rows per latent frame.
const IMAGES_ROWS: usize = LATENT_T * (IMAGES_SIDE / 32) * (IMAGES_SIDE / 32);
/// Two keyframes, two latent frames of condition rows each.
const IMAGES_COND: usize = 2 * (IMAGES_SIDE / 32) * (IMAGES_SIDE / 32);
const IMAGE_PAD: i64 = 92;

/// The fixture manifest's `image_presentation` on the 256x256 canvas.
fn images_presentation() -> ImagePresentation {
    ImagePresentation {
        block_start_id: 90,
        pad_id: IMAGE_PAD,
        block_end_id: 91,
        labels: vec![vec![70], vec![72]],
        pads_per_image: u32::try_from(IMAGES_SOFT).expect("soft tokens"),
    }
}

/// The client's plain prompt for the two keyframes below.
const IMAGES_PLAIN: [i64; 2] = [71, 73];

/// The prompt the engine builds for the two keyframes: each image's label
/// and block of `IMAGES_SOFT` placeholders, then the plain prompt.
fn images_prompt() -> Vec<i64> {
    let side = u32::try_from(IMAGES_SIDE).expect("side");
    admit_keyframes(
        vec![keyframe(0, png(side, 3)), keyframe(-1, png(side, 9))],
        &IMAGES_PLAIN,
        Ok(&images_presentation()),
    )
    .expect("a first/last keyframe request is admitted")
    .tokens
    .into_owned()
}

/// A `side` x `side` RGB PNG, distinct per keyframe.
fn png(side: u32, shade: u8) -> Vec<u8> {
    use image::ImageEncoder as _;
    let pixels: Vec<u8> = (0..side * side)
        .flat_map(|i| [(i % 251) as u8, shade, 255 - shade])
        .collect();
    let mut bytes = Vec::new();
    image::codecs::png::PngEncoder::new(&mut bytes)
        .write_image(&pixels, side, side, image::ExtendedColorType::Rgb8)
        .expect("encode png");
    bytes
}

/// An initial state the 256x256 geometry fits, distinguishable from the
/// blend above.
fn images_injected() -> AvStateRows {
    AvStateRows {
        video: ramp(IMAGES_ROWS * VIDEO_COLS)
            .iter()
            .map(|v| v + 0.5)
            .collect(),
        audio: ramp(AUDIO_ROWS * AUDIO_COLS).iter().map(|v| -v).collect(),
    }
}

/// The first and the last keyframe, as the engine admits them: sent last
/// first, so the job's order is the admission's, not the request's.
fn image_conditions() -> Vec<DiffusionCondition> {
    let side = u32::try_from(IMAGES_SIDE).expect("side");
    admit_keyframes(
        vec![keyframe(-1, png(side, 9)), keyframe(0, png(side, 3))],
        &IMAGES_PLAIN,
        Ok(&images_presentation()),
    )
    .expect("a first/last keyframe request is admitted")
    .conditions
}

/// One keyframe's condition rows: the state's 8x8 merged patch rows, and
/// the 16x16 latent the posterior noise and the host's noise share.
const KEYFRAME_ROWS: usize = IMAGES_COND / 2;
const KEYFRAME_LATENT: usize = (IMAGES_SIDE / 16) * (IMAGES_SIDE / 16);
/// The keyframe encoder's output ids, one per dispatch.
const KEYFRAME_CLEAN: u32 = 51_000;

/// The posterior noise the reference forks seed 42 for, and the condition
/// noise it draws from the request's seed: `[1, 16, 16]` each, and both
/// injected so the blend below is checked exactly.
fn keyframe_posterior_eps() -> Vec<f32> {
    ramp(KEYFRAME_LATENT)
}

fn keyframe_aug_noise() -> Vec<f32> {
    ramp(KEYFRAME_LATENT).iter().map(|v| 1.0 - v).collect()
}

/// The two noise draws, injected.
fn images_keyframes() -> AvKeyframes {
    AvKeyframes {
        posterior_eps: Some(keyframe_posterior_eps()),
        aug_noise: Some(keyframe_aug_noise()),
    }
}

/// The rows the host builds from one keyframe's clean rows and its noise,
/// at the bundle's condition floor: `aug * clean + (1 - aug) * noise`.
fn blended_keyframe_rows(aug: f64, ordinal: usize) -> Vec<f32> {
    let clean = ramp(KEYFRAME_ROWS * VIDEO_COLS);
    let latent = IMAGES_SIDE / 16;
    let noise =
        patchify_video(&keyframe_aug_noise(), [1, 1, latent, latent]).expect("patchify noise");
    assert_eq!(
        noise.len(),
        KEYFRAME_ROWS * VIDEO_COLS,
        "keyframe {ordinal}"
    );
    let aug = aug as f32;
    clean
        .iter()
        .zip(&noise)
        .map(|(&clean, &noise)| aug * clean + (1.0 - aug) * noise)
        .collect()
}

/// Queues the map answers in dispatch order for a request with images: the
/// vision stage's two outputs, the encoder's, one per keyframe, then the
/// steps'.
fn images_script(bridge: &FakeBridge) {
    bridge.queue_map_lookup("output0", VISION_EMBEDS);
    bridge.queue_map_lookup("output1", VISION_DEEPSTACK);
    f32_meta(bridge, VISION_EMBEDS, &ramp(2 * IMAGES_SOFT * 8));
    f32_meta(bridge, VISION_DEEPSTACK, &ramp(2 * IMAGES_SOFT * 8));
    bridge.queue_map_lookup("output0", ENCODER_OUT);
    for keyframe in 0..2 {
        bridge.queue_map_lookup("output0", KEYFRAME_CLEAN + keyframe);
        f32_meta(
            bridge,
            KEYFRAME_CLEAN + keyframe,
            &ramp(KEYFRAME_ROWS * VIDEO_COLS),
        );
    }
    for step in 0..NUM_STEPS {
        bridge.queue_map_lookup("output0", PRED_VIDEO + step);
        bridge.queue_map_lookup("output1", PRED_AUDIO + step);
        bridge.queue_map_lookup("output0", NEXT_VIDEO + step);
        bridge.queue_map_lookup("output1", NEXT_AUDIO + step);
    }
    bridge.queue_map_lookup("output0", PCM);
    f32_meta(
        bridge,
        NEXT_VIDEO + NUM_STEPS - 1,
        &ramp(IMAGES_ROWS * VIDEO_COLS),
    );
    f32_meta(
        bridge,
        NEXT_AUDIO + NUM_STEPS - 1,
        &ramp(AUDIO_ROWS * AUDIO_COLS),
    );
    f32_meta(bridge, PCM, &ramp(2 * AUDIO_T * SAMPLES_PER_LATENT));
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one image request: the vision dispatch, its arrays and the encoder's wiring"
)]
fn keyframe_images_run_the_vision_stage_before_the_text_encoder() {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let (encoder, _) = recorder();
    // A condition floor that is not the reference's default, so the table
    // proves the bundle's `host_plan` value is the one threaded through.
    let bundle = params_at("images", IMAGES_SIDE, 512, true, 0.5);
    let mut exec = AvDiffusionExecutor::new(bundle, encoder)
        .expect("placeholder vae boots")
        .with_hooks(AvHooks {
            keyframes: Some(images_keyframes()),
            ..AvHooks::default()
        });
    exec.initialize(&mut bridge);
    images_script(&bridge);
    assert_eq!(
        run_with(
            &mut bridge,
            &mut exec,
            &images_prompt(),
            true,
            &image_conditions()
        ),
        [0, 1, 2]
    );

    // The vision stage dispatches once, before the text encoder; the
    // keyframe encoder once per keyframe, after it.
    let order = dispatched_stages(
        &bridge,
        &[
            "h3_vision_encoder",
            "h3_text_encoder",
            "h3_keyframe_vae_encoder",
            "denoise_compute",
            "denoise_predict",
            "audio_vae_decode",
        ],
    );
    let mut expected = vec![
        "h3_vision_encoder".to_string(),
        "h3_text_encoder".into(),
        "h3_keyframe_vae_encoder".into(),
        "h3_keyframe_vae_encoder".into(),
    ];
    for _ in 0..NUM_STEPS {
        expected.push("denoise_compute".into());
        expected.push("denoise_predict".into());
    }
    expected.push("audio_vae_decode".into());
    assert_eq!(order, expected);

    // The arrays the preprocessor builds, at the shapes the graph declares.
    let uploads = bridge.upload_to_gpu_calls();
    let shapes: Vec<(Vec<i64>, Dtype)> =
        uploads.iter().map(|u| (u.shape.clone(), u.dtype)).collect();
    let (patches, pos_rows) = (2 * IMAGES_PATCHES, 2 * IMAGES_PATCHES);
    let (latent, side) = (IMAGES_SIDE / 16, IMAGES_SIDE as i64);
    for want in [
        (vec![side, side, 3], Dtype::Uint8),
        (vec![1, latent as i64, latent as i64], Dtype::Float32),
        (vec![patches as i64, 1536], Dtype::Float32),
        (vec![4, pos_rows as i64, 1], Dtype::Float32),
        (vec![4, pos_rows as i64], Dtype::Int64),
        (vec![patches as i64, 2], Dtype::Int32),
        (vec![2, 3], Dtype::Int64),
        (vec![3], Dtype::Uint32),
    ] {
        assert!(
            shapes.contains(&want),
            "no upload of {want:?}; saw {shapes:?}"
        );
    }
    // One canvas and one posterior noise per keyframe, both on the device.
    let canvases = uploads
        .iter()
        .filter(|u| u.shape == [side, side, 3] && u.dtype == Dtype::Uint8)
        .count();
    assert_eq!(canvases, 2, "one canvas upload per keyframe");
    let eps = uploads
        .iter()
        .filter(|u| u.shape == [1, latent as i64, latent as i64] && u.dtype == Dtype::Float32)
        .count();
    assert_eq!(eps, 2, "the posterior noise is uploaded once per keyframe");
    // The canvases are the job's keyframe images, decoded and nothing else
    // (each is already the canvas size), in keyframe order: frame 0's image
    // (shade 3) to the first keyframe dispatch, frame -1's (shade 9) to the
    // second, although the request listed the last one first.
    let conditions = image_conditions();
    let got: Vec<&[u8]> = uploads
        .iter()
        .filter(|u| u.shape == [side, side, 3] && u.dtype == Dtype::Uint8)
        .map(|u| u.src.as_slice())
        .collect();
    let want: Vec<Vec<u8>> = conditions
        .iter()
        .map(|c| {
            image::load_from_memory(&c.data)
                .expect("a test PNG")
                .into_rgb8()
                .into_raw()
        })
        .collect();
    assert_eq!(
        got,
        [want[0].as_slice(), want[1].as_slice()],
        "canvas bytes"
    );
    assert_eq!(
        conditions
            .iter()
            .map(|c| (c.role, c.frame_index))
            .collect::<Vec<_>>(),
        [
            (ConditionRole::Keyframe, Some(0)),
            (ConditionRole::Keyframe, Some(-1))
        ],
    );
    assert_eq!(got[0][..3], [0, 3, 252], "frame 0's first pixel");

    // Host-resident: the two scalars, and the 3-D positions over the prompt.
    let host: Vec<(Vec<i64>, Dtype)> = bridge
        .wire_scalar_slot_calls()
        .iter()
        .map(|c| (c.shape.clone(), c.dtype))
        .collect();
    let s = images_prompt().len() as i64;
    for want in [
        (Vec::new(), Dtype::Int32),
        (vec![1], Dtype::Uint32),
        (vec![3, s], Dtype::Int64),
    ] {
        assert!(host.contains(&want), "no host cell {want:?}; saw {host:?}");
    }

    // `grid_thw` is the patch grid, and `cu_seqlens` walks both images.
    let grid_thw = uploads
        .iter()
        .find(|u| u.dtype == Dtype::Int64 && u.shape == [2, 3])
        .map(|u| i64_le(&u.src))
        .expect("grid_thw upload");
    assert_eq!(grid_thw, [1, 16, 16, 1, 16, 16]);
    let cu_seqlens: Vec<u32> = uploads
        .iter()
        .find(|u| u.dtype == Dtype::Uint32 && u.shape == [3])
        .map(|u| {
            u.src
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect()
        })
        .expect("cu_seqlens upload");
    assert_eq!(
        cu_seqlens,
        [0, IMAGES_PATCHES as u32, 2 * IMAGES_PATCHES as u32]
    );

    // The prompt rows the encoder's image slots replace: the placeholders
    // strictly inside each image block.
    let indices: Vec<i32> = uploads
        .iter()
        .find(|u| u.dtype == Dtype::Int32 && u.shape == [2 * IMAGES_SOFT as i64])
        .map(|u| {
            u.src
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect()
        })
        .expect("image_token_indices upload");
    // An image is its one-token label, `<start>`, the pads and `<end>`, so
    // its pads start two rows in and the next image's `soft + 3` rows later.
    let soft = IMAGES_SOFT as i32;
    let image = soft + 3;
    let first: Vec<i32> = (2..2 + soft).collect();
    let second: Vec<i32> = (2 + image..2 + image + soft).collect();
    assert_eq!(indices, [first, second].concat());

    // The text encoder's image rows are the vision stage's outputs, on the
    // device, not host uploads.
    assert!(wired(&bridge, 3, VISION_EMBEDS), "image_embeds");
    assert!(wired(&bridge, 5, VISION_DEEPSTACK), "deepstack_embeds_0");
    assert!(
        !uploads
            .iter()
            .any(|u| u.shape == [2 * IMAGES_SOFT as i64, 8]),
        "the image rows are not uploaded: the vision stage fills them",
    );

    // Step 0's table is the bundle's condition floor, not 0.999.
    assert!(
        uploads
            .iter()
            .any(|u| u.dtype == Dtype::Float32 && u.src == f32_le(&[0.0, 0.5])),
        "step 0 timestep table with the bundle's imgvid_cond_noise_aug",
    );
}

#[test]
fn the_vision_stage_dumps_its_inputs_and_the_rows_the_encoder_consumes() {
    // The keyframe condition rows are uploaded, and a dump reads them back.
    let mut bridge = FakeBridge::new()
        .with_execute_recording()
        .with_upload_backing();
    let (encoder, _) = recorder();
    let bundle = params_at("vision-dump", IMAGES_SIDE, 512, true, 0.5);
    let dumped = Dumped::default();
    let sink = Arc::clone(&dumped);
    let mut exec = AvDiffusionExecutor::new(bundle, encoder)
        .expect("placeholder vae boots")
        .with_hooks(AvHooks {
            keyframes: Some(images_keyframes()),
            dump: Some(Box::new(move |t| sink.lock().expect("dump sink").push(t))),
            ..AvHooks::default()
        });
    exec.initialize(&mut bridge);
    images_script(&bridge);
    // The tap dump reads the encoder's own output back off the device, so the
    // fake needs the metadata for the id it queues as that output; the step
    // dumps read step k-1's next state the same way.
    let text = images_prompt();
    f32_meta(&bridge, ENCODER_OUT, &ramp(text.len() * 8));
    for step in 0..NUM_STEPS - 1 {
        f32_meta(
            &bridge,
            NEXT_VIDEO + step,
            &vec![step as f32; IMAGES_ROWS * VIDEO_COLS],
        );
        f32_meta(
            &bridge,
            NEXT_AUDIO + step,
            &vec![step as f32; AUDIO_ROWS * AUDIO_COLS],
        );
    }
    assert_eq!(
        run_with(&mut bridge, &mut exec, &text, true, &image_conditions()),
        [0, 1, 2]
    );

    let dumped = dumped.lock().expect("dump sink");
    let keys: Vec<&str> = dumped
        .iter()
        .filter(|t| t.file == "vision_encoder")
        .map(|t| t.key.as_str())
        .collect();
    assert_eq!(
        keys,
        [
            "in.pixel_values",
            "in.pos_weights",
            "in.pos_indices",
            "in.rot_pos_ids",
            "in.max_grid_size",
            "in.grid_thw",
            "in.cu_seqlens",
            "in.max_seqlen",
            "output0",
            "output1",
        ],
    );
    let got = |key: &str| {
        dumped
            .iter()
            .find(|t| t.file == "vision_encoder" && t.key == key)
            .unwrap_or_else(|| panic!("no dump vision_encoder/{key}"))
    };
    // The arrays the preprocessor built, in the dtype they were fed with: the
    // index and length slots keep theirs rather than being cast.
    let pixels = got("in.pixel_values");
    assert_eq!(pixels.dtype, Dtype::Float32);
    assert_eq!(pixels.shape, [2 * IMAGES_PATCHES, 1536]);
    assert_eq!(pixels.bytes.len(), 2 * IMAGES_PATCHES * 1536 * 4);
    assert_eq!(got("in.pos_indices").dtype, Dtype::Int64);
    assert_eq!(got("in.grid_thw").shape, [2, 3]);
    assert_eq!(got("in.cu_seqlens").dtype, Dtype::Uint32);
    // A host-resident slot stays 0-d, as the graph declares it.
    let max_grid = got("in.max_grid_size");
    assert_eq!(max_grid.dtype, Dtype::Int32);
    assert!(max_grid.shape.is_empty(), "max_grid_size is 0-d");
    // The outputs: the rows the text encoder's image slots are wired to, read
    // back off the device as the stage left them.
    for key in ["output0", "output1"] {
        let out = got(key);
        assert_eq!(out.shape, [2 * IMAGES_SOFT, 8]);
        assert_eq!(out.bytes, f32_le(&ramp(2 * IMAGES_SOFT * 8)), "{key}");
    }
    // And the dump the file sits beside is unchanged: the encoder's own tap.
    let tap = dumped
        .iter()
        .find(|t| t.file == "encoder" && t.key == "hidden_states_tap")
        .expect("the encoder tap is still dumped");
    assert_eq!(tap.shape, [1, text.len(), 8]);
    assert_eq!(tap.bytes, f32_le(&ramp(text.len() * 8)));
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one keyframe request: the blend, the layout and the per-step wiring"
)]
fn keyframes_feed_condition_rows_ahead_of_the_state_to_the_dit_only() {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let (encoder, _) = recorder();
    let bundle = params_at("keyframes", IMAGES_SIDE, 512, true, 0.5);
    let state = images_injected();
    let mut exec = AvDiffusionExecutor::new(bundle, encoder)
        .expect("placeholder vae boots")
        .with_hooks(AvHooks {
            initial_state: Some(state.clone()),
            keyframes: Some(images_keyframes()),
            ..AvHooks::default()
        });
    exec.initialize(&mut bridge);
    images_script(&bridge);
    assert_eq!(
        run_with(
            &mut bridge,
            &mut exec,
            &images_prompt(),
            true,
            &image_conditions()
        ),
        [0, 1, 2]
    );

    // The condition rows the host blended, then the state, in one upload.
    let uploads = bridge.upload_to_gpu_calls();
    let mut image = blended_keyframe_rows(0.5, 0);
    image.extend(blended_keyframe_rows(0.5, 1));
    image.extend(&state.video);
    let image_rows = uploads
        .iter()
        .find(|u| u.src == f32_le(&image))
        .expect("the image rows are [cond; initial state]");
    assert_eq!(
        image_rows.shape,
        [(IMAGES_COND + IMAGES_ROWS) as i64, VIDEO_COLS as i64]
    );
    let image_id = image_rows.tensor_id;
    let init_id = uploads
        .iter()
        .find(|u| u.src == f32_le(&state.video))
        .expect("the state is uploaded on its own")
        .tensor_id;

    // Text, condition, audio and video rows in packing order, then the
    // padding, whose every row reports the source past the last.
    let n_text = images_prompt().len();
    let (audio, video) = (n_text + IMAGES_COND, n_text + IMAGES_COND + AUDIO_ROWS);
    let seq = (video + IMAGES_ROWS).next_multiple_of(64);
    let row_source = uploads
        .iter()
        .map(|u| i64_le(&u.src))
        .find(|v| v.len() == seq && v[..n_text].iter().copied().eq(0..n_text as i64))
        .expect("row_source upload");
    let n_image = IMAGES_COND + IMAGES_ROWS;
    // The condition rows read the image rows from their top, in order.
    for (k, &r) in row_source[n_text..audio].iter().enumerate() {
        assert_eq!(r, (n_text + k) as i64, "condition row {k}");
    }
    assert_eq!(row_source[audio], (n_text + n_image) as i64);
    assert_eq!(row_source[video], (n_text + IMAGES_COND) as i64);
    assert_eq!(row_source[seq - 1], (n_text + n_image + AUDIO_ROWS) as i64);
    let target = uploads
        .iter()
        .find(|u| u.shape == [IMAGES_ROWS as i64] && u.dtype == Dtype::Int64)
        .expect("video_target_rows upload");
    assert_eq!(i64_le(&target.src)[0], video as i64);

    // The condition rows read the video AdaLN set at their own timestep.
    let _ = uploads
        .iter()
        .map(|u| i64_le(&u.src))
        .find(|v| v.len() == seq && v[n_text..audio].iter().all(|&r| r == 3))
        .expect("step 0 adaln_index tags the condition rows 3");

    // Before each step the state lands behind the condition rows.
    let copies = bridge.copy_tensor_range_calls();
    assert_eq!(copies.len(), NUM_STEPS as usize);
    let row_bytes = VIDEO_COLS * 4;
    for (step, c) in copies.iter().enumerate() {
        let from = if step == 0 {
            init_id
        } else {
            Some(NEXT_VIDEO + step as u32 - 1)
        };
        assert_eq!(
            (c.dst_id, c.dst_offset, c.src_id, c.src_offset, c.byte_len),
            (
                image_id,
                IMAGES_COND * row_bytes,
                from,
                0,
                IMAGES_ROWS * row_bytes
            ),
            "step {step}"
        );
    }
    // denoise_compute's video_rows (slot 0) reads the image rows on every
    // step; denoise_predict's latents_video (slot 0) the state.
    let image_id = image_id.expect("uploaded");
    let wires = bridge.wire_slot_calls();
    let slot0: Vec<Option<u32>> = wires
        .iter()
        .filter(|c| c.slot_idx == 0)
        .map(|c| c.tensor_id)
        .collect();
    assert_eq!(
        slot0.iter().filter(|&&id| id == Some(image_id)).count(),
        NUM_STEPS as usize
    );
    for step in 1..NUM_STEPS {
        assert!(
            wired(&bridge, 0, NEXT_VIDEO + step - 1),
            "denoise_predict reads the state at step {step}"
        );
    }
}

#[test]
#[should_panic(expected = "injected posterior noise has")]
fn keyframe_noise_of_the_wrong_size_is_refused() {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let (encoder, _) = recorder();
    let bundle = params_at("badkf", IMAGES_SIDE, 512, true, 0.5);
    let mut k = images_keyframes();
    k.posterior_eps = Some(vec![0.0; KEYFRAME_LATENT - 1]);
    let mut exec = AvDiffusionExecutor::new(bundle, encoder)
        .expect("placeholder vae boots")
        .with_hooks(AvHooks {
            keyframes: Some(k),
            ..AvHooks::default()
        });
    exec.initialize(&mut bridge);
    images_script(&bridge);
    run_with(
        &mut bridge,
        &mut exec,
        &images_prompt(),
        true,
        &image_conditions(),
    );
}

#[test]
fn a_v1_bundle_is_refused() {
    let mut p = params("v1", false);
    p.manifest.schema_version = 1;
    let (encoder, _) = recorder();
    let Err(msg) = AvDiffusionExecutor::new(p, encoder) else {
        panic!("a schema v1 bundle must be refused");
    };
    assert!(msg.contains("DiffusionExecutor"), "{msg}");
}

/// The same fixture with `drop`'s stages removed, and every `source` that
/// names one of them, so a bundle can be built that declares no vision and no
/// keyframe path (a t2va-only bundle, as the manifests were before those
/// stages landed).
fn params_without(tag: &str, drop: &[&str]) -> DiffusionParams {
    let mut params = params(tag, true);
    drop_stages(&mut params, drop);
    params
}

/// Removes `drop`'s stages and every `source` that names one of them.
fn drop_stages(params: &mut DiffusionParams, drop: &[&str]) {
    let manifest = &mut params.manifest;
    manifest.stages.retain(|s| !drop.contains(&s.name.as_str()));
    for stage in &mut manifest.stages {
        for input in &mut stage.inputs {
            if input
                .source
                .as_ref()
                .is_some_and(|r| drop.contains(&r.stage.as_str()))
            {
                input.source = None;
            }
        }
    }
}

fn job_with(conditions: Vec<DiffusionCondition>) -> DiffusionJob {
    DiffusionJob {
        num_denoise_steps: NUM_STEPS,
        seed: 7,
        guidance: 0.0,
        duration_s: Some(DURATION_S),
        skip_video: true,
        conditions,
        conditioning_images: Arc::default(),
        video: None,
    }
}

/// A request asking for a path the bundle does not declare used to panic on
/// the prefill's `expect("... (validated)")` assumptions, mid-batch. It is
/// refused by name instead, before submission; text-only requests pass.
#[test]
fn a_request_for_a_path_the_bundle_does_not_declare_is_refused_by_name() {
    let no_vision = params_without("no-vision", &["h3_vision_encoder"]);
    let exec = AvDiffusionExecutor::new(no_vision, recorder().0)
        .expect("a bundle without a vision stage is servable");
    assert_eq!(
        exec.capabilities(),
        AvCapabilities {
            vision: false,
            keyframe: true,
        }
    );
    assert_eq!(
        exec.keyframe_presentation(),
        Err(ConditionError::KeyframesUnsupported)
    );

    let no_keyframe = params_without("no-keyframe", &["h3_keyframe_vae_encoder"]);
    let exec = AvDiffusionExecutor::new(no_keyframe, recorder().0)
        .expect("a bundle without a keyframe stage is servable");
    assert_eq!(
        exec.capabilities(),
        AvCapabilities {
            vision: true,
            keyframe: false,
        }
    );
    assert_eq!(
        exec.keyframe_presentation(),
        Err(ConditionError::KeyframesUnsupported)
    );
    assert_eq!(exec.validate_request(&job_with(Vec::new())), Ok(()));
    assert_eq!(
        exec.validate_request(&job_with(image_conditions())),
        Err(AvRequestError::KeyframesUnsupported)
    );

    // Every stage on a canvas the tower takes, but no image sections: a t2va
    // bundle. Keyframes are refused by that name.
    let mut t2va = params_at("no-presentation-256", IMAGES_SIDE, 512, true, 0.5);
    t2va.manifest.image_presentation = None;
    t2va.manifest.image_preprocess = None;
    let exec = AvDiffusionExecutor::new(t2va, recorder().0)
        .expect("a bundle without image sections is servable");
    assert_eq!(
        exec.keyframe_presentation(),
        Err(ConditionError::KeyframesNeedImagePresentation)
    );
    assert_eq!(exec.validate_request(&job_with(Vec::new())), Ok(()));
    assert_eq!(
        exec.validate_request(&job_with(image_conditions())),
        Err(AvRequestError::KeyframesNeedImagePresentation)
    );
    assert!(
        AvRequestError::KeyframesNeedImagePresentation
            .to_string()
            .contains("image_preprocess")
    );
}

/// A bundle whose `image_preprocess` the executor cannot build a
/// preprocessor from is refused at load, by the section's name.
#[test]
fn an_image_preprocess_the_executor_cannot_bind_refuses_the_bundle() {
    type Edit = fn(&mut engine_core::ImagePreprocess);
    let cases: [(&str, Edit); 3] = [
        ("names no image preprocessor", |p| {
            p.profile = "other".into();
        }),
        ("pixel budget", |p| p.min_pixels = 4096),
        ("disagrees with the qwen3_5 profile", |p| p.merge_size = 4),
    ];
    for (needle, edit) in cases {
        let mut p = params_at("bad-preprocess", IMAGES_SIDE, 512, true, 0.5);
        edit(
            p.manifest
                .image_preprocess
                .as_mut()
                .expect("the fixture preprocesses images"),
        );
        let Err(err) = AvDiffusionExecutor::new(p, recorder().0) else {
            panic!("{needle}: the bundle must be refused");
        };
        assert!(err.starts_with("image_preprocess"), "{needle}: {err}");
        assert!(err.contains(needle), "{needle}: {err}");
    }
}

/// The manifest alone installs the keyframe path: with no hooks (as
/// `engine-cli` boots it), a bundle carrying `image_presentation` and
/// `image_preprocess` on a canvas the tower takes serves a keyframe request,
/// drawing its own noise: each keyframe encode gets the posterior noise of
/// the reference's fixed seed (42), on the executor's posterior-noise stream.
#[test]
fn the_manifest_alone_serves_keyframes() {
    // engine-cli's construction: the bundle and an encoder, nothing else.
    let served = engine_rt::new_diffusion_executor(
        params_at("manifest-only-cli", IMAGES_SIDE, 512, true, 0.5),
        Some(recorder().0),
    )
    .expect("the full fixture is servable");
    assert_eq!(
        served.facts().keyframe_presentation,
        Ok(images_presentation())
    );

    let mut bridge = FakeBridge::new().with_execute_recording();
    let p = params_at("manifest-only", IMAGES_SIDE, 512, true, 0.5);
    let mut exec = AvDiffusionExecutor::new(p, recorder().0).expect("the full fixture is servable");
    assert_eq!(exec.keyframe_presentation(), Ok(images_presentation()));
    assert_eq!(exec.validate_request(&job_with(image_conditions())), Ok(()));
    exec.initialize(&mut bridge);
    images_script(&bridge);
    assert_eq!(
        run_with(
            &mut bridge,
            &mut exec,
            &images_prompt(),
            true,
            &image_conditions()
        ),
        [0, 1, 2]
    );
    let order = dispatched_stages(
        &bridge,
        &[
            "h3_vision_encoder",
            "h3_text_encoder",
            "h3_keyframe_vae_encoder",
            "denoise_compute",
            "denoise_predict",
            "audio_vae_decode",
        ],
    );
    assert_eq!(
        order[..4],
        [
            "h3_vision_encoder",
            "h3_text_encoder",
            "h3_keyframe_vae_encoder",
            "h3_keyframe_vae_encoder"
        ]
    );
    // `KEYFRAME_EPS_SEED ^ KEYFRAME_EPS_STREAM` in the executor (seed 42).
    let eps = engine_core::diffusion_schedule::seeded_normal_latents(
        0x2a ^ 0x6b66_6570_735f_7374,
        KEYFRAME_LATENT,
    );
    let eps_uploads = bridge
        .upload_to_gpu_calls()
        .iter()
        .filter(|u| u.src == f32_le(&eps))
        .count();
    assert_eq!(eps_uploads, 2, "one seeded posterior noise per keyframe");
}

/// A manifest with `image_presentation` and `image_preprocess` promises
/// keyframe serving, so a bundle that cannot keep it is refused at load, by
/// what is missing: a vision or keyframe stage, a step stage that reads the
/// condition rows, or a canvas the vision tower takes unresized at the
/// presentation's `pads_per_image`.
#[test]
fn image_sections_on_a_bundle_that_cannot_serve_keyframes_refuse_it() {
    let mut no_vision = params_at("sections-no-vision", IMAGES_SIDE, 512, true, 0.5);
    drop_stages(&mut no_vision, &["h3_vision_encoder"]);
    let mut no_keyframe = params_at("sections-no-keyframe", IMAGES_SIDE, 512, true, 0.5);
    drop_stages(&mut no_keyframe, &["h3_keyframe_vae_encoder"]);
    let mut no_img_rows = params_at("sections-no-img-rows", IMAGES_SIDE, 512, true, 0.5);
    for stage in &mut no_img_rows.manifest.stages {
        for input in &mut stage.inputs {
            if input.kind == engine_core::diffusion::StageInputKind::VideoImgRows {
                input.kind = engine_core::diffusion::StageInputKind::VideoLatents;
            }
        }
    }
    let mut pads_mismatch = params_at("sections-pads", IMAGES_SIDE, 512, true, 0.5);
    pads_mismatch
        .manifest
        .image_presentation
        .as_mut()
        .expect("the fixture presents images")
        .pads_per_image += 1;
    let cases = [
        ("no vision stage", no_vision),
        ("no keyframe stage", no_keyframe),
        ("no step stage reads video_img_rows", no_img_rows),
        ("pads_per_image is not the tower's", pads_mismatch),
        (
            "a canvas the tower resizes",
            tiny_with_image_sections("sections-32", true),
        ),
    ];
    let unsupported = ConditionError::KeyframesUnsupported.to_string();
    for (case, p) in cases {
        let Err(err) = AvDiffusionExecutor::new(p.clone(), recorder().0) else {
            panic!("{case}: the bundle must be refused");
        };
        assert!(
            err.contains("image_presentation and image_preprocess are set"),
            "{case}: {err}"
        );
        assert!(err.contains(&unsupported), "{case}: {err}");
        // engine-cli's construction refuses it the same way.
        let Err(cli) = engine_rt::new_diffusion_executor(p, Some(recorder().0)) else {
            panic!("{case}: engine-cli must refuse the bundle");
        };
        assert_eq!(cli, err, "{case}");
    }
    assert!(unsupported.contains("video_img_rows"));
}

/// The mesh variant of the tiny bundle: two registered devices, and the
/// denoise stage's graph spanning both, as the H3 exporter writes it.
fn mesh_params(tag: &str) -> DiffusionParams {
    let mut p = params(tag, false);
    p.manifest.devices.ordinals = vec![0, 1];
    for stage in &mut p.manifest.stages {
        if stage.name == "denoise_compute" {
            stage.placement = StagePlacement::Mesh;
        }
    }
    // The exporter collapses a replicated weight's per-device shards into one
    // entry under the base name, and the loader binds that entry under the
    // name the file holds; no per-device alias is invented.
    let header = r#"{"dit.weight":{"dtype":"F32","shape":[8],"data_offsets":[0,32]}}"#.to_string();
    let mut file = u64::try_from(header.len())
        .expect("short header")
        .to_le_bytes()
        .to_vec();
    file.append(&mut header.into_bytes());
    file.extend_from_slice(&[7u8; 32]);
    fs::write(
        p.bundle_dir.join("denoise_compute.weights.safetensors"),
        file,
    )
    .expect("write one-copy weights");
    p
}

/// The extent the toy mesh graph declares for its collective signal slot: the
/// H3 bundle's own figure, larger than the runtime's `Signals.NUM_BYTES`
/// (269,484,032 B), so a boot that defaulted to the constant would undersize
/// the collectives.
const SIGNAL_EXTENT: i64 = 294_387_728;

/// Declare `denoise_compute`'s MEF inputs to the fake bridge, signal slot
/// included (slot 13, after the stage's 13 tensor inputs). A real bridge reads
/// these from the MEF; the fake has no shapes unless a test gives it some, and
/// the executor refuses to size a mesh stage's signal buffers without them.
fn declare_denoise_compute_inputs(bridge: &FakeBridge) {
    let tensor = || DeclaredTensor {
        dtype: Dtype::Bfloat16,
        shape: Some(vec![Some(1)]),
        device: None,
    };
    let mut declared: Vec<DeclaredTensor> = (0..13).map(|_| tensor()).collect();
    declared.push(DeclaredTensor {
        dtype: Dtype::Uint8,
        shape: Some(vec![Some(
            u64::try_from(SIGNAL_EXTENT).expect("the extent is positive"),
        )]),
        device: None,
    });
    bridge.set_submodel_tensors("", TensorSide::Inputs, declared);
}

/// A mesh stage binds its weights file's entry under the name the file holds:
/// one name, one address. The pre-union loader rewrote that name per device as
/// `._shard.<i>` and aliased N names onto one copy; the graph asks for the name
/// it declared, so the rewrite bound none of what it looks up.
#[test]
fn a_mesh_stage_binds_the_one_copy_under_its_own_name() {
    let mut bridge = FakeBridge::new();
    declare_denoise_compute_inputs(&bridge);
    let (encoder, _) = recorder();
    let mut exec = AvDiffusionExecutor::new(mesh_params("mesh-bind"), encoder).expect("2 devices");
    exec.initialize(&mut bridge);

    let bindings = bridge.weight_bindings();
    assert_eq!(bindings.len(), 1, "one weights-bearing stage: {bindings:?}");
    let bound = &bindings[0];
    assert_eq!(bound.names, ["dit.weight"], "the name the file holds");
    assert_eq!(bound.addresses.len(), 1, "bound once: {bound:?}");
}

/// A mesh stage takes one signal buffer per device, sized by the extent its MEF
/// declares, wired into the slots after its tensor inputs; the primary stages
/// take none.
#[test]
fn a_mesh_stage_gets_one_signal_buffer_per_device() {
    let mut bridge = FakeBridge::new();
    declare_denoise_compute_inputs(&bridge);
    let (encoder, _) = recorder();
    let mut exec =
        AvDiffusionExecutor::new(mesh_params("mesh-signals"), encoder).expect("2 devices");
    exec.initialize(&mut bridge);

    let signals: Vec<_> = bridge
        .alloc_calls()
        .into_iter()
        .filter(|c| c.name.starts_with("_diffusion_stage_signal"))
        .collect();
    assert_eq!(signals.len(), 2, "one per device: {signals:?}");
    assert_eq!(signals[0].name, "_diffusion_stage_signal_d0");
    assert_eq!(signals[1].name, "_diffusion_stage_signal_d1");
    for (call, device) in signals.iter().zip([0, 1]) {
        assert_eq!(call.device_index, device);
        assert_eq!(
            call.shape,
            [SIGNAL_EXTENT],
            "sized from the MEF's declared slot, not Signals.NUM_BYTES"
        );
        assert_eq!(call.dtype, Dtype::Uint8);
    }
    // denoise_compute declares 13 inputs; the buffers follow them.
    let wired: Vec<usize> = bridge
        .wire_slot_calls()
        .iter()
        .filter(|c| signals.iter().any(|s| c.tensor_id == Some(s.id)))
        .map(|c| c.slot_idx)
        .collect();
    assert_eq!(wired, [13, 14], "after the mesh stage's tensor inputs");
}

#[test]
fn a_one_device_bundle_allocates_no_signal_buffers() {
    let mut bridge = FakeBridge::new();
    let (encoder, _) = recorder();
    let mut exec = AvDiffusionExecutor::new(params("one-device", false), encoder).expect("v2");
    exec.initialize(&mut bridge);
    assert!(
        !bridge
            .alloc_calls()
            .iter()
            .any(|c| c.name.contains("_diffusion_stage_signal")),
        "a primary-only bundle allocates no collective buffers"
    );
    assert!(
        bridge.weight_bindings().is_empty(),
        "the fixture's weight files are empty, so nothing binds"
    );
}

/// The export-to-load contract for replicated weights, on the writer's own
/// output: `testdata/replicated_externals` is what gen-mef's
/// `export_replicated_externals` writes (its test pins the bytes), an H3
/// bundle whose mesh `denoise_compute` graph asks for `w._shard.0` and
/// `w._shard.1` while the file stores `w` once. The bundle is served from that
/// directory as written, and every per-rank name binds to the one stored copy.
#[test]
fn a_writer_emitted_mesh_stage_binds_every_per_rank_name() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/testdata/replicated_externals");
    let manifest: BundleManifest = serde_json::from_str(
        &fs::read_to_string(dir.join("bundle.json")).expect("read the writer's manifest"),
    )
    .expect("the writer's manifest parses");
    let external = manifest
        .stages
        .iter()
        .find(|s| s.name == "denoise_compute")
        .expect("the fixture compiles denoise_compute")
        .external_weights
        .clone();
    assert!(
        external.iter().any(|n| n.contains("._shard.")),
        "the fixture declares per-rank names: {external:?}"
    );

    let mut bridge = FakeBridge::new();
    declare_denoise_compute_inputs(&bridge);
    let mut exec = AvDiffusionExecutor::new(
        DiffusionParams {
            bundle_dir: dir,
            manifest,
        },
        recorder().0,
    )
    .expect("the writer's bundle is servable");
    exec.initialize(&mut bridge);

    let bindings = bridge.weight_bindings();
    assert_eq!(bindings.len(), 1, "one weights-bearing stage: {bindings:?}");
    let bound = &bindings[0];
    for name in &external {
        assert!(
            bound.address_of(name).is_some(),
            "'{name}' is not bound: {bound:?}"
        );
    }
    assert_eq!(
        bound.address_of("w._shard.0"),
        bound.address_of("w._shard.1"),
        "both ranks bind the one stored copy"
    );
    assert_eq!(bound.address_of("w._shard.0"), bound.address_of("w"));
}
