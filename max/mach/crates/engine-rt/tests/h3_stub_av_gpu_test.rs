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
//! Audio-video serving on a GPU: the real `RuntimeBridge` and
//! [`AvDiffusionExecutor`] over the tiny MiniMax-H3 stub bundle, driven one
//! batch per denoise step as the engine loop drives it, with a recording
//! encoder in place of the mux.
//!
//! The stub stages are not the model, so this checks the wiring and the
//! output contract, not numerics: the frames the executor hands the encoder
//! (count, size, the mid-gray `u8` level the stub decode emits) and the WAV
//! of its audio. mp4 legality is av-mux's own test (`executor_shaped_clip`).
//! It lives here rather than in engine-driver because the Bazel builds of
//! engine-driver's tests abort at load on `x86_64` Linux (two abseil copies
//! through the dkv and nixl features).
//!
//! Bazel builds the bundle on a CPU action for the GPU
//! (`:h3_stub_av_bundle`) and sets `H3_STUB_AV_BUNDLE`; elsewhere the test
//! skips when it is unset, as `diffusion_byte_gate` does:
//!
//! ```text
//! ./bazelw test //max/mach/crates/engine-rt:h3_stub_av_gpu_test
//! ```

use std::{
    path::Path,
    sync::{Arc, Mutex},
};

use engine_core::{
    Config, ModelParams, ReadyBatch, RequestId, SequenceInfo,
    diffusion::{DiffusionJob, DiffusionParams, GeneratedAudioVideo},
    minimax_h3_packing::RequestShape,
    traits::Executor as _,
};
use engine_rt::{AvDiffusionExecutor, AvEncodeInput, RuntimeBridge};

const DURATION_S: f64 = 4.0;
const STEPS: u32 = 2;
const SEED: u64 = 7;
const PROMPT: [i64; 5] = [1001, 1002, 1003, 1004, 1005];
const ID: RequestId = RequestId(1);
/// What the recording encoder returns, so the test can see the executor
/// stored the encoder's bytes as the clip's container.
const CONTAINER: &[u8] = b"recorded";

/// The bridge booted as the engine's diffusion path boots it: the
/// weight-free `denoise_predict` MEF stands in for the mandatory main model
/// (max/mach/docs/diffusion.md, Boot).
fn bridge(bundle: &Path, params: &DiffusionParams) -> RuntimeBridge {
    let manifest = &params.manifest;
    let main = manifest
        .stages
        .iter()
        .find(|s| s.name == "denoise_predict")
        .and_then(|s| s.mef.as_deref())
        .expect("a compiled denoise_predict stage");
    let utf8 = |p: std::path::PathBuf| p.to_str().expect("UTF-8 bundle path").to_owned();
    let geometry = &manifest.geometry;
    let config = Config {
        model_path: utf8(bundle.join(main)),
        weights_path: utf8(bundle.join("main_weights")),
        max_batch_size: 1,
        max_seq_len: (geometry.max_prompt_tokens + manifest.schedule.max_steps + 1) as usize,
        device_memory_utilization: 0.0,
        gpu_ordinal: manifest.devices.ordinals[0] as usize,
        diffusion: Some(params.clone()),
        ..Config::default()
    };
    let model = ModelParams {
        name: manifest.model_id.clone(),
        kv_cache_configs: smallvec::smallvec![],
        vocab_size: geometry.vocab_size as usize,
        eos_token_ids: smallvec::smallvec![],
        ..ModelParams::default()
    };
    let mut rt = RuntimeBridge::new();
    rt.initialize(&config, &model);
    rt
}

/// Step `step`'s batch, as the scheduler hands it over: the prompt on the
/// prefill step, one decode row after it.
fn batch(step: u32) -> ReadyBatch {
    let job = Arc::new(DiffusionJob {
        num_denoise_steps: STEPS,
        seed: SEED,
        guidance: 0.0,
        duration_s: Some(DURATION_S),
        skip_video: false,
        conditions: Vec::new(),
        conditioning_images: Arc::default(),
        video: None,
    });
    let prefilling = step == 0;
    let tokens: &[i64] = if prefilling { &PROMPT } else { &[] };
    let mut b = ReadyBatch {
        batch_id: u64::from(step) + 1,
        ..ReadyBatch::default()
    };
    b.sequences.push(SequenceInfo {
        id: ID,
        is_prefilling: prefilling,
        active_tokens: tokens.iter().copied().collect(),
        diffusion: Some(job),
        ..SequenceInfo::default()
    });
    b
}

fn le_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn le_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn checked_stereo_wav(clip: &GeneratedAudioVideo, samples: usize) -> Vec<u8> {
    let wav = av_mux::encode_wav(
        &clip.pcm_planar,
        clip.audio_channels,
        clip.audio_sample_rate,
    );
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(&wav[12..16], b"fmt ");
    assert_eq!(le_u16(&wav, 20), 1, "PCM");
    assert_eq!(le_u16(&wav, 22), 2, "stereo");
    assert_eq!(le_u32(&wav, 24), 32_000);
    assert_eq!(le_u16(&wav, 34), 16, "16-bit");
    assert_eq!(&wav[36..40], b"data");
    assert_eq!(le_u32(&wav, 40) as usize, samples * 2 * 2);
    assert_eq!(wav.len(), 44 + samples * 4);
    wav
}

fn record_clip_evidence(
    input: &AvEncodeInput,
    clip: &GeneratedAudioVideo,
    samples: usize,
    wav: &[u8],
    encoder_calls: usize,
) {
    let (lo, hi) = input
        .frames
        .iter()
        .flatten()
        .fold((u8::MAX, u8::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let evidence = format!(
        "h3 stub AV clip: {} encoder call(s); {} frames {}x{} at {} fps, RGB8 values {lo}..={hi}; \
         {} PCM samples x {} ch at {} Hz; WAV PCM 16-bit, {} ch, {} Hz, {} frames, {} bytes; \
         phases {:?}\n",
        encoder_calls,
        input.frames.len(),
        input.width,
        input.height,
        input.fps,
        samples,
        clip.audio_channels,
        clip.audio_sample_rate,
        le_u16(wav, 22),
        le_u32(wav, 24),
        le_u32(wav, 40) as usize / 4,
        wav.len(),
        clip.phase_seconds,
    );
    print!("{evidence}");
    // The per-process runner keeps only failing tests' output, so the
    // evidence of a pass goes to Bazel's undeclared test outputs as well.
    if let Some(dir) = std::env::var_os("TEST_UNDECLARED_OUTPUTS_DIR") {
        std::fs::write(Path::new(&dir).join("h3_stub_av_evidence.txt"), &evidence)
            .expect("write the evidence");
    }
}

#[test]
fn stub_bundle_serves_a_clip_with_the_output_contract() {
    let Some(bundle) = std::env::var_os("H3_STUB_AV_BUNDLE") else {
        eprintln!("H3_STUB_AV_BUNDLE is unset: skipping (bazel sets it on the GPU lane)");
        return;
    };
    // The Bazel build of engine-telemetry has `otel`, whose exporter spawns
    // onto the current Tokio runtime.
    let tokio = tokio::runtime::Runtime::new().expect("a Tokio runtime");
    let _tokio = tokio.enter();
    engine_telemetry::init();
    engine_rt::ensure_mojo_jit_lib_paths();
    let bundle = Path::new(&bundle);
    let params = DiffusionParams::load(bundle).expect("the stub bundle validates");
    let output = params
        .manifest
        .output
        .as_ref()
        .expect("a schema v2 bundle")
        .clone();
    let geometry = params.manifest.geometry.clone();

    let recorded: Arc<Mutex<Vec<AvEncodeInput>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&recorded);
    let encoder = Box::new(move |input: AvEncodeInput| {
        sink.lock().expect("recorder lock").push(input);
        Ok(CONTAINER.to_vec())
    });
    let mut rt = bridge(bundle, &params);
    let mut exec = AvDiffusionExecutor::new(params, encoder).expect("the stub bundle boots");
    exec.initialize(&mut rt);
    let store = exec
        .facts()
        .audio_video_outputs
        .expect("the AV executor has a store");
    for step in 0..STEPS {
        let result = exec.execute(&mut rt, batch(step));
        let token = result.sampled_tokens[0][0]
            .get()
            .expect("one token per step");
        assert_eq!(
            usize::try_from(token).expect("a step index"),
            step as usize,
            "the step index streams"
        );
    }
    let clip = store.take(ID).expect("the finished clip is in the store");
    let shape = RequestShape::for_duration(DURATION_S);

    let inputs = recorded.lock().expect("recorder lock");
    assert_eq!(inputs.len(), 1, "one encoder call per clip");
    let input = &inputs[0];
    assert_eq!(
        (input.width, input.height),
        (geometry.width, geometry.height)
    );
    assert_eq!(input.fps, output.video.fps);
    assert_eq!(
        (input.sample_rate, input.channels),
        (output.audio.sample_rate, 2)
    );
    assert_eq!(
        input.frames.len(),
        shape.frames,
        "the request's 17n + 5 frames"
    );
    assert_eq!(clip.frames as usize, shape.frames);
    let pixels = (input.width * input.height) as usize;
    for (i, frame) in input.frames.iter().enumerate() {
        assert_eq!(frame.len(), pixels * 3, "frame {i} is packed RGB8");
        // The stub decode emits 0.5 + a small fold of its inputs, so a
        // saturated byte means a lost or garbled frame (NaN maps to 0).
        assert!(
            frame.iter().all(|&v| (1..=254).contains(&v)),
            "frame {i} leaves the stub's mid-gray range"
        );
    }

    let samples = shape.audio_t * output.audio.samples_per_latent as usize;
    assert_eq!(input.pcm_interleaved.len(), samples * 2);
    assert!(
        input
            .pcm_interleaved
            .iter()
            .all(|s| s.is_finite() && s.abs() <= 1.0)
    );
    assert_eq!(clip.pcm_planar.len(), samples * 2);
    assert_eq!(clip.container.as_deref(), Some(CONTAINER));

    let wav = checked_stereo_wav(&clip, samples);

    record_clip_evidence(input, &clip, samples, &wav, inputs.len());
}
