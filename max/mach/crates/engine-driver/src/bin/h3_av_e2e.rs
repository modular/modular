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
//! `h3_av_e2e`: one MiniMax-H3 text-to-audio-video request through the real
//! engine, in process: a prompt and an exported schema v2 bundle in,
//! `out.mp4` and `out.wav` out. It prints the request plan and the wall time
//! of each phase.
//!
//! ```text
//! h3_av_e2e --bundle <dir> (--prompt <text> --tokenizer <tokenizer.json|dir>
//!           | --prompt-tokens <file.i64>) --duration-s <f> --steps <n>
//!           --seed <n> --out-dir <dir> [--skip-video]
//! ```
//!
//! `--prompt` encodes the raw text with the checkpoint's `tokenizer.json`,
//! no chat template and no special tokens, as the H3 pipeline does.
//! `--prompt-tokens` reads little-endian i64 ids instead. Either is the plain
//! prompt: with keyframes the engine adds the image blocks. `--skip-video`
//! decodes and writes the audio only (the bundle's `vae_decode` may then be
//! a placeholder). See `max/mach/docs/diffusion.md` for the recipe.
//!
//! Opt-in environment variables. The first two compare a run against an
//! `SGLang` reference capture; the third checks host-side changes for
//! byte-identical frames.
//! - `H3_E2E_INIT_STATE=<file|dir>` replaces the seeded initial state with
//!   the `video_rows` and `audio_rows` f32 tensors of a safetensors file (a
//!   directory means its `inputs_initial_latent.safetensors`).
//! - `H3_E2E_INIT_ENCODER=<file|dir>` replaces the text encoder's output
//!   with the `hidden_states_tap` tensor of a safetensors file (a directory
//!   means its `encoder.safetensors`).
//! - `H3_E2E_KEYFRAMES=<dir>` makes the request first/last-frame to video,
//!   at the keyframe `frame_index` values of its `inputs_request.json`
//!   (0 first, -1 last). The request carries one keyframe condition per
//!   value, in that order, with the images of `H3_E2E_KEYFRAME_IMAGES`; the
//!   bundle's keyframe encoder produces the condition rows from them. The
//!   engine builds the prompt's image blocks ahead of the plain prompt from
//!   the bundle manifest's `image_presentation`, as for a served request.
//! - `H3_E2E_KEYFRAME_IMAGES=<png0>,<png1>` are the keyframe images, one per
//!   `frame_index` value above and in the same order. Mach runs the bundle's
//!   vision stage over them before the text encoder, instead of injecting
//!   the encoder output, and hands the same canvases to the keyframe
//!   encoder. It needs `H3_E2E_KEYFRAMES` for the keyframes' `frame_index`
//!   values; the image preprocessing comes from the bundle manifest's
//!   `image_preprocess`, as for a served request.
//! - `H3_E2E_KEYFRAME_NOISE=<file|dir>` replaces the two noise draws the
//!   reference makes with `torch.randn`, so a capture can be replayed bit
//!   for bit: `posterior_eps`, the posterior noise every keyframe of a
//!   request shares, and `aug_noise`, the condition-noise frame the host
//!   blends the clean rows with. Both are F32 `[channels, h, w]` (a
//!   directory means its `keyframe_noise.safetensors`). Mach's own draws
//!   come from its generator, not torch's, so parity needs this file.
//! - `H3_E2E_DUMP_DIR=<dir>` writes `<dir>/<file>.safetensors` for every
//!   file the executor dumps (see `engine_rt::AvHooks`), with the
//!   reference capture's file stems and tensor names. A request with images
//!   adds `vision_encoder.safetensors`: the eight vision-stage inputs as fed
//!   (`in.<input>`) and its four outputs (`output0`.., the image rows the
//!   text encoder consumes), so the stage's own numerics can be compared
//!   against a reference that runs it on the same arrays.
//! - `H3_E2E_FRAMES_RAW=<file>` writes the RGB8 HWC frames the muxer
//!   received, concatenated, and prints their sha256. The frames are copied
//!   inside the encode phase and written after the request.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::ExitCode,
    sync::{Arc, Mutex},
    time::Instant,
};

use engine_core::{
    ConditionKind, ConditionRole, Config, DiffusionCondition, Dtype, ModelParams, Submission,
    SubmitKind,
    diffusion::{DiffusionParams, GeneratedAudioVideo},
    diffusion_condition::sniff_keyframe_media_type,
    minimax_h3_packing::RequestShape,
};
use engine_driver::Engine;
use engine_rt::{
    AvDiffusionExecutor, AvDumpTensor, AvEncodeInput, AvEncoder, AvHooks, AvKeyframes, AvStateRows,
    AvTensorBytes,
};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy};
use sha2::{Digest, Sha256};
use tracing::debug;

struct Args {
    bundle: PathBuf,
    prompt: Option<String>,
    tokenizer: Option<PathBuf>,
    prompt_tokens: Option<PathBuf>,
    duration_s: f64,
    steps: u32,
    seed: u64,
    out_dir: PathBuf,
    skip_video: bool,
}

const USAGE: &str = "usage: h3_av_e2e --bundle <dir> (--prompt <text> --tokenizer \
                     <tokenizer.json|dir> | --prompt-tokens <file.i64>) --duration-s <f> \
                     --steps <n> --seed <n> --out-dir <dir> [--skip-video]";

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let (mut bundle, mut prompt, mut tokenizer, mut prompt_tokens) = (None, None, None, None);
    let (mut duration_s, mut steps, mut seed, mut out_dir) = (None, None, None, None);
    let mut skip_video = false;
    while let Some(flag) = it.next() {
        if flag == "--skip-video" {
            skip_video = true;
            continue;
        }
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--bundle" => bundle = Some(PathBuf::from(value)),
            "--prompt" => prompt = Some(value),
            "--tokenizer" => tokenizer = Some(PathBuf::from(value)),
            "--prompt-tokens" => prompt_tokens = Some(PathBuf::from(value)),
            "--duration-s" => {
                duration_s = Some(value.parse().map_err(|e| format!("--duration-s: {e}"))?);
            }
            "--steps" => steps = Some(value.parse().map_err(|e| format!("--steps: {e}"))?),
            "--seed" => seed = Some(value.parse().map_err(|e| format!("--seed: {e}"))?),
            "--out-dir" => out_dir = Some(PathBuf::from(value)),
            other => return Err(format!("unknown flag {other}")),
        }
    }
    if prompt.is_some() == prompt_tokens.is_some() {
        return Err("give exactly one of --prompt and --prompt-tokens".to_string());
    }
    if prompt.is_some() && tokenizer.is_none() {
        return Err("--prompt needs --tokenizer".to_string());
    }
    Ok(Args {
        bundle: bundle.ok_or("--bundle is required")?,
        prompt,
        tokenizer,
        prompt_tokens,
        duration_s: duration_s.ok_or("--duration-s is required")?,
        steps: steps.ok_or("--steps is required")?,
        seed: seed.ok_or("--seed is required")?,
        out_dir: out_dir.ok_or("--out-dir is required")?,
        skip_video,
    })
}

/// Raw-text token ids, `tok(text, add_special_tokens=False)`.
fn tokenize(tokenizer: &Path, prompt: &str) -> Result<Vec<i64>, String> {
    let (json, dir) = if tokenizer.is_dir() {
        (tokenizer.join("tokenizer.json"), tokenizer.to_path_buf())
    } else {
        let dir = tokenizer
            .parent()
            .map_or_else(PathBuf::new, Path::to_path_buf);
        (tokenizer.to_path_buf(), dir)
    };
    let config = Some(dir.join("tokenizer_config.json")).filter(|p| p.is_file());
    debug!(tokenizer = %json.display(), config = ?config, prompt, "tokenizer input");
    let built = tokenizer_models::dispatch::ArtifactTokenizer::new(
        Some("universal"),
        None,
        None,
        None,
        Some(json),
        config,
    )
    .and_then(|t| t.build("minimax-h3", tokenizer_models::cache::Config::default()))
    .map_err(|e| format!("tokenizer: {e}"))?;
    let ids = built
        .encode_text(prompt)
        .map_err(|status| format!("tokenizer encode failed with status {status}"))?;
    debug!(?ids, "tokenizer output");
    Ok(ids.into_iter().map(i64::from).collect())
}

fn read_tokens(path: &Path) -> Result<Vec<i64>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !bytes.len().is_multiple_of(8) {
        return Err(format!(
            "{}: {} bytes is not whole i64 ids",
            path.display(),
            bytes.len()
        ));
    }
    let ids: Vec<i64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b))
        .collect();
    debug!(path = %path.display(), ?ids, "prompt tokens read");
    Ok(ids)
}

/// The injected encoder: H.264 + AAC in mp4 through av-mux.
fn mux(input: AvEncodeInput) -> Result<Vec<u8>, String> {
    let mut params =
        av_mux::MuxParams::new(input.width, input.height, input.fps, input.sample_rate);
    params.channels = input.channels;
    debug!(
        frames = input.frames.len(),
        samples = input.pcm_interleaved.len(),
        ?params,
        "mux input",
    );
    let frames = input
        .frames
        .into_iter()
        .map(|data| av_mux::RgbFrame { data });
    match av_mux::mux_av(frames, &input.pcm_interleaved, &params) {
        Ok(mp4) => {
            debug!(bytes = mp4.len(), "mux output");
            Ok(mp4)
        }
        Err(e) => {
            debug!(error = %e, "mux failed");
            Err(e.to_string())
        }
    }
}

/// The frames the muxer received, kept for `H3_E2E_FRAMES_RAW`.
type FrameStash = Arc<Mutex<Vec<Vec<u8>>>>;

/// The injected encoder; with a stash it first copies the frames into it.
fn encoder(stash: Option<FrameStash>) -> AvEncoder {
    match stash {
        None => Box::new(mux),
        Some(stash) => Box::new(move |input: AvEncodeInput| {
            stash.lock().expect("frame stash").clone_from(&input.frames);
            mux(input)
        }),
    }
}

/// Writes the stashed frames to `path`, concatenated, and prints their
/// sha256.
fn write_frames(path: &Path, stash: &FrameStash) -> Result<(), String> {
    let frames = std::mem::take(&mut *stash.lock().expect("frame stash"));
    let bytes = frames.concat();
    write(path, &bytes)?;
    println!(
        "frames raw: {} ({} frames, {} bytes) sha256 {:x}",
        path.display(),
        frames.len(),
        bytes.len(),
        Sha256::digest(&bytes),
    );
    Ok(())
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    debug!(path = %path.display(), bytes = bytes.len(), "write");
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// The named tensors of a safetensors file, as `(dtype, shape, bytes)`.
type SafetensorsMap = BTreeMap<String, (String, Vec<usize>, Vec<u8>)>;

fn read_safetensors(path: &Path) -> Result<SafetensorsMap, String> {
    let err = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let bytes = std::fs::read(path).map_err(|e| err(&e))?;
    let (len, rest) = bytes
        .split_first_chunk::<8>()
        .ok_or_else(|| err(&"shorter than the header length"))?;
    let len = usize::try_from(u64::from_le_bytes(*len)).map_err(|e| err(&e))?;
    let (header, data) = rest
        .split_at_checked(len)
        .ok_or_else(|| err(&"header runs past the end"))?;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(header).map_err(|e| err(&e))?;
    let mut out = SafetensorsMap::new();
    for (key, entry) in header {
        if key == "__metadata__" {
            continue;
        }
        let field = |name: &str| {
            entry
                .get(name)
                .ok_or_else(|| err(&format!("tensor {key} has no {name}")))
        };
        let dtype = field("dtype")?.as_str().unwrap_or_default().to_string();
        let shape: Vec<usize> =
            serde_json::from_value(field("shape")?.clone()).map_err(|e| err(&e))?;
        let [begin, end]: [usize; 2] =
            serde_json::from_value(field("data_offsets")?.clone()).map_err(|e| err(&e))?;
        let raw = data
            .get(begin..end)
            .ok_or_else(|| err(&format!("tensor {key} runs past the end")))?;
        out.insert(key, (dtype, shape, raw.to_vec()));
    }
    debug!(path = %path.display(), keys = ?out.keys().collect::<Vec<_>>(), "safetensors read");
    Ok(out)
}

fn write_safetensors(path: &Path, tensors: &[AvDumpTensor]) -> Result<(), String> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for t in tensors {
        let dtype = match t.dtype {
            Dtype::Float32 => "F32",
            Dtype::Bfloat16 => "BF16",
            // The vision stage's inputs are index and length arrays; the dump
            // writer keeps their own dtype rather than casting them.
            Dtype::Int64 => "I64",
            Dtype::Int32 => "I32",
            Dtype::Uint32 => "U32",
            other => return Err(format!("dump of {} has unsupported dtype {other:?}", t.key)),
        };
        header.insert(
            t.key.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": t.shape,
                "data_offsets": [offset, offset + t.bytes.len()],
            }),
        );
        offset += t.bytes.len();
    }
    let mut json = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    // The format pads the header to 8 bytes with spaces.
    json.resize(json.len().next_multiple_of(8), b' ');
    let mut bytes = Vec::with_capacity(8 + json.len() + offset);
    let header_len = u64::try_from(json.len()).expect("header length fits u64");
    bytes.extend_from_slice(&header_len.to_le_bytes());
    bytes.extend_from_slice(&json);
    for t in tensors {
        bytes.extend_from_slice(&t.bytes);
    }
    write(path, &bytes)
}

/// `video_rows` and `audio_rows` from `H3_E2E_INIT_STATE`, as f32 rows.
fn initial_state(path: &Path) -> Result<AvStateRows, String> {
    let file = if path.is_dir() {
        path.join("inputs_initial_latent.safetensors")
    } else {
        path.to_path_buf()
    };
    let mut tensors = read_safetensors(&file)?;
    let mut rows = |key: &str| {
        let (dtype, shape, bytes) = tensors
            .remove(key)
            .ok_or_else(|| format!("{}: no tensor {key}", file.display()))?;
        if dtype != "F32" || shape.len() != 2 {
            return Err(format!(
                "{}: {key} is {dtype} {shape:?}, not 2-D F32 rows",
                file.display()
            ));
        }
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        println!("initial state: {key} {shape:?} from {}", file.display());
        Ok(values)
    };
    Ok(AvStateRows {
        video: rows("video_rows")?,
        audio: rows("audio_rows")?,
    })
}

/// `hidden_states_tap` from `H3_E2E_INIT_ENCODER`, as stored.
fn encoder_output(path: &Path) -> Result<AvTensorBytes, String> {
    let file = if path.is_dir() {
        path.join("encoder.safetensors")
    } else {
        path.to_path_buf()
    };
    let (dtype, shape, bytes) = read_safetensors(&file)?
        .remove("hidden_states_tap")
        .ok_or_else(|| format!("{}: no tensor hidden_states_tap", file.display()))?;
    let dtype = match dtype.as_str() {
        "BF16" => Dtype::Bfloat16,
        "F32" => Dtype::Float32,
        other => {
            return Err(format!(
                "{}: hidden_states_tap is {other}, not BF16 or F32",
                file.display()
            ));
        }
    };
    println!(
        "encoder output: hidden_states_tap {dtype:?} {shape:?} from {}",
        file.display()
    );
    Ok(AvTensorBytes {
        dtype,
        shape,
        bytes,
    })
}

/// The keyframes' `frame_index` values from `H3_E2E_KEYFRAMES`.
fn keyframe_frame_indices(dir: &Path) -> Result<Vec<i32>, String> {
    let request_path = dir.join("inputs_request.json");
    let request: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&request_path).map_err(|e| format!("{}: {e}", request_path.display()))?,
    )
    .map_err(|e| format!("{}: {e}", request_path.display()))?;
    debug!(path = %request_path.display(), %request, "keyframe request read");
    let frame_indices = request["conditions"]
        .as_array()
        .ok_or_else(|| format!("{}: no conditions array", request_path.display()))?
        .iter()
        .filter(|c| c["role"] == "keyframe")
        .map(|c| {
            c["frame_index"]
                .as_i64()
                .and_then(|i| i32::try_from(i).ok())
                .ok_or_else(|| {
                    format!(
                        "{}: keyframe frame_index {} is not an i32",
                        request_path.display(),
                        c["frame_index"],
                    )
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    println!("keyframes: frame_index {frame_indices:?}");
    Ok(frame_indices)
}

/// The two draws `H3_E2E_KEYFRAME_NOISE` carries, from a file or from
/// `<dir>/keyframe_noise.safetensors`: the posterior sample every keyframe
/// shares (the reference's fixed seed) and the condition-noise frame the host
/// blends the clean rows with.
fn keyframe_noise(path: &Path) -> Result<AvKeyframes, String> {
    let file = if path.is_dir() {
        path.join("keyframe_noise.safetensors")
    } else {
        path.to_path_buf()
    };
    let tensors = read_safetensors(&file)?;
    let f32s = |key: &str| -> Result<Option<Vec<f32>>, String> {
        let Some((dtype, shape, bytes)) = tensors.get(key) else {
            return Ok(None);
        };
        if dtype != "F32" || shape.len() != 3 {
            return Err(format!(
                "{}: {key} is {dtype} {shape:?}, not F32 [channels, h, w]",
                file.display()
            ));
        }
        // The tensor is F32: four bytes the element.
        let (words, rest) = bytes.as_chunks::<4>();
        if !rest.is_empty() || shape.iter().copied().product::<usize>() != words.len() {
            return Err(format!(
                "{}: {key} {shape:?} holds {} bytes",
                file.display(),
                bytes.len()
            ));
        }
        Ok(Some(words.iter().map(|b| f32::from_le_bytes(*b)).collect()))
    };
    let eps = f32s("posterior_eps")?;
    let aug = f32s("aug_noise")?;
    if eps.is_none() && aug.is_none() {
        return Err(format!(
            "{}: holds neither posterior_eps nor aug_noise",
            file.display()
        ));
    }
    println!("keyframes: noise injected from {}", file.display());
    Ok(AvKeyframes {
        posterior_eps: eps,
        aug_noise: aug,
    })
}

/// The keyframe images of `H3_E2E_KEYFRAME_IMAGES` (`<png0>,<png1>`, in the
/// capture's keyframe order).
fn keyframe_images(list: &str) -> Result<Vec<Vec<u8>>, String> {
    let mut keyframes = Vec::new();
    for path in list.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        debug!(path, bytes = bytes.len(), "keyframe image read");
        keyframes.push(bytes);
    }
    if keyframes.is_empty() {
        return Err(format!("H3_E2E_KEYFRAME_IMAGES={list}: no image paths"));
    }
    println!(
        "keyframe images: {} from H3_E2E_KEYFRAME_IMAGES",
        keyframes.len()
    );
    Ok(keyframes)
}

/// One keyframe condition per `frame_index` value, paired in order with the
/// image bytes, typed by their header.
fn keyframe_conditions(
    frame_indices: &[i32],
    images: Vec<Vec<u8>>,
) -> Result<Vec<DiffusionCondition>, String> {
    if frame_indices.len() != images.len() {
        return Err(format!(
            "H3_E2E_KEYFRAMES names {} keyframes but H3_E2E_KEYFRAME_IMAGES holds {} images",
            frame_indices.len(),
            images.len(),
        ));
    }
    frame_indices
        .iter()
        .zip(images)
        .enumerate()
        .map(|(ordinal, (&frame_index, bytes))| {
            let media_type = sniff_keyframe_media_type(&bytes).ok_or_else(|| {
                format!("H3_E2E_KEYFRAME_IMAGES image {ordinal}: not an image format Mach reads")
            })?;
            Ok(DiffusionCondition {
                kind: ConditionKind::Image,
                media_type: media_type.to_string(),
                role: ConditionRole::Keyframe,
                frame_index: Some(frame_index),
                data: Arc::from(bytes),
                params: BTreeMap::new(),
            })
        })
        .collect()
}

type Dumps = Arc<Mutex<Vec<AvDumpTensor>>>;

/// The two hooks the environment can set that ask for opposite things.
///
/// `H3_E2E_KEYFRAME_IMAGES` runs the bundle's vision and text encoder over the
/// request's images, which is what the keyframe rows are then built from;
/// `H3_E2E_INIT_ENCODER` replaces the text encoder's output. Together the
/// injected bytes discard the result the images were run for, so the run is
/// neither the one the images describe nor the one the reference capture
/// describes -- and it looks like both succeeded.
fn exclusive_env_error(images: bool, init_encoder: bool) -> Option<&'static str> {
    (images && init_encoder).then_some(
        "H3_E2E_INIT_ENCODER and H3_E2E_KEYFRAME_IMAGES are exclusive: the injected \
         encoder output replaces what the text encoder produces over the keyframe \
         images, so the run would discard the very result the images are run for",
    )
}

/// What the environment asks for.
struct EnvSetup {
    hooks: AvHooks,
    /// The request's keyframes; empty for text-to-audio-video.
    conditions: Vec<DiffusionCondition>,
    dumps: Option<(PathBuf, Dumps)>,
}

/// The hooks and keyframe conditions the environment asks for, and the dump
/// collector, if any.
///
/// A keyframe request needs two things Mach cannot invent: the keyframes'
/// `frame_index` values and the images themselves, which the bundle's
/// keyframe encoder turns into the condition rows. A gap is refused here
/// rather than at the first request.
fn hooks_from_env() -> Result<EnvSetup, String> {
    let images = std::env::var_os("H3_E2E_KEYFRAME_IMAGES");
    let capture = std::env::var_os("H3_E2E_KEYFRAMES");
    if capture.is_some() && images.is_none() {
        return Err(
            "H3_E2E_KEYFRAMES needs H3_E2E_KEYFRAME_IMAGES: the bundle's keyframe \
             encoder turns the keyframe canvases into the condition rows"
                .to_string(),
        );
    }
    if capture.is_none() && std::env::var_os("H3_E2E_KEYFRAME_NOISE").is_some() {
        return Err("H3_E2E_KEYFRAME_NOISE needs H3_E2E_KEYFRAMES".to_string());
    }
    if let Some(err) = exclusive_env_error(
        images.is_some(),
        std::env::var_os("H3_E2E_INIT_ENCODER").is_some(),
    ) {
        return Err(err.to_string());
    }
    let mut hooks = AvHooks::default();
    if let Some(path) = std::env::var_os("H3_E2E_INIT_STATE") {
        hooks.initial_state = Some(initial_state(Path::new(&path))?);
    }
    if let Some(path) = std::env::var_os("H3_E2E_INIT_ENCODER") {
        hooks.encoder_output = Some(encoder_output(Path::new(&path))?);
    }
    if let Some(path) = std::env::var_os("H3_E2E_KEYFRAME_NOISE") {
        hooks.keyframes = Some(keyframe_noise(Path::new(&path))?);
    }
    let mut conditions = Vec::new();
    if let Some(list) = images {
        let dir = capture.ok_or(
            "H3_E2E_KEYFRAME_IMAGES needs H3_E2E_KEYFRAMES for the keyframes' frame_index values",
        )?;
        conditions = keyframe_conditions(
            &keyframe_frame_indices(Path::new(&dir))?,
            keyframe_images(&list.to_string_lossy())?,
        )?;
    }
    let dumps = std::env::var_os("H3_E2E_DUMP_DIR").map(|dir| {
        let dumps = Dumps::default();
        let sink = Arc::clone(&dumps);
        hooks.dump = Some(Box::new(move |t| sink.lock().expect("dump sink").push(t)));
        (PathBuf::from(dir), dumps)
    });
    Ok(EnvSetup {
        hooks,
        conditions,
        dumps,
    })
}

/// Writes the collected dumps, one safetensors file per `file`.
fn write_dumps(dir: &Path, dumps: &Dumps) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let dumps = std::mem::take(&mut *dumps.lock().expect("dump sink"));
    let mut files: BTreeMap<String, Vec<AvDumpTensor>> = BTreeMap::new();
    for t in dumps {
        files.entry(t.file.clone()).or_default().push(t);
    }
    for (file, tensors) in &files {
        let path = dir.join(format!("{file}.safetensors"));
        write_safetensors(&path, tensors)?;
        let keys: Vec<&str> = tensors.iter().map(|t| t.key.as_str()).collect();
        println!("dump: {} {keys:?}", path.display());
    }
    Ok(())
}

/// Boots the real engine on `params` in process, with the injected muxer.
/// With `keyframes`, a bundle that serves none is refused here, before the
/// engine boots.
fn boot_engine(
    bundle: &Path,
    params: &DiffusionParams,
    hooks: AvHooks,
    frames: Option<FrameStash>,
    keyframes: bool,
) -> Result<Engine, String> {
    let manifest = &params.manifest;
    let executor = AvDiffusionExecutor::new(params.clone(), encoder(frames))
        .map_err(|e| format!("bundle: {e}"))?
        .with_hooks(hooks);
    if keyframes {
        executor
            .keyframe_presentation()
            .map_err(|e| format!("bundle: {e}"))?;
    }
    // Main-model shim, as engine-cli's diffusion boot: the bridge needs a
    // main model, and the weight-free denoise_predict MEF is never run.
    let main_mef = manifest
        .stages
        .iter()
        .find(|s| s.name == "denoise_predict")
        .and_then(|s| s.mef.as_deref())
        .ok_or("the bundle has no compiled denoise_predict stage (the main-model shim)")?;
    let path = |p: PathBuf| {
        p.to_str()
            .map(str::to_owned)
            .ok_or("bundle paths must be UTF-8")
    };
    let primary = manifest
        .devices
        .ordinals
        .first()
        .copied()
        .ok_or("bundle devices.ordinals must not be empty")?;
    let geometry = &manifest.geometry;
    let schedule = &manifest.schedule;
    let config = Config {
        model_path: path(bundle.join(main_mef))?,
        weights_path: path(bundle.join("main_weights"))?,
        max_batch_size: 1,
        max_seq_len: (geometry.max_prompt_tokens + schedule.max_steps + 1) as usize,
        device_memory_utilization: 0.0,
        // Register exactly the ordinals the bundle's MEFs were compiled for;
        // `gpu_ordinal` is the primary (`ordinals[0]`).
        gpu_ordinal: primary as usize,
        device_ordinals: manifest
            .devices
            .ordinals
            .iter()
            .map(|&o| o as usize)
            .collect(),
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
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: false,
        enable_in_flight_batching: false,
        ring_prefill_width: 0,
        ..DefaultSchedulingConfig::default()
    });
    let mut engine = Engine::new(config, model);
    engine.initialize(Some(Box::new(executor)), Some(policy));
    Ok(engine)
}

/// Writes `out.wav` and, unless video was skipped, `out.mp4`.
fn write_outputs(out_dir: &Path, clip: &GeneratedAudioVideo) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let wav = av_mux::encode_wav(
        &clip.pcm_planar,
        clip.audio_channels,
        clip.audio_sample_rate,
    );
    write(&out_dir.join("out.wav"), &wav)?;
    println!(
        "out.wav: {} samples x {} channels at {} Hz",
        clip.pcm_planar.len() / usize::from(clip.audio_channels),
        clip.audio_channels,
        clip.audio_sample_rate,
    );
    if let Some(mp4) = &clip.container {
        write(&out_dir.join("out.mp4"), mp4)?;
        println!(
            "out.mp4: {} bytes, {} frames {}x{} at {} fps ({:.4} s)",
            mp4.len(),
            clip.frames,
            clip.width,
            clip.height,
            clip.fps,
            clip.duration_seconds,
        );
    }
    Ok(())
}

fn run(args: &Args) -> Result<(), String> {
    let wall = Instant::now();
    let tokens = match (&args.prompt, &args.prompt_tokens) {
        (Some(prompt), _) => {
            tokenize(args.tokenizer.as_deref().expect("checked at parse"), prompt)?
        }
        (None, Some(path)) => read_tokens(path)?,
        (None, None) => unreachable!("checked at parse"),
    };
    let params = DiffusionParams::load(&args.bundle)?;
    let manifest = &params.manifest;
    let audio = &manifest
        .output
        .as_ref()
        .ok_or("the bundle is not schema v2 (no output block)")?
        .audio;
    let shape = RequestShape::for_duration(args.duration_s);
    println!(
        "plan: {} prompt tokens, {} s -> {} frames, latent_t {}, audio_t {} ({} samples x 2 \
         channels), {} steps, seed {}{}",
        tokens.len(),
        args.duration_s,
        shape.frames,
        shape.latent_t,
        shape.audio_t,
        shape.audio_t * audio.samples_per_latent as usize,
        args.steps,
        args.seed,
        if args.skip_video {
            ", video skipped"
        } else {
            ""
        },
    );

    let EnvSetup {
        hooks,
        conditions,
        dumps,
    } = hooks_from_env()?;
    let frames_raw = std::env::var_os("H3_E2E_FRAMES_RAW")
        .map(|path| (PathBuf::from(path), FrameStash::default()));
    let boot = Instant::now();
    let mut engine = boot_engine(
        &args.bundle,
        &params,
        hooks,
        frames_raw.as_ref().map(|(_, stash)| Arc::clone(stash)),
        !conditions.is_empty(),
    )?;
    println!("boot: {:.2} s", boot.elapsed().as_secs_f64());

    let request = Instant::now();
    let stream = engine
        .submit(Submission {
            tokens: &tokens,
            tracker: None,
            kind: SubmitKind::AudioVideo {
                duration_s: args.duration_s,
                num_denoise_steps: args.steps,
                seed: Some(args.seed),
                conditions,
                skip_video: args.skip_video,
            },
        })
        .map_err(|e| format!("submit: {e:?}"))?;
    let mut steps_done = 0u32;
    while !stream.is_done() {
        engine.step();
        while let Some(step) = stream.try_pop() {
            steps_done += 1;
            debug!(
                step,
                elapsed_s = request.elapsed().as_secs_f64(),
                "denoise step done"
            );
        }
    }
    if steps_done != args.steps {
        return Err(format!("streamed {steps_done} of {} steps", args.steps));
    }
    let clip = engine
        .take_generated_audio_video(stream.id())
        .ok_or("the finished clip is not in the store")?;
    println!("request: {:.2} s", request.elapsed().as_secs_f64());
    for (phase, seconds) in &clip.phase_seconds {
        println!("  {phase}: {seconds:.2} s");
    }
    for wall in &clip.stage_seconds {
        println!(
            "  stage {}: {} x {:.3} s, max {:.3} s",
            wall.stage, wall.count, wall.total_seconds, wall.max_seconds,
        );
    }

    write_outputs(&args.out_dir, &clip)?;
    if let Some((dir, dumps)) = &dumps {
        write_dumps(dir, dumps)?;
    }
    if let Some((path, stash)) = &frames_raw {
        write_frames(path, stash)?;
    }
    println!("wall: {:.2} s", wall.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> ExitCode {
    engine_telemetry::init();
    engine_rt::ensure_mojo_jit_lib_paths();
    let args = match parse_args() {
        Ok(args) => args,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("h3_av_e2e: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_injected_encoder_and_the_keyframe_images_are_exclusive() {
        assert!(exclusive_env_error(true, true).is_some_and(|e| e.contains("exclusive")));
        assert_eq!(exclusive_env_error(true, false), None);
        assert_eq!(exclusive_env_error(false, true), None);
        assert_eq!(exclusive_env_error(false, false), None);
    }
}
