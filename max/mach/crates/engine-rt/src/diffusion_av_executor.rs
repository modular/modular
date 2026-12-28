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
//! The schema v2 (audio-video) diffusion executor: MiniMax-H3 text to
//! video plus audio, riding the engine loop at the [`Executor`] seam as
//! [`crate::DiffusionExecutor`] does for images.
//!
//! One request maps onto the token spine as in v1. The prefill row runs the
//! text encoder, seeds both latent streams, and runs denoise step 0; each
//! decode row runs one more step; the row that completes the last step runs
//! the two decode tails, hands the frames and the PCM to the injected
//! [`AvEncoder`], and lands a [`GeneratedAudioVideo`] in the store.
//!
//! Stage roles come from the manifest: the phase of a stage is
//! [`engine_core::diffusion::StageManifest::v2_phase`], the video and audio decodes are the stages
//! `output.video.source` and `output.audio.source` name, and each stream's
//! next state is the step output `geometry.audio_video.<stream>.next_state`
//! names. Shapes are per request (`-1` axes), so every dispatch wires every
//! slot: device tensors the request owns, step outputs chained on the
//! device, and host-resident inputs as borrowed cells.
//!
//! The host builds index and table inputs only (rows, rotary tables,
//! timestep plans, the per-resolution `vae_decode` stitch vectors); it
//! does no model arithmetic. The video tail calls `vae_decode` once per
//! temporal window: the window's 7 latents, the cached stitch inputs, and
//! the previous call's `tail` output kept on the device (zeros and a ramp
//! of ones for the first window). Each call emits 17 finished `[0, 1]`
//! frames; the last call's `tail_frames` close the video, which is trimmed
//! to the request's frame count. Converting those frames to RGB8 is the only
//! per-pixel host step.
//!
//! A request may skip the video tail (`DiffusionJob::skip_video`): it then
//! delivers the decoded audio alone and needs no `vae_decode` graph, so a
//! bundle whose video decode is still a placeholder serves it.

use std::{collections::HashMap, ops::Range, sync::Arc, time::Instant};

use StageInputKind as K;
use engine_core::{
    Dtype,
    async_token_stream::StreamError,
    capi_handle::{CompiledModelHandle, ModelHandle, TensorHandle, TensorMapHandle},
    diffusion::{
        AudioVideoOutputStore, BUNDLE_SCHEMA_V2, DiffusionJob, DiffusionOutputStore,
        DiffusionParams, GeneratedAudioVideo, ImagePreprocess, ImagePresentation, OutputRef,
        StageInput, StageInputKind, StagePhase, StagePlacement, StageWall, VaeHostPlan,
    },
    diffusion_condition::{ConditionError, FIRST_FRAME, LAST_FRAME},
    diffusion_schedule::{
        attention_bias, rectified_flow_timesteps_and_ratios, seeded_normal_latents,
        shifted_rectified_flow_sigmas,
    },
    minimax_h3_packing::{
        AUDIO_LATENTS_PER_SECOND, FPS, RequestShape, audio_rows_to_latent, patchify_video,
        request_rows, timestep_plan, unpatchify_video,
    },
    minimax_h3_rope::{
        AUDIO_CHANNELS, KeyframeAnchor, ModalityTag, PATCH_H, PATCH_W, PackedSpec, ROPE_HALF_DIM,
        Segments, build_packed_positions, build_rope_table, rope_inv_freq, vision_block_rows,
    },
    minimax_h3_video_vae::{TemporalPlan, TileStitch, WindowLayout},
    mrope::{compute_mrope_positions, image_runs},
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{EmbeddingSource, MediaGrid, RequestId, RequestImage},
    safetensors::SafeTensorsFile,
    token::SampledToken,
    traits::{Executor, ExecutorFacts, RuntimeBridge},
};
use multimodal::VisionConfig;
use smallvec::SmallVec;
use tracing::{debug, info};
use vision_preprocess::{H3ImagePreprocessor, H3Keyframes, PreprocessConfig, Resample};

use crate::{
    diffusion_executor::{DiffusionExecutor, load_stage_model, mesh_signal_bytes, parse_dtype},
    graph_input_stager::as_bytes,
};

/// What the executor hands the injected encoder for one finished clip.
#[derive(Debug)]
pub struct AvEncodeInput {
    /// `frames` frames of packed `width * height * 3` RGB8.
    pub frames: Vec<Vec<u8>>,
    /// `channels`-interleaved f32 PCM in `[-1, 1]`.
    pub pcm_interleaved: Vec<f32>,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Encodes one clip to the bundle's container format and returns its
/// bytes. Injected so engine-rt does not depend on the muxer (and its
/// `FFmpeg` link); the E2E binary passes `av_mux::mux_av`, tests a recorder.
pub type AvEncoder = Box<dyn FnMut(AvEncodeInput) -> Result<Vec<u8>, String> + Send>;

/// Initial state rows that replace the seeded draw, in the executor's row
/// layout: `video` is `[video_rows, video_cols]`, `audio` `[audio_rows,
/// audio_cols]`, both row-major f32.
#[derive(Debug, Clone)]
pub struct AvStateRows {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}

/// One host copy handed to the dump hook. `file` and `key` follow the
/// `SGLang` reference capture's file stems and tensor names, so a dump
/// diffs directly against it.
#[derive(Debug)]
pub struct AvDumpTensor {
    pub file: String,
    pub key: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Little-endian, `shape`'s element count times `dtype`'s width.
    pub bytes: Vec<u8>,
}

/// A host tensor an injection hook uploads as is.
#[derive(Debug, Clone)]
pub struct AvTensorBytes {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Little-endian, `shape`'s element count times `dtype`'s width.
    pub bytes: Vec<u8>,
}

/// Receives every dumped tensor; the caller owns the file format.
pub type AvDumpSink = Box<dyn FnMut(AvDumpTensor) + Send>;

/// The two noises the reference draws with `torch.randn` for a keyframe
/// request, injectable for parity runs; without them the executor draws its
/// own.
///
/// The keyframes themselves come with each request
/// ([`DiffusionJob::conditions`]): the bundle's keyframe encoder turns their
/// images plus [`posterior_eps`](Self::posterior_eps) into the condition
/// rows, and the host blends its condition-noise draw in.
#[derive(Debug, Clone, Default)]
pub struct AvKeyframes {
    /// Replaces the posterior noise, `[video_channels, h, w]`, that every
    /// keyframe of the request shares. The reference forks seed 42, so the
    /// default draw does not read the request seed; it is tagged onto a
    /// stream of its own so a `seed == 42` request does not reuse its own
    /// initial-state draw.
    pub posterior_eps: Option<Vec<f32>>,
    /// Replaces the condition-noise draw, one `[video_channels, h, w]` noise
    /// frame that every keyframe of the request shares. The reference draws
    /// it from the request's seed.
    pub aug_noise: Option<Vec<f32>>,
}

/// The reference's posterior noise seed: `torch.manual_seed(42)` before the
/// keyframe latents are sampled, forked per request as `SGLang` does, so the
/// draw never depends on the request.
const KEYFRAME_EPS_SEED: u64 = 42;

/// Stream tag for the posterior-noise draw. The reference forks the fixed
/// seed for it, but `42` is also a legal request seed, and the initial-state
/// draw below reads the request's seed: without a tag, a `seed == 42` request
/// would draw its keyframe posterior noise as the first values of its own
/// initial latent. Tagging keeps the draw fixed-seed and request-independent
/// while putting it on a stream of its own.
const KEYFRAME_EPS_STREAM: u64 = 0x6b66_6570_735f_7374;

/// Stream tag for the condition-noise draw, which the reference makes from
/// the request's seed: keeping it off the initial-state stream makes the
/// drawn rows independent of the request's length, which is what drawing
/// `[channels, h, w]` directly (rather than `latent_t + n_kf` frames)
/// means.
const COND_NOISE_STREAM: u64 = 0x636f_6e64_6e6f_6973;

/// The posterior noise the executor draws for every keyframe of a request
/// that injects none: `[channels, lat_h, lat_w]` in the reference's fixed
/// seed, on the tagged stream above so a `seed == KEYFRAME_EPS_SEED` request
/// does not reuse its own initial-state stream.
fn keyframe_posterior_eps(channels: usize, lat_h: usize, lat_w: usize) -> Vec<f32> {
    seeded_normal_latents(
        KEYFRAME_EPS_SEED ^ KEYFRAME_EPS_STREAM,
        channels * lat_h * lat_w,
    )
}

/// The processor that turns a request's keyframe images into vision stage
/// inputs, built from the manifest's `image_preprocess`.
///
/// A request with keyframes runs the bundle's vision stage before the text
/// encoder, which then reads its `image_embeds` / `deepstack_embeds` rows
/// from that stage's outputs through their manifest `source`. Without
/// keyframes the vision stage is not dispatched at all and those rows stay
/// empty, which is the text-to-video path. The engine builds the prompt's
/// image blocks, one per keyframe in keyframe order, from the manifest's
/// `image_presentation`.
struct KeyframeImages {
    preprocessor: H3ImagePreprocessor,
    /// The vision tower the preprocessor sizes images for.
    tower: VisionConfig,
}

/// The preprocessor `p.profile` selects, bound to `p`'s numbers.
fn bind_keyframe_images(p: &ImagePreprocess) -> Result<KeyframeImages, String> {
    if p.profile != vision_preprocess::minimax_h3::NAME {
        return Err(format!(
            "image_preprocess.profile {:?} names no image preprocessor; known: {:?}",
            p.profile,
            vision_preprocess::minimax_h3::NAME,
        ));
    }
    // This profile's processor has a single pixel path (resize, rescale and
    // normalize on, bicubic); the exporter refuses a checkpoint that asks for
    // another, so the manifest carries only the numbers.
    let cfg = PreprocessConfig {
        patch_size: p.patch_size,
        pooling_kernel_size: p.merge_size,
        do_resize: true,
        do_rescale: true,
        image_mean: p.image_mean,
        image_std: p.image_std,
        rescale_factor: p.rescale_factor,
        do_normalize: true,
        resample: Resample::Bicubic,
    };
    let preprocessor = H3ImagePreprocessor::new(
        cfg,
        p.min_pixels,
        p.max_pixels,
        p.num_position_embeddings,
        p.temporal_patch_size,
    )
    .map_err(|e| format!("image_preprocess: {e}"))?;
    let tower = multimodal::profile(vision_preprocess::minimax_h3::PROFILE)
        .ok_or_else(|| {
            format!(
                "image_preprocess: no {} profile",
                vision_preprocess::minimax_h3::PROFILE
            )
        })?
        .vision();
    Ok(KeyframeImages {
        preprocessor,
        tower,
    })
}

/// Opt-in hooks for numeric comparison against a reference run. The
/// default (all `None`) adds no work.
#[derive(Default)]
pub struct AvHooks {
    /// Replaces the seeded initial state of every request. A length that
    /// does not match the request plan panics.
    pub initial_state: Option<AvStateRows>,
    /// Replaces the text encoder's output (`[1, S, text_dim]` in the
    /// bundle's text dtype) after the encoder runs. A shape or dtype that
    /// does not match the request panics.
    pub encoder_output: Option<AvTensorBytes>,
    /// Replaces the noise draws of a keyframe request. An injected noise
    /// whose size does not match the request panics.
    pub keyframes: Option<AvKeyframes>,
    /// Gets the encoder output, the state rows entering steps 1, 2 and 49,
    /// the initial and final state rows, and the audio decode's normalized
    /// input and its output. A request with images adds the vision stage's
    /// eight inputs and its four outputs. Each read is an extra
    /// device-to-host copy.
    pub dump: Option<AvDumpSink>,
}

/// One keyframe request's plan, built before any stage is dispatched (see
/// `AvDiffusionExecutor::plan_keyframes`).
struct KeyframePlan {
    /// In keyframe order, as the job carries the conditions.
    anchors: Vec<KeyframeAnchor>,
    /// Each vision block's prompt rows, markers included.
    visual_text: Vec<Range<usize>>,
    /// Each vision block's placeholder rows.
    blocks: Vec<Vec<i32>>,
    encoded: H3Keyframes,
}

/// Steps whose entering state rows the dump hook gets.
const DUMP_STEPS: [u32; 3] = [1, 2, 49];

/// The input paths a bundle declares, as flags a driver can ask for before it
/// builds a request. `false` means a request must not carry that input;
/// [`AvDiffusionExecutor::validate_request`] is the check, and
/// [`AvDiffusionExecutor::keyframe_presentation`] what the engine admits
/// keyframe requests against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AvCapabilities {
    /// A vision (image prefill) stage: the request may carry images.
    pub vision: bool,
    /// A keyframe (video prefill) stage: the request may carry keyframes.
    pub keyframe: bool,
}

/// A request that asks for an input path its bundle does not declare.
///
/// The prefill reaches those paths through `expect("… (validated)")`
/// assumptions, which are true of a bundle that has the stage and a panic on
/// one that does not -- mid-batch, inside the scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AvRequestError {
    /// The request carries keyframes, but this executor does not accept them
    /// (see [`AvDiffusionExecutor::keyframe_presentation`]).
    KeyframesUnsupported,
    /// Keyframes need the manifest's `image_presentation` and
    /// `image_preprocess`, and the bundle has neither.
    KeyframesNeedImagePresentation,
}

impl std::fmt::Display for AvRequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::KeyframesUnsupported => f.write_str(
                "the request carries keyframes, but this executor does not accept them: it needs \
                 the bundle's vision and keyframe stages, a step stage that reads \
                 video_img_rows, a canvas the vision tower takes unresized, and the manifest's \
                 image_presentation and image_preprocess",
            ),
            Self::KeyframesNeedImagePresentation => f.write_str(
                "keyframes need the bundle manifest's image_presentation and image_preprocess \
                 to build and prepare the prompt's image blocks with, and this bundle has none",
            ),
        }
    }
}

impl std::error::Error for AvRequestError {}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The executor a validated bundle is served by, built and not yet loaded:
/// [`DiffusionExecutor`] for schema v1, [`AvDiffusionExecutor`] for schema v2.
pub enum UnloadedDiffusionExecutor {
    Image(Box<DiffusionExecutor>),
    AudioVideo(Box<AvDiffusionExecutor>),
}

impl UnloadedDiffusionExecutor {
    /// What the executor serves, before it loads.
    #[must_use]
    pub fn facts(&self) -> engine_core::ExecutorFacts {
        match self {
            Self::Image(exec) => exec.facts(),
            Self::AudioVideo(exec) => exec.facts(),
        }
    }

    /// Loads every stage on `rt`, which the boot has opened.
    pub fn load(self, rt: &mut dyn RuntimeBridge) -> Box<dyn Executor> {
        match self {
            Self::Image(mut exec) => {
                exec.load(rt);
                exec
            }
            Self::AudioVideo(mut exec) => {
                exec.load(rt);
                exec
            }
        }
    }
}

/// The executor a validated bundle is served by, unloaded: schema v2 needs
/// `encoder`.
///
/// # Errors
/// The chosen executor refuses the bundle, or a schema v2 bundle comes
/// without an encoder.
pub fn new_diffusion_executor(
    params: DiffusionParams,
    encoder: Option<AvEncoder>,
) -> Result<UnloadedDiffusionExecutor, String> {
    if params.manifest.schema_version == BUNDLE_SCHEMA_V2 {
        let encoder = encoder.ok_or_else(|| {
            "a schema v2 (audio-video) bundle needs an audio-video encoder".to_string()
        })?;
        Ok(UnloadedDiffusionExecutor::AudioVideo(Box::new(
            AvDiffusionExecutor::new(params, encoder)?,
        )))
    } else {
        Ok(UnloadedDiffusionExecutor::Image(Box::new(
            DiffusionExecutor::new(params)?,
        )))
    }
}

fn refuse(msg: impl Into<String>) -> String {
    msg.into()
}

fn to_i64(n: usize) -> i64 {
    i64::try_from(n).expect("tensor dims fit i64")
}

/// The host plan's blend weight as the rows carry it.
#[allow(clippy::cast_possible_truncation, reason = "a weight in [0, 1]")]
fn to_f32(v: f64) -> f32 {
    v as f32
}

/// A built input's dims as a dump shape. The host never builds a negative
/// one.
fn to_dims(shape: &[i64]) -> Vec<usize> {
    shape
        .iter()
        .map(|&d| usize::try_from(d).expect("a dump shape is non-negative"))
        .collect()
}

fn elem_count(shape: &[i64]) -> usize {
    shape
        .iter()
        .map(|&d| usize::try_from(d).expect("resolved dims are non-negative"))
        .product()
}

/// Splits a prompt's vision blocks into the image rows they hold: a block is
/// `<vision_start>` `image_pad`*n `<vision_end>`, so its placeholders are the
/// rows strictly between the markers, one run per image in keyframe order.
///
/// # Panics
/// When the prompt's block count is not the request's image count.
fn placeholder_rows(blocks: &[Range<usize>], images: usize) -> Vec<Vec<i32>> {
    assert_eq!(
        blocks.len(),
        images,
        "the prompt has {} vision blocks but the request has {images} keyframe images",
        blocks.len(),
    );
    blocks
        .iter()
        .map(|block| {
            (block.start + 1..block.end - 1)
                .map(|row| i32::try_from(row).expect("a prompt index fits i32"))
                .collect()
        })
        .collect()
}

/// The `[3, text_len]` M-RoPE positions of a prompt whose image rows are
/// `placeholders`, one run per `grid_thw` row, laid out from the merged
/// grids (`engine_core::mrope`).
///
/// # Panics
/// When a grid and its vision block disagree, or a run falls outside the
/// prompt.
fn mrope_position_ids(text_len: usize, placeholders: &[Vec<i32>], grid_thw: &[i64]) -> Vec<i64> {
    let (grids, rest) = grid_thw.as_chunks::<3>();
    assert!(rest.is_empty(), "grid_thw is not a whole number of images");
    assert_eq!(
        grids.len(),
        placeholders.len(),
        "grid_thw covers {} images but the prompt has {} vision blocks",
        grids.len(),
        placeholders.len(),
    );
    let merge = usize::try_from(SPATIAL_MERGE_SIZE).expect("a small merge factor");
    let images: Vec<RequestImage> = grids
        .iter()
        .zip(placeholders)
        .enumerate()
        .map(|(ordinal, (grid, rows))| {
            let [t, h, w] = *grid;
            let patches = usize::try_from(t * h * w).expect("a patch count fits usize");
            let tokens = patches / (merge * merge);
            assert_eq!(
                tokens,
                rows.len(),
                "image {ordinal}: grid {grid:?} expands to {tokens} soft tokens but its vision \
                 block holds {}",
                rows.len(),
            );
            RequestImage {
                content_key: i64::try_from(ordinal).expect("a small ordinal"),
                image_token_indices: rows.iter().copied().collect(),
                num_tokens: u32::try_from(tokens).expect("a token count fits u32"),
                // M-RoPE reads only the indices and the grid; the embedding
                // rows are the vision stage's business.
                source: EmbeddingSource::HostBytes(Arc::from(Vec::<u8>::new())),
                grid: MediaGrid::Image {
                    h: u32::try_from(h).expect("a grid side fits u32") / SPATIAL_MERGE_SIZE,
                    w: u32::try_from(w).expect("a grid side fits u32") / SPATIAL_MERGE_SIZE,
                },
                positions: None,
            }
        })
        .collect();
    let runs = image_runs(&images).unwrap_or_else(|e| panic!("request plan: {e}"));
    let mrope =
        compute_mrope_positions(text_len, &runs).unwrap_or_else(|e| panic!("request plan: {e}"));
    let mut positions = Vec::with_capacity(3 * text_len);
    for axis in 0..3 {
        for row in 0..text_len {
            positions.push(mrope.position(axis, row));
        }
    }
    positions
}

/// One input's payload, built on the host.
struct HostData {
    dtype: Dtype,
    shape: Vec<i64>,
    bytes: Vec<u8>,
}

impl HostData {
    fn f32(shape: Vec<i64>, values: &[f32]) -> Self {
        Self {
            dtype: Dtype::Float32,
            shape,
            bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn i64(shape: Vec<i64>, values: &[i64]) -> Self {
        Self {
            dtype: Dtype::Int64,
            shape,
            bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn u8(shape: Vec<i64>, values: &[u8]) -> Self {
        Self {
            dtype: Dtype::Uint8,
            shape,
            bytes: values.to_vec(),
        }
    }

    fn u32(shape: Vec<i64>, values: &[u32]) -> Self {
        Self {
            dtype: Dtype::Uint32,
            shape,
            bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn i32(shape: Vec<i64>, values: &[i32]) -> Self {
        Self {
            dtype: Dtype::Int32,
            shape,
            bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn zeros(dtype: Dtype, shape: Vec<i64>) -> Self {
        let bytes = vec![0u8; elem_count(&shape) * dtype.size_bytes()];
        Self {
            dtype,
            shape,
            bytes,
        }
    }
}

/// A materialized input: an uploaded device tensor, or host bytes a
/// host-declared slot borrows.
enum Held {
    Device(TensorHandle),
    Host {
        bytes: Arc<[u8]>,
        shape: Vec<i64>,
        dtype: Dtype,
    },
}

impl Held {
    fn feed(&self) -> Feed<'_> {
        match self {
            Self::Device(tensor) => Feed::Tensor(tensor),
            Self::Host {
                bytes,
                shape,
                dtype,
            } => Feed::Host(bytes, shape.as_slice(), *dtype),
        }
    }
}

/// What one slot is wired to for one dispatch.
enum Feed<'a> {
    Tensor(&'a TensorHandle),
    Host(&'a Arc<[u8]>, &'a [i64], Dtype),
}

/// Checks `actual` against the manifest shape: same rank, and every static
/// axis equal.
fn check_shape(stage: &str, input: &StageInput, actual: &[i64]) {
    assert!(
        input.shape.len() == actual.len()
            && input
                .shape
                .iter()
                .zip(actual)
                .all(|(&want, &got)| want < 0 || want == got),
        "stage '{stage}' input '{}' declares {:?} but the request plan built {actual:?}",
        input.name,
        input.shape,
    );
}

/// Uploads `data` for `input`, or keeps it as a host cell when the manifest
/// declares the input host-resident.
fn materialize(
    rt: &mut dyn RuntimeBridge,
    stage: &str,
    input: &StageInput,
    data: HostData,
) -> Held {
    let dtype = parse_dtype(&input.dtype).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        data.dtype, dtype,
        "stage '{stage}' input '{}' declares {dtype:?} but the host built {:?}",
        input.name, data.dtype,
    );
    check_shape(stage, input, &data.shape);
    assert_eq!(
        data.bytes.len(),
        elem_count(&data.shape) * dtype.size_bytes(),
        "stage '{stage}' input '{}': payload does not fill {:?}",
        input.name,
        data.shape,
    );
    debug!(
        stage,
        input = %input.name,
        shape = ?data.shape,
        ?dtype,
        host = input.host,
        bytes = data.bytes.len(),
        "stage input",
    );
    if input.host {
        Held::Host {
            bytes: data.bytes.into(),
            shape: data.shape,
            dtype,
        }
    } else {
        let tensor = rt.upload_to_gpu(&input.name, &data.bytes, &data.shape, dtype);
        assert!(
            !tensor.is_null(),
            "stage '{stage}' input '{}': upload failed",
            input.name
        );
        Held::Device(tensor)
    }
}

fn upload_f32(
    rt: &mut dyn RuntimeBridge,
    name: &str,
    shape: &[i64],
    values: &[f32],
) -> TensorHandle {
    assert_eq!(
        values.len(),
        elem_count(shape),
        "{name}: payload does not fill {shape:?}"
    );
    debug!(name, ?shape, "upload");
    let tensor = rt.upload_to_gpu(name, as_bytes(values), shape, Dtype::Float32);
    assert!(!tensor.is_null(), "{name}: upload failed");
    tensor
}

/// One loaded stage. Field order is drop order: the model before the
/// compiled program, both before the weights mmap they borrow.
struct AvStage {
    name: String,
    inputs: Vec<StageInput>,
    outputs: Vec<String>,
    model: ModelHandle,
    #[allow(dead_code)] // Held for lifetime only; `model` references into it.
    compiled: CompiledModelHandle,
    #[allow(dead_code)] // Registry payloads borrow this mmap.
    weights: SafeTensorsFile,
    map: TensorMapHandle,
    // Borrowed host cells must outlive the map, including between requests.
    host_keep: Vec<Option<Arc<[u8]>>>,
    /// One collective signal buffer per device, wired into the slots after the
    /// tensor inputs. Non-empty only for a `mesh`-placed stage, whose MEF takes
    /// one buffer per device; held because the map borrows them.
    #[allow(dead_code)] // Held for the map's lifetime; nothing reads it.
    signals: Vec<TensorHandle>,
}

/// Per-stage dispatch walls of the request in flight, keyed by stage name in
/// first-dispatch order (see [`StageWall`]).
#[derive(Debug, Default)]
struct StageWalls(Vec<StageWall>);

impl StageWalls {
    fn clear(&mut self) {
        self.0.clear();
    }

    fn record(&mut self, stage: &str, seconds: f64) {
        if let Some(wall) = self.0.iter_mut().find(|w| w.stage == stage) {
            wall.count += 1;
            wall.total_seconds += seconds;
            wall.max_seconds = wall.max_seconds.max(seconds);
            return;
        }
        self.0.push(StageWall {
            stage: stage.to_owned(),
            count: 1,
            total_seconds: seconds,
            max_seconds: seconds,
        });
    }

    fn take(&mut self) -> Vec<StageWall> {
        std::mem::take(&mut self.0)
    }
}

/// Wires every slot of `stage`, dispatches it, and returns its outputs in
/// declaration order (owned, so holding one keeps its buffer alive). The
/// blocking execution is timed into `walls`.
fn dispatch(
    rt: &mut dyn RuntimeBridge,
    batch_id: u64,
    stage: &mut AvStage,
    feeds: &[Feed<'_>],
    walls: &mut StageWalls,
) -> Vec<TensorHandle> {
    assert_eq!(
        feeds.len(),
        stage.inputs.len(),
        "stage '{}' fed {} of its {} inputs",
        stage.name,
        feeds.len(),
        stage.inputs.len(),
    );
    for (slot, feed) in feeds.iter().enumerate() {
        match feed {
            Feed::Tensor(tensor) => {
                rt.wire_slot(&mut stage.map, slot, tensor);
                stage.host_keep[slot] = None;
            }
            Feed::Host(bytes, shape, dtype) => {
                // SAFETY: the shared allocation is retained in `host_keep` until
                // this slot is rewired or the map is dropped; it is immutable.
                unsafe {
                    rt.wire_scalar_slot(
                        &mut stage.map,
                        slot,
                        bytes.as_ptr().cast_mut(),
                        shape,
                        *dtype,
                    );
                }
                stage.host_keep[slot] = Some(Arc::clone(bytes));
            }
        }
    }
    debug!(stage = %stage.name, batch_id, "execute stage");
    let started = Instant::now();
    let mut out = rt.execute_model_with(batch_id, &stage.model, &mut stage.map);
    let elapsed = started.elapsed().as_secs_f64();
    walls.record(&stage.name, elapsed);
    debug!(
        stage = %stage.name,
        batch_id,
        elapsed_ms = elapsed * 1000.0,
        "stage dispatched"
    );
    let mut outputs = Vec::with_capacity(stage.outputs.len());
    for name in &stage.outputs {
        let tensor = rt.get_tensor_from_map(&mut out, name);
        assert!(
            !tensor.is_null(),
            "stage '{}' output '{name}' missing from the execute output map",
            stage.name,
        );
        outputs.push(tensor);
    }
    debug!(stage = %stage.name, outputs = ?stage.outputs, "stage executed");
    outputs
}

/// Copies `tensor` to the host as `elems` f32.
fn read_f32(
    rt: &mut dyn RuntimeBridge,
    tensor: &TensorHandle,
    elems: usize,
    what: &str,
) -> Vec<f32> {
    let bytes = read_bytes(rt, tensor, Dtype::Float32, elems, what);
    debug!(what, elems, "read to host");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// One D2H copy of `tensor`, complete on return: the copy is enqueued on
/// the stream of the tensor's context, behind the dispatch that produced
/// it, and `synchronize_devices` waits for that stream (MAX's own result
/// staging pairs `copyTo` with a device synchronize the same way).
fn read_once(
    rt: &mut dyn RuntimeBridge,
    tensor: &TensorHandle,
    want: Dtype,
    elems: usize,
    what: &str,
) -> TensorHandle {
    let host = rt.copy_tensor_to_host(tensor);
    assert!(!host.is_null(), "{what}: D2H copy failed");
    rt.synchronize_devices();
    let dtype = rt.tensor_dtype(&host);
    assert_eq!(dtype, want, "{what} must be {want:?}");
    let n = rt.tensor_num_elements(&host);
    assert_eq!(
        n, elems,
        "{what} carries {n} elements but the plan needs {elems}"
    );
    host
}

fn read_bytes(
    rt: &mut dyn RuntimeBridge,
    tensor: &TensorHandle,
    want: Dtype,
    elems: usize,
    what: &str,
) -> Vec<u8> {
    let host = read_once(rt, tensor, want, elems, what);
    // SAFETY: `host` is alive and unmutated for the duration of the copy.
    unsafe { std::slice::from_raw_parts(rt.tensor_data(&host), elems * want.size_bytes()) }.to_vec()
}

/// Copies a dump tensor with the same device synchronization as [`read_f32`].
fn read_any(
    rt: &mut dyn RuntimeBridge,
    tensor: &TensorHandle,
    what: &str,
) -> (Dtype, Vec<u8>, usize) {
    let dtype = rt.tensor_dtype(tensor);
    let elems = rt.tensor_num_elements(tensor);
    assert!(elems > 0, "{what}: the tensor is empty");
    let bytes = read_bytes(rt, tensor, dtype, elems, what);
    debug!(what, elems, ?dtype, "read to host for dump");
    (dtype, bytes, elems)
}

/// `[0, 1]` to `u8` as the reference pipeline converts its f32 frames,
/// `(x * 255).clamp(0, 255).to(uint8)`: scale, clamp, truncate. NaN maps
/// to 0 (torch leaves its cast unspecified). Comparisons only, no
/// rounding libcall, so blocks of it vectorize.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the clamped value lies in [0, 255]; truncation is the rule"
)]
#[inline]
fn unit_to_u8(v: f32) -> u8 {
    let scaled = v * 255.0;
    // `>` and `<` are false for NaN, which therefore lands on 0.
    let scaled = if scaled > 0.0 { scaled } else { 0.0 };
    let scaled = if scaled < 255.0 { scaled } else { 255.0 };
    scaled as u8
}

/// Pixels per conversion block: three planes' worth of f32 in, one packed
/// RGB8 run out.
const RGB8_BLOCK: usize = 64;
/// Pixels per unit of parallel work.
const RGB8_BAND: usize = 1 << 16;
/// Upper bound on conversion threads; the conversion is memory-bound well
/// before this.
const RGB8_THREADS: usize = 32;

/// Converts the band of `rgb.len() / 3` pixels starting at `first` of one
/// frame, whose planes start at byte `planes[channel]` of `block`.
fn band_to_rgb8(rgb: &mut [u8], block: &[u8], planes: [usize; 3], first: usize) {
    let mut done = 0;
    for out in rgb.chunks_mut(3 * RGB8_BLOCK) {
        let len = out.len() / 3;
        let mut lanes = [[0u8; RGB8_BLOCK]; 3];
        for (channel, lane) in lanes.iter_mut().enumerate() {
            let at = planes[channel] + (first + done) * 4;
            let plane = block[at..at + len * 4].as_chunks::<4>().0;
            for (u, b) in lane.iter_mut().zip(plane) {
                *u = unit_to_u8(f32::from_le_bytes(*b));
            }
        }
        for (i, rgb) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            *rgb = [lanes[0][i], lanes[1][i], lanes[2][i]];
        }
        done += len;
    }
}

/// Appends the `count` frames of a `[3, count, height, width]` (batch 1)
/// RGB block of little-endian f32 bytes as packed HWC RGB8, up to `limit`
/// frames in total. Bands of the frames convert on scoped threads.
fn push_rgb8(out: &mut Vec<Vec<u8>>, block: &[u8], count: usize, pixels: usize, limit: usize) {
    assert_eq!(block.len(), 3 * count * pixels * 4, "frame block size");
    let frames = count.min(limit.saturating_sub(out.len()));
    let mut rgb: Vec<Vec<u8>> = (0..frames).map(|_| vec![0u8; 3 * pixels]).collect();
    let mut bands: Vec<(usize, usize, &mut [u8])> = Vec::new();
    for (frame, rgb) in rgb.iter_mut().enumerate() {
        for (band, chunk) in rgb.chunks_mut(3 * RGB8_BAND).enumerate() {
            bands.push((frame, band * RGB8_BAND, chunk));
        }
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .clamp(1, RGB8_THREADS)
        .min(bands.len().max(1));
    let planes =
        |frame: usize| [0, 1, 2].map(|channel: usize| (channel * count + frame) * pixels * 4);
    let per_thread = bands.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for group in bands.chunks_mut(per_thread) {
            scope.spawn(move || {
                for (frame, first, chunk) in group {
                    band_to_rgb8(chunk, block, planes(*frame), *first);
                }
            });
        }
    });
    out.extend(rgb);
}

/// The request's RGB8 frames, filled window by window up to `limit`.
struct FrameSink {
    frames: Vec<Vec<u8>>,
    pixels: usize,
    limit: usize,
}

impl FrameSink {
    /// Reads a `[1, 3, count, H, W]` block of `[0, 1]` frames and appends
    /// it.
    fn push(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tensor: &TensorHandle,
        count: usize,
        what: &str,
    ) {
        let elems = 3 * count * self.pixels;
        let block = read_bytes(rt, tensor, Dtype::Float32, elems, what);
        debug!(what, elems, "read to host");
        push_rgb8(&mut self.frames, &block, count, self.pixels, self.limit);
    }
}

/// `[channels, samples]` to `channels`-interleaved samples.
fn interleave(planar: &[f32], channels: usize) -> Vec<f32> {
    let samples = planar.len() / channels;
    let mut out = Vec::with_capacity(planar.len());
    for s in 0..samples {
        for ch in 0..channels {
            out.push(planar[ch * samples + s]);
        }
    }
    out
}

/// Which manifest stage plays which role.
struct Roles {
    prefill: usize,
    /// The image encode stage, when the bundle declares one. Prefill
    /// dispatches it before `prefill` and only for requests with images.
    vision: Option<usize>,
    /// The keyframe encode stage, when the bundle declares one. Prefill
    /// dispatches it after `prefill`, once per keyframe.
    keyframe: Option<usize>,
    /// In manifest (dispatch) order.
    steps: Vec<usize>,
    video: usize,
    audio: usize,
}

/// The vision tower's spatial merge factor: `h3_vision_encoder` takes raw
/// patch grids while M-RoPE lays out merged ones, so the two differ by this
/// factor. H3's checkpoint `vision_config.spatial_merge_size`.
const SPATIAL_MERGE_SIZE: u32 = 2;

/// The bundle's fixed geometry, read once at construction.
struct AvGeometry {
    video_channels: usize,
    latent_h: usize,
    latent_w: usize,
    video_cols: usize,
    audio_channels: usize,
    audio_cols: usize,
    width: u32,
    height: u32,
    fps: u32,
    sample_rate: u32,
    samples_per_latent: usize,
    video_shift: f64,
    audio_shift: f64,
    video_next: OutputRef,
    audio_next: OutputRef,
    /// The audio decode output that is the PCM.
    audio_output: String,
    /// Width and dtype of the step stages' `text_embeds` rows.
    text_dim: usize,
    text_dtype: Dtype,
}

/// The `vae_decode` inputs that depend only on the bundle geometry, built
/// once at initialize.
struct TailConsts {
    /// The stitch inputs by slot: tile rows/cols, rotary tables, gathers and
    /// blend weights.
    stitch: Vec<(usize, Held)>,
    /// `prev_tail` of the first window.
    zero_tail: Held,
    /// `temporal_ramp` of the first window (ones: the blend is the identity)
    /// and of every later one (`arange(n) / n`).
    ramp_first: Held,
    ramp_blend: Held,
}

/// One stream's per-step scalars.
struct StreamSchedule {
    timesteps: Vec<f32>,
    ratios: Vec<f32>,
}

impl StreamSchedule {
    fn new(shift: f64, num_denoise_steps: u32) -> Self {
        let (timesteps, ratios) = rectified_flow_timesteps_and_ratios(
            &shifted_rectified_flow_sigmas(shift, num_denoise_steps),
        );
        assert_eq!(
            timesteps.len(),
            num_denoise_steps as usize,
            "the shift-{shift} schedule collapsed to {} steps",
            timesteps.len(),
        );
        Self { timesteps, ratios }
    }
}

/// Per-request state between engine-loop iterations.
struct AvJob {
    step: u32,
    num_denoise_steps: u32,
    seed: u64,
    skip_video: bool,
    shape: RequestShape,
    tags: Vec<ModalityTag>,
    segments: Segments,
    seq_len: usize,
    video_rows: usize,
    audio_rows: usize,
    /// Each stream's current state rows: the seeded upload, then the step
    /// output named by its `next_state`.
    video_state: TensorHandle,
    audio_state: TensorHandle,
    /// With keyframes, `[cond; video state]` rows: the condition rows stay,
    /// the state is copied in before every step.
    image_rows: Option<TensorHandle>,
    /// The encoder output, and its `[S, D]` view the step stages read.
    #[allow(dead_code)] // Held so the view's buffer stays alive.
    encoder_out: TensorHandle,
    embeds: TensorHandle,
    /// Request-constant step inputs: `(stage, slot, tensor)`.
    request_feeds: Vec<(usize, usize, Held)>,
    /// The latest step's own inputs, kept alive until the next step.
    step_keep: Vec<Held>,
    video_schedule: StreamSchedule,
    audio_schedule: StreamSchedule,
    prefill_seconds: f64,
    denoise_seconds: f64,
}

/// The schema v2 diffusion executor. See the module docs.
pub struct AvDiffusionExecutor {
    params: DiffusionParams,
    encoder: AvEncoder,
    roles: Roles,
    geo: AvGeometry,
    vae: VaeHostPlan,
    dit_rope_theta: f32,
    /// `host_plan.imgvid_cond_noise_aug`: the timestep floor of a keyframe
    /// condition row.
    cond_noise_aug: f64,
    layout: WindowLayout,
    /// Manifest order; `None` for a placeholder stage.
    stages: Vec<Option<AvStage>>,
    tail: Option<TailConsts>,
    jobs: HashMap<RequestId, AvJob>,
    store: Arc<AudioVideoOutputStore>,
    /// Built from the manifest's `image_preprocess` when it has one.
    keyframe_images: Option<KeyframeImages>,
    hooks: AvHooks,
    /// Dispatch walls of the request in flight; moved into its
    /// [`GeneratedAudioVideo`] when it finishes.
    stage_walls: StageWalls,
}

// SAFETY: as for `DiffusionExecutor`: constructed, then handed to the single
// engine loop thread that owns it for its serving lifetime; nothing shares a
// `&self` across threads that reaches the handles or the encoder.
unsafe impl Sync for AvDiffusionExecutor {}

/// Which prefill a stage is, since the three take different inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Prefill {
    /// Token ids, the attention bias and the prompt's image rows.
    Text,
    /// The image preprocessor's patch tables, before the text encoder.
    Vision,
    /// One keyframe's canvas and posterior noise, after the text encoder.
    Keyframe,
}

/// Whether the executor feeds `kind` to a stage of `phase` (`video` for the
/// video decode stage, `prefill` for the text encode stage).
fn served(phase: StagePhase, video: bool, prefill: Prefill, kind: StageInputKind) -> bool {
    match phase {
        // Each prefill stage's kinds are the payload its dispatch builds: the
        // preprocessor's outputs for the image encoder, the host preprocessor's
        // canvas for the keyframe encoder, and no pixels at all for the text
        // encoder, which reads the vision stage's rows.
        StagePhase::Prefill if prefill == Prefill::Vision => kind.is_vision_prefill(),
        StagePhase::Prefill if prefill == Prefill::Keyframe => kind.is_keyframe_prefill(),
        StagePhase::Prefill => matches!(
            kind,
            K::TokenIds
                | K::AttentionMask
                | K::MropePositionIds
                | K::ImageEmbeds
                | K::ImageTokenIndex
                | K::DeepstackEmbeds
        ),
        StagePhase::Step => matches!(
            kind,
            K::VideoLatents
                | K::AudioLatents
                | K::TextEmbeds
                | K::PrevOutput
                | K::RowSource
                | K::RopeCos
                | K::RopeSin
                | K::CuSeqlens
                | K::MaxSeqLen
                | K::VideoTargetRows
                | K::VideoImgRows
                | K::AudioRowIndex
                | K::TimestepTable
                | K::TimestepIndex
                | K::AdalnIndex
                | K::VideoTimestep
                | K::AudioTimestep
                | K::VideoSigmaRatio
                | K::AudioSigmaRatio
        ),
        StagePhase::Final if video => matches!(
            kind,
            K::VideoLatents
                | K::VaeTileRows
                | K::VaeTileCols
                | K::VaeRopeCos
                | K::VaeRopeSin
                | K::VaeRowC
                | K::VaeRowU
                | K::VaeColC
                | K::VaeColL
                | K::VaeWy
                | K::VaeWx
                | K::VaePrevTail
                | K::VaeTemporalRamp
        ),
        StagePhase::Final => kind == K::AudioLatents,
    }
}

/// Every input of the per-window `vae_decode` stitch graph, each read once.
const VAE_KINDS: [StageInputKind; 13] = [
    K::VideoLatents,
    K::VaeTileRows,
    K::VaeTileCols,
    K::VaeRopeCos,
    K::VaeRopeSin,
    K::VaeRowC,
    K::VaeRowU,
    K::VaeColC,
    K::VaeColL,
    K::VaeWy,
    K::VaeWx,
    K::VaePrevTail,
    K::VaeTemporalRamp,
];

/// The dtype and shape the executor feeds a `vae_decode` input (`-1` where
/// the request decides).
fn vae_input_signature(
    kind: StageInputKind,
    vae: &VaeHostPlan,
    stitch: &TileStitch,
    layout: &WindowLayout,
    channels: usize,
) -> (Dtype, Vec<i64>) {
    let stride = vae.spatial_stride as usize;
    let height = to_i64(stitch.row_c.len());
    let width = to_i64(stitch.col_c.len());
    let held = to_i64(layout.tail.len());
    let rope_dim = vae.rope_dim as usize;
    match kind {
        K::VideoLatents => (
            Dtype::Float32,
            vec![
                1,
                to_i64(channels),
                to_i64(layout.latents),
                height / to_i64(stride),
                width / to_i64(stride),
            ],
        ),
        K::VaeTileRows => (
            Dtype::Int64,
            vec![to_i64(stitch.tiles_y), to_i64(stitch.tile_h)],
        ),
        K::VaeTileCols => (
            Dtype::Int64,
            vec![to_i64(stitch.tiles_x), to_i64(stitch.tile_w)],
        ),
        K::VaeRopeCos | K::VaeRopeSin => (
            Dtype::Float32,
            vec![to_i64(stitch.rope_cos.len() / rope_dim), to_i64(rope_dim)],
        ),
        K::VaeRowC | K::VaeRowU => (Dtype::Int64, vec![height]),
        K::VaeColC | K::VaeColL => (Dtype::Int64, vec![width]),
        K::VaeWy => (Dtype::Float32, vec![height]),
        K::VaeWx => (Dtype::Float32, vec![width]),
        K::VaePrevTail => (Dtype::Float32, vec![1, 3, held, height, width]),
        K::VaeTemporalRamp => (Dtype::Float32, vec![held]),
        // Unreachable after the kind check; an empty signature never fits.
        _ => (Dtype::Float32, Vec::new()),
    }
}

/// Whether a manifest shape admits `shape`: same rank, every static axis
/// equal.
fn fits(manifest: &[i64], shape: &[i64]) -> bool {
    manifest.len() == shape.len()
        && manifest
            .iter()
            .zip(shape)
            .all(|(&want, &got)| want < 0 || want == got)
}

/// A static axis of a manifest shape.
fn static_dim(shape: &[i64], axis: usize, what: &str) -> Result<usize, String> {
    shape
        .get(axis)
        .and_then(|&d| usize::try_from(d).ok())
        .ok_or_else(|| refuse(format!("{what} {shape:?} has no static axis {axis}")))
}

impl AvDiffusionExecutor {
    /// Builds the executor for a loaded schema v2 bundle. GPU state is
    /// allocated in [`Self::load`].
    ///
    /// # Errors
    /// An error string when the bundle is not schema v2
    /// or its stage graph is one this executor does not drive; the message
    /// names the construct.
    // One linear pass over independent structural checks.
    #[allow(clippy::too_many_lines)]
    pub fn new(params: DiffusionParams, encoder: AvEncoder) -> Result<Self, String> {
        let m = &params.manifest;
        if m.schema_version != BUNDLE_SCHEMA_V2 {
            return Err(refuse(format!(
                "schema v{} bundles are served by DiffusionExecutor, not AvDiffusionExecutor",
                m.schema_version,
            )));
        }
        let av = m
            .geometry
            .audio_video
            .as_ref()
            .ok_or_else(|| refuse("schema v2 bundle without geometry.audio_video"))?;
        let output = m
            .output
            .as_ref()
            .ok_or_else(|| refuse("schema v2 bundle without output"))?;
        if usize::try_from(output.video.fps).ok() != Some(FPS) {
            return Err(refuse(format!(
                "output.video.fps must be {FPS}, got {}",
                output.video.fps,
            )));
        }
        let audio_rate =
            f64::from(output.audio.sample_rate) / f64::from(output.audio.samples_per_latent);
        if audio_rate.to_bits() != AUDIO_LATENTS_PER_SECOND.to_bits() {
            return Err(refuse(format!(
                "output.audio sample_rate / samples_per_latent must be \
                 {AUDIO_LATENTS_PER_SECOND}, got {audio_rate}",
            )));
        }
        let host_plan = m
            .host_plan
            .as_ref()
            .ok_or_else(|| refuse("schema v2 bundle without host_plan"))?;
        let streams = m
            .schedule
            .shift_streams
            .as_ref()
            .ok_or_else(|| refuse("schema v2 bundle without schedule.shift_streams"))?;
        let shift = |name: &str| {
            streams
                .iter()
                .find(|s| s.name == name)
                .map(|s| s.shift)
                .ok_or_else(|| refuse(format!("schedule.shift_streams has no '{name}' stream")))
        };
        let (video_shift, audio_shift) = (shift("video")?, shift("audio")?);
        let index_of = |name: &str| {
            m.stages.iter().position(|s| s.name == name).ok_or_else(|| {
                refuse(format!(
                    "output names stage '{name}', which is not declared"
                ))
            })
        };
        let video = index_of(&output.video.source.stage)?;
        let audio = index_of(&output.audio.source.stage)?;

        let mut prefill = Vec::new();
        let mut vision_prefill = Vec::new();
        let mut keyframe_prefill = Vec::new();
        let mut steps: Vec<usize> = Vec::new();
        for (i, stage) in m.stages.iter().enumerate() {
            let phase = stage.v2_phase();
            let vision = stage.inputs.iter().any(|i| i.kind.is_vision_prefill());
            let keyframe = stage.inputs.iter().any(|i| i.kind.is_keyframe_prefill());
            let which = if keyframe {
                Prefill::Keyframe
            } else if vision {
                Prefill::Vision
            } else {
                Prefill::Text
            };
            match phase {
                StagePhase::Prefill if keyframe => keyframe_prefill.push(i),
                StagePhase::Prefill if vision => vision_prefill.push(i),
                StagePhase::Prefill => prefill.push(i),
                StagePhase::Step => steps.push(i),
                StagePhase::Final => {
                    if i != video && i != audio {
                        return Err(refuse(format!(
                            "final stage '{}' is neither the video nor the audio decode",
                            stage.name,
                        )));
                    }
                }
            }
            if stage.is_placeholder() && i != video {
                return Err(refuse(format!(
                    "stage '{}' is a placeholder; only the video decode may be one (its \
                     requests then skip video)",
                    stage.name,
                )));
            }
            if let Some(input) = stage
                .inputs
                .iter()
                .find(|input| !served(phase, i == video, which, input.kind))
            {
                return Err(refuse(format!(
                    "stage '{}' input '{}' has kind {:?}, which a {phase:?} stage is not fed",
                    stage.name, input.name, input.kind,
                )));
            }
        }
        if prefill.len() != 1 {
            return Err(refuse(format!(
                "exactly one text prefill (text encoder) stage is served; the manifest declares \
                 {}",
                prefill.len(),
            )));
        }
        if vision_prefill.len() > 1 {
            return Err(refuse(format!(
                "at most one image prefill (vision encoder) stage is served; the manifest \
                 declares {}",
                vision_prefill.len(),
            )));
        }
        if vision_prefill.first().is_some_and(|&v| v > prefill[0]) {
            return Err(refuse(format!(
                "the image prefill '{}' must be listed before the text encoder '{}'",
                m.stages[vision_prefill[0]].name, m.stages[prefill[0]].name,
            )));
        }
        if keyframe_prefill.len() > 1 {
            return Err(refuse(format!(
                "at most one keyframe prefill (video encoder) stage is served; the manifest \
                 declares {}",
                keyframe_prefill.len(),
            )));
        }
        if keyframe_prefill.first().is_some_and(|&k| k < prefill[0]) {
            return Err(refuse(format!(
                "the keyframe prefill '{}' must be listed after the text encoder '{}'",
                m.stages[keyframe_prefill[0]].name, m.stages[prefill[0]].name,
            )));
        }
        // With a vision stage every image row must name one of its outputs:
        // otherwise the encoder dispatches and the text encoder silently eats
        // zeros.
        for input in &m.stages[prefill[0]].inputs {
            let row = matches!(input.kind, K::ImageEmbeds | K::DeepstackEmbeds);
            let sourced = input.source.as_ref().is_some_and(|r| {
                vision_prefill.first().is_some_and(|&v| {
                    m.stages[v].name == r.stage && m.stages[v].outputs.contains(&r.output)
                })
            });
            if vision_prefill.is_empty() && row && input.source.is_some() {
                return Err(refuse(format!(
                    "the text encoder input '{}' names a source, but the manifest declares no \
                     vision stage to produce it",
                    input.name,
                )));
            }
            if !vision_prefill.is_empty() && row && !sourced {
                return Err(refuse(format!(
                    "the text encoder input '{}' must name the vision stage output that fills it \
                     (source {{stage, output}})",
                    input.name,
                )));
            }
        }
        if steps.is_empty() {
            return Err(refuse("the manifest declares no denoise (per-step) stage"));
        }
        for (i, role) in [(video, "video"), (audio, "audio")] {
            if m.stages[i].v2_phase() != StagePhase::Final {
                return Err(refuse(format!(
                    "the {role} decode '{}' is not a final stage",
                    m.stages[i].name,
                )));
            }
        }
        let step_outputs = |upto: usize, r: &OutputRef| {
            steps[..upto]
                .iter()
                .any(|&s| m.stages[s].name == r.stage && m.stages[s].outputs.contains(&r.output))
        };
        for (pos, &si) in steps.iter().enumerate() {
            for input in &m.stages[si].inputs {
                if input.kind == K::PrevOutput
                    && !input.source.as_ref().is_some_and(|r| step_outputs(pos, r))
                {
                    return Err(refuse(format!(
                        "stage '{}' input '{}' does not chain an earlier step stage's output",
                        m.stages[si].name, input.name,
                    )));
                }
            }
        }
        for (stream, r) in [
            ("video", &av.video.next_state),
            ("audio", &av.audio.next_state),
        ] {
            if !step_outputs(steps.len(), r) {
                return Err(refuse(format!(
                    "the {stream} next_state {}.{} is not a step stage output",
                    r.stage, r.output,
                )));
            }
        }

        if av.video.dtype != "float32" || av.audio.dtype != "float32" {
            return Err(refuse("the latent streams must be float32"));
        }
        let video_channels = static_dim(&av.video.latent_shape, 0, "video latent_shape")?;
        let latent_h = static_dim(&av.video.latent_shape, 2, "video latent_shape")?;
        let latent_w = static_dim(&av.video.latent_shape, 3, "video latent_shape")?;
        let video_cols = static_dim(&av.video.state_shape, 1, "video state_shape")?;
        let audio_channels = static_dim(&av.audio.latent_shape, 0, "audio latent_shape")?;
        let audio_cols = static_dim(&av.audio.latent_shape, 1, "audio latent_shape")?;
        if av.video.latent_shape.len() != 4 || video_cols != video_channels * PATCH_H * PATCH_W {
            return Err(refuse(format!(
                "video latent_shape {:?} and state_shape {:?} are not a 1x{PATCH_H}x{PATCH_W} \
                 patchify",
                av.video.latent_shape, av.video.state_shape,
            )));
        }
        if audio_channels != AUDIO_CHANNELS
            || static_dim(&av.audio.state_shape, 1, "audio state_shape")? != audio_cols
        {
            return Err(refuse(format!(
                "audio latent_shape {:?} / state_shape {:?} is not {AUDIO_CHANNELS} channel-major \
                 rows",
                av.audio.latent_shape, av.audio.state_shape,
            )));
        }
        let vae = host_plan.vae.clone();
        let stride = vae.spatial_stride as usize;
        let g = &m.geometry;
        if latent_w * stride != g.width as usize || latent_h * stride != g.height as usize {
            return Err(refuse(format!(
                "latent {latent_h}x{latent_w} at stride {stride} does not decode to the \
                 {}x{} geometry",
                g.width, g.height,
            )));
        }
        let text = steps
            .iter()
            .flat_map(|&s| m.stages[s].inputs.iter())
            .find(|i| i.kind == K::TextEmbeds)
            .ok_or_else(|| refuse("no step stage reads text_embeds"))?;
        let text_dim = static_dim(&text.shape, 1, "text_embeds shape")?;
        let layout = WindowLayout::new(&vae).map_err(refuse)?;
        TemporalPlan::new(&vae, RequestShape::for_duration(av.min_duration_s).latent_t)
            .map_err(|error| refuse(format!("geometry.audio_video.min_duration_s: {error}")))?;
        let video_stage = &m.stages[video];
        if !video_stage.is_placeholder() {
            if let Some(kind) = VAE_KINDS
                .iter()
                .find(|&&kind| video_stage.inputs.iter().filter(|i| i.kind == kind).count() != 1)
            {
                return Err(refuse(format!(
                    "the video decode '{}' must read {kind:?} exactly once",
                    video_stage.name,
                )));
            }
            let stitch = TileStitch::new(&vae, latent_h, latent_w).map_err(refuse)?;
            for input in &video_stage.inputs {
                let (dtype, shape) =
                    vae_input_signature(input.kind, &vae, &stitch, &layout, video_channels);
                if Dtype::from_max_name(&input.dtype) != Some(dtype) || !fits(&input.shape, &shape)
                {
                    return Err(refuse(format!(
                        "the video decode input '{}' declares {} {:?}, but the per-window \
                         stitch graph takes {dtype:?} {shape:?}",
                        input.name, input.dtype, input.shape,
                    )));
                }
            }
            if video_stage.outputs.len() != 3
                || video_stage.outputs[0] != output.video.source.output
            {
                return Err(refuse(format!(
                    "the video decode '{}' must declare [frames, tail, tail_frames] with \
                     frames the video output",
                    video_stage.name,
                )));
            }
        }
        if !m.stages[audio]
            .outputs
            .contains(&output.audio.source.output)
        {
            return Err(refuse(format!(
                "the audio decode does not declare output '{}'",
                output.audio.source.output,
            )));
        }

        let geo = AvGeometry {
            video_channels,
            latent_h,
            latent_w,
            video_cols,
            audio_channels,
            audio_cols,
            width: g.width,
            height: g.height,
            fps: output.video.fps,
            sample_rate: output.audio.sample_rate,
            samples_per_latent: output.audio.samples_per_latent as usize,
            video_shift,
            audio_shift,
            video_next: av.video.next_state.clone(),
            audio_next: av.audio.next_state.clone(),
            audio_output: output.audio.source.output.clone(),
            text_dim,
            text_dtype: parse_dtype(&text.dtype)?,
        };
        let roles = Roles {
            prefill: prefill[0],
            vision: vision_prefill.first().copied(),
            keyframe: keyframe_prefill.first().copied(),
            steps,
            video,
            audio,
        };
        let dit_rope_theta = host_plan.dit_rope_theta;
        let cond_noise_aug = f64::from(host_plan.imgvid_cond_noise_aug);
        let seats = m.geometry.batch_size as usize;
        let keyframe_images = m
            .image_preprocess
            .as_ref()
            .map(bind_keyframe_images)
            .transpose()?;
        let executor = Self {
            encoder,
            roles,
            geo,
            vae,
            dit_rope_theta,
            cond_noise_aug,
            layout,
            stages: Vec::new(),
            tail: None,
            jobs: HashMap::new(),
            // As v1: a finished clip must survive the next request finishing.
            store: Arc::new(DiffusionOutputStore::new(seats + 1)),
            keyframe_images,
            hooks: AvHooks::default(),
            stage_walls: StageWalls::default(),
            params,
        };
        // A manifest that declares the image sections promises keyframe
        // serving; a bundle that cannot keep it is refused at load, not at
        // its first keyframe request.
        if executor.keyframe_images.is_some()
            && let Err(e) = executor.keyframe_presentation()
        {
            return Err(format!(
                "image_presentation and image_preprocess are set, but keyframes cannot be \
                 served: {e}"
            ));
        }
        Ok(executor)
    }

    /// Installs the opt-in comparison hooks (see [`AvHooks`]).
    #[must_use]
    pub fn with_hooks(mut self, hooks: AvHooks) -> Self {
        self.hooks = hooks;
        self
    }

    /// The input paths this bundle declares (see [`AvCapabilities`]).
    #[must_use]
    pub fn capabilities(&self) -> AvCapabilities {
        AvCapabilities {
            vision: self.roles.vision.is_some(),
            keyframe: self.roles.keyframe.is_some(),
        }
    }

    /// The manifest's `image_presentation` when a request may carry
    /// keyframes, else why not. That needs the bundle's vision and keyframe
    /// stages and a step stage that reads the condition rows, the
    /// presentation and its `image_preprocess`, and a canvas the vision tower
    /// takes without a resize at the presentation's `pads_per_image`.
    ///
    /// # Errors
    /// [`ConditionError::KeyframesNeedImagePresentation`] for a bundle with
    /// the stages but no presentation, else
    /// [`ConditionError::KeyframesUnsupported`].
    pub fn keyframe_presentation(&self) -> Result<ImagePresentation, ConditionError> {
        let capabilities = self.capabilities();
        let reads_condition_rows = self
            .params
            .manifest
            .stages
            .iter()
            .any(|s| s.inputs.iter().any(|i| i.kind == K::VideoImgRows));
        if !(capabilities.vision && capabilities.keyframe && reads_condition_rows) {
            return Err(ConditionError::KeyframesUnsupported);
        }
        let (Some(p), Some(images)) = (
            self.params.manifest.image_presentation.as_ref(),
            self.keyframe_images.as_ref(),
        ) else {
            return Err(ConditionError::KeyframesNeedImagePresentation);
        };
        let tower = images.tower;
        let (width, height) = (self.geo.width, self.geo.height);
        let layout = tower
            .layout(width, height, None)
            .map_err(|_| ConditionError::KeyframesUnsupported)?;
        if layout.grid_w * tower.patch_size != width
            || layout.grid_h * tower.patch_size != height
            || layout.token_count != p.pads_per_image
        {
            return Err(ConditionError::KeyframesUnsupported);
        }
        Ok(p.clone())
    }

    /// Refuses `job`'s keyframes unless
    /// [`keyframe_presentation`](Self::keyframe_presentation) is set.
    ///
    /// # Errors
    /// [`AvRequestError::KeyframesNeedImagePresentation`] or
    /// [`AvRequestError::KeyframesUnsupported`].
    pub fn validate_request(&self, job: &DiffusionJob) -> Result<(), AvRequestError> {
        if job.conditions.is_empty() {
            return Ok(());
        }
        match self.keyframe_presentation() {
            Ok(_) => Ok(()),
            Err(ConditionError::KeyframesNeedImagePresentation) => {
                Err(AvRequestError::KeyframesNeedImagePresentation)
            }
            Err(_) => Err(AvRequestError::KeyframesUnsupported),
        }
    }

    /// The request's keyframe plan, or `None` for a text-only request: the
    /// anchors, the prompt's image blocks and the prepared images.
    ///
    /// `tokens` is the prompt the engine built, one image block per keyframe
    /// (`engine_core::admit_keyframes`). Everything here is checkable without
    /// a graph, so images that do not decode or expand to their blocks'
    /// placeholder counts are refused by name here rather than panicking
    /// mid-prefill.
    fn plan_keyframes(
        &self,
        id: RequestId,
        tokens: &[i64],
        job: &DiffusionJob,
    ) -> Result<Option<KeyframePlan>, String> {
        if job.conditions.is_empty() {
            return Ok(None);
        }
        let (Ok(p), Some(imgs)) = (self.keyframe_presentation(), self.keyframe_images.as_ref())
        else {
            return Err(AvRequestError::KeyframesUnsupported.to_string());
        };
        let anchors = job
            .conditions
            .iter()
            .map(|c| match c.frame_index {
                Some(FIRST_FRAME) => Ok(KeyframeAnchor::First),
                Some(LAST_FRAME) => Ok(KeyframeAnchor::Last),
                other => Err(format!(
                    "keyframe frame_index {other:?} is not 0 (first) or -1 (last)"
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let visual_text = vision_block_rows(tokens, p.block_start_id, p.block_end_id)
            .map_err(|e| format!("the prompt's image blocks: {e}"))?;
        if visual_text.len() != anchors.len() {
            return Err(format!(
                "the prompt holds {} image blocks for {} keyframes",
                visual_text.len(),
                anchors.len(),
            ));
        }
        let blocks = placeholder_rows(&visual_text, anchors.len());
        let bytes: Vec<&[u8]> = job.conditions.iter().map(|c| &*c.data).collect();
        debug!(
            request = id.0,
            images = bytes.len(),
            bytes = ?bytes.iter().map(|b| b.len()).collect::<Vec<_>>(),
            width = self.geo.width,
            height = self.geo.height,
            "keyframe images: prepare",
        );
        let encoded = imgs
            .preprocessor
            .prepare(&bytes, self.geo.width, self.geo.height)
            .map_err(|e| {
                debug!(request = id.0, error = %e, "keyframe images: prepare failed");
                format!("keyframe images: {e}")
            })?;
        let merge = i64::from(SPATIAL_MERGE_SIZE * SPATIAL_MERGE_SIZE);
        for (ordinal, (grid, rows)) in encoded
            .vision
            .grid_thw
            .as_chunks::<3>()
            .0
            .iter()
            .zip(&blocks)
            .enumerate()
        {
            let soft = grid.iter().product::<i64>() / merge;
            if usize::try_from(soft).ok() != Some(rows.len()) {
                return Err(format!(
                    "keyframe {ordinal}: the image expands to {soft} soft tokens on the \
                     {}x{} canvas, but its vision block holds {} placeholders",
                    self.geo.width,
                    self.geo.height,
                    rows.len(),
                ));
            }
        }
        Ok(Some(KeyframePlan {
            anchors,
            visual_text,
            blocks,
            encoded,
        }))
    }

    fn dump(&mut self, file: &str, key: &str, dtype: Dtype, shape: &[usize], bytes: Vec<u8>) {
        if self.hooks.dump.is_none() {
            return;
        }
        self.dump_tensor(AvDumpTensor {
            file: file.to_string(),
            key: key.to_string(),
            dtype,
            shape: shape.to_vec(),
            bytes,
        });
    }

    fn dump_tensor(&mut self, tensor: AvDumpTensor) {
        if let Some(sink) = self.hooks.dump.as_mut() {
            debug!(
                file = %tensor.file,
                key = %tensor.key,
                shape = ?tensor.shape,
                bytes = tensor.bytes.len(),
                "dump",
            );
            sink(tensor);
        }
    }

    /// Dumps both streams' current state rows as `<prefix>video_rows` and
    /// `<prefix>audio_rows`, and with keyframes the condition rows the
    /// device holds as `<prefix>keyframe_cond_rows`.
    fn dump_state(&mut self, rt: &mut dyn RuntimeBridge, job: &AvJob, file: &str, prefix: &str) {
        if self.hooks.dump.is_none() {
            return;
        }
        let (vc, ac) = (self.geo.video_cols, self.geo.audio_cols);
        if let Some(image_rows) = &job.image_rows {
            let n_cond = job.segments.cond.len();
            let mut rows = read_f32(
                rt,
                image_rows,
                (n_cond + job.video_rows) * vc,
                "image rows (dump)",
            );
            rows.truncate(n_cond * vc);
            let key = format!("{prefix}keyframe_cond_rows");
            self.dump(file, &key, Dtype::Float32, &[n_cond, vc], f32_bytes(&rows));
        }
        let video = read_f32(
            rt,
            &job.video_state,
            job.video_rows * vc,
            "video state (dump)",
        );
        let audio = read_f32(
            rt,
            &job.audio_state,
            job.audio_rows * ac,
            "audio state (dump)",
        );
        let key = format!("{prefix}video_rows");
        self.dump(
            file,
            &key,
            Dtype::Float32,
            &[job.video_rows, vc],
            f32_bytes(&video),
        );
        let key = format!("{prefix}audio_rows");
        self.dump(
            file,
            &key,
            Dtype::Float32,
            &[job.audio_rows, ac],
            f32_bytes(&audio),
        );
    }

    /// The stitch, first-window and ramp inputs of the video decode.
    fn tail_consts(
        rt: &mut dyn RuntimeBridge,
        vae: &VaeHostPlan,
        geo: &AvGeometry,
        layout: &WindowLayout,
        stage: &AvStage,
    ) -> TailConsts {
        let st = TileStitch::new(vae, geo.latent_h, geo.latent_w)
            .unwrap_or_else(|e| panic!("vae_decode stitch plan: {e}"));
        let stride = vae.spatial_stride as usize;
        let (height, width) = (to_i64(geo.latent_h * stride), to_i64(geo.latent_w * stride));
        let rope_dim = vae.rope_dim as usize;
        let rope_rows = to_i64(st.rope_cos.len() / rope_dim);
        let held = layout.tail.len();
        let mut stitch = Vec::new();
        let (mut zero_tail, mut ramp_first, mut ramp_blend) = (None, None, None);
        for (slot, input) in stage.inputs.iter().enumerate() {
            let data = match input.kind {
                K::VaeTileRows => {
                    HostData::i64(vec![to_i64(st.tiles_y), to_i64(st.tile_h)], &st.tile_rows)
                }
                K::VaeTileCols => {
                    HostData::i64(vec![to_i64(st.tiles_x), to_i64(st.tile_w)], &st.tile_cols)
                }
                K::VaeRopeCos => HostData::f32(vec![rope_rows, to_i64(rope_dim)], &st.rope_cos),
                K::VaeRopeSin => HostData::f32(vec![rope_rows, to_i64(rope_dim)], &st.rope_sin),
                K::VaeRowC => HostData::i64(vec![height], &st.row_c),
                K::VaeRowU => HostData::i64(vec![height], &st.row_u),
                K::VaeColC => HostData::i64(vec![width], &st.col_c),
                K::VaeColL => HostData::i64(vec![width], &st.col_l),
                K::VaeWy => HostData::f32(vec![height], &st.wy),
                K::VaeWx => HostData::f32(vec![width], &st.wx),
                K::VaePrevTail => {
                    let shape = vec![1, 3, to_i64(held), height, width];
                    zero_tail = Some(materialize(
                        rt,
                        &stage.name,
                        input,
                        HostData::zeros(Dtype::Float32, shape),
                    ));
                    continue;
                }
                K::VaeTemporalRamp => {
                    #[allow(clippy::cast_precision_loss, reason = "a handful of frames")]
                    let blend: Vec<f32> = (0..held).map(|k| k as f32 / held as f32).collect();
                    let shape = vec![to_i64(held)];
                    ramp_first = Some(materialize(
                        rt,
                        &stage.name,
                        input,
                        HostData::f32(shape.clone(), &vec![1.0; held]),
                    ));
                    ramp_blend = Some(materialize(
                        rt,
                        &stage.name,
                        input,
                        HostData::f32(shape, &blend),
                    ));
                    continue;
                }
                _ => continue,
            };
            stitch.push((slot, materialize(rt, &stage.name, input, data)));
        }
        TailConsts {
            stitch,
            zero_tail: zero_tail.expect("the video decode reads prev_tail (validated)"),
            ramp_first: ramp_first.expect("the video decode reads temporal_ramp (validated)"),
            ramp_blend: ramp_blend.expect("the video decode reads temporal_ramp (validated)"),
        }
    }

    /// Drops the jobs of requests no longer scheduled (cancelled mid-loop),
    /// with any uncollected clip.
    fn reclaim_stale(&mut self, batch: &ReadyBatch) {
        let live: SmallVec<[RequestId; 4]> = batch.sequences.iter().map(|s| s.id).collect();
        let stale: Vec<RequestId> = self
            .jobs
            .keys()
            .filter(|id| !live.contains(id))
            .copied()
            .collect();
        for id in stale {
            info!(request = id.0, "reclaiming a cancelled audio-video request");
            self.jobs.remove(&id);
            self.store.remove(id);
        }
    }

    /// Prefill: plan the request, encode the prompt, seed both streams,
    /// build the schedules, and run denoise step 0.
    #[allow(clippy::too_many_lines)]
    fn run_prefill(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        id: RequestId,
        tokens: &[i64],
        job: &DiffusionJob,
        keyframes: Option<KeyframePlan>,
    ) -> AvJob {
        if !self.jobs.is_empty() {
            self.reclaim_stale(batch);
        }
        // A new request opens its own dispatch-wall ledger.
        self.stage_walls.clear();
        let started = Instant::now();
        let duration = job
            .duration_s
            .expect("audio-video requests carry duration_s (Engine::submit_audio_video)");
        assert!(
            job.skip_video || self.stages[self.roles.video].is_some(),
            "the bundle's video decode is a placeholder; only skip_video requests are served",
        );
        let shape = RequestShape::for_duration(duration);
        let g = &self.geo;
        // The keyframe stage's noise injections, copied out of the hooks: the
        // encoder dumps below borrow the executor mutably, so the hook cannot
        // be held past them.
        let (kf_eps, kf_noise) = match (&keyframes, self.hooks.keyframes.as_ref()) {
            (Some(_), Some(k)) => (k.posterior_eps.clone(), k.aug_noise.clone()),
            _ => (None, None),
        };
        let packed = build_packed_positions(&PackedSpec {
            text_len: tokens.len(),
            latent_t: shape.latent_t,
            latent_h: g.latent_h,
            latent_w: g.latent_w,
            audio_t: shape.audio_t,
            keyframes: keyframes
                .as_ref()
                .map_or_else(Vec::new, |k| k.anchors.clone()),
            visual_text: keyframes
                .as_ref()
                .map_or_else(Vec::new, |k| k.visual_text.clone()),
        })
        .unwrap_or_else(|e| panic!("request plan: {e}"));
        let rows = request_rows(&packed);
        let rope = build_rope_table(&packed.positions, &rope_inv_freq(self.dit_rope_theta));
        let seq_len = packed.seq_len();
        let (video_rows, audio_rows) = (rows.video_target_rows.len(), rows.audio_row_index.len());
        assert_eq!(
            video_rows,
            shape.latent_t * (g.latent_h / PATCH_H) * (g.latent_w / PATCH_W),
            "the packed video segment must be the whole video state",
        );
        assert_eq!(audio_rows, g.audio_channels * shape.audio_t);
        let n_cond = packed.segments.cond.len();
        if let Some(k) = &keyframes {
            assert_eq!(
                n_cond,
                k.anchors.len() * (g.latent_h / PATCH_H) * (g.latent_w / PATCH_W),
                "the packed plan holds {n_cond} condition rows, but {} anchors need {}",
                k.anchors.len(),
                k.anchors.len() * (g.latent_h / PATCH_H) * (g.latent_w / PATCH_W),
            );
            assert!(
                self.params
                    .manifest
                    .stages
                    .iter()
                    .any(|s| s.inputs.iter().any(|i| i.kind == K::VideoImgRows)),
                "keyframes need a step stage that reads video_img_rows",
            );
        }
        info!(
            request = id.0,
            duration_s = duration,
            frames = shape.frames,
            latent_t = shape.latent_t,
            audio_t = shape.audio_t,
            seq_len,
            cond_rows = n_cond,
            steps = job.num_denoise_steps,
            skip_video = job.skip_video,
            "audio-video request plan",
        );

        let text_len = tokens.len();
        let s = to_i64(text_len);

        // Image encode (fl2va): the keyframe images through the host
        // preprocessor, then the bundle's vision stage, whose outputs stay on
        // the device for the text encoder. Without images the stage is not
        // dispatched at all and the image rows below stay empty.
        let mut vision_rows: Vec<(String, TensorHandle)> = Vec::new();
        // With dumps on, the vision stage's eight inputs and four outputs are
        // collected here and written once the geometry borrow is over. Off,
        // nothing is read, cloned or pushed.
        let mut vision_dumps: Vec<AvDumpTensor> = Vec::new();
        let mut image_index: Vec<i32> = Vec::new();
        let mut positions: Option<Vec<i64>> = None;
        let mut prepared: Option<H3Keyframes> = None;
        if let Some(KeyframePlan {
            blocks, encoded, ..
        }) = keyframes
        {
            let vision = &encoded.vision;
            let count = blocks.len();
            // The inputs carry the patch rows, not their width: it is the
            // pixel-value array over its row count.
            let patch_dim = to_i64(vision.pixel_values.len() / vision.num_patches);
            let si = self
                .roles
                .vision
                .expect("the manifest declares a vision stage (validated)");
            let dump_on = self.hooks.dump.is_some();
            let stage = self.stages[si]
                .as_mut()
                .expect("the vision stage is compiled (validated)");
            let held: Vec<Held> = stage
                .inputs
                .iter()
                .map(|input| {
                    let rows = to_i64(vision.num_patches);
                    let pos_rows = to_i64(vision.num_position_rows);
                    let images = to_i64(count);
                    let data = match input.kind {
                        K::PixelValues => {
                            HostData::f32(vec![rows, patch_dim], &vision.pixel_values)
                        }
                        K::VisionPosWeights => HostData::f32(vec![4, pos_rows, 1], &vision.weights),
                        K::VisionPosIndices => HostData::i64(vec![4, pos_rows], &vision.indices),
                        K::VisionRotPosIds => {
                            HostData::i32(vec![rows, 2], &vision.vision_position_ids)
                        }
                        K::VisionMaxGridSize => HostData::i32(Vec::new(), &[vision.max_grid_size]),
                        K::ImageGridThw => HostData::i64(vec![images, 3], &vision.grid_thw),
                        K::VisionCuSeqlens => HostData::u32(vec![images + 1], &vision.cu_seqlens),
                        K::VisionMaxSeqlen => HostData::u32(vec![1], &[vision.max_seqlen]),
                        other => unreachable!("validated vision prefill kind {other:?}"),
                    };
                    if dump_on {
                        // The bytes as fed, which is what a reference run has
                        // to be fed too; a host-resident slot never reached
                        // the device at all.
                        vision_dumps.push(AvDumpTensor {
                            file: "vision_encoder".to_string(),
                            key: format!("in.{}", input.name),
                            dtype: data.dtype,
                            shape: to_dims(&data.shape),
                            bytes: data.bytes.clone(),
                        });
                    }
                    materialize(rt, &stage.name, input, data)
                })
                .collect();
            let feeds: Vec<Feed<'_>> = held.iter().map(Held::feed).collect();
            let outs = dispatch(rt, batch.batch_id, stage, &feeds, &mut self.stage_walls);
            drop(feeds);
            vision_rows = stage.outputs.iter().cloned().zip(outs).collect();
            if dump_on {
                // The rows the text encoder consumes, read back where they are
                // produced so the text encoder's dispatch cannot have touched
                // them. Each is `[soft_tokens, text_dim]` in the bundle's text
                // dtype, whose width follows from the element count.
                let soft = vision.num_soft_tokens;
                for (name, tensor) in &vision_rows {
                    let (dtype, bytes, elems) = read_any(rt, tensor, "vision stage output (dump)");
                    assert_eq!(
                        elems % soft,
                        0,
                        "vision stage output '{name}' carries {elems} elements, not a whole \
                         number of {soft} soft-token rows",
                    );
                    vision_dumps.push(AvDumpTensor {
                        file: "vision_encoder".to_string(),
                        key: name.clone(),
                        dtype,
                        shape: vec![soft, elems / soft],
                        bytes,
                    });
                }
            }
            info!(
                request = id.0,
                images = count,
                patches = vision.num_patches,
                soft_tokens = vision.num_soft_tokens,
                "image encode dispatched",
            );

            // The prompt rows the stage's rows replace, and the 3-D positions
            // that lay out the merged grids.
            image_index = blocks.concat();
            assert_eq!(
                image_index.len(),
                vision.num_soft_tokens,
                "the prompt's vision blocks hold {} image rows, but the preprocessor expands \
                 the request's images to {}",
                image_index.len(),
                vision.num_soft_tokens,
            );
            positions = Some(mrope_position_ids(text_len, &blocks, &vision.grid_thw));
            prepared = Some(encoded);
        }

        // Text encode: the unpadded prompt, a causal bias, the 3-D M-RoPE
        // positions and the vision rows when the request has images, else
        // 1-D positions and empty vision rows (text only).
        // Only a request that ran the vision stage has rows to source; a
        // text-only request supplies empty vision rows to the encoder.
        let sourced = !vision_rows.is_empty();
        let encoder = self.stages[self.roles.prefill]
            .as_mut()
            .expect("the prefill stage is compiled (validated)");
        let held: Vec<Option<Held>> = encoder
            .inputs
            .iter()
            .map(|input| {
                let data = match input.kind {
                    K::TokenIds => HostData::i64(vec![s], tokens),
                    K::AttentionMask => {
                        HostData::f32(vec![1, 1, s, s], &attention_bias(text_len, text_len))
                    }
                    K::MropePositionIds => HostData::i64(
                        vec![3, s],
                        &match &positions {
                            Some(pos) => pos.clone(),
                            None => (0..3).flat_map(|_| 0..s).collect(),
                        },
                    ),
                    K::ImageTokenIndex => {
                        HostData::i32(vec![to_i64(image_index.len())], &image_index)
                    }
                    // An image row the vision stage fills is wired below.
                    K::ImageEmbeds | K::DeepstackEmbeds if sourced => return None,
                    K::ImageEmbeds | K::DeepstackEmbeds => HostData::zeros(
                        parse_dtype(&input.dtype).unwrap_or_else(|e| panic!("{e}")),
                        input.shape.iter().map(|&d| d.max(0)).collect(),
                    ),
                    other => unreachable!("validated prefill kind {other:?}"),
                };
                Some(materialize(rt, &encoder.name, input, data))
            })
            .collect();
        // Wiring reads only the input names and the manifest sources, so the
        // feeds borrow nothing from the stage they are dispatched to.
        let stage_name = encoder.name.clone();
        let wiring: Vec<(String, Option<String>)> = encoder
            .inputs
            .iter()
            .map(|i| (i.name.clone(), i.source.as_ref().map(|s| s.output.clone())))
            .collect();
        let feeds: Vec<Feed<'_>> = wiring
            .iter()
            .enumerate()
            .map(|(slot, (name, source))| match (&held[slot], source) {
                (Some(held), _) => held.feed(),
                (None, Some(output)) => {
                    let (_, tensor) = vision_rows
                        .iter()
                        .find(|(produced, _)| produced == output)
                        .unwrap_or_else(|| {
                            panic!(
                                "stage '{stage_name}' input '{name}': the vision stage produced \
                                 no output '{output}'"
                            )
                        });
                    Feed::Tensor(tensor)
                }
                (None, None) => unreachable!("validated: an unsourced image row is zeroed"),
            })
            .collect();
        let mut outs = dispatch(rt, batch.batch_id, encoder, &feeds, &mut self.stage_walls);
        drop(feeds);
        let mut encoder_out = outs.swap_remove(0);
        let (text_dim, text_dtype) = (g.text_dim, g.text_dtype);
        let (video_cols, audio_cols) = (g.video_cols, g.audio_cols);
        let (video_shift, audio_shift) = (g.video_shift, g.audio_shift);
        // The keyframe encoder's geometry, copied out of `g`: the dumps below
        // borrow the executor mutably, so the field borrow has to end here.
        let (canvas_w, canvas_h) = (g.width, g.height);
        let (kf_channels, kf_lat_h, kf_lat_w) = (g.video_channels, g.latent_h, g.latent_w);
        // The vision stage's taps, collected while its own borrow was live.
        for tensor in vision_dumps.drain(..) {
            self.dump_tensor(tensor);
        }
        if let Some(t) = &self.hooks.encoder_output {
            assert!(
                t.dtype == text_dtype
                    && t.shape == [1, text_len, text_dim]
                    && t.bytes.len() == text_len * text_dim * text_dtype.size_bytes(),
                "injected encoder output is {:?} {:?} ({} bytes), but the request needs \
                 {text_dtype:?} [1, {text_len}, {text_dim}]",
                t.dtype,
                t.shape,
                t.bytes.len(),
            );
            info!(request = id.0, "encoder output injected, not computed");
            debug!(shape = ?t.shape, ?text_dtype, "upload h3_encoder_output_injected");
            encoder_out = rt.upload_to_gpu(
                "h3_encoder_output_injected",
                &t.bytes,
                &[1, s, to_i64(text_dim)],
                text_dtype,
            );
            assert!(
                !encoder_out.is_null(),
                "injected encoder output: upload failed"
            );
        }
        // The tensor the step stages consume: the injected bytes as uploaded,
        // else the encoder's own output.
        if self.hooks.dump.is_some() {
            let bytes = match &self.hooks.encoder_output {
                Some(t) => t.bytes.clone(),
                None => read_bytes(
                    rt,
                    &encoder_out,
                    text_dtype,
                    text_len * text_dim,
                    "encoder output (dump)",
                ),
            };
            self.dump(
                "encoder",
                "hidden_states_tap",
                text_dtype,
                &[1, text_len, text_dim],
                bytes,
            );
        }
        let embeds = rt.create_view(&encoder_out, &[s, to_i64(text_dim)], text_dtype);

        // Keyframe encode (fl2va): the bundle's encoder stage takes one
        // canvas and the posterior noise per dispatch and returns that
        // keyframe's clean condition rows, which the host reads back and
        // blends with its own condition-noise draw. The noise is not the
        // reference's `[latent_t + n_kf]`-frame draw: only its first frame
        // reaches the rows, so one frame is drawn directly.
        let mut cond_rows: Option<Vec<f32>> = None;
        if let Some(keyframe) = prepared.as_ref() {
            let (channels, lat_h, lat_w) = (kf_channels, kf_lat_h, kf_lat_w);
            let frame_rows = (lat_h / PATCH_H) * (lat_w / PATCH_W);
            let aug = to_f32(self.cond_noise_aug);
            let eps = kf_eps.unwrap_or_else(|| keyframe_posterior_eps(channels, lat_h, lat_w));
            assert_eq!(
                eps.len(),
                channels * lat_h * lat_w,
                "the injected posterior noise has {} values, but a keyframe needs [{channels}, \
                 {lat_h}, {lat_w}]",
                eps.len(),
            );
            let noise = kf_noise.unwrap_or_else(|| {
                seeded_normal_latents(job.seed ^ COND_NOISE_STREAM, channels * lat_h * lat_w)
            });
            assert_eq!(
                noise.len(),
                channels * lat_h * lat_w,
                "the injected condition noise has {} values, but a keyframe needs [{channels}, \
                 {lat_h}, {lat_w}]",
                noise.len(),
            );
            let noise_rows = patchify_video(&noise, [channels, 1, lat_h, lat_w])
                .unwrap_or_else(|e| panic!("keyframe condition noise: {e}"));
            let si = self
                .roles
                .keyframe
                .expect("the manifest declares a keyframe encode stage (validated)");
            let mut rows = Vec::with_capacity(n_cond * video_cols);
            for (ordinal, canvas) in keyframe.canvases.iter().enumerate() {
                let stage = self.stages[si]
                    .as_mut()
                    .expect("the keyframe stage is compiled (validated)");
                assert_eq!(
                    canvas.dimensions(),
                    (canvas_w, canvas_h),
                    "keyframe {ordinal}: the canvas is not the bundle's geometry",
                );
                let held: Vec<Held> = stage
                    .inputs
                    .iter()
                    .map(|input| {
                        let data = match input.kind {
                            K::KeyframeImage => HostData::u8(
                                vec![i64::from(canvas_h), i64::from(canvas_w), 3],
                                canvas.as_raw(),
                            ),
                            K::KeyframeEps => HostData::f32(
                                vec![to_i64(channels), to_i64(lat_h), to_i64(lat_w)],
                                &eps,
                            ),
                            other => unreachable!("validated keyframe prefill kind {other:?}"),
                        };
                        materialize(rt, &stage.name, input, data)
                    })
                    .collect();
                let feeds: Vec<Feed<'_>> = held.iter().map(Held::feed).collect();
                let outs = dispatch(rt, batch.batch_id, stage, &feeds, &mut self.stage_walls);
                drop(feeds);
                assert_eq!(
                    outs.len(),
                    1,
                    "the keyframe stage declares {} outputs; the encoder's rows are one",
                    stage.outputs.len(),
                );
                let clean = read_f32(rt, &outs[0], frame_rows * video_cols, "keyframe rows");
                rows.extend(
                    clean
                        .iter()
                        .zip(&noise_rows)
                        .map(|(&row, &noise)| aug * row + (1.0 - aug) * noise),
                );
                info!(
                    request = id.0,
                    keyframe = ordinal,
                    rows = frame_rows,
                    "keyframe encode dispatched",
                );
            }
            assert_eq!(
                rows.len(),
                n_cond * video_cols,
                "the keyframe stage filled {} of the plan's {} condition rows",
                rows.len() / video_cols,
                n_cond,
            );
            cond_rows = Some(rows);
        }

        // Seeded state rows, video first, drawn in row layout, unless the
        // hook injects them.
        let normals;
        let (video_init, audio_init): (&[f32], &[f32]) = if let Some(init) =
            &self.hooks.initial_state
        {
            assert!(
                init.video.len() == video_rows * video_cols
                    && init.audio.len() == audio_rows * audio_cols,
                "injected initial state has {} video and {} audio values, but the \
                     request plan needs [{video_rows}, {video_cols}] and \
                     [{audio_rows}, {audio_cols}]",
                init.video.len(),
                init.audio.len(),
            );
            info!(request = id.0, "initial state rows injected, not seeded");
            (&init.video, &init.audio)
        } else {
            normals =
                seeded_normal_latents(job.seed, video_rows * video_cols + audio_rows * audio_cols);
            normals.split_at(video_rows * video_cols)
        };
        let video_state = upload_f32(
            rt,
            "h3_video_state_init",
            &[to_i64(video_rows), to_i64(video_cols)],
            video_init,
        );
        let audio_state = upload_f32(
            rt,
            "h3_audio_state_init",
            &[to_i64(audio_rows), to_i64(audio_cols)],
            audio_init,
        );
        // Condition rows first, then the initial state; the state part is
        // rewritten before every step.
        let image_rows = cond_rows.as_ref().map(|cond| {
            let rows: Vec<f32> = cond.iter().chain(video_init).copied().collect();
            upload_f32(
                rt,
                "h3_image_rows",
                &[to_i64(n_cond + video_rows), to_i64(video_cols)],
                &rows,
            )
        });
        if self.hooks.dump.is_some() {
            let (video, audio) = (f32_bytes(video_init), f32_bytes(audio_init));
            let cond = cond_rows.as_ref().map(|rows| f32_bytes(rows));
            let dt = Dtype::Float32;
            self.dump(
                "denoise_loop",
                "initial_video_rows",
                dt,
                &[video_rows, video_cols],
                video,
            );
            self.dump(
                "denoise_loop",
                "initial_audio_rows",
                dt,
                &[audio_rows, audio_cols],
                audio,
            );
            if let Some(bytes) = cond {
                self.dump(
                    "denoise_loop",
                    "keyframe_cond_rows",
                    dt,
                    &[n_cond, video_cols],
                    bytes,
                );
            }
        }
        let video_schedule = StreamSchedule::new(video_shift, job.num_denoise_steps);
        let audio_schedule = StreamSchedule::new(audio_shift, job.num_denoise_steps);

        let seq = to_i64(seq_len);
        let mut request_feeds = Vec::new();
        for &si in &self.roles.steps {
            let stage = self.stages[si]
                .as_ref()
                .expect("step stages are compiled (validated)");
            for (slot, input) in stage.inputs.iter().enumerate() {
                let data = match input.kind {
                    K::RowSource => HostData::i64(vec![seq], &rows.row_source),
                    K::RopeCos => HostData::f32(vec![seq, to_i64(ROPE_HALF_DIM)], &rope.cos),
                    K::RopeSin => HostData::f32(vec![seq, to_i64(ROPE_HALF_DIM)], &rope.sin),
                    K::CuSeqlens => HostData::u32(vec![3], &rows.cu_seqlens),
                    K::MaxSeqLen => HostData::u32(vec![1], &[rows.max_seq_len]),
                    K::VideoTargetRows => {
                        HostData::i64(vec![to_i64(video_rows)], &rows.video_target_rows)
                    }
                    K::AudioRowIndex => {
                        HostData::i64(vec![to_i64(audio_rows)], &rows.audio_row_index)
                    }
                    _ => continue,
                };
                request_feeds.push((si, slot, materialize(rt, &stage.name, input, data)));
            }
        }

        let mut av_job = AvJob {
            step: 0,
            num_denoise_steps: job.num_denoise_steps,
            seed: job.seed,
            skip_video: job.skip_video,
            shape,
            tags: packed.tags,
            segments: packed.segments,
            seq_len,
            video_rows,
            audio_rows,
            video_state,
            audio_state,
            image_rows,
            encoder_out,
            embeds,
            request_feeds,
            step_keep: Vec::new(),
            video_schedule,
            audio_schedule,
            prefill_seconds: started.elapsed().as_secs_f64(),
            denoise_seconds: 0.0,
        };
        self.run_step(rt, batch.batch_id, &mut av_job);
        av_job
    }

    /// Copies the video state in behind the condition rows of the image
    /// rows, if the request has them.
    fn refresh_image_rows(&self, rt: &mut dyn RuntimeBridge, job: &AvJob) {
        if let Some(image_rows) = &job.image_rows {
            let row_bytes = self.geo.video_cols * Dtype::Float32.size_bytes();
            rt.copy_tensor_range(
                image_rows,
                job.segments.cond.len() * row_bytes,
                &job.video_state,
                0,
                job.video_rows * row_bytes,
            );
        }
    }

    /// One denoise step: the step stages in manifest order, `prev_output`
    /// inputs chained by name, then each stream's `next_state` output
    /// becomes its state.
    fn run_step(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, job: &mut AvJob) {
        assert!(
            job.step < job.num_denoise_steps,
            "scheduler over-ran the step budget ({}/{})",
            job.step,
            job.num_denoise_steps,
        );
        let started = Instant::now();
        let i = job.step as usize;
        let (t_video, t_audio) = (
            job.video_schedule.timesteps[i],
            job.audio_schedule.timesteps[i],
        );
        let plan = timestep_plan(
            &job.tags,
            &job.segments,
            t_video,
            t_audio,
            self.cond_noise_aug,
        );
        let seq = to_i64(job.seq_len);
        job.step_keep.clear();
        self.refresh_image_rows(rt, job);
        let mut outputs: Vec<(String, String, TensorHandle)> = Vec::new();
        for &si in &self.roles.steps {
            let stage = self.stages[si]
                .as_mut()
                .expect("step stages are compiled (validated)");
            let mut fresh: Vec<(usize, Held)> = Vec::new();
            for (slot, input) in stage.inputs.iter().enumerate() {
                let data = match input.kind {
                    K::TimestepTable => HostData::f32(vec![to_i64(plan.table.len())], &plan.table),
                    K::TimestepIndex => HostData::i64(vec![seq], &plan.inverse),
                    K::AdalnIndex => HostData::i64(vec![seq], &plan.adaln),
                    K::VideoTimestep => HostData::f32(vec![1], &[t_video]),
                    K::AudioTimestep => HostData::f32(vec![1], &[t_audio]),
                    K::VideoSigmaRatio => HostData::f32(vec![1], &[job.video_schedule.ratios[i]]),
                    K::AudioSigmaRatio => HostData::f32(vec![1], &[job.audio_schedule.ratios[i]]),
                    _ => continue,
                };
                fresh.push((slot, materialize(rt, &stage.name, input, data)));
            }
            let feeds: Vec<Feed<'_>> = stage
                .inputs
                .iter()
                .enumerate()
                .map(|(slot, input)| match input.kind {
                    K::VideoLatents => Feed::Tensor(&job.video_state),
                    K::VideoImgRows => {
                        Feed::Tensor(job.image_rows.as_ref().unwrap_or(&job.video_state))
                    }
                    K::AudioLatents => Feed::Tensor(&job.audio_state),
                    K::TextEmbeds => Feed::Tensor(&job.embeds),
                    K::PrevOutput => {
                        let src = input.source.as_ref().expect("validated prev_output source");
                        let (_, _, tensor) = outputs
                            .iter()
                            .find(|(st, out, _)| *st == src.stage && *out == src.output)
                            .expect("validated: an earlier step stage's output");
                        Feed::Tensor(tensor)
                    }
                    _ => fresh
                        .iter()
                        .find(|(s, _)| *s == slot)
                        .map(|(_, held)| held)
                        .or_else(|| {
                            job.request_feeds
                                .iter()
                                .find(|(st, s, _)| *st == si && *s == slot)
                                .map(|(_, _, held)| held)
                        })
                        .map_or_else(
                            || panic!("step input '{}' has no feed", input.name),
                            Held::feed,
                        ),
                })
                .collect();
            let handles = dispatch(rt, batch_id, stage, &feeds, &mut self.stage_walls);
            drop(feeds);
            for (name, tensor) in stage.outputs.iter().zip(handles) {
                outputs.push((stage.name.clone(), name.clone(), tensor));
            }
            job.step_keep
                .extend(fresh.into_iter().map(|(_, held)| held));
        }
        job.video_state = take_output(&mut outputs, &self.geo.video_next);
        job.audio_state = take_output(&mut outputs, &self.geo.audio_next);
        job.step += 1;
        job.denoise_seconds += started.elapsed().as_secs_f64();
        self.dump_step_state(rt, job);
        debug!(
            step = i,
            t_video,
            t_audio,
            unique_timesteps = plan.table.len(),
            "denoise step"
        );
    }

    fn dump_step_state(&mut self, rt: &mut dyn RuntimeBridge, job: &AvJob) {
        if job.step == job.num_denoise_steps {
            self.dump_state(rt, job, "denoise_loop", "final_");
        } else if DUMP_STEPS.contains(&job.step) {
            let file = format!("denoise_step{:02}", job.step);
            self.dump_state(rt, job, &file, "in.");
        }
    }

    /// The decode tails after the last step: audio, then (unless skipped)
    /// the windowed video, the encoder, and the store.
    fn finish(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        id: RequestId,
        job: &AvJob,
    ) -> Result<(), String> {
        let mut phases = vec![
            ("prefill", job.prefill_seconds),
            ("denoise", job.denoise_seconds),
        ];
        let started = Instant::now();
        let pcm_planar = self.decode_audio(rt, batch_id, job);
        phases.push(("audio_tail", started.elapsed().as_secs_f64()));

        let container = if job.skip_video {
            None
        } else {
            let started = Instant::now();
            let frames = self.decode_video(rt, batch_id, job);
            phases.push(("video_tail", started.elapsed().as_secs_f64()));
            let started = Instant::now();
            let g = &self.geo;
            let input = AvEncodeInput {
                frames,
                pcm_interleaved: interleave(&pcm_planar, g.audio_channels),
                width: g.width,
                height: g.height,
                fps: g.fps,
                sample_rate: g.sample_rate,
                channels: u16::try_from(g.audio_channels).expect("2 channels"),
            };
            debug!(
                frames = input.frames.len(),
                samples = input.pcm_interleaved.len(),
                width = input.width,
                height = input.height,
                fps = input.fps,
                sample_rate = input.sample_rate,
                "encoder input",
            );
            let bytes = (self.encoder)(input)
                .map_err(|error| format!("audio-video encoder failed: {error}"))?;
            debug!(bytes = bytes.len(), "encoder output");
            phases.push(("encode", started.elapsed().as_secs_f64()));
            Some(bytes)
        };

        let g = &self.geo;
        let frames = u32::try_from(job.shape.frames).expect("frame count fits u32");
        let stage_seconds = self.stage_walls.take();
        info!(
            request = id.0,
            ?phases,
            stage_seconds = ?stage_seconds,
            frames,
            skip_video = job.skip_video,
            "audio-video clip finished"
        );
        self.store.insert(
            id,
            GeneratedAudioVideo {
                container,
                container_mime_type: "video/mp4",
                width: g.width,
                height: g.height,
                fps: g.fps,
                frames,
                duration_seconds: f64::from(frames) / f64::from(g.fps),
                audio_sample_rate: g.sample_rate,
                audio_channels: u16::try_from(g.audio_channels).expect("2 channels"),
                pcm_planar,
                seed: job.seed,
                phase_seconds: phases,
                stage_seconds,
            },
        );
        Ok(())
    }

    /// Audio state rows to `[channels, cols, T]` latents, one decode call,
    /// and the planar PCM it returns.
    fn decode_audio(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, job: &AvJob) -> Vec<f32> {
        let g = &self.geo;
        let audio_t = job.shape.audio_t;
        let rows = read_f32(
            rt,
            &job.audio_state,
            job.audio_rows * g.audio_cols,
            "audio state",
        );
        let latent = audio_rows_to_latent(&rows, [g.audio_channels, g.audio_cols, audio_t])
            .unwrap_or_else(|e| panic!("audio state rows: {e}"));
        let stage = self.stages[self.roles.audio]
            .as_mut()
            .expect("the audio decode is compiled (validated)");
        let shape = vec![
            to_i64(g.audio_channels),
            to_i64(g.audio_cols),
            to_i64(audio_t),
        ];
        let held: Vec<Held> = stage
            .inputs
            .iter()
            .map(|input| {
                assert_eq!(input.kind, K::AudioLatents, "validated audio decode kind");
                materialize(
                    rt,
                    &stage.name,
                    input,
                    HostData::f32(shape.clone(), &latent),
                )
            })
            .collect();
        let feeds: Vec<Feed<'_>> = held.iter().map(Held::feed).collect();
        let outs = dispatch(rt, batch_id, stage, &feeds, &mut self.stage_walls);
        let pos = stage
            .outputs
            .iter()
            .position(|o| *o == g.audio_output)
            .expect("validated audio output");
        let (channels, cols, samples) = (
            g.audio_channels,
            g.audio_cols,
            audio_t * g.samples_per_latent,
        );
        let pcm = read_f32(rt, &outs[pos], channels * samples, "audio decode output");
        if self.hooks.dump.is_some() {
            let dt = Dtype::Float32;
            let file = "audio_vae_decode";
            // The graph denormalizes, so this is not the reference's `input`.
            self.dump(
                file,
                "input_normalized",
                dt,
                &[channels, cols, audio_t],
                f32_bytes(&latent),
            );
            self.dump(file, "output", dt, &[channels, 1, samples], f32_bytes(&pcm));
        }
        pcm
    }

    /// Video state rows to latents, then one `vae_decode` call per temporal
    /// window; returns the request's frames as packed RGB8.
    fn decode_video(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        job: &AvJob,
    ) -> Vec<Vec<u8>> {
        let g = &self.geo;
        let latent_t = job.shape.latent_t;
        let rows = read_f32(
            rt,
            &job.video_state,
            job.video_rows * g.video_cols,
            "video state",
        );
        let latent = unpatchify_video(&rows, [g.video_channels, latent_t, g.latent_h, g.latent_w])
            .unwrap_or_else(|e| panic!("video state rows: {e}"));
        let plan = TemporalPlan::new(&self.vae, latent_t)
            .unwrap_or_else(|e| panic!("vae_decode window plan: {e}"));
        let layout = WindowLayout::from_plan(&plan)
            .unwrap_or_else(|e| panic!("vae_decode window plan: {e}"));
        assert_eq!(
            layout, self.layout,
            "every request decodes with the compiled window layout"
        );
        assert_eq!(
            plan.output_frames, job.shape.frames,
            "the window plan must emit the request's aligned frame count",
        );
        let stride = self.vae.spatial_stride as usize;
        let pixels = g.latent_h * stride * g.latent_w * stride;
        let window = layout.latents;
        let plane = g.latent_h * g.latent_w;
        let tail = self
            .tail
            .as_ref()
            .expect("tail inputs are built at initialize with the video decode");
        let stage = self.stages[self.roles.video]
            .as_mut()
            .expect("the video decode is compiled (checked at prefill)");
        let latents_slot = stage
            .inputs
            .iter()
            .position(|i| i.kind == K::VideoLatents)
            .expect("validated video_latents input");
        let window_shape = vec![
            1,
            to_i64(g.video_channels),
            to_i64(window),
            to_i64(g.latent_h),
            to_i64(g.latent_w),
        ];

        let mut sink = FrameSink {
            frames: Vec::with_capacity(plan.output_frames),
            pixels,
            limit: plan.output_frames,
        };
        let mut prev_tail: Option<TensorHandle> = None;
        let mut last_tail_frames: Option<TensorHandle> = None;
        for (k, clip) in plan.clips.iter().enumerate() {
            assert_eq!(clip.len(), window, "every clip is one compiled window");
            let block = window_block(&latent, g.video_channels, latent_t, plane, clip);
            let latents = materialize(
                rt,
                &stage.name,
                &stage.inputs[latents_slot],
                HostData::f32(window_shape.clone(), &block),
            );
            let feeds = window_feeds(&stage.inputs, &latents, prev_tail.as_ref(), tail, k == 0);
            let mut outs = dispatch(rt, batch_id, stage, &feeds, &mut self.stage_walls);
            drop(feeds);
            let tail_frames = outs.pop().expect("validated: 3 outputs");
            let tail_out = outs.pop().expect("validated: 3 outputs");
            let piece = outs.pop().expect("validated: 3 outputs");
            sink.push(rt, &piece, layout.piece.len(), "vae_decode frames");
            // The next window blends with this window's held frames, on the
            // device; the previous tail drops after the dispatch that read it.
            prev_tail = Some(tail_out);
            last_tail_frames = Some(tail_frames);
        }
        let tail_frames = last_tail_frames.expect("a plan has at least one window");
        sink.push(
            rt,
            &tail_frames,
            layout.tail.len(),
            "vae_decode tail_frames",
        );
        assert_eq!(
            sink.frames.len(),
            plan.output_frames,
            "the windows emit every frame"
        );
        sink.frames
    }
}

/// One window's `[channels, clip.len(), plane]` latents, sliced from
/// `[channels, latent_t, plane]`. Indices past the end repeat the last
/// latent, as the reference pads.
fn window_block(
    latent: &[f32],
    channels: usize,
    latent_t: usize,
    plane: usize,
    clip: &std::ops::Range<usize>,
) -> Vec<f32> {
    let window = clip.len();
    let mut block = vec![0f32; channels * window * plane];
    for ch in 0..channels {
        for (j, t) in clip.clone().enumerate() {
            let src = (ch * latent_t + t.min(latent_t - 1)) * plane;
            let dst = (ch * window + j) * plane;
            block[dst..dst + plane].copy_from_slice(&latent[src..src + plane]);
        }
    }
    block
}

/// The feeds of one `vae_decode` call: the window's latents, the cached
/// stitch inputs, and the previous window's tail (zeros and a ramp of ones
/// for the first window).
fn window_feeds<'f>(
    inputs: &[StageInput],
    latents: &'f Held,
    prev_tail: Option<&'f TensorHandle>,
    tail: &'f TailConsts,
    first: bool,
) -> Vec<Feed<'f>> {
    inputs
        .iter()
        .enumerate()
        .map(|(slot, input)| match input.kind {
            K::VideoLatents => latents.feed(),
            K::VaePrevTail => prev_tail.map_or_else(|| tail.zero_tail.feed(), Feed::Tensor),
            K::VaeTemporalRamp if first => tail.ramp_first.feed(),
            K::VaeTemporalRamp => tail.ramp_blend.feed(),
            _ => tail.stitch.iter().find(|(s, _)| *s == slot).map_or_else(
                || panic!("vae_decode input '{}' has no feed", input.name),
                |(_, held)| held.feed(),
            ),
        })
        .collect()
}

fn take_output(outputs: &mut Vec<(String, String, TensorHandle)>, r: &OutputRef) -> TensorHandle {
    let pos = outputs
        .iter()
        .position(|(stage, output, _)| *stage == r.stage && *output == r.output)
        .unwrap_or_else(|| panic!("step output {}.{} was not produced", r.stage, r.output));
    outputs.swap_remove(pos).2
}

impl AvDiffusionExecutor {
    /// Loads every stage the bundle declares on `rt`, which the boot has
    /// opened. Runs once, before the engine takes the executor.
    pub fn load(&mut self, rt: &mut dyn RuntimeBridge) {
        assert!(self.stages.is_empty(), "load() called twice");
        let dir = self.params.bundle_dir.clone();
        let ordinals = self.params.manifest.devices.ordinals.clone();
        let mut stages = Vec::with_capacity(self.params.manifest.stages.len());
        for s in &self.params.manifest.stages {
            if s.is_placeholder() {
                info!(stage = %s.name, "placeholder stage: not loaded");
                stages.push(None);
                continue;
            }
            let (compiled, model, weights) = load_stage_model(rt, &dir, s, ordinals.len());
            // A mesh MEF takes one collective signal buffer per device, after
            // its tensor inputs; allocate them once at boot on their own
            // devices and wire them for the stage's lifetime, so a dispatch
            // appends handles rather than buffers. Primary stages take none.
            let signals = if s.placement == StagePlacement::Mesh {
                // A mesh MEF's signal extent is the graph's, so a bridge that
                // cannot report it fails the boot instead of undersizing the
                // collectives with `Signals.NUM_BYTES`.
                let bytes = mesh_signal_bytes(rt, &compiled, &s.name, s.inputs.len())
                    .unwrap_or_else(|e| panic!("{e}"));
                info!(
                    stage = %s.name,
                    devices = ?ordinals,
                    signal_bytes = bytes,
                    "allocating mesh stage signal buffers",
                );
                ordinals
                    .iter()
                    .map(|&device| {
                        let name = per_device_spec_name(
                            "_diffusion_stage_signal",
                            device as usize,
                            ordinals.len(),
                        );
                        rt.alloc_signal_buffer_on(&name, bytes, device as usize)
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut map = rt.create_input_map(s.inputs.len() + signals.len());
            for (i, signal) in signals.iter().enumerate() {
                rt.wire_slot(&mut map, s.inputs.len() + i, signal);
            }
            stages.push(Some(AvStage {
                name: s.name.clone(),
                inputs: s.inputs.clone(),
                outputs: s.outputs.clone(),
                model,
                compiled,
                weights,
                map,
                host_keep: vec![None; s.inputs.len()],
                signals,
            }));
        }
        self.stages = stages;
        if let Some(stage) = self.stages[self.roles.video].as_ref() {
            self.tail = Some(Self::tail_consts(
                rt,
                &self.vae,
                &self.geo,
                &self.layout,
                stage,
            ));
        }
        info!(
            stages = self.stages.iter().flatten().count(),
            video_decode = self.tail.is_some(),
            "audio-video diffusion stages loaded",
        );
    }
}

impl Executor for AvDiffusionExecutor {
    fn execute(&mut self, rt: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        let mut sampled: SmallVec<[SmallVec<[SampledToken; 4]>; 32]> =
            SmallVec::with_capacity(batch.batch_size());
        let rows: Vec<(RequestId, bool, Vec<i64>, Arc<DiffusionJob>)> = batch
            .sequences
            .iter()
            .map(|seq| {
                let job = seq.diffusion.clone().unwrap_or_else(|| {
                    panic!(
                        "request {} reached the audio-video executor without a diffusion job; \
                         only submit_audio_video requests can be scheduled here",
                        seq.id.0,
                    )
                });
                (seq.id, seq.is_prefilling, seq.active_tokens.to_vec(), job)
            })
            .collect();

        let mut request_errors = Vec::new();
        for (id, is_prefilling, tokens, job_params) in rows {
            let job = if is_prefilling {
                // A config gap is the engine's; a plan miss is the client's,
                // since admission already checked everything but the decode.
                let plan = self
                    .validate_request(&job_params)
                    .map_err(|e| StreamError::ExecutionFailed(e.to_string()))
                    .and_then(|()| {
                        self.plan_keyframes(id, &tokens, &job_params)
                            .map_err(StreamError::InvalidRequest)
                    });
                match plan {
                    Ok(keyframes) => {
                        self.run_prefill(rt, &batch, id, &tokens, &job_params, keyframes)
                    }
                    Err(error) => {
                        info!(request = id.0, %error, "audio-video request refused at prefill");
                        request_errors.push((id, error));
                        sampled.push(SmallVec::new());
                        continue;
                    }
                }
            } else {
                let mut job = self
                    .jobs
                    .remove(&id)
                    .expect("decode row without an audio-video job in flight");
                self.run_step(rt, batch.batch_id, &mut job);
                job
            };
            let completed = job.step - 1;
            sampled.push(smallvec::smallvec![SampledToken::from_index(
                completed as usize
            )]);
            if job.step == job.num_denoise_steps {
                if let Err(error) = self.finish(rt, batch.batch_id, id, &job) {
                    request_errors.push((id, StreamError::ExecutionFailed(error)));
                }
            } else {
                self.jobs.insert(id, job);
            }
        }

        ExecutionResult {
            batch,
            sampled_tokens: sampled,
            request_errors,
            ..Default::default()
        }
    }

    fn shutdown(&mut self) {
        self.jobs.clear();
        self.tail = None;
        self.stages.clear();
    }

    fn facts(&self) -> ExecutorFacts {
        ExecutorFacts {
            keyframe_presentation: self.keyframe_presentation(),
            audio_video_outputs: Some(Arc::clone(&self.store)),
            ..ExecutorFacts::default()
        }
    }
}

/// Name a per-device tensor: the bare `base` at single-device and
/// `base_d{device}` for a multi-device set.
fn per_device_spec_name(base: &str, device: usize, n_devices: usize) -> String {
    if n_devices == 1 {
        base.to_owned()
    } else {
        format!("{base}_d{device}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wall(stage: &str, count: u32, total_seconds: f64, max_seconds: f64) -> StageWall {
        StageWall {
            stage: stage.to_owned(),
            count,
            total_seconds,
            max_seconds,
        }
    }

    /// Repeated dispatches of a stage fold into one entry (count, total,
    /// max), entries keep first-dispatch order, and `take` drains the ledger
    /// so the next request starts empty.
    #[test]
    fn stage_walls_fold_repeats_in_first_dispatch_order_and_drain() {
        let mut walls = StageWalls::default();
        walls.record("denoise_compute", 0.5);
        walls.record("denoise_predict", 0.25);
        walls.record("denoise_compute", 1.5);
        assert_eq!(
            walls.take(),
            [
                wall("denoise_compute", 2, 2.0, 1.5),
                wall("denoise_predict", 1, 0.25, 0.25),
            ]
        );
        assert!(walls.take().is_empty(), "take drains the ledger");

        walls.record("vae_decode", 1.0);
        walls.clear();
        walls.record("audio_vae_decode", 0.75);
        assert_eq!(walls.take(), [wall("audio_vae_decode", 1, 0.75, 0.75)]);
    }

    /// `seed == KEYFRAME_EPS_SEED` is a legal request seed, and the
    /// initial-state draw reads the request's seed: on one stream the
    /// keyframe's posterior noise would be the first values of the request's
    /// own initial latent.
    #[test]
    fn the_posterior_noise_stream_is_not_the_initial_state_stream() {
        let eps = keyframe_posterior_eps(1, 8, 8);
        assert_eq!(eps.len(), 64);
        for seed in [KEYFRAME_EPS_SEED, 0, 1, 41, 43, 1024] {
            assert_ne!(eps, seeded_normal_latents(seed, 64), "seed {seed}");
        }
        // Fixed seed, shared by every keyframe of a request.
        assert_eq!(eps, keyframe_posterior_eps(1, 8, 8));
    }

    #[test]
    fn frames_pack_hwc_and_truncate() {
        // Two frames of two pixels, `[3, 2, 2]` planar.
        let block = [
            0.0,
            1.0,
            0.0,
            0.5,
            0.5,
            2.0,
            -1.0,
            f32::NAN,
            1.0,
            1.0,
            0.25,
            0.75,
        ];
        let block = f32_bytes(&block);
        let mut out = Vec::new();
        push_rgb8(&mut out, &block, 2, 2, 10);
        assert_eq!(
            out,
            [
                vec![0u8, 127, 255, 255, 255, 255],
                vec![0u8, 0, 63, 127, 0, 191]
            ]
        );
        push_rgb8(&mut out, &block, 2, 2, 3);
        assert_eq!(out.len(), 3, "the limit trims");
    }

    /// The reference's `(x * 255).clamp(0, 255).to(uint8)` on f32 (a Rust
    /// `as` cast truncates toward zero, as torch's does), with NaN at 0.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the reference formula itself"
    )]
    fn unit_to_u8_reference(v: f32) -> u8 {
        if v.is_nan() {
            0
        } else {
            (v * 255.0).clamp(0.0, 255.0) as u8
        }
    }

    #[test]
    fn unit_to_u8_matches_the_reference_at_the_edges() {
        let mut values = vec![
            0.0,
            -0.0,
            1.0,
            0.5,
            -1.0,
            2.0,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(0xffff_ffff),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::MAX,
            f32::MIN,
            f32::EPSILON,
        ];
        // Every truncation boundary k / 255, with its neighbours a few ulps
        // either side.
        let centers = (0..=255u16).map(|k| f32::from(k) / 255.0);
        for center in centers {
            let (mut up, mut down) = (center, center);
            values.push(center);
            for _ in 0..4 {
                up = up.next_up();
                down = down.next_down();
                values.extend([up, down]);
            }
        }
        for v in values {
            assert_eq!(
                unit_to_u8(v),
                unit_to_u8_reference(v),
                "input {v:e} (bits {:#010x})",
                v.to_bits()
            );
        }
    }

    /// All 2^32 f32 bit patterns; release only (`cargo test --release --
    /// --ignored`), a debug build takes minutes.
    #[test]
    #[ignore = "exhaustive: run in release"]
    fn unit_to_u8_matches_the_reference_for_every_f32() {
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let span = (1u64 << 32).div_ceil(threads as u64);
        let mismatches: u64 = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads as u64)
                .map(|t| {
                    scope.spawn(move || {
                        let (lo, hi) = (t * span, ((t + 1) * span).min(1 << 32));
                        (lo..hi)
                            .filter(|&bits| {
                                let v = f32::from_bits(u32::try_from(bits).expect("u32 range"));
                                unit_to_u8(v) != unit_to_u8_reference(v)
                            })
                            .count() as u64
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().expect("worker")).sum()
        });
        assert_eq!(mismatches, 0, "bit patterns where the conversions differ");
    }

    #[test]
    fn frames_convert_across_bands_like_the_reference() {
        // A frame spanning two bands and a partial block, three frames with
        // the limit taking two.
        let pixels = RGB8_BAND + 77;
        let count = 3;
        let mut state = 0x9e37_79b9_u32;
        let specials = [
            f32::NAN,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.5 / 255.0,
        ];
        let values: Vec<f32> = (0..3 * count * pixels)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if i % 101 == 0 {
                    specials[i % specials.len()]
                } else {
                    f32::from(u16::try_from(state >> 16).expect("16 bits")) / 60_000.0 - 0.05
                }
            })
            .collect();
        let mut out = vec![vec![7u8; 3]];
        push_rgb8(&mut out, &f32_bytes(&values), count, pixels, 3);
        assert_eq!(out.len(), 3, "the limit trims");
        for (frame, rgb) in out[1..].iter().enumerate() {
            for px in 0..pixels {
                for channel in 0..3 {
                    let v = values[(channel * count + frame) * pixels + px];
                    assert_eq!(rgb[px * 3 + channel], unit_to_u8_reference(v));
                }
            }
        }
    }

    #[test]
    #[allow(clippy::float_cmp)] // Moves, no arithmetic.
    fn pcm_interleaves_channel_major_planes() {
        assert_eq!(
            interleave(&[1.0, 2.0, 3.0, -1.0, -2.0, -3.0], 2),
            [1.0, -1.0, 2.0, -2.0, 3.0, -3.0]
        );
    }
}
