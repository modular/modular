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
//! Image-generation (diffusion) types: the served bundle's manifest, the
//! engine-level parameters distilled from it, the per-request job, and the
//! store finished images cross the executor→service boundary through.
//!
//! Diffusion rides the token spine as parallel types rather than a
//! generalized one: a denoise step is one decode iteration, `num_denoise_steps` is
//! the `max_new_tokens` analogue, and the streamed token per step is the
//! completed step index. Where the spine's units do not map (KV pages), the
//! type goes parallel instead — see `engine_kv`'s `KvlessCache`.

use std::{
    collections::{BTreeMap, VecDeque},
    path::{Path, PathBuf},
    sync::Mutex,
};

use serde::{Deserialize, Serialize};

use crate::{
    config::Config,
    diffusion_schedule::{is_valid_rectified_flow_grid, shifted_rectified_flow_sigmas},
    request::RequestId,
};

/// Bounds the work and allocation of schedule validation before any grid is built.
pub const MAX_DIFFUSION_STEPS: u32 = 1_000;

/// The manifest file that selects a schema v1/v2 diffusion bundle directory.
pub const BUNDLE_MANIFEST_NAME: &str = "bundle.json";

/// One graph input a stage's MEF declares, as recorded by the export tool.
///
/// `kind` is how the executor decides what to wire into the slot; `name`,
/// `dtype`, and `shape` must match the MEF's own input spec.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageInput {
    /// MEF input name.
    pub name: String,
    pub kind: StageInputKind,
    /// Dtype name as the export tool spells it (e.g. `"float32"`,
    /// `"bfloat16"`, `"int64"`). A string, not [`crate::Dtype`]: the manifest
    /// is the tool's wire format and the executor owns the mapping.
    pub dtype: String,
    pub shape: Vec<i64>,
    /// The input is a host-resident graph input (wired via a borrowed CPU
    /// pointer, never uploaded) — the VAE's shape carriers. Defaults off.
    #[serde(default)]
    pub host: bool,
    /// The stage output a `prev_output` input chains from. Schema v2 only,
    /// where a step stage can consume more than one earlier output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<OutputRef>,
}

/// A declared output of a named stage (MAX names them `output0`, `output1`,
/// ...).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputRef {
    pub stage: String,
    pub output: String,
}

/// The stream carried by one declared stage output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioVideoStream {
    Video,
    Audio,
}

/// What the executor feeds a stage input. The set is closed over the
/// FLUX.2-Klein stage graph; a new conditioning input is a new variant, so
/// an old engine refuses a newer bundle at parse time instead of wiring a
/// slot it does not understand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageInputKind {
    /// Prompt token ids, padded to `geometry.max_prompt_tokens`.
    TokenIds,
    /// Host-built attention mask over the padded prompt.
    AttentionMask,
    /// The latent image state (ping-pong pair across denoise steps).
    Latents,
    /// The text encoder's output embeddings.
    TextEmbeds,
    /// Current denoise timestep scalar.
    Timestep,
    /// Current denoise step size scalar.
    Dt,
    /// Distilled-guidance scalar.
    Guidance,
    /// The previous stage's output tensor, chained on-device.
    PrevOutput,
    /// A constant captured at export time.
    Const,
    // Schema v2 (audio-video) kinds. Stream kinds carry the flowing state
    // of one latent stream; the rest are per-step or per-request host-built
    // tensors the step and decode graphs declare.
    VideoLatents,
    AudioLatents,
    /// The `DiT`'s image rows: keyframe condition rows, then the video
    /// stream's state rows. Without keyframes it is the state alone.
    VideoImgRows,
    VideoTimestep,
    AudioTimestep,
    VideoSigmaRatio,
    AudioSigmaRatio,
    TimestepTable,
    TimestepIndex,
    AdalnIndex,
    RowSource,
    RopeCos,
    RopeSin,
    CuSeqlens,
    MaxSeqLen,
    VideoTargetRows,
    AudioRowIndex,
    VaeRopeCos,
    VaeRopeSin,
    // The per-window `vae_decode` stitch inputs, built once per resolution:
    // each tile's latent rows/cols, the canvas gathers and blend ramps of
    // the spatial stitch, and the temporal crossfade with the previous
    // window's held `tail` output.
    VaeTileRows,
    VaeTileCols,
    VaeRowC,
    VaeRowU,
    VaeColC,
    VaeColL,
    VaeWy,
    VaeWx,
    VaePrevTail,
    VaeTemporalRamp,
    // The text encoder's request-time inputs beyond tokens and the mask
    // (prefill only): host MRoPE positions, and the vision tower's rows and
    // their token positions.
    MropePositionIds,
    ImageEmbeds,
    ImageTokenIndex,
    DeepstackEmbeds,
    // The image encoder's (`h3_vision_encoder`) request-time inputs, prefill
    // only: the Qwen image processor's packed patches and position tables,
    // one kind per graph input so the enum stays closed. They are named
    // after the H3 graph rather than reusing the LLM `vision_plan` group
    // kinds, which live in the pipeline artifact, not the bundle.
    PixelValues,
    VisionPosWeights,
    VisionPosIndices,
    VisionRotPosIds,
    VisionMaxGridSize,
    ImageGridThw,
    VisionCuSeqlens,
    VisionMaxSeqlen,
    // The keyframe encoder's (`h3_keyframe_vae_encoder`) request-time inputs,
    // prefill only: the uint8 canvas and the posterior noise the reference
    // samples with. The stitch tables and the checkpoint's latent statistics
    // are baked into the graph, so no other kind reaches the host.
    KeyframeImage,
    KeyframeEps,
}

impl StageInputKind {
    /// Kinds schema v2 replaces with per-stream kinds and `shift_streams`.
    #[must_use]
    pub fn is_v1_only(self) -> bool {
        matches!(self, Self::Latents | Self::Timestep | Self::Dt)
    }

    /// The image encoder's kinds: a schema v2 stage that declares any of
    /// them is the vision prefill, dispatched before the text encoder and
    /// only for a request with images.
    #[must_use]
    pub fn is_vision_prefill(self) -> bool {
        matches!(
            self,
            Self::PixelValues
                | Self::VisionPosWeights
                | Self::VisionPosIndices
                | Self::VisionRotPosIds
                | Self::VisionMaxGridSize
                | Self::ImageGridThw
                | Self::VisionCuSeqlens
                | Self::VisionMaxSeqlen
        )
    }

    /// The keyframe encoder's kinds: a schema v2 stage that declares any of
    /// them is the keyframe prefill, dispatched once per keyframe after the
    /// text encoder. Its output rows are read back to the host, so no stage
    /// names it as a source.
    #[must_use]
    pub fn is_keyframe_prefill(self) -> bool {
        matches!(self, Self::KeyframeImage | Self::KeyframeEps)
    }

    #[must_use]
    pub fn is_v2_only(self) -> bool {
        !self.is_v1_only()
            && !matches!(
                self,
                Self::TokenIds
                    | Self::AttentionMask
                    | Self::TextEmbeds
                    | Self::Guidance
                    | Self::PrevOutput
                    | Self::Const
            )
    }
}

/// One stage of the bundle: a MEF plus its weights and I/O declaration.
///
/// FLUX.2-Klein is denoise-compute plus a compiled Euler graph rather than
/// one fused denoiser, so the manifest declares N stages (`text_encoder`,
/// `denoise_compute`, `denoise_predict`, `vae_decode`), not exactly three.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageManifest {
    pub name: String,
    /// Which of the bundle's devices this stage's graph runs on: the primary
    /// device, or the whole mesh across every registered ordinal.
    pub placement: StagePlacement,
    /// MEF path relative to the bundle directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mef: Option<String>,
    /// SHA-256 of the MEF file, hex. Binds the manifest to the exact export:
    /// [`DiffusionParams::load`] refuses a bundle whose MEF bytes do not
    /// hash to this, extending the `<mef>.input-spec.json` sidecar contract
    /// from one MEF to a stage list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mef_sha256: Option<String>,
    /// Per-stage safetensors path relative to the bundle directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<String>,
    /// The weight names this stage's MEF looks up in a registry, in the
    /// graph's declaration order, recorded by the exporter from the graph it
    /// compiled.
    ///
    /// These are the names the MEF will ask for, which is the part a bundle
    /// cannot otherwise state: the loader binds its weights file's entries
    /// (the exporter writes them from the same declaration), and every name
    /// here must be among them, so a bundle whose graph and file disagree
    /// fails at load rather than at init with `unable to look up weight by
    /// name`. It is not a list of what to bind: a graph also asks for weights
    /// its declaration cannot spell, because a constant inside a subgraph is a
    /// placeholder whose name the compiler prefixes at the call site (the `DiT`
    /// graph: 44 external constants, 11 distinct placeholders, 534 weights in
    /// the file, 31 names declared outright).
    ///
    /// The field exists because the loader used to infer the names, and got
    /// them wrong: it expanded every name to a per-device `._shard.<i>` alias
    /// the graph never declares, so SP-2 died at init (2026-11-12:
    /// `unable to look up weight by name: transformer.final_layer.norm.weight`)
    /// with 534 aliases bound and none of them asked for.
    ///
    /// Absent on bundles exported before the field existed; those bind their
    /// weights file's names and trust that the file is right.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub external_weights: Vec<String>,
    pub inputs: Vec<StageInput>,
    /// MEF output names, in declaration order.
    pub outputs: Vec<String>,
    /// Schema v2 output identities; a stage may consume and produce both streams.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub output_streams: BTreeMap<String, AudioVideoStream>,
}

impl StageManifest {
    /// A schema v2 stage whose graph does not exist yet: it declares its
    /// signature but carries no MEF, hash, or weights.
    #[must_use]
    pub fn is_placeholder(&self) -> bool {
        self.mef.is_none() && self.mef_sha256.is_none() && self.weights.is_none()
    }

    /// `(mef, mef_sha256, weights)` when all three are present, `None` for a
    /// placeholder.
    ///
    /// # Errors
    /// The stage declares some but not all of the three.
    pub fn artifact(&self) -> Result<Option<(&str, &str, &str)>, String> {
        match (&self.mef, &self.mef_sha256, &self.weights) {
            (Some(mef), Some(sha), Some(weights)) => Ok(Some((mef, sha, weights))),
            (None, None, None) => Ok(None),
            _ => Err(format!(
                "stage '{}' declares a partial artifact: mef, mef_sha256 and \
                 weights are all present or all absent",
                self.name,
            )),
        }
    }
}

/// Image/latent geometry the bundle was exported at. MEF shapes are
/// compile-fixed, so a served bundle is one resolution; requests must match
/// it exactly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleGeometry {
    pub width: u32,
    pub height: u32,
    /// Rows per forward. v1 bundles are batch-1.
    pub batch_size: u32,
    /// Prompt capacity; v1 prompts are padded to this, v2 prompt axes are dynamic.
    /// Longer prompts are rejected. H3 caps this at 4096 to bound the encoder's
    /// quadratic attention bias (4 GiB at 32768 tokens) and the `DiT` sequence.
    pub max_prompt_tokens: u32,
    /// Latent tensor shape, as compiled (the executor sizes its persistent
    /// ping-pong buffers from this). Schema v1 only; v2 declares streams.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_shape: Option<Vec<i64>>,
    /// Token id used to pad prompts to `max_prompt_tokens`.
    pub pad_token_id: i64,
    /// Text-encoder vocabulary size; prompt token ids are validated below it.
    pub vocab_size: u32,
    /// Schema v2: the duration bounds and the two latent streams.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_video: Option<AudioVideoGeometry>,
}

/// Geometry of an audio-video bundle. The streams are fields, not a list,
/// so their names need no uniqueness check.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioVideoGeometry {
    pub min_duration_s: f64,
    pub max_duration_s: f64,
    pub video: LatentStream,
    pub audio: LatentStream,
}

impl AudioVideoGeometry {
    /// Whether a requested duration lies inside the bundle's inclusive
    /// bounds.
    #[must_use]
    pub fn admits_duration(&self, s: f64) -> bool {
        s.is_finite() && self.min_duration_s <= s && s <= self.max_duration_s
    }
}

/// One latent stream. `-1` marks the request-dependent axis: the time axis
/// of `latent_shape` and the row count of `state_shape`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LatentStream {
    pub dtype: String,
    /// Seed and decoder layout.
    pub latent_shape: Vec<i64>,
    /// Row layout the step stages read and write.
    pub state_shape: Vec<i64>,
    /// The step output that becomes this stream's next state.
    pub next_state: OutputRef,
}

/// Denoise-schedule parameters: step-count bounds plus the sigma-schedule
/// mode flags. The sigma schedule itself (linear sigmas with the
/// empirical-mu exponential time shift) is computed host-side at initialize;
/// the published mu-fit constants live in that code, not here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleSchedule {
    /// Steps used when the request does not choose.
    pub default_steps: u32,
    pub min_steps: u32,
    pub max_steps: u32,
    /// Distilled-guidance scalar used when the request does not choose.
    pub default_guidance: f32,
    /// Compute mu from the empirical fit (image sequence length and step
    /// count) rather than the linear base/max-shift interpolation.
    #[serde(default = "default_true")]
    pub use_empirical_mu: bool,
    /// Stretch shifted sigmas so the last value equals this instead of
    /// `1/num_denoise_steps`; `None` leaves them unstretched. `f64` end to end: the
    /// exporting scheduler computes in f64, and an f32 hop here would put
    /// the terminal stretch 1 ULP off the goldens.
    #[serde(default)]
    pub shift_terminal: Option<f64>,
    /// Per-stream shifted rectified-flow sigmas (MiniMax-H3: video and audio
    /// stepped by one loop, each on its own grid) in place of the FLUX.2
    /// mu-shifted schedule. Absent for FLUX.2 bundles; when present,
    /// `use_empirical_mu` must be false and `shift_terminal` absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift_streams: Option<Vec<ShiftStream>>,
}

/// One latent stream of a multi-stream rectified-flow schedule.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShiftStream {
    /// Stream name, e.g. `"video"` or `"audio"`.
    pub name: String,
    /// `sigma' = shift * s / (1 + (shift - 1) * s)`. `f64` on the wire: the
    /// reference takes `shift - 1` in f64 before rounding to f32.
    pub shift: f64,
}

fn default_true() -> bool {
    true
}

/// True when `rel` can only resolve inside the directory it is joined to:
/// every component is a plain name (no root, no drive, no `.`/`..`), and the
/// path is non-empty.
pub(crate) fn is_clean_relative_path(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.contains('\\')
        && Path::new(rel)
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
}

/// Weight/activation encoding the bundle's stages were exported at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleEncoding {
    Bf16,
    Int8W8a8,
}

/// Device API the bundle's MEFs were compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleDeviceApi {
    Cuda,
    Hip,
    Metal,
}

impl BundleDeviceApi {
    /// The API spelling MAX reports for the accelerator.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Hip => "hip",
            Self::Metal => "metal",
        }
    }

    fn supports_platform(self, macos: bool) -> bool {
        match self {
            Self::Metal => macos,
            Self::Cuda | Self::Hip => !macos,
        }
    }

    /// The platform's default API, used by fixtures. Linux can serve CUDA
    /// and HIP; the boot path queries MAX to confirm each device's actual API.
    #[must_use]
    pub fn host() -> Self {
        if cfg!(target_os = "macos") {
            Self::Metal
        } else {
            Self::Cuda
        }
    }
}

/// The device a bundle was exported against. MEF device bindings are
/// compile-fixed, so the serving engine must register exactly these
/// ordinals, in this order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleDevices {
    pub api: BundleDeviceApi,
    /// Every ordinal the bundle's MEFs were compiled for. Element 0 is the
    /// primary device (host-side buffer default); non-empty, no repeats.
    pub ordinals: Vec<u32>,
}

/// Where a stage's graph runs within the bundle's device set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StagePlacement {
    /// `devices.ordinals[0]`, the single-device export.
    Primary,
    /// Every registered ordinal: one multi-device MEF the runtime shards
    /// across the mesh (`devices.ordinals.len() >= 2`).
    Mesh,
}

/// The `bundle.json` a diffusion bundle directory carries: everything the
/// engine needs to load, validate, and drive the export without re-deriving
/// it from the MEFs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleManifest {
    /// Manifest schema revision: [`BUNDLE_SCHEMA_V1`] or
    /// [`BUNDLE_SCHEMA_V2`].
    pub schema_version: u32,
    /// Model identity, e.g. `"flux2-klein"`. Informational.
    pub model_id: String,
    pub stages: Vec<StageManifest>,
    pub geometry: BundleGeometry,
    pub schedule: BundleSchedule,
    /// Schema v2: which final-stage outputs form the result, and how.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<AvOutput>,
    /// Schema v2: the model constants the host-side input plans read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_plan: Option<HostPlan>,
    /// Schema v2, image-conditioned bundles only: how the prompt presents
    /// each image. Absent means the bundle takes no images.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_presentation: Option<ImagePresentation>,
    /// Schema v2, with `image_presentation` and only with it: how the
    /// executor prepares each image for the vision stage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_preprocess: Option<ImagePreprocess>,
    pub encoding: BundleEncoding,
    pub devices: BundleDevices,
}

/// Single-latent text-to-image bundles.
pub const BUNDLE_SCHEMA_V1: u32 = 1;
/// Audio-video bundles: two latent streams, per-stream schedules,
/// placeholder stages, and a muxed output.
pub const BUNDLE_SCHEMA_V2: u32 = 2;

/// The result contract of an audio-video bundle. Audio channel count is
/// `audio.latent_shape[0]`; width and height come from the geometry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AvOutput {
    pub video: VideoOut,
    pub audio: AudioOut,
    pub container: ContainerFormat,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoOut {
    pub source: OutputRef,
    pub format: VideoFrameFormat,
    pub fps: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioOut {
    pub source: OutputRef,
    pub format: AudioSampleFormat,
    pub sample_rate: u32,
    pub samples_per_latent: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContainerFormat {
    /// H.264 yuv420p video plus AAC audio, `video/mp4`.
    Mp4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoFrameFormat {
    /// f32 `[B, 3, F, H, W]` RGB in `[0, 1]`, final pixels.
    F32UnitBcthw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioSampleFormat {
    /// f32 `[channels, samples]` in [-1, 1], channel 0 left.
    F32Planar,
}

/// Model constants of an audio-video bundle's host-side input plans. The
/// exporter writes them from the component configs, so the engine parses no
/// model config of its own.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostPlan {
    /// `DiT` 3D `RoPE` base: `inv_freq = theta^-(2k / 2n)`.
    pub dit_rope_theta: f32,
    /// Keyframe condition rows' noise-augmentation weight, `SGLang`'s
    /// `imgvid_cond_noise_aug_for_inference` (0.999 for H3). It has two uses
    /// and both read this field: the host-side blend `aug*clean +
    /// (1-aug)*noise` that seeds the condition rows, and the timestep floor
    /// `max(t_video, aug)` those rows take in the denoise step.
    ///
    /// Checked at the wire's precision before it is narrowed: see
    /// `deserialize_cond_noise_aug`.
    #[serde(deserialize_with = "deserialize_cond_noise_aug")]
    pub imgvid_cond_noise_aug: f32,
    pub vae: VaeHostPlan,
}

/// Parses the conditioning noise weight as an `f64`, checks it against the
/// bounds the exporter's Python applies, and only then narrows to `f32`.
///
/// The narrowing is what makes the check necessary: `1.00000001` rounds to
/// exactly `1.0` in `f32`, so a bundle the Python side refuses for `aug > 1`
/// would arrive here as a legal `1.0` and quietly seed different condition
/// rows. Check `(0, 1]` again after narrowing to reject underflow to zero.
#[allow(
    clippy::cast_possible_truncation,
    reason = "checked against the f32-legal bounds just above"
)]
fn deserialize_cond_noise_aug<'de, D>(deserializer: D) -> Result<f32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error as _;
    let aug = f64::deserialize(deserializer)?;
    if !(aug.is_finite() && aug > 0.0 && aug <= 1.0) {
        return Err(D::Error::custom(format!(
            "host_plan.imgvid_cond_noise_aug ({aug}) must be finite with 0 < aug <= 1",
        )));
    }
    let narrowed = aug as f32;
    if !(narrowed.is_finite() && narrowed > 0.0 && narrowed <= 1.0) {
        return Err(D::Error::custom(
            "host_plan.imgvid_cond_noise_aug must remain in (0, 1] after narrowing to f32",
        ));
    }
    Ok(narrowed)
}

/// Windowing, tiling and rotary constants around the per-window
/// `vae_decode` graph.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VaeHostPlan {
    /// Pixel frames per decode clip.
    pub clip_frames: u32,
    /// Latent tokens dropped at the start of the windowed sequence.
    pub token_drop: u32,
    /// Pixel frames per latent token.
    pub temporal_stride: u32,
    /// Pixels per latent cell on each spatial axis.
    pub spatial_stride: u32,
    pub tile_px: u32,
    pub tile_overlap_min_px: u32,
    /// Rotated head dims; the cos/sin tables are this wide.
    pub rope_dim: u32,
    pub rope_theta: f32,
    /// Tokens after the latent voxels in each window (registers, then cls).
    pub suffix_tokens: u32,
}

/// The token ids an image-conditioned prompt presents each image with.
/// Image `k` (1-based) is `labels[k - 1]`, then `block_start_id`,
/// `pads_per_image` copies of `pad_id`, then `block_end_id`. The exporter
/// reads the ids from the checkpoint tokenizer, so the engine needs none.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImagePresentation {
    pub block_start_id: i64,
    pub pad_id: i64,
    pub block_end_id: i64,
    /// One label per image ordinal the bundle accepts.
    pub labels: Vec<Vec<i64>>,
    /// Fixed per bundle: every image is prepared onto the bundle's canvas.
    pub pads_per_image: u32,
}

impl ImagePresentation {
    /// The prompt rows the first `images` images take, or `None` when the
    /// bundle labels fewer images.
    #[must_use]
    pub fn rows(&self, images: usize) -> Option<usize> {
        let pads = self.pads_per_image as usize;
        Some(
            self.labels
                .get(..images)?
                .iter()
                .map(|label| label.len() + pads + 2)
                .sum(),
        )
    }

    /// The token ids the text encoder reads for `prompt` conditioned on
    /// `images` images: each image in order (ordinal 1 first) as its label
    /// and block, then `prompt` unchanged. `None` when the bundle labels
    /// fewer images.
    #[must_use]
    pub fn build_prompt(&self, prompt: &[i64], images: usize) -> Option<Vec<i64>> {
        let mut ids = Vec::with_capacity(prompt.len() + self.rows(images)?);
        for label in &self.labels[..images] {
            ids.extend_from_slice(label);
            ids.push(self.block_start_id);
            ids.extend(std::iter::repeat_n(
                self.pad_id,
                self.pads_per_image as usize,
            ));
            ids.push(self.block_end_id);
        }
        ids.extend_from_slice(prompt);
        Some(ids)
    }
}

/// The pixel preprocessing an image-conditioned bundle's vision stage was
/// exported for. The exporter copies the numbers from the checkpoint's image
/// processor and vision configs; `profile` names the preprocessor the
/// executor runs them through, which fixes everything else about the pixel
/// path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImagePreprocess {
    pub profile: String,
    pub patch_size: u32,
    pub merge_size: u32,
    pub temporal_patch_size: u32,
    /// The processor's pixel budget, `[min_pixels, max_pixels]`.
    pub min_pixels: u64,
    pub max_pixels: u64,
    /// The vision tower's learned position table size.
    pub num_position_embeddings: u32,
    /// RGB order.
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub rescale_factor: f32,
}

fn validate_image_preprocess(
    p: &ImagePreprocess,
    presentation: &ImagePresentation,
    g: &BundleGeometry,
) -> Result<(), String> {
    if p.profile.is_empty() {
        return Err("image_preprocess.profile must not be empty".to_string());
    }
    for (field, value) in [
        ("patch_size", p.patch_size),
        ("merge_size", p.merge_size),
        ("temporal_patch_size", p.temporal_patch_size),
        ("num_position_embeddings", p.num_position_embeddings),
    ] {
        if value == 0 {
            return Err(format!("image_preprocess.{field} must be > 0"));
        }
    }
    if p.min_pixels == 0 || p.min_pixels > p.max_pixels {
        return Err(format!(
            "image_preprocess min_pixels {} and max_pixels {} must satisfy \
             0 < min_pixels <= max_pixels",
            p.min_pixels, p.max_pixels,
        ));
    }
    if !p.image_mean.iter().all(|v| v.is_finite()) {
        return Err(format!(
            "image_preprocess.image_mean {:?} must be finite",
            p.image_mean
        ));
    }
    if !p.image_std.iter().all(|v| v.is_finite() && *v != 0.0) {
        return Err(format!(
            "image_preprocess.image_std {:?} must be finite and non-zero",
            p.image_std
        ));
    }
    if !(p.rescale_factor.is_finite() && p.rescale_factor > 0.0) {
        return Err(format!(
            "image_preprocess.rescale_factor {} must be finite and > 0",
            p.rescale_factor
        ));
    }
    // Every image is prepared onto the canvas, so one merged patch grid over
    // it is each image's block.
    let cell = p.patch_size.saturating_mul(p.merge_size);
    if !g.width.is_multiple_of(cell) || !g.height.is_multiple_of(cell) {
        return Err(format!(
            "canvas {}x{} is not a multiple of image_preprocess's merged patch \
             (patch_size {} * merge_size {})",
            g.width, g.height, p.patch_size, p.merge_size,
        ));
    }
    let tokens = (g.width / cell) * (g.height / cell);
    if tokens != presentation.pads_per_image {
        return Err(format!(
            "image_presentation.pads_per_image {} is not the {tokens} merged patches \
             image_preprocess cuts the {}x{} canvas into",
            presentation.pads_per_image, g.width, g.height,
        ));
    }
    Ok(())
}

/// Checks the presentation's ids against the vocabulary and that a prompt
/// with every image still fits the prompt cap.
fn validate_image_presentation(p: &ImagePresentation, g: &BundleGeometry) -> Result<(), String> {
    let vocab = i64::from(g.vocab_size);
    let token = |id: i64| (0..vocab).contains(&id);
    let markers = [p.block_start_id, p.pad_id, p.block_end_id];
    if !markers.iter().all(|&id| token(id)) {
        return Err(format!(
            "image_presentation block_start_id, pad_id and block_end_id {markers:?} must be \
             token ids below vocab_size ({vocab})",
        ));
    }
    if markers[0] == markers[1] || markers[0] == markers[2] || markers[1] == markers[2] {
        return Err(format!(
            "image_presentation block_start_id, pad_id and block_end_id {markers:?} must be distinct",
        ));
    }
    if p.pads_per_image == 0 {
        return Err("image_presentation.pads_per_image must be > 0".to_string());
    }
    if p.labels.is_empty()
        || p.labels
            .iter()
            .any(|label| label.is_empty() || !label.iter().all(|&id| token(id)))
    {
        return Err(format!(
            "image_presentation.labels must be a non-empty list of non-empty token id lists \
             below vocab_size ({vocab})",
        ));
    }
    // A marker inside a label would make the built prompt's blocks ambiguous
    // to the executor, which finds them by these ids.
    if let Some((index, id)) = p.labels.iter().enumerate().find_map(|(index, label)| {
        label
            .iter()
            .find(|id| markers.contains(id))
            .map(|&id| (index, id))
    }) {
        return Err(format!(
            "image_presentation.labels[{index}] holds {id}, one of block_start_id, pad_id and \
             block_end_id {markers:?}; labels must not contain them",
        ));
    }
    let rows = p.rows(p.labels.len()).unwrap_or(usize::MAX);
    if rows >= g.max_prompt_tokens as usize {
        return Err(format!(
            "image_presentation needs {rows} prompt rows for {} images, leaving no room under \
             max_prompt_tokens ({})",
            p.labels.len(),
            g.max_prompt_tokens,
        ));
    }
    Ok(())
}

/// Checks the host plan's own invariants and its fit with the geometry.
fn validate_host_plan(p: &HostPlan, g: &BundleGeometry) -> Result<(), String> {
    let v = &p.vae;
    if !(p.imgvid_cond_noise_aug.is_finite()
        && p.imgvid_cond_noise_aug > 0.0
        && p.imgvid_cond_noise_aug <= 1.0)
    {
        return Err(format!(
            "host_plan.imgvid_cond_noise_aug ({}) must be finite with 0 < aug <= 1",
            p.imgvid_cond_noise_aug,
        ));
    }
    let positive = |x: f32| x.is_finite() && x > 0.0;
    if !positive(p.dit_rope_theta) || !positive(v.rope_theta) {
        return Err(format!(
            "host_plan rope thetas ({}, {}) must be finite and > 0",
            p.dit_rope_theta, v.rope_theta,
        ));
    }
    if v.clip_frames == 0 || v.temporal_stride == 0 || v.spatial_stride == 0 {
        return Err(
            "host_plan.vae clip_frames, temporal_stride and spatial_stride must be > 0".to_string(),
        );
    }
    let tokens_per_clip = v.clip_frames.div_ceil(v.temporal_stride);
    if v.token_drop >= tokens_per_clip {
        return Err(format!(
            "host_plan.vae.token_drop ({}) must be below ceil(clip_frames / temporal_stride) ({tokens_per_clip})",
            v.token_drop,
        ));
    }
    // H3-only bring-up guard: its exported VAE appends four registers and cls.
    if v.suffix_tokens != 5 {
        return Err("host_plan.vae.suffix_tokens must be 5 (four registers and cls)".to_string());
    }
    if v.tile_px == 0
        || v.tile_overlap_min_px >= v.tile_px
        || !v.tile_px.is_multiple_of(v.spatial_stride)
        || !v.tile_overlap_min_px.is_multiple_of(v.spatial_stride)
    {
        return Err(format!(
            "host_plan.vae tile_px ({}) and tile_overlap_min_px ({}) must be \
             multiples of spatial_stride ({}) with overlap < tile",
            v.tile_px, v.tile_overlap_min_px, v.spatial_stride,
        ));
    }
    if v.rope_dim == 0 || !v.rope_dim.is_multiple_of(6) {
        return Err(format!(
            "host_plan.vae.rope_dim ({}) must be a positive multiple of 6 (3 axes, \
             rotate-half)",
            v.rope_dim,
        ));
    }
    if !g.width.is_multiple_of(v.spatial_stride) || !g.height.is_multiple_of(v.spatial_stride) {
        return Err(format!(
            "geometry {}x{} is not a multiple of host_plan.vae.spatial_stride ({})",
            g.width, g.height, v.spatial_stride,
        ));
    }
    Ok(())
}

/// Engine-level diffusion parameters: the parsed, hash-verified manifest
/// plus the bundle directory its relative paths resolve against.
///
/// Carried on [`Config::diffusion`](crate::config::Config): `Some` switches
/// the engine into diffusion mode, `None` is a token engine, byte-identical
/// to before image-generation support.
#[derive(Clone, Debug, PartialEq)]
pub struct DiffusionParams {
    pub bundle_dir: PathBuf,
    pub manifest: BundleManifest,
}

impl DiffusionParams {
    /// Parse `bundle.json` in `bundle_dir` and bind it to the bundle's MEF
    /// bytes: every stage's file must hash to its declared `mef_sha256`, so a
    /// manifest left over from a different export can never describe the MEFs
    /// beside it.
    ///
    /// # Errors
    /// A human-readable message naming the first missing file, parse failure,
    /// or hash mismatch.
    pub fn load(bundle_dir: &Path) -> Result<Self, String> {
        let manifest_path = bundle_dir.join(BUNDLE_MANIFEST_NAME);
        let raw = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("cannot read {}: {e}", manifest_path.display()))?;
        let manifest: BundleManifest = serde_json::from_str(&raw)
            .map_err(|e| format!("cannot parse {}: {e}", manifest_path.display()))?;
        for stage in &manifest.stages {
            let Some((mef, mef_sha256, weights)) = stage.artifact()? else {
                continue;
            };
            // Every artifact reference must stay inside the bundle directory:
            // `Path::join` honors absolute paths and `..`, so an unchecked
            // manifest could name (and hash-bind) arbitrary host files.
            for (what, rel) in [("mef", mef), ("weights", weights)] {
                if !is_clean_relative_path(rel) {
                    return Err(format!(
                        "stage '{}' {what} path {rel:?} must be a relative path \
                         inside the bundle (no leading separator, no '..')",
                        stage.name,
                    ));
                }
            }
            for input in &stage.inputs {
                if input.kind == StageInputKind::Const && !is_clean_relative_path(&input.name) {
                    return Err(format!(
                        "stage '{}' const input name {:?} must name a file \
                         inside the bundle's const directory",
                        stage.name, input.name,
                    ));
                }
            }
            let mef_path = bundle_dir.join(mef);
            let mef_str = mef_path
                .to_str()
                .ok_or_else(|| format!("non-UTF-8 MEF path {}", mef_path.display()))?;
            let actual = crate::mef_hash::mef_sha256(mef_str)?;
            if actual != mef_sha256 {
                return Err(format!(
                    "stage '{}' MEF {mef} hashes to {actual} but the manifest binds \
                     {mef_sha256}; the manifest describes a different export — \
                     regenerate the bundle",
                    stage.name,
                ));
            }
        }
        Ok(Self {
            bundle_dir: bundle_dir.to_path_buf(),
            manifest,
        })
    }

    /// Validate the manifest's own invariants and its fit with the engine
    /// config. Runs at `Engine::initialize`, so embedders that bypass the CLI
    /// boot fork hit the same wall the CLI does.
    ///
    /// # Errors
    /// A human-readable message describing the first violated invariant.
    // One linear pass over independent invariants; splitting it would only
    // scatter the list this function IS.
    #[allow(clippy::too_many_lines)]
    pub fn validate(&self, config: &Config) -> Result<(), String> {
        let m = &self.manifest;
        let v2 = match m.schema_version {
            BUNDLE_SCHEMA_V1 => false,
            BUNDLE_SCHEMA_V2 => true,
            other => {
                return Err(format!(
                    "bundle schema_version {other} is not a served version \
                     ({BUNDLE_SCHEMA_V1} or {BUNDLE_SCHEMA_V2}); regenerate the \
                     bundle with the matching gen_mef_diffusion",
                ));
            }
        };
        if m.stages.is_empty() {
            return Err("bundle declares no stages".to_string());
        }
        // Devices first: every stage's placement is checked against them, and
        // the MEF bindings cannot be satisfied by any other registration list.
        if m.devices.ordinals.is_empty() {
            return Err("bundle devices.ordinals is empty; the bundle names no device".to_string());
        }
        for (i, ordinal) in m.devices.ordinals.iter().enumerate() {
            if m.devices.ordinals[..i].contains(ordinal) {
                return Err(format!(
                    "bundle devices.ordinals {ordinals:?} repeats ordinal {ordinal}",
                    ordinals = m.devices.ordinals,
                ));
            }
        }
        for stage in &m.stages {
            if stage.placement == StagePlacement::Mesh && m.devices.ordinals.len() < 2 {
                return Err(format!(
                    "stage '{}' is placed on the mesh but the bundle registers a \
                     single device {:?}; a mesh stage needs two or more ordinals",
                    stage.name, m.devices.ordinals,
                ));
            }
        }
        for stage in &m.stages {
            if m.stages.iter().filter(|s| s.name == stage.name).count() > 1 {
                return Err(format!("duplicate stage name '{}'", stage.name));
            }
            if !v2 && !stage.output_streams.is_empty() {
                return Err(format!(
                    "stage '{}' output_streams requires schema_version 2",
                    stage.name
                ));
            }
            for output in stage.output_streams.keys() {
                if !stage.outputs.contains(output) {
                    return Err(format!(
                        "stage '{}' output_streams names undeclared output '{output}'",
                        stage.name
                    ));
                }
            }
            let artifact = stage.artifact();
            if !v2 && !matches!(artifact, Ok(Some(_))) {
                return Err(format!(
                    "stage '{}' without all of mef, mef_sha256 and weights \
                     requires schema_version 2",
                    stage.name,
                ));
            }
            if let Some((_, sha, _)) = artifact?
                && (sha.len() != 64
                    || !sha
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()))
            {
                return Err(format!(
                    "stage '{}' mef_sha256 is not a 64-lowercase-hex-digit \
                     SHA-256; the manifest is unbound (re-export the bundle)",
                    stage.name,
                ));
            }
            for input in &stage.inputs {
                check_input_version(stage, input, v2)?;
                // Zero dims are legitimate (the tiny fixture's empty image
                // conditioning); negatives and element counts past i32 are
                // manifest corruption the executor's buffer math must never
                // see. Schema v2 admits `-1` for request-sized axes, which
                // the executor sizes per request, so only static dims count.
                let min_dim = if v2 && input.kind != StageInputKind::Const {
                    -1
                } else {
                    0
                };
                if input.shape.iter().any(|&d| d < min_dim)
                    || input
                        .shape
                        .iter()
                        .filter(|&&d| d >= 0)
                        .try_fold(1_i64, |acc, &d| acc.checked_mul(d))
                        .is_none_or(|n| n > i64::from(i32::MAX))
                {
                    let rule = if v2 {
                        "dims >= -1 (no -1 on const inputs)"
                    } else {
                        "non-negative"
                    };
                    return Err(format!(
                        "stage '{}' input '{}' shape {:?} must be {rule} \
                         with an element count within i32",
                        stage.name, input.name, input.shape,
                    ));
                }
            }
        }
        let g = &m.geometry;
        if g.width == 0 || g.height == 0 {
            return Err(format!("bundle geometry {}x{} is empty", g.width, g.height));
        }
        if g.batch_size != 1 {
            return Err(format!(
                "bundle batch_size {} unsupported: v1 serves batch-1 bundles only",
                g.batch_size,
            ));
        }
        if g.max_prompt_tokens == 0 {
            return Err("bundle max_prompt_tokens must be > 0".to_string());
        }
        if g.vocab_size == 0 {
            return Err("bundle vocab_size must be > 0".to_string());
        }
        if v2 {
            if g.latent_shape.is_some() {
                return Err(
                    "geometry.latent_shape is not allowed under schema_version 2: \
                     geometry.audio_video declares the streams"
                        .to_string(),
                );
            }
            if g.audio_video.is_none() {
                return Err("schema_version 2 requires geometry.audio_video".to_string());
            }
            if m.output.is_none() {
                return Err("schema_version 2 requires output".to_string());
            }
            if m.schedule.shift_streams.is_none() {
                return Err("schema_version 2 requires schedule.shift_streams".to_string());
            }
            let Some(host_plan) = &m.host_plan else {
                return Err("schema_version 2 requires host_plan".to_string());
            };
            validate_host_plan(host_plan, g)?;
            match (&m.image_presentation, &m.image_preprocess) {
                (Some(presentation), Some(preprocess)) => {
                    validate_image_presentation(presentation, g)?;
                    validate_image_preprocess(preprocess, presentation, g)?;
                }
                (None, None) => {}
                (Some(_), None) => {
                    return Err("image_presentation requires image_preprocess".to_string());
                }
                (None, Some(_)) => {
                    return Err("image_preprocess requires image_presentation".to_string());
                }
            }
        } else {
            let latent_shape = g.latent_shape.as_deref().unwrap_or_default();
            if latent_shape.is_empty() || latent_shape.iter().any(|&d| d <= 0) {
                return Err(format!(
                    "bundle latent_shape {latent_shape:?} must be non-empty with \
                     positive dims",
                ));
            }
            for (field, present) in [
                ("geometry.audio_video", g.audio_video.is_some()),
                ("output", m.output.is_some()),
                ("schedule.shift_streams", m.schedule.shift_streams.is_some()),
                ("host_plan", m.host_plan.is_some()),
                ("image_presentation", m.image_presentation.is_some()),
                ("image_preprocess", m.image_preprocess.is_some()),
            ] {
                if present {
                    return Err(format!("{field} requires schema_version 2"));
                }
            }
        }
        let s = &m.schedule;
        if s.min_steps == 0 || s.min_steps > s.default_steps || s.default_steps > s.max_steps {
            return Err(format!(
                "bundle step bounds must satisfy 0 < min ({}) <= default ({}) <= max ({})",
                s.min_steps, s.default_steps, s.max_steps,
            ));
        }
        if s.max_steps > MAX_DIFFUSION_STEPS {
            return Err(format!(
                "bundle max_steps ({}) exceeds MAX_DIFFUSION_STEPS ({MAX_DIFFUSION_STEPS})",
                s.max_steps,
            ));
        }
        if !s.default_guidance.is_finite() {
            return Err(format!(
                "bundle default_guidance ({}) must be finite; it feeds the \
                 denoise scalar directly",
                s.default_guidance,
            ));
        }
        if let Some(terminal) = s.shift_terminal {
            // The terminal rescale divides by (1 - last_sigma): a one-step
            // schedule or a terminal outside (0, 1) turns that into NaN/inf
            // sigmas served as garbage images, so refuse the geometry here.
            if !(terminal > 0.0 && terminal < 1.0) {
                return Err(format!(
                    "shift_terminal ({terminal}) must lie strictly inside (0, 1)",
                ));
            }
            if s.min_steps < 2 {
                return Err(format!(
                    "shift_terminal requires min_steps >= 2 (got {}): a one-step \
                     schedule's terminal rescale is degenerate",
                    s.min_steps,
                ));
            }
        }
        if let Some(streams) = &s.shift_streams {
            if s.use_empirical_mu || s.shift_terminal.is_some() {
                return Err(
                    "shift_streams excludes use_empirical_mu and shift_terminal: \
                     they configure the FLUX.2 schedule it replaces"
                        .to_string(),
                );
            }
            if streams.is_empty() {
                return Err("shift_streams must declare at least one stream".to_string());
            }
            for (i, stream) in streams.iter().enumerate() {
                if stream.name.is_empty() || streams[..i].iter().any(|p| p.name == stream.name) {
                    return Err(format!(
                        "shift_streams names must be non-empty and unique (got {:?})",
                        stream.name,
                    ));
                }
                if !(stream.shift.is_finite() && stream.shift > 0.0) {
                    return Err(format!(
                        "shift_streams '{}' shift ({}) must be finite and > 0",
                        stream.name, stream.shift,
                    ));
                }
            }
            let mut names: Vec<&str> = streams.iter().map(|st| st.name.as_str()).collect();
            names.sort_unstable();
            if names != ["audio", "video"] {
                return Err(format!(
                    "shift_streams must name exactly the streams video and audio \
                     (got {names:?})",
                ));
            }
            for stream in streams {
                for steps in s.min_steps..=s.max_steps {
                    let sigmas = shifted_rectified_flow_sigmas(stream.shift, steps);
                    if !is_valid_rectified_flow_grid(&sigmas, steps) {
                        return Err(format!(
                            "shift_streams '{}' shift ({}) at {steps} steps must produce \
                             exactly steps + 1 finite, strictly descending f32 sigmas \
                             starting within one f32 epsilon below 1 and ending at 0",
                            stream.name, stream.shift,
                        ));
                    }
                }
            }
        }
        if v2 {
            validate_v2_graph(m)?;
        }

        // Engine-config fit. The CLI boot fork sets these; an embedder
        // hand-building a Config must satisfy the same invariants.
        if config.max_batch_size != 1 {
            return Err(format!(
                "diffusion serving is batch-1 (bundle MEFs are compiled batch-1): \
                 max_batch_size ({}) must be 1",
                config.max_batch_size,
            ));
        }
        // The spine's ISL+OSL arithmetic is exact when a request's prompt plus
        // its step countdown (plus the first-step token the decode invariant
        // implies) fits max_seq_len.
        let needed_seq_len = g.max_prompt_tokens as usize + s.max_steps as usize + 1;
        if config.max_seq_len < needed_seq_len {
            return Err(format!(
                "max_seq_len ({}) is below max_prompt_tokens + max_steps + 1 \
                 ({needed_seq_len}); the service's length arithmetic would reject \
                 requests the bundle can serve",
                config.max_seq_len,
            ));
        }
        if config.overlap_enabled {
            return Err("diffusion serving does not run overlap scheduling".to_string());
        }
        if config.enable_graph_capture {
            return Err("diffusion serving does not run graph capture".to_string());
        }
        if config.spec.enabled {
            return Err("diffusion serving does not run speculative decoding".to_string());
        }
        if config.enable_prefix_caching {
            return Err(
                "diffusion serving is KV-less; there are no pages to prefix-cache".to_string(),
            );
        }
        if !config.vision_mef_path.is_empty() {
            return Err("diffusion serving does not load a vision encoder".to_string());
        }
        if config.device_memory_utilization != 0.0 {
            return Err(format!(
                "device_memory_utilization ({}) must be 0.0: a KV-less engine has \
                 no KV pool to size from device memory",
                config.device_memory_utilization,
            ));
        }
        // MEF device bindings are compile-fixed: serving a bundle from other
        // ordinals (or another device API) fails deep in the runtime, so refuse
        // it here with the mismatch named. Compare the RESOLVED registration
        // list — a non-empty `device_ordinals` overrides `gpu_ordinal` — in
        // order: the list binds per-device input slots positionally.
        let exported: Vec<usize> = m.devices.ordinals.iter().map(|&o| o as usize).collect();
        let resolved = config.effective_device_ordinals();
        if resolved != exported {
            return Err(format!(
                "bundle was exported on devices {exported:?} but the engine would \
                 register {resolved:?}; diffusion serves on exactly the exporting \
                 ordinals, in export order — re-export the bundle or fix the \
                 device flags",
            ));
        }
        if !m.devices.api.supports_platform(cfg!(target_os = "macos")) {
            return Err(format!(
                "bundle was exported for {:?} but this platform serves {}; \
                 re-export the bundle on the serving platform",
                m.devices.api,
                if cfg!(target_os = "macos") {
                    "Metal"
                } else {
                    "CUDA/HIP"
                },
            ));
        }
        Ok(())
    }

    /// Check one image request against the served bundle's bounds. The
    /// service validates the same bounds from `GetModelInfo`; this is the
    /// engine's own admission wall for embedders that skip the service.
    ///
    /// # Errors
    /// The first violated bound, typed for the service to map to
    /// `INVALID_ARGUMENT`.
    pub fn check_request(
        &self,
        width: u32,
        height: u32,
        num_denoise_steps: u32,
        prompt_tokens: usize,
    ) -> Result<(), DiffusionRequestError> {
        self.request_bounds()
            .check_request(width, height, num_denoise_steps, prompt_tokens)
    }

    /// The served bundle's request bounds, for callers that snapshot them at
    /// boot (the service) — one shared [`DiffusionRequestBounds::check_request`]
    /// impl keeps the two admission walls from drifting.
    #[must_use]
    pub fn request_bounds(&self) -> DiffusionRequestBounds {
        DiffusionRequestBounds {
            width: self.manifest.geometry.width,
            height: self.manifest.geometry.height,
            min_steps: self.manifest.schedule.min_steps,
            max_steps: self.manifest.schedule.max_steps,
            max_prompt_tokens: self.manifest.geometry.max_prompt_tokens,
        }
    }

    /// Whether a full clip can be served: the bundle's video output resolves to
    /// a stage that carries its own artifacts. A schema v2 bundle may ship a
    /// placeholder video decoder -- the audio half is servable, the video MEF
    /// is not built yet -- and then every request that asks for video is
    /// refused.
    ///
    /// The single answer both walls read: the engine refuses a `skip_video ==
    /// false` submit on this, and [`Self::audio_video_request_bounds`] answers
    /// `None` on it, so nothing advertises or admits a clip the engine cannot
    /// decode.
    #[must_use]
    pub fn serves_full_video(&self) -> bool {
        let Some(out) = self.manifest.output.as_ref() else {
            return false;
        };
        self.manifest
            .stages
            .iter()
            .find(|s| s.name == out.video.source.stage)
            .is_some_and(|stage| !stage.is_placeholder())
    }

    /// The bounds an audio-video request is admitted against, for the service
    /// to snapshot at boot — one shared [`AudioVideoRequestBounds`] impl keeps
    /// the ingress check and this engine's own wall from drifting.
    ///
    /// `None` on a bundle that is not schema v2, and on a schema v2 bundle whose
    /// video decode is a placeholder ([`Self::serves_full_video`]): the surface
    /// this serves asks for full clips only, so such a bundle has no servable
    /// request to bound. The engine's own wall reads [`Self::av_bounds`]
    /// instead, so it still bounds the audio-only half of such a bundle.
    #[must_use]
    pub fn audio_video_request_bounds(&self) -> Option<AudioVideoRequestBounds> {
        self.av_bounds().filter(|_| self.serves_full_video())
    }

    /// The bundle's clip bounds, whatever its video decode is: what
    /// [`Self::check_av_request`] refuses a request against. Serving decisions
    /// read [`Self::audio_video_request_bounds`].
    #[must_use]
    fn av_bounds(&self) -> Option<AudioVideoRequestBounds> {
        let g = &self.manifest.geometry;
        let av = g.audio_video.as_ref()?;
        let s = &self.manifest.schedule;
        Some(AudioVideoRequestBounds {
            width: g.width,
            height: g.height,
            default_steps: s.default_steps,
            min_steps: s.min_steps,
            max_steps: s.max_steps,
            min_duration_s: av.min_duration_s,
            max_duration_s: av.max_duration_s,
            max_prompt_tokens: g.max_prompt_tokens,
        })
    }

    /// Check one audio-video request against a schema v2 bundle: the
    /// duration bounds, step bounds, `geometry.max_prompt_tokens`, and vocabulary.
    /// Step and prompt checks reuse
    /// [`DiffusionRequestBounds::check_steps_and_prompt`]; duration and vocabulary
    /// are AV-only.
    ///
    /// # Errors
    /// The bundle is not schema v2, or the first violated bound.
    pub fn check_av_request(
        &self,
        duration_s: f64,
        num_denoise_steps: u32,
        tokens: &[i64],
    ) -> Result<(), DiffusionRequestError> {
        let g = &self.manifest.geometry;
        if self.manifest.schema_version != BUNDLE_SCHEMA_V2 {
            return Err(DiffusionRequestError::NotAudioVideo);
        }
        let av = g
            .audio_video
            .as_ref()
            .ok_or(DiffusionRequestError::NotAudioVideo)?;
        if !av.admits_duration(duration_s) {
            return Err(DiffusionRequestError::DurationOutOfBounds {
                duration_s,
                min_duration_s: av.min_duration_s,
                max_duration_s: av.max_duration_s,
            });
        }
        self.request_bounds()
            .check_steps_and_prompt(num_denoise_steps, tokens.len())?;
        if let Some(&token) = tokens
            .iter()
            .find(|&&t| !crate::token::in_vocab(t, g.vocab_size as usize))
        {
            return Err(DiffusionRequestError::TokenOutOfVocab {
                token,
                vocab_size: g.vocab_size,
            });
        }
        Ok(())
    }
}

fn kind_name(kind: StageInputKind) -> String {
    serde_json::to_string(&kind).unwrap_or_else(|_| format!("{kind:?}"))
}

/// The per-input half of the v1/v2 rejection rule.
fn check_input_version(stage: &StageManifest, input: &StageInput, v2: bool) -> Result<(), String> {
    let at = || format!("stage '{}' input '{}'", stage.name, input.name);
    if v2 && input.kind.is_v1_only() {
        return Err(format!(
            "{}: kind {} is not allowed under schema_version 2",
            at(),
            kind_name(input.kind),
        ));
    }
    if !v2 && input.kind.is_v2_only() {
        return Err(format!(
            "{}: kind {} requires schema_version 2",
            at(),
            kind_name(input.kind),
        ));
    }
    if !v2 && input.source.is_some() {
        return Err(format!("{}: source requires schema_version 2", at()));
    }
    Ok(())
}

/// When a schema v2 stage runs: once per request, once per denoise step, or
/// once in the decode tail. Derived from the stage's input kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum StagePhase {
    Prefill,
    Step,
    Final,
}

impl StageManifest {
    /// The stage's [`StagePhase`] under schema v2.
    #[must_use]
    pub fn v2_phase(&self) -> StagePhase {
        v2_phase(self)
    }
}

fn v2_phase(stage: &StageManifest) -> StagePhase {
    use StageInputKind as K;
    let has = |pred: fn(StageInputKind) -> bool| stage.inputs.iter().any(|i| pred(i.kind));
    // Both prefill flavours that run before the text encoder: the image
    // encoder (the packed patch tables) and, after it, the keyframe
    // encoder's canvas.
    if has(|k| matches!(k, K::TokenIds | K::AttentionMask))
        || has(K::is_vision_prefill)
        || has(K::is_keyframe_prefill)
    {
        StagePhase::Prefill
    } else if has(|k| {
        matches!(
            k,
            K::PrevOutput
                | K::VideoTimestep
                | K::AudioTimestep
                | K::VideoSigmaRatio
                | K::AudioSigmaRatio
                | K::TimestepTable
                | K::TimestepIndex
                | K::AdalnIndex
        )
    }) {
        StagePhase::Step
    } else {
        StagePhase::Final
    }
}

fn v2_kind_allowed_in(kind: StageInputKind, phase: StagePhase) -> bool {
    use StageInputKind as K;
    match kind {
        K::RowSource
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
        | K::TextEmbeds
        | K::PrevOutput => phase == StagePhase::Step,
        K::VaeRopeCos
        | K::VaeRopeSin
        | K::VaeTileRows
        | K::VaeTileCols
        | K::VaeRowC
        | K::VaeRowU
        | K::VaeColC
        | K::VaeColL
        | K::VaeWy
        | K::VaeWx
        | K::VaePrevTail
        | K::VaeTemporalRamp => phase == StagePhase::Final,
        K::MropePositionIds | K::ImageEmbeds | K::ImageTokenIndex | K::DeepstackEmbeds => {
            phase == StagePhase::Prefill
        }
        K::PixelValues
        | K::VisionPosWeights
        | K::VisionPosIndices
        | K::VisionRotPosIds
        | K::VisionMaxGridSize
        | K::ImageGridThw
        | K::VisionCuSeqlens
        | K::VisionMaxSeqlen
        | K::KeyframeImage
        | K::KeyframeEps => phase == StagePhase::Prefill,
        K::VideoLatents | K::AudioLatents => phase != StagePhase::Prefill,
        K::TokenIds
        | K::AttentionMask
        | K::Guidance
        | K::Const
        | K::Latents
        | K::Timestep
        | K::Dt => true,
    }
}

/// Resolves `r` to its stage index, requiring the named output to exist.
fn resolve_output(m: &BundleManifest, what: &str, r: &OutputRef) -> Result<usize, String> {
    let idx = m
        .stages
        .iter()
        .position(|s| s.name == r.stage)
        .ok_or_else(|| format!("{what} names unknown stage '{}'", r.stage))?;
    if !m.stages[idx].outputs.contains(&r.output) {
        return Err(format!(
            "{what} names output '{}', which stage '{}' does not declare",
            r.output, r.stage,
        ));
    }
    Ok(idx)
}

/// Schema v2 structure: phases, `source` references, stream geometry and
/// consumers, durations, and the output contract. Runs after the shared
/// checks, so `audio_video`, `output` and `shift_streams` are present.
// One linear pass over the v2 rule list; splitting it would scatter it.
#[allow(clippy::too_many_lines)]
fn validate_v2_graph(m: &BundleManifest) -> Result<(), String> {
    let phases: Vec<StagePhase> = m.stages.iter().map(v2_phase).collect();
    if !phases.windows(2).all(|w| w[0] <= w[1]) {
        return Err(
            "manifest stages must be listed in dispatch order (prefill, then \
             per-step, then final)"
                .to_string(),
        );
    }
    let count = |p: StagePhase| phases.iter().filter(|&&q| q == p).count();
    let text_prefill: Vec<usize> = (0..m.stages.len())
        .filter(|&i| {
            m.stages[i].inputs.iter().any(|i| {
                matches!(
                    i.kind,
                    StageInputKind::TokenIds | StageInputKind::AttentionMask
                )
            })
        })
        .collect();
    let vision_prefill: Vec<usize> = (0..m.stages.len())
        .filter(|&i| {
            m.stages[i]
                .inputs
                .iter()
                .any(|i| i.kind.is_vision_prefill())
        })
        .collect();
    if text_prefill.len() != 1 {
        return Err(format!(
            "the manifest needs exactly one prefill (text-encode) stage; it \
             declares {}",
            text_prefill.len(),
        ));
    }
    if vision_prefill.len() > 1 {
        return Err(format!(
            "the manifest declares {} image-encode (vision prefill) stages; at \
             most one is served",
            vision_prefill.len(),
        ));
    }
    if vision_prefill
        .first()
        .is_some_and(|&v| v >= text_prefill[0])
    {
        let v = vision_prefill[0];
        return Err(format!(
            "the image-encode stage '{}' must be listed before the text-encode \
             stage '{}', since it is dispatched first",
            m.stages[v].name, m.stages[text_prefill[0]].name,
        ));
    }
    let keyframe_prefill: Vec<usize> = (0..m.stages.len())
        .filter(|&i| {
            m.stages[i]
                .inputs
                .iter()
                .any(|i| i.kind.is_keyframe_prefill())
        })
        .collect();
    if keyframe_prefill.len() > 1 {
        return Err(format!(
            "the manifest declares {} keyframe-encode (prefill) stages; at most \
             one is served",
            keyframe_prefill.len(),
        ));
    }
    if keyframe_prefill
        .first()
        .is_some_and(|&k| k <= text_prefill[0])
    {
        let k = keyframe_prefill[0];
        return Err(format!(
            "the keyframe-encode stage '{}' must be listed after the text-encode \
             stage '{}', since it is dispatched after it",
            m.stages[k].name, m.stages[text_prefill[0]].name,
        ));
    }
    if count(StagePhase::Step) == 0 {
        return Err("the manifest declares no denoise (per-step) stage".to_string());
    }
    if count(StagePhase::Final) == 0 {
        return Err("the manifest declares no final (decode) stage".to_string());
    }

    for (idx, stage) in m.stages.iter().enumerate() {
        for input in &stage.inputs {
            let at = format!("stage '{}' input '{}'", stage.name, input.name);
            if !v2_kind_allowed_in(input.kind, phases[idx]) {
                return Err(format!(
                    "{at}: kind {} is not allowed in a {:?} stage",
                    kind_name(input.kind),
                    phases[idx],
                ));
            }
            // A source chains an on-device output: from an earlier step
            // stage for `prev_output`, from the image-encode prefill for the
            // vision rows the text encoder splices in.
            let chained = match input.kind {
                StageInputKind::PrevOutput => Some(StagePhase::Step),
                StageInputKind::ImageEmbeds | StageInputKind::DeepstackEmbeds => {
                    Some(StagePhase::Prefill)
                }
                _ => None,
            };
            match (chained, &input.source) {
                (Some(StagePhase::Step), None) => {
                    return Err(format!(
                        "{at}: prev_output without source is not allowed under \
                         schema_version 2",
                    ));
                }
                (Some(want), Some(r)) => {
                    let src = resolve_output(m, &format!("{at} source"), r)?;
                    if src >= idx || phases[src] != want {
                        return Err(format!(
                            "{at}: source stage '{}' must be an earlier {want:?} stage \
                             in manifest order",
                            r.stage,
                        ));
                    }
                }
                (None, Some(_)) => {
                    return Err(format!(
                        "{at}: source is only allowed on prev_output, image_embeds \
                         and deepstack_embeds",
                    ));
                }
                (_, None) => {}
            }
        }
    }
    // A declared image-encode stage is the source of the text encoder's
    // vision rows: leaving one of them unsourced would dispatch the encoder
    // and feed the text encoder zeros.
    if !vision_prefill.is_empty() {
        for stage in &m.stages {
            for input in &stage.inputs {
                if matches!(
                    input.kind,
                    StageInputKind::ImageEmbeds | StageInputKind::DeepstackEmbeds
                ) && input.source.is_none()
                {
                    return Err(format!(
                        "stage '{}' input '{}': the manifest declares an image-encode \
                         stage, so every image row input names its output as source",
                        stage.name, input.name,
                    ));
                }
            }
        }
    }

    let g = &m.geometry;
    let av = g.audio_video.as_ref().expect("checked by validate");
    if !(av.min_duration_s.is_finite()
        && av.max_duration_s.is_finite()
        && av.min_duration_s > 0.0
        && av.min_duration_s <= av.max_duration_s)
    {
        return Err(format!(
            "audio_video duration bounds must be finite with 0 < min ({}) <= \
             max ({})",
            av.min_duration_s, av.max_duration_s,
        ));
    }
    if !g.width.is_multiple_of(32) || !g.height.is_multiple_of(32) {
        return Err(format!(
            "audio-video geometry {}x{} must be a multiple of 32 on both axes \
             (VAE stride 16, patch 2)",
            g.width, g.height,
        ));
    }
    let vl = &av.video.latent_shape;
    if vl.len() != 4
        || vl[0] <= 0
        || vl[1] != -1
        || vl[2] != i64::from(g.height / 16)
        || vl[3] != i64::from(g.width / 16)
    {
        return Err(format!(
            "audio_video.video.latent_shape {vl:?} must be [channels > 0, -1, \
             height/16 ({}), width/16 ({})]",
            g.height / 16,
            g.width / 16,
        ));
    }
    let al = &av.audio.latent_shape;
    if al.len() != 3 || al[0] <= 0 || al[1] <= 0 || al[2] != -1 {
        return Err(format!(
            "audio_video.audio.latent_shape {al:?} must be [channels > 0, \
             latent channels > 0, -1]",
        ));
    }
    // The image rows are video-stream rows with keyframe rows in front: the
    // same dtype and row width as the state.
    let video_cols = vl[0].checked_mul(4).ok_or_else(|| {
        format!(
            "audio_video.video.latent_shape channels ({}) overflow the patchified state width (4x)",
            vl[0]
        )
    })?;
    let streams: [(&str, &LatentStream, &[StageInputKind], Vec<i64>); 2] = [
        (
            "video",
            &av.video,
            &[StageInputKind::VideoLatents, StageInputKind::VideoImgRows],
            vec![-1, video_cols],
        ),
        (
            "audio",
            &av.audio,
            &[StageInputKind::AudioLatents],
            vec![-1, al[1]],
        ),
    ];
    for (name, stream, kinds, state_shape) in &streams {
        if !matches!(stream.dtype.as_str(), "float32" | "bfloat16") {
            return Err(format!(
                "audio_video.{name}.dtype {:?} must be float32 or bfloat16",
                stream.dtype,
            ));
        }
        if &stream.state_shape != state_shape {
            return Err(format!(
                "audio_video.{name}.state_shape {:?} must be {state_shape:?} \
                 (the patchified rows of latent_shape)",
                stream.state_shape,
            ));
        }
        let next = resolve_output(
            m,
            &format!("audio_video.{name}.next_state"),
            &stream.next_state,
        )?;
        if phases[next] != StagePhase::Step {
            return Err(format!(
                "audio_video.{name}.next_state must name a step stage output, \
                 not stage '{}'",
                stream.next_state.stage,
            ));
        }
        let mut step_consumers = 0;
        let mut final_consumers = 0;
        for (idx, stage) in m.stages.iter().enumerate() {
            let mut consumes = false;
            for input in stage.inputs.iter().filter(|i| kinds.contains(&i.kind)) {
                consumes = true;
                let at = format!("stage '{}' input '{}'", stage.name, input.name);
                if input.dtype != stream.dtype {
                    return Err(format!(
                        "{at}: dtype {} disagrees with the {name} stream's {}",
                        input.dtype, stream.dtype,
                    ));
                }
                let fits = if phases[idx] == StagePhase::Step {
                    input.shape == stream.state_shape
                } else {
                    // Leading 1s are batch dims; `-1` on either side admits
                    // the decoder's window and resolution dims.
                    let mut shape = input.shape.as_slice();
                    while shape.len() > stream.latent_shape.len() && shape[0] == 1 {
                        shape = &shape[1..];
                    }
                    shape.len() == stream.latent_shape.len()
                        && shape
                            .iter()
                            .zip(&stream.latent_shape)
                            .all(|(&d, &l)| d == -1 || l == -1 || d == l)
                };
                if !fits {
                    return Err(format!(
                        "{at}: shape {:?} does not fit the {name} stream ({:?} \
                         stage expects {:?})",
                        input.shape,
                        phases[idx],
                        if phases[idx] == StagePhase::Step {
                            &stream.state_shape
                        } else {
                            &stream.latent_shape
                        },
                    ));
                }
            }
            if consumes {
                match phases[idx] {
                    StagePhase::Step => step_consumers += 1,
                    StagePhase::Final => final_consumers += 1,
                    StagePhase::Prefill => {}
                }
            }
        }
        if step_consumers == 0 || final_consumers != 1 {
            return Err(format!(
                "the {name} stream needs at least one step consumer and exactly \
                 one final consumer (got {step_consumers} and {final_consumers})",
            ));
        }
    }
    if av.video.next_state == av.audio.next_state {
        return Err("the video and audio streams name the same next_state".to_string());
    }

    let out = m.output.as_ref().expect("checked by validate");
    let mut sources = Vec::new();
    for (name, r) in [("video", &out.video.source), ("audio", &out.audio.source)] {
        let idx = resolve_output(m, &format!("output.{name}.source"), r)?;
        if phases[idx] != StagePhase::Final {
            return Err(format!(
                "output.{name}.source must name a final stage output, not stage \
                 '{}'",
                r.stage,
            ));
        }
        sources.push(idx);
    }
    for (idx, stage) in m.stages.iter().enumerate() {
        if phases[idx] == StagePhase::Final && sources.iter().filter(|&&s| s == idx).count() != 1 {
            return Err(format!(
                "final stage '{}' must feed exactly one of output.video and \
                 output.audio",
                stage.name,
            ));
        }
    }
    for (name, stream, kind, next, source) in [
        (
            "video",
            AudioVideoStream::Video,
            StageInputKind::VideoLatents,
            &av.video.next_state,
            &out.video.source,
        ),
        (
            "audio",
            AudioVideoStream::Audio,
            StageInputKind::AudioLatents,
            &av.audio.next_state,
            &out.audio.source,
        ),
    ] {
        for (field, r) in [
            (format!("audio_video.{name}.next_state"), next),
            (format!("output.{name}.source"), source),
        ] {
            let stage_idx = resolve_output(m, &field, r)?;
            let stage = &m.stages[stage_idx];
            if stage.output_streams.get(&r.output) != Some(&stream) {
                return Err(format!(
                    "{field} must name an output_streams binding for {name}"
                ));
            }
            if !stage.inputs.iter().any(|i| {
                i.kind == kind
                    || (phases[stage_idx] == StagePhase::Step
                        && stream == AudioVideoStream::Video
                        && i.kind == StageInputKind::VideoImgRows)
            }) {
                return Err(format!("{field} must name a consumer of the {name} stream"));
            }
        }
    }
    let a = &out.audio;
    if out.video.fps == 0
        || a.sample_rate == 0
        || a.samples_per_latent == 0
        || !a.sample_rate.is_multiple_of(a.samples_per_latent)
    {
        return Err(format!(
            "output needs fps ({}), sample_rate ({}) and samples_per_latent ({}) \
             > 0, with sample_rate a multiple of samples_per_latent",
            out.video.fps, a.sample_rate, a.samples_per_latent,
        ));
    }
    Ok(())
}

/// The bounds one image request is admitted against. One impl serves both
/// walls: the engine's [`DiffusionParams::check_request`] and the service's
/// boot-time snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiffusionRequestBounds {
    pub width: u32,
    pub height: u32,
    pub min_steps: u32,
    pub max_steps: u32,
    pub max_prompt_tokens: u32,
}

impl DiffusionRequestBounds {
    /// Check one request against the bounds. `num_denoise_steps` must already be
    /// resolved (0 replaced by the bundle default).
    ///
    /// # Errors
    /// The first violated bound, typed for the service to map to
    /// `INVALID_ARGUMENT`.
    pub fn check_request(
        &self,
        width: u32,
        height: u32,
        num_denoise_steps: u32,
        prompt_tokens: usize,
    ) -> Result<(), DiffusionRequestError> {
        if width != self.width || height != self.height {
            return Err(DiffusionRequestError::GeometryMismatch {
                requested_width: width,
                requested_height: height,
                bundle_width: self.width,
                bundle_height: self.height,
            });
        }
        self.check_steps_and_prompt(num_denoise_steps, prompt_tokens)
    }

    /// Shared step and prompt admission for image and audio-video requests.
    ///
    /// # Errors
    /// The first violated step or prompt bound.
    pub fn check_steps_and_prompt(
        &self,
        num_denoise_steps: u32,
        prompt_tokens: usize,
    ) -> Result<(), DiffusionRequestError> {
        if prompt_tokens == 0 {
            return Err(DiffusionRequestError::EmptyPrompt);
        }
        if num_denoise_steps < self.min_steps || num_denoise_steps > self.max_steps {
            return Err(DiffusionRequestError::StepsOutOfBounds {
                num_denoise_steps,
                min_steps: self.min_steps,
                max_steps: self.max_steps,
            });
        }
        if prompt_tokens > self.max_prompt_tokens as usize {
            return Err(DiffusionRequestError::PromptTooLong {
                prompt_tokens,
                max_prompt_tokens: self.max_prompt_tokens,
                image_block_rows: 0,
            });
        }
        Ok(())
    }
}

/// The bounds one audio-video request is admitted against. One impl serves
/// both walls: the engine's [`DiffusionParams::check_av_request`] and the
/// service's ingress check, snapshotted from
/// [`DiffusionParams::audio_video_request_bounds`].
///
/// Split in two checks because the two walls know different things: the
/// engine takes the geometry from the bundle and so can only check duration,
/// steps and prompt length, while the service has the client's claim and
/// checks it against [`check_geometry`](Self::check_geometry) first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioVideoRequestBounds {
    /// The bundle's output width; a request must match it exactly.
    pub width: u32,
    /// The bundle's output height; a request must match it exactly.
    pub height: u32,
    /// The step count a request of `0` resolves to.
    pub default_steps: u32,
    pub min_steps: u32,
    pub max_steps: u32,
    pub min_duration_s: f64,
    pub max_duration_s: f64,
    /// The manifest's `geometry.max_prompt_tokens` admission cap.
    pub max_prompt_tokens: u32,
}

impl AudioVideoRequestBounds {
    /// Check the client's advertised output geometry against the bundle's.
    /// The client resolves aspect ratio and short edge into `width`/`height`,
    /// so a mismatch is a client error rather than something to scale.
    ///
    /// # Errors
    /// [`DiffusionRequestError::GeometryMismatch`].
    pub fn check_geometry(&self, width: u32, height: u32) -> Result<(), DiffusionRequestError> {
        if width == self.width && height == self.height {
            return Ok(());
        }
        Err(DiffusionRequestError::GeometryMismatch {
            requested_width: width,
            requested_height: height,
            bundle_width: self.width,
            bundle_height: self.height,
        })
    }

    /// Check the request's duration, step count and prompt length.
    /// `num_denoise_steps` must already be resolved (`0` replaced by
    /// [`default_steps`](Self::default_steps)). Token ids are the
    /// vocabulary's business and are checked by the caller.
    ///
    /// # Errors
    /// The first violated bound, typed for the service to map to
    /// `INVALID_ARGUMENT`.
    pub fn check_request(
        &self,
        duration_s: f64,
        num_denoise_steps: u32,
        prompt_tokens: usize,
    ) -> Result<(), DiffusionRequestError> {
        if !(self.min_duration_s..=self.max_duration_s).contains(&duration_s) {
            return Err(DiffusionRequestError::DurationOutOfBounds {
                duration_s,
                min_duration_s: self.min_duration_s,
                max_duration_s: self.max_duration_s,
            });
        }
        DiffusionRequestBounds {
            width: self.width,
            height: self.height,
            min_steps: self.min_steps,
            max_steps: self.max_steps,
            max_prompt_tokens: self.max_prompt_tokens,
        }
        .check_steps_and_prompt(num_denoise_steps, prompt_tokens)
    }
}

/// Why a diffusion request was refused at admission. Bounds errors map to
/// `INVALID_ARGUMENT` via [`EngineError::InvalidDiffusion`](crate::engine_handle::EngineError);
/// [`Self::NotAudioVideo`] becomes the engine's audio-video routing refusal.
// No `Eq`: `DurationOutOfBounds` carries `f64` seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DiffusionRequestError {
    /// Audio-video admission requires a schema v2 audio-video bundle.
    NotAudioVideo,
    /// MEF geometry is compile-fixed: a request must match the served
    /// bundle's resolution exactly.
    GeometryMismatch {
        requested_width: u32,
        requested_height: u32,
        bundle_width: u32,
        bundle_height: u32,
    },
    StepsOutOfBounds {
        num_denoise_steps: u32,
        min_steps: u32,
        max_steps: u32,
    },
    /// `prompt_tokens` counts the prompt the text encoder reads, so for a
    /// keyframe request it includes the `image_block_rows` the engine built.
    PromptTooLong {
        prompt_tokens: usize,
        max_prompt_tokens: u32,
        image_block_rows: usize,
    },
    /// An empty prompt would encode nothing but pad tokens; refuse it at
    /// the wall instead of serving a meaningless image.
    EmptyPrompt,
    /// A NaN/infinite guidance override would feed the denoise scalar
    /// directly and render garbage while reporting success.
    NonFiniteGuidance,
    /// An audio-video duration outside the bundle's inclusive bounds (or
    /// not finite).
    DurationOutOfBounds {
        duration_s: f64,
        min_duration_s: f64,
        max_duration_s: f64,
    },
    /// A prompt token id outside `0..vocab_size`.
    TokenOutOfVocab { token: i64, vocab_size: u32 },
}

impl std::fmt::Display for DiffusionRequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAudioVideo => write!(
                f,
                "this replica does not serve audio-video requests; route audio-video requests to an audio-video replica"
            ),
            Self::GeometryMismatch {
                requested_width,
                requested_height,
                bundle_width,
                bundle_height,
            } => write!(
                f,
                "requested {requested_width}x{requested_height} but this replica \
                 serves a {bundle_width}x{bundle_height} bundle (MEF geometry is \
                 compile-fixed)",
            ),
            Self::StepsOutOfBounds {
                num_denoise_steps,
                min_steps,
                max_steps,
            } => write!(
                f,
                "num_steps {num_denoise_steps} outside the served bundle's bounds \
                 {min_steps}..={max_steps}",
            ),
            Self::PromptTooLong {
                prompt_tokens,
                max_prompt_tokens,
                image_block_rows,
            } => {
                write!(f, "prompt of {prompt_tokens} tokens ")?;
                if *image_block_rows > 0 {
                    write!(
                        f,
                        "(including {image_block_rows} image block rows for the keyframes) ",
                    )?;
                }
                write!(
                    f,
                    "exceeds the bundle's max_prompt_tokens ({max_prompt_tokens}); prompts are \
                     refused, not truncated",
                )
            }
            Self::EmptyPrompt => write!(f, "token_ids must not be empty"),
            Self::NonFiniteGuidance => write!(f, "guidance must be a finite number"),
            Self::DurationOutOfBounds {
                duration_s,
                min_duration_s,
                max_duration_s,
            } => write!(
                f,
                "duration {duration_s} s outside the served bundle's bounds \
                 {min_duration_s}..={max_duration_s} s",
            ),
            Self::TokenOutOfVocab { token, vocab_size } => write!(
                f,
                "token id {token} outside the bundle's vocabulary (0..{vocab_size})",
            ),
        }
    }
}

impl DiffusionRequestError {
    /// Records that the refused prompt includes `rows` image block rows, so a
    /// keyframe request's `PromptTooLong` says why its prompt grew.
    #[must_use]
    pub fn with_image_block_rows(self, rows: usize) -> Self {
        match self {
            Self::PromptTooLong {
                prompt_tokens,
                max_prompt_tokens,
                ..
            } => Self::PromptTooLong {
                prompt_tokens,
                max_prompt_tokens,
                image_block_rows: rows,
            },
            other => other,
        }
    }
}

impl std::error::Error for DiffusionRequestError {}

/// Resolved per-request denoise parameters, carried on
/// [`Request::diffusion`](crate::request::Request::diffusion) and copied
/// into every step's `SequenceInfo`. Built by `Engine::submit_image` with
/// omitted overrides resolved against the bundle's defaults, so the
/// executor never sees an unresolved option.
#[derive(Clone, Debug, PartialEq)]
pub struct DiffusionJob {
    /// Denoise steps; the request's `max_new_tokens` analogue (one step per
    /// decode iteration, retirement by `Length` countdown).
    pub num_denoise_steps: u32,
    /// Latents-init seed. The guarantee is same seed + bundle + device →
    /// same image through this engine; cross-stack seed parity with the
    /// Python pipeline is explicitly not claimed.
    pub seed: u64,
    /// Distilled-guidance scalar.
    pub guidance: f32,
    /// Requested audio-video duration in seconds (schema v2); `None` for an
    /// image.
    pub duration_s: Option<f64>,
    /// Audio-video only: skip the video decode and the mux, and deliver the
    /// audio alone.
    pub skip_video: bool,
    /// Audio-video only: the admitted keyframes, in keyframe order (frame 0,
    /// then -1; see [`admit_keyframes`](crate::diffusion_condition::admit_keyframes)).
    /// Empty for text-to-audio-video and for an image.
    pub conditions: Vec<crate::diffusion_condition::DiffusionCondition>,
    /// Packed RGB8 conditioning images; validated before engine admission.
    pub conditioning_images: std::sync::Arc<[ConditioningImage]>,
    /// A tensor-program video request, consumed by the artifact executor.
    /// It carries every input of its request, so a job that sets it leaves
    /// `duration_s`, `skip_video`, `conditions` and `conditioning_images`
    /// empty. Read it through [`Self::program_video`], which refuses a job
    /// that sets both representations.
    pub video: Option<std::sync::Arc<crate::tensor_program::VideoJob>>,
}

impl DiffusionJob {
    /// Returns the tensor-program video request, if this job carries one.
    ///
    /// # Errors
    /// The job also sets a schema v2 audio-video field or image
    /// conditioning, so its executor cannot tell which request to run.
    pub fn program_video(&self) -> Result<Option<&crate::tensor_program::VideoJob>, String> {
        match self.video.as_deref() {
            Some(_)
                if self.duration_s.is_some()
                    || self.skip_video
                    || !self.conditions.is_empty()
                    || !self.conditioning_images.is_empty() =>
            {
                Err(
                    "a tensor-program video job also sets audio-video or image-conditioning fields"
                        .into(),
                )
            }
            video => Ok(video),
        }
    }
}

/// One decoded conditioning image, independent of its transport encoding.
#[derive(Clone, Debug, PartialEq)]
pub struct ConditioningImage {
    pub width: u32,
    pub height: u32,
    pub rgb8: std::sync::Arc<[u8]>,
}

/// One finished audio-video clip, as the schema v2 executor stores it.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneratedAudioVideo {
    /// The muxed container bytes; `None` when the request skipped video.
    pub container: Option<Vec<u8>>,
    /// Describes `container` only; ignored when `container` is `None`.
    pub container_mime_type: &'static str,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// Video frames, the `17n + 5`-aligned count of the request.
    pub frames: u32,
    /// `frames / fps`.
    pub duration_seconds: f64,
    pub audio_sample_rate: u32,
    pub audio_channels: u16,
    /// The decoded audio, `[audio_channels, samples]` f32 in `[-1, 1]`.
    pub pcm_planar: Vec<f32>,
    pub seed: u64,
    /// Wall seconds per executor phase, in run order.
    pub phase_seconds: Vec<(&'static str, f64)>,
    /// Wall seconds per stage dispatch, in first-dispatch order: the phases
    /// above are coarse (a whole denoise step, a whole decode tail), these
    /// are the blocking graph executions inside them.
    pub stage_seconds: Vec<StageWall>,
}

/// One stage's dispatch wall over a request: how many times the stage ran,
/// the wall of all its dispatches, and its slowest single dispatch.
#[derive(Clone, Debug, PartialEq)]
pub struct StageWall {
    /// The manifest stage name, e.g. `denoise_compute`.
    pub stage: String,
    /// Dispatches of this stage in the request.
    pub count: u32,
    /// Summed wall of those dispatches.
    pub total_seconds: f64,
    /// The slowest one.
    pub max_seconds: f64,
}

/// Finished audio-video clips awaiting pickup.
pub type AudioVideoOutputStore = DiffusionOutputStore<GeneratedAudioVideo>;

/// One finished image, as the executor stores it and the service returns it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeneratedImage {
    /// Row-major RGB8 pixels, `3 * width * height` bytes.
    pub rgb8: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// The seed the image was generated under (the resolved value, so a
    /// client that omitted one can reproduce the image).
    pub seed: u64,
}

/// Finished outputs awaiting pickup, keyed by request. The executor inserts
/// at the final denoise step; the engine's take method removes on
/// delivery, and the executor removes on slot reclaim (which covers
/// mid-flight cancels). An output finished and then abandoned (client gone
/// between finish and take) is past both paths; the capacity bound evicts
/// it, keeping residency at most seat-count outputs.
///
/// Interior mutex: insert and take race only on the map, never on an output
/// (an entry is written once and moved out once).
#[derive(Debug)]
pub struct DiffusionOutputStore<T = GeneratedImage> {
    capacity: usize,
    /// Insertion-ordered so the bound evicts the oldest uncollected output.
    /// A `VecDeque` scanned linearly: entries are bounded by `capacity`,
    /// which is seat-count-sized (1 in v1).
    entries: Mutex<VecDeque<(RequestId, T)>>,
}

impl<T> DiffusionOutputStore<T> {
    /// `capacity` bounds resident outputs; sized from the engine's seat count.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        assert!(
            capacity > 0,
            "a zero-capacity store could never hand back an output"
        );
        Self {
            capacity,
            entries: Mutex::new(VecDeque::new()),
        }
    }

    /// Store `id`'s finished output, replacing any previous entry for `id`.
    /// At capacity the OLDEST entry is evicted: an uncollected output must
    /// never wedge the engine's ability to finish new requests.
    pub fn insert(&self, id: RequestId, output: T) {
        let mut entries = self
            .entries
            .lock()
            .expect("diffusion output store poisoned");
        entries.retain(|(existing, _)| *existing != id);
        if entries.len() == self.capacity {
            let evicted = entries.pop_front();
            if let Some((old, _)) = evicted {
                tracing::warn!(
                    target: "engine::diffusion",
                    request_id = old.0,
                    "evicting an uncollected generated output to store a new one",
                );
            }
        }
        entries.push_back((id, output));
    }

    /// Remove and return `id`'s finished output, if present.
    #[must_use]
    pub fn take(&self, id: RequestId) -> Option<T> {
        let mut entries = self
            .entries
            .lock()
            .expect("diffusion output store poisoned");
        let idx = entries.iter().position(|(existing, _)| *existing == id)?;
        entries.remove(idx).map(|(_, output)| output)
    }

    /// Drop `id`'s output without returning it (slot reclaim for a request
    /// whose client never collected).
    pub fn remove(&self, id: RequestId) {
        self.entries
            .lock()
            .expect("diffusion output store poisoned")
            .retain(|(existing, _)| *existing != id);
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries
            .lock()
            .expect("diffusion output store poisoned")
            .len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
#[path = "diffusion_tests.rs"]
mod tests;
