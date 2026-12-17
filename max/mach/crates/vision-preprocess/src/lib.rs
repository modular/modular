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
//! `vision-preprocess` — CPU-only image preprocessing for the mach vision
//! encoder: encoded image bytes in, patchified bf16 tensor inputs out.
//!
//! The pipeline is `decode -> resize -> to-rgb -> rescale -> normalize ->
//! patchify -> pooling gather-index`, producing a [`PreprocessedImage`] whose
//! fields are the gemma4 vision tower's inputs, which `engine-rt`'s vision
//! executor packs into a launch. It is GPU-free and libmax-free: a faithful
//! CPU port of MAX's `Gemma4ImageProcessor` (`gemma4/image_processor.py`)
//! and vision pooling (`gemma4/vision_model/pooling.py`), reusing
//! [`multimodal`] for the aspect-ratio-preserving sizing decision so patch
//! counts match the routing layer exactly.
//!
//! # Model genericity
//!
//! The gemma4 path reads every pixel parameter from a checkpoint's
//! `processor_config.json` ([`PreprocessConfig`]) and its sizing from the
//! data-driven [`multimodal::Profile`], so a new checkpoint of an
//! aspect-ratio-preserving model is a config change. Families whose MAX
//! reference differs in code get their own module (`qwen`, [`minimax`]).
//!
//! # Video
//!
//! A clip is the image path applied per sampled frame (or per temporal
//! group), concatenated with a multi-entry `cu_seqlens`. Frame sampling and
//! clip layout come from [`multimodal`], so they match the router's
//! placeholder runs.

#![warn(missing_docs)]

use std::{error::Error, fmt, time::Duration};

use fast_image_resize::{
    FilterType as FirFilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image as FirImage, ImageRef},
};
use image::imageops::FilterType;
use multimodal::{Profile, VisionConfig, minimax_m3::video::ClipError};
use pil_resample::PilFilter;

mod config;
mod decode;
mod graph;
mod h264_colour;
#[cfg(feature = "hevc")]
mod hevc;
mod hevc_nal;
mod jpeg;
pub mod minimax;
pub mod minimax_h3;
mod pil_resample;
mod qwen;
mod video;
mod yuv_rgb;

pub use config::{PreprocessConfig, Resample};
pub use decode::blank_png;
pub use graph::{
    GraphClip, GraphImage, plan_frame_clip, plan_temporal_patch_clip, plan_whole_clip,
    prepare_graph_image,
};
pub use minimax::{
    M3ClipPlan, M3VisionInputs, M3VisionLaunch, MiniMaxM3Preprocessor, plan_m3_clip,
};
pub use minimax_h3::{H3ImagePreprocessor, H3Keyframes};
pub use qwen::{QwenPreprocessedImage, QwenPreprocessor, QwenVisionInputs};
pub use video::{FrameClipPlan, SampledFrame};

/// Hard cap on a source image's header-declared pixel count, enforced before
/// any pixel buffer is allocated (decompression-bomb guard: a few KiB of
/// encoded bytes can declare a multi-GiB decode).
///
/// 64 mebipixels (8192 x 8192). Sizing rationale: every supported model
/// resizes far below this — gemma4's aspect-ratio-preserving budget tops out
/// at 2520 patches = ~0.65 megapixels, minimax-m3's smart-resize `max_pixels`
/// at 3584^2 = ~12.8 megapixels — so the cap is ~5x the largest model target
/// while still admitting real camera output (a 61-megapixel full-frame photo
/// passes). It bounds the decoder's worst-case pixel buffer (RGBA16, 8 bytes
/// per pixel) to 512 MiB per image. Stricter than MAX's PIL path, which only
/// errors at ~179 megapixels (2x `Image.MAX_IMAGE_PIXELS`). Defined in
/// `multimodal`, whose Inkling layout applies the same cap.
pub const MAX_IMAGE_PIXELS: u64 = multimodal::MAX_IMAGE_PIXELS;

/// Upper bound on the pixels one clip's SAMPLED frames may sum to, checked
/// from container metadata before a single frame is decoded.
///
/// [`MAX_IMAGE_PIXELS`] bounds one frame; nothing bounded their sum. The clip
/// path decodes every sampled frame at source resolution and holds them all
/// before the resize, so the retained set is `sampled * width * height`, not
/// one frame's worth: at Qwen's 768-sample ceiling a 1080p clip retains about
/// 4.8 GB and the per-frame guard alone would permit 144 GiB.
///
/// 8 Gi pixels bounds that retained set to ~24 GB of `RgbImage`. The first
/// value here was 2 Gi, sized around 1080p at the full sample ceiling (1.59
/// Gi); a Video-MMMU pass then rejected 63 of 900 clips, all of them genuine
/// 3840x2160 lectures, which reach 5.93 Gi at 768 samples. 8 Gi admits 4K at
/// that ceiling and still refuses the pathological end. A clip over the bound
/// is rejected rather than sampled more sparsely, because the router has
/// already derived its placeholder runs from its own frame count and the two
/// must agree exactly.
///
/// The retained set is per in-flight clip, so a server's real exposure is this
/// times its request concurrency. That product, not this constant alone, is
/// what has to fit.
///
/// TODO(DISTINF-523): still a ceiling, not a fix, and raising it trades memory
/// for coverage rather than removing the trade. Resizing each frame as it
/// leaves the decoder would make the retained set the POST-resize tensor,
/// which the clip budget already bounds at 25 Mi pixels, and this constant
/// would become unreachable. Revisit when the decoder grows a scaled-output
/// path, or when a resolution beyond 4K is rejected here.
pub const MAX_CLIP_DECODED_PIXELS: u64 = 8 * 1024 * 1024 * 1024;

/// Owned, GPU-free preprocessed inputs for one image.
///
/// The fields are the gemma4 vision tower's inputs, one image's worth; the
/// vision executor concatenates a batch of them into one launch. `patches` is
/// row-major `[num_patches, patch_dim]` bf16 (little-endian, 2 bytes per
/// element).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreprocessedImage {
    /// `[num_patches, patch_dim]` row-major bf16 bytes
    /// (length `num_patches * patch_dim * 2`).
    pub patches: Vec<u8>,
    /// Number of patches (rows of `patches` / `pixel_position_ids`).
    pub num_patches: usize,
    /// Per-patch feature width, `3 * patch_size^2`.
    pub patch_dim: usize,
    /// `[num_patches, 2]` int32 patch `(x, y)` grid positions.
    pub pixel_position_ids: Vec<i32>,
    /// `[num_images + 1]` uint32 cumulative patch counts; `[0, num_patches]`
    /// for the single-image path.
    pub cu_seqlens: Vec<u32>,
    /// `[num_soft_tokens, max_pool_patches]` int32 pooling gather table.
    pub pool_gather_index: Vec<i32>,
    /// Number of pooled output tokens (rows of `pool_gather_index` and of the
    /// tower's output embedding); equals the bound tower's
    /// `VisionConfig::layout(..).token_count`.
    pub num_soft_tokens: usize,
    /// Columns of `pool_gather_index` (max patches contributing to a bin).
    pub max_pool_patches: usize,
    /// Host scalar `max_seq_len` (`num_patches` for the single-image path).
    pub max_seq_len: u32,
    /// Grid width in MERGED (post-pooling) units: the raw patch-grid width
    /// divided by the pooling/merge kernel. `merged_grid_w * merged_grid_h ==
    /// num_soft_tokens`. Merged rather than raw so an M-RoPE consumer cannot
    /// pick up a silent factor-of-`merge` position error; the raw grid is
    /// `merged * merge` when needed.
    pub merged_grid_w: u32,
    /// Grid height in merged units (see `merged_grid_w`).
    pub merged_grid_h: u32,
}

/// Why preprocessing failed.
#[derive(Clone, Debug, PartialEq)]
pub enum PreprocessError {
    /// `processor_config.json` could not be read or parsed, or its geometry
    /// disagrees with the bound model profile.
    Config(String),
    /// The image bytes could not be decoded to pixels.
    Decode(String),
    /// The header-declared dimensions exceed [`MAX_IMAGE_PIXELS`], rejected
    /// before decoding allocates a pixel buffer for them.
    TooLarge(String),
    /// The image dimensions were rejected by the model's layout math.
    Layout(String),
    /// The resampler rejected the source buffer or the resize target.
    Resize(String),
    /// The image format is not supported for preprocessing.
    UnsupportedFormat,
    /// The video container or codec is not supported. Only H.264 in MP4 is
    /// decodable in-engine; anything else is a clean per-request rejection.
    UnsupportedVideoCodec(String),
    /// A MiniMax-M3 clip's container header, timing or layout was refused
    /// before any frame decoded.
    Clip(ClipError),
    /// The server failed to preprocess an item it accepted, such as a
    /// preprocessing graph that did not load or run. A server fault, so the
    /// message names no server path; the server logs the detail.
    Internal(String),
    /// A video decoder or scaler could not be opened or allocated: a fault
    /// of this server's resources or build, not of the clip, so retryable.
    Backend(String),
}

impl fmt::Display for PreprocessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PreprocessError::Config(m) => write!(f, "preprocess config error: {m}"),
            PreprocessError::Decode(m) => write!(f, "image decode error: {m}"),
            PreprocessError::TooLarge(m) => write!(f, "image too large: {m}"),
            PreprocessError::Layout(m) => write!(f, "image layout error: {m}"),
            PreprocessError::Resize(m) => write!(f, "image resize error: {m}"),
            PreprocessError::UnsupportedFormat => f.write_str("unsupported image format"),
            PreprocessError::UnsupportedVideoCodec(m) => {
                write!(f, "unsupported video codec: {m}")
            }
            PreprocessError::Clip(e) => write!(f, "video layout error: {e}"),
            PreprocessError::Internal(m) => write!(f, "internal preprocessing error: {m}"),
            PreprocessError::Backend(m) => write!(f, "video backend error: {m}"),
        }
    }
}

impl Error for PreprocessError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            PreprocessError::Clip(e) => Some(e),
            _ => None,
        }
    }
}

/// The image preprocessor for one bound model and modality.
///
/// Created once at startup with the resolved [`Profile`] and the checkpoint's
/// [`PreprocessConfig`]; `preprocess` is then called per image (or per decoded
/// video frame). Cheap to hold (a `'static` profile reference, the bound
/// modality's tower config, and the pixel config).
pub struct Preprocessor {
    profile: &'static Profile,
    /// The bound modality's tower config: [`Profile::vision`] for stills,
    /// [`Profile::video`] for a clip's sampled frames (a quarter of the image
    /// soft-token budget for gemma4).
    tower: VisionConfig,
    cfg: PreprocessConfig,
}

/// The sizing decision for one image: the resize target and the patch grid it
/// produces. Derived from the MAX-golden [`Profile::image_layout`], so patch
/// counts match the routing layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Plan {
    target_width: u32,
    target_height: u32,
    grid_w: u32,
    grid_h: u32,
    num_patches: usize,
    num_soft_tokens: usize,
}

impl Preprocessor {
    /// Binds the preprocessor to a resolved model profile's IMAGE config and
    /// its pixel config.
    #[must_use]
    pub fn new(profile: &'static Profile, cfg: PreprocessConfig) -> Self {
        Self {
            profile,
            tower: profile.vision(),
            cfg,
        }
    }

    /// Binds the preprocessor to a resolved model profile's VIDEO config, or
    /// `None` for a family that serves no video ([`Profile::video`] is absent),
    /// which the caller turns into a typed rejection.
    #[must_use]
    pub fn new_video(profile: &'static Profile, cfg: PreprocessConfig) -> Option<Self> {
        Some(Self {
            profile,
            tower: profile.video()?,
            cfg,
        })
    }

    /// The bound model's profile, so a holder can read model-level facts (per-
    /// item run ceilings, byte caps) without re-resolving the registry name.
    #[must_use]
    pub fn profile(&self) -> &'static Profile {
        self.profile
    }

    /// Computes the resize target and patch grid for an image, reusing
    /// [`multimodal::image_dimensions`] (the raw header dimensions MAX's PIL
    /// path sees) and the bound tower's [`VisionConfig::layout`] (the
    /// aspect-ratio-preserving sizing, golden-matched to MAX). The resize
    /// target is the patch grid scaled back up by the tower's patch size, so it
    /// is a multiple of `patch_size * pooling` and every pooling bin is full.
    /// The sizing decision for known dimensions, with no header read. Used for
    /// a video frame, whose pixels are already decoded, so it shares the image
    /// path's layout and bomb guard rather than duplicating them.
    fn plan_from_dims(
        &self,
        width: u32,
        height: u32,
        max_long_side: Option<i64>,
    ) -> Result<Plan, PreprocessError> {
        if u64::from(width) * u64::from(height) > MAX_IMAGE_PIXELS {
            return Err(PreprocessError::TooLarge(format!(
                "{width}x{height} declares {} pixels, over the {MAX_IMAGE_PIXELS}-pixel limit",
                u64::from(width) * u64::from(height),
            )));
        }
        // A per-clip config asked for a frame layout is a deployment bug, not
        // the item's fault, so it must not read as a client error.
        let layout = self
            .tower
            .layout(width, height, max_long_side)
            .map_err(|e| match e {
                multimodal::LayoutError::WrongVideoLayoutMode => {
                    PreprocessError::Config(e.to_string())
                }
                e => PreprocessError::Layout(e.to_string()),
            })?;
        let patch_size = self.tower.patch_size;
        Ok(Plan {
            target_width: layout.grid_w * patch_size,
            target_height: layout.grid_h * patch_size,
            grid_w: layout.grid_w,
            grid_h: layout.grid_h,
            num_patches: layout.grid_w as usize * layout.grid_h as usize,
            num_soft_tokens: layout.token_count as usize,
        })
    }

    fn plan(&self, bytes: &[u8], max_long_side: Option<i64>) -> Result<Plan, PreprocessError> {
        let (width, height) = multimodal::image_dimensions(bytes).map_err(|e| match e {
            // A recognized-but-not-allow-listed format (e.g. HEIF/AVIF) is
            // a "route media-blind" signal, distinct from corrupt bytes.
            multimodal::DecodeError::Unsupported => PreprocessError::UnsupportedFormat,
            other => PreprocessError::Decode(other.to_string()),
        })?;
        // Decompression-bomb guard: reject on the header-declared pixel count
        // BEFORE `decode_rgb` allocates buffers for it. The decoder sizes its
        // output from these same header dimensions, so capping them here caps
        // the allocation.
        self.plan_from_dims(width, height, max_long_side)
    }

    /// The resampling filter to resize with for the bound model.
    ///
    /// Parity: MAX's aspect-ratio-preserving path (gemma4) hardcodes bicubic
    /// and ignores the config's `resample`, so this strategy always resizes
    /// bicubic; strategies that honor `resample` (smart-resize towers) use the
    /// configured filter.
    fn resample_filter(&self) -> Result<FilterType, PreprocessError> {
        match self.tower.strategy {
            multimodal::ResizeStrategy::AspectRatioPreserving { .. } => Ok(FilterType::CatmullRom),
            // A clip's frames resample exactly like a smart-resize still:
            // `Qwen3VLVideoProcessor` declares the same BICUBIC default as the
            // image processor and honors a configured override the same way.
            multimodal::ResizeStrategy::SmartResize { .. }
            | multimodal::ResizeStrategy::VideoSmartResize { .. } => to_filter(self.cfg.resample),
            // Muse's Lanczos has no Rust port; the artifact's
            // `vision_preprocess` graph serves it, so refuse.
            multimodal::ResizeStrategy::MuseSmartResize { .. } => Err(PreprocessError::Config(
                "muse smart-resize is served by the artifact's vision_preprocess graph".to_owned(),
            )),
            // Inkling's patches come from its pipeline artifact's
            // `vision_preprocess` graph.
            multimodal::ResizeStrategy::InklingPatchRows { .. } => Err(PreprocessError::Config(
                "inkling patch rows are served by the artifact's vision_preprocess graph"
                    .to_owned(),
            )),
            multimodal::ResizeStrategy::KimiK3Navit { .. } => Err(PreprocessError::Config(
                "Kimi K3 images require the artifact's preprocessing graph".to_owned(),
            )),
            multimodal::ResizeStrategy::Inkling2Blocks => Err(PreprocessError::Config(
                "inkling2 blocks are served by the artifact's preprocessing graph".to_owned(),
            )),
            // GLM-5.3-Flash's Pillow bicubic and pixel-space pad run only in its
            // pipeline artifact's preprocessing graphs.
            multimodal::ResizeStrategy::Glm5NextSmartResize { .. } => Err(PreprocessError::Config(
                "glm5_next smart-resize is served by its artifact's preprocessing graphs"
                    .to_owned(),
            )),
            // DeepSeek-V4.1's Pillow letterbox runs only in its pipeline
            // artifact's preprocessing graph.
            multimodal::ResizeStrategy::DeepseekV41Letterbox { .. } => {
                Err(PreprocessError::Config(
                    "a deepseek-v41 letterbox is served by its artifact's preprocessing graph"
                        .to_owned(),
                ))
            }
        }
    }

    /// Preprocesses one encoded image into patchified bf16 tensor inputs.
    ///
    /// Runs the full pipeline — decode, resize (per the model's strategy),
    /// rescale, normalize, patchify, and build the pooling gather-index —
    /// returning an owned [`PreprocessedImage`] alongside the time the codec
    /// alone took — the `image` crate's decode of the encoded bytes and
    /// nothing after it, so a per-format reading is about the container
    /// rather than the pixel count the rest of the pipeline follows. Out of
    /// band rather than a field on the result, so a construction path that
    /// never ran a codec cannot report a plausible-looking zero.
    /// `max_long_side` is the per-image sizing hint carried through to
    /// [`VisionConfig::layout`] (ignored by strategies that do not use it,
    /// e.g. gemma4).
    ///
    /// # Errors
    ///
    /// - [`PreprocessError::Config`] if the config geometry
    ///   (`patch_size` / `pooling_kernel_size`) disagrees with the bound
    ///   profile, or `do_normalize` is set with an `image_std` entry that is
    ///   zero or non-finite (normalization divides by it).
    /// - [`PreprocessError::UnsupportedFormat`] for a recognized-but-not-
    ///   supported image format.
    /// - [`PreprocessError::TooLarge`] if the header declares more than
    ///   [`MAX_IMAGE_PIXELS`] pixels (rejected before decoding).
    /// - [`PreprocessError::Decode`] if the bytes cannot be decoded.
    /// - [`PreprocessError::Layout`] if the image is rejected by the layout
    ///   math or the final patch grid is not a multiple of the pooling kernel.
    /// - [`PreprocessError::Resize`] if the resampler rejects the image.
    // `num_patches` is bounded by the layout's patch budget (well within u32),
    // so the `as u32` casts below cannot truncate.
    #[allow(clippy::cast_possible_truncation)]
    pub fn preprocess(
        &self,
        bytes: &[u8],
        max_long_side: Option<i64>,
    ) -> Result<(PreprocessedImage, Duration), PreprocessError> {
        let patch_size = self.tower.patch_size;
        let k = self.tower.merge_size;
        // The config's geometry must match the routing profile, or the patch
        // count would silently disagree with the routing layer.
        if self.cfg.patch_size != patch_size || self.cfg.pooling_kernel_size != k {
            return Err(PreprocessError::Config(format!(
                "config geometry (patch_size {}, pooling {}) disagrees with the \
                 {} profile (patch_size {patch_size}, pooling {k})",
                self.cfg.patch_size,
                self.cfg.pooling_kernel_size,
                self.profile.name(),
            )));
        }
        // `do_normalize` divides by `image_std`, so a zero or non-finite std
        // would silently poison every pixel with inf/NaN. Reject it here, once
        // per image, rather than in the per-pixel transform.
        if self.cfg.do_normalize {
            for (c, &s) in self.cfg.image_std.iter().enumerate() {
                if !s.is_finite() || s == 0.0 {
                    return Err(PreprocessError::Config(format!(
                        "image_std[{c}] is {s}; normalization divides by it, so \
                         it must be finite and non-zero",
                    )));
                }
            }
        }

        let plan = self.plan(bytes, max_long_side)?;
        let (decoded, decode_time) = decode_rgb(bytes)?;
        Ok((self.preprocess_decoded(decoded, &plan)?, decode_time))
    }

    /// Patchifies an ALREADY-DECODED RGB image against a plan. Shared by the
    /// image path (which decodes encoded bytes first) and the video path
    /// (whose frames come out of the H.264 decoder), so a frame and an image of
    /// the same size go through byte-identical resize, patchify and pooling.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "patch counts are bounded by the model's patch budget, far below u32::MAX"
    )]
    fn preprocess_decoded(
        &self,
        decoded: image::RgbImage,
        plan: &Plan,
    ) -> Result<PreprocessedImage, PreprocessError> {
        let patch_size = self.tower.patch_size;
        let k = self.tower.merge_size;
        let img = if self.cfg.do_resize {
            resize(
                decoded,
                plan.target_width,
                plan.target_height,
                self.resample_filter()?,
            )?
        } else {
            decoded
        };

        // Derive the grid from the final image (floor division, matching
        // `image_processor.py`'s `h // patch_size`). When resizing ran, this
        // equals the plan grid by construction.
        let grid_w = img.width() / patch_size;
        let grid_h = img.height() / patch_size;
        if grid_w == 0 || grid_h == 0 {
            return Err(PreprocessError::Layout(
                "image is smaller than one patch".to_owned(),
            ));
        }
        // The reference patchify reshapes at exact patch multiples (numpy
        // raises otherwise), so reject non-multiple dims rather than silently
        // crop a trailing partial patch. With resize on this holds by
        // construction (target = grid * patch_size); it can only bite a
        // `do_resize = false` config.
        if !img.width().is_multiple_of(patch_size) || !img.height().is_multiple_of(patch_size) {
            return Err(PreprocessError::Layout(format!(
                "image {}x{} is not a multiple of patch_size {patch_size}",
                img.width(),
                img.height(),
            )));
        }
        // Pooling needs full k x k bins; the layout target guarantees this, but
        // a `do_resize = false` config on an odd size would not.
        if !grid_w.is_multiple_of(k) || !grid_h.is_multiple_of(k) {
            return Err(PreprocessError::Layout(format!(
                "patch grid {grid_w}x{grid_h} is not a multiple of the pooling \
                 kernel {k}",
            )));
        }
        debug_assert!(
            !self.cfg.do_resize || (grid_w == plan.grid_w && grid_h == plan.grid_h),
            "resized grid must match the plan"
        );

        let num_patches = grid_w as usize * grid_h as usize;
        let num_soft_tokens = num_patches / (k as usize * k as usize);

        let (patches, pixel_position_ids) = self.patchify(&img, grid_w, grid_h);
        let (pool_gather_index, max_pool_patches) =
            pool_gather_index(&pixel_position_ids, num_patches, num_soft_tokens, k);

        Ok(PreprocessedImage {
            patches,
            num_patches,
            patch_dim: 3 * (patch_size as usize) * (patch_size as usize),
            pixel_position_ids,
            cu_seqlens: vec![0, num_patches as u32],
            pool_gather_index,
            num_soft_tokens,
            max_pool_patches,
            max_seq_len: num_patches as u32,
            // Exact by the multiple-of-k check above.
            merged_grid_w: grid_w / k,
            merged_grid_h: grid_h / k,
        })
    }

    /// Patchifies a resized RGB image into `[num_patches, patch_dim]` bf16
    /// patch bytes plus `[num_patches, 2]` `(x, y)` position ids.
    ///
    /// Patch order is row-major over the grid (`p = y * grid_w + x`); within a
    /// patch the layout is `(row, col, channel)`, i.e. `3 * patch_size^2` bf16
    /// values, matching `image_processor.py`'s reshape/transpose. Each value is
    /// rescaled (when `do_rescale`) and normalized (when `do_normalize`) before
    /// the bf16 cast.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn patchify(&self, img: &image::RgbImage, grid_w: u32, grid_h: u32) -> (Vec<u8>, Vec<i32>) {
        let patch_size = self.tower.patch_size as usize;
        let patch_dim = 3 * patch_size * patch_size;
        let grid_w = grid_w as usize;
        let grid_h = grid_h as usize;
        let width = img.width() as usize;
        let num_patches = grid_w * grid_h;
        let raw = img.as_raw();

        let mut patches = vec![0u8; num_patches * patch_dim * 2];
        let mut position_ids = vec![0i32; num_patches * 2];

        for py in 0..grid_h {
            for px in 0..grid_w {
                let p = py * grid_w + px;
                position_ids[2 * p] = px as i32;
                position_ids[2 * p + 1] = py as i32;
                let patch_base = p * patch_dim;
                for dy in 0..patch_size {
                    let iy = py * patch_size + dy;
                    for dx in 0..patch_size {
                        let ix = px * patch_size + dx;
                        let pixel = (iy * width + ix) * 3;
                        for c in 0..3 {
                            let mut v = f32::from(raw[pixel + c]);
                            if self.cfg.do_rescale {
                                v *= self.cfg.rescale_factor;
                            }
                            if self.cfg.do_normalize {
                                v = (v - self.cfg.image_mean[c]) / self.cfg.image_std[c];
                            }
                            let within = (dy * patch_size + dx) * 3 + c;
                            let out = (patch_base + within) * 2;
                            let bytes = half::bf16::from_f32(v).to_le_bytes();
                            patches[out] = bytes[0];
                            patches[out + 1] = bytes[1];
                        }
                    }
                }
            }
        }
        (patches, position_ids)
    }
}

/// Decodes encoded image bytes to an 8-bit RGB pixel buffer, matching MAX's
/// `to_rgb` conversion (`qwen2_5vl/nn/qwen_vl_utils.py`, which the gemma4 image
/// processor calls): an RGBA image is flattened onto an opaque white background
/// with its alpha channel as the mask (transparent -> white); other modes
/// convert directly. No EXIF orientation is applied.
///
/// Returns the pixels alongside the time the codec itself took. The window
/// closes at the decode and so excludes the composite below: that
/// loop is per-pixel work, not codec work, and it dominates GIF — fold it in
/// and the per-format number stops being about the format.
pub(crate) fn decode_rgb(bytes: &[u8]) -> Result<(image::RgbImage, Duration), PreprocessError> {
    decode_rgb_with(bytes, decode::decode_image)
}

fn decode_rgb_with(
    bytes: &[u8],
    decode: fn(&[u8]) -> Result<image::DynamicImage, PreprocessError>,
) -> Result<(image::RgbImage, Duration), PreprocessError> {
    let started = std::time::Instant::now();
    let img = decode(bytes)?;
    let decode_time = started.elapsed();
    // MAX only special-cases RGBA (`if pil_image.mode == "RGBA"`), compositing
    // over white; `DynamicImage::to_rgb8` would instead drop alpha and keep the
    // (usually black) under-color, diverging on any transparent image.
    if matches!(
        img.color(),
        image::ColorType::Rgba8 | image::ColorType::Rgba16 | image::ColorType::Rgba32F
    ) {
        Ok((composite_on_white(&img.to_rgba8()), decode_time))
    } else {
        Ok((img.to_rgb8(), decode_time))
    }
}

/// Flattens an RGBA image onto an opaque white background with its alpha as
/// the mask, as MAX's `to_rgb` does for a PIL `RGBA` image.
fn composite_on_white(rgba: &image::RgbaImage) -> image::RgbImage {
    let mut rgb = image::RgbImage::new(rgba.width(), rgba.height());
    for (dst, src) in rgb.pixels_mut().zip(rgba.pixels()) {
        let a = u32::from(src[3]);
        let inv = 255 - a;
        // out = round(c*a/255) + inv, i.e. blend c over a white (255) bg.
        // Bit-exact to Pillow's paste-with-alpha-mask for a white bg (its
        // MULDIV255(255, inv) term is exactly `inv`).
        let blend = |c: u8| u8::try_from((u32::from(c) * a + 255 * inv + 127) / 255).unwrap_or(255);
        *dst = image::Rgb([blend(src[0]), blend(src[1]), blend(src[2])]);
    }
    rgb
}

/// Decoding as Pillow opens the bytes, but compositing onto white only when
/// Pillow opens them as `RGBA` ([`to_rgb_like_pil`]). Compositing every
/// alpha decode would whiten palette, `tRNS` and GIF transparency that MAX
/// keeps.
pub(crate) fn decode_rgb_by_pil_mode(
    bytes: &[u8],
) -> Result<(image::RgbImage, Duration), PreprocessError> {
    let started = std::time::Instant::now();
    let img = decode::decode_image_like_pillow(bytes)?;
    let decode_time = started.elapsed();
    Ok((to_rgb_like_pil(&img, pil_opens_as_rgba(bytes)), decode_time))
}

/// Whether Pillow opens `bytes` as an `RGBA` image, the one mode MAX's
/// `to_rgb` composites over white. A PNG is `RGBA` only for color type 6;
/// its gray, RGB and palette types open as `L`/`LA`, `RGB` or `P` even with a
/// `tRNS` chunk, and a GIF opens as `P`. `to_rgb` sends all of those through
/// `convert("RGB")`, which drops transparency and keeps each pixel's color.
/// Other formats with alpha (WebP, TIFF) open as `RGBA`.
pub(crate) fn pil_opens_as_rgba(bytes: &[u8]) -> bool {
    const PNG_COLOR_TYPE_RGBA: u8 = 6;
    match image::guess_format(bytes) {
        Ok(image::ImageFormat::Png) => {
            png_ihdr(bytes).is_some_and(|ihdr| ihdr.color_type == PNG_COLOR_TYPE_RGBA)
        }
        Ok(image::ImageFormat::Gif) => false,
        _ => true,
    }
}

/// Whether `bytes` are a PNG with 16 bits per sample. Pillow opens one in
/// modes whose conversion to RGB clips or truncates where the `image` crate
/// rescales, so [`decode_rgb_by_pil_mode`]'s pixels are not MAX's; see
/// [`decode_16_bit_png_like_pil`].
pub(crate) fn is_16_bit_png(bytes: &[u8]) -> bool {
    png_ihdr(bytes).is_some_and(|ihdr| ihdr.bit_depth == 16)
}

/// A 16-bit PNG decoded to RGBA8 as Pillow 12 opens it, for the caller to
/// convert as MAX does: gray opens as `I;16`, which converts to 8 bits by
/// clipping each sample to 255; RGB keeps each sample's high byte; gray-alpha
/// and RGBA both open as `RGBA` from their high bytes. Gray and RGB come out
/// opaque, since Pillow leaves their `tRNS` chunk out of the mode.
///
/// The decoded image is consumed by its `into_*` conversion rather than
/// copied by `to_*`, so a 16-bit image near the pixel cap is not held twice.
pub(crate) fn decode_16_bit_png_like_pil(
    bytes: &[u8],
) -> Result<(image::RgbaImage, Duration), PreprocessError> {
    const GRAY: u8 = 0;
    const RGB: u8 = 2;
    const GRAY_ALPHA: u8 = 4;
    const RGBA: u8 = 6;
    let high = |sample: u16| sample.to_be_bytes()[0];
    let started = std::time::Instant::now();
    let img = decode::decode_image_like_pillow(bytes)?;
    let decode_time = started.elapsed();
    let rgba = match png_ihdr(bytes).map(|ihdr| ihdr.color_type) {
        Some(GRAY) => {
            let gray = img.into_luma16();
            image::RgbaImage::from_fn(gray.width(), gray.height(), |x, y| {
                let [sample] = gray.get_pixel(x, y).0;
                let level = u8::try_from(sample).unwrap_or(u8::MAX);
                image::Rgba([level, level, level, u8::MAX])
            })
        }
        Some(RGB) => {
            let rgb = img.into_rgb16();
            image::RgbaImage::from_fn(rgb.width(), rgb.height(), |x, y| {
                let [r, g, b] = rgb.get_pixel(x, y).0.map(high);
                image::Rgba([r, g, b, u8::MAX])
            })
        }
        Some(GRAY_ALPHA) => {
            let la = img.into_luma_alpha16();
            image::RgbaImage::from_fn(la.width(), la.height(), |x, y| {
                let [l, a] = la.get_pixel(x, y).0.map(high);
                image::Rgba([l, l, l, a])
            })
        }
        Some(RGBA) => {
            let rgba = img.into_rgba16();
            image::RgbaImage::from_fn(rgba.width(), rgba.height(), |x, y| {
                image::Rgba(rgba.get_pixel(x, y).0.map(high))
            })
        }
        other => {
            return Err(PreprocessError::Decode(format!(
                "a 16-bit PNG of color type {other:?}, which PNG does not define"
            )));
        }
    };
    Ok((rgba, decode_time))
}

/// A PNG's IHDR sample format.
struct PngIhdr {
    bit_depth: u8,
    color_type: u8,
}

/// `bytes`' IHDR fields, or `None` when they are not a PNG.
fn png_ihdr(bytes: &[u8]) -> Option<PngIhdr> {
    // The IHDR chunk always comes first: the 8-byte signature, its length
    // and type, then width, height, bit depth and color type.
    if image::guess_format(bytes).ok()? != image::ImageFormat::Png || bytes.get(12..16)? != b"IHDR"
    {
        return None;
    }
    Some(PngIhdr {
        bit_depth: *bytes.get(24)?,
        color_type: *bytes.get(25)?,
    })
}

/// `qwen_vl_utils.py` `to_rgb` and `tokenizer.py` `_convert_image_mode`: an
/// `RGBA` image is pasted onto white with its alpha as the mask, and every
/// other mode converts directly. The decoder expands palette and `tRNS`
/// transparency into an alpha channel Pillow would not have, so whether to
/// composite follows the source's Pillow mode, not the decoded color type.
pub(crate) fn to_rgb_like_pil(
    decoded: &image::DynamicImage,
    opens_as_rgba: bool,
) -> image::RgbImage {
    if opens_as_rgba && decoded.color().has_alpha() {
        composite_on_white(&decoded.to_rgba8())
    } else {
        decoded.to_rgb8()
    }
}

/// Maps a [`Resample`] to the filter [`resize`] takes. Bicubic is
/// `CatmullRom`, which names Pillow's fixed-point bicubic there rather than
/// the `image` crate's filter; bilinear is the triangle filter, antialiased
/// on downscale. Lanczos is refused: its int16 taps are torch's, which only
/// the artifact's `vision_preprocess` graph serves.
fn to_filter(resample: Resample) -> Result<FilterType, PreprocessError> {
    match resample {
        Resample::Bilinear => Ok(FilterType::Triangle),
        Resample::Bicubic => Ok(FilterType::CatmullRom),
        Resample::Lanczos => Err(PreprocessError::Config(
            "lanczos resizes only through the artifact's vision_preprocess graph".to_owned(),
        )),
    }
}

/// Resizes an RGB image to `target_width` x `target_height` with `filter`.
///
/// Bicubic resizes as Pillow's `BICUBIC` does, bit for bit, since MAX's
/// processors resize with Pillow; the other filters run `fast_image_resize`.
/// Returns the input unchanged when it is already at the target size, matching
/// MAX's `aspect_ratio_preserving_resize`, which skips the resample in that
/// case rather than round-tripping the pixels through the filter. Takes the
/// image by value so the no-op path hands the buffer straight back instead of
/// cloning a full frame (the caller owns the decoded image and does not need it
/// afterwards).
///
/// # Errors
///
/// Returns [`PreprocessError::Resize`] if the resampler rejects the source
/// buffer or the destination geometry. Both are internal invariants of the
/// caller's [`Plan`], so this is a "cannot happen" path -- but it is a
/// recoverable request-level error, not grounds for taking the process down.
fn resize(
    img: image::RgbImage,
    target_width: u32,
    target_height: u32,
    filter: FilterType,
) -> Result<image::RgbImage, PreprocessError> {
    // The only caller derives the target from a validated Plan (grid *
    // patch_size, at least one full pooling bin), so a zero target is a caller
    // bug; MAX raises on a 0x0 target (processing_utils.py).
    debug_assert!(
        target_width > 0 && target_height > 0,
        "resize target must be non-zero"
    );
    if img.width() == target_width && img.height() == target_height {
        return Ok(img);
    }
    let alg = match filter {
        FilterType::CatmullRom => {
            return Ok(pil_resample::resize(
                &img,
                target_width,
                target_height,
                PilFilter::Bicubic,
            ));
        }
        FilterType::Triangle => ResizeAlg::Convolution(FirFilterType::Bilinear),
        FilterType::Gaussian => ResizeAlg::Convolution(FirFilterType::Gaussian),
        FilterType::Lanczos3 => ResizeAlg::Convolution(FirFilterType::Lanczos3),
        FilterType::Nearest => ResizeAlg::Nearest,
    };
    // SIMD resample via `fast_image_resize`. `Convolution` is the
    // antialiasing path: the filter support scales with the downscale ratio
    // and samples on half-pixel centers, matching Pillow / the `image` crate's
    // `imageops::resize`. `Interpolation` (fixed kernel) and `SuperSampling`
    // are NOT Pillow-equivalent and must not be substituted here.
    // Borrow the source pixels directly: `fast_image_resize` only reads the
    // source, so wrap `img.as_raw()` in an `ImageRef` rather than cloning the
    // whole frame into an owned fir buffer (saves a full-frame memcpy + peak).
    let src = ImageRef::new(img.width(), img.height(), img.as_raw(), PixelType::U8x3)
        .map_err(|e| PreprocessError::Resize(format!("fir source: {e}")))?;
    let mut dst = FirImage::new(target_width, target_height, PixelType::U8x3);
    let mut resizer = Resizer::new();
    resizer
        .resize(&src, &mut dst, &ResizeOptions::new().resize_alg(alg))
        .map_err(|e| {
            PreprocessError::Resize(format!(
                "resize {}x{} -> {target_width}x{target_height}: {e}",
                img.width(),
                img.height(),
            ))
        })?;
    image::RgbImage::from_raw(target_width, target_height, dst.into_vec()).ok_or_else(|| {
        PreprocessError::Resize("fir destination is not a full RGB8 buffer".to_owned())
    })
}

/// Builds the `[num_soft_tokens, max_pool_patches]` pooling gather table.
///
/// A direct port of MAX's `compute_pool_gather_index`
/// (`gemma4/vision_model/pooling.py`) for the single-image path: each patch at
/// grid `(x, y)` pools into bin `(x / k) + (grid_w / k) * (y / k)`; row `o`
/// lists that bin's patch indices, in ascending patch order. `max_pool_patches`
/// is the largest bin occupancy (`k * k` for a full grid); unused slots hold
/// the sentinel `num_patches`, which the tower's pooler maps to an appended
/// zero row so they contribute nothing.
///
/// Returns `(gather_index, max_pool_patches)`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn pool_gather_index(
    position_ids: &[i32],
    num_patches: usize,
    num_soft_tokens: usize,
    k: u32,
) -> (Vec<i32>, usize) {
    let k = k as i32;
    // Largest x grid coordinate present; grid_w == max_x + 1 for a full grid.
    let mut max_x = 0i32;
    for p in 0..num_patches {
        max_x = max_x.max(position_ids[2 * p]);
    }
    let pooled_w = i64::from((max_x + 1) / k);

    // Per patch, the flattened output bin it pools into.
    let mut bins = vec![0usize; num_patches];
    for p in 0..num_patches {
        let x_bin = i64::from(position_ids[2 * p] / k);
        let y_bin = i64::from(position_ids[2 * p + 1] / k);
        bins[p] = (x_bin + pooled_w * y_bin) as usize;
    }

    // Table width is the largest bin occupancy (k*k for a full image grid).
    let mut occupancy = vec![0usize; num_soft_tokens];
    for &b in &bins {
        occupancy[b] += 1;
    }
    let max_pool_patches = occupancy.iter().copied().max().unwrap_or(1).max(1);

    // Fill each bin's row in ascending patch order (the stable grouping MAX's
    // stable argsort produces); leftover slots keep the sentinel.
    let sentinel = num_patches as i32;
    let mut gather = vec![sentinel; num_soft_tokens * max_pool_patches];
    let mut next_slot = vec![0usize; num_soft_tokens];
    for (p, &bin) in bins.iter().enumerate() {
        let slot = next_slot[bin];
        gather[bin * max_pool_patches + slot] = p as i32;
        next_slot[bin] = slot + 1;
    }
    (gather, max_pool_patches)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use image::{ImageFormat, Rgb, RgbImage};

    use super::*;

    /// The orchestrator answers an engine's refusal of an item as the
    /// client's 400 only when its reason starts with one of these texts
    /// (`CLIENT_MEDIA_FAULTS` in `orchestrator-engine`'s `media` module);
    /// change both together.
    #[test]
    fn client_fault_texts_match_what_the_orchestrator_reads() {
        let x = || "x".to_owned();
        for (error, prefix) in [
            (PreprocessError::Decode(x()), "image decode error: "),
            (PreprocessError::TooLarge(x()), "image too large: "),
            (PreprocessError::Layout(x()), "image layout error: "),
            (PreprocessError::Resize(x()), "image resize error: "),
            (
                PreprocessError::UnsupportedFormat,
                "unsupported image format",
            ),
            (
                PreprocessError::UnsupportedVideoCodec(x()),
                "unsupported video codec: ",
            ),
            (
                PreprocessError::Clip(ClipError::FpsExceedsNative {
                    fps: 2.0,
                    native_fps: 1.0,
                }),
                "video layout error: ",
            ),
        ] {
            assert!(error.to_string().starts_with(prefix), "{error}");
        }
    }

    /// Encodes a solid-color RGB image of the given size to PNG bytes.
    fn png_bytes(width: u32, height: u32, color: [u8; 3]) -> Vec<u8> {
        let img = RgbImage::from_pixel(width, height, Rgb(color));
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();
        buf.into_inner()
    }

    fn gemma4() -> Preprocessor {
        let cfg: PreprocessConfig = serde_json::from_str("{}").unwrap();
        Preprocessor::new(multimodal::profile("gemma4").unwrap(), cfg)
    }

    #[test]
    fn decodes_png_to_rgb() {
        let bytes = png_bytes(4, 3, [10, 20, 30]);
        let (img, _) = decode_rgb(&bytes).unwrap();
        assert_eq!(img.dimensions(), (4, 3));
        assert_eq!(*img.get_pixel(0, 0), Rgb([10, 20, 30]));
        assert_eq!(*img.get_pixel(3, 2), Rgb([10, 20, 30]));
    }

    #[test]
    fn decode_rejects_non_image_bytes() {
        let err = decode_rgb(b"not an image").unwrap_err();
        assert!(matches!(err, PreprocessError::Decode(_)));
    }

    #[test]
    fn decode_flattens_rgba_onto_white_like_max_to_rgb() {
        // Regression: MAX's `to_rgb` (qwen_vl_utils.py) composites an RGBA image
        // onto a WHITE background with alpha as mask; `to_rgb8` alone would drop
        // alpha and keep the (black) under-color, turning every transparent
        // pixel black and diverging from MAX on any transparent image.
        use image::RgbaImage;
        let mut rgba = RgbaImage::new(2, 1);
        // Fully transparent pixel with black under-color -> must become white.
        rgba.put_pixel(0, 0, image::Rgba([0, 0, 0, 0]));
        // Fully opaque colored pixel -> must pass through unchanged.
        rgba.put_pixel(1, 0, image::Rgba([200, 100, 50, 255]));
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(rgba)
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();

        let (img, _) = decode_rgb(&buf.into_inner()).unwrap();
        assert_eq!(
            *img.get_pixel(0, 0),
            Rgb([255, 255, 255]),
            "transparent -> white"
        );
        assert_eq!(
            *img.get_pixel(1, 0),
            Rgb([200, 100, 50]),
            "opaque passes through"
        );
    }

    #[test]
    fn decode_blends_semi_transparent_over_white() {
        // A 50%-alpha colored pixel over white, matching Pillow's
        // paste-with-alpha-mask (out = round(c*a/255) + (255-a)). A colored
        // (not black) source exercises the per-channel round(c*a/255) term, not
        // just the background term.
        use image::RgbaImage;
        let mut rgba = RgbaImage::new(1, 1);
        rgba.put_pixel(0, 0, image::Rgba([200, 40, 0, 128]));
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(rgba)
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();
        let (img, _) = decode_rgb(&buf.into_inner()).unwrap();
        // inv = 255 - 128 = 127; per channel round(c*128/255) + 127:
        // r: round(200*128/255)=100 -> 227; g: round(40*128/255)=20 -> 147; b: 127.
        assert_eq!(*img.get_pixel(0, 0), Rgb([227, 147, 127]));
    }

    #[test]
    fn plan_matches_the_canonical_gemma4_448_case() {
        // 448x448 -> grid 48x48 -> target 768x768 -> 2304 patches -> 256 soft
        // tokens (the golden case pinned in multimodal's layout tests).
        let bytes = png_bytes(448, 448, [0, 0, 0]);
        let plan = gemma4().plan(&bytes, None).unwrap();
        assert_eq!(
            plan,
            Plan {
                target_width: 768,
                target_height: 768,
                grid_w: 48,
                grid_h: 48,
                num_patches: 2304,
                num_soft_tokens: 256,
            }
        );
    }

    #[test]
    fn plan_preserves_aspect_ratio_and_keeps_grid_a_multiple_of_pooling() {
        // A non-square image: the grid must stay a multiple of pooling (3) on
        // both axes so every pooling bin is full.
        let bytes = png_bytes(800, 600, [0, 0, 0]);
        let plan = gemma4().plan(&bytes, None).unwrap();
        assert_eq!(plan.grid_w % 3, 0);
        assert_eq!(plan.grid_h % 3, 0);
        assert_eq!(plan.target_width, plan.grid_w * 16);
        assert_eq!(plan.target_height, plan.grid_h * 16);
        assert_eq!(
            plan.num_patches,
            plan.grid_w as usize * plan.grid_h as usize
        );
        assert_eq!(plan.num_soft_tokens, plan.num_patches / 9);
    }

    #[test]
    fn plan_rejects_undecodable_dimensions() {
        let err = gemma4().plan(b"not an image", None).unwrap_err();
        assert!(matches!(err, PreprocessError::Decode(_)));
    }

    /// A header-only PNG (signature + IHDR, no pixel data) declaring the given
    /// dimensions: the shape of a decompression bomb — a few dozen bytes that
    /// promise an arbitrarily large decode.
    fn png_header_only(w: u32, h: u32) -> Vec<u8> {
        let mut v = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        v.extend_from_slice(&[0, 0, 0, 13]); // IHDR length
        v.extend_from_slice(b"IHDR");
        v.extend_from_slice(&w.to_be_bytes());
        v.extend_from_slice(&h.to_be_bytes());
        // bit depth, color type, compression, filter, interlace
        v.extend_from_slice(&[8, 2, 0, 0, 0]);
        v.extend_from_slice(&[0, 0, 0, 0]); // CRC (not read by imagesize)
        v
    }

    #[test]
    fn preprocess_rejects_bomb_dimensions_before_decoding() {
        // 20000x20000 declares 400 MPx (~1.2 GiB RGB8) in a 33-byte payload.
        // Both plan and preprocess must reject it as TooLarge — NOT Decode,
        // which is what the truncated pixel data would produce if the decoder
        // ran, proving the rejection happens before any decode allocation.
        let bomb = png_header_only(20_000, 20_000);
        let err = gemma4().plan(&bomb, None).unwrap_err();
        assert!(matches!(err, PreprocessError::TooLarge(_)), "{err:?}");
        let err = gemma4().preprocess(&bomb, None).unwrap_err();
        assert!(matches!(err, PreprocessError::TooLarge(_)), "{err:?}");
        assert!(err.to_string().contains("20000x20000"), "{err}");
    }

    #[test]
    fn plan_accepts_camera_sized_dimensions_under_the_pixel_cap() {
        // 8000x6000 (48 MPx) is real camera output and under MAX_IMAGE_PIXELS;
        // the plan (header-only, no decode) must still size it normally.
        let plan = gemma4().plan(&png_header_only(8_000, 6_000), None).unwrap();
        assert!(plan.num_patches > 0);
    }

    #[test]
    fn resample_maps_to_image_filters() {
        assert!(matches!(
            to_filter(Resample::Bicubic),
            Ok(FilterType::CatmullRom)
        ));
        assert!(matches!(
            to_filter(Resample::Bilinear),
            Ok(FilterType::Triangle)
        ));
        assert!(matches!(
            to_filter(Resample::Lanczos),
            Err(PreprocessError::Config(_))
        ));
    }

    #[test]
    fn gemma4_forces_bicubic_regardless_of_config() {
        // MAX's aspect-ratio-preserving path ignores `resample` and always
        // resizes bicubic; even a config asking for bilinear must resolve to
        // Catmull-Rom for gemma4.
        let cfg: PreprocessConfig = serde_json::from_str(r#"{"resample": "bilinear"}"#).unwrap();
        let p = Preprocessor::new(multimodal::profile("gemma4").unwrap(), cfg);
        assert!(matches!(p.resample_filter(), Ok(FilterType::CatmullRom)));
    }

    #[test]
    fn smart_resize_model_honors_configured_resample() {
        // MiniMax-M3 uses smart-resize, which honors the config filter.
        let cfg: PreprocessConfig = serde_json::from_str(r#"{"resample": "bilinear"}"#).unwrap();
        let p = Preprocessor::new(multimodal::profile("minimax-m3").unwrap(), cfg);
        assert!(matches!(p.resample_filter(), Ok(FilterType::Triangle)));
    }

    #[test]
    fn smart_resize_model_refuses_lanczos() {
        // A non-muse checkpoint asking for Lanczos fails the request instead
        // of panicking: no Rust preprocessor carries torch's taps.
        let cfg: PreprocessConfig = serde_json::from_str(r#"{"resample": "lanczos"}"#).unwrap();
        let p = Preprocessor::new(multimodal::profile("minimax-m3").unwrap(), cfg);
        assert!(matches!(
            p.resample_filter(),
            Err(PreprocessError::Config(_))
        ));
    }

    #[test]
    fn resize_reaches_the_target_dimensions() {
        let img = RgbImage::from_pixel(100, 60, Rgb([40, 80, 120]));
        let out = resize(img, 48, 48, FilterType::CatmullRom).unwrap();
        assert_eq!(out.dimensions(), (48, 48));
        // A solid-color image stays that color under any resample.
        assert_eq!(*out.get_pixel(0, 0), Rgb([40, 80, 120]));
        assert_eq!(*out.get_pixel(47, 47), Rgb([40, 80, 120]));
    }

    #[test]
    fn downscale_antialiases_rather_than_point_samples() {
        // A 2x2 black/white checkerboard downscaled to 1x1. An antialiasing
        // filter blends the four pixels toward mid-gray; a nearest/point
        // filter would pick a single corner (0 or 255). This locks in the
        // reason for choosing Catmull-Rom over a cheap point sample.
        let mut img = RgbImage::new(2, 2);
        img.put_pixel(0, 0, Rgb([255, 255, 255]));
        img.put_pixel(1, 0, Rgb([0, 0, 0]));
        img.put_pixel(0, 1, Rgb([0, 0, 0]));
        img.put_pixel(1, 1, Rgb([255, 255, 255]));
        let out = resize(img.clone(), 1, 1, FilterType::CatmullRom).unwrap();
        let v = out.get_pixel(0, 0).0;
        // Symmetric input -> equal channels, blended well away from 0/255.
        assert_eq!(v[0], v[1]);
        assert_eq!(v[1], v[2]);
        assert!(
            (64..=191).contains(&v[0]),
            "expected a blended mid value, got {}",
            v[0]
        );
        // A nearest filter on the same input point-samples a corner (0 or 255).
        let nearest = resize(img, 1, 1, FilterType::Nearest)
            .unwrap()
            .get_pixel(0, 0)
            .0[0];
        assert!(nearest == 0 || nearest == 255);
    }

    #[test]
    #[allow(clippy::cast_possible_truncation)] // 16x8 gradient stays within u8.
    fn resize_is_a_no_op_at_the_target_size() {
        // At the target size MAX returns the image unchanged; a full-frame
        // gradient must survive byte-identically (no filter round-trip).
        let img = RgbImage::from_fn(16, 8, |x, y| Rgb([(x * 8) as u8, (y * 16) as u8, 0]));
        let out = resize(img.clone(), 16, 8, FilterType::CatmullRom).unwrap();
        assert_eq!(out, img);
    }

    #[test]
    fn resize_error_renders_its_own_message() {
        // `fast_image_resize` can only reject a buffer/geometry the caller's
        // validated `Plan` rules out, so the variant is not reachable through
        // `resize` here; pin its Display so a real resampler failure surfaces
        // as a recoverable resize error rather than a process-killing panic.
        assert_eq!(
            PreprocessError::Resize("fir source: bad".to_owned()).to_string(),
            "image resize error: fir source: bad"
        );
    }

    #[test]
    fn plan_maps_unsupported_format_to_unsupported_variant() {
        // A minimal ISOBMFF ftyp box with the avif brand: recognized by the
        // dimension reader but off its allow-list, so it must surface as
        // UnsupportedFormat (route media-blind), not Decode.
        let mut avif = vec![0, 0, 0, 0x18]; // ftyp box size = 24
        avif.extend_from_slice(b"ftyp");
        avif.extend_from_slice(b"avif"); // major brand
        avif.extend_from_slice(&[0, 0, 0, 0]); // minor version
        avif.extend_from_slice(b"avifmif1"); // compatible brands padding
        let err = gemma4().plan(&avif, None).unwrap_err();
        assert!(matches!(err, PreprocessError::UnsupportedFormat));
    }

    /// Row-major `(x, y)` position ids for a `grid_w` x `grid_h` patch grid,
    /// the same order `patchify` emits.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn grid_position_ids(grid_w: usize, grid_h: usize) -> Vec<i32> {
        let mut ids = vec![0i32; grid_w * grid_h * 2];
        for y in 0..grid_h {
            for x in 0..grid_w {
                let p = y * grid_w + x;
                ids[2 * p] = x as i32;
                ids[2 * p + 1] = y as i32;
            }
        }
        ids
    }

    #[test]
    fn pool_gather_index_matches_hand_computed_6x6_grid() {
        // 6x6 grid, k=3 -> pooled 2x2 -> 4 bins of 9 patches each. Each bin
        // lists its 3x3 block of patch indices in row-major (ascending) order.
        // Hand-verified against compute_pool_gather_index (pooling.py).
        let pos = grid_position_ids(6, 6);
        let (gather, max_pool) = pool_gather_index(&pos, 36, 4, 3);
        assert_eq!(max_pool, 9);
        #[rustfmt::skip]
        let expected: Vec<i32> = vec![
            0, 1, 2, 6, 7, 8, 12, 13, 14,        // bin (0,0)
            3, 4, 5, 9, 10, 11, 15, 16, 17,      // bin (1,0)
            18, 19, 20, 24, 25, 26, 30, 31, 32,  // bin (0,1)
            21, 22, 23, 27, 28, 29, 33, 34, 35,  // bin (1,1)
        ];
        assert_eq!(gather, expected);
    }

    #[test]
    fn preprocess_gemma4_448_shapes_and_layout() {
        // 448x448 -> resize 768x768 -> grid 48x48 -> 2304 patches, 256 soft
        // tokens, patch_dim 768, pooling 3x3 (max_pool 9).
        let (out, _) = gemma4()
            .preprocess(&png_bytes(448, 448, [255, 255, 255]), None)
            .unwrap();
        assert_eq!(out.num_patches, 2304);
        assert_eq!(out.patch_dim, 768);
        assert_eq!(out.num_soft_tokens, 256);
        assert_eq!(out.max_pool_patches, 9);
        assert_eq!(out.cu_seqlens, vec![0, 2304]);
        assert_eq!(out.max_seq_len, 2304);

        // Position ids: p0 = (0,0), p1 = (1,0), and the first patch of grid
        // row 1 (p=48) = (0,1).
        assert_eq!(&out.pixel_position_ids[0..4], &[0, 0, 1, 0]);
        assert_eq!(&out.pixel_position_ids[96..98], &[0, 1]);

        // Gather bin 0 = the top-left 3x3 block of the 48-wide grid.
        assert_eq!(
            &out.pool_gather_index[0..9],
            &[0, 1, 2, 48, 49, 50, 96, 97, 98]
        );

        // Solid white, rescale 1/255, no normalize -> every bf16 value is 1.0.
        let one = half::bf16::from_f32(1.0).to_le_bytes();
        assert_eq!(out.patches.len(), 2304 * 768 * 2);
        assert!(out.patches.as_chunks::<2>().0.iter().all(|c| *c == one));
    }

    /// The codec window is real and is strictly inside the whole preprocess:
    /// a decode that measured zero would mean the timer never ran, and one
    /// that filled the whole call would mean it swallowed the resize and
    /// patchify it exists to exclude.
    #[test]
    fn decode_ns_measures_the_codec_and_only_the_codec() {
        let bytes = png_bytes(800, 600, [30, 60, 90]);
        let started = std::time::Instant::now();
        let (_out, decode_time) = gemma4().preprocess(&bytes, None).unwrap();
        let whole_call = started.elapsed();
        assert!(
            decode_time > std::time::Duration::ZERO,
            "the codec cannot take zero time"
        );
        assert!(
            decode_time < whole_call,
            "decode {decode_time:?} must be a proper part of the {whole_call:?} call",
        );
    }

    #[test]
    fn preprocessed_image_is_self_consistent() {
        // The invariants the vision executor's `validate_image_input`
        // asserts, checked here on a non-square image.
        let (out, _) = gemma4()
            .preprocess(&png_bytes(800, 600, [30, 60, 90]), None)
            .unwrap();
        assert_eq!(out.patches.len(), out.num_patches * out.patch_dim * 2);
        assert_eq!(out.pixel_position_ids.len(), out.num_patches * 2);
        assert_eq!(
            out.pool_gather_index.len(),
            out.num_soft_tokens * out.max_pool_patches
        );
        assert_eq!(out.cu_seqlens.len(), 2);
        assert_eq!(out.cu_seqlens[0], 0);
        assert_eq!(out.cu_seqlens[1] as usize, out.num_patches);
        assert_eq!(out.max_seq_len as usize, out.num_patches);
        assert_eq!(out.num_soft_tokens, out.num_patches / 9);
        assert_eq!(out.patch_dim, 768);
    }

    #[test]
    fn preprocess_applies_rescale_and_normalize() {
        // do_normalize with mean/std 0.5: value = (pixel/255 - 0.5) / 0.5.
        let cfg: PreprocessConfig = serde_json::from_str(
            r#"{"do_normalize": true, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}"#,
        )
        .unwrap();
        let p = Preprocessor::new(multimodal::profile("gemma4").unwrap(), cfg);
        let (out, _) = p
            .preprocess(&png_bytes(448, 448, [128, 128, 128]), None)
            .unwrap();
        // Mirror the production arithmetic exactly: rescale is a multiply by
        // the f32 reciprocal 1/255, not a division.
        let rescaled = 128.0_f32 * (1.0 / 255.0);
        let expected = half::bf16::from_f32((rescaled - 0.5) / 0.5).to_le_bytes();
        assert!(
            out.patches
                .as_chunks::<2>()
                .0
                .iter()
                .all(|c| *c == expected)
        );
    }

    #[test]
    fn preprocess_without_rescale_uses_raw_pixel_values() {
        let cfg: PreprocessConfig = serde_json::from_str(r#"{"do_rescale": false}"#).unwrap();
        let p = Preprocessor::new(multimodal::profile("gemma4").unwrap(), cfg);
        let (out, _) = p.preprocess(&png_bytes(448, 448, [2, 2, 2]), None).unwrap();
        let expected = half::bf16::from_f32(2.0).to_le_bytes();
        assert!(
            out.patches
                .as_chunks::<2>()
                .0
                .iter()
                .all(|c| *c == expected)
        );
    }

    #[test]
    fn preprocess_without_resize_patchifies_the_decoded_image() {
        // do_resize off: the 96x96 image (a multiple of patch*pooling = 48) is
        // patchified at its decoded size (grid 6x6), not the layout target.
        let cfg: PreprocessConfig = serde_json::from_str(r#"{"do_resize": false}"#).unwrap();
        let p = Preprocessor::new(multimodal::profile("gemma4").unwrap(), cfg);
        let (out, _) = p
            .preprocess(&png_bytes(96, 96, [255, 255, 255]), None)
            .unwrap();
        assert_eq!(out.num_patches, 36);
        assert_eq!(out.num_soft_tokens, 4);
        assert_eq!(out.max_pool_patches, 9);
    }

    #[test]
    fn preprocess_without_resize_rejects_non_patch_multiple_dims() {
        // do_resize off on a size that is not a patch multiple: the reference's
        // numpy reshape would raise, so we reject rather than silently crop.
        let cfg: PreprocessConfig = serde_json::from_str(r#"{"do_resize": false}"#).unwrap();
        let p = Preprocessor::new(multimodal::profile("gemma4").unwrap(), cfg);
        let err = p
            .preprocess(&png_bytes(100, 100, [0, 0, 0]), None)
            .unwrap_err();
        assert!(matches!(err, PreprocessError::Layout(_)));
    }

    #[test]
    fn preprocess_rejects_config_geometry_mismatch() {
        // A config whose patch_size disagrees with the routing profile must be
        // rejected, not silently produce a mismatched patch count.
        let cfg: PreprocessConfig = serde_json::from_str(r#"{"patch_size": 14}"#).unwrap();
        let p = Preprocessor::new(multimodal::profile("gemma4").unwrap(), cfg);
        let err = p
            .preprocess(&png_bytes(448, 448, [0, 0, 0]), None)
            .unwrap_err();
        assert!(matches!(err, PreprocessError::Config(_)));
    }

    #[test]
    fn preprocess_rejects_zero_or_non_finite_image_std() {
        // Normalization divides by `image_std`; a zero or non-finite entry
        // would silently produce inf/NaN bf16 for every pixel, so it must be a
        // config error rather than a poisoned tensor. `1e39` overflows f32 to
        // inf, the shape a hand-edited processor_config.json can take.
        for std in ["[0.0, 0.5, 0.5]", "[0.5, 1e39, 0.5]"] {
            let cfg: PreprocessConfig =
                serde_json::from_str(&format!(r#"{{"do_normalize": true, "image_std": {std}}}"#))
                    .unwrap();
            let p = Preprocessor::new(multimodal::profile("gemma4").unwrap(), cfg);
            let err = p
                .preprocess(&png_bytes(448, 448, [128, 128, 128]), None)
                .unwrap_err();
            assert!(
                matches!(err, PreprocessError::Config(_)),
                "image_std {std} must be a config error, got {err:?}"
            );
        }
        // The same std without `do_normalize` is never divided by, so it stays
        // acceptable.
        let cfg: PreprocessConfig =
            serde_json::from_str(r#"{"image_std": [0.0, 0.0, 0.0]}"#).unwrap();
        let p = Preprocessor::new(multimodal::profile("gemma4").unwrap(), cfg);
        assert!(p.preprocess(&png_bytes(448, 448, [1, 2, 3]), None).is_ok());
    }

    /// The allow-list is enforced in one direction at compile time:
    /// `multimodal::image_format` matches its own enum exhaustively, so a
    /// seventh domain variant cannot be added without a label. The other
    /// direction is silent — enabling another `image` decoder feature in this
    /// crate's Cargo.toml without widening `multimodal`'s list leaves the
    /// format refused at the header gate, the new codec dead, and every
    /// existing test (`preprocess_propagates_unsupported_format` included)
    /// still passing. Reading the `image` crate's own feature cfgs closes it.
    #[test]
    fn the_enabled_image_decoders_are_exactly_multimodals_allow_list() {
        let mut enabled: Vec<String> = image::ImageFormat::all()
            .filter(image::ImageFormat::reading_enabled)
            .map(|format| format!("{format:?}"))
            .collect();
        enabled.sort_unstable();
        assert_eq!(
            enabled,
            ["Bmp", "Gif", "Jpeg", "Png", "Tiff", "WebP"],
            "the decoders this build enables must be exactly the formats \
             multimodal::image_format admits: a decoder without a label is \
             dead code, and a label without a decoder rejects a format we \
             claim to serve"
        );
    }

    #[test]
    fn preprocess_propagates_unsupported_format() {
        let mut avif = vec![0, 0, 0, 0x18];
        avif.extend_from_slice(b"ftyp");
        avif.extend_from_slice(b"avif");
        avif.extend_from_slice(&[0, 0, 0, 0]);
        avif.extend_from_slice(b"avifmif1");
        let err = gemma4().preprocess(&avif, None).unwrap_err();
        assert!(matches!(err, PreprocessError::UnsupportedFormat));
    }

    /// Deterministic synthetic RGB image for the resize-parity harness.
    ///
    /// Two per-axis gradients whose phase flips every 16 px (a mid-frequency
    /// checkerboard of gradient tiles), giving both smooth regions and hard
    /// tile edges to stress antialiasing. Pure integer ops so a Python
    /// reference can regenerate identical pixels. Documented in
    /// `parity/README.md`; keep the two in sync.
    #[allow(clippy::cast_possible_truncation)]
    fn synth_image(w: u32, h: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let gx = (x * 255) / (w - 1).max(1);
            let gy = (y * 255) / (h - 1).max(1);
            // floor((gx + gy) / 2); the Python reference uses `(gx + gy) // 2`.
            let avg = u32::midpoint(gx, gy);
            if (x / 16 + y / 16) & 1 == 0 {
                Rgb([gx as u8, gy as u8, avg as u8])
            } else {
                Rgb([(255 - gx) as u8, (255 - gy) as u8, (255 - avg) as u8])
            }
        })
    }

    /// Resize-parity dump: writes the Rust bicubic resize output for a fixed
    /// set of gemma4 cases to `$VP_PARITY_OUT` (default `resize_parity.bin`),
    /// for the Python PIL-BICUBIC reference to diff. See `parity/README.md`.
    /// Ignored in normal runs; drive with:
    /// `VP_PARITY_OUT=/tmp/rp.bin cargo test -p vision-preprocess \
    ///  dump_resize_parity -- --ignored --nocapture`.
    #[test]
    #[ignore = "on-demand resize-parity dump for b200; set VP_PARITY_OUT"]
    #[allow(clippy::cast_possible_truncation)]
    fn dump_resize_parity() {
        let out = std::env::var("VP_PARITY_OUT").unwrap_or_else(|_| "resize_parity.bin".to_owned());
        let profile = multimodal::profile("gemma4").unwrap();
        // Heavy downscale, moderate downscale, portrait downscale, upscale.
        let cases: [(u32, u32); 4] = [(3000, 2000), (1500, 1500), (768, 1024), (96, 96)];

        let mut buf = Vec::new();
        buf.extend_from_slice(b"VPRP");
        buf.extend_from_slice(&1u32.to_le_bytes()); // format version
        buf.extend_from_slice(&(cases.len() as u32).to_le_bytes());
        for (w, h) in cases {
            let layout = profile.image_layout(w, h, None).unwrap();
            let patch = profile.vision().patch_size;
            let (tw, th) = (layout.grid_w * patch, layout.grid_h * patch);
            let resized = resize(synth_image(w, h), tw, th, FilterType::CatmullRom).unwrap();
            for v in [w, h, tw, th] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf.extend_from_slice(resized.as_raw());
        }
        std::fs::write(&out, &buf).unwrap();
        eprintln!("wrote {} resize-parity cases to {out}", cases.len());
    }

    /// Dumps the full `PreprocessedImage` (the tower's `VisionInputs`) for a
    /// real image via the CURRENT production resize, for the downstream tower
    /// cos-dist check on the GPU box: feed these `pixel_values` and PIL's
    /// through the gemma4 vision MEF and compare output-embedding cos-dist (the
    /// ground-truth logit-parity bar, vs the cheap pixel proxy). Only the
    /// `patches` differ between the Rust and PIL paths (identical sizing =>
    /// identical position ids / gather), so the PIL run can reuse everything
    /// here except the patch bytes. See `parity/README.md`. Drive with:
    /// `VP_PATCHES_IMAGE=/abs/real.png VP_PATCHES_OUT=/tmp/px.bin \
    ///  cargo test -p vision-preprocess dump_preprocess_patches -- --ignored --nocapture`.
    #[test]
    #[ignore = "on-demand preprocess dump for the tower cos-dist check; set VP_PATCHES_IMAGE"]
    #[allow(clippy::cast_possible_truncation)]
    fn dump_preprocess_patches() {
        let img_path =
            std::env::var("VP_PATCHES_IMAGE").expect("set VP_PATCHES_IMAGE to a real image path");
        let out =
            std::env::var("VP_PATCHES_OUT").unwrap_or_else(|_| "preprocess_patches.bin".to_owned());
        let bytes = std::fs::read(&img_path).unwrap();
        let (p, _) = gemma4().preprocess(&bytes, None).unwrap();

        // magic | version | num_patches | patch_dim | num_soft | max_pool |
        // max_seq_len | cu_len, then patches (bf16 LE), pixel_position_ids
        // (i32 LE), cu_seqlens (u32 LE), pool_gather_index (i32 LE).
        let mut buf = Vec::new();
        buf.extend_from_slice(b"VPPX");
        buf.extend_from_slice(&1u32.to_le_bytes());
        for v in [
            p.num_patches as u32,
            p.patch_dim as u32,
            p.num_soft_tokens as u32,
            p.max_pool_patches as u32,
            p.max_seq_len,
            p.cu_seqlens.len() as u32,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&p.patches);
        for &v in &p.pixel_position_ids {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &p.cu_seqlens {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &p.pool_gather_index {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&out, &buf).unwrap();
        eprintln!(
            "wrote preprocess patches ({} patches x patch_dim {}, {} soft tokens) to {out}",
            p.num_patches, p.patch_dim, p.num_soft_tokens
        );

        // Optional: also dump the post-resize RGB plane (pre-patchify), so the
        // tower cos-dist driver can prove its host-side rescale+patchify
        // byte-matches this crate's before it swaps in PIL-resize patches. The
        // driver feeds this RGB through its own patchify and asserts equality
        // with the VPPX `patches` above; only then is a PIL-vs-Rust cos-dist
        // attributable to the resample alone. Purely additive; the
        // VPPX format is unchanged.
        if let Ok(rgb_out) = std::env::var("VP_PATCHES_RGB_OUT") {
            let pre = gemma4();
            let plan = pre.plan(&bytes, None).unwrap();
            let (decoded, _) = decode_rgb(&bytes).unwrap();
            // Optional: dump the PRE-resize decoded RGB (magic "VPDC") as raw
            // material for an ad-hoc decode-vs-resize investigation: PIL-resize
            // THIS exact decode and compare it to `resized` below (the
            // image-crate resize of the same decode). Nothing consumes it yet —
            // `parity/tower_cos_dist.py` reads only VPPX + VPRG — so wiring it
            // into the driver is still to be done.
            if let Ok(dec_out) = std::env::var("VP_PATCHES_DECODE_OUT") {
                let mut dbuf = Vec::new();
                dbuf.extend_from_slice(b"VPDC");
                dbuf.extend_from_slice(&1u32.to_le_bytes());
                dbuf.extend_from_slice(&decoded.width().to_le_bytes());
                dbuf.extend_from_slice(&decoded.height().to_le_bytes());
                dbuf.extend_from_slice(decoded.as_raw());
                std::fs::write(&dec_out, &dbuf).unwrap();
                eprintln!(
                    "wrote decoded RGB ({}x{}) to {dec_out}",
                    decoded.width(),
                    decoded.height()
                );
            }
            let resized = if pre.cfg.do_resize {
                resize(
                    decoded,
                    plan.target_width,
                    plan.target_height,
                    pre.resample_filter().unwrap(),
                )
                .unwrap()
            } else {
                decoded
            };
            // magic "VPRG" | version=1 | width u32 | height u32 | rgb w*h*3 u8.
            let mut rbuf = Vec::new();
            rbuf.extend_from_slice(b"VPRG");
            rbuf.extend_from_slice(&1u32.to_le_bytes());
            rbuf.extend_from_slice(&resized.width().to_le_bytes());
            rbuf.extend_from_slice(&resized.height().to_le_bytes());
            rbuf.extend_from_slice(resized.as_raw());
            std::fs::write(&rgb_out, &rbuf).unwrap();
            eprintln!(
                "wrote resized RGB ({}x{}) to {rgb_out}",
                resized.width(),
                resized.height()
            );
        }
    }
}
