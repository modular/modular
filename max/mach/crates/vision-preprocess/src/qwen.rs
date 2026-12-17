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
//! Qwen3.5 vision-encoder input preparation: encoded image bytes in, the
//! `qwen3_5_vision` graph's host-side inputs out.
//!
//! A faithful CPU port of MAX's qwen3vl preprocessing:
//! `qwen3vl_moe/tokenizer.py` (`qwen3vl_image_preprocessing`, the
//! `VisionEncodingData` assembly) over `qwen2_5vl/nn/qwen_vl_utils.py`'s
//! `smart_resize`, plus `qwen2_5vl/nn/data_processing.py`
//! (`mrope_pos_ids_3d`) and `qwen3vl_moe/data_processing.py`
//! (`get_bilinear_interpolation_weights_and_indices`, `get_seqlens`). The
//! sizing decision reuses [`multimodal`]'s `qwen3_5` profile so patch counts
//! match the routing layer, exactly as the gemma4 path does.
//!
//! This is deliberately NOT [`PreprocessedImage`](crate::PreprocessedImage):
//! `qwen3_5` is a dynamic-resolution `NaViT` tower whose graph contract (fp32
//! `pixel_values` with a temporal axis, bilinear position-embedding
//! interpolation tables, merge-shuffled position ids, int64 `grid_thw`) shares
//! nothing with gemma4's bf16 patches + pooling gather table; bolting its
//! fields onto the gemma4 struct would leave both towers carrying dead fields
//! the other can never fill. Goldens: `testdata/qwen/goldens.json`, generated
//! by `parity/qwen_goldens_reference.py` from the MAX Python above.

use image::RgbImage;
use multimodal::{Profile, ResizeStrategy, VisionConfig};

use crate::{MAX_IMAGE_PIXELS, PreprocessConfig, PreprocessError, Resample};

/// One image's patchified pixels and its patch grid, in *raw patch units*
/// (`grid_h = resized_height / patch_size`, before spatial merging). Produced
/// per image by [`QwenPreprocessor::preprocess`]; one or more are packed into
/// the graph-shaped [`QwenVisionInputs`] by [`QwenPreprocessor::pack`].
#[derive(Clone, Debug, PartialEq)]
pub struct QwenPreprocessedImage {
    /// `[num_patches, patch_dim]` row-major f32, the tower's `pixel_values`
    /// rows for this image. `patch_dim = 3 * temporal_patch_size *
    /// patch_size^2` (1536 for the `qwen3_5` checkpoint).
    pub pixel_values: Vec<f32>,
    /// Temporal grid extent; always 1 for a still image (the reference pads
    /// the temporal axis by repeating the frame, it never adds grid rows).
    pub grid_t: u32,
    /// Patch-grid height, raw patch units (NOT divided by `merge_size`).
    pub grid_h: u32,
    /// Patch-grid width, raw patch units.
    pub grid_w: u32,
    /// Per-patch feature width (`pixel_values` row length).
    pub patch_dim: usize,
    /// `grid_t * grid_h * grid_w` (rows of `pixel_values`).
    pub num_patches: usize,
    /// Placeholder tokens this image expands to:
    /// `grid_h * grid_w / merge_size^2` (merged-token units).
    pub num_soft_tokens: usize,
}

/// The `qwen3_5_vision` graph's host inputs for one encoder launch (one or
/// more items), matching the compiled submodel's signature slot for slot.
///
/// Two different row counts appear below, and conflating them is the whole
/// hazard of a clip:
///
/// * `N = num_patches` = `sum(t * h * w)` — the PATCH rows, which the pixel
///   values and the rotary position ids carry.
/// * `P = num_position_rows` = `sum(h * w)` — the SPATIAL rows, which the
///   bilinear position-embedding tables carry. The learned position grid is
///   interpolated once per frame and replicated across a clip's temporal
///   slices by `vision.spatial_merge`, so it does not tile by `t`.
///
/// They are equal for still images (`t == 1`) and differ for every clip,
/// which is why the graph binds them to separate symbolic dimensions.
/// `n = number of items`.
#[derive(Clone, Debug, PartialEq)]
pub struct QwenVisionInputs {
    /// Input 0: `[N, patch_dim]` row-major f32, images concatenated in order.
    pub pixel_values: Vec<f32>,
    /// Input 1: `[4, P, 1]` f32 bilinear position-embedding weights,
    /// quadrant-major (`w00, w01, w10, w11`), per-item columns concatenated.
    /// `P`, not `N`: the position grid does not tile by `t`.
    pub weights: Vec<f32>,
    /// Input 2: `[4, P]` int64 bilinear neighbor indices into the flattened
    /// `num_grid_per_side^2` learned position-embedding table.
    pub indices: Vec<i64>,
    /// Input 3: `[N, 2]` int32 `(h_pos, w_pos)` patch coordinates in the
    /// merge-shuffled patch order (the same order as `pixel_values` rows).
    pub vision_position_ids: Vec<i32>,
    /// Input 4: rank-0 int32 CPU scalar, `max(grid_h, grid_w)` over images.
    pub max_grid_size: i32,
    /// Input 5: `[n, 3]` int64 `(t, h, w)` rows, raw patch units.
    pub grid_thw: Vec<i64>,
    /// Input 6: `[n + 1]` uint32 zero-prefixed cumulative patch counts.
    pub cu_seqlens: Vec<u32>,
    /// Input 7: `[1]` uint32, the largest per-image patch count.
    pub max_seqlen: u32,
    /// Total patch rows `N` across items, `sum(t * h * w)` in raw patch units.
    pub num_patches: usize,
    /// Total spatial rows `P` across items, `sum(h * w)`. Equal to
    /// [`num_patches`](Self::num_patches) only when every item has `t == 1`.
    pub num_position_rows: usize,
    /// Total placeholder tokens across images (merged-token units).
    pub num_soft_tokens: usize,
}

/// The `qwen3_5` image preprocessor, bound at startup to the resolved profile
/// and the checkpoint's pixel/geometry config. `preprocess` runs per image;
/// `pack` assembles one encoder launch's inputs from the per-image results.
pub struct QwenPreprocessor {
    /// Kept for the per-modality byte caps, which live on the profile rather
    /// than on either modality's [`VisionConfig`].
    profile: &'static Profile,
    tower: VisionConfig,
    cfg: PreprocessConfig,
    temporal_patch_size: u32,
    num_grid_per_side: u32,
}

impl QwenPreprocessor {
    /// Binds the preprocessor to a smart-resize profile (`qwen3_5`) and the
    /// checkpoint's `preprocessor_config.json` values. `num_position_embeddings`
    /// comes from `config.json`'s `vision_config` (2304 for this checkpoint;
    /// the interpolation grid side is `int(sqrt())` of it, matching the MAX
    /// tokenizer), `temporal_patch_size` from `preprocessor_config.json` (2).
    ///
    /// # Errors
    ///
    /// Returns [`PreprocessError::Config`] when the profile is not a
    /// smart-resize tower, the config geometry disagrees with the profile, a
    /// pixel knob deviates from the single path MAX's qwen3vl preprocessing
    /// hardcodes (resize on, rescale `1/255`, normalize on), an `image_std`
    /// entry is zero or non-finite, or `num_position_embeddings` /
    /// `temporal_patch_size` is zero.
    pub fn new(
        profile: &'static Profile,
        cfg: PreprocessConfig,
        num_position_embeddings: u32,
        temporal_patch_size: u32,
    ) -> Result<Self, PreprocessError> {
        let tower = profile.vision();
        if !matches!(tower.strategy, ResizeStrategy::SmartResize { .. }) {
            return Err(PreprocessError::Config(format!(
                "the {} profile is not a smart-resize tower; QwenPreprocessor \
                 only serves the qwen3vl preprocessing path",
                profile.name(),
            )));
        }
        Self::bind(
            profile,
            tower,
            cfg,
            num_position_embeddings,
            temporal_patch_size,
        )
    }

    /// Binds to the model's whole-clip VIDEO config rather than its image
    /// config, for [`preprocess_clip`](Self::preprocess_clip).
    ///
    /// A separate instance rather than a mode flag: the two configs carry
    /// different budgets AND different span tokens, and a clip run sized by
    /// the image budget would produce embeddings the router never spliced
    /// placeholders for.
    ///
    /// # Errors
    ///
    /// Returns [`PreprocessError::Config`] when the model serves no video,
    /// when its video config is not a whole-clip one (gemma4's per-frame
    /// video belongs to the gemma4 preprocessor), or for any of the geometry
    /// and pixel-knob reasons [`new`](Self::new) rejects.
    pub fn new_video(
        profile: &'static Profile,
        cfg: PreprocessConfig,
        num_position_embeddings: u32,
        temporal_patch_size: u32,
    ) -> Result<Self, PreprocessError> {
        let Some(tower) = profile.video() else {
            return Err(PreprocessError::Config(format!(
                "the {} profile serves no video",
                profile.name(),
            )));
        };
        if !matches!(tower.strategy, ResizeStrategy::VideoSmartResize { .. }) {
            return Err(PreprocessError::Config(format!(
                "the {} profile's video config is not a whole-clip one; \
                 QwenPreprocessor's clip path only serves the qwen3vl video \
                 preprocessing path",
                profile.name(),
            )));
        }
        Self::bind(
            profile,
            tower,
            cfg,
            num_position_embeddings,
            temporal_patch_size,
        )
    }

    /// The geometry and pixel-knob validation both constructors share, once
    /// the caller has picked which modality's [`VisionConfig`] to bind.
    fn bind(
        profile: &'static Profile,
        tower: VisionConfig,
        cfg: PreprocessConfig,
        num_position_embeddings: u32,
        temporal_patch_size: u32,
    ) -> Result<Self, PreprocessError> {
        if cfg.patch_size != tower.patch_size || cfg.pooling_kernel_size != tower.merge_size {
            return Err(PreprocessError::Config(format!(
                "config geometry (patch_size {}, merge {}) disagrees with the \
                 {} profile (patch_size {}, merge {})",
                cfg.patch_size,
                cfg.pooling_kernel_size,
                profile.name(),
                tower.patch_size,
                tower.merge_size,
            )));
        }
        // MAX's qwen3vl_image_preprocessing has exactly one pixel path: resize
        // to the smart_resize target, then the fused `(x - mean*255) /
        // (std*255)` transform (tokenizer.py:168). A config disabling any of
        // those gates would need a code path the reference does not have, so
        // reject it rather than silently produce unverified pixels.
        if !cfg.do_resize || !cfg.do_rescale || !cfg.do_normalize {
            return Err(PreprocessError::Config(
                "the qwen3vl pixel path requires do_resize, do_rescale and \
                 do_normalize; MAX hardcodes all three"
                    .to_owned(),
            ));
        }
        // The reference's resize filter is hardcoded too (tokenizer.py:155
        // passes Image.Resampling.BICUBIC unconditionally), so a config
        // naming any other filter describes a pixel path the reference cannot
        // produce. The shipped checkpoint omits the key and defaults to
        // bicubic, which is why nothing exercises this today.
        if cfg.resample != Resample::Bicubic {
            return Err(PreprocessError::Config(format!(
                "resample {:?} is not bicubic; MAX's qwen3vl resize hardcodes \
                 bicubic and ignores the config",
                cfg.resample,
            )));
        }
        // The fused transform is only equivalent to HF's rescale-then-
        // normalize when the rescale factor is exactly 1/255.
        if cfg.rescale_factor.to_bits() != (1.0f32 / 255.0).to_bits() {
            return Err(PreprocessError::Config(format!(
                "rescale_factor {} is not 1/255; the qwen3vl fused transform \
                 assumes the standard uint8 rescale",
                cfg.rescale_factor,
            )));
        }
        for (c, &s) in cfg.image_std.iter().enumerate() {
            if !s.is_finite() || s == 0.0 {
                return Err(PreprocessError::Config(format!(
                    "image_std[{c}] is {s}; normalization divides by it, so it \
                     must be finite and non-zero",
                )));
            }
        }
        if temporal_patch_size == 0 {
            return Err(PreprocessError::Config(
                "temporal_patch_size must be positive".to_owned(),
            ));
        }
        // Python `int(num_position_embeddings ** 0.5)` (tokenizer.py:739).
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "sqrt of a u32 is non-negative and fits u32"
        )]
        let num_grid_per_side = f64::from(num_position_embeddings).sqrt() as u32;
        if num_grid_per_side == 0 {
            return Err(PreprocessError::Config(
                "num_position_embeddings must be positive".to_owned(),
            ));
        }
        Ok(Self {
            profile,
            tower,
            cfg,
            temporal_patch_size,
            num_grid_per_side,
        })
    }

    /// Per-patch feature width the bound geometry produces
    /// (`3 * temporal_patch_size * patch_size^2`; 1536 for `qwen3_5`).
    #[must_use]
    pub fn patch_dim(&self) -> usize {
        3 * self.temporal_patch_size as usize
            * self.tower.patch_size as usize
            * self.tower.patch_size as usize
    }

    /// Preprocesses one encoded image: decode to RGB, `smart_resize` to the
    /// profile's target, fused rescale+normalize, and the reference 9-D
    /// patchify (`tokenizer.py:192-210`) into `[num_patches, patch_dim]` f32.
    ///
    /// Returns the result alongside the time the codec alone took, on the
    /// same terms as [`crate::Preprocessor::preprocess`]: out of band, so a
    /// path that ran no codec cannot report a zero that reads as one.
    ///
    /// # Errors
    ///
    /// - [`PreprocessError::TooLarge`] if the header declares more than
    ///   [`MAX_IMAGE_PIXELS`] pixels (rejected before decoding; stricter than
    ///   MAX's PIL bomb limit, like the gemma4 path).
    /// - [`PreprocessError::UnsupportedFormat`] for a recognized-but-not-
    ///   supported format.
    /// - [`PreprocessError::Decode`] if the bytes cannot be decoded.
    /// - [`PreprocessError::Layout`] if `smart_resize` rejects the dimensions
    ///   (extreme aspect ratio, zero dimension) or its grid isn't a multiple
    ///   of `merge_size`.
    /// - [`PreprocessError::Resize`] if the resampler rejects the image.
    pub fn preprocess(
        &self,
        bytes: &[u8],
    ) -> Result<(QwenPreprocessedImage, std::time::Duration), PreprocessError> {
        let (width, height) = multimodal::image_dimensions(bytes).map_err(|e| match e {
            multimodal::DecodeError::Unsupported => PreprocessError::UnsupportedFormat,
            other => PreprocessError::Decode(other.to_string()),
        })?;
        if u64::from(width) * u64::from(height) > MAX_IMAGE_PIXELS {
            return Err(PreprocessError::TooLarge(format!(
                "{width}x{height} declares {} pixels, over the {MAX_IMAGE_PIXELS}-pixel limit",
                u64::from(width) * u64::from(height),
            )));
        }
        let layout = self.checked_layout(width, height)?;

        // MAX's qwen3vl `_load_image` converts with a plain PIL
        // `convert("RGB")`, which DROPS alpha (keeps the under-color). This
        // intentionally differs from the gemma4 path's white-composite
        // (`crate::decode_rgb`), which mirrors qwen2.5's `to_rgb` instead.
        let started = std::time::Instant::now();
        let decoded = crate::decode::decode_image(bytes)?;
        // The window closes here, before `to_rgb8`: that conversion is
        // per-pixel work like the resize below it, and attributing it to the
        // container would rank codecs by the sizes of the images using them.
        let decode_time = started.elapsed();
        let img = crate::resize(
            decoded.to_rgb8(),
            layout.grid_w * self.tower.patch_size,
            layout.grid_h * self.tower.patch_size,
            crate::to_filter(self.cfg.resample)?,
        )?;
        Ok((
            self.patchify(&img, layout.grid_h, layout.grid_w),
            decode_time,
        ))
    }

    /// [`preprocess`](Self::preprocess) for an image the caller already
    /// decoded and converted to RGB (`MiniMax-H3`'s keyframe canvases):
    /// `smart_resize`, fused rescale+normalize, patchify.
    ///
    /// # Errors
    ///
    /// The [`PreprocessError::Layout`] and [`PreprocessError::Resize`] cases
    /// of [`preprocess`](Self::preprocess).
    pub fn preprocess_rgb(&self, img: RgbImage) -> Result<QwenPreprocessedImage, PreprocessError> {
        let layout = self.checked_layout(img.width(), img.height())?;
        let img = crate::resize(
            img,
            layout.grid_w * self.tower.patch_size,
            layout.grid_h * self.tower.patch_size,
            crate::to_filter(self.cfg.resample)?,
        )?;
        Ok(self.patchify(&img, layout.grid_h, layout.grid_w))
    }

    fn checked_layout(
        &self,
        width: u32,
        height: u32,
    ) -> Result<multimodal::Layout, PreprocessError> {
        let layout = self
            .tower
            .layout(width, height, None)
            .map_err(|e| PreprocessError::Layout(e.to_string()))?;
        // `patchify` divides the grid by merge_size to get the soft-token
        // count; a non-multiple grid would silently truncate-divide into a
        // wrong count instead of failing. Structurally unreachable given
        // `layout`'s rounding, but checked for real since a future
        // `layout`/`smart_resize` change could break that assumption.
        if !layout.grid_h.is_multiple_of(self.tower.merge_size)
            || !layout.grid_w.is_multiple_of(self.tower.merge_size)
        {
            return Err(PreprocessError::Layout(format!(
                "patch grid {}x{} is not a multiple of merge_size {}",
                layout.grid_w, layout.grid_h, self.tower.merge_size,
            )));
        }
        Ok(layout)
    }

    /// Packs per-image results into one encoder launch's [`QwenVisionInputs`],
    /// in image order (mirrors the tokenizer's `VisionEncodingData` assembly
    /// for a multi-image batch; a single image is the `images.len() == 1`
    /// case).
    ///
    /// # Errors
    ///
    /// Returns [`PreprocessError::Layout`] for an empty batch or a batch
    /// whose total patch count overflows the graph's uint32 `cu_seqlens`.
    pub fn pack(
        &self,
        images: &[QwenPreprocessedImage],
    ) -> Result<QwenVisionInputs, PreprocessError> {
        if images.is_empty() {
            return Err(PreprocessError::Layout(
                "cannot pack an empty image batch".to_owned(),
            ));
        }
        let grids: Vec<(u32, u32, u32)> = images
            .iter()
            .map(|i| (i.grid_t, i.grid_h, i.grid_w))
            .collect();
        let total: u64 = grids
            .iter()
            .map(|&(t, h, w)| u64::from(t) * u64::from(h) * u64::from(w))
            .sum();
        // MAX's uint32 cumsum would silently wrap here; reject instead.
        let Ok(num_patches_u32) = u32::try_from(total) else {
            return Err(PreprocessError::Layout(format!(
                "batch has {total} patches, overflowing the graph's uint32 \
                 cu_seqlens",
            )));
        };
        let num_patches = num_patches_u32 as usize;

        let mut pixel_values = Vec::with_capacity(num_patches * self.patch_dim());
        for img in images {
            debug_assert_eq!(img.pixel_values.len(), img.num_patches * img.patch_dim);
            pixel_values.extend_from_slice(&img.pixel_values);
        }

        let (cu_seqlens, max_seqlen) = seqlens(&grids);
        let (indices, weights) = bilinear_tables(&grids, self.num_grid_per_side);
        // The SPATIAL row count, `sum(h * w)`. The bilinear tables interpolate
        // the learned position grid once per frame rather than once per
        // temporal patch, so they are shorter than `num_patches` for a clip;
        // `vision.spatial_merge` replicates them across the temporal slices. The
        // graph binds the two to separate dimensions, so this cannot be
        // derived from `num_patches`.
        let num_position_rows: usize = grids.iter().map(|&(_, h, w)| h as usize * w as usize).sum();
        #[allow(
            clippy::cast_possible_wrap,
            reason = "grid sides are bounded by the layout's pixel budget, far below i32::MAX"
        )]
        let max_grid_size = grids.iter().map(|&(_, h, w)| h.max(w)).max().unwrap_or(0) as i32;
        Ok(QwenVisionInputs {
            pixel_values,
            weights,
            indices,
            vision_position_ids: position_ids(&grids, self.tower.merge_size),
            num_position_rows,
            max_grid_size,
            grid_thw: grids
                .iter()
                .flat_map(|&(t, h, w)| [i64::from(t), i64::from(h), i64::from(w)])
                .collect(),
            cu_seqlens,
            max_seqlen,
            num_patches,
            num_soft_tokens: images.iter().map(|i| i.num_soft_tokens).sum(),
        })
    }

    /// The reference patchify (`tokenizer.py:162-210`): fused normalize, then
    /// the 9-D `reshape` + `transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)` + flatten.
    ///
    /// Patch rows come out in merge-shuffled order — iterate merge blocks
    /// row-major, then the `merge x merge` patches inside each block — and
    /// each row is laid out `(channel, temporal, patch_row, patch_col)`. The
    /// temporal axis is the single frame repeated `temporal_patch_size` times
    /// (the reference pads by repeating, `tokenizer.py:179-185`).
    fn patchify(&self, img: &RgbImage, grid_h: u32, grid_w: u32) -> QwenPreprocessedImage {
        let patch = self.tower.patch_size as usize;
        let merge = self.tower.merge_size as usize;
        let temporal = self.temporal_patch_size as usize;
        // `preprocess` (the only caller) already rejects a non-merge-multiple
        // grid before reaching here.
        let grid_h = grid_h as usize;
        let grid_w = grid_w as usize;
        let width = img.width() as usize;
        let raw = img.as_raw();
        let patch_dim = self.patch_dim();
        let num_patches = grid_h * grid_w;

        // Fused `(x - mean*255) / (std*255)` in f32, bit-matching numpy's
        // `(img_array - 0.5*255.0) / (0.5*255.0)` for the shipped mean/std.
        let sub = self.cfg.image_mean.map(|m| m * 255.0);
        let div = self.cfg.image_std.map(|s| s * 255.0);

        let mut out = vec![0f32; num_patches * patch_dim];
        let mut base = 0;
        for block_h in 0..grid_h / merge {
            for block_w in 0..grid_w / merge {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let top = (block_h * merge + mh) * patch;
                        let left = (block_w * merge + mw) * patch;
                        for c in 0..3 {
                            for py in 0..patch {
                                let row = (top + py) * width;
                                for px in 0..patch {
                                    let v = (f32::from(raw[(row + left + px) * 3 + c]) - sub[c])
                                        / div[c];
                                    let k = base + (c * temporal * patch + py) * patch + px;
                                    // All temporal copies of a still image are
                                    // the same frame.
                                    for tp in 0..temporal {
                                        out[k + tp * patch * patch] = v;
                                    }
                                }
                            }
                        }
                        base += patch_dim;
                    }
                }
            }
        }
        #[allow(
            clippy::cast_possible_truncation,
            reason = "grid sides are bounded by the layout's pixel budget, far below u32::MAX"
        )]
        QwenPreprocessedImage {
            pixel_values: out,
            grid_t: 1,
            grid_h: grid_h as u32,
            grid_w: grid_w as u32,
            patch_dim,
            num_patches,
            num_soft_tokens: num_patches / (merge * merge),
        }
    }

    /// Preprocesses a whole CLIP: `smart_resize` the frames as a unit (the
    /// budget spans every frame, so the target depends on the frame count),
    /// then patchify with real temporal pairs.
    ///
    /// `frames` are the already-decoded sampled frames in presentation order.
    /// An odd count is padded by repeating the last frame, matching the
    /// reference's `pad = -T % temporal_patch_size` on the frame axis.
    ///
    /// The preprocessor must be bound to the model's VIDEO config: the clip
    /// budget and the `<|video_pad|>` span both live there, and the image
    /// config's per-image budget would size the frames wrongly.
    ///
    /// # Errors
    ///
    /// - [`PreprocessError::Layout`] if the config is not a whole-clip video
    ///   config, if `clip_layout` rejects the dimensions, or if its grid is
    ///   not a multiple of `merge_size`.
    /// - [`PreprocessError::TooLarge`] if a frame declares more than
    ///   [`MAX_IMAGE_PIXELS`] pixels.
    /// - [`PreprocessError::Resize`] if the resampler rejects a frame.
    pub fn preprocess_clip(
        &self,
        frames: &[RgbImage],
    ) -> Result<QwenPreprocessedImage, PreprocessError> {
        let temporal = self.temporal_patch_size as usize;
        if frames.is_empty() {
            return Err(PreprocessError::Layout(
                "a clip carries no frames".to_owned(),
            ));
        }
        let (width, height) = (frames[0].width(), frames[0].height());
        if u64::from(width) * u64::from(height) > MAX_IMAGE_PIXELS {
            return Err(PreprocessError::TooLarge(format!(
                "{width}x{height} declares {} pixels, over the {MAX_IMAGE_PIXELS}-pixel limit",
                u64::from(width) * u64::from(height),
            )));
        }
        // Every frame of a clip shares one target, but WHICH target depends on
        // how many frames there are -- so this cannot be hoisted to a
        // per-frame call the way the image path's layout is.
        #[allow(
            clippy::cast_possible_truncation,
            reason = "sampled frame counts are bounded by the reference's max_frames (768)"
        )]
        let layout = self
            .tower
            .clip_layout(frames.len() as u32, width, height)
            .map_err(|e| PreprocessError::Layout(e.to_string()))?;
        if !layout.grid_h.is_multiple_of(self.tower.merge_size)
            || !layout.grid_w.is_multiple_of(self.tower.merge_size)
        {
            return Err(PreprocessError::Layout(format!(
                "clip patch grid {}x{} is not a multiple of merge_size {}",
                layout.grid_w, layout.grid_h, self.tower.merge_size,
            )));
        }

        let target_w = layout.grid_w * self.tower.patch_size;
        let target_h = layout.grid_h * self.tower.patch_size;
        let mut resized: Vec<RgbImage> = Vec::with_capacity(frames.len());
        for frame in frames {
            resized.push(crate::resize(
                frame.clone(),
                target_w,
                target_h,
                crate::to_filter(self.cfg.resample)?,
            )?);
        }
        // Pad the frame axis by repeating the last frame, so every temporal
        // patch is full. The reference pads the pixel tensor the same way
        // rather than dropping the odd frame.
        while !resized.len().is_multiple_of(temporal) {
            let last = resized[resized.len() - 1].clone();
            resized.push(last);
        }

        Ok(self.patchify_clip(&resized, layout.grid_t, layout.grid_h, layout.grid_w))
    }

    /// [`preprocess_clip`](Self::preprocess_clip) of `num_frames` all-black
    /// frames of `width` x `height`: a clip of a given layout without a
    /// container to decode, for a boot that needs one (the memory ledger's
    /// vision warmup).
    ///
    /// # Errors
    /// As [`preprocess_clip`](Self::preprocess_clip).
    pub fn preprocess_blank_clip(
        &self,
        num_frames: u32,
        width: u32,
        height: u32,
    ) -> Result<QwenPreprocessedImage, PreprocessError> {
        if u64::from(width) * u64::from(height) > MAX_IMAGE_PIXELS {
            return Err(PreprocessError::TooLarge(format!(
                "{width}x{height} is over the {MAX_IMAGE_PIXELS}-pixel limit"
            )));
        }
        let frames = vec![RgbImage::new(width, height); num_frames as usize];
        self.preprocess_clip(&frames)
    }

    /// Decodes an MP4/H.264 clip and preprocesses it as a whole clip: samples
    /// frames per the `qwen3_5` rule, decodes those, and runs
    /// [`preprocess_clip`](Self::preprocess_clip).
    ///
    /// The frame count is DERIVED here rather than passed in, from the
    /// container's own rate via [`multimodal::qwen_sampled_frame_count`] — the
    /// same function the router calls, so both sides agree on the count without
    /// it going on the wire, exactly as they already agree on image layout.
    /// Sampling uses [`multimodal::qwen_sample_frame_indices`], which ROUNDS
    /// where the gemma4 path truncates.
    ///
    /// # Errors
    ///
    /// - [`PreprocessError::TooLarge`] if the payload exceeds the model's video
    ///   byte cap, or a frame declares more than [`MAX_IMAGE_PIXELS`] pixels.
    /// - [`PreprocessError::Decode`] if the container cannot be parsed or no
    ///   frame decodes.
    /// - [`PreprocessError::UnsupportedVideoCodec`] if the track is not
    ///   H.264/`avc1`.
    /// - [`PreprocessError::Layout`] for the reasons
    ///   [`preprocess_clip`](Self::preprocess_clip) rejects.
    pub fn preprocess_video_clip(
        &self,
        bytes: &[u8],
    ) -> Result<QwenPreprocessedImage, PreprocessError> {
        let byte_cap = self.profile.max_video_bytes();
        if byte_cap != 0 && bytes.len() as u64 > byte_cap {
            return Err(PreprocessError::TooLarge(format!(
                "video payload is {} bytes, over the {byte_cap}-byte cap",
                bytes.len(),
            )));
        }
        let meta = multimodal::parse_mp4_metadata(bytes)
            .map_err(|e| PreprocessError::Decode(e.to_string()))?;
        if !meta.is_h264() {
            return Err(PreprocessError::UnsupportedVideoCodec(format!(
                "video codec {:?} is not H.264",
                core::str::from_utf8(&meta.codec).unwrap_or("????"),
            )));
        }
        let total = meta.frame_count as usize;
        let num_frames = multimodal::qwen_sampled_frame_count(total, meta.effective_fps());
        let indices = multimodal::qwen_sample_frame_indices(total, num_frames);
        // Before decoding, not after: the decode holds every sampled frame at
        // SOURCE resolution until the resize, so the byte cap above does not
        // bound it -- a small H.264 payload expands by orders of magnitude.
        // The product is what the decoder will retain, and metadata already
        // carries all three terms.
        let decoded_pixels = (indices.len() as u64)
            .saturating_mul(u64::from(meta.width))
            .saturating_mul(u64::from(meta.height));
        if decoded_pixels > crate::MAX_CLIP_DECODED_PIXELS {
            return Err(PreprocessError::TooLarge(format!(
                "clip decodes to {decoded_pixels} pixels ({} frames of {}x{}), over the \
                 {}-pixel budget",
                indices.len(),
                meta.width,
                meta.height,
                crate::MAX_CLIP_DECODED_PIXELS,
            )));
        }
        let frames = crate::video::decode_sampled_frames(bytes, total, &indices)?;
        self.preprocess_clip(&frames)
    }

    /// The clip twin of [`patchify`](Self::patchify): identical row layout
    /// (`[channel][temporal][py][px]` within a row, merge-shuffled rows) but
    /// each temporal slot holds a DISTINCT frame instead of a repeat of the
    /// one still. Rows run `grid_t` outermost, matching the reference's
    /// `permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)` flatten order.
    ///
    /// `frames` must already be resized to the clip target and its length a
    /// multiple of `temporal_patch_size`.
    fn patchify_clip(
        &self,
        frames: &[RgbImage],
        grid_t: u32,
        grid_h: u32,
        grid_w: u32,
    ) -> QwenPreprocessedImage {
        let patch = self.tower.patch_size as usize;
        let merge = self.tower.merge_size as usize;
        let temporal = self.temporal_patch_size as usize;
        let grid_t = grid_t as usize;
        let grid_h = grid_h as usize;
        let grid_w = grid_w as usize;
        let width = frames[0].width() as usize;
        let patch_dim = self.patch_dim();
        let num_patches = grid_t * grid_h * grid_w;
        debug_assert_eq!(frames.len(), grid_t * temporal, "frame axis must be padded");

        let sub = self.cfg.image_mean.map(|m| m * 255.0);
        let div = self.cfg.image_std.map(|s| s * 255.0);

        let mut out = vec![0f32; num_patches * patch_dim];
        let mut base = 0;
        for t in 0..grid_t {
            for block_h in 0..grid_h / merge {
                for block_w in 0..grid_w / merge {
                    for mh in 0..merge {
                        for mw in 0..merge {
                            let top = (block_h * merge + mh) * patch;
                            let left = (block_w * merge + mw) * patch;
                            for c in 0..3 {
                                for py in 0..patch {
                                    let row = (top + py) * width;
                                    for px in 0..patch {
                                        let k = base + (c * temporal * patch + py) * patch + px;
                                        for tp in 0..temporal {
                                            let raw = frames[t * temporal + tp].as_raw();
                                            let v = (f32::from(raw[(row + left + px) * 3 + c])
                                                - sub[c])
                                                / div[c];
                                            out[k + tp * patch * patch] = v;
                                        }
                                    }
                                }
                            }
                            base += patch_dim;
                        }
                    }
                }
            }
        }
        #[allow(
            clippy::cast_possible_truncation,
            reason = "grid sides are bounded by the clip budget, far below u32::MAX"
        )]
        QwenPreprocessedImage {
            pixel_values: out,
            grid_t: grid_t as u32,
            grid_h: grid_h as u32,
            grid_w: grid_w as u32,
            patch_dim,
            num_patches,
            num_soft_tokens: num_patches / (merge * merge),
        }
    }
}

/// `np.linspace(0, stop, num, dtype=np.float32)`: f64 step arithmetic with an
/// exact endpoint, then one f32 cast per element. The bilinear tie points
/// (`h_floor` truncation) depend on that exact rounding, so this must not be
/// "simplified" to f32 accumulation or a pure-f64 table.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "the f64->f32 casts are the numpy astype this reproduces; stop < 2^24"
)]
fn linspace_f32(stop: u32, num: u32) -> Vec<f32> {
    if num <= 1 {
        return vec![0.0; num as usize];
    }
    let stride = f64::from(stop) / f64::from(num - 1);
    (0..num)
        .map(|i| {
            if i == num - 1 {
                // numpy pins the endpoint exactly (`y[-1] = stop`).
                stop as f32
            } else {
                (f64::from(i) * stride) as f32
            }
        })
        .collect()
}

/// One axis of the bilinear interpolation: per patch coordinate, the floor /
/// ceil neighbor indices into the `num_grid_per_side` embedding grid and the
/// f64 fractional offset (numpy promotes `float32 - int64` to float64, so the
/// weights math is f64 until the final f32 cast).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "values are in [0, num_grid_per_side - 1], exact in every cast here"
)]
fn bilinear_axis(len: u32, num_grid_per_side: u32) -> Vec<(i64, i64, f64)> {
    let side = i64::from(num_grid_per_side) - 1;
    linspace_f32(num_grid_per_side - 1, len)
        .into_iter()
        .map(|v| {
            // `astype(np.int64)` truncates toward zero; v is non-negative.
            let floor = v as i64;
            (floor, (floor + 1).min(side), f64::from(v) - floor as f64)
        })
        .collect()
}

/// `get_bilinear_interpolation_weights_and_indices`
/// (`qwen3vl_moe/data_processing.py:351-420`): `[4, N]` int64 indices and
/// `[4, N]` f32 weights (the graph's `[4, N, 1]`), quadrant-major
/// `(w00, w01, w10, w11)`, per-image columns concatenated. Columns are in raw
/// row-major `(h, w)` patch order (NOT the merge shuffle `position_ids` uses;
/// the reference meshgrid flattens plainly).
fn bilinear_tables(grids: &[(u32, u32, u32)], num_grid_per_side: u32) -> (Vec<i64>, Vec<f32>) {
    let n_total: usize = grids.iter().map(|&(_, h, w)| h as usize * w as usize).sum();
    let mut indices = vec![0i64; 4 * n_total];
    let mut weights = vec![0f32; 4 * n_total];
    let side = i64::from(num_grid_per_side);
    let mut offset = 0usize;
    for &(_, h, w) in grids {
        let h_axis = bilinear_axis(h, num_grid_per_side);
        let w_axis = bilinear_axis(w, num_grid_per_side);
        let n = h as usize * w as usize;
        for (i, &(hf, hc, dh)) in h_axis.iter().enumerate() {
            for (j, &(wf, wc, dw)) in w_axis.iter().enumerate() {
                let col = offset + i * w as usize + j;
                // Same association order as the reference so the f64 -> f32
                // rounding is bit-identical: w11 first, then the reuses.
                let w11 = dh * dw;
                let w10 = dh - w11;
                let w01 = dw - w11;
                let w00 = 1.0 - dh - dw + w11;
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "the f64->f32 cast is the reference's final dtype"
                )]
                for (q, (idx, wt)) in [
                    (hf * side + wf, w00),
                    (hf * side + wc, w01),
                    (hc * side + wf, w10),
                    (hc * side + wc, w11),
                ]
                .into_iter()
                .enumerate()
                {
                    indices[q * n_total + col] = idx;
                    weights[q * n_total + col] = wt as f32;
                }
            }
        }
        offset += n;
    }
    (indices, weights)
}

/// `mrope_pos_ids_3d` (`qwen2_5vl/nn/data_processing.py:25-101`): `[N, 2]`
/// int32 `(h_pos, w_pos)` rows in the merge-shuffled patch order
/// (`reshape(h/m, m, w/m, m).transpose(0, 2, 1, 3)`), tiled `t` times per
/// image, images concatenated.
fn position_ids(grids: &[(u32, u32, u32)], merge_size: u32) -> Vec<i32> {
    let m = merge_size;
    let total: usize = grids
        .iter()
        .map(|&(t, h, w)| t as usize * h as usize * w as usize)
        .sum();
    let mut out = Vec::with_capacity(2 * total);
    #[allow(
        clippy::cast_possible_wrap,
        reason = "grid sides are bounded by the layout's pixel budget, far below i32::MAX"
    )]
    for &(t, h, w) in grids {
        for _ in 0..t {
            for block_h in 0..h / m {
                for block_w in 0..w / m {
                    for mh in 0..m {
                        for mw in 0..m {
                            out.push((block_h * m + mh) as i32);
                            out.push((block_w * m + mw) as i32);
                        }
                    }
                }
            }
        }
    }
    out
}

/// `get_seqlens` (`qwen3vl_moe/data_processing.py:422-448`): zero-prefixed
/// uint32 cumulative patch counts (`h * w` repeated `t` times per image) and
/// the largest single count. The caller has already bounded the total to u32.
fn seqlens(grids: &[(u32, u32, u32)]) -> (Vec<u32>, u32) {
    let mut cu = vec![0u32];
    let mut max = 0u32;
    for &(t, h, w) in grids {
        let per = h * w;
        max = max.max(per);
        for _ in 0..t {
            cu.push(cu.last().unwrap() + per);
        }
    }
    (cu, max)
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "test grids/values are tiny and exact; golden comparisons are deliberately bitwise"
)]
mod tests {
    use std::io::Cursor;

    use image::{ImageFormat, Rgb, RgbImage};
    use serde::Deserialize;

    use super::*;

    const GOLDENS: &str = include_str!("../testdata/qwen/goldens.json");
    const GOLDEN_GATE_PNG: &[u8] = include_bytes!("../testdata/qwen/golden_gate_rgb.png");

    #[derive(Deserialize)]
    struct Goldens {
        num_grid_per_side: u32,
        merge_size: u32,
        image_cases: Vec<ImageCase>,
        grid_cases: Vec<GridCase>,
    }

    #[derive(Deserialize)]
    struct ImageCase {
        name: String,
        source: Source,
        #[serde(flatten)]
        tables: Tables,
        pixel_values: TensorGolden,
        num_patches: usize,
        num_soft_tokens: usize,
    }

    #[derive(Deserialize)]
    #[serde(tag = "kind")]
    enum Source {
        #[serde(rename = "synth")]
        Synth { w: u32, h: u32 },
        #[serde(rename = "file")]
        File {},
    }

    #[derive(Deserialize)]
    struct GridCase {
        name: String,
        #[serde(flatten)]
        tables: Tables,
    }

    #[derive(Deserialize)]
    struct Tables {
        grid_thw: Vec<[i64; 3]>,
        cu_seqlens: Vec<u32>,
        max_seqlen: u32,
        max_grid_size: i32,
        vision_position_ids: TensorGolden,
        bilinear_indices: TensorGolden,
        bilinear_weights: TensorGolden,
    }

    /// A golden tensor: full values when small, otherwise an FNV-1a hash of
    /// the little-endian bytes plus a strided value sample. float32 tensors
    /// store their u32 bit patterns (`encoding: "f32_bits"`) so the values
    /// survive JSON exactly.
    #[derive(Deserialize)]
    struct TensorGolden {
        len: usize,
        fnv1a64: Option<String>,
        full: Option<Vec<f64>>,
        sample_indices: Option<Vec<usize>>,
        sample_values: Option<Vec<f64>>,
    }

    /// The f32 comparison key: the u32 bit pattern, matching the golden's
    /// `f32_bits` encoding (bit patterns embed exactly in JSON/f64).
    fn f32_key(v: f32) -> f64 {
        f64::from(v.to_bits())
    }

    fn fnv1a64(bytes: impl Iterator<Item = u8>) -> String {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        format!("{h:016x}")
    }

    impl TensorGolden {
        /// Bit-exact comparison; `to_f64` must be value-preserving for the
        /// tensor's dtype (i32/i64-in-range/f32 all embed exactly in f64).
        fn check_exact<T: Copy>(
            &self,
            name: &str,
            got: &[T],
            to_f64: impl Fn(T) -> f64,
            le_bytes: impl Fn(T) -> Vec<u8>,
        ) {
            assert_eq!(got.len(), self.len, "{name} length");
            if let Some(hash) = &self.fnv1a64 {
                assert_eq!(
                    &fnv1a64(got.iter().flat_map(|&v| le_bytes(v))),
                    hash,
                    "{name} content hash"
                );
            }
            if let Some(full) = &self.full {
                for (i, (&g, &e)) in got.iter().zip(full).enumerate() {
                    assert!(to_f64(g) == e, "{name}[{i}]: got {} want {e}", to_f64(g));
                }
            }
            if let (Some(idxs), Some(vals)) = (&self.sample_indices, &self.sample_values) {
                for (&i, &e) in idxs.iter().zip(vals) {
                    assert!(
                        to_f64(got[i]) == e,
                        "{name}[{i}]: got {} want {e}",
                        to_f64(got[i])
                    );
                }
            }
        }
    }

    impl Tables {
        fn check(&self, name: &str, got: &QwenVisionInputs) {
            let want_thw: Vec<i64> = self.grid_thw.iter().flatten().copied().collect();
            assert_eq!(got.grid_thw, want_thw, "{name} grid_thw");
            assert_eq!(got.cu_seqlens, self.cu_seqlens, "{name} cu_seqlens");
            assert_eq!(got.max_seqlen, self.max_seqlen, "{name} max_seqlen");
            assert_eq!(
                got.max_grid_size, self.max_grid_size,
                "{name} max_grid_size"
            );
            self.vision_position_ids.check_exact(
                &format!("{name} position_ids"),
                &got.vision_position_ids,
                f64::from,
                |v| v.to_le_bytes().to_vec(),
            );
            self.bilinear_indices.check_exact(
                &format!("{name} indices"),
                &got.indices,
                |v| v as f64,
                |v| v.to_le_bytes().to_vec(),
            );
            self.bilinear_weights.check_exact(
                &format!("{name} weights"),
                &got.weights,
                f32_key,
                |v| v.to_le_bytes().to_vec(),
            );
        }
    }

    fn goldens() -> Goldens {
        serde_json::from_str(GOLDENS).unwrap()
    }

    fn preprocessor() -> QwenPreprocessor {
        let cfg: PreprocessConfig = serde_json::from_str(
            r#"{"patch_size": 16, "pooling_kernel_size": 2,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "do_normalize": true}"#,
        )
        .unwrap();
        QwenPreprocessor::new(multimodal::profile("qwen3_5").unwrap(), cfg, 2304, 2).unwrap()
    }

    /// The parity pattern shared with `parity/qwen_goldens_reference.py`
    /// (`synth_image`); pure integer ops so both sides generate identical
    /// pixels. Same construction as `src/lib.rs`'s resize-parity image.
    fn synth_image(w: u32, h: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let gx = (x * 255) / (w - 1).max(1);
            let gy = (y * 255) / (h - 1).max(1);
            let avg = u32::midpoint(gx, gy);
            if (x / 16 + y / 16) % 2 == 0 {
                Rgb([gx as u8, gy as u8, avg as u8])
            } else {
                Rgb([(255 - gx) as u8, (255 - gy) as u8, (255 - avg) as u8])
            }
        })
    }

    fn png_bytes(img: &RgbImage) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img.clone())
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();
        buf.into_inner()
    }

    fn case_image_bytes(case: &ImageCase) -> Vec<u8> {
        match case.source {
            Source::Synth { w, h } => png_bytes(&synth_image(w, h)),
            Source::File {} => GOLDEN_GATE_PNG.to_vec(),
        }
    }

    #[test]
    fn image_cases_match_the_max_python_goldens() {
        let g = goldens();
        let p = preprocessor();
        assert_eq!(p.num_grid_per_side, g.num_grid_per_side);
        assert_eq!(p.tower.merge_size, g.merge_size);
        for case in &g.image_cases {
            let (img, _) = p.preprocess(&case_image_bytes(case)).unwrap();
            assert_eq!(
                img.num_patches, case.num_patches,
                "{} num_patches",
                case.name
            );
            assert_eq!(
                img.num_soft_tokens, case.num_soft_tokens,
                "{} num_soft_tokens",
                case.name
            );
            assert_eq!(img.patch_dim, 1536, "{}", case.name);
            let inputs = p.pack(std::slice::from_ref(&img)).unwrap();
            case.tables.check(&case.name, &inputs);
            assert_eq!(inputs.num_patches, case.num_patches);
            assert_eq!(inputs.num_soft_tokens, case.num_soft_tokens);
            // The resize ports Pillow's fixed-point bicubic, so a resampled
            // case is pinned bit-exact as an identity one is.
            case.pixel_values.check_exact(
                &format!("{} pixel_values", case.name),
                &inputs.pixel_values,
                f32_key,
                |v| v.to_le_bytes().to_vec(),
            );
        }
    }

    #[test]
    fn grid_cases_match_the_max_python_goldens() {
        let g = goldens();
        for case in &g.grid_cases {
            let grids: Vec<(u32, u32, u32)> = case
                .tables
                .grid_thw
                .iter()
                .map(|&[t, h, w]| (t as u32, h as u32, w as u32))
                .collect();
            let (cu, mx) = seqlens(&grids);
            assert_eq!(cu, case.tables.cu_seqlens, "{} cu_seqlens", case.name);
            assert_eq!(mx, case.tables.max_seqlen, "{} max_seqlen", case.name);
            let pos = position_ids(&grids, g.merge_size);
            case.tables.vision_position_ids.check_exact(
                &format!("{} position_ids", case.name),
                &pos,
                f64::from,
                |v| v.to_le_bytes().to_vec(),
            );
            let (indices, weights) = bilinear_tables(&grids, g.num_grid_per_side);
            case.tables.bilinear_indices.check_exact(
                &format!("{} indices", case.name),
                &indices,
                |v| v as f64,
                |v| v.to_le_bytes().to_vec(),
            );
            case.tables.bilinear_weights.check_exact(
                &format!("{} weights", case.name),
                &weights,
                f32_key,
                |v| v.to_le_bytes().to_vec(),
            );
        }
    }

    /// The Qwen path's codec window, on the same terms as the gemma4 one:
    /// non-zero, and strictly inside the whole preprocess call, so it cannot
    /// have swallowed the `to_rgb8` conversion and the resize after it.
    #[test]
    fn decode_time_measures_the_codec_and_only_the_codec() {
        let bytes = png_bytes(&synth_image(256, 256));
        let started = std::time::Instant::now();
        let (_out, decode_time) = preprocessor().preprocess(&bytes).unwrap();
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
    fn multi_image_pack_matches_the_grid_multi_golden() {
        // Two real preprocessed images whose grids are exactly grid_multi's
        // rows: pack must produce the reference multi-image tables and the
        // per-image tensors concatenated in order.
        let g = goldens();
        let p = preprocessor();
        let (a, _) = p.preprocess(&png_bytes(&synth_image(256, 256))).unwrap();
        let (b, _) = p.preprocess(&png_bytes(&synth_image(500, 300))).unwrap();
        assert_eq!((a.grid_h, a.grid_w), (16, 16));
        assert_eq!((b.grid_h, b.grid_w), (18, 32));
        let packed = p.pack(&[a.clone(), b.clone()]).unwrap();
        let golden = g
            .grid_cases
            .iter()
            .find(|c| c.name == "grid_multi")
            .unwrap();
        golden.tables.check("grid_multi", &packed);
        assert_eq!(packed.num_patches, a.num_patches + b.num_patches);
        assert_eq!(
            packed.num_soft_tokens,
            a.num_soft_tokens + b.num_soft_tokens
        );
        assert_eq!(
            packed.pixel_values[..a.pixel_values.len()],
            a.pixel_values[..]
        );
        assert_eq!(
            packed.pixel_values[a.pixel_values.len()..],
            b.pixel_values[..]
        );
        // The single-image tables are prefixes/segments of the packed ones.
        let single = p.pack(std::slice::from_ref(&a)).unwrap();
        assert_eq!(
            packed.vision_position_ids[..2 * a.num_patches],
            single.vision_position_ids[..]
        );
    }

    #[test]
    fn new_rejects_non_reference_pixel_paths() {
        let profile = multimodal::profile("qwen3_5").unwrap();
        let base = r#""patch_size": 16, "pooling_kernel_size": 2,
                       "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]"#;
        // do_normalize off (the gemma-schema default) is not the qwen path.
        let cfg: PreprocessConfig = serde_json::from_str(&format!("{{{base}}}")).unwrap();
        assert!(matches!(
            QwenPreprocessor::new(profile, cfg, 2304, 2),
            Err(PreprocessError::Config(_))
        ));
        for extra in [
            r#", "do_normalize": true, "do_resize": false"#,
            r#", "do_normalize": true, "do_rescale": false"#,
            r#", "do_normalize": true, "rescale_factor": 0.5"#,
            // Bilinear resizes to the same grid but different pixels, and
            // nothing downstream would notice.
            r#", "do_normalize": true, "resample": 2"#,
        ] {
            let cfg: PreprocessConfig =
                serde_json::from_str(&format!("{{{base}{extra}}}")).unwrap();
            assert!(
                matches!(
                    QwenPreprocessor::new(profile, cfg, 2304, 2),
                    Err(PreprocessError::Config(_))
                ),
                "{extra}"
            );
        }
        // Zero image_std would poison every pixel with inf; a config error.
        let cfg: PreprocessConfig = serde_json::from_str(
            r#"{"patch_size": 16, "pooling_kernel_size": 2,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.0, 0.5, 0.5],
                "do_normalize": true}"#,
        )
        .unwrap();
        assert!(matches!(
            QwenPreprocessor::new(profile, cfg, 2304, 2),
            Err(PreprocessError::Config(_))
        ));
        // Geometry disagreeing with the profile (merge 3 vs 2).
        let cfg: PreprocessConfig = serde_json::from_str(
            r#"{"patch_size": 16, "pooling_kernel_size": 3,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "do_normalize": true}"#,
        )
        .unwrap();
        assert!(matches!(
            QwenPreprocessor::new(profile, cfg, 2304, 2),
            Err(PreprocessError::Config(_))
        ));
        // A non-smart-resize profile is not this preprocessor's path.
        let cfg: PreprocessConfig = serde_json::from_str("{}").unwrap();
        assert!(matches!(
            QwenPreprocessor::new(multimodal::profile("gemma4").unwrap(), cfg, 2304, 2),
            Err(PreprocessError::Config(_))
        ));
    }

    #[test]
    fn preprocess_rejects_bomb_dimensions_and_bad_bytes() {
        let p = preprocessor();
        // Header-only PNG declaring 400 MPx: must be TooLarge (pre-decode),
        // not Decode (which running the decoder on truncated data would give).
        let mut bomb = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        bomb.extend_from_slice(&[0, 0, 0, 13]);
        bomb.extend_from_slice(b"IHDR");
        bomb.extend_from_slice(&20_000u32.to_be_bytes());
        bomb.extend_from_slice(&20_000u32.to_be_bytes());
        bomb.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
        assert!(matches!(
            p.preprocess(&bomb),
            Err(PreprocessError::TooLarge(_))
        ));
        assert!(matches!(
            p.preprocess(b"not an image"),
            Err(PreprocessError::Decode(_))
        ));
    }

    #[test]
    fn pack_rejects_an_empty_batch() {
        assert!(matches!(
            preprocessor().pack(&[]),
            Err(PreprocessError::Layout(_))
        ));
    }

    #[test]
    fn decode_drops_alpha_like_pil_convert_rgb() {
        // MAX's qwen3vl `_load_image` uses PIL `convert("RGB")`, which keeps
        // the RGB under-color of transparent pixels (unlike the gemma4 path's
        // white-composite). A fully transparent red pixel must stay red.
        use image::RgbaImage;
        let mut rgba = RgbaImage::new(256, 256);
        for px in rgba.pixels_mut() {
            *px = image::Rgba([200, 10, 10, 0]);
        }
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(rgba)
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();
        let (img, _) = preprocessor().preprocess(&buf.into_inner()).unwrap();
        // Channel 0 of the first patch value: (200 - 127.5) / 127.5.
        let expected = (200.0f32 - 127.5) / 127.5;
        assert!((img.pixel_values[0] - expected).abs() < 1e-6);
    }

    /// On-demand pixel dump for the resample-parity measurement: writes each
    /// image case's `pixel_values` as raw f32 LE to `$VP_QWEN_DUMP/<name>.bin`
    /// for `parity/qwen_goldens_reference.py --compare <name> <bin>`. Drive
    /// with: `VP_QWEN_DUMP=/tmp cargo test -p vision-preprocess
    /// dump_qwen_pixel_values -- --ignored`.
    #[test]
    #[ignore = "on-demand resample-parity dump; set VP_QWEN_DUMP"]
    fn dump_qwen_pixel_values() {
        let dir = std::env::var("VP_QWEN_DUMP").expect("set VP_QWEN_DUMP to an output dir");
        let g = goldens();
        let p = preprocessor();
        for case in &g.image_cases {
            let (img, _) = p.preprocess(&case_image_bytes(case)).unwrap();
            let bytes: Vec<u8> = img
                .pixel_values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let path = format!("{dir}/{}.bin", case.name);
            std::fs::write(&path, bytes).unwrap();
            eprintln!("wrote {path}");
        }
    }

    fn video_preprocessor() -> QwenPreprocessor {
        let cfg: PreprocessConfig = serde_json::from_str(
            r#"{"patch_size": 16, "pooling_kernel_size": 2,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "do_normalize": true}"#,
        )
        .unwrap();
        QwenPreprocessor::new_video(multimodal::profile("qwen3_5").unwrap(), cfg, 2304, 2).unwrap()
    }

    /// A frame of one flat colour, so a temporal slot's provenance is readable
    /// straight off the packed row.
    fn flat_frame(w: u32, h: u32, value: u8) -> RgbImage {
        RgbImage::from_pixel(w, h, image::Rgb([value, value, value]))
    }

    /// The whole point of the clip path: consecutive frames occupy the two
    /// temporal slots of one patch row. If this ever duplicates a single
    /// frame the way the still path does, a clip's motion is silently
    /// discarded and every answer about it is confabulated from frame 0.
    #[test]
    fn clip_temporal_slots_hold_distinct_frames() {
        let p = video_preprocessor();
        // 64x64 stays 64x64 at 2 frames (well inside the clip budget), so the
        // flat colours survive the resample exactly.
        let frames = vec![flat_frame(64, 64, 0), flat_frame(64, 64, 255)];
        let clip = p.preprocess_clip(&frames).unwrap();
        assert_eq!(clip.grid_t, 1);
        assert_eq!((clip.grid_h, clip.grid_w), (4, 4));
        assert_eq!(clip.patch_dim, 1536);

        // Row layout is [channel][temporal][py][px]; slot 0 is frame 0 (0 ->
        // -1.0 after the fused transform) and slot 1 is frame 1 (255 -> 1.0).
        let patch = 16usize;
        for row in 0..clip.num_patches {
            let base = row * clip.patch_dim;
            for c in 0..3 {
                let slot0 = base + (c * 2 * patch) * patch;
                let slot1 = slot0 + patch * patch;
                assert_eq!(
                    clip.pixel_values[slot0], -1.0,
                    "row {row} channel {c} temporal slot 0 should be frame 0"
                );
                assert_eq!(
                    clip.pixel_values[slot1], 1.0,
                    "row {row} channel {c} temporal slot 1 should be frame 1"
                );
            }
        }
    }

    /// An odd frame count pads by repeating the LAST frame, so the final
    /// temporal patch is full and carries that frame twice.
    #[test]
    fn odd_frame_count_repeats_the_last_frame() {
        let p = video_preprocessor();
        let frames = vec![
            flat_frame(64, 64, 0),
            flat_frame(64, 64, 255),
            flat_frame(64, 64, 255),
        ];
        let clip = p.preprocess_clip(&frames).unwrap();
        // 3 frames -> t_bar 4 -> grid_t 2.
        assert_eq!(clip.grid_t, 2);
        assert_eq!(clip.num_patches, 2 * 4 * 4);
        let patch = 16usize;
        // Second temporal patch: both slots are the repeated last frame.
        let base = (4 * 4) * clip.patch_dim; // first row of t = 1
        let slot0 = base;
        let slot1 = base + patch * patch;
        assert_eq!(clip.pixel_values[slot0], 1.0);
        assert_eq!(clip.pixel_values[slot1], 1.0);
    }

    /// The clip grid must agree with the registry's `clip_layout`, which is
    /// itself pinned to the transformers reference -- so a pixel-path change
    /// cannot drift from the token count the router splices.
    #[test]
    fn clip_grid_matches_the_registry_layout() {
        let p = video_preprocessor();
        let video = multimodal::profile("qwen3_5").unwrap().video().unwrap();
        for &(t, side) in &[(2u32, 64u32), (4, 224), (8, 96)] {
            let frames: Vec<RgbImage> = (0..t).map(|i| flat_frame(side, side, i as u8)).collect();
            let clip = p.preprocess_clip(&frames).unwrap();
            let want = video.clip_layout(t, side, side).unwrap();
            assert_eq!(
                (clip.grid_t, clip.grid_h, clip.grid_w),
                (want.grid_t, want.grid_h, want.grid_w),
                "{t} frames of {side}x{side}"
            );
            assert_eq!(clip.num_soft_tokens, want.token_count as usize);
        }
    }

    /// A real MP4 through the whole clip path: decode, sample per the fps
    /// rule, resize as a unit, patchify with temporal pairs.
    ///
    /// The fixture is 16 frames at 8 fps of 64x64, so the rule samples
    /// `int(16/8*2) = 4` frames, giving `t_bar = 4`, `grid_t = 2` and a 64x64
    /// target (well inside the clip budget) -> 2*4*4 = 32 rows, 8 tokens.
    #[test]
    fn preprocesses_a_real_clip_from_bytes() {
        const CLIP: &[u8] = include_bytes!("../../multimodal/testdata/tiny_16f_8fps_64x64.mp4");
        let p = video_preprocessor();
        let meta = multimodal::parse_mp4_metadata(CLIP).unwrap();
        assert_eq!(meta.frame_count, 16);
        let want_frames =
            multimodal::qwen_sampled_frame_count(meta.frame_count as usize, meta.effective_fps());
        assert_eq!(want_frames, 4, "16 frames at 8 fps sample to 4 at 2 fps");

        let clip = p.preprocess_video_clip(CLIP).unwrap();
        assert_eq!((clip.grid_t, clip.grid_h, clip.grid_w), (2, 4, 4));
        assert_eq!(clip.patch_dim, 1536);
        assert_eq!(clip.num_patches, 32);
        assert_eq!(clip.num_soft_tokens, 8);
        assert_eq!(clip.pixel_values.len(), 32 * 1536);
        // Real decoded frames, so the rows must not be uniform -- an all-equal
        // buffer would mean the decode silently produced blank frames.
        let first = clip.pixel_values[0];
        assert!(
            clip.pixel_values.iter().any(|v| *v != first),
            "decoded clip pixels are uniform; the decode produced blank frames"
        );
        // The grid must agree with the registry, which is pinned to the
        // reference.
        let want = p.tower.clip_layout(want_frames as u32, 64, 64).unwrap();
        assert_eq!(
            (clip.grid_t, clip.grid_h, clip.grid_w),
            (want.grid_t, want.grid_h, want.grid_w)
        );
    }

    /// A non-MP4 payload is a typed decode rejection, not a panic, and a
    /// non-H.264 track is refused before any decode is attempted.
    #[test]
    fn clip_path_rejects_bad_containers() {
        let p = video_preprocessor();
        assert!(matches!(
            p.preprocess_video_clip(b"not an mp4 at all"),
            Err(PreprocessError::Decode(_))
        ));
    }

    /// A clip's bilinear position tables are SHORTER than its patch rows,
    /// because the learned position grid is interpolated once per frame rather
    /// than once per temporal patch. Conflating the two counts is exactly what
    /// made the engine's input validation panic on every video request while
    /// staying correct for every image, so pin both counts here.
    #[test]
    fn a_clip_packs_fewer_position_rows_than_patch_rows() {
        let p = video_preprocessor();
        // 4 frames of 64x64 -> grid (2, 4, 4): 32 patch rows, 16 spatial rows.
        let frames: Vec<RgbImage> = (0..4).map(|i| flat_frame(64, 64, i * 60)).collect();
        let clip = p.preprocess_clip(&frames).unwrap();
        let packed = p.pack(std::slice::from_ref(&clip)).unwrap();

        assert_eq!(packed.num_patches, 32, "sum(t * h * w)");
        assert_eq!(packed.num_position_rows, 16, "sum(h * w), no temporal tile");
        assert_ne!(
            packed.num_patches, packed.num_position_rows,
            "a clip must exercise the two counts differing"
        );
        assert_eq!(packed.weights.len(), 4 * packed.num_position_rows);
        assert_eq!(packed.indices.len(), 4 * packed.num_position_rows);
        // The rotary ids DO tile by t, so they follow the patch rows.
        assert_eq!(packed.vision_position_ids.len(), 2 * packed.num_patches);
        assert_eq!(packed.pixel_values.len(), packed.num_patches * 1536);
    }

    /// Diagnostic: a clip's bilinear indices must stay inside the learned
    /// position table, and its `cu_seqlens` must carry one window per temporal
    /// patch. Prints the packed geometry so a graph-side out-of-bounds can be
    /// attributed to the pack side or ruled out.
    #[test]
    fn clip_pack_geometry_is_in_bounds() {
        let p = video_preprocessor();
        let frames: Vec<RgbImage> = (0..4).map(|i| flat_frame(64, 64, i * 60)).collect();
        let clip = p.preprocess_clip(&frames).unwrap();
        let packed = p.pack(std::slice::from_ref(&clip)).unwrap();
        let table = 48 * 48; // int(sqrt(num_position_embeddings=2304))^2
        let max_idx = packed.indices.iter().copied().max().unwrap();
        let min_idx = packed.indices.iter().copied().min().unwrap();
        eprintln!(
            "clip grid=({},{},{}) patches={} pos_rows={} idx=[{},{}] table={} \
             cu_seqlens={:?} max_seqlen={} pos_ids_len={} max_grid_size={}",
            clip.grid_t,
            clip.grid_h,
            clip.grid_w,
            packed.num_patches,
            packed.num_position_rows,
            min_idx,
            max_idx,
            table,
            packed.cu_seqlens,
            packed.max_seqlen,
            packed.vision_position_ids.len(),
            packed.max_grid_size,
        );
        assert!(min_idx >= 0 && max_idx < table, "indices escape the table");
    }

    /// A still image keeps the two counts equal, which is why the confusion
    /// survived: every image test would pass either way.
    #[test]
    fn an_image_packs_equal_position_and_patch_rows() {
        let p = preprocessor();
        let (img, _) = p.preprocess(&png_bytes(&synth_image(256, 256))).unwrap();
        let packed = p.pack(std::slice::from_ref(&img)).unwrap();
        assert_eq!(packed.num_patches, packed.num_position_rows);
        assert_eq!(packed.weights.len(), 4 * packed.num_patches);
    }

    /// The image constructor must refuse the video config and vice versa: the
    /// two budgets differ by orders of magnitude, so a crossed binding is a
    /// silent mis-size rather than an obvious failure.
    #[test]
    fn clip_path_requires_the_video_config() {
        let qwen = multimodal::profile("qwen3_5").unwrap();
        let cfg: PreprocessConfig = serde_json::from_str(
            r#"{"patch_size": 16, "pooling_kernel_size": 2,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "do_normalize": true}"#,
        )
        .unwrap();
        // gemma4's video is per-frame, not a whole-clip config.
        let g4 = multimodal::profile("gemma4").unwrap();
        assert!(matches!(
            QwenPreprocessor::new_video(g4, cfg.clone(), 2304, 2),
            Err(PreprocessError::Config(_))
        ));
        // An image-bound preprocessor has no clip layout to offer.
        let img_bound = QwenPreprocessor::new(qwen, cfg, 2304, 2).unwrap();
        let frames = vec![flat_frame(64, 64, 0), flat_frame(64, 64, 255)];
        assert!(matches!(
            img_bound.preprocess_clip(&frames),
            Err(PreprocessError::Layout(_))
        ));
    }
}
