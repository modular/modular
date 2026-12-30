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
//! Image layout: pixel dimensions -> (patch grid, placeholder token count),
//! without decoding or resampling pixels.
//!
//! `token_count` is the number of image placeholder tokens the prompt expands
//! to. The routing block-hash chain runs over the full token sequence including
//! those placeholders, so this count must equal what MAX Serve's preprocessing
//! produces or the orchestrator's block hashes diverge from the engine's (a
//! silent cache miss). The cross-MAX golden (`internal/multimodal/testdata`)
//! pins it to MAX's serve output.
//!
//! The math is model-generic: it reads a [`Profile`]'s [`VisionConfig`] (its
//! [`ResizeStrategy`] and sizes) and applies it. The config's declared
//! [`VideoLayoutMode`] picks the entry point: Qwen3-VL's video `smart_resize`
//! budget spans the whole clip, so it is reached through
//! [`VisionConfig::clip_layout`] rather than the per-frame
//! [`VisionConfig::layout`], and a MiniMax-M3 clip (`PerSegmentedClip`) is
//! laid out by `minimax_m3::video`, which resizes its frames here.

use std::{error::Error, fmt};

use crate::profile::{Profile, ResizeStrategy, VideoLayoutMode, VisionConfig};

/// `inkling/processor.py` `_scaled_size`: the `(width, height)` Inkling
/// resizes a `width` x `height` image to. The long edge grows toward
/// `upscale_long_edge` by at most `max_upscale` times and never shrinks; each
/// side scales by the same f64 ratio and rounds half up, in the reference's
/// operation order.
#[must_use]
#[expect(
    clippy::float_cmp,
    reason = "the reference skips the resize on an exact 1.0 ratio"
)]
pub fn inkling_scaled_size(
    width: u32,
    height: u32,
    max_upscale: u32,
    upscale_long_edge: u32,
) -> (u32, u32) {
    let long_edge = width.max(height);
    let target = (f64::from(long_edge) * f64::from(max_upscale))
        .min(f64::from(upscale_long_edge.max(long_edge)));
    let ratio = target / f64::from(long_edge);
    if ratio == 1.0 {
        return (width, height);
    }
    // The scaled long edge is at most `max(upscale_long_edge, long_edge)`, so
    // both sides fit u32.
    let scale = |side: u32| ((f64::from(side) * ratio + 0.5).floor() as u32).max(1);
    (scale(width), scale(height))
}

/// `kimi_k3_modulev3/vision_processor.py` `navit_resize_image`: Kimi K3's
/// unpadded `(width, height)` after its floor-patch and side budgets, in the
/// reference's operation order. [`VisionConfig::layout`] adds the
/// bottom/right padding. The caller validates positive source dimensions,
/// patch size and budgets.
#[must_use]
pub fn kimi_k3_content_size(
    width: u32,
    height: u32,
    patch_size: u32,
    in_patch_limit: u32,
    patch_limit_on_one_side: u32,
) -> (u32, u32) {
    let side = patch_limit_on_one_side * patch_size;
    let floor_patches =
        u64::from((width / patch_size).max(1)) * u64::from((height / patch_size).max(1));
    let scale = 1.0_f64
        .min((f64::from(in_patch_limit) / floor_patches as f64).sqrt())
        .min(f64::from(side) / f64::from(width))
        .min(f64::from(side) / f64::from(height));
    let w = ((f64::from(width) * scale) as u32).clamp(1, side);
    let h = ((f64::from(height) * scale) as u32).clamp(1, side);
    (w, h)
}

/// One image's patch grid and the placeholder token count it expands to.
/// `token_count` excludes any model markers (gemma4's boi/eoi and M3's
/// begin/end-of-image are added at the token-span layer, not here).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Layout {
    /// Temporal grid extent (1 for a single image).
    pub grid_t: u32,
    /// Patch-grid height (resized height / patch size).
    pub grid_h: u32,
    /// Patch-grid width (resized width / patch size).
    pub grid_w: u32,
    /// Number of placeholder tokens the image expands to in the prompt.
    pub token_count: u32,
}

/// A split LFM2-VL image's tile grid and the markers of its span
/// ([`ResizeStrategy::Lfm2VlTiles`]).
///
/// The span is the begin marker, then for each tile in row-major order its
/// marker and `tile_tokens` placeholders, then the thumbnail marker and
/// `thumbnail_tokens` placeholders, then the end marker. The tower emits the
/// tiles' rows in that order, then the thumbnail's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TileGrid {
    /// Tile rows.
    pub rows: u32,
    /// Tile columns.
    pub cols: u32,
    /// Placeholders per tile.
    pub tile_tokens: u32,
    /// Placeholders of the thumbnail.
    pub thumbnail_tokens: u32,
    /// The marker before the tile in row 1, column 1.
    pub tile_marker_base: i32,
    /// Columns per row of the marker table.
    pub tile_marker_stride: u32,
    /// The marker before the thumbnail.
    pub thumbnail_marker: i32,
}

impl TileGrid {
    /// The placeholders of the whole image: every tile's, then the
    /// thumbnail's.
    #[must_use]
    pub fn token_count(&self) -> u32 {
        self.rows * self.cols * self.tile_tokens + self.thumbnail_tokens
    }

    /// The marker before the tile in `row` and `col`, both counted from 0.
    #[must_use]
    pub fn tile_marker(&self, row: u32, col: u32) -> i32 {
        let id =
            i64::from(self.tile_marker_base) + marker_offset(row, col, self.tile_marker_stride);
        // The config check bounds the table to i32, so the cast cannot wrap.
        #[allow(clippy::cast_possible_truncation)]
        let id = id as i32;
        id
    }
}

/// How far the marker before the tile in `row` and `col` (from 0) sits past
/// the first tile's marker.
fn marker_offset(row: u32, col: u32, stride: u32) -> i64 {
    i64::from(row) * i64::from(stride) + i64::from(col)
}

/// The first and last tile-marker ids of an LFM2-VL marker table of
/// `max_tiles` rows and columns, `stride` ids per row, starting at `base`.
#[must_use]
pub fn lfm2_vl_tile_markers(base: i32, stride: u32, max_tiles: u32) -> (i64, i64) {
    let last = max_tiles.saturating_sub(1);
    (
        i64::from(base),
        i64::from(base) + marker_offset(last, last, stride),
    )
}

/// Why a layout could not be computed. These mirror the conditions under which
/// MAX's preprocessing raises, so the orchestrator rejects (routes media-blind
/// for) exactly the inputs the engine would reject. An unknown model is not a
/// layout error: it is a [`profile`](crate::profile) `None` at startup, before a
/// layout is ever requested.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayoutError {
    /// A dimension was zero.
    NonPositiveDimension,
    /// `max(h, w) / min(h, w)` exceeded [`MAX_RATIO`] (`smart_resize` towers).
    AspectRatioTooExtreme,
    /// The resized grid exceeds MAX's post-resize total-pixel cap
    /// (`check_total_pixels`); the `smart_resize` long-side branch can produce
    /// it. Also an Inkling source past [`MAX_IMAGE_PIXELS`], or a strip
    /// narrower than a patch whose padded patch grid passes twice that cap:
    /// the only bounds that strategy has.
    ExceedsTotalPixels,
    /// A resize produced a side of zero pixels: gemma4's
    /// aspect-ratio-preserving 0x0 target, or a DeepSeek-V4.1 letterbox that
    /// rounds the short side of a long strip to zero.
    ZeroResize,
    /// Aspect-ratio-preserving resize exceeded the patch budget.
    ExceedsPatchBudget,
    /// A side was smaller than one resize `factor`. The reference's video
    /// `smart_resize` raises here rather than clamping up, which the image
    /// function does, so a 16x16 frame is a rejection and not a 32x32 resize.
    DimensionBelowFactor,
    /// A clip layout was asked of a per-frame config, or a frame layout of a
    /// per-clip one. Distinguishes a caller using the wrong entry point from
    /// a model that serves no video at all.
    WrongVideoLayoutMode,
    /// The frame count was zero.
    NonPositiveFrameCount,
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LayoutError::NonPositiveDimension => write!(f, "image dimensions must be positive"),
            LayoutError::AspectRatioTooExtreme => {
                write!(f, "aspect ratio must be at most {MAX_RATIO}")
            }
            LayoutError::ExceedsTotalPixels => {
                write!(f, "resized image exceeds the total-pixel cap")
            }
            LayoutError::ZeroResize => write!(f, "image resizes to zero pixels on a side"),
            LayoutError::ExceedsPatchBudget => write!(f, "image exceeds the patch budget"),
            LayoutError::DimensionBelowFactor => {
                write!(f, "each side must be at least the resize factor")
            }
            LayoutError::WrongVideoLayoutMode => {
                write!(f, "wrong layout entry point for this model's video mode")
            }
            LayoutError::NonPositiveFrameCount => write!(f, "frame count must be positive"),
        }
    }
}

impl Error for LayoutError {}

/// Maximum long/short aspect ratio (Qwen-VL / M3 `smart_resize` guard).
pub const MAX_RATIO: f64 = 200.0;

/// Hard cap on a source image's header-declared pixel count, 64 mebipixels
/// (8192 x 8192). `vision-preprocess` enforces it before it allocates a pixel
/// buffer (its doc gives the sizing), and the Inkling layout enforces it too:
/// that strategy never shrinks an image and so has no resize budget of its
/// own, and without a cap a header alone could declare billions of
/// placeholder tokens for the orchestrator to splice. The other strategies'
/// budgets bound their token counts regardless of the source size.
pub const MAX_IMAGE_PIXELS: u64 = 64 * 1024 * 1024;

/// A video frame's long-side target and the size it is patched at, as
/// `(height, width)` pairs ([`VisionConfig::video_frame_resize`]).
pub(crate) type FrameResize = ((u32, u32), (u32, u32));

/// Python `round(n / factor) * factor` with round-half-to-even, clamped to >= 0.
fn round_by_factor(n: f64, factor: u32) -> u32 {
    let r = (n / f64::from(factor)).round_ties_even().max(0.0);
    (r as u32) * factor
}

fn floor_by_factor(n: f64, factor: u32) -> u32 {
    let r = (n / f64::from(factor)).floor().max(0.0);
    (r as u32) * factor
}

fn ceil_by_factor(n: f64, factor: u32) -> u32 {
    let r = (n / f64::from(factor)).ceil().max(0.0);
    (r as u32) * factor
}

/// `lfm2_vl/image_processing_lfm2_vl.py` `_get_grid_layout`: the
/// `(cols, rows)` tile grid whose aspect ratio is nearest the image's, among
/// the grids of `min_tiles..=max_tiles` tiles.
///
/// The reference orders the candidates by tile count, and within one count
/// by Python's set iteration order. Here that order is plain `(cols, rows)`.
/// The two orders can disagree only on an exact tie between two grids of one
/// count, such as `(1, 2)` and `(2, 1)` for a 1000x800 image when
/// `max_tiles` is 3. For d1-3B's `2..=10` range a strictly nearer grid, such
/// as `(2, 2)`, always beats such a tie, so the order never decides its grid.
/// The golden sweep checks sizes only in that range; other ranges are not
/// shown to match the reference on ties.
#[expect(
    clippy::float_cmp,
    reason = "the reference breaks exact ties by image area"
)]
fn lfm2_vl_grid(
    width: u32,
    height: u32,
    min_tiles: u32,
    max_tiles: u32,
    tile_size: u32,
) -> (u32, u32) {
    let mut grids: Vec<(u32, u32)> = (1..=max_tiles)
        .flat_map(|cols| (1..=max_tiles).map(move |rows| (cols, rows)))
        .filter(|&(cols, rows)| (min_tiles..=max_tiles).contains(&(cols * rows)))
        .collect();
    grids.sort_by_key(|&(cols, rows)| cols * rows);
    let aspect = f64::from(width) / f64::from(height);
    let area = f64::from(width) * f64::from(height);
    let mut best = (1, 1);
    let mut best_diff = f64::INFINITY;
    for (cols, rows) in grids {
        let diff = (aspect - f64::from(cols) / f64::from(rows)).abs();
        if diff < best_diff {
            best_diff = diff;
            best = (cols, rows);
        } else if diff == best_diff {
            // An equally near grid wins when the image fills more than half
            // its area.
            let target = f64::from(tile_size) * f64::from(tile_size) * f64::from(cols * rows);
            if area > 0.5 * target {
                best = (cols, rows);
            }
        }
    }
    best
}

/// `deepseekV41/image_processor.py` `_num_tokens`: the span positions of a
/// `rows` x `cols` merged grid. Each row ends with a newline position, and a
/// start and an end position frame the rows. `None` when the count does not
/// fit `u64`, which is past every span cap.
fn deepseek_v41_span(rows: u64, cols: u64) -> Option<u64> {
    rows.checked_mul(cols.checked_add(1)?)?.checked_add(2)
}

/// `CPython`'s `hash` for a tuple of machine ints: the `xxHash`-derived
/// accumulator of `Objects/tupleobject.c` (64-bit `Py_uhash_t` branch,
/// `CPython` 3.8 and later), whose lane inputs are the ints' own hashes
/// (identity for small non-negative values). Deterministic across processes
/// and `PYTHONHASHSEED` (int-tuple hashing never consults the seed), which is
/// what lets `muse_smart_resize` reproduce the reference's set-iteration
/// tie-break below.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "wrapping arithmetic is C's own, on purpose"
)]
fn cpython_tuple_hash(lanes: [i64; 2]) -> u64 {
    const PRIME_1: u64 = 11400714785074694791;
    const PRIME_2: u64 = 14029467366897019727;
    const PRIME_5: u64 = 2870177450012600261;
    let mut acc = PRIME_5;
    for lane in lanes {
        // `PyObject_Hash(int)` is the value itself modulo the word, as a
        // two's-complement bit pattern for negatives.
        let lane = lane as u64;
        acc = acc.wrapping_add(lane.wrapping_mul(PRIME_2));
        acc = acc.rotate_left(31);
        acc = acc.wrapping_mul(PRIME_1);
    }
    // `acc += len ^ (PRIME_5 ^ 3527539)`, 3527539 = 0x35D373; len is always 2.
    acc.wrapping_add(2 ^ (PRIME_5 ^ 0x35_D373))
}

impl VisionConfig {
    /// The resize multiple: output dimensions are multiples of
    /// `patch_size * merge_size` (MAX's `DEFAULT_FACTOR` for `smart_resize`,
    /// and `pooling * patch` for aspect-ratio-preserving).
    fn factor(&self) -> u32 {
        self.patch_size * self.merge_size
    }

    /// Computes the [`Layout`] for a `width` x `height` image under this tower:
    /// validates the dimensions, resizes per the tower's [`ResizeStrategy`], then
    /// derives the patch grid and placeholder `token_count`.
    ///
    /// This is the config-level entry point, for callers bound to one modality's
    /// config rather than a whole [`Profile`] (a video frame goes through the
    /// profile's [`video`](Profile::video) config; a still image can use
    /// [`Profile::image_layout`] directly).
    pub fn layout(
        &self,
        width: u32,
        height: u32,
        max_long_side_pixel: Option<i64>,
    ) -> Result<Layout, LayoutError> {
        if width == 0 || height == 0 {
            return Err(LayoutError::NonPositiveDimension);
        }
        // A clip-shaped config has no meaningful per-frame answer: a per-clip
        // resize depends on the frame count this entry point does not take,
        // and a segmented clip's frames resize by rules of their own. Refuse
        // rather than return a plausible number for one arbitrary frame.
        if self.video_layout_mode() != VideoLayoutMode::PerFrame {
            return Err(LayoutError::WrongVideoLayoutMode);
        }
        let (h_bar, w_bar) = self.resize(width, height, max_long_side_pixel)?;
        let grid_h = h_bar / self.patch_size;
        let grid_w = w_bar / self.patch_size;
        // Every strategy bounds the grid (the budgeted ones by their resize,
        // Inkling by `MAX_IMAGE_PIXELS`), so the count fits u32; should one
        // ever not, refuse rather than wrap.
        let token_count = if let Some(tiles) = self.tile_grid(width, height)? {
            tiles.token_count()
        } else {
            u32::try_from(self.span_positions(grid_h, grid_w))
                .map_err(|_| LayoutError::ExceedsTotalPixels)?
        };
        Ok(Layout {
            grid_t: 1,
            grid_h,
            grid_w,
            token_count,
        })
    }

    /// The `(rows, cols)` token grid one temporal patch of a [`Layout`] of
    /// this tower fills, `grid_t` of which make its `token_count` (one for an
    /// image): the merged patch grid, a column wider under `newline_per_row`,
    /// or `None` when the patch grid does not merge evenly into it. For a
    /// flat-span rule (DeepSeek-V4.1, and LFM2-VL, whose split image is
    /// several grids) it is `(1, token_count)`, so a caller must not read rows
    /// or columns from it.
    #[must_use]
    pub fn merged_grid(&self, layout: &Layout) -> Option<(u32, u32)> {
        let merge = self.merge_size;
        match self.strategy {
            ResizeStrategy::DeepseekV41Letterbox { .. } | ResizeStrategy::Lfm2VlTiles { .. } => {
                Some((1, layout.token_count))
            }
            ResizeStrategy::SmartResize { .. }
            | ResizeStrategy::AspectRatioPreserving { .. }
            | ResizeStrategy::VideoSmartResize { .. }
            | ResizeStrategy::MuseSmartResize { .. }
            | ResizeStrategy::KimiK3Navit { .. }
            | ResizeStrategy::InklingPatchRows { .. }
            | ResizeStrategy::Inkling2Blocks
            | ResizeStrategy::Glm5NextSmartResize { .. } => {
                let grid = (
                    layout.grid_h.checked_div(merge)?,
                    layout.grid_w.checked_div(merge)? + u32::from(self.newline_per_row()),
                );
                let cells = u64::from(layout.grid_t) * u64::from(grid.0) * u64::from(grid.1);
                (layout.grid_h.is_multiple_of(merge)
                    && layout.grid_w.is_multiple_of(merge)
                    && cells == u64::from(layout.token_count))
                .then_some(grid)
            }
        }
    }

    /// Whether each merged row ends with a newline placeholder (Hy4 VL).
    fn newline_per_row(&self) -> bool {
        matches!(
            self.strategy,
            ResizeStrategy::SmartResize {
                newline_per_row: true,
                ..
            }
        )
    }

    /// The placeholder positions a `grid_h` x `grid_w` patch grid takes in the
    /// prompt, which is also the embedding rows the encoder emits for it.
    fn span_positions(&self, grid_h: u32, grid_w: u32) -> u64 {
        let (grid_h, grid_w) = (u64::from(grid_h), u64::from(grid_w));
        let merge = u64::from(self.merge_size);
        match self.strategy {
            ResizeStrategy::DeepseekV41Letterbox { .. } => {
                deepseek_v41_span(grid_h.div_ceil(merge), grid_w.div_ceil(merge))
                    .unwrap_or(u64::MAX)
            }
            ResizeStrategy::SmartResize {
                newline_per_row: true,
                ..
            } => grid_h / merge * (grid_w / merge + 1),
            ResizeStrategy::SmartResize { .. }
            | ResizeStrategy::AspectRatioPreserving { .. }
            | ResizeStrategy::VideoSmartResize { .. }
            | ResizeStrategy::MuseSmartResize { .. }
            | ResizeStrategy::KimiK3Navit { .. }
            | ResizeStrategy::InklingPatchRows { .. }
            | ResizeStrategy::Inkling2Blocks
            | ResizeStrategy::Glm5NextSmartResize { .. }
            | ResizeStrategy::Lfm2VlTiles { .. } => grid_h * grid_w / (merge * merge),
        }
    }

    /// Computes the [`Layout`] for a whole CLIP of `num_frames` frames of
    /// `width` x `height` under this tower's video config.
    ///
    /// The returned `token_count` covers the entire clip, not one frame: a
    /// per-clip tower emits one `grid_thw` and the caller splices one
    /// placeholder run. `grid_t` is `t_bar / temporal_patch_size`, where
    /// `t_bar` rounds the frame count up to a multiple of the temporal patch
    /// (the reference repeats the last frame to pad).
    ///
    /// Only valid for a [`VideoLayoutMode::PerClip`] config; a per-frame video
    /// config (gemma4) keeps using [`layout`](Self::layout) once per frame.
    pub fn clip_layout(
        &self,
        num_frames: u32,
        width: u32,
        height: u32,
    ) -> Result<Layout, LayoutError> {
        if width == 0 || height == 0 {
            return Err(LayoutError::NonPositiveDimension);
        }
        if num_frames == 0 {
            return Err(LayoutError::NonPositiveFrameCount);
        }
        let (
            VideoLayoutMode::PerClip,
            ResizeStrategy::VideoSmartResize {
                temporal_patch_size,
                min_pixels,
                max_pixels,
            },
        ) = (self.video_layout_mode(), self.strategy)
        else {
            return Err(LayoutError::WrongVideoLayoutMode);
        };

        let (h_bar, w_bar) = self.video_smart_resize(
            num_frames,
            height,
            width,
            temporal_patch_size,
            min_pixels,
            max_pixels,
        )?;

        let t_bar = num_frames.div_ceil(temporal_patch_size) * temporal_patch_size;
        let grid_t = t_bar / temporal_patch_size;
        let grid_h = h_bar / self.patch_size;
        let grid_w = w_bar / self.patch_size;
        // The clip budget bounds t_bar*h_bar*w_bar, so the grid product is
        // bounded too; formed in u64 anyway so token_count cannot wrap.
        let merge = u64::from(self.merge_size) * u64::from(self.merge_size);
        let rows = u64::from(grid_t) * u64::from(grid_h) * u64::from(grid_w);
        Ok(Layout {
            grid_t,
            grid_h,
            grid_w,
            token_count: (rows / merge) as u32,
        })
    }

    /// `transformers` `qwen3_vl` video `smart_resize`: round each side to a
    /// multiple of [`factor`](Self::factor), then scale so the CLIP's
    /// `t_bar * h_bar * w_bar` lands inside `[min_pixels, max_pixels]`.
    ///
    /// Deliberately not folded into [`smart_resize`](Self::smart_resize): the
    /// reference's video function differs in ways that are easy to get wrong
    /// by sharing code. `beta` is formed from the RAW frame count, not `t_bar`;
    /// a side below one `factor` raises rather than clamping up; the
    /// over-budget branch floors each side to at least one `factor`; and there
    /// is no post-resize total-pixel rejection.
    fn video_smart_resize(
        &self,
        num_frames: u32,
        height: u32,
        width: u32,
        temporal_patch_size: u32,
        min_pixels: u64,
        max_pixels: u64,
    ) -> Result<(u32, u32), LayoutError> {
        let factor = self.factor();
        if height < factor || width < factor {
            return Err(LayoutError::DimensionBelowFactor);
        }
        let hi = f64::from(height.max(width));
        let lo = f64::from(height.min(width));
        if hi / lo > MAX_RATIO {
            return Err(LayoutError::AspectRatioTooExtreme);
        }

        let mut h_bar = round_by_factor(f64::from(height), factor);
        let mut w_bar = round_by_factor(f64::from(width), factor);
        let t_bar = num_frames.div_ceil(temporal_patch_size) * temporal_patch_size;

        // Raw pixel volume, which is what the reference's beta uses -- note it
        // takes num_frames, while the budget comparison takes t_bar.
        let raw = f64::from(num_frames) * f64::from(height) * f64::from(width);
        let volume = u64::from(t_bar) * u64::from(h_bar) * u64::from(w_bar);
        if volume > max_pixels {
            let beta = (raw / max_pixels as f64).sqrt();
            h_bar = floor_by_factor(f64::from(height) / beta, factor).max(factor);
            w_bar = floor_by_factor(f64::from(width) / beta, factor).max(factor);
        } else if volume < min_pixels {
            let beta = (min_pixels as f64 / raw).sqrt();
            h_bar = ceil_by_factor(f64::from(height) * beta, factor);
            w_bar = ceil_by_factor(f64::from(width) * beta, factor);
        }
        Ok((h_bar, w_bar))
    }

    fn kimi_k3_navit_resize(
        &self,
        width: u32,
        height: u32,
        in_patch_limit: u32,
        patch_limit_on_one_side: u32,
    ) -> Result<(u32, u32), LayoutError> {
        let patch = self.patch_size;
        let (w, h) = kimi_k3_content_size(
            width,
            height,
            patch,
            in_patch_limit,
            patch_limit_on_one_side,
        );
        let factor = self.factor();
        let padded = (h.div_ceil(factor) * factor, w.div_ceil(factor) * factor);
        if padded.0 / patch > patch_limit_on_one_side || padded.1 / patch > patch_limit_on_one_side
        {
            return Err(LayoutError::ExceedsPatchBudget);
        }
        Ok(padded)
    }

    /// Resized `(h_bar, w_bar)` for a `width` x `height` image under this tower's
    /// [`ResizeStrategy`]. `max_long_side_pixel` is the raw `MiniMax` hint as the
    /// request carries it (`None` when omitted); strategies that do not use it
    /// (gemma4) ignore it. The hint semantics are documented on
    /// [`Profile::image_layout`].
    fn resize(
        &self,
        width: u32,
        height: u32,
        max_long_side_pixel: Option<i64>,
    ) -> Result<(u32, u32), LayoutError> {
        match self.strategy {
            ResizeStrategy::SmartResize {
                min_pixels,
                max_pixels,
                min_short_side_pixel,
                default_max_long_side_pixel,
                ..
            } => {
                // A tower with the long-side branch disabled (default 0, e.g.
                // qwen3_5) ignores the hint entirely: MAX's qwen3vl image path
                // always calls smart_resize with the area budget alone, and
                // the hint is a MiniMax request extension with no meaning for
                // such a family. `content_key_tier` mirrors this (constant 0).
                let effective = if default_max_long_side_pixel == 0 {
                    0
                } else {
                    max_long_side_pixel.unwrap_or(i64::from(default_max_long_side_pixel))
                };
                let max_long = if effective > 0 {
                    Some(effective.min(i64::from(u32::MAX)) as u32)
                } else {
                    None // present non-positive hint -> area-budget branch, matching MAX
                };
                self.smart_resize(
                    height,
                    width,
                    min_pixels,
                    max_pixels,
                    max_long,
                    min_short_side_pixel,
                )
            }
            ResizeStrategy::KimiK3Navit {
                in_patch_limit,
                patch_limit_on_one_side,
            } => self.kimi_k3_navit_resize(width, height, in_patch_limit, patch_limit_on_one_side),
            ResizeStrategy::AspectRatioPreserving { max_patches } => {
                self.aspect_ratio_preserving(height, width, max_patches)
            }
            // Muse ignores the hint like any other hint-free tower.
            ResizeStrategy::MuseSmartResize { max_tokens } => {
                Self::muse_smart_resize(height, width, self.factor(), max_tokens)
            }
            ResizeStrategy::InklingPatchRows {
                max_upscale,
                upscale_long_edge,
            } => {
                // The caps are the only bound on this strategy's token count;
                // the engine refuses the same images before decoding.
                if u64::from(width) * u64::from(height) > MAX_IMAGE_PIXELS {
                    return Err(LayoutError::ExceedsTotalPixels);
                }
                let (w, h) = inkling_scaled_size(width, height, max_upscale, upscale_long_edge);
                let patch = self.patch_size;
                // Columns always add one of pure padding, even at a patch
                // multiple. The cap keeps each side at most 2^26, so neither
                // product wraps.
                let padded = (h.div_ceil(patch) * patch, (w / patch + 1) * patch);
                // Padding to whole patches grows a strip narrower than a
                // patch up to `patch` times (1 x 2^26 pads to 40 x 2^26), so
                // the source cap alone does not bound the patch tensor. Each
                // padded side is under `side + patch`, and sides of at least
                // a patch with `h * w <= cap` sum to at most
                // `patch + cap / patch`, so every such source pads to under
                // `2 * (cap + patch^2)`. Only a strip past that is refused.
                let patch = u64::from(patch);
                let max_padded = 2 * (MAX_IMAGE_PIXELS + patch * patch);
                if u64::from(padded.0) * u64::from(padded.1) > max_padded {
                    return Err(LayoutError::ExceedsTotalPixels);
                }
                Ok(padded)
            }
            ResizeStrategy::Inkling2Blocks => {
                // As for Inkling, the caps are the only bound on the token
                // count, and the engine refuses the same images.
                if u64::from(width) * u64::from(height) > MAX_IMAGE_PIXELS {
                    return Err(LayoutError::ExceedsTotalPixels);
                }
                let block = self.factor();
                let padded = (
                    height.div_ceil(block) * block,
                    width.div_ceil(block) * block,
                );
                // Inkling's padded-grid bound with a block in place of a
                // patch: only a strip narrower than a block pads past it.
                let block = u64::from(block);
                let max_padded = 2 * (MAX_IMAGE_PIXELS + block * block);
                if u64::from(padded.0) * u64::from(padded.1) > max_padded {
                    return Err(LayoutError::ExceedsTotalPixels);
                }
                Ok(padded)
            }
            // A still counts as one temporal patch of replicated frames.
            ResizeStrategy::Glm5NextSmartResize {
                temporal_patch_size,
                min_tokens,
                max_tokens,
                ..
            } => crate::glm5_next::smart_resize(
                temporal_patch_size,
                height,
                width,
                temporal_patch_size,
                self.factor(),
                min_tokens,
                max_tokens,
            ),
            ResizeStrategy::DeepseekV41Letterbox {
                min_pixels,
                max_span_tokens,
            } => self.deepseek_v41_letterbox(height, width, min_pixels, max_span_tokens),
            ResizeStrategy::Lfm2VlTiles {
                min_image_tokens,
                max_image_tokens,
                ..
            } => Ok(self.lfm2_vl_smart_resize(height, width, min_image_tokens, max_image_tokens)),
            // Unreachable via `layout`, which refuses a per-clip config before
            // resizing; spelled out rather than caught by a wildcard so adding
            // a strategy stays a compile error here.
            ResizeStrategy::VideoSmartResize { .. } => Err(LayoutError::WrongVideoLayoutMode),
        }
    }

    /// `muse_glimmer/image_processor.py` `smart_resize`: the ideal grid in
    /// `factor` (= `patch * merge`) units, scaled by `sqrt(cap / ideal)` when
    /// over the merged-token budget, then the floor/ceil candidate whose
    /// aspect is closest to the source's. A thin image whose only surviving
    /// candidate would exceed the cap falls back to capping the long side at
    /// `max_tokens // short`, as the reference does (no clamp of the raw
    /// sides anywhere). Returns the PIXEL target `grid * factor`.
    fn muse_smart_resize(
        height: u32,
        width: u32,
        factor: u32,
        max_tokens: u32,
    ) -> Result<(u32, u32), LayoutError> {
        if height == 0 || width == 0 {
            return Err(LayoutError::NonPositiveDimension);
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "pixel dims are far below f64's exact range"
        )]
        let (h, w) = (f64::from(height), f64::from(width));
        let mut ideal_h = h / f64::from(factor);
        let mut ideal_w = w / f64::from(factor);
        let ratio = if ideal_h > 0.0 {
            ideal_w / ideal_h
        } else {
            1.0
        };
        if ideal_h * ideal_w > f64::from(max_tokens) {
            ideal_h = (f64::from(max_tokens) / ratio).sqrt();
            ideal_w = ideal_h * ratio;
        }
        // Python's `min(candidates, key=|h/w - H/W|)` breaks exact-aspect ties
        // (every square input: (fl,fl) and (ce,ce) both differ by 0) by the
        // iteration order of `set(itertools.product(...))`, which is CPython's
        // hash-table order over all-int tuples — deterministic (int-tuple
        // hashing is seed-independent) but rule-less: 500x500 picks the floor
        // candidate, 1000x1000 the ceil. Reproduce that order exactly:
        // insert the four pairs (deduped, product order) into a simulated
        // 8-slot table with CPython's set probe, then scan slots ascending.
        // Four entries never trigger a resize, so the table stays at 8 slots.
        // Pinned against CPython 3.14; delete once MAX's processor breaks
        // ties by a stated rule.
        let fl_h = ideal_h.floor() as i64;
        let ce_h = ideal_h.ceil() as i64;
        let fl_w = ideal_w.floor() as i64;
        let ce_w = ideal_w.ceil() as i64;
        let mut table = [None::<(i64, i64)>; 8];
        for &(ch, cw) in &[(fl_h, fl_w), (fl_h, ce_w), (ce_h, fl_w), (ce_h, ce_w)] {
            let hash = cpython_tuple_hash([ch, cw]);
            let mut i = (hash & 7) as usize;
            let mut perturb = hash;
            while table[i].is_some() && table[i] != Some((ch, cw)) {
                // Same pair twice (fl == ce): the set dedups on the first
                // insert, so a second hit stops the probe where it is.
                perturb >>= 5;
                i = (i * 5 + perturb as usize + 1) & 7;
            }
            table[i] = Some((ch, cw));
        }
        let mut best: Option<(i64, i64)> = None;
        let mut best_diff = f64::INFINITY;
        for slot in &table {
            let Some((ch, cw)) = *slot else { continue };
            if ch < 1 || cw < 1 || ch * cw > i64::from(max_tokens) {
                continue;
            }
            let diff = (f64::from(ch as u32) / f64::from(cw as u32) - h / w).abs();
            if diff < best_diff {
                best_diff = diff;
                best = Some((ch, cw));
            }
        }
        // Python's `round` is half-to-even; round_ties_even matches.
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "round_ties_even of values far below u32::MAX; the \
                      candidate filter has already bounded both to >= 1"
        )]
        let (grid_h, grid_w) = if let Some((h64, w64)) = best {
            (h64 as u32, w64 as u32)
        } else {
            let rh = ((ideal_h).round_ties_even() as i64).max(1);
            let rw = ((ideal_w).round_ties_even() as i64).max(1);
            if rh <= rw {
                (rh as u32, (rw.min(i64::from(max_tokens) / rh)) as u32)
            } else {
                ((rh.min(i64::from(max_tokens) / rw)) as u32, rw as u32)
            }
        };
        Ok((
            grid_h
                .checked_mul(factor)
                .ok_or(LayoutError::ExceedsTotalPixels)?,
            grid_w
                .checked_mul(factor)
                .ok_or(LayoutError::ExceedsTotalPixels)?,
        ))
    }

    /// MAX's `_resize_by_long_side`: scale so the long side is at most
    /// `max_long_side`, then (only if still within the limit) raise the short side
    /// to `min_short_side`; ceil both to multiples of [`factor`](Self::factor).
    ///
    /// The f64 operation order is MAX's, and it matters: `long * (L / long)`
    /// lands one ulp above `L` for some long sides at every tier, which the ceil
    /// turns into an extra 28 px and which also skips the short-side floor. The
    /// floor never re-caps the long side, so a narrow source grows past `L`
    /// (4x799 at L=672 resizes to 140x22400).
    fn resize_by_long_side(
        &self,
        height: u32,
        width: u32,
        max_long_side: u32,
        min_short_side: u32,
    ) -> (u32, u32) {
        let factor = self.factor();
        let mut long_side = f64::from(height.max(width));
        let mut short_side = f64::from(height.min(width));
        let max_long = f64::from(max_long_side);

        if long_side > max_long {
            let scale = max_long / long_side;
            long_side *= scale;
            short_side *= scale;
        }
        if long_side <= max_long && short_side < f64::from(min_short_side) {
            let scale = f64::from(min_short_side) / short_side;
            long_side *= scale;
            short_side *= scale;
        }

        let (target_h, target_w) = if height >= width {
            (long_side, short_side)
        } else {
            (short_side, long_side)
        };
        // MAX's Python ints never overflow; a target past the largest u32
        // multiple of `factor` is clamped to it instead, which the total-pixel
        // cap rejects exactly as it rejects MAX's larger value (the other side
        // is at least `factor`). Only a raw hint near `u32::MAX` gets here.
        let limit = f64::from(u32::MAX / factor * factor);
        let h_bar = ceil_by_factor(target_h.min(limit), factor).max(factor);
        let w_bar = ceil_by_factor(target_w.min(limit), factor).max(factor);
        (h_bar, w_bar)
    }

    /// The two resizes MAX applies to every frame of a MiniMax-M3 clip, as
    /// `(height, width)` pairs: the long-side rule at `max_long_side`
    /// (`MiniMaxM3VideoProcessor._process_one`), then the area-budget
    /// `smart_resize` that `preprocess_video_frames` runs on that target.
    ///
    /// The second pass is the identity unless the first target's area passes
    /// `max_pixels`, which only the one-ulp overshoot at the 3584 long side
    /// reaches (3612 px a side); MAX then resamples the frames a second time.
    /// Unlike an image, such a frame is shrunk rather than refused: the video
    /// path never applies the image `check_total_pixels`.
    pub(crate) fn video_frame_resize(
        &self,
        width: u32,
        height: u32,
        max_long_side: u32,
    ) -> Result<FrameResize, LayoutError> {
        let ResizeStrategy::SmartResize {
            min_pixels,
            max_pixels,
            min_short_side_pixel,
            ..
        } = self.strategy
        else {
            return Err(LayoutError::WrongVideoLayoutMode);
        };
        if width == 0 || height == 0 {
            return Err(LayoutError::NonPositiveDimension);
        }
        let hi = f64::from(height.max(width));
        let lo = f64::from(height.min(width));
        if hi / lo > MAX_RATIO {
            return Err(LayoutError::AspectRatioTooExtreme);
        }
        let target = self.resize_by_long_side(height, width, max_long_side, min_short_side_pixel);
        let resized = self.smart_resize(
            target.0,
            target.1,
            min_pixels,
            max_pixels,
            None,
            min_short_side_pixel,
        )?;
        Ok((target, resized))
    }

    /// MAX's `smart_resize` plus its post-resize total-pixel cap. When
    /// `max_long_side` is `Some(v)` with `v > 0` it takes the long-side branch (the
    /// serve image path); otherwise the area-budget branch clamps `h_bar * w_bar`
    /// into `[min_pixels, max_pixels]`. The aspect-ratio guard and positivity check
    /// are part of MAX's `smart_resize`; the final cap mirrors MAX's
    /// `check_total_pixels`, which rejects a resized grid larger than `max_pixels`.
    fn smart_resize(
        &self,
        height: u32,
        width: u32,
        min_pixels: u64,
        max_pixels: u64,
        max_long_side: Option<u32>,
        min_short_side: u32,
    ) -> Result<(u32, u32), LayoutError> {
        let factor = self.factor();
        let hi = f64::from(height.max(width));
        let lo = f64::from(height.min(width));
        if hi / lo > MAX_RATIO {
            return Err(LayoutError::AspectRatioTooExtreme);
        }

        let (h_bar, w_bar) = if let Some(mls) = max_long_side
            && mls > 0
        {
            self.resize_by_long_side(height, width, mls, min_short_side)
        } else {
            let mut h_bar = round_by_factor(f64::from(height), factor).max(factor);
            let mut w_bar = round_by_factor(f64::from(width), factor).max(factor);
            // h_bar/w_bar come from the rounded raw dims and can be large for huge
            // inputs, so the area is compared in u64 to avoid overflow.
            let area = u64::from(h_bar) * u64::from(w_bar);
            if area > max_pixels {
                let beta = ((f64::from(height) * f64::from(width)) / max_pixels as f64).sqrt();
                h_bar = floor_by_factor(f64::from(height) / beta, factor);
                w_bar = floor_by_factor(f64::from(width) / beta, factor);
            } else if area < min_pixels {
                let beta = (min_pixels as f64 / (f64::from(height) * f64::from(width))).sqrt();
                h_bar = ceil_by_factor(f64::from(height) * beta, factor);
                w_bar = ceil_by_factor(f64::from(width) * beta, factor);
            }
            (h_bar, w_bar)
        };

        // MAX runs check_total_pixels AFTER smart_resize and rejects a resized grid
        // whose area exceeds the cap (IMAGE_MAX_TOTAL_PIXELS == max_pixels == 3584^2).
        // The area branch stays under it by construction; the long-side branch can
        // exceed it, so reject to match MAX rather than fold a token_count the engine
        // will never emit. This also bounds grid_h*grid_w, so token_count cannot
        // overflow downstream.
        if u64::from(h_bar) * u64::from(w_bar) > max_pixels {
            return Err(LayoutError::ExceedsTotalPixels);
        }
        Ok((h_bar, w_bar))
    }

    /// MAX's gemma4 `aspect_ratio_preserving_resize`: the largest `(h_bar, w_bar)`,
    /// multiples of `side_mult = merge_size * patch_size`, that stay within
    /// `max_patches` patches.
    fn aspect_ratio_preserving(
        &self,
        height: u32,
        width: u32,
        max_patches: u32,
    ) -> Result<(u32, u32), LayoutError> {
        let patch_size = self.patch_size;
        let pooling = self.merge_size;
        let side_mult = self.factor();
        let total_px = f64::from(height) * f64::from(width);
        let target_px = f64::from(max_patches) * f64::from(patch_size) * f64::from(patch_size);
        let factor = (target_px / total_px).sqrt();

        let mut target_h = floor_by_factor(factor * f64::from(height), side_mult);
        let mut target_w = floor_by_factor(factor * f64::from(width), side_mult);

        if target_h == 0 && target_w == 0 {
            return Err(LayoutError::ZeroResize);
        }

        let max_side_length = (u64::from(max_patches) / (u64::from(pooling) * u64::from(pooling)))
            * u64::from(side_mult);
        // MAX computes min(floor(ratio) * side_mult, max_side_length) in Python
        // (arbitrary precision); both terms can exceed u32 for extreme inputs, so
        // compute them in u64 and cap before forming the u32 grid, matching MAX
        // rather than wrapping.
        if target_h == 0 {
            target_h = side_mult;
            let other =
                (f64::from(width) / f64::from(height)).floor() as u64 * u64::from(side_mult);
            target_w = other.min(max_side_length) as u32;
        } else if target_w == 0 {
            target_w = side_mult;
            let other =
                (f64::from(height) / f64::from(width)).floor() as u64 * u64::from(side_mult);
            target_h = other.min(max_side_length) as u32;
        }

        // Python compares int vs float (promotes the product to f64).
        if (u64::from(target_h) * u64::from(target_w)) as f64 > target_px {
            return Err(LayoutError::ExceedsPatchBudget);
        }
        Ok((target_h, target_w))
    }

    /// `deepseekV41/image_processor.py` `plan`: the `(height, width)`, whole
    /// patches on each side, that the processor letterboxes the image into.
    ///
    /// An image smaller than `min_pixels` grows to that area, each side
    /// truncated, and both sides round up to whole patches. If that span
    /// passes `max_span_tokens`, the target shrinks as `_fit_to_token_cap`
    /// does. The letterbox (`ImageOps.pad`) then fits the source inside the
    /// target, and PIL refuses a fit that rounds a side to zero pixels.
    fn deepseek_v41_letterbox(
        &self,
        height: u32,
        width: u32,
        min_pixels: u64,
        max_span_tokens: u32,
    ) -> Result<(u32, u32), LayoutError> {
        let patch = u64::from(self.patch_size);
        let merge = u64::from(self.merge_size);
        let (mut h, mut w) = (u64::from(height), u64::from(width));
        if h * w < min_pixels {
            // The reference's `** 0.5` is libm `pow`, which is one ulp off
            // `sqrt` for some areas; at the checkpoint's `min_pixels` no side
            // truncates differently.
            let scale = (min_pixels as f64 / (h * w) as f64).sqrt();
            h = (f64::from(height) * scale) as u64;
            w = (f64::from(width) * scale) as u64;
        }
        // Saturates rather than wraps: a saturated side is over the span cap,
        // so the target shrinks to fit it.
        let mut target = (
            h.div_ceil(patch).saturating_mul(patch),
            w.div_ceil(patch).saturating_mul(patch),
        );
        let rows = (target.0 / patch).div_ceil(merge);
        let cols = (target.1 / patch).div_ceil(merge);
        if deepseek_v41_span(rows, cols).is_none_or(|span| span > u64::from(max_span_tokens)) {
            target = self.deepseek_v41_fit(h, w, max_span_tokens);
        }
        if letterbox_rounds_to_zero(height, width, target) {
            return Err(LayoutError::ZeroResize);
        }
        let side = |px: u64| u32::try_from(px).map_err(|_| LayoutError::ExceedsTotalPixels);
        Ok((side(target.0)?, side(target.1)?))
    }

    /// `_fit_to_token_cap`: the largest aspect-preserving `(height, width)`,
    /// in whole patches, whose span fits `max_span_tokens`. `max_w` is the
    /// merged width that solves `r * w * (w + 1) = max_span_tokens - 2`. The
    /// f64 operations are the reference's, in its order.
    fn deepseek_v41_fit(&self, h: u64, w: u64, max_span_tokens: u32) -> (u64, u64) {
        let patch = u64::from(self.patch_size);
        let cell = u64::from(self.factor());
        let budget = max_span_tokens.saturating_sub(2);
        let r = h as f64 / w as f64;
        let max_w = (f64::from(budget) / r + 0.25).sqrt() - 0.5;
        let max_h = max_w * r;
        // A strip too thin for one merged row or column at the cap.
        if max_w < 1.0 {
            return (u64::from(budget / 2) * cell, cell);
        }
        if max_h < 1.0 {
            return (cell, u64::from(max_span_tokens.saturating_sub(3)) * cell);
        }
        let beta =
            (max_w.floor() * cell as f64 / w as f64).min(max_h.floor() * cell as f64 / h as f64);
        let fit = |side: u64| (side as f64 * beta / patch as f64).floor() as u64 * patch;
        (fit(h), fit(w))
    }

    /// `lfm2_vl/image_processing_lfm2_vl.py` `smart_resize`: the thumbnail's,
    /// or a small image's single run's, `(h_bar, w_bar)`, in the reference's
    /// operation order. Unlike Qwen-VL's, each side stays at least one
    /// factor in the over-budget branch, and there is no aspect-ratio or
    /// total-pixel refusal.
    fn lfm2_vl_smart_resize(
        &self,
        height: u32,
        width: u32,
        min_image_tokens: u32,
        max_image_tokens: u32,
    ) -> (u32, u32) {
        let factor = self.factor();
        let token_pixels = u64::from(factor) * u64::from(factor);
        let min_pixels = u64::from(min_image_tokens) * token_pixels;
        let max_pixels = u64::from(max_image_tokens) * token_pixels;
        let (h, w) = (f64::from(height), f64::from(width));
        let mut h_bar = round_by_factor(h, factor).max(factor);
        let mut w_bar = round_by_factor(w, factor).max(factor);
        let area = u64::from(h_bar) * u64::from(w_bar);
        #[allow(
            clippy::cast_precision_loss,
            reason = "pixel budgets are far below f64's exact range"
        )]
        if area > max_pixels {
            let beta = (h * w / max_pixels as f64).sqrt();
            h_bar = floor_by_factor(h / beta, factor).max(factor);
            w_bar = floor_by_factor(w / beta, factor).max(factor);
        } else if area < min_pixels {
            let beta = (min_pixels as f64 / (h * w)).sqrt();
            h_bar = ceil_by_factor(h * beta, factor);
            w_bar = ceil_by_factor(w * beta, factor);
        }
        (h_bar, w_bar)
    }

    /// The tile grid a `width` x `height` image is split into under the
    /// LFM2-VL rule, or `None` when the rule is another one or the image is
    /// not split.
    ///
    /// # Errors
    ///
    /// [`LayoutError::NonPositiveDimension`] for a zero side.
    pub fn tile_grid(&self, width: u32, height: u32) -> Result<Option<TileGrid>, LayoutError> {
        let ResizeStrategy::Lfm2VlTiles {
            split_pixels,
            min_tiles,
            max_tiles,
            tile_size,
            tile_marker_base,
            tile_marker_stride,
            thumbnail_marker,
            ..
        } = self.strategy
        else {
            return Ok(None);
        };
        if width == 0 || height == 0 {
            return Err(LayoutError::NonPositiveDimension);
        }
        // `_is_image_too_large`: each rounded side is at least one patch, not
        // one factor as in `smart_resize`.
        let factor = self.factor();
        let h_bar = round_by_factor(f64::from(height), factor).max(self.patch_size);
        let w_bar = round_by_factor(f64::from(width), factor).max(self.patch_size);
        let splits = !(min_tiles == 1 && max_tiles == 1);
        if !splits || u64::from(h_bar) * u64::from(w_bar) <= split_pixels {
            return Ok(None);
        }
        let (cols, rows) = lfm2_vl_grid(width, height, min_tiles, max_tiles, tile_size);
        let side = tile_size / factor;
        let (h_bar, w_bar) = self.resize(width, height, None)?;
        let (grid_h, grid_w) = (h_bar / self.patch_size, w_bar / self.patch_size);
        // `max_image_tokens` bounds the thumbnail, so it fits u32.
        #[allow(clippy::cast_possible_truncation)]
        let thumbnail_tokens = self.span_positions(grid_h, grid_w) as u32;
        Ok(Some(TileGrid {
            rows,
            cols,
            tile_tokens: side * side,
            thumbnail_tokens,
            tile_marker_base,
            tile_marker_stride,
            thumbnail_marker,
        }))
    }

    /// The `(width, height)` of the widest strip a span-capped tower
    /// (DeepSeek-V4.1) lays out: one merged row of `max_span_tokens - 3`
    /// cells, whose span is the cap, the strip `_fit_to_token_cap` gives a
    /// source too wide for one row. No image has more patches: a span of `r`
    /// merged rows holds at most `max_span_tokens - 2 - r` cells. `None` for a
    /// tower without a span cap.
    #[must_use]
    pub fn span_cap_strip(&self) -> Option<(u32, u32)> {
        let ResizeStrategy::DeepseekV41Letterbox {
            max_span_tokens, ..
        } = self.strategy
        else {
            return None;
        };
        let cell = self.factor();
        Some((max_span_tokens.checked_sub(3)?.checked_mul(cell)?, cell))
    }
}

/// PIL `ImageOps.contain`, the first step of `ImageOps.pad`: whether fitting a
/// `height` x `width` image inside a `(height, width)` `target` rounds the
/// short side to zero pixels.
fn letterbox_rounds_to_zero(height: u32, width: u32, target: (u64, u64)) -> bool {
    let (width, height) = (f64::from(width), f64::from(height));
    let (target_h, target_w) = (target.0 as f64, target.1 as f64);
    let ratio = width / height;
    let target_ratio = target_w / target_h;
    // Python's `round` is half-to-even, so a side of exactly 0.5 is zero.
    if ratio > target_ratio {
        (height / width * target_w).round_ties_even() == 0.0
    } else if ratio < target_ratio {
        (width / height * target_h).round_ties_even() == 0.0
    } else {
        false
    }
}

impl Profile {
    /// Computes the [`Layout`] for a `width` x `height` image under this model.
    ///
    /// `max_long_side_pixel` is the per-image `MiniMax` sizing hint exactly as the
    /// request carries it: `None` means the request omitted it (the model default
    /// applies), `Some(v)` is the raw value. This mirrors `MiniMaxM3ImageProcessor`,
    /// which sets the effective long side to the default only when the hint is
    /// absent; a present non-positive hint falls through to the area-budget branch,
    /// just as MAX's `smart_resize` gate (`> 0`) does. The hint is ignored by
    /// strategies that do not use it (gemma4). A hint large enough that the resized
    /// grid exceeds the total-pixel cap yields [`LayoutError::ExceedsTotalPixels`],
    /// matching MAX's `check_total_pixels` rejection. The hint is clamped to
    /// `u32::MAX` before use; MAX's Python int is unbounded, but any value past the
    /// long side already pins the long side, so the clamp cannot change the grid.
    pub fn image_layout(
        &self,
        width: u32,
        height: u32,
        max_long_side_pixel: Option<i64>,
    ) -> Result<Layout, LayoutError> {
        self.vision().layout(width, height, max_long_side_pixel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        profile::{profile, registered_models},
        span::{SpanTokens, placeholder_span},
    };

    #[test]
    fn kimi_k3_content_size_distinguishes_resize_from_padding() {
        for (width, height, budget, side, expected) in [
            (57, 113, 32, 10, (57, 113)),
            (57, 113, 31, 10, (56, 111)),
            (57, 113, 65536, 8, (56, 112)),
            (13, 13, 1, 2, (13, 13)),
            (8193, 137, 65536, 512, (7168, 119)),
        ] {
            assert_eq!(
                kimi_k3_content_size(width, height, 14, budget, side),
                expected
            );
        }
    }

    #[test]
    fn kimi_k3_matches_reference_canvas_and_post_padding_count() {
        let vision = VisionConfig {
            patch_size: 14,
            merge_size: 2,
            strategy: ResizeStrategy::KimiK3Navit {
                in_patch_limit: 65_536,
                patch_limit_on_one_side: 512,
            },
            span: SpanTokens::Static(crate::span::SpanSpec {
                image_token_id: 163_605,
                begin_marker: None,
                end_marker: None,
            }),
            template_markers: None,
            video_layout: VideoLayoutMode::PerFrame,
        };
        for (width, height, grid_h, grid_w, tokens) in [
            (1, 1, 2, 2, 1),
            (27, 29, 4, 2, 2),
            (57, 113, 10, 6, 15),
            (999, 321, 24, 72, 432),
            (7000, 2000, 138, 482, 16_629),
            (9001, 3000, 148, 444, 16_428),
            (8193, 137, 10, 512, 1280),
        ] {
            let layout = vision.layout(width, height, None).unwrap();
            assert_eq!(
                (layout.grid_h, layout.grid_w, layout.token_count),
                (grid_h, grid_w, tokens),
                "{width}x{height}"
            );
            assert_eq!(vision.layout(width, height, Some(672)), Ok(layout));
            assert!(vision.max_soft_tokens().unwrap() >= tokens);
        }
        assert_eq!(vision.max_soft_tokens(), Some(65_536));
        assert_eq!(
            vision.layout(0, 1, None),
            Err(LayoutError::NonPositiveDimension)
        );
    }

    #[test]
    fn m3_square_multiple_of_factor_uses_long_side() {
        // 560 (multiple of 28, < 2016): grid 40x40 -> 1600 / 4 = 400 tokens.
        let l = profile("minimax-m3")
            .unwrap()
            .image_layout(560, 560, None)
            .unwrap();
        assert_eq!(
            (l.grid_t, l.grid_h, l.grid_w, l.token_count),
            (1, 40, 40, 400)
        );
    }

    #[test]
    fn m3_long_side_downscales_to_default() {
        // 4032x3024: long side 4032 > 2016 scales by 0.5 -> grid 144x108.
        let l = profile("minimax-m3")
            .unwrap()
            .image_layout(4032, 3024, None)
            .unwrap();
        assert_eq!((l.grid_h, l.grid_w), (108, 144));
    }

    #[test]
    fn m3_present_nonpositive_hint_uses_area_branch_not_default() {
        let m3 = profile("minimax-m3").unwrap();
        let default_long = m3.image_layout(4096, 4096, None).unwrap();
        let area = m3.image_layout(4096, 4096, Some(0)).unwrap();
        assert_ne!(area.token_count, default_long.token_count);
        assert_eq!(area.token_count, 16384); // area branch caps at max_pixels
        let neg = m3.image_layout(4096, 4096, Some(-1)).unwrap();
        assert_eq!(neg.token_count, area.token_count);
    }

    /// MAX ceils both sides of the long-side branch (#91483). Rounding to
    /// nearest would give 100x100 here and 140 tokens for 400x267.
    #[test]
    fn m3_long_side_branch_ceils_to_the_factor() {
        let m3 = profile("minimax-m3").unwrap();
        let l = m3.image_layout(1414, 1414, None).unwrap();
        assert_eq!((l.grid_h, l.grid_w, l.token_count), (102, 102, 2601));
        let l = m3.image_layout(400, 267, None).unwrap();
        assert_eq!((l.grid_h, l.grid_w, l.token_count), (20, 30, 150));
    }

    /// `long * (L / long)` overshoots `L` by one ulp for some long sides. The
    /// ceil turns that into an extra 28 px, and because the overshoot fails
    /// the `long <= L` test, the short-side floor is skipped as well.
    #[test]
    fn m3_one_ulp_overshoot_adds_a_factor_and_skips_the_floor() {
        let m3 = profile("minimax-m3").unwrap();
        let l = m3.image_layout(2075, 2075, None).unwrap();
        assert_eq!((l.grid_h, l.grid_w, l.token_count), (146, 146, 5329));
        let l = m3.image_layout(2075, 100, None).unwrap();
        assert_eq!((l.grid_h, l.grid_w), (8, 146));
        let l = m3.image_layout(2074, 100, None).unwrap();
        assert_eq!((l.grid_h, l.grid_w), (8, 166));
    }

    /// The short-side floor scales the long side up with it and never re-caps
    /// it, so a narrow source lays out far past the tier's long side.
    #[test]
    fn m3_short_side_floor_does_not_recap_the_long_side() {
        let m3 = profile("minimax-m3").unwrap();
        let l = m3.image_layout(4, 799, Some(672)).unwrap();
        assert_eq!((l.grid_h, l.grid_w, l.token_count), (1600, 10, 4000));
    }

    #[test]
    fn m3_total_pixel_cap() {
        let m3 = profile("minimax-m3").unwrap();
        // At the cap (long side 3584) the grid is accepted: 256x256 -> 16384.
        let l = m3.image_layout(4000, 4000, Some(3584)).unwrap();
        assert_eq!((l.grid_h, l.grid_w, l.token_count), (256, 256, 16384));
        // A larger hint resizes past the cap; MAX's check_total_pixels rejects
        // it, so the crate must too (rather than fold a too-large token_count).
        assert_eq!(
            m3.image_layout(4000, 4000, Some(4000)),
            Err(LayoutError::ExceedsTotalPixels)
        );
    }

    /// `qwen3_5` disables the long-side branch (`default_max_long_side_pixel`
    /// 0), so any hint — absent, positive, zero, negative — must produce the
    /// one area-budget layout. A positive hint sneaking into the long-side
    /// branch would resize differently than MAX's qwen3vl path ever does.
    #[test]
    fn qwen3_5_ignores_the_long_side_hint_entirely() {
        let qwen = profile("qwen3_5").unwrap();
        let area = qwen.image_layout(3024, 4032, None).unwrap();
        assert_eq!(
            (area.grid_w, area.grid_h, area.token_count),
            (188, 252, 11844)
        );
        for hint in [Some(1008), Some(0), Some(-1), Some(i64::MAX)] {
            assert_eq!(
                qwen.image_layout(3024, 4032, hint).unwrap(),
                area,
                "{hint:?}"
            );
        }
    }

    /// The `qwen3_5` soft-token ceiling is tight: a square at or above the
    /// area budget floors to exactly 4096x4096 -> 256x256 patches -> 16384
    /// tokens, the `max_soft_tokens` the inject buffer is sized from.
    #[test]
    fn qwen3_5_area_budget_ceiling_is_reachable() {
        let qwen = profile("qwen3_5").unwrap();
        for side in [4096u32, 10000] {
            let l = qwen.image_layout(side, side, None).unwrap();
            assert_eq!(
                (l.grid_h, l.grid_w, l.token_count),
                (256, 256, 16384),
                "{side}"
            );
        }
        assert_eq!(qwen.vision().max_soft_tokens(), Some(16384));
    }

    /// Inkling's resize and patch grid against MAX's `_scaled_size` and the
    /// processor's `rows = ceil(h / 40)`, `cols = w // 40 + 1`, run on each
    /// size: 2x growth below 1024, growth to 2048 between, none from 2048,
    /// and the trailing padding column even at a patch multiple.
    #[test]
    fn inkling_layout_matches_the_reference() {
        let inkling = profile("inkling").unwrap();
        // (width, height, scaled width, scaled height, rows, cols)
        let cases = [
            (40, 40, 80, 80, 2, 3),
            (37, 23, 74, 46, 2, 2),
            (1000, 700, 2000, 1400, 35, 51),
            (700, 1000, 1400, 2000, 50, 36),
            (1500, 1000, 2048, 1365, 35, 52),
            (3000, 2200, 3000, 2200, 55, 76),
            (2048, 1365, 2048, 1365, 35, 52),
            (64, 48, 128, 96, 3, 4),
            (1, 1, 2, 2, 1, 1),
            (1023, 1, 2046, 2, 1, 52),
            (1024, 768, 2048, 1536, 39, 52),
            (2047, 2047, 2048, 2048, 52, 52),
            (2049, 10, 2049, 10, 1, 52),
            (4000, 3000, 4000, 3000, 75, 101),
            (1, 3000, 1, 3000, 75, 1),
            (80, 40, 160, 80, 2, 5),
            (39, 41, 78, 82, 3, 2),
            (333, 777, 666, 1554, 39, 17),
        ];
        for (w, h, sw, sh, rows, cols) in cases {
            assert_eq!(inkling_scaled_size(w, h, 2, 2048), (sw, sh), "{w}x{h}");
            let l = inkling.image_layout(w, h, None).unwrap();
            assert_eq!(
                (l.grid_h, l.grid_w, l.token_count),
                (rows, cols, rows * cols),
                "{w}x{h}"
            );
        }
        // No resize budget bounds the count, so the source pixel cap does: a
        // header at the cap lays out, one past it is refused before a
        // crafted header can declare billions of placeholders.
        let at_cap = inkling.image_layout(8192, 8192, None).unwrap();
        assert_eq!((at_cap.grid_h, at_cap.grid_w), (205, 205));
        // Non-square sources under the cap pad past the square's grid, and
        // still lay out, as they do in MAX.
        for (w, h, rows, cols) in [
            (8000, 8388, 210, 201),
            (8388, 8000, 200, 210),
            (4096, 16384, 410, 103),
            (16384, 4096, 103, 410),
            (40, 1_677_721, 41_944, 2),
            (1_677_721, 40, 1, 41_944),
        ] {
            let l = inkling.image_layout(w, h, None).unwrap();
            assert_eq!((l.grid_h, l.grid_w), (rows, cols), "{w}x{h}");
        }
        // Every source under the cap with both sides at least a patch lays
        // out, checked where padding adds the most: a side just past a patch
        // multiple, the other as long as the cap allows.
        let cap = u32::try_from(MAX_IMAGE_PIXELS).unwrap();
        for short in (1..=cap / 1600).flat_map(|k| [40 * k, 40 * k + 1]) {
            let long = cap / short;
            if long < 40 {
                break;
            }
            for (w, h) in [(short, long), (long, short)] {
                assert!(inkling.image_layout(w, h, None).is_ok(), "{w}x{h}");
            }
        }
        // Padding a strip narrower than a patch grows it up to 40x, so a long
        // one under the source cap is still refused.
        for (w, h) in [
            (8193, 8192),
            (2_621_000, 2_621_000),
            (u32::MAX, u32::MAX),
            (1, 67_108_864),
            (67_108_864, 1),
            (1, 3_400_000),
            (3_400_000, 1),
        ] {
            assert_eq!(
                inkling.image_layout(w, h, None),
                Err(LayoutError::ExceedsTotalPixels),
                "{w}x{h}"
            );
        }
    }

    /// Inkling 2's blocks against MAX's `Inkling2ImageProcessor.grid`,
    /// `ceil(h / 40)` by `ceil(w / 40)` with no resize, each block one token
    /// over a 2x2 merge of 20-pixel patches. A side at a block multiple gets
    /// no padding. MAX served 457x301 and 333x211 as 96 and 54 tokens.
    #[test]
    fn inkling2_blocks_pad_to_whole_blocks() {
        let config = VisionConfig {
            patch_size: 20,
            merge_size: 2,
            strategy: ResizeStrategy::Inkling2Blocks,
            ..profile("inkling").unwrap().vision()
        };
        // (width, height, block rows, block columns)
        for (w, h, rows, cols) in [
            (3000, 2200, 55, 75),
            (457, 301, 8, 12),
            (333, 211, 6, 9),
            (40, 40, 1, 1),
            (1, 1, 1, 1),
            (41, 39, 1, 2),
            (8192, 8192, 205, 205),
            (40, 1_677_721, 41_944, 1),
        ] {
            let l = config.layout(w, h, None).unwrap();
            assert_eq!(
                (l.grid_h, l.grid_w, l.token_count),
                (2 * rows, 2 * cols, rows * cols),
                "{w}x{h}"
            );
            assert_eq!(config.merged_grid(&l), Some((rows, cols)), "{w}x{h}");
        }
        assert_eq!(config.max_soft_tokens(), None);
        // The source cap refuses a header past it, and the padded-grid cap a
        // strip narrower than a block, which padding grows up to 40x.
        for (w, h) in [
            (8193, 8192),
            (u32::MAX, u32::MAX),
            (1, 67_108_864),
            (3_400_000, 1),
        ] {
            assert_eq!(
                config.layout(w, h, None),
                Err(LayoutError::ExceedsTotalPixels),
                "{w}x{h}"
            );
        }
    }

    /// DeepSeek-V4.1's patch grid, merged grid and span against MAX's
    /// `DeepseekV41ImageProcessor.plan` and `expand_image_spans`, run on each
    /// size with the checkpoint's `vision_config`, and the strips whose
    /// letterbox the processor refuses.
    #[test]
    fn deepseek_v41_layout_and_span_match_the_reference() {
        let ds = profile("deepseek-v41").unwrap();
        let SpanTokens::Static(spec) = ds.image_span() else {
            panic!("deepseek-v41 has a static span");
        };
        // (width, height, (vit rows, vit cols, merged rows, merged cols,
        // span positions), or `None` where MAX raises)
        let cases = [
            // square, whole patches, no upscale
            (588, 588, Some((42, 42, 14, 14, 212))),
            // square at min_pixels, pads to whole patches
            (544, 544, Some((39, 39, 13, 13, 184))),
            // wide, pads to whole patches
            (1000, 700, Some((50, 72, 17, 24, 427))),
            // tall, pads to whole patches
            (700, 1000, Some((72, 50, 24, 17, 434))),
            // square below min_pixels, upscales
            (448, 448, Some((39, 39, 13, 13, 184))),
            // tiny, upscales
            (32, 32, Some((39, 39, 13, 13, 184))),
            // smallest image
            (1, 1, Some((39, 39, 13, 13, 184))),
            // tiny wide, upscale truncates
            (100, 37, Some((24, 64, 8, 22, 186))),
            // wide 16:9, shrinks to the token cap
            (1920, 1080, Some((69, 122, 23, 41, 968))),
            // tall 9:16, shrinks to the token cap
            (1080, 1920, Some((122, 69, 41, 23, 986))),
            // large, shrinks to the token cap
            (4000, 3000, Some((81, 108, 27, 36, 1001))),
            // large square, shrinks to the token cap
            (8192, 8192, Some((93, 93, 31, 31, 994))),
            // largest square under the token cap
            (1302, 1302, Some((93, 93, 31, 31, 994))),
            // smallest square over the token cap
            (1303, 1303, Some((93, 93, 31, 31, 994))),
            // thin wide strip
            (4000, 10, Some((2, 778, 1, 260, 263))),
            // strip too wide for one row at the cap
            (50000, 2, Some((3, 3063, 1, 1021, 1024))),
            // strip too tall for one column at the cap
            (2, 50000, Some((1533, 3, 511, 1, 1024))),
            // widest 1-pixel strip the pad keeps
            (85763, 1, Some((3, 3063, 1, 1021, 1024))),
            // pad rounds the strip's height of 0.5 to 0
            (85764, 1, None),
            // tallest 1-pixel strip the pad keeps
            (1, 42923, Some((1533, 3, 511, 1, 1024))),
            // pad rounds the strip's width of 0.5 to 0
            (1, 42924, None),
        ];
        for (w, h, want) in cases {
            let got = ds.image_layout(w, h, None);
            let Some((vit_h, vit_w, rows, cols, positions)) = want else {
                assert_eq!(got, Err(LayoutError::ZeroResize), "{w}x{h}");
                continue;
            };
            let l = got.unwrap();
            assert_eq!(
                (l.grid_t, l.grid_h, l.grid_w, l.token_count),
                (1, vit_h, vit_w, positions),
                "{w}x{h}"
            );
            // The aligner pads the patch grid to whole 3x3 blocks.
            assert_eq!(
                (l.grid_h.div_ceil(3), l.grid_w.div_ceil(3)),
                (rows, cols),
                "{w}x{h}"
            );
            // Every position, the start, newlines and end too, is the image
            // token.
            assert_eq!(
                placeholder_span(&spec, l.token_count),
                vec![129264; positions as usize],
                "{w}x{h}"
            );
            assert_eq!(ds.vision().merged_grid(&l), Some((1, positions)), "{w}x{h}");
        }
    }

    /// A DeepSeek-V4.1 rule that a file check would refuse still lays out
    /// without overflow: a span past `u64` is over the cap, so the target
    /// shrinks to fit it.
    #[test]
    fn a_deepseek_v41_span_past_u64_shrinks_to_the_cap() {
        let config = VisionConfig {
            patch_size: 1,
            merge_size: 1,
            strategy: ResizeStrategy::DeepseekV41Letterbox {
                min_pixels: u64::MAX,
                max_span_tokens: 1024,
            },
            ..profile("deepseek-v41").unwrap().vision()
        };
        // A square grows past every span and shrinks to the 31x31 grid under
        // the cap. A long strip letterboxes to a zero side, which MAX refuses
        // too.
        let square = Ok(Layout {
            grid_t: 1,
            grid_h: 31,
            grid_w: 31,
            token_count: 994,
        });
        for (w, h, expected) in [
            (1, 1, square),
            (65_535, 1, Err(LayoutError::ZeroResize)),
            (1, 65_535, Err(LayoutError::ZeroResize)),
            (4096, 4096, square),
        ] {
            assert_eq!(config.layout(w, h, None), expected, "{w}x{h}");
        }
        assert_eq!(deepseek_v41_span(u64::MAX, 1), None);
        assert_eq!(deepseek_v41_span(1 << 32, 1 << 32), None);
    }

    /// DeepSeek-V4.1's widest strip at the span cap is a `3 x 3063` patch
    /// grid whose span is the cap, and no other size, squares up to the
    /// pixel cap's side and strips past it, gives more patches. Towers
    /// without a span cap have no such strip.
    #[test]
    fn the_deepseek_v41_span_cap_strip_has_the_most_patches() {
        let ds = profile("deepseek-v41").unwrap().vision();
        let (width, height) = ds.span_cap_strip().unwrap();
        assert_eq!((width, height), (42 * 1021, 42));
        let strip = ds.layout(width, height, None).unwrap();
        assert_eq!(
            (strip.grid_h, strip.grid_w, strip.token_count),
            (3, 3063, 1024)
        );
        let most = strip.grid_h * strip.grid_w;
        let squares = (1..=8192)
            .step_by(97)
            .flat_map(|w| (1..=8192).step_by(97).map(move |h| (w, h)));
        let strips = (1..=64).flat_map(|short| {
            (8192..=90_000)
                .step_by(331)
                .flat_map(move |long| [(long, short), (short, long)])
        });
        for (w, h) in squares.chain(strips) {
            if let Ok(l) = ds.layout(w, h, None) {
                assert!(l.grid_h * l.grid_w <= most, "{w}x{h}: {l:?}");
            }
        }
        for name in registered_models().filter(|&name| name != "deepseek-v41") {
            assert_eq!(
                profile(name).unwrap().vision().span_cap_strip(),
                None,
                "{name}"
            );
        }
    }

    /// A merged grid is the patch grid over `merge_size` where it merges
    /// evenly into the token count, and no grid where it does not. A clip's is
    /// one temporal patch's grid, which `grid_t` times covers the clip.
    #[test]
    fn a_merged_grid_covers_the_token_count() {
        let qwen = profile("qwen3_5").unwrap().vision();
        let l = qwen.layout(320, 192, None).unwrap();
        assert_eq!(qwen.merged_grid(&l), Some((l.grid_h / 2, l.grid_w / 2)));
        let uneven = Layout {
            grid_h: l.grid_h + 1,
            ..l
        };
        assert_eq!(qwen.merged_grid(&uneven), None);
        let short = Layout {
            token_count: l.token_count - 1,
            ..l
        };
        assert_eq!(qwen.merged_grid(&short), None);
        let glm = profile("glm5_next").unwrap().vision();
        let l = glm.layout(640, 480, None).unwrap();
        assert_eq!(glm.merged_grid(&l), Some((l.grid_h / 2, l.grid_w / 2)));
        assert_eq!(
            glm.span_positions(l.grid_h, l.grid_w),
            u64::from(l.token_count)
        );
        let video = profile("qwen3_5").unwrap().video().unwrap();
        let clip = video.clip_layout(5, 1280, 720).unwrap();
        assert_eq!(clip.grid_t, 3);
        assert_eq!(
            video.merged_grid(&clip),
            Some((clip.grid_h / 2, clip.grid_w / 2))
        );
        let short = Layout {
            token_count: clip.token_count - 1,
            ..clip
        };
        assert_eq!(video.merged_grid(&short), None);
    }

    #[test]
    fn gemma4_square_448() {
        // The canonical gemma4 case: 448x448 -> grid 48x48 -> 2304 / 9 = 256.
        let l = profile("gemma4")
            .unwrap()
            .image_layout(448, 448, None)
            .unwrap();
        assert_eq!(
            (l.grid_t, l.grid_h, l.grid_w, l.token_count),
            (1, 48, 48, 256)
        );
    }

    /// Per-frame video layout, pinned against MAX's own
    /// `aspect_ratio_preserving_resize` at `max_patches = 70 * 9`
    /// (`Gemma4VideoProcessor`'s default budget).
    ///
    /// These goldens are duplicated verbatim in mammoth's `rust/multimodal`
    /// `gemma4_video_per_frame_goldens`. They must stay identical: the router
    /// declares the per-frame count and the engine recomputes it, so any drift
    /// makes every video request fail its own assertion.
    ///
    /// Note 70 is the CEILING; no realistic aspect ratio reaches it.
    #[test]
    fn gemma4_video_per_frame_goldens() {
        let video = profile("gemma4").unwrap().video().expect("gemma4 video");
        // (width, height, grid_w, grid_h, soft tokens)
        let cases = [
            (1280u32, 720u32, 33u32, 18u32, 66u32), // 16:9, the common case
            (1920, 1080, 33, 18, 66),               // same ratio, same answer
            (640, 480, 27, 21, 63),                 // 4:3
            (100, 100, 24, 24, 64),                 // square
            (224, 126, 33, 18, 66),                 // upscaled to the budget
            (4096, 64, 198, 3, 66),                 // extreme wide
        ];
        for (w, h, gw, gh, soft) in cases {
            let l = video.layout(w, h, None).unwrap();
            assert_eq!(
                (l.grid_w, l.grid_h, l.token_count),
                (gw, gh, soft),
                "gemma4 video frame {w}x{h}"
            );
            assert!(
                l.token_count <= 70,
                "{w}x{h} exceeded the 70 soft-token budget"
            );
        }
    }

    /// A frame and a still image of the same size must not agree: the budgets
    /// differ 4x, and conflating them is what the declared-count assertion
    /// exists to catch.
    #[test]
    fn gemma4_video_frame_is_cheaper_than_the_same_image() {
        let g4 = profile("gemma4").unwrap();
        let img = g4.image_layout(1280, 720, None).unwrap();
        let frame = g4.video().unwrap().layout(1280, 720, None).unwrap();
        assert_eq!((img.token_count, frame.token_count), (264, 66));
    }

    #[test]
    fn gemma4_ignores_long_side_hint() {
        let g4 = profile("gemma4").unwrap();
        let a = g4.image_layout(800, 600, None).unwrap();
        let b = g4.image_layout(800, 600, Some(1008)).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn gemma4_extreme_aspect_does_not_overflow() {
        // width 1, height u32::MAX hits the degenerate-resize branch where
        // floor(ratio) * side_mult overflows u32; the u64 multiply clamps to
        // max_side_length, matching MAX instead of silently wrapping.
        let l = profile("gemma4")
            .unwrap()
            .image_layout(1, u32::MAX, None)
            .unwrap();
        assert_eq!(
            l,
            Layout {
                grid_t: 1,
                grid_h: 840,
                grid_w: 3,
                token_count: 280,
            }
        );
    }

    #[test]
    fn arp_zero_resize_guards_a_degenerate_budget() {
        // ZeroResize and ExceedsPatchBudget mirror MAX's defensive raises in
        // aspect_ratio_preserving_resize (processing_utils.py). The registered
        // gemma4 config never reaches either: area normalization keeps both target
        // dims at least side_mult, and floor + the max_side_length clamp keep
        // target_h*target_w <= target_px (ExceedsPatchBudget is thus unreachable by
        // construction, for any config). ZeroResize is reachable only when the
        // patch budget is too small to fit one side_mult-sized tile, so pin it
        // through a synthetic config to lock the guard and its status path.
        let degenerate = VisionConfig {
            patch_size: 16,
            merge_size: 3,
            strategy: ResizeStrategy::AspectRatioPreserving { max_patches: 1 },
            // Irrelevant to layout; this test exercises resize only.
            span: crate::SpanTokens::FromTokenizer(crate::SpanMarkers {
                image: "<|image|>",
                begin: None,
                end: None,
            }),
            template_markers: None,
            video_layout: VideoLayoutMode::PerFrame,
        };
        assert_eq!(
            degenerate.layout(100, 100, None),
            Err(LayoutError::ZeroResize)
        );
    }

    #[test]
    fn rejects_bad_input() {
        let m3 = profile("minimax-m3").unwrap();
        let g4 = profile("gemma4").unwrap();
        assert_eq!(
            m3.image_layout(0, 100, None),
            Err(LayoutError::NonPositiveDimension)
        );
        assert_eq!(
            g4.image_layout(100, 0, None),
            Err(LayoutError::NonPositiveDimension)
        );
        assert_eq!(
            m3.image_layout(100000, 100, None),
            Err(LayoutError::AspectRatioTooExtreme)
        );
    }

    /// Golden vectors generated by running `transformers` 5.12.1's own
    /// `qwen3_vl` video `smart_resize` (the version
    /// `RadixArk/Qwen3.8-27B-NVFP4` declares) against that checkpoint's
    /// `video_preprocessor_config.json` budget. Not hand-derived: the
    /// reference was executed and its output transcribed, because every
    /// interesting case here turns on a rounding mode or which of `t_bar` and
    /// the raw frame count a term uses.
    ///
    /// `(num_frames, height, width, grid_t, grid_h, grid_w, token_count)`
    const QWEN35_VIDEO_GOLDEN: &[(u32, u32, u32, u32, u32, u32, u32)] = &[
        (16, 64, 64, 8, 4, 4, 32),
        (16, 720, 1280, 8, 44, 80, 7040),
        (16, 1080, 1920, 8, 58, 104, 12064),
        (8, 480, 640, 4, 30, 40, 1200),
        (4, 224, 224, 2, 14, 14, 98),
        (2, 256, 256, 1, 16, 16, 64),
        (1, 336, 336, 1, 20, 20, 100),
        (32, 720, 1280, 16, 40, 72, 11520),
        (64, 360, 640, 32, 22, 40, 7040),
        (768, 720, 1280, 384, 8, 14, 10752),
        (5, 100, 400, 3, 6, 24, 108),
        (3, 480, 480, 2, 30, 30, 450),
    ];

    #[test]
    fn qwen35_clip_layout_matches_reference() {
        let video = profile("qwen3_5").unwrap().video().unwrap();
        for &(t, h, w, gt, gh, gw, tokens) in QWEN35_VIDEO_GOLDEN {
            assert_eq!(
                video.clip_layout(t, w, h),
                Ok(Layout {
                    grid_t: gt,
                    grid_h: gh,
                    grid_w: gw,
                    token_count: tokens,
                }),
                "clip layout diverged from the reference at {t} frames of {h}x{w}"
            );
        }
    }

    /// The reason [`VideoLayoutMode`] exists: identical frame dimensions give
    /// different per-frame resizes and token counts at different frame counts,
    /// so no `(width, height)`-only API can describe a `qwen3_5` clip.
    #[test]
    fn qwen35_clip_token_count_depends_on_frame_count() {
        let video = profile("qwen3_5").unwrap().video().unwrap();
        let short = video.clip_layout(16, 1280, 720).unwrap();
        let long = video.clip_layout(32, 1280, 720).unwrap();
        assert_eq!((short.grid_h, short.grid_w), (44, 80));
        assert_eq!((long.grid_h, long.grid_w), (40, 72));
        assert_ne!(short.token_count, long.token_count);
    }

    #[test]
    fn clip_layout_respects_the_declared_ceiling() {
        let video = profile("qwen3_5").unwrap().video().unwrap();
        let ceiling = video.max_soft_tokens().unwrap();
        assert_eq!(ceiling, 24576);
        for &(t, h, w, ..) in QWEN35_VIDEO_GOLDEN {
            let got = video.clip_layout(t, w, h).unwrap().token_count;
            assert!(got <= ceiling, "{got} tokens exceeds the {ceiling} ceiling");
        }
        // The goldens are all even frame counts, so they cannot reach the
        // padding overshoot that sets this ceiling; see
        // `clip_token_count_never_exceeds_the_reported_ceiling` for the odd
        // vectors that do.
    }

    /// The two entry points are not interchangeable, and using the wrong one
    /// is a typed error rather than a plausible wrong number.
    #[test]
    fn video_layout_modes_do_not_mix() {
        let qwen_video = profile("qwen3_5").unwrap().video().unwrap();
        let gemma_video = profile("gemma4").unwrap().video().unwrap();
        assert_eq!(qwen_video.video_layout_mode(), VideoLayoutMode::PerClip);
        assert_eq!(gemma_video.video_layout_mode(), VideoLayoutMode::PerFrame);
        assert_eq!(
            qwen_video.layout(1280, 720, None),
            Err(LayoutError::WrongVideoLayoutMode)
        );
        assert_eq!(
            gemma_video.clip_layout(16, 1280, 720),
            Err(LayoutError::WrongVideoLayoutMode)
        );
    }

    /// `max_soft_tokens` must bound every clip the layout will accept, because
    /// a caller sizes an inject buffer from it before any clip arrives.
    ///
    /// The odd-frame vectors are the ones that matter. The reference scales by
    /// a beta formed from the RAW frame count while checking the PADDED
    /// `t_bar`, so a one-frame clip is sized as though `t` were 1 and then
    /// padded to 2 -- it reaches twice the count a naive reading of the budget
    /// predicts. A ceiling that divided by `temporal_patch_size` would report
    /// half of what a 1-frame 4096x4096 clip actually produces.
    #[test]
    fn clip_token_count_never_exceeds_the_reported_ceiling() {
        let video = profile("qwen3_5").unwrap().video().unwrap();
        let ceiling = video.max_soft_tokens().expect("a clip ceiling");

        let mut worst = 0;
        for frames in [1_u32, 2, 3, 4, 5, 7, 15, 16, 17, 31, 32, 767, 768] {
            for (h, w) in [
                (4096_u32, 4096_u32),
                (4096, 2048),
                (2048, 4096),
                (1080, 1920),
                (720, 1280),
                (64, 64),
                (4096, 64),
            ] {
                let Ok(layout) = video.clip_layout(frames, w, h) else {
                    continue;
                };
                assert!(
                    layout.token_count <= ceiling,
                    "{frames} frames of {h}x{w} yields {} tokens, over the \
                     reported ceiling of {ceiling}",
                    layout.token_count,
                );
                worst = worst.max(layout.token_count);
            }
        }
        // The bound is reachable, not merely true: a ceiling far above
        // anything attainable would satisfy the assertion above while still
        // being the wrong number to size a buffer from.
        assert!(
            worst * 2 > ceiling,
            "worst observed {worst} is far under the ceiling {ceiling}; the \
             ceiling is not tight",
        );
    }

    #[test]
    fn clip_layout_rejects_bad_input() {
        let video = profile("qwen3_5").unwrap().video().unwrap();
        assert_eq!(
            video.clip_layout(0, 1280, 720),
            Err(LayoutError::NonPositiveFrameCount)
        );
        assert_eq!(
            video.clip_layout(16, 0, 720),
            Err(LayoutError::NonPositiveDimension)
        );
        // The reference raises for a side under one factor rather than
        // clamping it up the way the image function does.
        assert_eq!(
            video.clip_layout(16, 16, 16),
            Err(LayoutError::DimensionBelowFactor)
        );
        assert_eq!(
            video.clip_layout(16, 100_000, 100),
            Err(LayoutError::AspectRatioTooExtreme)
        );
    }

    /// The image path does not depend on the video config.
    #[test]
    fn qwen35_image_layout_unchanged_by_video_config() {
        let qwen = profile("qwen3_5").unwrap();
        // A 720x1280 still: area budget only, rounded to the 32 factor.
        let img = qwen.image_layout(1280, 720, None).unwrap();
        assert_eq!(img.grid_t, 1);
        assert_eq!((img.grid_h, img.grid_w), (44, 80));
        assert_eq!(img.token_count, 880);
    }
}
