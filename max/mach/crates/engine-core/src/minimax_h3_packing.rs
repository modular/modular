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
//! MiniMax-H3 packed-sequence plan, request bounds, and the pack/unpack
//! data layout around the `DiT` (T2VA / FL2VA).
//!
//! Mirrors `SGLang`'s `minimax_h3/` `time_request.py`, `resolved_plan.py`
//! (`adapt_shape_v1`), `packed_tokens.py`, the latent row buffers in
//! `denoise_loop.py`, the embedding scatter in `dits/minimax_h3.py`
//! (`_embed`), and the output split in `stages/denoising.py`. Positions, tags
//! and segment ranges come from [`crate::minimax_h3_rope`].
//!
//! Layouts (batch dim dropped; all row-major f32):
//! - video latent `[24, T, H, W]`, `H`/`W` = pixel / 16;
//! - video rows `[T * (H/2) * (W/2), 96]`, rows ordered `(t, h/2, w/2)`,
//!   columns `(c, pt, ph, pw)` = `c * 4 + ph * 2 + pw`;
//! - audio latent `[2, 32, audio_t]` (channel, latent dim, time);
//! - audio rows `[2 * audio_t, 32]`, channel-major.

use crate::minimax_h3_rope::{
    AUDIO_CHANNELS, KeyframeAnchor, ModalityTag, PackedError, PackedPositions, PackedSpec,
    Segments, build_packed_positions,
};

pub const FPS: usize = 24;
pub const MIN_DURATION_SECONDS: f64 = 4.0;
pub const MAX_DURATION_SECONDS: f64 = 15.0;
/// The only short edge `MiniMax` publishes recipes for; others resolve too.
pub const RECOMMENDED_SHORT_EDGE: usize = 768;
/// Soft pixel budget before nearest-multiple rounding.
pub const MAX_PIXELS: usize = 768 * 1344;
pub const CANVAS_MULTIPLE: usize = 32;
pub const MIN_ASPECT_RATIO: f64 = 1.0 / 4.0;
pub const MAX_ASPECT_RATIO: f64 = 4.0;
pub const AUDIO_LATENTS_PER_SECOND: f64 = 40.0;
pub const VAE_SPATIAL_STRIDE: usize = 16;
pub const VIDEO_LATENT_CHANNELS: usize = 24;
/// `(pt, ph, pw)`.
pub const VIDEO_PATCH: [usize; 3] = [1, 2, 2];
pub const VIDEO_ROW_WIDTH: usize =
    VIDEO_LATENT_CHANNELS * VIDEO_PATCH[0] * VIDEO_PATCH[1] * VIDEO_PATCH[2];
pub const AUDIO_LATENT_DIM: usize = 32;

/// Explicit target ratios a T2VA request may name (`task_profiles.py`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AspectRatio {
    R21x9,
    R16x9,
    R4x3,
    R1x1,
    R3x4,
    R9x16,
}

impl AspectRatio {
    pub const ALL: [Self; 6] = [
        Self::R21x9,
        Self::R16x9,
        Self::R4x3,
        Self::R1x1,
        Self::R3x4,
        Self::R9x16,
    ];

    /// `(w, h)`.
    #[must_use]
    pub fn parts(self) -> (usize, usize) {
        match self {
            Self::R21x9 => (21, 9),
            Self::R16x9 => (16, 9),
            Self::R4x3 => (4, 3),
            Self::R1x1 => (1, 1),
            Self::R3x4 => (3, 4),
            Self::R9x16 => (9, 16),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum BoundsError {
    Duration(f64),
    AspectRatio(f64),
    ShortEdge(usize),
}

impl std::fmt::Display for BoundsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Duration(d) => write!(
                f,
                "duration {d}s outside [{MIN_DURATION_SECONDS}, {MAX_DURATION_SECONDS}]"
            ),
            Self::AspectRatio(r) => write!(f, "aspect ratio {r} outside [1:4, 4:1]"),
            Self::ShortEdge(s) => write!(f, "short edge {s} must be positive"),
        }
    }
}

impl std::error::Error for BoundsError {}

/// Snaps up to the next `17n + 5` frame count; non-positive counts give 1.
#[must_use]
pub fn align_frame_count(frame_count: usize) -> usize {
    if frame_count == 0 {
        return 1;
    }
    frame_count + (17 + 5 - frame_count % 17) % 17
}

/// Latent frames: 2 for the first 5 pixel frames, then 5 per 17.
#[must_use]
pub fn video_latent_t(frame_count: usize) -> usize {
    if frame_count <= 5 {
        return 2;
    }
    (frame_count - 5) / 17 * 5 + 2
}

/// `round(duration * 40)`, Python's ties-to-even.
#[must_use]
fn audio_latent_t(duration_seconds: f64) -> usize {
    round_half_even(duration_seconds * AUDIO_LATENTS_PER_SECOND)
}

/// Validated request duration to aligned frame count.
///
/// # Errors
/// When the duration is outside the inclusive `[4, 15]` s bound.
fn frame_count_for_duration(duration_seconds: f64) -> Result<usize, BoundsError> {
    if !(MIN_DURATION_SECONDS..=MAX_DURATION_SECONDS).contains(&duration_seconds) {
        return Err(BoundsError::Duration(duration_seconds));
    }
    Ok(align_frame_count(round_half_even(
        duration_seconds * to_f64(FPS),
    )))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SizeMode {
    ShortEdge,
    /// Nominal area exceeded [`MAX_PIXELS`] and was rescaled.
    Area,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Canvas {
    pub width: usize,
    pub height: usize,
    pub size_mode: SizeMode,
}

/// `adapt_shape_v1`: scale the short edge by the ratio, cap the area, round
/// each axis to the nearest [`CANVAS_MULTIPLE`]. Only `width / height`
/// matters.
///
/// # Errors
/// On a ratio outside `[1:4, 4:1]`, a non-positive dimension, or a zero
/// short edge.
pub fn resolve_canvas(width: f64, height: f64, short_edge: usize) -> Result<Canvas, BoundsError> {
    if short_edge == 0 {
        return Err(BoundsError::ShortEdge(short_edge));
    }
    let ratio = width / height;
    if !(width > 0.0 && height > 0.0 && (MIN_ASPECT_RATIO..=MAX_ASPECT_RATIO).contains(&ratio)) {
        return Err(BoundsError::AspectRatio(ratio));
    }
    let edge = to_f64(short_edge);
    let (mut w, mut h) = if ratio >= 1.0 {
        (edge * ratio, edge)
    } else {
        (edge, edge / ratio)
    };
    let area = w * h;
    let max_pixels = to_f64(MAX_PIXELS);
    let size_mode = if area > max_pixels {
        let scale = (max_pixels / area).sqrt();
        w *= scale;
        h *= scale;
        SizeMode::Area
    } else {
        SizeMode::ShortEdge
    };
    Ok(Canvas {
        width: nearest_multiple(w),
        height: nearest_multiple(h),
        size_mode,
    })
}

/// Resolved target geometry; the shapes downstream stages allocate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetShape {
    pub frame_count: usize,
    pub latent_t: usize,
    /// Audio latent frames per channel.
    pub audio_t: usize,
    pub canvas: Canvas,
}

impl TargetShape {
    #[must_use]
    pub fn latent_h(&self) -> usize {
        self.canvas.height / VAE_SPATIAL_STRIDE
    }

    #[must_use]
    pub fn latent_w(&self) -> usize {
        self.canvas.width / VAE_SPATIAL_STRIDE
    }

    /// `[24, T, H/16, W/16]`.
    #[must_use]
    pub fn video_latent_shape(&self) -> [usize; 4] {
        [
            VIDEO_LATENT_CHANNELS,
            self.latent_t,
            self.latent_h(),
            self.latent_w(),
        ]
    }

    /// `[2, 32, audio_t]`.
    #[must_use]
    pub fn audio_latent_shape(&self) -> [usize; 3] {
        [AUDIO_CHANNELS, AUDIO_LATENT_DIM, self.audio_t]
    }

    #[must_use]
    pub fn video_rows(&self) -> usize {
        (self.latent_t / VIDEO_PATCH[0])
            * (self.latent_h() / VIDEO_PATCH[1])
            * (self.latent_w() / VIDEO_PATCH[2])
    }

    #[must_use]
    pub fn audio_rows(&self) -> usize {
        AUDIO_CHANNELS * self.audio_t
    }

    #[must_use]
    pub fn packed_spec(&self, text_len: usize, keyframes: Vec<KeyframeAnchor>) -> PackedSpec {
        PackedSpec {
            text_len,
            latent_t: self.latent_t,
            latent_h: self.latent_h(),
            latent_w: self.latent_w(),
            audio_t: self.audio_t,
            keyframes,
            visual_text: Vec::new(),
        }
    }
}

/// Resolves an explicit-ratio request. Audio length follows the aligned
/// frame count, not the requested duration.
///
/// # Errors
/// Uses the inclusive `[4, 15]` s duration bounds and [`resolve_canvas`].
pub fn resolve_target_shape(
    duration_seconds: f64,
    aspect: AspectRatio,
    short_edge: usize,
) -> Result<TargetShape, BoundsError> {
    let frame_count = frame_count_for_duration(duration_seconds)?;
    let (aw, ah) = aspect.parts();
    let canvas = resolve_canvas(to_f64(aw), to_f64(ah), short_edge)?;
    Ok(TargetShape {
        frame_count,
        latent_t: video_latent_t(frame_count),
        audio_t: audio_latent_t(to_f64(frame_count) / to_f64(FPS)),
        canvas,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutError {
    /// A buffer's element count does not match its declared shape.
    Len {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// A latent axis is not divisible by its patch size.
    Patch { shape: [usize; 4] },
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Len {
                what,
                expected,
                got,
            } => write!(f, "{what}: expected {expected} elements, got {got}"),
            Self::Patch { shape } => write!(
                f,
                "video latent {shape:?} is not divisible by patch {VIDEO_PATCH:?}"
            ),
        }
    }
}

impl std::error::Error for LayoutError {}

fn check_len(what: &'static str, got: &[f32], expected: usize) -> Result<(), LayoutError> {
    if got.len() == expected {
        Ok(())
    } else {
        Err(LayoutError::Len {
            what,
            expected,
            got: got.len(),
        })
    }
}

/// `[C, T, H, W]` latent to `[T * H/2 * W/2, C * 4]` rows
/// (`einsum("nctrhpwq->nthwcrpq")`).
///
/// # Errors
/// On a length mismatch or an axis not divisible by [`VIDEO_PATCH`].
pub fn patchify_video(latent: &[f32], shape: [usize; 4]) -> Result<Vec<f32>, LayoutError> {
    let g = PatchGrid::new(shape)?;
    check_len("video latent", latent, g.len())?;
    let mut rows = vec![0.0; g.len()];
    g.for_each(|row_idx, latent_idx| rows[row_idx] = latent[latent_idx]);
    Ok(rows)
}

/// Inverse of [`patchify_video`] (`einsum("nthwcrpq->nctrhpwq")`).
///
/// # Errors
/// On a length mismatch or an axis not divisible by [`VIDEO_PATCH`].
pub fn unpatchify_video(rows: &[f32], shape: [usize; 4]) -> Result<Vec<f32>, LayoutError> {
    let g = PatchGrid::new(shape)?;
    check_len("video rows", rows, g.len())?;
    let mut latent = vec![0.0; g.len()];
    g.for_each(|row_idx, latent_idx| latent[latent_idx] = rows[row_idx]);
    Ok(latent)
}

/// `[ch, d, t]` latent to channel-major `[ch * t, d]` rows. The reference
/// draws audio noise directly as rows; this is the exact inverse of
/// [`audio_rows_to_latent`].
///
/// # Errors
/// On a length mismatch.
pub fn audio_latent_to_rows(latent: &[f32], shape: [usize; 3]) -> Result<Vec<f32>, LayoutError> {
    let [ch, d, t] = shape;
    check_len("audio latent", latent, ch * d * t)?;
    let mut rows = vec![0.0; latent.len()];
    for c in 0..ch {
        for i in 0..d {
            for j in 0..t {
                rows[(c * t + j) * d + i] = latent[(c * d + i) * t + j];
            }
        }
    }
    Ok(rows)
}

/// `[ch * t, d]` rows to `[ch, d, t]` (`reshape(ch, t, d).permute(0, 2, 1)`).
///
/// # Errors
/// On a length mismatch.
pub fn audio_rows_to_latent(rows: &[f32], shape: [usize; 3]) -> Result<Vec<f32>, LayoutError> {
    let [ch, d, t] = shape;
    check_len("audio rows", rows, ch * d * t)?;
    let mut latent = vec![0.0; rows.len()];
    for c in 0..ch {
        for j in 0..t {
            for i in 0..d {
                latent[(c * d + i) * t + j] = rows[(c * t + j) * d + i];
            }
        }
    }
    Ok(latent)
}

struct PatchGrid {
    c: usize,
    t: usize,
    h: usize,
    w: usize,
}

impl PatchGrid {
    fn new(shape: [usize; 4]) -> Result<Self, LayoutError> {
        let [c, t, h, w] = shape;
        let [pt, ph, pw] = VIDEO_PATCH;
        if !(t.is_multiple_of(pt) && h.is_multiple_of(ph) && w.is_multiple_of(pw)) {
            return Err(LayoutError::Patch { shape });
        }
        Ok(Self { c, t, h, w })
    }

    fn len(&self) -> usize {
        self.c * self.t * self.h * self.w
    }

    /// Visits `(row-major rows index, row-major latent index)` pairs.
    fn for_each(&self, mut f: impl FnMut(usize, usize)) {
        let [pt, ph, pw] = VIDEO_PATCH;
        let (tt, hh, ww) = (self.t / pt, self.h / ph, self.w / pw);
        let mut row_idx = 0;
        for ti in 0..tt {
            for hi in 0..hh {
                for wi in 0..ww {
                    for ci in 0..self.c {
                        for r in 0..pt {
                            for p in 0..ph {
                                for q in 0..pw {
                                    let lt = ti * pt + r;
                                    let lh = hi * ph + p;
                                    let lw = wi * pw + q;
                                    f(row_idx, ((ci * self.t + lt) * self.h + lh) * self.w + lw);
                                    row_idx += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Per-modality rows in packed order; widths are the caller's.
#[derive(Clone, Copy, Debug)]
pub struct ModalityRows<'a> {
    pub text: &'a [f32],
    /// Keyframe condition rows, one frame grid per anchor.
    pub cond: &'a [f32],
    /// Channel-major.
    pub audio: &'a [f32],
    pub video: &'a [f32],
}

/// The request's packed layout: [`build_packed_positions`]'s positions and
/// tags plus the row-level pack/unpack.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedSequencePlan {
    spec: PackedSpec,
    packed: PackedPositions,
}

impl PackedSequencePlan {
    /// # Errors
    /// See [`build_packed_positions`].
    pub fn new(spec: PackedSpec) -> Result<Self, PackedError> {
        let packed = build_packed_positions(&spec)?;
        Ok(Self { spec, packed })
    }

    /// # Errors
    /// See [`build_packed_positions`].
    pub fn for_target(
        shape: &TargetShape,
        text_len: usize,
        keyframes: Vec<KeyframeAnchor>,
    ) -> Result<Self, PackedError> {
        Self::new(shape.packed_spec(text_len, keyframes))
    }

    #[must_use]
    pub fn spec(&self) -> &PackedSpec {
        &self.spec
    }

    #[must_use]
    pub fn segments(&self) -> &Segments {
        &self.packed.segments
    }

    /// Padded length, a multiple of the packing alignment.
    #[must_use]
    pub fn seq_len(&self) -> usize {
        self.packed.seq_len()
    }

    /// Rows before the padding tail.
    #[must_use]
    pub fn used_len(&self) -> usize {
        self.packed.segments.pad.start
    }

    #[must_use]
    pub fn tags(&self) -> &[ModalityTag] {
        &self.packed.tags
    }

    #[must_use]
    pub fn positions(&self) -> &[[f64; 3]] {
        &self.packed.positions
    }

    /// Varlen attention boundaries `[0, used, seq_len]`: padding rows form
    /// their own segment and never mix with real rows.
    #[must_use]
    pub fn cu_seqlens(&self) -> [usize; 3] {
        [0, self.used_len(), self.seq_len()]
    }

    #[must_use]
    pub fn video_latent_shape(&self) -> [usize; 4] {
        [
            VIDEO_LATENT_CHANNELS,
            self.spec.latent_t,
            self.spec.latent_h,
            self.spec.latent_w,
        ]
    }

    #[must_use]
    pub fn audio_latent_shape(&self) -> [usize; 3] {
        [AUDIO_CHANNELS, AUDIO_LATENT_DIM, self.spec.audio_t]
    }

    /// Concatenates projected embeddings (`[rows, hidden]` each) into
    /// `[seq_len, hidden]`; padding rows are zero.
    ///
    /// # Errors
    /// When a modality's row count disagrees with the plan.
    pub fn pack(&self, hidden: usize, rows: ModalityRows<'_>) -> Result<Vec<f32>, LayoutError> {
        let s = self.segments();
        let mut out = vec![0.0; self.seq_len() * hidden];
        for (what, range, src) in [
            ("text rows", &s.text, rows.text),
            ("cond rows", &s.cond, rows.cond),
            ("audio rows", &s.audio, rows.audio),
            ("video rows", &s.video, rows.video),
        ] {
            check_len(what, src, range.len() * hidden)?;
            out[range.start * hidden..range.end * hidden].copy_from_slice(src);
        }
        Ok(out)
    }

    /// The `DiT`'s latent inputs: `x` `[seq_len, 96]` with cond and video rows
    /// at their packed positions, `audio_x` `[seq_len, 32]` with the audio
    /// rows; every other row zero.
    ///
    /// # Errors
    /// When a modality's row count disagrees with the plan.
    pub fn scatter_latent_rows(
        &self,
        cond: &[f32],
        audio: &[f32],
        video: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), LayoutError> {
        let s = self.segments();
        let mut x = vec![0.0; self.seq_len() * VIDEO_ROW_WIDTH];
        let mut audio_x = vec![0.0; self.seq_len() * AUDIO_LATENT_DIM];
        check_len("cond latent rows", cond, s.cond.len() * VIDEO_ROW_WIDTH)?;
        check_len("video latent rows", video, s.video.len() * VIDEO_ROW_WIDTH)?;
        check_len("audio latent rows", audio, s.audio.len() * AUDIO_LATENT_DIM)?;
        x[s.cond.start * VIDEO_ROW_WIDTH..s.cond.end * VIDEO_ROW_WIDTH].copy_from_slice(cond);
        x[s.video.start * VIDEO_ROW_WIDTH..s.video.end * VIDEO_ROW_WIDTH].copy_from_slice(video);
        audio_x[s.audio.start * AUDIO_LATENT_DIM..s.audio.end * AUDIO_LATENT_DIM]
            .copy_from_slice(audio);
        Ok((x, audio_x))
    }

    /// Splits the final layer's two heads back into target latents: video
    /// `[seq_len, 96]` to `[24, T, H, W]` (cond rows dropped), audio
    /// `[seq_len, 32]` to `[2, 32, audio_t]`.
    ///
    /// # Errors
    /// When a head's length is not `seq_len` rows.
    pub fn unpack(
        &self,
        video_out: &[f32],
        audio_out: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), LayoutError> {
        let s = self.segments();
        check_len("video head", video_out, self.seq_len() * VIDEO_ROW_WIDTH)?;
        check_len("audio head", audio_out, self.seq_len() * AUDIO_LATENT_DIM)?;
        let video = unpatchify_video(
            &video_out[s.video.start * VIDEO_ROW_WIDTH..s.video.end * VIDEO_ROW_WIDTH],
            self.video_latent_shape(),
        )?;
        let audio = audio_rows_to_latent(
            &audio_out[s.audio.start * AUDIO_LATENT_DIM..s.audio.end * AUDIO_LATENT_DIM],
            self.audio_latent_shape(),
        )?;
        Ok((video, audio))
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "shape values are far below 2^52"
)]
fn to_f64(n: usize) -> f64 {
    n as f64
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "callers pass validated positive, small values"
)]
fn round_half_even(v: f64) -> usize {
    v.round_ties_even() as usize
}

fn nearest_multiple(v: f64) -> usize {
    (round_half_even(v / to_f64(CANVAS_MULTIPLE)) * CANVAS_MULTIPLE).max(CANVAS_MULTIPLE)
}

/// Number of `AdaLN` modality slots per timestep.
const ADALN_MODALITIES: i64 = 3;
/// `SGLang`'s default `imgvid_cond_noise_aug_for_inference`: the lowest
/// timestep a keyframe condition row takes. A served bundle carries its own
/// in `host_plan.imgvid_cond_noise_aug`; this is the value a capture taken
/// with the reference's defaults used.
#[cfg(any(test, feature = "test-util"))]
pub const DEFAULT_IMGVID_COND_NOISE_AUG: f64 = 0.999;

/// Temporal extent of one request. Audio follows the aligned frame count,
/// not the requested duration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestShape {
    pub frames: usize,
    pub latent_t: usize,
    /// Audio latent frames per channel.
    pub audio_t: usize,
}

impl RequestShape {
    /// The caller validates duration against the served manifest's bounds.
    #[must_use]
    pub fn for_duration(duration_seconds: f64) -> Self {
        let frames = align_frame_count(round_half_even(duration_seconds * to_f64(FPS)));
        Self {
            frames,
            latent_t: video_latent_t(frames),
            audio_t: audio_latent_t(to_f64(frames) / to_f64(FPS)),
        }
    }
}

/// The per-request index inputs of `denoise_compute`; fixed for all steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestRows {
    /// Packed row -> row of `[text; image; audio; zero]`, where the image
    /// rows are the keyframe condition rows, then the video state rows.
    pub row_source: Vec<i64>,
    /// Packed rows of the video segment, in latent row order: the rows the
    /// `DiT` predicts.
    pub video_target_rows: Vec<i64>,
    /// Packed rows of the audio segment, channel-major.
    pub audio_row_index: Vec<i64>,
    /// Varlen attention boundaries `[0, used, seq_len]`: padding rows form
    /// their own segment and never mix with real rows.
    pub cu_seqlens: [u32; 3],
    pub max_seq_len: u32,
}

/// # Panics
/// When a row count exceeds `u32` (far above any H3 geometry).
#[must_use]
pub fn request_rows(packed: &PackedPositions) -> RequestRows {
    let s = &packed.segments;
    let (n_text, n_audio) = (s.text.len(), s.audio.len());
    let n_image = s.cond.len() + s.video.len();
    let mut row_source = vec![to_i64(n_text + n_image + n_audio); packed.seq_len()];
    for (k, row) in s.text.clone().enumerate() {
        row_source[row] = to_i64(k);
    }
    for (k, row) in s.cond.clone().chain(s.video.clone()).enumerate() {
        row_source[row] = to_i64(n_text + k);
    }
    for (k, row) in s.audio.clone().enumerate() {
        row_source[row] = to_i64(n_text + n_image + k);
    }
    let used = u32::try_from(s.pad.start).expect("row count fits u32");
    let seq_len = u32::try_from(packed.seq_len()).expect("row count fits u32");
    RequestRows {
        row_source,
        video_target_rows: s.video.clone().map(to_i64).collect(),
        audio_row_index: s.audio.clone().map(to_i64).collect(),
        cu_seqlens: [0, used, seq_len],
        max_seq_len: used.max(seq_len - used),
    }
}

/// The per-step timestep inputs of `denoise_compute`.
#[derive(Clone, Debug, PartialEq)]
pub struct TimestepPlan {
    /// Ascending unique timesteps (`torch.unique` order).
    pub table: Vec<f32>,
    /// Per row, the index of its timestep in `table`.
    pub inverse: Vec<i64>,
    /// Per row, `inverse * 3 + max(tag, 0)`: the `AdaLN` parameter set.
    /// Padding reads the video set, as the reference's `clamp(min=0)`.
    pub adaln: Vec<i64>,
}

/// The timestep of a row follows its segment, not its tag: audio rows take
/// the audio stream's, keyframe condition rows `max(t_video, cond_noise_aug)`
/// with the bundle's `host_plan.imgvid_cond_noise_aug`, and text, video and
/// padding rows the video stream's. The tag picks the `AdaLN` set only.
#[must_use]
pub fn timestep_plan(
    tags: &[ModalityTag],
    segments: &Segments,
    t_video: f32,
    t_audio: f32,
    cond_noise_aug: f64,
) -> TimestepPlan {
    // As the reference: the max in f64, then the fp32 table.
    #[allow(clippy::cast_possible_truncation, reason = "fp32 timestep table")]
    let t_cond = f64::from(t_video).max(cond_noise_aug) as f32;
    let mut table = vec![t_video, t_audio];
    if !segments.cond.is_empty() {
        table.push(t_cond);
    }
    table.sort_by(f32::total_cmp);
    table.dedup_by(|a, b| a.to_bits() == b.to_bits());
    let slot = |t: f32| {
        to_i64(
            table
                .iter()
                .position(|v| v.to_bits() == t.to_bits())
                .unwrap_or(0),
        )
    };
    let (iv, ia, ic) = (slot(t_video), slot(t_audio), slot(t_cond));
    let mut inverse = vec![iv; tags.len()];
    inverse[segments.audio.clone()].fill(ia);
    inverse[segments.cond.clone()].fill(ic);
    let adaln = inverse
        .iter()
        .zip(tags)
        .map(|(&inv, &tag)| inv * ADALN_MODALITIES + i64::from((tag as i8).max(0)))
        .collect();
    TimestepPlan {
        table,
        inverse,
        adaln,
    }
}

fn to_i64(n: usize) -> i64 {
    i64::try_from(n).expect("row index fits i64")
}
