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
//! MiniMax-M3's clip layout: MAX Serve's frame sampling, per-frame resize,
//! temporal groups, encoder segments, timestamp labels and refusals, computed
//! from the container header and a resolved [`LayoutHint`].
//!
//! The sources, all in `max_private/minimax_m3/`:
//!
//! - `vision/video_sampling.py` `sample_frame_indices`: the constant-mode
//!   walk, ported in [`sample_frame_indices`].
//! - `vision_processor.py` `MiniMaxM3VideoProcessor._process_one`: probe,
//!   long-side resize and pixel cap on the probe, decode, the fps-above-native
//!   refusal, the frame resize, then `vision/video_preprocessing.py`
//!   `preprocess_video_frames` (area budget, odd-count padding, `grid_thw`).
//! - `vision/rope.py` `split_max_frames`: encoder segments of at most
//!   `vision_segment_max_frames` temporal groups.
//! - `vision_tokenizer.py` `expand_video_placeholders`: per group, the label
//!   `]<]{ts:.1f} seconds[>[` then [`VIDEO_SPAN`](super::VIDEO_SPAN).
//!
//! A clip whose timing is not regular (a variable frame rate, B-frames
//! without an edit list, a leading empty edit) is laid out the same way, and
//! the engine picks its frames by presentation time as MAX does
//! ([`TrackTiming::frame_selection`]); the labels stay `index / native_fps`,
//! as MAX's are.
//!
//! Two refusals are Mach's own: a clip whose presentation timeline or seeks
//! the tables cannot reproduce ([`IrregularTiming`]: several non-empty edits,
//! a rate other than 1, an edit that drops frames, `sync` sample groups, a
//! sync table libavformat reads differently, or H.264 open GOPs at a
//! variable frame rate), and a segment larger than one engine item
//! ([`ClipError::SegmentTooLarge`]).
//!
//! `tests/minimax_m3_max_parity.rs` pins all of it against goldens computed by
//! MAX's own code.

use std::fmt;

use super::{HintError, LayoutHint, MediaKind, validate_fps, validate_long_side};
use crate::{
    LayoutError, VideoLayoutMode, VisionConfig,
    content_key::frame_content_key,
    mp4_timing::{IrregularTiming, TrackTiming, parse_track_timing},
    profile::ResizeStrategy,
    span::SpanTokens,
    video::{Mp4Metadata, VideoError, parse_mp4_metadata},
};

/// MiniMax-M3's video config. Frames resize with the image rule at the clip's
/// long side (672 without a hint), MAX's `MiniMaxM3VideoProcessor` defaults:
/// `min_pixels` `DEFAULT_MIN_PIXELS`, `max_pixels` `VIDEO_MAX_PIXELS`
/// (`IMAGE_MAX_TOTAL_PIXELS`), the 112 px short-side floor. Temporal groups of
/// two frames (`temporal_patch_size`) and encoder segments of four groups
/// (`vision_segment_max_frames`), as the checkpoint's `vision_config` sets
/// them. The served `minimax-m3` profile's video config.
pub const VIDEO_CONFIG: VisionConfig = VisionConfig {
    patch_size: 14,
    merge_size: 2,
    strategy: ResizeStrategy::SmartResize {
        min_pixels: 4 * 28 * 28,
        max_pixels: 3584 * 3584,
        min_short_side_pixel: 112,
        default_max_long_side_pixel: super::VIDEO_DEFAULT_LONG_SIDE,
        newline_per_row: false,
    },
    span: SpanTokens::Static(super::VIDEO_SPAN),
    template_markers: None,
    video_layout: VideoLayoutMode::PerSegmentedClip {
        temporal_patch_size: 2,
        groups_per_segment: 4,
    },
};

/// The cap on a clip's resized frame area times its sampled frame count
/// (`VIDEO_MAX_TOTAL_PIXELS`).
pub const VIDEO_MAX_TOTAL_PIXELS: u64 = 301_056_000;

/// The sampler's tolerance in seconds (`_EPS`).
const EPS: f64 = 1e-4;

/// What MAX's probe reads from a clip before decoding it
/// (`probe_video_metadata`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipProbe {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Frames in the clip, `stream.frames`.
    pub total_frames: u32,
    /// `float(stream.average_rate)`.
    pub native_fps: f64,
}

impl ClipProbe {
    /// The probe: dimensions from the sample entry, the frame count and rate
    /// from the timing tables. A regular clip's come from
    /// [`TrackTiming::regular`]; any other clip's from
    /// [`TrackTiming::presentation`], whose frames the engine then selects by
    /// timestamp ([`TrackTiming::frame_selection`]).
    ///
    /// # Errors
    ///
    /// The [`IrregularTiming`] [`TrackTiming::presentation`] reports when
    /// the clip is not regular and its presentation timeline cannot be laid
    /// out either.
    pub fn from_tables(
        meta: &Mp4Metadata,
        timing: &TrackTiming<'_>,
    ) -> Result<Self, IrregularTiming> {
        let (total_frames, native_fps) = if let Ok(regular) = timing.regular() {
            (regular.frame_count, regular.native_fps())
        } else {
            let presented = timing.presentation()?;
            (presented.frame_count, presented.native_fps())
        };
        Ok(ClipProbe {
            width: meta.width,
            height: meta.height,
            total_frames,
            native_fps,
        })
    }

    /// Parses the container and probes it ([`from_tables`](Self::from_tables)).
    /// The codec is not checked here.
    ///
    /// # Errors
    ///
    /// [`ClipError::Container`] when the MP4 cannot be read, and
    /// [`ClipError::IrregularTiming`].
    pub fn from_mp4(bytes: &[u8]) -> Result<Self, ClipError> {
        let meta = parse_mp4_metadata(bytes).map_err(ClipError::Container)?;
        let timing = parse_track_timing(bytes).map_err(ClipError::Container)?;
        Self::from_tables(&meta, &timing).map_err(ClipError::IrregularTiming)
    }
}

/// How every frame of a clip is resized and patched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameLayout {
    /// `(height, width)` each decoded frame is first resized to: the
    /// long-side rule's target.
    pub target: (u32, u32),
    /// `(height, width)` the frames are patched at: `target`, unless its area
    /// passed the budget and MAX resampled the frames again.
    pub resized: (u32, u32),
    /// Patch rows per frame.
    pub grid_h: u32,
    /// Patch columns per frame.
    pub grid_w: u32,
    /// Placeholders, and embedding rows, per temporal group (the wire
    /// `token_count`).
    pub tokens_per_run: u32,
}

/// One clip's layout: which frames are sampled, how they are resized and
/// grouped, and the prompt runs and encoder segments they become.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipLayout {
    /// The sampled frames as display-order indices into the clip, strictly
    /// increasing (MAX's `frames_indices`). An odd count is padded to whole
    /// groups by repeating the last frame.
    pub frame_indices: Vec<u32>,
    /// The rate the labels divide indices by.
    pub native_fps: f64,
    /// Every frame's resize and patch grid.
    pub frame: FrameLayout,
    /// Temporal groups, the clip's placeholder runs (the wire `frame_count`).
    pub grid_t: u32,
    /// Each run's label, `]<]{ts:.1f} seconds[>[`, in run order.
    pub labels: Vec<String>,
    /// Frames per temporal group.
    pub temporal_patch_size: u32,
    /// Temporal groups per encoder segment.
    pub groups_per_segment: u32,
}

/// One encoder attention segment of a clip: the unit the engine encodes and
/// caches as one item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClipSegment {
    /// The segment's position in the clip.
    pub index: u32,
    /// Its first run (temporal group).
    pub first_run: u32,
    /// Runs it covers.
    pub runs: u32,
    /// Embedding rows it produces.
    pub rows: u32,
    /// Its first frame, as a position in [`ClipLayout::frame_indices`]
    /// padded to whole groups.
    pub first_frame: u32,
    /// Its frames in that padded list, `runs * temporal_patch_size`.
    pub frame_count: u32,
}

impl ClipSegment {
    /// The segment's cache key, derived from the clip's `content_key` and
    /// the segment index ([`frame_content_key`]). The clip key's tier
    /// separates layouts, so equal indices of two layouts never collide.
    #[must_use]
    pub fn content_key(&self, clip_key: i64) -> i64 {
        frame_content_key(clip_key, self.index)
    }
}

impl ClipLayout {
    /// The clip's placeholder runs, the wire `frame_count`.
    #[must_use]
    pub fn runs(&self) -> u32 {
        self.grid_t
    }

    /// Frames once padded to whole groups: what the encoder consumes.
    #[must_use]
    pub fn padded_frame_count(&self) -> u32 {
        self.grid_t * self.temporal_patch_size
    }

    /// Placeholders across all runs, excluding labels and markers.
    #[must_use]
    pub fn total_tokens(&self) -> u64 {
        u64::from(self.grid_t) * u64::from(self.frame.tokens_per_run)
    }

    /// The encoder segments, in order (`split_max_frames`): runs of at most
    /// `groups_per_segment`, the last one shorter.
    pub fn segments(&self) -> impl Iterator<Item = ClipSegment> + '_ {
        let per = self.groups_per_segment;
        (0..self.grid_t.div_ceil(per)).map(move |index| {
            let first_run = index * per;
            let runs = per.min(self.grid_t - first_run);
            let tps = self.temporal_patch_size;
            ClipSegment {
                index,
                first_run,
                runs,
                rows: runs * self.frame.tokens_per_run,
                first_frame: first_run * tps,
                frame_count: runs * tps,
            }
        })
    }
}

/// Why a clip cannot be laid out.
#[derive(Clone, Debug, PartialEq)]
pub enum ClipError {
    /// The MP4 could not be read.
    Container(VideoError),
    /// Mach-only: the timing tables do not prove that display-order index
    /// selection picks the frames MAX picks by presentation time.
    IrregularTiming(IrregularTiming),
    /// The fps or long side is outside the range MAX accepts.
    Hint(HintError),
    /// A frame dimension is zero, the aspect ratio passes 200, or the config
    /// is not a segmented-clip config.
    Layout(LayoutError),
    /// MAX's video total-pixel cap: resized frame area times sampled frames
    /// passes [`VIDEO_MAX_TOTAL_PIXELS`].
    TooManyPixels {
        /// The resized frame's area.
        frame_pixels: u64,
        /// Sampled frames counted before the cap was passed (the sampler
        /// stops there).
        frames: u64,
    },
    /// The requested fps is above the clip's native rate.
    FpsExceedsNative {
        /// The requested rate.
        fps: f64,
        /// The clip's rate.
        native_fps: f64,
    },
    /// Mach-only: an encoder segment's rows pass the per-item bound the
    /// engine sizes its buffers from. MAX encodes it; reachable only with an
    /// explicit long side above 1764 px.
    SegmentTooLarge {
        /// The largest segment's rows.
        rows: u64,
        /// The per-item bound ([`VisionConfig::max_soft_tokens`]).
        bound: u32,
    },
}

impl fmt::Display for ClipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Container(e) => write!(f, "{e}"),
            Self::IrregularTiming(e) => write!(f, "{e}"),
            Self::Hint(e) => write!(f, "{e}"),
            Self::Layout(e) => write!(f, "{e}"),
            Self::TooManyPixels {
                frame_pixels,
                frames,
            } => write!(
                f,
                "video exceeds max_total_pixels: {frame_pixels} px per frame x at least \
                 {frames} sampled frames > {VIDEO_MAX_TOTAL_PIXELS}"
            ),
            Self::FpsExceedsNative { fps, native_fps } => {
                write!(
                    f,
                    "fps {fps:?} exceeds source video frame rate {native_fps:?}"
                )
            }
            Self::SegmentTooLarge { rows, bound } => write!(
                f,
                "a video encoder segment of {rows} rows exceeds the {bound}-row item bound; \
                 request a smaller max_long_side_pixel"
            ),
        }
    }
}

impl std::error::Error for ClipError {}

/// How every frame of a `width` x `height` clip is resized and patched at
/// `long_side` under `config`: MAX's long-side rule, then the area-budget
/// pass `preprocess_video_frames` runs on its result.
///
/// # Errors
///
/// [`LayoutError::NonPositiveDimension`],
/// [`LayoutError::AspectRatioTooExtreme`], and
/// [`LayoutError::WrongVideoLayoutMode`] for a config that is not a
/// segmented-clip config.
pub fn frame_layout(
    config: &VisionConfig,
    width: u32,
    height: u32,
    long_side: u32,
) -> Result<FrameLayout, LayoutError> {
    if !matches!(
        config.video_layout_mode(),
        VideoLayoutMode::PerSegmentedClip { .. }
    ) {
        return Err(LayoutError::WrongVideoLayoutMode);
    }
    let (target, resized) = config.video_frame_resize(width, height, long_side)?;
    let grid_h = resized.0 / config.patch_size;
    let grid_w = resized.1 / config.patch_size;
    Ok(FrameLayout {
        target,
        resized,
        grid_h,
        grid_w,
        tokens_per_run: grid_h * grid_w / (config.merge_size * config.merge_size),
    })
}

/// Lays a clip out under `config` at the resolved `hint`: the hint's long side
/// (672 without one) and its fps, widened as
/// [`LayoutHint::sampling_fps`] does so both sides of the wire walk the same
/// rate.
///
/// # Errors
///
/// As [`clip_layout_at`], and [`ClipError::Hint`] for a hint
/// [`LayoutHint::validate`] refuses.
pub fn clip_layout(
    config: &VisionConfig,
    probe: &ClipProbe,
    hint: &LayoutHint,
) -> Result<ClipLayout, ClipError> {
    hint.validate(MediaKind::Video).map_err(ClipError::Hint)?;
    clip_layout_at(
        config,
        probe,
        hint.sampling_fps(),
        hint.long_side(MediaKind::Video),
    )
}

/// Lays a clip out at `fps` and `long_side` as MAX's
/// `MiniMaxM3VideoProcessor` does, checking in MAX's order: the fps and long
/// side ranges, the frame's dimensions and aspect ratio, the total-pixel cap,
/// then fps above the native rate; last, Mach's segment bound.
///
/// # Errors
///
/// [`ClipError::Hint`], [`ClipError::Layout`], [`ClipError::TooManyPixels`],
/// [`ClipError::FpsExceedsNative`], [`ClipError::SegmentTooLarge`], and
/// [`ClipError::Container`] with [`VideoError::NoFrames`] for an empty probe.
pub fn clip_layout_at(
    config: &VisionConfig,
    probe: &ClipProbe,
    fps: f64,
    long_side: u32,
) -> Result<ClipLayout, ClipError> {
    let VideoLayoutMode::PerSegmentedClip {
        temporal_patch_size,
        groups_per_segment,
    } = config.video_layout_mode()
    else {
        return Err(ClipError::Layout(LayoutError::WrongVideoLayoutMode));
    };
    validate_fps(fps).map_err(ClipError::Hint)?;
    validate_long_side(u64::from(long_side)).map_err(ClipError::Hint)?;
    if probe.total_frames == 0 {
        return Err(ClipError::Container(VideoError::NoFrames));
    }
    let frame =
        frame_layout(config, probe.width, probe.height, long_side).map_err(ClipError::Layout)?;

    // MAX checks the cap on the probe, with the long-side target, before
    // decoding; the walk stops once the count passes it, which bounds the
    // work a hostile header can ask for.
    let frame_pixels = u64::from(frame.target.0) * u64::from(frame.target.1);
    let allowed = VIDEO_MAX_TOTAL_PIXELS / frame_pixels;
    let limit = usize::try_from(allowed + 1).unwrap_or(usize::MAX);
    let frame_indices = walk(probe.total_frames, probe.native_fps, fps, limit);
    let frames = frame_indices.len() as u64;
    if frames > allowed {
        return Err(ClipError::TooManyPixels {
            frame_pixels,
            frames,
        });
    }
    if fps_exceeds_native(fps, probe.native_fps) {
        return Err(ClipError::FpsExceedsNative {
            fps,
            native_fps: probe.native_fps,
        });
    }

    let n = frame_indices.len() as u32;
    let grid_t = n.div_ceil(temporal_patch_size);
    let labels = (0..grid_t)
        .map(|g| {
            let at = (g * temporal_patch_size).min(n - 1) as usize;
            timestamp_label(f64::from(frame_indices[at]) / probe.native_fps)
        })
        .collect();
    let largest = u64::from(groups_per_segment.min(grid_t)) * u64::from(frame.tokens_per_run);
    let bound = config.max_soft_tokens().unwrap_or(u32::MAX);
    if largest > u64::from(bound) {
        return Err(ClipError::SegmentTooLarge {
            rows: largest,
            bound,
        });
    }
    Ok(ClipLayout {
        frame_indices,
        native_fps: probe.native_fps,
        frame,
        grid_t,
        labels,
        temporal_patch_size,
        groups_per_segment,
    })
}

/// MAX's `sample_frame_indices`: frame 0, then each frame at least `1 / fps`
/// seconds after the last kept one (less a 1e-4 s tolerance), then the final
/// frame when it is more than 1e-4 s past the last kept one. No frame cap.
/// `native_fps` and `fps` must be finite and positive.
#[must_use]
pub fn sample_frame_indices(total_frames: u32, native_fps: f64, fps: f64) -> Vec<u32> {
    walk(total_frames, native_fps, fps, usize::MAX)
}

/// `_constant_mode_walk`, in its f64 operation order, stopping once `limit`
/// indices are kept.
fn walk(total_frames: u32, native_fps: f64, fps: f64, limit: usize) -> Vec<u32> {
    if total_frames == 0 {
        return Vec::new();
    }
    let interval = 1.0 / fps;
    let mut indices: Vec<u32> = Vec::new();
    let mut prev_ts = f64::NEG_INFINITY;
    loop {
        let target = match indices.last() {
            None => 0,
            Some(&last) => {
                let target_ts = prev_ts + interval - EPS;
                // `math.ceil` is exact; a negative ceiling loses to
                // `last + 1` either way, and `as` saturates.
                let ceil = (target_ts * native_fps).ceil() as u64;
                ceil.max(u64::from(last) + 1)
            }
        };
        if target >= u64::from(total_frames) || indices.len() == limit {
            break;
        }
        indices.push(target as u32);
        prev_ts = target as f64 / native_fps;
    }
    let last = total_frames - 1;
    if indices.last().is_some_and(|&tail| tail != last)
        && f64::from(last) / native_fps - prev_ts > EPS
        && indices.len() < limit
    {
        indices.push(last);
    }
    if indices.is_empty() {
        indices.push(0);
    }
    indices
}

/// MAX's `validate_fps_within_native` refusal: `fps` above `native_fps` and
/// not `math.isclose` to it (relative tolerance 1e-9).
#[must_use]
pub fn fps_exceeds_native(fps: f64, native_fps: f64) -> bool {
    fps > native_fps && !python_isclose(fps, native_fps)
}

/// `math.isclose(a, b)` with its defaults, as `CPython` computes it.
#[allow(clippy::float_cmp, reason = "CPython's first test is exact equality")]
fn python_isclose(a: f64, b: f64) -> bool {
    const REL_TOL: f64 = 1e-9;
    if a == b {
        return true;
    }
    if a.is_infinite() || b.is_infinite() {
        return false;
    }
    let diff = (b - a).abs();
    diff <= (REL_TOL * b).abs() || diff <= (REL_TOL * a).abs()
}

/// A temporal group's label, `]<]{seconds:.1f} seconds[>[`.
///
/// Python formats `.1f` by rounding the exact binary value half to even
/// (`1.25` gives `1.2`; `1.15`, stored below the tie, gives `1.1`), keeping
/// the sign of a value that rounds to zero; Rust's `{:.1}` does the same
/// (since 1.67). Only NaN is spelled differently, and no label divides to
/// one.
#[must_use]
pub fn timestamp_label(seconds: f64) -> String {
    if seconds.is_nan() {
        return "]<]nan seconds[>[".to_owned();
    }
    format!("]<]{seconds:.1} seconds[>[")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile;

    fn probe(width: u32, height: u32, total_frames: u32, native_fps: f64) -> ClipProbe {
        ClipProbe {
            width,
            height,
            total_frames,
            native_fps,
        }
    }

    #[test]
    fn the_walk_keeps_frame_zero_steps_by_the_interval_and_keeps_the_last_frame() {
        assert_eq!(
            sample_frame_indices(240, 24.0, 1.0),
            [0, 24, 48, 72, 96, 120, 144, 168, 192, 216, 239]
        );
        // The final frame is dropped when it lands within 1e-4 s of the last
        // kept one.
        assert_eq!(sample_frame_indices(25, 24.0, 1.0), [0, 24]);
        assert_eq!(sample_frame_indices(26, 24.0, 1.0), [0, 24, 25]);
        // A short clip still yields frame 0, and an empty one nothing.
        assert_eq!(sample_frame_indices(1, 24.0, 1.0), [0]);
        assert_eq!(sample_frame_indices(0, 24.0, 1.0), Vec::<u32>::new());
        // Faster than native: every frame, one step at a time.
        assert_eq!(sample_frame_indices(4, 2.0, 5.0), [0, 1, 2, 3]);
    }

    /// Python's `format(x, '.1f')` for ties, values stored either side of a
    /// tie, signed zero and integers past 2^53.
    #[test]
    fn labels_round_the_binary_value_half_to_even() {
        for (x, want) in [
            (0.0, "0.0"),
            (1.15, "1.1"),
            (1.25, "1.2"),
            (1.35, "1.4"),
            (0.05, "0.1"),
            (0.25, "0.2"),
            (0.75, "0.8"),
            (2.5, "2.5"),
            (9.96, "10.0"),
            (1e-300, "0.0"),
            (-0.0, "-0.0"),
            (-0.04, "-0.0"),
            (123_456_789.95, "123456790.0"),
            (2f64.powi(124), "21267647932558653966460912964485513216.0"),
            (f64::NAN, "nan"),
        ] {
            assert_eq!(timestamp_label(x), format!("]<]{want} seconds[>["), "{x}");
        }
        assert_eq!(timestamp_label(23.0 / 20.0), "]<]1.1 seconds[>[");
    }

    #[test]
    fn fps_may_equal_but_not_exceed_the_native_rate() {
        assert!(!fps_exceeds_native(1.0, 1.0));
        assert!(!fps_exceeds_native(1.0 + 5e-10, 1.0));
        assert!(fps_exceeds_native(1.0 + 2e-9, 1.0));
        assert!(fps_exceeds_native(1.0, 0.5));
        assert!(!fps_exceeds_native(0.5, 24.0));
    }

    #[test]
    fn a_clip_lays_out_as_groups_runs_and_segments() {
        let l = clip_layout(
            &VIDEO_CONFIG,
            &probe(320, 240, 720, 24.0),
            &LayoutHint::NONE,
        )
        .unwrap();
        // 31 frames at 1 fps: 0, 24, ..., 696, 719.
        assert_eq!(l.frame_indices.len(), 31);
        assert_eq!((l.frame.target, l.frame.resized), ((252, 336), (252, 336)));
        assert_eq!(
            (
                l.grid_t,
                l.frame.grid_h,
                l.frame.grid_w,
                l.frame.tokens_per_run
            ),
            (16, 18, 24, 108)
        );
        assert_eq!(
            (l.runs(), l.padded_frame_count(), l.total_tokens()),
            (16, 32, 1728)
        );
        assert_eq!(l.labels.len(), 16);
        assert_eq!(l.labels[0], "]<]0.0 seconds[>[");
        // The last group pairs index 719 with its own repeat.
        assert_eq!(l.labels[15], "]<]30.0 seconds[>[");
        let segments: Vec<_> = l.segments().collect();
        assert_eq!(segments.len(), 4);
        assert!(segments.iter().all(|s| s.runs == 4 && s.rows == 432));
        assert_eq!((segments[3].first_frame, segments[3].frame_count), (24, 8));
        let keys: std::collections::HashSet<_> =
            segments.iter().map(|s| s.content_key(7)).collect();
        assert_eq!(keys.len(), 4);
    }

    #[test]
    fn refusals_come_in_maxs_order() {
        let at = |p: ClipProbe, fps: f64, long_side: u32| {
            clip_layout_at(&VIDEO_CONFIG, &p, fps, long_side)
        };
        // Aspect before the pixel cap and the native rate.
        assert_eq!(
            at(probe(16, 3216, 1_000_000, 0.5), 1.0, 672),
            Err(ClipError::Layout(LayoutError::AspectRatioTooExtreme))
        );
        // The pixel cap before the native rate: 2 sampled 672x672 frames fit
        // 301,056,000 px 666 times.
        assert!(matches!(
            at(probe(672, 672, 1334, 1.0), 1.0, 672),
            Err(ClipError::TooManyPixels { frames: 667, .. })
        ));
        assert!(at(probe(672, 672, 666, 1.0), 1.0, 672).is_ok());
        assert_eq!(
            at(probe(320, 240, 12, 0.5), 1.0, 672),
            Err(ClipError::FpsExceedsNative {
                fps: 1.0,
                native_fps: 0.5
            })
        );
        assert!(at(probe(320, 240, 12, 0.5), 0.5, 672).is_ok());
        assert!(matches!(
            at(probe(320, 240, 12, 24.0), 5.5, 672),
            Err(ClipError::Hint(_))
        ));
        assert!(matches!(
            at(probe(320, 240, 12, 24.0), 1.0, 701),
            Err(ClipError::Hint(_))
        ));
    }

    #[test]
    fn a_hostile_frame_count_stops_the_walk_at_the_pixel_cap() {
        let result = clip_layout_at(&VIDEO_CONFIG, &probe(16, 3200, u32::MAX, 30.0), 5.0, 3584);
        assert!(matches!(result, Err(ClipError::TooManyPixels { .. })));
    }

    /// The design sized one engine item for 16,384 rows; detail tiers stay far
    /// below it, but a large explicit long side lets a whole segment pass it.
    #[test]
    fn a_segment_past_the_item_bound_is_refused() {
        let at = |w, h, frames, long_side| {
            clip_layout_at(&VIDEO_CONFIG, &probe(w, h, frames, 1.0), 1.0, long_side)
        };
        // 1764 px: a 2123 px square overshoots to 1792, (1792 / 14)^2 / 4 =
        // 4096 rows per run, so four runs fill the bound exactly.
        let l = at(2123, 2123, 8, 1764).unwrap();
        assert_eq!(
            (l.frame.tokens_per_run, l.segments().next().unwrap().rows),
            (4096, 16_384)
        );
        assert_eq!(
            at(2016, 2016, 8, 2016),
            Err(ClipError::SegmentTooLarge {
                rows: 20_736,
                bound: 16_384
            })
        );
        // One run of a 3584 px frame fills the bound alone.
        assert_eq!(
            at(3584, 3584, 1, 3584).unwrap().frame.tokens_per_run,
            16_384
        );
    }

    /// At the 3584 long side a one-ulp overshoot (a 4200 px square) targets
    /// 3612 px a side; MAX shrinks that frame to the area budget instead of
    /// refusing it as it refuses the image.
    #[test]
    fn an_overshooting_frame_is_shrunk_to_the_area_budget() {
        let l = clip_layout_at(&VIDEO_CONFIG, &probe(4200, 4200, 1, 1.0), 1.0, 3584).unwrap();
        assert_eq!(l.frame.target, (3612, 3612));
        assert_eq!(l.frame.resized, (3584, 3584));
        assert_eq!(l.frame.tokens_per_run, 16_384);
    }

    #[test]
    fn only_a_segmented_clip_config_lays_out_here() {
        let gemma = profile("gemma4").unwrap().video().unwrap();
        assert_eq!(
            clip_layout_at(&gemma, &probe(320, 240, 10, 24.0), 1.0, 672),
            Err(ClipError::Layout(LayoutError::WrongVideoLayoutMode))
        );
        // An image config resizes with the same strategy, but is per-frame.
        let image = profile(super::super::PROFILE_NAME).unwrap().vision();
        assert_eq!(
            frame_layout(&image, 320, 240, 672),
            Err(LayoutError::WrongVideoLayoutMode)
        );
        // And the per-frame and per-clip entry points refuse this config.
        assert_eq!(
            VIDEO_CONFIG.layout(320, 240, None),
            Err(LayoutError::WrongVideoLayoutMode)
        );
        assert_eq!(
            VIDEO_CONFIG.clip_layout(10, 320, 240),
            Err(LayoutError::WrongVideoLayoutMode)
        );
        assert_eq!(VIDEO_CONFIG.max_soft_tokens(), Some(16_384));
    }
}
