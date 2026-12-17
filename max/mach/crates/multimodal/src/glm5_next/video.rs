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
//! GLM-5.3-Flash video layout from a container header: which frames are
//! sampled, the canvas they are padded to, the placeholder run per temporal
//! patch and its timestamp label, with no pixel decode.
//!
//! A port of MAX's `glm5_next/vision/video_processor.py`
//! (`Glm5NextVideoProcessor.sample_frames`, `canvas_size`, `grid_thw`) and of
//! the timestamps `glm5_next/tokenizer.py` renders (`index / fps` of every
//! second sampled frame, `{t:.1f} seconds`). The sampler is not GLM-4.6V's
//! rule and its float arithmetic is the reference's, step for step.
//!
//! MAX probes the clip with `PyAV` and samples against `stream.frames` and
//! `average_rate`, which [`ClipProbe`] reproduces from the sample tables. The
//! sampled indices are then decoded by presentation time, which the engine
//! models with [`TrackTiming::frame_selection`].
//!
//! [`TrackTiming::frame_selection`]: crate::mp4_timing::TrackTiming::frame_selection

pub use crate::minimax_m3::video::ClipError;
use crate::{
    LayoutError, MAX_IMAGE_PIXELS, ResizeStrategy, SpanSpec, SpanTokens, TemplateMarkers,
    VideoLayoutMode, VisionConfig,
    minimax_m3::video::ClipProbe,
    mp4_timing::{TrackTiming, parse_track_timing},
    video::{Mp4Metadata, VideoError, parse_mp4_metadata},
};

/// The video processor's sampling rate (`processor_config.json`
/// `video_processor.fps`).
pub const VIDEO_FPS: f64 = 2.0;

/// The most frames one clip samples (`Glm5NextVideoProcessor.max_frames`,
/// which MAX reads from the processor config's `video_processor` section; the
/// engine refuses a checkpoint that sets another).
pub const VIDEO_MAX_FRAMES: u32 = 2048;

/// The most decoder tokens one temporal patch spans before its canvas shrinks
/// (`Glm5NextVideoProcessor.max_entry_tokens`). MAX takes it from the serving
/// `max_batch_input_tokens`, which is 8192 in every shipped Flash recipe.
///
/// It is compiled in rather than read from the engine's own flag because the
/// router lays clips out with this profile and never sees the engine's flag:
/// the router's run lengths and the engine's canvases must agree whatever the
/// flag says. Only a frame over the cap lays out differently, and the engine
/// warns at boot when its `--max-batch-input-tokens` is another value.
pub const VIDEO_ENTRY_CAP_TOKENS: u32 = 8192;

/// The frame rate the reference assumes for a clip that declares none.
pub const DEFAULT_FPS: f64 = 24.0;

/// GLM-5.3-Flash's video config (`processor_config.json`
/// `video_processor`): the image geometry under a 240,000-token budget, with
/// a temporal patch capped at [`VIDEO_ENTRY_CAP_TOKENS`]. A frame's placeholder is the image token
/// (`<|image|>`, 154854), told apart only by sitting inside a
/// `<|begin_of_video|>` span, and the template's image markers wrap each run.
pub const VIDEO_CONFIG: VisionConfig = VisionConfig {
    patch_size: 14,
    merge_size: 2,
    strategy: ResizeStrategy::Glm5NextSmartResize {
        temporal_patch_size: 2,
        min_tokens: 16,
        max_tokens: 240_000,
        max_entry_tokens: VIDEO_ENTRY_CAP_TOKENS,
    },
    span: SpanTokens::Static(SpanSpec {
        image_token_id: 154854,
        begin_marker: None,
        end_marker: None,
    }),
    template_markers: Some(TemplateMarkers {
        begin: 154830,
        end: 154831,
    }),
    video_layout: VideoLayoutMode::PerTemporalPatch,
};

/// A clip's layout: the sampled frames, the canvas, and the prompt runs
/// (one per temporal patch) with their labels.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipLayout {
    /// The sampled display-order frame indices, ascending, an even count. The
    /// last may repeat, which is how the sampler fills an odd tail.
    pub frame_indices: Vec<u32>,
    /// The rate the labels divide indices by.
    pub native_fps: f64,
    /// `(height, width)` every frame is padded to.
    pub canvas: (u32, u32),
    /// `(height, width)` every frame is resized to inside the canvas, which
    /// depends on the sampled frame count.
    pub content: (u32, u32),
    /// Temporal patches: the clip's placeholder runs (the wire
    /// `frame_count`).
    pub grid_t: u32,
    /// Patch rows per temporal patch.
    pub grid_h: u32,
    /// Patch columns per temporal patch.
    pub grid_w: u32,
    /// Placeholders, and embedding rows, per temporal patch (the wire
    /// `token_count`).
    pub tokens_per_run: u32,
    /// Each run's label, `{seconds:.1f} seconds`, in run order.
    pub labels: Vec<String>,
}

/// `np.linspace(start, stop, num, dtype=int)`: the f64 step arithmetic with
/// an exact endpoint, then a floor.
fn linspace_int(start: i64, stop: i64, num: usize) -> Vec<i64> {
    let delta = (stop - start) as f64;
    let div = num.saturating_sub(1);
    (0..num)
        .map(|i| {
            let y = if num > 1 && i == num - 1 {
                stop as f64
            } else if div > 0 {
                let stride = delta / div as f64;
                if stride == 0.0 {
                    (i as f64 / div as f64) * delta + start as f64
                } else {
                    i as f64 * stride + start as f64
                }
            } else {
                i as f64 * delta + start as f64
            };
            y.floor() as i64
        })
        .collect()
}

/// `_second_boundary_walk`: the reference scans each frame's timestamp
/// `i * (1 / native_fps)` for the first at or past a running sum of
/// `1 / target_fps`; this jumps to that frame, with the reference's float
/// arithmetic, keeping at most `limit` steps.
fn second_boundary_walk(
    total: i64,
    native_fps: f64,
    target_fps: f64,
    max_seconds: i64,
    limit: usize,
) -> Vec<i64> {
    let duration_per_frame = 1.0 / native_fps;
    let inv_fps = 1.0 / target_fps;
    let mut indices = Vec::new();
    let mut current_second = 0.0_f64;
    let mut lowest = 0_i64;
    while lowest < total && indices.len() < limit {
        let mut index = lowest.max((current_second / duration_per_frame).ceil() as i64);
        while index > lowest && ((index - 1) as f64) * duration_per_frame >= current_second {
            index -= 1;
        }
        while index < total && (index as f64) * duration_per_frame < current_second {
            index += 1;
        }
        if index >= total {
            break;
        }
        current_second += inv_fps;
        indices.push(index);
        if current_second >= max_seconds as f64 {
            break;
        }
        lowest = index + 1;
    }
    indices
}

/// `Glm5NextVideoProcessor.sample_frames`: the frame indices of a clip the
/// tower sees.
///
/// `duration` is the clip's duration in seconds; `None` (or zero) derives it
/// from the frame count and rate as the reference does. The result is
/// ascending and even in length; it can repeat its last index, and is empty
/// for a clip too short to yield a frame at `target_fps`.
///
/// `native_fps` must be positive.
#[must_use]
pub fn sample_frames(
    total_frames: u32,
    native_fps: f64,
    duration: Option<f64>,
    target_fps: f64,
    max_frames: u32,
) -> Vec<u32> {
    let total = i64::from(total_frames);
    let max_frame_idx = total - 1;
    let duration = match duration {
        Some(d) if d != 0.0 => d,
        _ => (max_frame_idx as f64 / native_fps).round_ties_even() + 1.0,
    };
    let max_seconds = duration as i64;
    let extract_t = ((duration * target_fps) as i64)
        .min(i64::from(max_frames))
        .max(0) as usize;

    let mut indices: Vec<i64> = if (total as usize) < extract_t {
        linspace_int(0, total - 1, extract_t)
    } else {
        second_boundary_walk(total, native_fps, target_fps, max_seconds, extract_t + 1)
    };

    if indices.len() < extract_t {
        let (start, end) = match (indices.first(), indices.last()) {
            (Some(&first), Some(&last)) => (first, last),
            _ => (0, (total - 1).max(0)),
        };
        indices = linspace_int(start, end, extract_t);
    } else if indices.len() > extract_t {
        indices = linspace_int(0, total - 1, extract_t);
    }

    let mut unique: Vec<i64> = Vec::with_capacity(indices.len());
    for index in indices {
        if !unique.contains(&index) {
            unique.push(index);
        }
    }
    if unique.len() & 1 == 1 {
        unique.push(*unique.last().expect("an odd length is non-empty"));
    }
    unique.into_iter().map(|i| i as u32).collect()
}

/// The `(patch_size, merge_size, temporal_patch_size, min, max, entry cap)`
/// of a GLM-5.3-Flash config, or [`LayoutError::WrongVideoLayoutMode`].
fn glm_params(config: &VisionConfig) -> Result<(u32, u32, u32, u32, u32), LayoutError> {
    match config.strategy {
        ResizeStrategy::Glm5NextSmartResize {
            temporal_patch_size,
            min_tokens,
            max_tokens,
            max_entry_tokens,
        } => Ok((
            config.patch_size * config.merge_size,
            temporal_patch_size,
            min_tokens,
            max_tokens,
            max_entry_tokens,
        )),
        _ => Err(LayoutError::WrongVideoLayoutMode),
    }
}

/// `Glm5NextVideoProcessor.canvas_size`: the aligned canvas of a clip of
/// `num_frames` frames of `height x width`, shrunk until one temporal patch
/// fits the entry cap when the config has one.
///
/// # Errors
///
/// [`LayoutError::WrongVideoLayoutMode`] for another family's config, and
/// [`smart_resize`](super::smart_resize)'s refusals.
pub fn video_canvas(
    config: &VisionConfig,
    height: u32,
    width: u32,
    num_frames: u32,
) -> Result<(u32, u32), LayoutError> {
    let (factor, temporal, min, max, entry_cap) = glm_params(config)?;
    let (canvas_h, canvas_w) =
        super::smart_resize(num_frames, height, width, temporal, factor, min, max)?;
    if entry_cap == 0
        || u64::from(canvas_h) * u64::from(canvas_w) / u64::from(factor).pow(2)
            <= u64::from(entry_cap)
    {
        return Ok((canvas_h, canvas_w));
    }
    super::smart_resize(temporal, height, width, temporal, factor, min, entry_cap)
}

/// Lays a clip out from its probe, without decoding a frame.
///
/// # Errors
///
/// [`ClipError::Container`] for a clip with no frames, and
/// [`ClipError::Layout`] for a frame size the budget cannot hold.
pub fn clip_layout(config: &VisionConfig, probe: &ClipProbe) -> Result<ClipLayout, ClipError> {
    if probe.total_frames == 0 {
        return Err(ClipError::Container(VideoError::NoFrames));
    }
    let (_, temporal, ..) = glm_params(config).map_err(ClipError::Layout)?;
    // The engine refuses a frame this large before decoding it, so the router
    // refuses it up front rather than after fetching and routing the clip.
    if u64::from(probe.width) * u64::from(probe.height) > MAX_IMAGE_PIXELS {
        return Err(ClipError::Layout(LayoutError::ExceedsTotalPixels));
    }
    let native_fps = if probe.native_fps > 0.0 {
        probe.native_fps
    } else {
        DEFAULT_FPS
    };
    let mut frame_indices = sample_frames(
        probe.total_frames,
        native_fps,
        Some(f64::from(probe.total_frames) / native_fps),
        VIDEO_FPS,
        VIDEO_MAX_FRAMES,
    );
    // A clip under half a second yields no frame at the target rate; the
    // reference's own sampler returns nothing and the processor then divides
    // by an empty grid, so MAX serves its first frame as one pair.
    if frame_indices.is_empty() {
        frame_indices = vec![0, 0];
    }
    let num_frames = u32::try_from(frame_indices.len()).unwrap_or(u32::MAX);
    let (canvas_h, canvas_w) =
        video_canvas(config, probe.height, probe.width, num_frames).map_err(ClipError::Layout)?;
    let (factor, _, min_tokens, ..) = glm_params(config).map_err(ClipError::Layout)?;
    let content = super::content_size(
        probe.height,
        probe.width,
        (canvas_h, canvas_w),
        num_frames,
        temporal,
        factor,
        min_tokens,
    );
    let grid_t = num_frames.div_ceil(temporal);
    let grid_h = canvas_h / config.patch_size;
    let grid_w = canvas_w / config.patch_size;
    let merge = config.merge_size;
    let labels = frame_indices
        .iter()
        .step_by(2)
        .take(grid_t as usize)
        .map(|&index| timestamp_label(f64::from(index) / native_fps))
        .collect();
    Ok(ClipLayout {
        frame_indices,
        native_fps,
        canvas: (canvas_h, canvas_w),
        content,
        grid_t,
        grid_h,
        grid_w,
        tokens_per_run: grid_h * grid_w / (merge * merge),
        labels,
    })
}

/// A temporal patch's label, `{seconds:.1f} seconds`.
///
/// Python rounds the exact binary value half to even (`0.25` gives `0.2`),
/// as Rust's `{:.1}` does.
#[must_use]
pub fn timestamp_label(seconds: f64) -> String {
    format!("{seconds:.1} seconds")
}

/// The container facts a clip is laid out from.
///
/// # Errors
///
/// [`ClipError::Container`] when the MP4 cannot be read, and
/// [`ClipError::IrregularTiming`] when its timeline cannot be rebuilt.
pub fn probe(meta: &Mp4Metadata, timing: &TrackTiming<'_>) -> Result<ClipProbe, ClipError> {
    ClipProbe::from_tables(meta, timing).map_err(ClipError::IrregularTiming)
}

/// Parses `bytes` and lays the clip out under `config`.
///
/// # Errors
///
/// As [`clip_layout`] and [`probe`].
pub fn layout_from_mp4(config: &VisionConfig, bytes: &[u8]) -> Result<ClipLayout, ClipError> {
    let meta = parse_mp4_metadata(bytes).map_err(ClipError::Container)?;
    let timing = parse_track_timing(bytes).map_err(ClipError::Container)?;
    clip_layout(config, &probe(&meta, &timing)?)
}

/// How many spans MAX's sampled decode splits `num_indices` targets into:
/// one per 8 frames, at most 16 (`_MIN_FRAMES_PER_THREAD`,
/// `_DEFAULT_DECODE_THREADS` in `context/video.py`).
#[must_use]
pub fn decode_chunks(num_indices: usize) -> usize {
    (num_indices / 8).clamp(1, 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe(width: u32, height: u32) -> ClipProbe {
        ClipProbe {
            width,
            height,
            total_frames: 48,
            native_fps: 24.0,
        }
    }

    #[test]
    fn a_frame_over_the_engines_pixel_limit_is_refused_by_the_layout() {
        // 8192 x 8192 is exactly the 64-mebipixel limit; one more row is over.
        assert!(clip_layout(&VIDEO_CONFIG, &probe(8192, 8192)).is_ok());
        assert_eq!(
            clip_layout(&VIDEO_CONFIG, &probe(8192, 8193)),
            Err(ClipError::Layout(LayoutError::ExceedsTotalPixels))
        );
    }
}
