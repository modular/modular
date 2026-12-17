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
//! MiniMax-M3 video: one clip's MP4 bytes to the encoder inputs of each of
//! its attention segments, as MAX's `MiniMaxM3VideoProcessor._process_one`
//! prepares them (`max_private/minimax_m3/vision_processor.py`,
//! `vision/video_preprocessing.py`).
//!
//! The layout (sampled frames, resizes, groups, segments) is
//! `multimodal::minimax_m3::video`'s, from the container header alone, so a
//! refusal costs no decode. Then each sampled frame, in display order:
//!
//! 1. decodes with `OpenH264` and converts to RGB as `PyAV`'s
//!    `to_ndarray(format="rgb24")` does ([`crate::yuv_rgb`]), with the colour
//!    matrix and range libavcodec would tag it with ([`crate::h264_colour`]);
//! 2. resizes to the long-side target in float (`resize_chw` with
//!    `round_to_uint8=False`), skipped at the decoded size, and again to the
//!    area budget when the target overshoots it (`preprocess_video_frames`);
//! 3. normalizes, rounds to bf16 and lands in its temporal group's half of
//!    each patch row of its segment.
//!
//! An odd frame count repeats the last frame. A frame is never held at
//! source resolution beyond its own resize, so a long 4K clip costs its
//! patch rows plus one frame.
//!
//! H.265/HEVC tracks (`hvc1`, `hev1`) take the same steps with libavcodec
//! decoding them ([`crate::hevc`]) when the crate is built with its `hevc`
//! feature; without it they are refused at the header like any other codec.
//!
//! Each sampled index decodes the display-order frame MAX's timestamp walk
//! takes for it ([`M3ClipPlan::source_frames`]): the index itself on a
//! regular clip, an earlier or later frame on a variable-frame-rate one.
//!
//! Divergences from MAX, by design: a clip whose data ends before its sample
//! table does is refused rather than filled, a clip whose presentation
//! timeline the tables cannot rebuild is refused, and only H.264 and (with
//! the `hevc` feature) H.265 decode.

use multimodal::{
    Profile, VideoLayoutMode, VisionConfig,
    minimax_m3::{
        LayoutHint,
        video::{ClipError, ClipLayout, ClipProbe, clip_layout},
    },
    mp4_timing::parse_track_timing,
};
use openh264::formats::YUVSource;

use super::{
    IMAGE_MEAN, IMAGE_STD, M3VisionInputs, MERGE_SIZE, MiniMaxM3Preprocessor, PATCH, PATCH_DIM,
    PATCH_SIZE, SEGMENT_MAX_GRID_T, TEMPORAL_PATCH_SIZE, f32_to_bf16_bits,
    resize::{Sample, resize_rgb_f32},
};
use crate::{
    MAX_IMAGE_PIXELS, PreprocessError, h264_colour::frame_colour, video::H264Demux,
    yuv_rgb::YuvToRgb,
};

const FRAME_PATCH: usize = PATCH * PATCH;

/// A clip's layout and the container probe it was computed from.
#[derive(Clone, Debug, PartialEq)]
pub struct M3ClipPlan {
    /// What the container header declares.
    pub probe: ClipProbe,
    /// The sampled frames, their resize, groups and segments.
    pub layout: ClipLayout,
    /// The display-order frame decoded for each of `layout.frame_indices`:
    /// the frame MAX's sampled decode returns (`TrackTiming::frame_selection`),
    /// which is the index itself on a regular closed-GOP clip. The labels and
    /// layout keep the indices, as MAX's do.
    pub source_frames: Vec<u32>,
}

/// Checks that `video` is the segmented-clip config the constants here
/// assume.
pub(super) fn check_video_config(video: &VisionConfig) -> Result<(), PreprocessError> {
    let expected = VideoLayoutMode::PerSegmentedClip {
        temporal_patch_size: TEMPORAL_PATCH_SIZE,
        groups_per_segment: SEGMENT_MAX_GRID_T,
    };
    if video.video_layout_mode() != expected
        || video.patch_size != PATCH_SIZE
        || video.merge_size != MERGE_SIZE
    {
        return Err(PreprocessError::Config(format!(
            "the MiniMax-M3 video config is not {expected:?} at patch {PATCH_SIZE}, merge \
             {MERGE_SIZE}",
        )));
    }
    Ok(())
}

impl MiniMaxM3Preprocessor {
    /// Whether the bound profile serves video.
    #[must_use]
    pub fn serves_video(&self) -> bool {
        self.video.is_some()
    }

    /// Lays a clip out from its container header at `hint`, without
    /// decoding a frame.
    ///
    /// # Errors
    ///
    /// - [`PreprocessError::Config`] when the profile serves no video.
    /// - [`PreprocessError::TooLarge`] for a payload over the profile's video
    ///   byte cap, or a frame size over [`MAX_IMAGE_PIXELS`].
    /// - [`PreprocessError::UnsupportedVideoCodec`] for a track that is not
    ///   H.264, or H.265 in a build with the `hevc` feature.
    /// - [`PreprocessError::Clip`] for a container that cannot be read, a
    ///   clip whose timing is not regular, and every refusal of
    ///   [`clip_layout`].
    pub fn plan_clip(
        &self,
        bytes: &[u8],
        hint: &LayoutHint,
    ) -> Result<M3ClipPlan, PreprocessError> {
        plan_m3_clip(self.profile, bytes, hint)
    }

    /// Decodes the planned clip's sampled frames and builds one
    /// [`M3VisionInputs`] per encoder segment, in segment order.
    ///
    /// # Errors
    ///
    /// - [`PreprocessError::Decode`] for a container or bitstream that does
    ///   not decode, including a clip whose data ends before the frames its
    ///   sample table declares.
    /// - [`PreprocessError::UnsupportedVideoCodec`] for a colour matrix MAX
    ///   cannot convert either.
    /// - [`PreprocessError::Layout`] for a frame that decodes to a size other
    ///   than the one the container declares.
    /// - [`PreprocessError::TooLarge`] for a frame whose coded size passes
    ///   [`MAX_IMAGE_PIXELS`].
    pub fn preprocess_clip(
        &self,
        bytes: &[u8],
        plan: &M3ClipPlan,
    ) -> Result<Vec<M3VisionInputs>, PreprocessError> {
        #[cfg(feature = "hevc")]
        if multimodal::parse_mp4_metadata(bytes).is_ok_and(|meta| meta.is_hevc()) {
            return Self::preprocess_hevc_clip(bytes, plan);
        }
        let M3ClipPlan {
            probe,
            layout,
            source_frames,
        } = plan;
        let demux = H264Demux::open(bytes)?;
        let sps = demux
            .sps()
            .first()
            .ok_or_else(|| PreprocessError::Decode("the avcC carries no SPS".to_owned()))?;
        let colour = frame_colour(sps, bytes).map_err(PreprocessError::Decode)?;
        let convert = YuvToRgb::new(colour.matrix, colour.full_range)?;

        let mut writer = ClipWriter::new(layout);
        let indices: Vec<usize> = source_frames.iter().map(|&i| i as usize).collect();
        let mut failure = None;
        demux.decode_sampled(probe.total_frames as usize, &indices, |yuv| {
            if failure.is_some() {
                return;
            }
            let (width, height) = yuv.dimensions();
            if (width, height) != (probe.width as usize, probe.height as usize) {
                failure = Some(frame_size_mismatch(
                    (width, height),
                    (probe.width as usize, probe.height as usize),
                ));
                return;
            }
            let rgb = convert.convert((yuv.y(), yuv.u(), yuv.v()), yuv.strides(), (width, height));
            writer.push_frame(&rgb, (probe.width, probe.height));
        })?;
        if let Some(failure) = failure {
            return Err(failure);
        }
        writer.finish()
    }

    /// [`preprocess_clip`](Self::preprocess_clip) for an HEVC track: the same
    /// frames, resizes and scatter, decoded by libavcodec and converted as
    /// `PyAV` converts them ([`crate::hevc`]).
    #[cfg(feature = "hevc")]
    fn preprocess_hevc_clip(
        bytes: &[u8],
        plan: &M3ClipPlan,
    ) -> Result<Vec<M3VisionInputs>, PreprocessError> {
        let M3ClipPlan {
            probe,
            layout,
            source_frames,
        } = plan;
        let demux = crate::hevc::HevcDemux::open(bytes)?;
        let mut writer = ClipWriter::new(layout);
        let indices: Vec<usize> = source_frames.iter().map(|&i| i as usize).collect();
        demux.decode_sampled(probe.total_frames as usize, &indices, |rgb| {
            if (rgb.width, rgb.height) != (probe.width as usize, probe.height as usize) {
                return Err(frame_size_mismatch(
                    (rgb.width, rgb.height),
                    (probe.width as usize, probe.height as usize),
                ));
            }
            writer.push_frame(&rgb.pixels, (probe.width, probe.height));
            Ok(())
        })?;
        writer.finish()
    }
}

/// Lays a clip out from its container header under `profile`'s segmented
/// video config at `hint`, without decoding a frame.
///
/// # Errors
///
/// As [`MiniMaxM3Preprocessor::plan_clip`].
pub fn plan_m3_clip(
    profile: &Profile,
    bytes: &[u8],
    hint: &LayoutHint,
) -> Result<M3ClipPlan, PreprocessError> {
    let video = profile.video().ok_or_else(|| {
        PreprocessError::Config(format!("the {} profile serves no video", profile.name()))
    })?;
    check_video_config(&video)?;
    let byte_cap = profile.max_video_bytes();
    if byte_cap != 0 && bytes.len() as u64 > byte_cap {
        return Err(PreprocessError::TooLarge(format!(
            "video payload is {} bytes, over the {byte_cap}-byte cap",
            bytes.len(),
        )));
    }
    let meta = multimodal::parse_mp4_metadata(bytes)
        .map_err(|e| PreprocessError::Clip(ClipError::Container(e)))?;
    if !(meta.is_h264() || cfg!(feature = "hevc") && meta.is_hevc()) {
        let codec = core::str::from_utf8(&meta.codec).unwrap_or("????");
        return Err(PreprocessError::UnsupportedVideoCodec(if meta.is_hevc() {
            format!(
                "video codec {codec:?} is H.265, which this engine was built without \
                 (vision-preprocess's `hevc` feature)"
            )
        } else if cfg!(feature = "hevc") {
            format!("video codec {codec:?} is neither H.264 nor H.265")
        } else {
            format!("video codec {codec:?} is not H.264")
        }));
    }
    let pixels = u64::from(meta.width) * u64::from(meta.height);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(PreprocessError::TooLarge(format!(
            "{}x{} frames declare {pixels} pixels, over the {MAX_IMAGE_PIXELS}-pixel limit",
            meta.width, meta.height,
        )));
    }
    let timing =
        parse_track_timing(bytes).map_err(|e| PreprocessError::Clip(ClipError::Container(e)))?;
    let probe = ClipProbe::from_tables(&meta, &timing)
        .map_err(|e| PreprocessError::Clip(ClipError::IrregularTiming(e)))?;
    let layout = clip_layout(&video, &probe, hint).map_err(PreprocessError::Clip)?;
    // Only an HEVC track with open GOPs has RASL pictures to account
    // for, and reading them rereads the container.
    let rasl = if meta.is_hevc()
        && timing
            .presentation()
            .is_ok_and(|presented| presented.has_open_gops())
    {
        Some(crate::hevc_nal::rasl_flags(bytes)?)
    } else {
        None
    };
    let source_frames = timing
        .frame_selection(&layout.frame_indices, rasl.as_deref())
        .map_err(|e| PreprocessError::Clip(ClipError::IrregularTiming(e)))?;
    Ok(M3ClipPlan {
        probe,
        layout,
        source_frames,
    })
}

/// Lands a clip's frames, one at a time, in their segments' patch rows.
struct ClipWriter<'a> {
    layout: &'a ClipLayout,
    /// Each segment's `[runs * grid_h * grid_w, PATCH_DIM]` bf16 bits.
    segments: Vec<Vec<u16>>,
    /// Frames landed so far.
    frames: usize,
}

impl<'a> ClipWriter<'a> {
    fn new(layout: &'a ClipLayout) -> Self {
        let per_run = layout.frame.grid_h as usize * layout.frame.grid_w as usize * PATCH_DIM;
        Self {
            segments: layout
                .segments()
                .map(|segment| vec![0u16; segment.runs as usize * per_run])
                .collect(),
            layout,
            frames: 0,
        }
    }

    /// Resizes the next frame, decoded at `source` (`(width, height)`), as
    /// MAX does and writes it into its slots.
    fn push_frame(&mut self, rgb: &[u8], (width, height): (u32, u32)) {
        let frame = self.layout.frame;
        let (target_h, target_w) = frame.target;
        let (resized_h, resized_w) = frame.resized;
        // MAX's first resize is skipped at the decoded size; its second runs
        // only when the long-side target passes the area budget.
        let at_target = ((target_w, target_h) != (width, height))
            .then(|| resize_rgb_f32(rgb, width, height, target_w, target_h));
        match (&at_target, (resized_w, resized_h) != (target_w, target_h)) {
            (None, false) => self.write(rgb),
            (Some(values), false) => self.write(values),
            (None, true) => {
                self.write(&resize_rgb_f32(rgb, width, height, resized_w, resized_h));
            }
            (Some(values), true) => {
                self.write(&resize_rgb_f32(
                    values, target_w, target_h, resized_w, resized_h,
                ));
            }
        }
    }

    /// Normalizes one resized HWC frame and scatters it into its temporal
    /// group's half of every patch row, in MAX's `patchify` order.
    fn write<T: Sample>(&mut self, values: &[T]) {
        let k = self.frames;
        self.frames += 1;
        let groups_per_segment = self.layout.groups_per_segment as usize;
        let temporal = self.layout.temporal_patch_size as usize;
        let (group, slot) = (k / temporal, k % temporal);
        let (grid_h, grid_w) = (
            self.layout.frame.grid_h as usize,
            self.layout.frame.grid_w as usize,
        );
        let width = grid_w * PATCH;
        let merge = MERGE_SIZE as usize;
        let rows = &mut self.segments[group / groups_per_segment];
        let group_row = (group % groups_per_segment) * grid_h * grid_w;
        let norm = normalization();
        for py in 0..grid_h {
            for px in 0..grid_w {
                let block = (py / merge) * (grid_w / merge) + px / merge;
                let row = group_row + block * merge * merge + (py % merge) * merge + px % merge;
                let base = row * PATCH_DIM + slot * FRAME_PATCH;
                for (c, &(mean, std)) in norm.iter().enumerate() {
                    let out = &mut rows[base + c * temporal * FRAME_PATCH..][..FRAME_PATCH];
                    for (y, out_row) in out.as_chunks_mut::<PATCH>().0.iter_mut().enumerate() {
                        let first = ((py * PATCH + y) * width + px * PATCH) * 3 + c;
                        for (o, v) in out_row.iter_mut().zip(values[first..].iter().step_by(3)) {
                            *o = f32_to_bf16_bits(((v.to_f32() / 255.0) - mean) / std);
                        }
                    }
                }
            }
        }
    }

    /// Pads an odd frame count by repeating the last frame and wraps each
    /// segment's rows.
    fn finish(mut self) -> Result<Vec<M3VisionInputs>, PreprocessError> {
        let sampled = self.layout.frame_indices.len();
        if self.frames != sampled {
            return Err(PreprocessError::Decode(format!(
                "decoded {} of the {sampled} sampled frames",
                self.frames,
            )));
        }
        let temporal = self.layout.temporal_patch_size as usize;
        if !sampled.is_multiple_of(temporal) {
            // `pad_temporal`: the last group's empty slot takes the last
            // frame, which sits in slot 0.
            let group = sampled / temporal;
            let groups_per_segment = self.layout.groups_per_segment as usize;
            let rows_per_group =
                self.layout.frame.grid_h as usize * self.layout.frame.grid_w as usize;
            let rows = &mut self.segments[group / groups_per_segment];
            let first_row = (group % groups_per_segment) * rows_per_group;
            for row in first_row..first_row + rows_per_group {
                for c in 0..3 {
                    let channel = row * PATCH_DIM + c * temporal * FRAME_PATCH;
                    for slot in 1..temporal {
                        rows.copy_within(
                            channel..channel + FRAME_PATCH,
                            channel + slot * FRAME_PATCH,
                        );
                    }
                }
            }
        }
        let (grid_h, grid_w) = (self.layout.frame.grid_h, self.layout.frame.grid_w);
        self.layout
            .segments()
            .zip(self.segments)
            .map(|(segment, rows)| M3VisionInputs::from_grid(rows, [segment.runs, grid_h, grid_w]))
            .collect()
    }
}

/// `normalize`'s per-channel float32 mean and std.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the narrowing is numpy's float64 -> float32 cast of MAX's constants"
)]
fn normalization() -> [(f32, f32); 3] {
    std::array::from_fn(|c| (IMAGE_MEAN[c] as f32, IMAGE_STD[c] as f32))
}

#[cfg(test)]
mod tests;

/// A frame that decodes to another size than its track declares: the clip
/// is malformed, which no other replica or retry decodes differently, so it
/// is the client's decode error rather than a layout the server got wrong.
fn frame_size_mismatch(decoded: (usize, usize), declared: (usize, usize)) -> PreprocessError {
    PreprocessError::Decode(format!(
        "a frame decodes to {}x{} but the track declares {}x{}",
        decoded.0, decoded.1, declared.0, declared.1,
    ))
}

#[cfg(test)]
mod frame_size_tests {
    use super::*;

    #[test]
    fn a_frame_unlike_its_track_is_a_decode_error() {
        let error = frame_size_mismatch((640, 368), (640, 360));
        assert!(matches!(error, PreprocessError::Decode(_)), "{error:?}");
        assert!(error.to_string().contains("640x368"), "{error}");
    }
}
