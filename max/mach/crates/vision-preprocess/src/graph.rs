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
//! The host's half of an artifact's `vision_preprocess` and
//! `vision_preprocess_video` graphs: the checks, sizing, clip layout and
//! decode every family shares. The graphs do the rest, so nothing here is
//! per family; a clip's layout follows its profile's [`VideoLayoutMode`].

use std::time::Duration;

use image::RgbaImage;
use multimodal::{
    Layout, Mp4Metadata, Profile, VideoLayoutMode, VisionConfig, glm5_next,
    minimax_m3::video::ClipError,
    mp4_timing::{TrackTiming, parse_track_timing},
};

use crate::{
    M3ClipPlan, MAX_IMAGE_PIXELS, PreprocessError, decode::decode_rgba, h264_colour::frame_colour,
    video::H264Demux, yuv_rgb::YuvToRgb,
};

/// One image, decoded and laid out for a `vision_preprocess` graph.
pub struct GraphImage {
    /// The pixels, as the graph takes them.
    pub rgba: RgbaImage,
    /// The patch grid and token count the image lays out at.
    pub layout: Layout,
    /// The resized `[height, width]` the graph takes beside the pixels. Under
    /// the LFM2-VL rule it is the single run's or thumbnail's size, then the
    /// tile grid's `[rows, cols]`, `[0, 0]` for an image that is not split.
    pub size: Vec<i64>,
    /// The time the codec alone took.
    pub decode_time: Duration,
}

/// Lays out and decodes one encoded image under `profile`'s image config at
/// `max_long_side` (the profile's default when `None`).
///
/// # Errors
///
/// - [`PreprocessError::TooLarge`] for a payload over the profile's image
///   byte cap or a header declaring more than [`MAX_IMAGE_PIXELS`] pixels,
///   before any decode.
/// - [`PreprocessError::UnsupportedFormat`] for a recognized format outside
///   the allow-list, [`PreprocessError::Decode`] for bytes that do not decode.
/// - [`PreprocessError::Layout`] for a size the layout refuses, or a decode
///   whose size disagrees with its header.
pub fn prepare_graph_image(
    profile: &Profile,
    bytes: &[u8],
    max_long_side: Option<i64>,
) -> Result<GraphImage, PreprocessError> {
    let byte_cap = profile.max_image_bytes();
    if byte_cap != 0 && bytes.len() as u64 > byte_cap {
        return Err(PreprocessError::TooLarge(format!(
            "image payload is {} bytes, over the {byte_cap}-byte cap",
            bytes.len(),
        )));
    }
    let (width, height) = multimodal::image_dimensions(bytes).map_err(|e| match e {
        multimodal::DecodeError::Unsupported => PreprocessError::UnsupportedFormat,
        other => PreprocessError::Decode(other.to_string()),
    })?;
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(PreprocessError::TooLarge(format!(
            "{width}x{height} declares {pixels} pixels, over the {MAX_IMAGE_PIXELS}-pixel limit",
        )));
    }
    let tower = profile.vision();
    // Laid out before the decode so a refused size costs no pixel work.
    let layout = tower
        .layout(width, height, max_long_side)
        .map_err(|e| PreprocessError::Layout(e.to_string()))?;
    let (rgba, decode_time) = if let multimodal::ResizeStrategy::KimiK3Navit {
        in_patch_limit,
        patch_limit_on_one_side,
    } = tower.strategy
    {
        let content_size = multimodal::kimi_k3_content_size(
            width,
            height,
            tower.patch_size,
            in_patch_limit,
            patch_limit_on_one_side,
        );
        // The padded graph size can differ even when the content is unchanged.
        let no_resize = content_size == (width, height);
        crate::decode::decode_kimi_k3_rgba(bytes, no_resize)?
    } else {
        decode_rgba(bytes)?
    };
    if rgba.dimensions() != (width, height) {
        return Err(PreprocessError::Layout(format!(
            "image decodes to {}x{} but its header declares {width}x{height}",
            rgba.width(),
            rgba.height(),
        )));
    }
    let pixels = |grid: u32| i64::from(grid) * i64::from(tower.patch_size);
    let mut size = vec![pixels(layout.grid_h), pixels(layout.grid_w)];
    if matches!(
        tower.strategy,
        multimodal::ResizeStrategy::Lfm2VlTiles { .. }
    ) {
        let tiles = tower
            .tile_grid(width, height)
            .map_err(|e| PreprocessError::Layout(e.to_string()))?;
        let (rows, cols) = tiles.map_or((0, 0), |tiles| (tiles.rows, tiles.cols));
        size.extend([i64::from(rows), i64::from(cols)]);
    }
    Ok(GraphImage {
        rgba,
        layout,
        size,
        decode_time,
    })
}

/// One clip laid out for its graph runs: which frames to decode, the sizes
/// the graph resizes them to, and how they group into runs, one per encoder
/// attention segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphClip {
    /// The display-order frames to decode, in order; a repeat repeats one.
    pub frames: Vec<usize>,
    /// The `[height, width]` sizes each run resizes its frames to, in turn.
    pub sizes: Vec<[i64; 2]>,
    /// The most frames one run takes.
    pub run_frames: usize,
    /// The last run is padded to a multiple of this many frames, a temporal
    /// group, by repeating its last frame.
    pub group: usize,
    /// The container's declared frame size, `(width, height)`.
    pub size: (u32, u32),
    /// The container's declared frame count, which the decode checks.
    pub total_frames: usize,
}

/// A per-frame clip (gemma4): `num_frames` sampled frames (the profile's
/// default when 0), each its own run at its video config's layout, which
/// every frame shares. Returns the clip and that layout.
///
/// # Errors
///
/// A payload over the video byte cap, a container
/// that does not parse, a codec other than H.264, a frame over
/// [`MAX_IMAGE_PIXELS`], or a size the layout refuses.
pub fn plan_frame_clip(
    profile: &Profile,
    bytes: &[u8],
    num_frames: usize,
) -> Result<(GraphClip, Layout), PreprocessError> {
    let (video, meta) = h264_clip(profile, bytes, VideoLayoutMode::PerFrame)?;
    let layout = video
        .layout(meta.width, meta.height, None)
        .map_err(|e| PreprocessError::Layout(e.to_string()))?;
    let num_frames = if num_frames == 0 {
        multimodal::DEFAULT_NUM_FRAMES
    } else {
        num_frames
    };
    let total = meta.frame_count as usize;
    Ok((
        GraphClip {
            frames: multimodal::sample_frame_indices(total, num_frames),
            sizes: vec![patch_size(&video, &layout)],
            run_frames: 1,
            group: 1,
            size: (meta.width, meta.height),
            total_frames: total,
        },
        layout,
    ))
}

/// A whole-clip clip (Qwen3.5): its frames sampled at the profile's rate,
/// one run per temporal patch, all at the clip's layout. Returns the clip
/// and that layout, whose `grid_t` is the run count.
///
/// No decoded-pixel cap applies: a run holds two frames, and the clip
/// budget bounds what the runs return.
///
/// # Errors
///
/// As [`plan_frame_clip`].
pub fn plan_whole_clip(
    profile: &Profile,
    bytes: &[u8],
) -> Result<(GraphClip, Layout), PreprocessError> {
    let (video, meta) = h264_clip(profile, bytes, VideoLayoutMode::PerClip)?;
    let multimodal::ResizeStrategy::VideoSmartResize {
        temporal_patch_size,
        ..
    } = video.strategy
    else {
        return Err(PreprocessError::Config(
            "a whole-clip video config sizes by the clip budget".into(),
        ));
    };
    let total = meta.frame_count as usize;
    let frames = multimodal::qwen_sample_frame_indices(
        total,
        multimodal::qwen_sampled_frame_count(total, meta.effective_fps()),
    );
    #[allow(
        clippy::cast_possible_truncation,
        reason = "sampled frame counts are bounded by the profile's max_frames (768)"
    )]
    let layout = video
        .clip_layout(frames.len() as u32, meta.width, meta.height)
        .map_err(|e| PreprocessError::Layout(e.to_string()))?;
    if !layout.grid_h.is_multiple_of(video.merge_size)
        || !layout.grid_w.is_multiple_of(video.merge_size)
    {
        return Err(PreprocessError::Layout(format!(
            "clip patch grid {}x{} is not a multiple of merge_size {}",
            layout.grid_w, layout.grid_h, video.merge_size,
        )));
    }
    let temporal = temporal_patch_size as usize;
    Ok((
        GraphClip {
            frames,
            sizes: vec![patch_size(&video, &layout)],
            run_frames: temporal,
            group: temporal,
            size: (meta.width, meta.height),
            total_frames: total,
        },
        layout,
    ))
}

/// A clip laid out per temporal patch (GLM-5.3-Flash): its frames sampled at
/// the profile's rate, one run per temporal patch, each resized to the clip's
/// content size and padded to its canvas. Returns the clip and its layout,
/// whose `grid_t` is the run count.
///
/// The frames decode as MAX's sampled decode returns them: the display-order
/// frame each sampled index lands on, decoded in MAX's chunks. Like
/// MiniMax-M3's, an H.265 track decodes in a build with the `hevc` feature.
///
/// # Errors
///
/// - [`PreprocessError::TooLarge`] for a payload over the profile's video
///   byte cap, or a frame size over [`MAX_IMAGE_PIXELS`].
/// - [`PreprocessError::UnsupportedVideoCodec`] for a track that is not
///   H.264, or H.265 in a build with the `hevc` feature.
/// - [`PreprocessError::Clip`] for a container that cannot be read, a clip
///   whose timing is not regular, and every refusal of the layout.
pub fn plan_temporal_patch_clip(
    profile: &Profile,
    bytes: &[u8],
) -> Result<(GraphClip, glm5_next::video::ClipLayout), PreprocessError> {
    let video = profile
        .video()
        .filter(|video| video.video_layout_mode() == VideoLayoutMode::PerTemporalPatch)
        .ok_or_else(|| {
            PreprocessError::Config(format!(
                "the {} profile lays no video out per temporal patch",
                profile.name()
            ))
        })?;
    let multimodal::ResizeStrategy::Glm5NextSmartResize {
        temporal_patch_size,
        ..
    } = video.strategy
    else {
        return Err(PreprocessError::Config(
            "a per-temporal-patch video config sizes by GLM-5.3-Flash's smart resize".into(),
        ));
    };
    let (meta, timing) = admit_clip(profile, bytes)?;
    let probe = glm5_next::video::probe(&meta, &timing).map_err(PreprocessError::Clip)?;
    let layout = glm5_next::video::clip_layout(&video, &probe).map_err(PreprocessError::Clip)?;
    let rasl = rasl_flags(&meta, &timing, bytes)?;
    let frames = timing
        .frame_selection_in_chunks(
            &layout.frame_indices,
            rasl.as_deref(),
            glm5_next::video::decode_chunks(layout.frame_indices.len()),
        )
        .map_err(|e| PreprocessError::Clip(ClipError::IrregularTiming(e)))?;
    let side = |(height, width): (u32, u32)| [i64::from(height), i64::from(width)];
    let temporal = temporal_patch_size as usize;
    Ok((
        GraphClip {
            frames: frames.into_iter().map(|i| i as usize).collect(),
            sizes: vec![side(layout.content), side(layout.canvas)],
            run_frames: temporal,
            group: temporal,
            size: (meta.width, meta.height),
            total_frames: probe.total_frames as usize,
        },
        layout,
    ))
}

/// Checks a clip that lays out from its timing tables (GLM-5.3-Flash,
/// MiniMax-M3) against `profile`'s byte cap, H.264 or (with `hevc`) H.265,
/// and [`MAX_IMAGE_PIXELS`], then reads its timing tables.
pub(crate) fn admit_clip<'a>(
    profile: &Profile,
    bytes: &'a [u8],
) -> Result<(Mp4Metadata, TrackTiming<'a>), PreprocessError> {
    check_video_bytes(profile, bytes)?;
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
    check_frame_pixels(&meta)?;
    let timing =
        parse_track_timing(bytes).map_err(|e| PreprocessError::Clip(ClipError::Container(e)))?;
    Ok((meta, timing))
}

/// The RASL flags a clip's frame selection skips. Only an HEVC track with
/// open GOPs has them, and reading them rereads the container.
pub(crate) fn rasl_flags(
    meta: &Mp4Metadata,
    timing: &TrackTiming<'_>,
    bytes: &[u8],
) -> Result<Option<Vec<bool>>, PreprocessError> {
    let open_gops = || timing.presentation().is_ok_and(|p| p.has_open_gops());
    if meta.is_hevc() && open_gops() {
        crate::hevc_nal::rasl_flags(bytes).map(Some)
    } else {
        Ok(None)
    }
}

/// Checks a clip against `profile`'s video config of `mode` and the H.264
/// track the gemma4 and Qwen3.5 paths decode, before any decode.
fn h264_clip(
    profile: &Profile,
    bytes: &[u8],
    mode: VideoLayoutMode,
) -> Result<(VisionConfig, Mp4Metadata), PreprocessError> {
    let video = profile
        .video()
        .filter(|video| video.video_layout_mode() == mode)
        .ok_or_else(|| {
            PreprocessError::Config(format!(
                "the {} profile lays no video out {mode:?}",
                profile.name()
            ))
        })?;
    check_video_bytes(profile, bytes)?;
    let meta = multimodal::parse_mp4_metadata(bytes)
        .map_err(|e| PreprocessError::Decode(e.to_string()))?;
    if !meta.is_h264() {
        return Err(PreprocessError::UnsupportedVideoCodec(format!(
            "video codec {:?} is not H.264",
            core::str::from_utf8(&meta.codec).unwrap_or("????"),
        )));
    }
    check_frame_pixels(&meta)?;
    Ok((video, meta))
}

/// Refuses a payload over `profile`'s video byte cap, before any parse.
fn check_video_bytes(profile: &Profile, bytes: &[u8]) -> Result<(), PreprocessError> {
    let byte_cap = profile.max_video_bytes();
    if byte_cap != 0 && bytes.len() as u64 > byte_cap {
        return Err(PreprocessError::TooLarge(format!(
            "video payload is {} bytes, over the {byte_cap}-byte cap",
            bytes.len(),
        )));
    }
    Ok(())
}

/// Refuses a track whose declared frame size is over [`MAX_IMAGE_PIXELS`].
fn check_frame_pixels(meta: &Mp4Metadata) -> Result<(), PreprocessError> {
    let pixels = u64::from(meta.width) * u64::from(meta.height);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(PreprocessError::TooLarge(format!(
            "{}x{} frames declare {pixels} pixels, over the {MAX_IMAGE_PIXELS}-pixel limit",
            meta.width, meta.height,
        )));
    }
    Ok(())
}

fn patch_size(video: &VisionConfig, layout: &Layout) -> [i64; 2] {
    let side = |grid: u32| i64::from(grid) * i64::from(video.patch_size);
    [side(layout.grid_h), side(layout.grid_w)]
}

impl GraphClip {
    /// A segmented clip (MiniMax-M3), from its layout: one run per encoder
    /// attention segment, each resized to the long-side target and then to
    /// the area budget.
    #[must_use]
    pub fn for_segments(plan: &M3ClipPlan) -> Self {
        let layout = &plan.layout;
        let (target_h, target_w) = layout.frame.target;
        let (resized_h, resized_w) = layout.frame.resized;
        let temporal = layout.temporal_patch_size as usize;
        Self {
            frames: plan.source_frames.iter().map(|&i| i as usize).collect(),
            sizes: vec![
                [i64::from(target_h), i64::from(target_w)],
                [i64::from(resized_h), i64::from(resized_w)],
            ],
            run_frames: temporal * layout.groups_per_segment as usize,
            group: temporal,
            size: (plan.probe.width, plan.probe.height),
            total_frames: plan.probe.total_frames as usize,
        }
    }

    /// Decodes the clip's frames in order and hands `run` each run's frames
    /// as they fill, `uint8 [frames, height, width, 4]` RGBA with an opaque
    /// alpha, beside the frame count. Frames convert to RGB as `PyAV`'s
    /// `to_ndarray(format="rgb24")` does, with the colour matrix and range
    /// libavcodec would tag them with, so they are MAX serve's pixels. Only
    /// one run's frames are held at once.
    ///
    /// # Errors
    ///
    /// [`PreprocessError::Decode`] for a container or bitstream that does
    /// not decode, or that holds fewer frames than its sample table
    /// declares; [`PreprocessError::Layout`] for a frame that decodes to
    /// another size than the container declares; and whatever `run` returns.
    pub fn decode_runs(
        &self,
        bytes: &[u8],
        mut run: impl FnMut(&[u8], usize) -> Result<(), PreprocessError>,
    ) -> Result<(), PreprocessError> {
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let frame_bytes = width * height * 4;
        let mut pixels = Vec::with_capacity(self.run_frames * frame_bytes);
        let mut decoded = 0;
        let mut push = |pixels: &mut Vec<u8>| -> Result<(), PreprocessError> {
            decoded += 1;
            if pixels.len() == self.run_frames * frame_bytes {
                run(pixels, self.run_frames)?;
                pixels.clear();
            }
            Ok(())
        };
        let mismatch = |w: usize, h: usize| {
            PreprocessError::Layout(format!(
                "a frame decodes to {w}x{h} but the track declares {width}x{height}"
            ))
        };
        #[cfg(feature = "hevc")]
        let hevc = multimodal::parse_mp4_metadata(bytes).is_ok_and(|meta| meta.is_hevc());
        #[cfg(not(feature = "hevc"))]
        let hevc = false;
        if hevc {
            #[cfg(feature = "hevc")]
            crate::hevc::HevcDemux::open(bytes)?.decode_sampled(
                self.total_frames,
                &self.frames,
                |rgb| {
                    if (rgb.width, rgb.height) != (width, height) {
                        return Err(mismatch(rgb.width, rgb.height));
                    }
                    pixels.reserve(frame_bytes);
                    for pixel in rgb.pixels.as_chunks::<3>().0 {
                        pixels.extend_from_slice(pixel);
                        pixels.push(u8::MAX);
                    }
                    push(&mut pixels)
                },
            )?;
        } else {
            let demux = H264Demux::open(bytes)?;
            let sps = demux
                .sps()
                .first()
                .ok_or_else(|| PreprocessError::Decode("the avcC carries no SPS".to_owned()))?;
            let colour = frame_colour(sps, bytes).map_err(PreprocessError::Decode)?;
            let convert = YuvToRgb::new(colour.matrix, colour.full_range)?;
            let mut failure = None;
            demux.decode_sampled_parallel(self.total_frames, &self.frames, |yuv| {
                if failure.is_some() {
                    return;
                }
                let (w, h) = yuv.dimensions();
                if (w, h) != (width, height) {
                    failure = Some(mismatch(w, h));
                    return;
                }
                convert.append_rgba(
                    (yuv.y(), yuv.u(), yuv.v()),
                    yuv.strides(),
                    (w, h),
                    &mut pixels,
                );
                if let Err(e) = push(&mut pixels) {
                    failure = Some(e);
                }
            })?;
            if let Some(failure) = failure {
                return Err(failure);
            }
        }
        if decoded != self.frames.len() {
            return Err(PreprocessError::Decode(format!(
                "decoded {decoded} of the {} sampled frames",
                self.frames.len()
            )));
        }
        if !pixels.is_empty() {
            let mut frames = pixels.len() / frame_bytes;
            while !frames.is_multiple_of(self.group) {
                pixels.extend_from_within(pixels.len() - frame_bytes..);
                frames += 1;
            }
            run(&pixels, frames)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod temporal_patch_tests;

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
    use multimodal::minimax_m3::LayoutHint;
    use openh264::formats::YUVSource;

    use super::*;
    use crate::plan_m3_clip;

    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(RgbImage::from_pixel(width, height, Rgb([9, 8, 7])))
            .write_to(&mut out, ImageFormat::Png)
            .unwrap();
        out.into_inner()
    }

    /// The size the graph takes is the layout's patch grid in pixels.
    #[test]
    fn sizes_each_image_as_its_profile_lays_it_out() {
        for (name, width, height, hint) in [
            ("gemma4", 1500, 1000, None),
            ("qwen3_5", 500, 300, None),
            ("minimax-m3", 150, 100, None),
            ("minimax-m3", 1500, 1000, Some(448)),
        ] {
            let profile = multimodal::profile(name).unwrap();
            let image = prepare_graph_image(profile, &png(width, height), hint).unwrap();
            let layout = profile.vision().layout(width, height, hint).unwrap();
            let patch = i64::from(profile.vision().patch_size);
            assert_eq!(image.layout, layout, "{name}");
            assert_eq!(
                image.size,
                [
                    i64::from(layout.grid_h) * patch,
                    i64::from(layout.grid_w) * patch
                ],
                "{name}"
            );
            assert_eq!(image.rgba.dimensions(), (width, height), "{name}");
        }
    }

    /// `LiquidAI/d1-3B`'s exported `vision_config.json`.
    fn d1_3b_profile() -> &'static Profile {
        multimodal::VisionConfigFile::parse(
            br#"{
            "image": {
                "patch_size": 16, "merge_size": 2,
                "strategy": {"rule": "lfm2_vl_tiles", "min_image_tokens": 64,
                             "max_image_tokens": 256, "split_pixels": 524288,
                             "min_tiles": 2, "max_tiles": 10, "tile_size": 512,
                             "tile_marker_base": 124908, "tile_marker_stride": 10,
                             "thumbnail_marker": 125008},
                "span": {"static": {"image_token_id": 124907,
                                    "begin_marker": 125009, "end_marker": 125010}},
                "template_markers": null, "video_layout": {"mode": "per_frame"}
            },
            "video": null, "max_image_bytes": 0, "max_video_bytes": 0,
            "prompt": {"video_unit_separator": "", "video_label_suffix": "",
                       "video_clip_open": "", "video_clip_close": "",
                       "text_part_separator": "\n\n"}
        }"#,
        )
        .unwrap()
        .profile
    }

    /// The LFM2-VL graph reads `[thumb_h, thumb_w, rows, cols]` in that
    /// order, with `[.., 0, 0]` for an image that is not split. The values are
    /// the reference processor's, as `generate_lfm2_vl_goldens.py` records.
    #[test]
    fn sizes_an_lfm2_vl_image_as_its_thumbnail_and_tile_grid() {
        let profile = d1_3b_profile();
        for (width, height, size) in [(640, 480, [416, 576, 0, 0]), (1280, 720, [384, 672, 1, 2])] {
            let image = prepare_graph_image(profile, &png(width, height), None).unwrap();
            assert_eq!(image.size, size, "{width}x{height}");
        }
    }

    fn kimi_k3_profile(in_patch_limit: u32, patch_limit_on_one_side: u32) -> &'static Profile {
        let mut config: serde_json::Value = serde_json::from_slice(
            br#"{
            "image": {
                "patch_size": 14, "merge_size": 2,
                "strategy": {"rule": "kimi_k3_navit", "in_patch_limit": 65536,
                             "patch_limit_on_one_side": 512},
                "span": {"static": {"image_token_id": 163605,
                                    "begin_marker": null, "end_marker": null}},
                "template_markers": null, "video_layout": {"mode": "per_frame"}
            },
            "video": null, "max_image_bytes": 0, "max_video_bytes": 0,
            "prompt": {"video_unit_separator": "", "video_label_suffix": "",
                       "video_clip_open": "", "video_clip_close": "",
                       "text_part_separator": ""}
        }"#,
        )
        .unwrap();
        config["image"]["strategy"]["in_patch_limit"] = in_patch_limit.into();
        config["image"]["strategy"]["patch_limit_on_one_side"] = patch_limit_on_one_side.into();
        multimodal::VisionConfigFile::parse(&serde_json::to_vec(&config).unwrap())
            .unwrap()
            .profile
    }

    #[test]
    fn source_mode_rejection_is_specific_to_k3_artifacts() {
        let profile = kimi_k3_profile(65536, 512);
        let bytes = include_bytes!("../testdata/minimax_m3/palette_trns_112x112.png");
        assert!(matches!(
            prepare_graph_image(profile, bytes, None),
            Err(PreprocessError::UnsupportedFormat)
        ));
        assert!(prepare_graph_image(multimodal::profile("qwen3_5").unwrap(), bytes, None).is_ok());
        let bytes = include_bytes!("../testdata/minimax_m3/rgba_sweep_112x140.png");
        let image = prepare_graph_image(profile, bytes, None).unwrap();
        assert_eq!(image.rgba.dimensions(), (112, 140));
        assert!(image.rgba.pixels().any(|pixel| pixel.0[3] != u8::MAX));
    }

    #[test]
    fn kimi_k3_palette_preserves_colors_and_alpha_before_padding() {
        let profile = kimi_k3_profile(32, 10);
        for (bytes, transparent) in [
            (
                include_bytes!("../testdata/kimi_k3/palette_alpha.png").as_slice(),
                true,
            ),
            (
                include_bytes!("../testdata/kimi_k3/palette_opaque.png").as_slice(),
                false,
            ),
            (
                include_bytes!("../testdata/kimi_k3/palette_opaque_trns.png").as_slice(),
                false,
            ),
        ] {
            let image = prepare_graph_image(profile, bytes, None).unwrap();
            assert_eq!(image.rgba.dimensions(), (57, 113));
            assert_eq!(image.size, [140, 84]);
            for (x, y, pixel) in image.rgba.enumerate_pixels() {
                let index = u8::try_from((x + 17 * y) % 256).unwrap();
                assert_eq!(
                    pixel.0,
                    [
                        index,
                        255 - index,
                        index.wrapping_mul(7),
                        if transparent { index } else { 255 }
                    ]
                );
            }
        }
    }

    #[test]
    fn kimi_k3_palette_rejects_resize_and_non_eight_bit_sources() {
        let bytes = include_bytes!("../testdata/kimi_k3/palette_alpha.png");
        for profile in [kimi_k3_profile(31, 10), kimi_k3_profile(65536, 8)] {
            assert!(matches!(
                prepare_graph_image(profile, bytes, None),
                Err(PreprocessError::UnsupportedFormat)
            ));
        }
        let profile = kimi_k3_profile(65536, 512);
        assert!(matches!(
            prepare_graph_image(
                profile,
                include_bytes!("../testdata/kimi_k3/palette_4bit.png"),
                None
            ),
            Err(PreprocessError::UnsupportedFormat)
        ));
        for bytes in [
            include_bytes!("../testdata/minimax_m3/rgb_trns_112x112.png").as_slice(),
            include_bytes!("../testdata/minimax_m3/la_112x112.png").as_slice(),
        ] {
            assert!(matches!(
                prepare_graph_image(profile, bytes, None),
                Err(PreprocessError::UnsupportedFormat)
            ));
        }
    }

    const CLIP: &[u8] = include_bytes!("../testdata/tiny_16f_8fps_64x64_nobframes.mp4");

    /// Each frame as MAX's `PyAV` decode converts it, with an opaque alpha.
    fn rgba_frames(indices: &[usize]) -> Vec<Vec<u8>> {
        let demux = H264Demux::open(CLIP).unwrap();
        let colour = frame_colour(&demux.sps()[0], CLIP).unwrap();
        let convert = YuvToRgb::new(colour.matrix, colour.full_range).unwrap();
        let mut frames = Vec::new();
        demux
            .decode_sampled(16, indices, |yuv| {
                let rgb = convert.convert((yuv.y(), yuv.u(), yuv.v()), yuv.strides(), (64, 64));
                frames.push(
                    rgb.as_chunks::<3>()
                        .0
                        .iter()
                        .flat_map(|p| [p[0], p[1], p[2], u8::MAX])
                        .collect(),
                );
            })
            .unwrap();
        frames
    }

    /// Runs fill in order, a run holds at most `run_frames`, and the last is
    /// padded to whole groups with its last frame.
    #[test]
    fn runs_take_the_clips_frames_in_groups_padding_the_last() {
        for (frames, run_frames, group, want) in [
            (vec![0, 1, 2], 2, 2, vec![vec![0, 1], vec![2, 2]]),
            (vec![0, 3, 3, 9, 15], 8, 2, vec![vec![0, 3, 3, 9, 15, 15]]),
            (vec![1, 2, 3], 1, 1, vec![vec![1], vec![2], vec![3]]),
        ] {
            let clip = GraphClip {
                frames,
                sizes: vec![[64, 64]],
                run_frames,
                group,
                size: (64, 64),
                total_frames: 16,
            };
            let mut runs = Vec::new();
            clip.decode_runs(CLIP, |pixels, count| {
                assert_eq!(pixels.len(), count * 64 * 64 * 4);
                runs.push(pixels.to_vec());
                Ok(())
            })
            .unwrap();
            let expected: Vec<Vec<u8>> = want.iter().map(|run| rgba_frames(run).concat()).collect();
            assert_eq!(runs, expected, "{want:?}");
        }
    }

    #[test]
    fn a_run_that_fails_fails_the_clip() {
        let (clip, layout) =
            plan_frame_clip(multimodal::profile("gemma4").unwrap(), CLIP, 4).unwrap();
        assert_eq!(clip.frames, [0, 5, 10, 15]);
        assert_eq!(layout.token_count, 64);
        let mut runs = 0;
        let err = clip
            .decode_runs(CLIP, |_, _| {
                runs += 1;
                Err(PreprocessError::Resize("refused".into()))
            })
            .unwrap_err();
        assert!(matches!(err, PreprocessError::Resize(_)));
        assert_eq!(runs, 1);
    }

    /// The clip layouts: gemma4 samples and sizes each frame as an image of
    /// its video config, qwen runs one temporal patch at a time at the clip's
    /// layout, and M3 one segment at a time at its plan's two sizes.
    #[test]
    fn clips_lay_out_as_their_profiles_do() {
        let (clip, layout) =
            plan_whole_clip(multimodal::profile("qwen3_5").unwrap(), CLIP).unwrap();
        assert_eq!((clip.run_frames, clip.group), (2, 2));
        assert_eq!(clip.frames.len(), 4);
        assert_eq!(layout.grid_t, 2);
        assert_eq!(
            clip.sizes,
            [[i64::from(layout.grid_h) * 16, i64::from(layout.grid_w) * 16]]
        );

        let m3 = multimodal::profile("minimax-m3").unwrap();
        let hint = LayoutHint {
            max_long_side: None,
            fps: Some(5.0),
        };
        let plan = plan_m3_clip(m3, CLIP, &hint).unwrap();
        let clip = GraphClip::for_segments(&plan);
        assert_eq!((clip.run_frames, clip.group), (8, 2));
        // Five frames a second of a two-second clip, an odd count the last
        // run pads.
        assert_eq!(clip.frames.len(), 9);
        let (target, resized) = (plan.layout.frame.target, plan.layout.frame.resized);
        assert_eq!(
            clip.sizes,
            [
                [i64::from(target.0), i64::from(target.1)],
                [i64::from(resized.0), i64::from(resized.1)]
            ]
        );

        assert!(matches!(
            plan_whole_clip(multimodal::profile("gemma4").unwrap(), CLIP),
            Err(PreprocessError::Config(_))
        ));
    }

    #[test]
    fn refuses_before_decoding_what_the_profile_refuses() {
        let m3 = multimodal::profile("minimax-m3").unwrap();
        let cap = usize::try_from(m3.max_image_bytes()).unwrap();
        let mut too_big = png(4, 4);
        too_big.resize(cap + 1, 0);
        assert!(matches!(
            prepare_graph_image(m3, &too_big, None),
            Err(PreprocessError::TooLarge(message)) if message.contains("byte cap")
        ));
        assert!(matches!(
            prepare_graph_image(m3, b"not an image", None),
            Err(PreprocessError::Decode(_) | PreprocessError::UnsupportedFormat)
        ));
        let qwen = multimodal::profile("qwen3_5").unwrap();
        assert!(matches!(
            prepare_graph_image(qwen, &png(4000, 10), None),
            Err(PreprocessError::Layout(_))
        ));
    }

    /// A clip whose sample entry declares over-cap frame dimensions is
    /// refused as `TooLarge` from its header, and one over the profile's
    /// byte cap before its header is read.
    #[test]
    fn a_clip_over_the_pixel_or_byte_cap_is_refused_before_decoding() {
        let gemma4 = multimodal::profile("gemma4").unwrap();
        let entry = CLIP.windows(4).rposition(|tag| tag == b"avc1").unwrap();
        let mut bomb = CLIP.to_vec();
        bomb[entry + 28..entry + 32].copy_from_slice(&[0xFF; 4]);
        assert!(matches!(
            plan_frame_clip(gemma4, &bomb, 4),
            Err(PreprocessError::TooLarge(message)) if message.contains("65535x65535")
        ));
        let too_big = vec![0u8; usize::try_from(gemma4.max_video_bytes()).unwrap() + 1];
        assert!(matches!(
            plan_frame_clip(gemma4, &too_big, 4),
            Err(PreprocessError::TooLarge(message)) if message.contains("byte cap")
        ));
    }

    type Plan = fn(&[u8]) -> Result<(), PreprocessError>;

    /// Every clip planner, each on its own profile.
    const PLANNERS: [(&str, Plan); 4] = [
        ("gemma4", |b| {
            plan_frame_clip(multimodal::profile("gemma4").unwrap(), b, 4).map(drop)
        }),
        ("qwen3_5", |b| {
            plan_whole_clip(multimodal::profile("qwen3_5").unwrap(), b).map(drop)
        }),
        ("glm5_next", |b| {
            plan_temporal_patch_clip(multimodal::profile("glm5_next").unwrap(), b).map(drop)
        }),
        ("minimax-m3", |b| {
            plan_m3_clip(
                multimodal::profile("minimax-m3").unwrap(),
                b,
                &LayoutHint::NONE,
            )
            .map(drop)
        }),
    ];

    /// Every planner refuses a payload over its byte cap, a frame size over
    /// the pixel cap and a codec it does not decode, from the header.
    #[test]
    fn every_clip_planner_refuses_the_shared_header_checks() {
        let entry = CLIP.windows(4).rposition(|tag| tag == b"avc1").unwrap();
        let mut bomb = CLIP.to_vec();
        bomb[entry + 28..entry + 32].copy_from_slice(&[0xFF; 4]);
        let mut mp4v = CLIP.to_vec();
        mp4v[entry..entry + 4].copy_from_slice(b"mp4v");
        for (name, plan) in PLANNERS {
            // GLM-5.3-Flash's profile sets no byte cap.
            let cap = multimodal::profile(name).unwrap().max_video_bytes();
            if cap != 0 {
                let too_big = vec![0u8; usize::try_from(cap).unwrap() + 1];
                assert!(
                    matches!(plan(&too_big), Err(PreprocessError::TooLarge(m)) if m.contains("byte cap")),
                    "{name}"
                );
            }
            assert!(
                matches!(plan(&bomb), Err(PreprocessError::TooLarge(m)) if m.contains("65535x65535")),
                "{name}"
            );
            assert!(
                matches!(plan(&mp4v), Err(PreprocessError::UnsupportedVideoCodec(m)) if m.contains("\"mp4v\"")),
                "{name}"
            );
        }
    }

    /// The H.264-only planners refuse H.265 whatever the build; the others
    /// admit it only in a build with the `hevc` feature.
    #[test]
    fn hevc_is_admitted_only_where_the_planner_and_build_decode_it() {
        let hevc = include_bytes!("../testdata/tiny_16f_g4_8fps_64x64_hvc1_bt709full.mp4");
        for (name, plan) in PLANNERS {
            let refusal = match plan(hevc) {
                Err(PreprocessError::UnsupportedVideoCodec(message)) => Some(message),
                _ => None,
            };
            match name {
                "gemma4" | "qwen3_5" => {
                    assert!(refusal.unwrap().ends_with("is not H.264"), "{name}");
                }
                _ if cfg!(feature = "hevc") => assert_eq!(refusal, None, "{name}"),
                _ => assert!(refusal.unwrap().contains("`hevc` feature"), "{name}"),
            }
        }
    }

    /// On libx265's open GOPs a seek to a keyframe drops the RASL pictures
    /// presented before it, so some sampled frames take a later frame.
    #[cfg(feature = "hevc")]
    #[test]
    fn the_temporal_patch_planner_skips_rasl_pictures() {
        let clip = include_bytes!("../testdata/tiny_vfr_og_60f_k12_64x64_hvc1.mp4");
        let (plan, layout) =
            plan_temporal_patch_clip(multimodal::profile("glm5_next").unwrap(), clip).unwrap();
        let sampled: Vec<usize> = layout.frame_indices.iter().map(|&i| i as usize).collect();
        assert_ne!(plan.frames, sampled);
    }
}
