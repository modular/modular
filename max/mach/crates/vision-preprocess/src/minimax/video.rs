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
//! MiniMax-M3 clip planning: one clip's container header to its layout
//! (sampled frames, resizes, groups, attention segments), as MAX's
//! `MiniMaxM3VideoProcessor` lays it out
//! (`max_private/minimax_m3/vision_processor.py`).
//!
//! The layout is `multimodal::minimax_m3::video`'s, from the container
//! header alone, so a refusal costs no decode. Each sampled index then names
//! the display-order frame MAX's timestamp walk takes for it
//! ([`M3ClipPlan::source_frames`]): the index itself on a regular clip, an
//! earlier or later frame on a variable-frame-rate one.
//!
//! Divergences from MAX, by design: a clip whose presentation timeline the
//! tables cannot rebuild is refused, and only H.264 and (with the `hevc`
//! feature) H.265 lay out.

use multimodal::{
    Profile, VideoLayoutMode, VisionConfig,
    minimax_m3::{
        LayoutHint,
        video::{ClipError, ClipLayout, ClipProbe, clip_layout},
    },
    mp4_timing::parse_track_timing,
};

use super::{MERGE_SIZE, PATCH_SIZE, SEGMENT_MAX_GRID_T, TEMPORAL_PATCH_SIZE};
use crate::{MAX_IMAGE_PIXELS, PreprocessError};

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
fn check_video_config(video: &VisionConfig) -> Result<(), PreprocessError> {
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

/// Lays a clip out from its container header under `profile`'s segmented
/// video config at `hint`, without decoding a frame.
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

#[cfg(test)]
mod tests;
