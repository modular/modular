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
};

use super::{MERGE_SIZE, PATCH_SIZE, SEGMENT_MAX_GRID_T, TEMPORAL_PATCH_SIZE};
use crate::{
    PreprocessError,
    graph::{admit_clip, rasl_flags},
};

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
    let (meta, timing) = admit_clip(profile, bytes)?;
    let probe = ClipProbe::from_tables(&meta, &timing)
        .map_err(|e| PreprocessError::Clip(ClipError::IrregularTiming(e)))?;
    let layout = clip_layout(&video, &probe, hint).map_err(PreprocessError::Clip)?;
    let rasl = rasl_flags(&meta, &timing, bytes)?;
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
