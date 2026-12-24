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
//! A media pipeline for tests of what consumes prepared media. Every image
//! and frame it prepares is the same fixed item; it reads pixels only to
//! refuse what the production decoder refuses, when asked to.

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use multimodal::{Profile, minimax_m3::LayoutHint};
use vision_preprocess::{M3ClipPlan, PreprocessError, plan_m3_clip, prepare_graph_image};

use super::{
    ClipItemPreprocessor, ImageItemPreprocessor, PreparedClipItem, PreparedImageItem,
    SegmentedClipPreprocessor, VideoItemPreprocessor, VideoPipeline,
};
use crate::{request::EmbeddingSource, vision_plan::VisionInputs};

/// Encoder inputs of `rows` rows and no tensors.
#[must_use]
pub fn bare_rows(rows: usize) -> VisionInputs {
    VisionInputs {
        tensors: BTreeMap::new(),
        rows,
    }
}

/// The video pipeline a [`FixedPreprocessor`] serves.
#[derive(Clone, Copy)]
pub enum FixedVideo {
    /// No video.
    None,
    /// One item of `grid_t` runs per clip.
    Clip { grid_t: u32 },
    /// One item per segment of the clip's plan under the profile.
    Segments(&'static Profile),
}

/// Prepares every image as `tokens` soft tokens on `merged_grid`,
/// with `inputs(tokens)` as its encoder inputs. With `decode` set, images
/// go through the production decoder under that profile: what it refuses is
/// refused, and what it decodes carries its decode time.
#[derive(Clone, Copy)]
pub struct FixedPreprocessor {
    pub tokens: usize,
    pub merged_grid: (u32, u32),
    pub inputs: fn(usize) -> VisionInputs,
    pub video: FixedVideo,
    pub decode: Option<&'static Profile>,
}

impl FixedPreprocessor {
    /// Images of `tokens` soft tokens on `merged_grid`, with bare inputs
    /// and no video.
    #[must_use]
    pub fn new(tokens: usize, merged_grid: (u32, u32)) -> Self {
        Self {
            tokens,
            merged_grid,
            inputs: bare_rows,
            video: FixedVideo::None,
            decode: None,
        }
    }

    fn item(&self) -> PreparedImageItem {
        PreparedImageItem {
            source: EmbeddingSource::Inputs(Arc::new((self.inputs)(self.tokens))),
            num_soft_tokens: self.tokens,
            merged_grid: self.merged_grid,
            positions: None,
            decode_time: Duration::ZERO,
        }
    }
}

impl ImageItemPreprocessor for FixedPreprocessor {
    fn prepare_image(
        &self,
        bytes: &[u8],
        hint: LayoutHint,
    ) -> Result<PreparedImageItem, PreprocessError> {
        let mut item = self.item();
        if let Some(profile) = self.decode {
            item.decode_time =
                prepare_graph_image(profile, bytes, hint.max_long_side_pixel())?.decode_time;
        }
        Ok(item)
    }
}

impl VideoItemPreprocessor for FixedPreprocessor {
    fn pipeline(&self) -> VideoPipeline<'_> {
        match self.video {
            FixedVideo::None => VideoPipeline::None,
            FixedVideo::Clip { .. } => VideoPipeline::PerClip(self),
            FixedVideo::Segments(_) => VideoPipeline::PerSegmentedClip(self),
        }
    }
}

impl ClipItemPreprocessor for FixedPreprocessor {
    fn prepare_clip(&self, _: &[u8]) -> Result<PreparedClipItem, PreprocessError> {
        let FixedVideo::Clip { grid_t } = self.video else {
            return Err(PreprocessError::UnsupportedFormat);
        };
        let tokens = self.tokens * grid_t as usize;
        Ok(PreparedClipItem {
            source: EmbeddingSource::Inputs(Arc::new((self.inputs)(tokens))),
            grid_t,
            merged_grid: self.merged_grid,
            num_soft_tokens: tokens,
            positions: None,
        })
    }
}

impl SegmentedClipPreprocessor for FixedPreprocessor {
    fn plan_clip(&self, bytes: &[u8], hint: &LayoutHint) -> Result<M3ClipPlan, PreprocessError> {
        let FixedVideo::Segments(profile) = self.video else {
            return Err(PreprocessError::UnsupportedFormat);
        };
        plan_m3_clip(profile, bytes, hint)
    }

    fn prepare_segments(
        &self,
        _: &[u8],
        plan: &M3ClipPlan,
    ) -> Result<Vec<(EmbeddingSource, usize)>, PreprocessError> {
        Ok((plan.layout.segments())
            .map(|segment| {
                let rows = segment.rows as usize;
                (EmbeddingSource::Inputs(Arc::new((self.inputs)(rows))), rows)
            })
            .collect())
    }
}
