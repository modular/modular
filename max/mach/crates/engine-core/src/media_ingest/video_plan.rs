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
//! Shared header plans for local and disaggregated video encoding.

use multimodal::minimax_m3::LayoutHint;
use vision_preprocess::{FrameClipPlan, M3ClipPlan, PreprocessError};

use super::VideoPipeline;
use crate::{EmbeddingSource, request::MediaGrid};

/// One independently encoded and cached portion of a clip.
#[derive(Clone, Debug)]
pub struct VideoPart {
    /// Source frame index for gemma4, segment ordinal for M3.
    pub part_id: u32,
    /// The shared frame hash of the clip key and part id.
    pub key: i64,
    /// Embedding rows in this part.
    pub rows: u32,
    /// First placeholder run claimed by this part.
    pub first_run: u32,
    /// Number of placeholder runs claimed by this part.
    pub runs: u32,
    /// Geometry local ingest assigns to this part.
    pub grid: MediaGrid,
}

#[derive(Clone, Debug)]
enum FamilyPlan {
    M3(M3ClipPlan),
    Gemma4(FrameClipPlan),
}

/// Immutable sampling, labels and part identities, computed before decoding.
#[derive(Clone, Debug)]
pub struct VideoPlan {
    /// Source width in pixels.
    pub width: u32,
    /// Source height in pixels.
    pub height: u32,
    /// Placeholder runs in prompt order.
    pub runs: u32,
    /// Tokens per placeholder run.
    pub tokens: u32,
    /// Canonical labels, one per run.
    pub labels: Vec<String>,
    /// Parts in prompt order.
    pub parts: Vec<VideoPart>,
    family: FamilyPlan,
}

impl VideoPlan {
    pub(super) fn m3_layout(&self) -> &multimodal::minimax_m3::video::ClipLayout {
        let FamilyPlan::M3(plan) = &self.family else {
            unreachable!("segmented pipeline plan")
        };
        &plan.layout
    }

    /// Plans a supported clip using its bound engine pipeline.
    ///
    /// # Errors
    /// Rejects unsupported pipelines or invalid container metadata.
    pub fn new(
        pipeline: VideoPipeline<'_>,
        bytes: &[u8],
        clip_key: i64,
        hint: &LayoutHint,
    ) -> Result<Self, PreprocessError> {
        match pipeline {
            VideoPipeline::PerSegmentedClip(preprocessor) => {
                let plan = preprocessor.plan_clip(bytes, hint)?;
                let layout = &plan.layout;
                let parts = layout
                    .segments()
                    .map(|part| VideoPart {
                        part_id: part.index,
                        key: part.content_key(clip_key),
                        rows: part.rows,
                        first_run: part.first_run,
                        runs: part.runs,
                        grid: MediaGrid::VideoClip {
                            t: part.runs,
                            h: layout.frame.grid_h / vision_preprocess::minimax::MERGE_SIZE,
                            w: layout.frame.grid_w / vision_preprocess::minimax::MERGE_SIZE,
                        },
                    })
                    .collect();
                Ok(Self {
                    width: plan.probe.width,
                    height: plan.probe.height,
                    runs: layout.runs(),
                    tokens: layout.frame.tokens_per_run,
                    labels: layout.labels.clone(),
                    parts,
                    family: FamilyPlan::M3(plan),
                })
            }
            VideoPipeline::PerFrame(preprocessor) => {
                let plan = preprocessor.plan_frames(bytes)?;
                let tokens = u32::try_from(plan.tokens_per_run())
                    .map_err(|_| PreprocessError::TooLarge("frame rows overflow".into()))?;
                let parts = plan
                    .indices
                    .iter()
                    .enumerate()
                    .map(|(run, &index)| {
                        let part_id = u32::try_from(index).expect("MP4 sample count fits u32");
                        VideoPart {
                            part_id,
                            key: multimodal::frame_content_key(clip_key, part_id),
                            rows: tokens,
                            first_run: u32::try_from(run).expect("sample count fits u32"),
                            runs: 1,
                            grid: MediaGrid::VideoFrame,
                        }
                    })
                    .collect();
                Ok(Self {
                    width: plan.metadata.width,
                    height: plan.metadata.height,
                    runs: u32::try_from(plan.indices.len()).expect("sample count fits u32"),
                    tokens,
                    labels: multimodal::frame_timestamps(
                        &plan.indices,
                        plan.metadata.effective_fps(),
                    )
                    .into_iter()
                    .map(multimodal::format_timestamp)
                    .collect(),
                    parts,
                    family: FamilyPlan::Gemma4(plan),
                })
            }
            _ => Err(PreprocessError::UnsupportedFormat),
        }
    }

    /// Prepares every part without sampling or sizing the clip again.
    ///
    /// # Errors
    /// Rejects decode failures or a pipeline different from the planner's.
    pub fn prepare(
        &self,
        pipeline: VideoPipeline<'_>,
        bytes: &[u8],
    ) -> Result<Vec<EmbeddingSource>, PreprocessError> {
        match (&self.family, pipeline) {
            (FamilyPlan::M3(plan), VideoPipeline::PerSegmentedClip(preprocessor)) => {
                let prepared = preprocessor.prepare_segments(bytes, plan)?;
                if prepared.len() != self.parts.len()
                    || prepared
                        .iter()
                        .zip(&self.parts)
                        .any(|((_, rows), part)| *rows != part.rows as usize)
                {
                    return Err(PreprocessError::Internal(
                        "prepared segment rows differ from the plan".into(),
                    ));
                }
                Ok(prepared.into_iter().map(|(source, _)| source).collect())
            }
            (FamilyPlan::Gemma4(plan), VideoPipeline::PerFrame(preprocessor)) => {
                let prepared = preprocessor.prepare_planned_frames(bytes, plan)?;
                if prepared.len() != self.parts.len() {
                    return Err(PreprocessError::Internal(
                        "prepared frame count differs from the plan".into(),
                    ));
                }
                Ok(prepared.into_iter().map(|(_, item)| item.source).collect())
            }
            _ => Err(PreprocessError::Config(
                "video plan pipeline mismatch".into(),
            )),
        }
    }
}

/// Whether the profile uses the supported gemma4 frame contract.
#[must_use]
pub fn is_gemma4_video(profile: &multimodal::Profile) -> bool {
    profile.name() == "gemma4"
        && profile.video().is_some_and(|config| {
            matches!(
                config.video_layout_mode(),
                multimodal::VideoLayoutMode::PerFrame
            )
        })
}

/// Validates wire parts against the engine's own video geometry.
#[must_use]
pub fn pulled_parts(
    item: &super::MediaInput,
    profile: &multimodal::Profile,
) -> Option<Vec<VideoPart>> {
    use multimodal::{VideoLayoutMode, minimax_m3::MediaKind};
    let (width, height) = item.dimensions?;
    if width == 0 || height == 0 || item.frame_count == 0 {
        return None;
    }
    item.layout_hint.validate(MediaKind::Video).ok()?;
    if !multimodal::minimax_m3::takes_layout_hints(profile) && item.layout_hint != LayoutHint::NONE
    {
        return None;
    }
    let config = profile.video()?;
    let (tokens, groups, grid) = match config.video_layout_mode() {
        VideoLayoutMode::PerSegmentedClip {
            groups_per_segment, ..
        } => {
            let frame = multimodal::minimax_m3::video::frame_layout(
                &config,
                width,
                height,
                item.layout_hint.long_side(MediaKind::Video),
            )
            .ok()?;
            (
                frame.tokens_per_run,
                groups_per_segment,
                Some((
                    frame.grid_h / config.merge_size,
                    frame.grid_w / config.merge_size,
                )),
            )
        }
        VideoLayoutMode::PerFrame if is_gemma4_video(profile) => {
            if item.frame_count as usize > multimodal::DEFAULT_NUM_FRAMES {
                return None;
            }
            (
                config.layout(width, height, None).ok()?.token_count,
                1,
                None,
            )
        }
        _ => return None,
    };
    if tokens == 0
        || tokens != item.declared_token_count
        || groups == 0
        || item.encoder_parts.len() != item.frame_count.div_ceil(groups) as usize
    {
        return None;
    }
    let mut previous = None;
    item.encoder_parts
        .iter()
        .enumerate()
        .map(|(index, part)| {
            let index = u32::try_from(index).ok()?;
            if (grid.is_some() && part.part_id != index)
                || (grid.is_none() && previous.is_some_and(|prev| part.part_id <= prev))
                || part.content_key != multimodal::frame_content_key(item.content_key, part.part_id)
            {
                return None;
            }
            previous = Some(part.part_id);
            let first_run = index.checked_mul(groups)?;
            let runs = groups.min(item.frame_count.checked_sub(first_run)?);
            let rows = runs.checked_mul(tokens)?;
            if part.rows != rows || profile.max_item_rows().is_some_and(|max| rows > max) {
                return None;
            }
            Some(VideoPart {
                part_id: part.part_id,
                key: part.content_key,
                rows,
                first_run,
                runs,
                grid: grid.map_or(MediaGrid::VideoFrame, |(h, w)| MediaGrid::VideoClip {
                    t: runs,
                    h,
                    w,
                }),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma4_frame_contract_excludes_other_video_layouts() {
        assert!(is_gemma4_video(multimodal::profile("gemma4").unwrap()));
        for name in ["minimax-m3", "qwen3_5", "muse"] {
            assert!(
                !is_gemma4_video(multimodal::profile(name).unwrap()),
                "{name}"
            );
        }
    }
}
