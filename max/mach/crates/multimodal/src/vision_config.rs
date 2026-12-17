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
//! A pipeline artifact's `vision_config.json`: the layout [`Profile`] and the
//! prompt text of the model it was exported from, as plain config that names
//! no model.
//!
//! `max export` writes it, the engine lays its media out by it, and the
//! router reads the engine's copy to build prompts and routing spans before
//! any pixels exist. The compiled-in registry ([`crate::profile`]) holds the
//! same [`Profile`] values for a bare vision MEF.

use serde::Deserialize;

use crate::{
    TemplateMarkers,
    layout::MAX_IMAGE_PIXELS,
    profile::{MediaCountCaps, Profile, ResizeStrategy, VideoLayoutMode, VisionConfig},
    span::{SpanSpec, SpanTokens},
};

/// The text a router writes around a clip's units and between a message's
/// text parts: the reference processor's own spelling, which no layout
/// implies.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptText {
    /// What joins consecutive video units.
    pub video_unit_separator: String,
    /// What sits between a unit's timestamp label and its marker.
    pub video_label_suffix: String,
    /// What opens a clip, before its first unit: the chat template's text
    /// ahead of the clip's placeholder.
    pub video_clip_open: String,
    /// What closes a clip, after its last unit.
    pub video_clip_close: String,
    /// Whether a unit's timestamp label follows its marker rather than
    /// preceding it (GLM-5.3-Flash writes `<|image|>` runs and then
    /// `{t:.1f} seconds`). Absent in a file means the label comes first.
    #[serde(default)]
    pub video_label_follows_marker: bool,
    /// What joins the text parts of a message that holds no media, where it
    /// differs from [`text_part_separator`](Self::text_part_separator): MAX's
    /// GLM-5.3-Flash tokenizer flattens such a message like the text path
    /// (`"\n"`) and only a message with media keeps its processor's join.
    /// Absent means the one separator applies to every message.
    #[serde(default)]
    pub text_only_part_separator: Option<String>,
    /// What joins two adjacent text parts of one message.
    pub text_part_separator: String,
}

/// A parsed `vision_config.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionConfigFile {
    /// The layout profile, leaked so it is `'static` like the registry's: a
    /// process parses each distinct file once.
    pub profile: &'static Profile,
    /// The prompt text.
    pub prompt: &'static PromptText,
    /// The token ids the chat template writes around a whole clip, for a
    /// model whose video frames take the image placeholder: the engine tells
    /// a frame's run from an image's by them. `None` for a model whose frames
    /// have a placeholder of their own.
    pub video_clip_markers: Option<TemplateMarkers>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    image: VisionConfig,
    #[serde(default)]
    video: Option<VisionConfig>,
    max_image_bytes: u64,
    max_video_bytes: u64,
    /// Absent from an export whose MAX tokenizer declares no count caps,
    /// which then keeps [`MediaCountCaps::DEFAULT`].
    #[serde(default)]
    max_images_per_request: Option<usize>,
    #[serde(default)]
    max_videos_per_request: Option<usize>,
    #[serde(default)]
    video_clip_markers: Option<TemplateMarkers>,
    prompt: PromptText,
}

impl VisionConfigFile {
    /// Parses `bytes`, the contents of a `vision_config.json`.
    ///
    /// # Errors
    /// A message naming what is malformed, missing or unknown, or a modality
    /// whose layout mode does not fit its resize rule.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let file: File =
            serde_json::from_slice(bytes).map_err(|e| format!("vision_config.json: {e}"))?;
        check(&file.image, false).map_err(|e| format!("vision_config.json image: {e}"))?;
        if let Some(video) = &file.video {
            check(video, true).map_err(|e| format!("vision_config.json video: {e}"))?;
        }
        if file.video_clip_markers.is_some() && file.video.is_none() {
            return Err("vision_config.json: video_clip_markers without a video layout".into());
        }
        let profile = Profile {
            name: "",
            vision: file.image,
            video: file.video,
            image_max_bytes: file.max_image_bytes,
            video_max_bytes: file.max_video_bytes,
            media_counts: media_count_caps(
                file.max_images_per_request,
                file.max_videos_per_request,
            )
            .map_err(|e| format!("vision_config.json: {e}"))?,
        };
        Ok(Self {
            profile: Box::leak(Box::new(profile)),
            prompt: Box::leak(Box::new(file.prompt)),
            video_clip_markers: file.video_clip_markers,
        })
    }
}

/// The count caps a file declares. Both declared: each kind its own cap, with
/// no further bound on the sum. None: [`MediaCountCaps::DEFAULT`]. One alone:
/// that kind takes its cap, the other keeps the default's, and the sum stays
/// at the default's unless the declared cap is larger, so declaring the
/// default value changes nothing.
fn media_count_caps(
    images: Option<usize>,
    videos: Option<usize>,
) -> Result<MediaCountCaps, String> {
    if images == Some(0) || videos == Some(0) {
        return Err("max_images_per_request and max_videos_per_request must be positive".into());
    }
    let default = MediaCountCaps::DEFAULT;
    Ok(match (images, videos) {
        (None, None) => default,
        (Some(images), Some(videos)) => MediaCountCaps::per_kind(images, videos),
        (Some(images), None) => MediaCountCaps {
            images,
            items: default.items.max(images),
            ..default
        },
        (None, Some(videos)) => MediaCountCaps {
            videos,
            items: default.items.max(videos),
            ..default
        },
    })
}

/// The rules the layout math assumes of a modality, which the compiled-in
/// registry holds by construction.
fn check(config: &VisionConfig, video: bool) -> Result<(), String> {
    if config.patch_size == 0 || config.merge_size == 0 {
        return Err("patch_size and merge_size must be positive".into());
    }
    if config.patch_size.checked_mul(config.merge_size).is_none() {
        return Err("patch_size * merge_size must fit u32".into());
    }
    if let ResizeStrategy::KimiK3Navit {
        in_patch_limit,
        patch_limit_on_one_side,
    } = config.strategy
    {
        if video {
            return Err("kimi_k3_navit supports still images only".into());
        }
        if in_patch_limit == 0
            || patch_limit_on_one_side == 0
            || patch_limit_on_one_side > u32::from(u16::MAX)
            || !patch_limit_on_one_side.is_multiple_of(config.merge_size)
            || patch_limit_on_one_side
                .checked_mul(config.patch_size)
                .is_none()
        {
            return Err(
                "kimi_k3_navit requires a positive budget and a bounded, merge-aligned patch side"
                    .into(),
            );
        }
        // The router writes K3's media delimiters around a dimension header
        // as prompt text, so the embedding span is the bare pad run.
        let bare_span = matches!(
            config.span,
            SpanTokens::Static(SpanSpec {
                begin_marker: None,
                end_marker: None,
                ..
            })
        );
        if !bare_span || config.template_markers.is_some() {
            return Err("kimi_k3_navit requires a static span with no markers".into());
        }
    }
    // A target grown past the decode cap, or a cap no merged cell fits, is no
    // real tower's; refusing them here keeps the span arithmetic in range.
    if let ResizeStrategy::DeepseekV41Letterbox {
        min_pixels,
        max_span_tokens,
    } = config.strategy
    {
        if min_pixels > MAX_IMAGE_PIXELS {
            return Err(format!(
                "min_pixels {min_pixels} is over the {MAX_IMAGE_PIXELS}-pixel image cap"
            ));
        }
        if max_span_tokens < 4 {
            return Err(format!(
                "max_span_tokens {max_span_tokens} cannot hold the 4-position span of one merged cell"
            ));
        }
    }
    let clip_budget = matches!(config.strategy, ResizeStrategy::VideoSmartResize { .. });
    let fits = match config.video_layout {
        VideoLayoutMode::PerFrame => !clip_budget,
        VideoLayoutMode::PerClip => video && clip_budget,
        VideoLayoutMode::PerTemporalPatch => {
            video && matches!(config.strategy, ResizeStrategy::Glm5NextSmartResize { .. })
        }
        VideoLayoutMode::PerSegmentedClip { .. } => {
            video && matches!(config.strategy, ResizeStrategy::SmartResize { .. })
        }
    };
    if fits {
        Ok(())
    } else {
        Err(format!(
            "a {:?} layout cannot use the {:?} resize rule",
            config.video_layout, config.strategy
        ))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    /// A DeepSeek-V4.1 `vision_config.json` with the checkpoint's values.
    fn deepseek_v41() -> Value {
        json!({
            "image": {
                "patch_size": 14,
                "merge_size": 3,
                "strategy": {
                    "rule": "deepseek_v41_letterbox",
                    "min_pixels": 295_936,
                    "max_span_tokens": 1024,
                },
                "span": {"static": {
                    "image_token_id": 129_264,
                    "begin_marker": null,
                    "end_marker": null,
                }},
                "template_markers": null,
                "video_layout": {"mode": "per_frame"},
            },
            "video": null,
            "max_image_bytes": 0,
            "max_video_bytes": 0,
            "prompt": {
                "video_unit_separator": "",
                "video_label_suffix": "",
                "video_clip_open": "",
                "video_clip_close": "",
                "text_part_separator": "\n\n",
            },
        })
    }

    #[test]
    fn kimi_k3_metadata_preserves_reference_budget_semantics() {
        let mut file = deepseek_v41();
        file["image"]["merge_size"] = json!(2);
        file["image"]["strategy"] = json!({
            "rule": "kimi_k3_navit",
            "in_patch_limit": 65_536,
            "patch_limit_on_one_side": 512,
        });
        let parsed = parse(&file).unwrap();
        let layout = parsed.profile.image_layout(7000, 2000, None).unwrap();
        assert_eq!(layout.token_count, 16_629);
        assert_eq!(parsed.profile.max_item_rows(), Some(65_536));
        file["image"]["strategy"]["in_patch_limit"] = json!(0);
        assert!(parse(&file).is_err());
        file["image"]["strategy"]["in_patch_limit"] = json!(65_536);
        file["image"]["strategy"]["patch_limit_on_one_side"] = json!(511);
        assert!(parse(&file).is_err());
        file["image"]["strategy"]["patch_limit_on_one_side"] = json!(512);
        assert!(parse(&file).is_ok());
        file["image"]["span"]["static"]["begin_marker"] = json!(163_602);
        assert!(parse(&file).is_err());
    }

    fn parse(file: &Value) -> Result<VisionConfigFile, String> {
        VisionConfigFile::parse(&serde_json::to_vec(file).expect("JSON"))
    }

    /// A file can grow an image past the decode cap, give a cap that no merged
    /// cell fits, or give sizes whose product passes `u32`; each is refused
    /// before any layout runs on it.
    #[test]
    fn a_deepseek_v41_rule_out_of_range_is_refused() {
        assert!(parse(&deepseek_v41()).is_ok());
        for (field, value, names) in [
            ("min_pixels", json!(u64::MAX), "min_pixels"),
            ("min_pixels", json!(MAX_IMAGE_PIXELS + 1), "min_pixels"),
            ("max_span_tokens", json!(3), "max_span_tokens"),
        ] {
            let mut file = deepseek_v41();
            file["image"]["strategy"][field] = value;
            let err = parse(&file).expect_err(field);
            assert!(err.contains(names), "{err}");
        }
        let mut file = deepseek_v41();
        file["image"]["patch_size"] = json!(u32::MAX);
        let err = parse(&file).expect_err("patch_size");
        assert!(err.contains("must fit u32"), "{err}");
    }
}
