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
    layout::{MAX_IMAGE_PIXELS, lfm2_vl_tile_markers},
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
    if let ResizeStrategy::Lfm2VlTiles {
        min_image_tokens,
        max_image_tokens,
        min_tiles,
        max_tiles,
        tile_size,
        tile_marker_base,
        tile_marker_stride,
        ..
    } = config.strategy
    {
        check_lfm2_vl_tiles(
            config.patch_size * config.merge_size,
            (min_image_tokens, max_image_tokens),
            (min_tiles, max_tiles),
            tile_size,
            (tile_marker_base, tile_marker_stride),
        )?;
        if video {
            return Err("lfm2_vl_tiles lays out images only".into());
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

/// The most tile rows or columns an LFM2-VL config may allow.
const MAX_LFM2_VL_TILES: u32 = 64;

/// Refuses LFM2-VL tile parameters no export writes: a token range out of
/// order, a tile count range out of order or that allows a 1x1 split, a tile
/// that is no whole number of merged tokens, a marker table too narrow for
/// the widest grid or past `i32`, more than [`MAX_LFM2_VL_TILES`] tile rows,
/// or a span whose token count overflows `u32`.
fn check_lfm2_vl_tiles(
    factor: u32,
    (min_image_tokens, max_image_tokens): (u32, u32),
    (min_tiles, max_tiles): (u32, u32),
    tile_size: u32,
    (tile_marker_base, tile_marker_stride): (i32, u32),
) -> Result<(), String> {
    if max_image_tokens == 0 || min_image_tokens > max_image_tokens {
        return Err(format!(
            "image token range {min_image_tokens}..={max_image_tokens} is empty"
        ));
    }
    if min_tiles == 0 || min_tiles > max_tiles {
        return Err(format!("tile range {min_tiles}..={max_tiles} is empty"));
    }
    // The reference counts a 1x1 split's placeholders from the thumbnail's
    // size but fills them with a whole tile, so no layout matches it.
    if min_tiles == 1 && max_tiles > 1 {
        return Err(format!(
            "tile range {min_tiles}..={max_tiles} allows a 1x1 split"
        ));
    }
    if tile_size == 0 || factor == 0 || !tile_size.is_multiple_of(factor) {
        return Err(format!(
            "tile_size {tile_size} is not a positive multiple of {factor}"
        ));
    }
    // Every request enumerates the `max_tiles` x `max_tiles` grids.
    if max_tiles > MAX_LFM2_VL_TILES {
        return Err(format!("max_tiles {max_tiles} is over {MAX_LFM2_VL_TILES}"));
    }
    // The layout counts a span's placeholders in u32.
    let side = tile_size / factor;
    let span = side
        .checked_mul(side)
        .and_then(|tile| tile.checked_mul(max_tiles))
        .and_then(|tiles| tiles.checked_add(max_image_tokens));
    if span.is_none() {
        return Err(format!(
            "{max_tiles} tiles of {tile_size} px and a thumbnail overflow a u32 token count"
        ));
    }
    // A grid of `max_tiles` tiles can be `max_tiles` columns wide or tall.
    if tile_marker_stride < max_tiles {
        return Err(format!(
            "tile_marker_stride {tile_marker_stride} is narrower than {max_tiles} columns"
        ));
    }
    let (_, last) = lfm2_vl_tile_markers(tile_marker_base, tile_marker_stride, max_tiles);
    if tile_marker_base < 0 || i32::try_from(last).is_err() {
        return Err(format!(
            "tile markers from {tile_marker_base} do not fit a non-negative i32"
        ));
    }
    Ok(())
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

    /// LFM2-VL's `vision_config.json`, as `LiquidAI/d1-3B` exports it.
    fn lfm2_vl() -> Value {
        let mut file = deepseek_v41();
        file["image"]["patch_size"] = json!(16);
        file["image"]["merge_size"] = json!(2);
        file["image"]["strategy"] = json!({
            "rule": "lfm2_vl_tiles",
            "min_image_tokens": 64,
            "max_image_tokens": 256,
            "split_pixels": 524_288,
            "min_tiles": 2,
            "max_tiles": 10,
            "tile_size": 512,
            "tile_marker_base": 124_908,
            "tile_marker_stride": 10,
            "thumbnail_marker": 125_008,
        });
        file["image"]["span"]["static"] = json!({
            "image_token_id": 124_907,
            "begin_marker": 125_009,
            "end_marker": 125_010,
        });
        file
    }

    #[test]
    fn lfm2_vl_tiles_refuse_a_config_no_layout_matches() {
        assert!(parse(&lfm2_vl()).is_ok());
        let refused = |field: &str, value: Value| {
            let mut file = lfm2_vl();
            file["image"]["strategy"][field] = value;
            parse(&file).is_err()
        };
        // A 1x1 split, an empty range, a tile off the merged grid, a marker
        // table narrower than a 1x10 grid, and one past i32.
        assert!(refused("min_tiles", json!(1)));
        assert!(refused("min_tiles", json!(11)));
        assert!(refused("max_image_tokens", json!(0)));
        assert!(refused("tile_size", json!(500)));
        assert!(refused("tile_marker_stride", json!(9)));
        assert!(refused("tile_marker_base", json!(2_147_483_600)));
        // More tile rows than a request may enumerate, and a tile whose
        // placeholder count overflows u32.
        let mut file = lfm2_vl();
        file["image"]["strategy"]["max_tiles"] = json!(65);
        file["image"]["strategy"]["tile_marker_stride"] = json!(65);
        assert!(parse(&file).is_err());
        assert!(refused("tile_size", json!(2_097_152)));
        // Never splitting needs no tile range beyond one.
        let mut file = lfm2_vl();
        file["image"]["strategy"]["min_tiles"] = json!(1);
        file["image"]["strategy"]["max_tiles"] = json!(1);
        assert!(parse(&file).is_ok());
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
