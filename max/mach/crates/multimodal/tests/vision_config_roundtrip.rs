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
//! Each family's `vision_config.json`, as MAX's export snapshots it, against
//! the compiled-in profile a bare vision MEF serves by: the same layouts,
//! token counts and routing tokens, so an artifact and a bare MEF lay a
//! model's media out alike.

use std::path::Path;

use multimodal::{
    LayoutError, MediaCountCaps, Profile, SpanSpec, SpanTokens, VideoLayoutMode, VisionConfig,
    VisionConfigFile, profile, routing_span,
};
use serde_json::Value;

/// The family's entry of a snapshot MAX's export tests write, as the bytes
/// the artifact's `vision_config.json` holds.
fn exported(snapshot: &str, family: &str) -> VisionConfigFile {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../..")
        .join(snapshot);
    let all: Value =
        serde_json::from_slice(&std::fs::read(&path).expect("the snapshot")).expect("JSON");
    let bytes = serde_json::to_vec(&all[family]).expect("JSON");
    VisionConfigFile::parse(&bytes).expect("the exported config parses")
}

/// Every family: its registry name, and where its export is snapshotted.
const FAMILIES: [(&str, &str, &str); 6] = [
    (
        "qwen3_5",
        "max/tests/tests/pipelines/testdata/vision_metadata.json",
        "qwen3_5",
    ),
    (
        "gemma4",
        "max/tests/tests/pipelines/testdata/vision_metadata.json",
        "gemma4",
    ),
    (
        "minimax-m3",
        "max/tests/tests/pipelines/testdata/minimax_m3_vision_metadata.json",
        "minimax_m3",
    ),
    (
        "glm5_next",
        "max/tests/tests/pipelines/testdata/vision_metadata.json",
        "glm5_next",
    ),
    (
        "muse",
        "max/tests/tests/pipelines/testdata/vision_metadata.json",
        "muse_glimmer",
    ),
    (
        "deepseek-v41",
        "max/tests/tests/pipelines/testdata/vision_metadata.json",
        "deepseek_v41",
    ),
];

/// Gemma 4's and Muse's span ids, as the checkpoints' tokenizers resolve the
/// marker strings the compiled-in profiles hold.
fn tokenizer(marker: &str) -> Option<i32> {
    match marker {
        "<|image|>" => Some(258_880),
        "<|image>" => Some(255_999),
        "<image|>" => Some(258_882),
        "<|video|>" => Some(258_884),
        "<|patch|>" => Some(200_092),
        "<|image_start|>" => Some(200_080),
        "<|image_end|>" => Some(200_081),
        _ => None,
    }
}

fn resolved(span: SpanTokens) -> SpanSpec {
    match span {
        SpanTokens::Static(spec) => spec,
        SpanTokens::FromTokenizer(markers) => SpanSpec {
            image_token_id: tokenizer(markers.image).expect("a marker"),
            begin_marker: markers.begin.map(|m| tokenizer(m).expect("a marker")),
            end_marker: markers.end.map(|m| tokenizer(m).expect("a marker")),
        },
    }
}

/// The config with its span resolved as a router resolves it.
fn with_resolved_span(config: VisionConfig) -> VisionConfig {
    VisionConfig {
        span: SpanTokens::Static(resolved(config.span)),
        ..config
    }
}

fn sizes() -> impl Iterator<Item = (u32, u32)> {
    let sides = [
        1, 2, 13, 14, 16, 27, 28, 31, 48, 96, 112, 223, 224, 256, 257, 448, 672, 720, 768, 1000,
        1024, 1080, 1280, 1344, 1920, 2016, 2048, 3000, 3584, 4096, 8192,
    ];
    sides
        .into_iter()
        .flat_map(move |w| sides.into_iter().map(move |h| (w, h)))
}

fn layout_and_routing(
    config: &VisionConfig,
    w: u32,
    h: u32,
    hint: Option<i64>,
) -> Result<(u32, u32, u32, Vec<i32>), LayoutError> {
    let layout = config.layout(w, h, hint)?;
    let span = routing_span(&resolved(config.span), layout.token_count, 0x5eed);
    Ok((layout.grid_h, layout.grid_w, layout.token_count, span))
}

fn clip_layouts(config: &VisionConfig, w: u32, h: u32) -> Vec<Result<(u32, u32, u32), String>> {
    [1, 2, 3, 16, 32, 768]
        .into_iter()
        .map(|frames| {
            config
                .clip_layout(frames, w, h)
                .map(|l| (l.grid_t, l.grid_h, l.token_count))
                .map_err(|e| format!("{e:?}"))
        })
        .collect()
}

#[test]
fn every_family_lays_out_and_routes_as_its_compiled_in_profile() {
    let hints = [
        None,
        Some(-1),
        Some(0),
        Some(672),
        Some(1008),
        Some(2016),
        Some(3584),
    ];
    for (name, snapshot, key) in FAMILIES {
        let compiled: &Profile = profile(name).expect("a registered profile");
        let file = exported(snapshot, key);
        let parsed = file.profile;
        assert_eq!(
            with_resolved_span(parsed.vision()),
            with_resolved_span(compiled.vision()),
            "{name} image"
        );
        assert_eq!(
            parsed.video().map(with_resolved_span),
            compiled.video().map(with_resolved_span),
            "{name} video"
        );
        assert_eq!(
            (parsed.max_image_bytes(), parsed.max_video_bytes()),
            (compiled.max_image_bytes(), compiled.max_video_bytes()),
            "{name} byte caps"
        );
        assert_eq!(
            parsed.media_count_caps(),
            compiled.media_count_caps(),
            "{name} count caps"
        );
        assert_eq!(parsed.max_item_rows(), compiled.max_item_rows(), "{name}");
        assert_eq!(
            multimodal::minimax_m3::takes_layout_hints(parsed),
            multimodal::minimax_m3::takes_layout_hints(compiled),
            "{name} layout hints"
        );
        for hint in hints {
            assert_eq!(
                parsed.content_key_tier(hint),
                compiled.content_key_tier(hint),
                "{name} tier at {hint:?}"
            );
        }
        for (w, h) in sizes() {
            for hint in hints {
                assert_eq!(
                    layout_and_routing(&parsed.vision(), w, h, hint),
                    layout_and_routing(&compiled.vision(), w, h, hint),
                    "{name} image {w}x{h} at {hint:?}"
                );
            }
            // A family that serves no video has none to compare.
            let (Some(video), Some(parsed_video)) = (compiled.video(), parsed.video()) else {
                continue;
            };
            assert_eq!(
                layout_and_routing(&parsed_video, w, h, None),
                layout_and_routing(&video, w, h, None),
                "{name} frame {w}x{h}"
            );
            if video.video_layout_mode() == VideoLayoutMode::PerClip {
                assert_eq!(
                    clip_layouts(&parsed_video, w, h),
                    clip_layouts(&video, w, h),
                    "{name} clip {w}x{h}"
                );
            }
        }
    }
}

#[test]
fn the_prompt_text_is_the_families_reference_spelling() {
    let qwen = exported(FAMILIES[0].1, "qwen3_5").prompt;
    assert_eq!(
        (
            qwen.video_clip_open.as_str(),
            qwen.video_clip_close.as_str()
        ),
        ("<|vision_start|>", "<|vision_end|>")
    );
    let gemma4 = exported(FAMILIES[1].1, "gemma4").prompt;
    assert_eq!(gemma4.video_unit_separator, " ");
    let m3 = exported(FAMILIES[2].1, "minimax_m3").prompt;
    assert_eq!(m3.text_part_separator, "\n");
    let glm = exported(FAMILIES[3].1, "glm5_next").prompt;
    assert_eq!(
        (
            glm.video_clip_open.as_str(),
            glm.video_clip_close.as_str(),
            glm.video_label_follows_marker,
            glm.text_only_part_separator.as_deref(),
        ),
        ("<|begin_of_video|>", "<|end_of_video|>", true, Some("\n"))
    );
    let deepseek = exported(FAMILIES[5].1, "deepseek_v41").prompt;
    assert_eq!(deepseek.text_part_separator, "\n\n");
}

#[test]
fn a_config_whose_layout_mode_does_not_fit_its_rule_is_refused() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../max/tests/tests/pipelines/testdata/vision_metadata.json");
    let all: Value =
        serde_json::from_slice(&std::fs::read(path).expect("the snapshot")).expect("JSON");
    let mut qwen = all["qwen3_5"].clone();
    qwen["image"]["video_layout"] = serde_json::json!({"mode": "per_clip"});
    let err = VisionConfigFile::parse(&serde_json::to_vec(&qwen).expect("JSON")).unwrap_err();
    assert!(err.contains("image"), "{err}");
    let mut unknown = all["qwen3_5"].clone();
    unknown["image"]["strategy"]["rule"] = serde_json::json!("crop_and_pad");
    assert!(VisionConfigFile::parse(&serde_json::to_vec(&unknown).expect("JSON")).is_err());
}

#[test]
fn count_caps_are_optional_and_positive() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../max/tests/tests/pipelines/testdata/vision_metadata.json");
    let all: Value =
        serde_json::from_slice(&std::fs::read(path).expect("the snapshot")).expect("JSON");
    let parse = |file: &Value| VisionConfigFile::parse(&serde_json::to_vec(file).expect("JSON"));
    let mut qwen = all["qwen3_5"].clone();
    assert_eq!(
        parse(&qwen).expect("parses").profile.media_count_caps(),
        MediaCountCaps::DEFAULT
    );
    // One kind alone: declaring the default changes nothing, and the sum
    // stays at 16 unless the declared cap is larger.
    qwen["max_images_per_request"] = serde_json::json!(16);
    assert_eq!(
        parse(&qwen).expect("parses").profile.media_count_caps(),
        MediaCountCaps::DEFAULT
    );
    qwen["max_images_per_request"] = serde_json::json!(64);
    assert_eq!(
        parse(&qwen).expect("parses").profile.media_count_caps(),
        MediaCountCaps {
            images: 64,
            videos: 16,
            items: 64,
        }
    );
    let mut videos_only = all["qwen3_5"].clone();
    videos_only["max_videos_per_request"] = serde_json::json!(4);
    assert_eq!(
        parse(&videos_only)
            .expect("parses")
            .profile
            .media_count_caps(),
        MediaCountCaps {
            images: 16,
            videos: 4,
            items: 16,
        }
    );
    // Both: each kind its own cap, the sum unbounded beyond them.
    qwen["max_videos_per_request"] = serde_json::json!(8);
    assert_eq!(
        parse(&qwen).expect("parses").profile.media_count_caps(),
        MediaCountCaps::per_kind(64, 8)
    );
    qwen["max_videos_per_request"] = serde_json::json!(0);
    assert!(parse(&qwen).is_err());
}

/// Hy4 VL's export, which has no compiled-in profile: MAX's `smart_resize`
/// sizes, one newline token per merged row, and the vLLM processor's token
/// counts, then the sizes of the three parity images.
#[test]
fn hy4_vl_lays_out_a_newline_per_row() {
    let file = exported(
        "max/tests/tests/pipelines/testdata/vision_metadata.json",
        "hy_v4_vl",
    );
    let vision = file.profile.vision();
    // (width, height, merged rows, merged columns)
    for (w, h, rows, cols) in [
        (512, 512, 16, 16),
        (1000, 500, 16, 31),
        (4096, 2048, 45, 90),
        (640, 480, 15, 20),
        (224, 224, 7, 7),
        (2560, 2048, 57, 71),
        (480, 640, 20, 15),
    ] {
        let layout = file.profile.image_layout(w, h, None).expect("lays out");
        assert_eq!(
            (layout.grid_h, layout.grid_w, layout.token_count),
            (2 * rows, 2 * cols, rows * (cols + 1)),
            "{w}x{h}"
        );
        assert_eq!(
            vision.merged_grid(&layout),
            Some((rows, cols + 1)),
            "{w}x{h}"
        );
    }
    assert_eq!(file.profile.media_count_caps().images, 1);
    // Each merged row adds at most one newline token to its cells.
    assert_eq!(vision.max_soft_tokens(), Some(8192));
}

/// LFM2-VL has no compiled-in profile, so its export is checked on its own:
/// it parses, splits a large image into the reference's grid, and lays out
/// a strip whose thumbnail is narrower than the tower's position table.
#[test]
fn lfm2_vls_export_lays_out_as_the_reference_does() {
    let file = exported(
        "max/tests/tests/pipelines/testdata/vision_metadata.json",
        "lfm2_vl",
    );
    let lfm2 = file.profile;
    assert_eq!(lfm2.image_layout(96, 96, None).unwrap().token_count, 64);
    assert_eq!(lfm2.image_layout(1280, 720, None).unwrap().token_count, 764);
    let grid = lfm2.vision().tile_grid(1280, 720).unwrap().expect("split");
    assert_eq!((grid.rows, grid.cols), (1, 2));
    assert_eq!(grid.tile_marker(0, 1), 124_909);
    assert_eq!(
        lfm2.image_layout(6000, 100, None).unwrap().token_count,
        2806
    );
}
