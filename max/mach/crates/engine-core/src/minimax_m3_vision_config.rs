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
//! Boot check of a MiniMax-M3 checkpoint's `config.json` against the vision
//! constants Mach's M3 path hardcodes.
//!
//! MAX hardcodes M3's pixel pipeline and so does Mach: neither the M3 nor the
//! M3.1 processor config is parsed (their schemas differ and both disagree
//! with MAX). What the hardcoded layout, patchify and segment packing assume
//! about the tower is still stated in `config.json`, so a checkpoint whose
//! tower differs is refused at boot instead of encoding with the wrong
//! geometry. Keys MAX reads unconditionally are required; the rest are
//! checked only when the file states them.

use std::path::Path;

use serde_json::Value;

/// Patch side, in pixels.
pub const PATCH_SIZE: u64 = 14;
/// Frames per temporal patch; an image is duplicated to fill it.
pub const TEMPORAL_PATCH_SIZE: u64 = 2;
/// Side of the square of patches merged into one soft token.
pub const SPATIAL_MERGE_SIZE: u64 = 2;
/// Pixel channels.
pub const NUM_CHANNELS: u64 = 3;
/// Vision tower width.
pub const VISION_HIDDEN_SIZE: u64 = 1280;
/// Vision tower depth.
pub const VISION_NUM_LAYERS: u64 = 32;
/// Width of a merged soft token: the projector's and the text model's hidden
/// size.
pub const TEXT_HIDDEN_SIZE: u64 = 6144;
/// Temporal groups per encoder attention segment of a video.
pub const SEGMENT_MAX_TEMPORAL_GROUPS: u64 = 4;
/// Placeholder token of an image soft token.
pub const IMAGE_TOKEN_ID: u64 = 200_025;
/// Placeholder token of a video soft token.
pub const VIDEO_TOKEN_ID: u64 = 200_026;

/// `(key path, expected value, required)`. Required keys are the ones MAX's
/// `MiniMaxM3VisionConfig.from_hf_vision_config` and tokenizer read without a
/// fallback.
const CHECKS: &[(&[&str], u64, bool)] = &[
    (&["vision_config", "patch_size"], PATCH_SIZE, true),
    (&["vision_config", "hidden_size"], VISION_HIDDEN_SIZE, true),
    (
        &["vision_config", "num_hidden_layers"],
        VISION_NUM_LAYERS,
        true,
    ),
    (&["vision_config", "num_channels"], NUM_CHANNELS, true),
    (
        &[
            "vision_config",
            "img_token_compression_config",
            "temporal_patch_size",
        ],
        TEMPORAL_PATCH_SIZE,
        true,
    ),
    (
        &[
            "vision_config",
            "img_token_compression_config",
            "spatial_merge_size",
        ],
        SPATIAL_MERGE_SIZE,
        true,
    ),
    (&["text_config", "hidden_size"], TEXT_HIDDEN_SIZE, true),
    (&["image_token_index"], IMAGE_TOKEN_ID, true),
    (&["video_token_index"], VIDEO_TOKEN_ID, true),
    (
        &["vision_config", "vision_segment_max_frames"],
        SEGMENT_MAX_TEMPORAL_GROUPS,
        false,
    ),
    (
        &["vision_config", "projection_dim"],
        TEXT_HIDDEN_SIZE,
        false,
    ),
    (&["projector_hidden_size"], TEXT_HIDDEN_SIZE, false),
    (
        &["img_token_compression_config", "temporal_patch_size"],
        TEMPORAL_PATCH_SIZE,
        false,
    ),
    (
        &["img_token_compression_config", "spatial_merge_size"],
        SPATIAL_MERGE_SIZE,
        false,
    ),
];

/// Checks a parsed `config.json` against the M3 vision constants.
///
/// # Errors
/// Every required key that is absent and every stated key whose value is not
/// the expected integer, in one message.
pub fn check_minimax_m3_vision_config(config: &Value) -> Result<(), String> {
    let mut problems = Vec::new();
    for &(path, want, required) in CHECKS {
        let key = path.join(".");
        match path.iter().try_fold(config, |v, k| v.get(k)) {
            None if required => problems.push(format!("{key} is missing (expected {want})")),
            None => {}
            Some(got) if got.as_u64() == Some(want) => {}
            Some(got) => problems.push(format!("{key} is {got}, expected {want}")),
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "the checkpoint's config.json describes a vision tower Mach's MiniMax-M3 path \
             does not implement: {}",
            problems.join("; ")
        ))
    }
}

/// Reads `config.json` beside the checkpoint at `weights_path` (a directory,
/// or one of its `.safetensors` files) and checks it.
///
/// # Errors
/// An unreadable or unparseable `config.json`, or a mismatch.
pub fn check_minimax_m3_vision_checkpoint(weights_path: &str) -> Result<(), String> {
    let path = Path::new(weights_path);
    let dir = if path.is_file() {
        path.parent().unwrap_or(Path::new("."))
    } else {
        path
    };
    let config_path = dir.join("config.json");
    let raw = std::fs::read(&config_path)
        .map_err(|e| format!("cannot read {}: {e}", config_path.display()))?;
    let config: Value = serde_json::from_slice(&raw)
        .map_err(|e| format!("cannot parse {}: {e}", config_path.display()))?;
    check_minimax_m3_vision_config(&config).map_err(|e| format!("{}: {e}", config_path.display()))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// The keys `nvidia/MiniMax-M3-NVFP4`'s `config.json` states, trimmed to
    /// the ones the check reads.
    fn published() -> Value {
        json!({
            "image_token_index": 200_025,
            "video_token_index": 200_026,
            "projector_hidden_size": 6144,
            "img_token_compression_config": {
                "image_token_compression_method": "patch_merge",
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
            },
            "text_config": {"hidden_size": 6144, "num_hidden_layers": 60},
            "vision_config": {
                "hidden_size": 1280,
                "num_hidden_layers": 32,
                "patch_size": 14,
                "num_channels": 3,
                "projection_dim": 6144,
                "image_size": 2016,
                "img_token_compression_config": {
                    "image_token_compression_method": "patch_merge",
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2
                },
                "vision_segment_max_frames": 4
            }
        })
    }

    #[test]
    fn the_published_config_passes() {
        assert_eq!(check_minimax_m3_vision_config(&published()), Ok(()));
    }

    #[test]
    fn every_hardcoded_constant_is_enforced() {
        for &(path, want, _) in CHECKS {
            let mut config = published();
            let (last, parents) = path.split_last().unwrap();
            let parent = parents
                .iter()
                .fold(&mut config, |v, k| v.get_mut(*k).unwrap());
            parent[*last] = json!(want + 1);
            let err = check_minimax_m3_vision_config(&config).unwrap_err();
            assert!(
                err.contains(&format!(
                    "{} is {}, expected {want}",
                    path.join("."),
                    want + 1
                )),
                "{err}"
            );
        }
    }

    #[test]
    fn required_keys_must_be_stated_and_optional_ones_need_not() {
        let mut config = published();
        config["vision_config"]
            .as_object_mut()
            .unwrap()
            .remove("patch_size");
        config
            .as_object_mut()
            .unwrap()
            .remove("projector_hidden_size");
        config["vision_config"]
            .as_object_mut()
            .unwrap()
            .remove("vision_segment_max_frames");
        let err = check_minimax_m3_vision_config(&config).unwrap_err();
        assert!(err.contains("vision_config.patch_size is missing"), "{err}");
        assert!(!err.contains("projector_hidden_size"), "{err}");
        assert!(!err.contains("vision_segment_max_frames"), "{err}");

        let err = check_minimax_m3_vision_config(&json!({"text_config": {}})).unwrap_err();
        assert!(err.contains("image_token_index is missing"), "{err}");
    }

    #[test]
    fn a_non_integer_value_is_a_mismatch() {
        let mut config = published();
        config["vision_config"]["patch_size"] = json!("14");
        assert!(check_minimax_m3_vision_config(&config).is_err());
        config["vision_config"]["patch_size"] = json!(14.5);
        assert!(check_minimax_m3_vision_config(&config).is_err());
    }

    #[test]
    fn the_checkpoint_reader_finds_config_json_beside_a_directory_or_a_file() {
        let dir = std::env::temp_dir().join(format!(
            "engine-core-m3-vision-config-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let dir_str = dir.to_str().unwrap();
        let err = check_minimax_m3_vision_checkpoint(dir_str).unwrap_err();
        assert!(err.contains("cannot read"), "{err}");
        std::fs::write(dir.join("config.json"), published().to_string()).unwrap();
        std::fs::write(dir.join("model.safetensors"), b"").unwrap();
        assert_eq!(check_minimax_m3_vision_checkpoint(dir_str), Ok(()));
        let file = dir.join("model.safetensors");
        assert_eq!(
            check_minimax_m3_vision_checkpoint(file.to_str().unwrap()),
            Ok(())
        );
        std::fs::write(dir.join("config.json"), b"{not json").unwrap();
        let err = check_minimax_m3_vision_checkpoint(dir_str).unwrap_err();
        assert!(err.contains("cannot parse"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
