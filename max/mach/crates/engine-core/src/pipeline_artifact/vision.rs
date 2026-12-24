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
//! The `vision` section, which names the `vision_config.json` saying how the
//! model's media is laid out and spliced into its prompt.

use std::path::Path;

use multimodal::{ResizeStrategy, SpanTokens, VisionConfig, VisionConfigFile};
use serde::Deserialize;

use super::{ArtifactMetadata, METADATA_FILE, model::FileRef};
use crate::model_descriptors::{ClipSpanTokens, InnerMarkers, ModalityTokens, MultimodalTokens};

/// The model's `vision_config.json`, which the `vision` section names: how
/// its images and video are laid out and spliced into its prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionMetadata {
    /// The file as exported, which the router parses as the engine does.
    pub bytes: Vec<u8>,
    /// The file's sha256 in hex, as `metadata.json` binds it.
    pub sha256: String,
    /// The parsed layout profile and prompt text.
    pub config: VisionConfigFile,
}

impl VisionMetadata {
    /// Each modality's prompt-run token ids: its span's placeholder, and the
    /// markers around each run, from the span or else the chat template. A
    /// model whose frames take the image placeholder states the markers
    /// around a whole clip too, by which a frame's run is told from an
    /// image's.
    ///
    /// # Errors
    /// When a modality's span names its ids by tokenizer string.
    pub fn tokens(&self) -> Result<MultimodalTokens, String> {
        let profile = self.config.profile;
        Ok(MultimodalTokens {
            image: modality_tokens(&profile.vision(), "image")?,
            video: profile
                .video()
                .map(|video| modality_tokens(&video, "video"))
                .transpose()?,
            video_span: self
                .config
                .video_clip_markers
                .map(|markers| ClipSpanTokens {
                    begin_token_id: markers.begin.into(),
                    end_token_id: markers.end.into(),
                }),
        })
    }
}

fn modality_tokens(config: &VisionConfig, modality: &str) -> Result<ModalityTokens, String> {
    let SpanTokens::Static(span) = config.span else {
        return Err(format!(
            "vision_config.json's {modality} span names its tokens by string; an export \
             states their ids"
        ));
    };
    let span = span.with_template_markers(config.template_markers);
    Ok(ModalityTokens {
        soft_token_id: span.image_token_id.into(),
        begin_token_id: span.begin_marker.map(i64::from),
        end_token_id: span.end_marker.map(i64::from),
        inner_markers: inner_markers(config.strategy),
    })
}

/// The tile and thumbnail markers of the LFM2-VL rule, whose ids the export
/// states in the rule; no other rule puts markers inside a run.
fn inner_markers(strategy: ResizeStrategy) -> Option<InnerMarkers> {
    let ResizeStrategy::Lfm2VlTiles {
        max_tiles,
        tile_marker_base,
        tile_marker_stride,
        thumbnail_marker,
        ..
    } = strategy
    else {
        return None;
    };
    let (first_tile, last_tile) =
        multimodal::lfm2_vl_tile_markers(tile_marker_base, tile_marker_stride, max_tiles);
    Some(InnerMarkers {
        first_tile,
        last_tile,
        thumbnail: thumbnail_marker.into(),
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VisionSection {
    config: FileRef,
}

/// Reads the `vision_config.json` `section` names, whose hash `load` already
/// checked.
pub(super) fn read_vision(
    dir: &Path,
    metadata: &ArtifactMetadata,
    section: serde_json::Value,
) -> Result<VisionMetadata, String> {
    let section: VisionSection = serde_json::from_value(section).map_err(|e| e.to_string())?;
    let name = section.config.file;
    let sha256 = metadata.files.get(&name).cloned().ok_or_else(|| {
        format!("{name} is not listed in {METADATA_FILE}, so its hash is not bound")
    })?;
    let bytes = std::fs::read(dir.join(&name)).map_err(|e| format!("cannot read {name}: {e}"))?;
    let config = VisionConfigFile::parse(&bytes)?;
    Ok(VisionMetadata {
        bytes,
        sha256,
        config,
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{
        super::{
            PipelineArtifact,
            test_support::{self, temp_artifact, write_artifact},
        },
        *,
    };

    /// The `vision_config.json` MAX exports for `family`, as its snapshot
    /// records it.
    fn exported_vision_config(family: &str) -> serde_json::Value {
        let snapshot = if family == "minimax_m3" {
            "max/tests/tests/pipelines/testdata/minimax_m3_vision_metadata.json"
        } else {
            "max/tests/tests/pipelines/testdata/vision_metadata.json"
        };
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../..")
            .join(snapshot);
        let all: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).expect("read snapshot"))
                .expect("parse snapshot");
        all[family].clone()
    }

    fn vision_artifact(name: &str, config: &serde_json::Value) -> PathBuf {
        let dir = write_artifact(
            &temp_artifact(name),
            &[("decoder", b"decoder mef"), ("vision", b"vision mef")],
            &serde_json::json!({}),
        );
        test_support::write_vision_config(&dir, config);
        dir
    }

    /// The Qwen3.5 checkpoints' `config.json` ids: `image_token_id` 248056,
    /// `video_token_id` 248057, and both modalities' runs between
    /// `vision_start_token_id` 248053 and `vision_end_token_id` 248054.
    const QWEN3_5_TOKENS: MultimodalTokens = MultimodalTokens {
        image: ModalityTokens {
            soft_token_id: 248_056,
            begin_token_id: Some(248_053),
            end_token_id: Some(248_054),
            inner_markers: None,
        },
        video: Some(ModalityTokens {
            soft_token_id: 248_057,
            begin_token_id: Some(248_053),
            end_token_id: Some(248_054),
            inner_markers: None,
        }),
        video_span: None,
    };

    /// What MAX exports for each model gives its checkpoint's prompt-run
    /// tokens.
    #[test]
    fn exported_vision_configs_give_the_checkpoint_tokens() {
        for (family, expected) in [
            ("gemma4", Some(crate::test_models::GEMMA4_MULTIMODAL_TOKENS)),
            ("qwen3_5", Some(QWEN3_5_TOKENS)),
            (
                "minimax_m3",
                Some(crate::test_models::MINIMAX_M3_MULTIMODAL_TOKENS),
            ),
            (
                "lfm2_vl",
                Some(crate::test_models::LFM2_VL_MULTIMODAL_TOKENS),
            ),
        ] {
            let dir = vision_artifact(family, &exported_vision_config(family));
            let vision = PipelineArtifact::load(&dir)
                .expect("load")
                .vision
                .expect("a vision section");
            assert_eq!(vision.tokens().ok(), expected, "{family}");
            assert_eq!(
                vision.bytes,
                std::fs::read(dir.join("vision_config.json")).unwrap()
            );
            std::fs::remove_dir_all(&dir).expect("remove artifact");
        }
    }

    #[test]
    fn vision_markers_are_optional_but_token_ids_are_required() {
        let mut config = exported_vision_config("qwen3_5");
        config["image"]["template_markers"] = serde_json::Value::Null;
        let dir = vision_artifact("no-markers", &config);
        let vision = PipelineArtifact::load(&dir).expect("load").vision.unwrap();
        let tokens = vision.tokens().expect("bare placeholder runs are valid");
        assert_eq!(tokens.image.soft_token_id, 248_056);
        assert_eq!(tokens.image.begin_token_id, None);
        assert_eq!(tokens.image.end_token_id, None);
        std::fs::remove_dir_all(&dir).expect("remove artifact");

        config["image"]["span"] = serde_json::json!({"from_tokenizer": {"image": "<|image_pad|>"}});
        let dir = vision_artifact("by-string", &config);
        let vision = PipelineArtifact::load(&dir).expect("load").vision.unwrap();
        assert!(vision.tokens().unwrap_err().contains("by string"));
        std::fs::remove_dir_all(&dir).expect("remove artifact");

        config["image"]["strategy"]["rule"] = "crop".into();
        let dir = vision_artifact("bad-rule", &config);
        let err = PipelineArtifact::load(&dir).expect_err("an unknown rule");
        assert!(err.contains("vision"), "{err}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// An export whose frames take the image placeholder and that states no
    /// clip markers keeps the id-only scan, so an image run is an image run
    /// instead of opening a video span at every `<|begin_of_image|>`.
    #[test]
    fn frames_on_the_image_placeholder_without_clip_markers_scan_as_images() {
        let metadata = VisionMetadata {
            bytes: Vec::new(),
            sha256: String::new(),
            config: VisionConfigFile {
                profile: multimodal::profile("glm5_next").expect("registered"),
                prompt: Box::leak(Box::default()),
                video_clip_markers: None,
            },
        };
        let tokens = metadata.tokens().expect("static ids");
        assert!(tokens.video_runs_share_image_token());
        assert_eq!(tokens.video_span, None);
        assert_eq!(tokens.video_scan_span(), None);
        let prompt = [154_830, 154_854, 154_854, 154_831];
        let runs = crate::media_ingest::scan_media_runs(&prompt, &tokens);
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].kind, crate::media_ingest::RunKind::Image);
    }

    /// GLM-5.3-Flash's export states `<|begin_of_video|>` and
    /// `<|end_of_video|>` as its clip markers, so a run inside them is a
    /// frame's and a run outside an image's.
    #[test]
    fn the_glm_exports_clip_markers_tell_a_frame_run_from_an_image_run() {
        let bytes = exported_vision_config("glm5_next").to_string().into_bytes();
        let metadata = VisionMetadata {
            config: VisionConfigFile::parse(&bytes).expect("parses"),
            bytes,
            sha256: String::new(),
        };
        let tokens = metadata.tokens().expect("static ids");
        assert_eq!(
            tokens.video_scan_span(),
            Some(ClipSpanTokens {
                begin_token_id: 154_832,
                end_token_id: 154_833,
            })
        );
        let image = [154_830, 154_854, 154_854, 154_831];
        let mut prompt = image.to_vec();
        prompt.push(154_832);
        prompt.extend(image);
        prompt.push(154_833);
        let kinds: Vec<_> = crate::media_ingest::scan_media_runs(&prompt, &tokens)
            .iter()
            .map(|run| run.kind)
            .collect();
        assert_eq!(
            kinds,
            [
                crate::media_ingest::RunKind::Image,
                crate::media_ingest::RunKind::Video
            ]
        );
    }
}
