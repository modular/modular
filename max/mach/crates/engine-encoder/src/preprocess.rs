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
//! The image and video pipelines the encoder runs: the engine's own, so a
//! pulled embedding is laid out and patchified exactly as a local encode
//! would be.

use std::{path::Path, sync::Arc};

use engine_core::{
    ImageItemPreprocessor, ModelParams, VideoItemPreprocessor, pipeline_artifact::PipelineArtifact,
    vision_plan::VisionPlan,
};
use engine_rt::vision_preprocess_graph::{GraphImagePreprocessor, GraphVideoPreprocessor};
use engine_server::media::MediaPreprocessor;

pub struct Pipelines {
    pub image: Arc<dyn ImageItemPreprocessor>,
    pub video: Option<Arc<dyn VideoItemPreprocessor>>,
}

/// A registry model's Rust pipelines, built from the checkpoint at
/// `weights`, as an engine serving its bare vision MEF builds them.
///
/// # Errors
/// A model with no vision layout, or a pixel config that cannot be read.
pub fn registry(weights: &Path, model: &ModelParams) -> Result<Pipelines, String> {
    let vision = model.vision.as_ref().ok_or("model has no vision")?;
    let profile = multimodal::profile(vision.profile).ok_or("unknown multimodal profile")?;
    let media = MediaPreprocessor::for_family(weights, profile, vision.tokens, model.vision_family)
        .map_err(|e| e.to_string())?;
    Ok(Pipelines {
        image: media.image_preprocessor(),
        video: media.video_preprocessor(),
    })
}

/// A pipeline artifact's `vision_preprocess` graphs for the vision graph
/// `plan` binds, as an engine serving the artifact runs them, and the image
/// graph, whose MEF the compat digest names.
///
/// # Errors
/// An artifact without an image preprocessing graph, or graphs that do not
/// load.
pub fn artifact(
    artifact: &PipelineArtifact,
    plan: &VisionPlan,
) -> Result<(Pipelines, Arc<GraphImagePreprocessor>), String> {
    let image = GraphImagePreprocessor::for_artifact(artifact, plan)?
        .ok_or("it has no vision_preprocess graph; re-export it")?;
    let video = GraphVideoPreprocessor::for_artifact(artifact, plan, Some(&image))?;
    let image = Arc::new(image);
    Ok((
        Pipelines {
            image: Arc::clone(&image) as Arc<dyn ImageItemPreprocessor>,
            video: video.map(|video| Arc::new(video) as Arc<dyn VideoItemPreprocessor>),
        },
        image,
    ))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    struct TempDir(PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[tokio::test]
    async fn loads_the_engines_pipeline_for_a_checkpoint() {
        let dir = std::env::temp_dir().join(format!("encoder-preprocess-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let _guard = TempDir(dir.clone());
        engine_telemetry::prometheus::install_meter_provider().unwrap();
        let m3 =
            engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-6L").unwrap();
        assert!(registry(&dir, &m3).is_ok());
        let text_only = ModelParams { vision: None, ..m3 };
        assert!(registry(&dir, &text_only).is_err());
    }
}
