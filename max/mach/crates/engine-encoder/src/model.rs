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
//! What `mach-encoder` serves, read from `--vision-mef-path`. A `max export`
//! pipeline artifact states every fact itself: the row width, the layout
//! profile, the preprocessing graphs and the names of the tower's weights. A
//! bare vision MEF takes them from its model's registry entry.

use std::{path::Path, sync::Arc};

use engine_core::{
    ModelParams, model_registry,
    pipeline_artifact::{CheckpointRole, GraphRole, PipelineArtifact, WeightTransform},
    vision_compat::checkpoint_dir,
    vision_plan::VisionPlan,
};
use engine_rt::vision_identity::{self, Error, Preprocess, VisionGraph};

use crate::preprocess::{self, Pipelines};

/// How the tower thread binds the vision MEF.
pub enum Tower {
    /// A pipeline artifact's planned vision graph, its weights named by the
    /// artifact's weight entry.
    Artifact {
        plan: Arc<VisionPlan>,
        naming: WeightTransform,
    },
    /// A bare vision MEF, bound by its model's registry entry.
    Registry(Box<ModelParams>),
}

/// Everything the encoder serves a model by.
pub struct EncoderModel {
    /// The vision MEF the tower runs.
    pub mef: String,
    pub tower: Tower,
    /// The width of an embedding row.
    pub hidden: usize,
    /// The layout profile images are laid out by.
    pub profile: &'static multimodal::Profile,
    pub pipelines: Pipelines,
    /// The vision compat digest engines check before using a pulled row.
    pub compat: [u8; 32],
}

/// The model `vision_mef_path` names, with `weights_path` naming its
/// checkpoint. A pipeline artifact is read on its own; only a bare vision MEF
/// looks `model_id` up in the registry. Hashes the MEFs and the checkpoint's
/// files, which takes seconds, so call it off any async worker. Install the
/// meter provider first: a registry model's media pipeline publishes its pool
/// size as it is built.
///
/// # Errors
/// As [`artifact`] for an artifact; for a bare MEF, a model the registry does
/// not know or that has no vision, or a checkpoint whose pixel config cannot
/// be read.
pub fn load(
    vision_mef_path: &str,
    model_id: &str,
    weights_path: &Path,
) -> Result<EncoderModel, Error> {
    if PipelineArtifact::is_artifact_path(Path::new(vision_mef_path)) {
        artifact(Path::new(vision_mef_path), weights_path)
    } else {
        registry(vision_mef_path, model_id, weights_path)
    }
}

/// What a pipeline artifact's vision graph states about the model, read
/// without loading any graph.
pub struct ArtifactVision {
    /// The vision graph's MEF.
    pub mef: String,
    pub plan: Arc<VisionPlan>,
    pub naming: WeightTransform,
    /// The width of the rows the vision graph emits.
    pub hidden: usize,
    /// The layout profile its `vision_config.json` states.
    pub profile: &'static multimodal::Profile,
    /// The compat digest's layout key, from its `vision_config.json`.
    pub layout_key: String,
}

impl ArtifactVision {
    /// Reads `artifact`'s vision graph, which must run on one device, as
    /// the encoder's tower does.
    ///
    /// # Errors
    /// An artifact without a vision graph or `vision_config.json`, a vision
    /// graph that names no inputs, runs on several devices or emits rows of
    /// no static width, or no weight entry naming its checkpoint weights.
    pub fn read(artifact: &PipelineArtifact) -> Result<Self, String> {
        let graph = artifact
            .graph(GraphRole::Vision)
            .ok_or("the artifact has no vision graph")?;
        let metadata =
            (artifact.vision.as_ref()).ok_or("it has no vision_config.json; re-export it")?;
        let plan = VisionPlan::for_artifact(artifact)?
            .ok_or("its vision graph names no inputs; re-export it")?;
        // A plan holds one embeddings output per device the graph runs on.
        if graph.outputs.len() != 1 {
            return Err(format!(
                "its vision graph runs on {} devices, but the encoder serves a one-device \
                 vision graph, as a data-parallel export builds it",
                graph.outputs.len()
            ));
        }
        let hidden = plan
            .embedding_width()
            .ok_or("its vision graph's rows have no static width")?;
        let naming = artifact
            .weight_naming
            .transform(GraphRole::Vision, CheckpointRole::Target)
            .ok_or("it records no weight entry naming the vision graph's checkpoint weights")?
            .clone();
        Ok(Self {
            mef: graph.path()?,
            plan: Arc::new(plan),
            naming,
            hidden,
            profile: metadata.config.profile,
            layout_key: vision_identity::layout_key(metadata),
        })
    }
}

/// The model of the pipeline artifact at `path`, whose images are
/// preprocessed by its `vision_preprocess` graphs, as an engine serving the
/// artifact preprocesses them.
///
/// # Errors
/// An artifact that does not load, whose vision graph [`ArtifactVision`]
/// refuses, or without a `vision_preprocess` graph; or a MEF or checkpoint
/// file that cannot be read.
pub fn artifact(path: &Path, weights_path: &Path) -> Result<EncoderModel, Error> {
    let artifact = PipelineArtifact::load(path)?;
    let refuse = |e: String| format!("{}: {e}", artifact.dir.display());
    let vision = ArtifactVision::read(&artifact).map_err(refuse)?;
    let (pipelines, image) = preprocess::artifact(&artifact, &vision.plan).map_err(refuse)?;
    let graph = VisionGraph {
        mef: vision.mef,
        plan: Some(Arc::clone(&vision.plan)),
        preprocess: Some(image),
        layout_key: Some(vision.layout_key),
    };
    let compat = vision_identity::compat_digest(&graph, vision.hidden, None, weights_path)?;
    Ok(EncoderModel {
        mef: graph.mef,
        tower: Tower::Artifact {
            plan: vision.plan,
            naming: vision.naming,
        },
        hidden: vision.hidden,
        profile: vision.profile,
        pipelines,
        compat,
    })
}

/// The registry model `model_id` serving the bare vision MEF at `mef`, whose
/// images are preprocessed by its family's Rust preprocessor.
fn registry(mef: &str, model_id: &str, weights_path: &Path) -> Result<EncoderModel, Error> {
    let model = model_registry::params_for_id(model_id)
        .ok_or_else(|| format!("unknown model {model_id:?}"))?;
    let layout = (model.vision.as_ref())
        .ok_or_else(|| format!("{model_id} has no vision"))?
        .profile;
    let profile = multimodal::profile(layout)
        .ok_or_else(|| format!("unknown multimodal profile {layout:?}"))?;
    let (graph, compat) = vision_identity::vision_identity(
        mef,
        Preprocess::Rust,
        model.hidden_size,
        Some(layout),
        weights_path,
    )?;
    let pipelines = preprocess::registry(checkpoint_dir(weights_path), &model)?;
    Ok(EncoderModel {
        mef: graph.mef,
        hidden: model.hidden_size,
        profile,
        pipelines,
        compat,
        tower: Tower::Registry(Box::new(model)),
    })
}

#[cfg(test)]
mod tests {
    use engine_core::pipeline_artifact::test_support;
    use serde_json::json;

    use super::*;

    /// MAX's snapshot of GLM-5.3-Flash's one-device vision graph inputs, as
    /// `artifact.json` records them.
    fn glm_vision_inputs() -> (serde_json::Value, serde_json::Value) {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../max/tests/tests/pipelines/testdata/vision_input_trees.json");
        let all: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let case = &all["glm5_next"];
        (case["in_tree"].clone(), case["in_layouts"].clone())
    }

    /// The `vision_config.json` MAX exports for GLM-5.3-Flash.
    fn glm_vision_config() -> serde_json::Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../max/tests/tests/pipelines/testdata/vision_metadata.json");
        let all: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        all["glm5_next"].clone()
    }

    /// A GLM-5.3-Flash export whose vision graph emits rows `width` wide on
    /// `devices` devices, with a weight entry for it when `named`.
    fn glm_artifact(name: &str, width: usize, devices: usize, named: bool) -> std::path::PathBuf {
        let dir = test_support::write_artifact(
            &test_support::temp_artifact(name),
            &[("decoder", b"decoder mef"), ("vision", b"vision mef")],
            &json!({}),
        );
        let (in_tree, in_layouts) = glm_vision_inputs();
        test_support::set_in_layouts(&dir, "vision", in_layouts.as_array().unwrap());
        test_support::set_in_tree(&dir, "vision", &in_tree);
        test_support::write_vision_config(&dir, &glm_vision_config());
        let layout = |device: usize| {
            json!({"buffer": false, "dtype": "bfloat16", "shape": ["rows", width],
                   "mesh": {"devices": [{"type": "gpu", "id": device}], "shape": [1],
                            "axis_names": ["_"]},
                   "placements": [{"type": "replicated"}]})
        };
        let path = dir.join("artifact.json");
        let mut sections: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        sections["model"]["vision"]["out_layouts"] = (0..devices).map(layout).collect();
        sections["model"]["vision"]["out_tree"] = json!(
            {"kind": "ordered_dict", "keys": ["embeddings"], "children": [
                {"kind": "node", "type": "vision_embeddings", "keys": ["image_embeddings"],
                 "children": [{"kind": "tuple",
                               "children": vec![json!({"kind": "leaf"}); devices]}]}
            ]}
        );
        if named {
            sections["weight_loader"] = json!({"vision": [{"checkpoint": "target", "rules": [
                {"rule": "Ignore", "pattern": "^model\\.language_model\\.", "reason": "text"},
            ]}]});
        }
        std::fs::write(&path, sections.to_string()).unwrap();
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("metadata.json")).unwrap()).unwrap();
        let files: Vec<String> = metadata["files"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        test_support::write_metadata(&dir, &files);
        dir
    }

    /// An artifact states the row width, layout profile, compat layout key
    /// and weight naming itself, so a model id the registry has never heard
    /// of resolves them, and the bare-MEF path still refuses that id.
    #[test]
    fn an_artifact_states_its_model_facts_without_a_registry_entry() {
        const UNREGISTERED: &str = "acme/not-in-the-registry";
        assert!(model_registry::params_for_id(UNREGISTERED).is_none());

        let dir = glm_artifact("encoder-artifact-facts", 6144, 1, true);
        let artifact = PipelineArtifact::load(&dir).unwrap();
        let vision = ArtifactVision::read(&artifact).unwrap();
        assert_eq!(vision.hidden, 6144);
        // An exported profile keeps no registry name; its layout is GLM's.
        let glm = multimodal::profile("glm5_next").unwrap();
        assert_eq!(vision.profile.vision(), glm.vision());
        assert_eq!(vision.profile.video(), glm.video());
        assert_eq!(
            vision.layout_key,
            format!(
                "vision_config.json sha256 {}",
                artifact.vision.as_ref().unwrap().sha256
            )
        );
        assert_eq!(
            Path::new(&vision.mef),
            artifact.graph(GraphRole::Vision).unwrap().mef_path
        );
        assert_eq!(
            Some(&vision.naming),
            artifact
                .weight_naming
                .transform(GraphRole::Vision, CheckpointRole::Target)
        );
        assert_eq!(vision.plan.embedding_width(), Some(6144));

        // The whole load goes as far as the preprocessing graph this fixture
        // lacks, never reaching for the registry.
        let error = load(dir.to_str().unwrap(), UNREGISTERED, &dir)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("vision_preprocess"), "{error}");
        assert!(!error.contains("unknown model"), "{error}");

        let bare = dir.join("vision/model.mef");
        let error = load(bare.to_str().unwrap(), UNREGISTERED, &dir)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("unknown model"), "{error}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// An artifact the encoder cannot serve is refused before any graph
    /// loads: no vision graph, a vision graph without named inputs, one built
    /// for several devices, or no weight entry for it.
    #[test]
    fn an_artifact_without_a_servable_vision_graph_is_refused() {
        let read = |dir: &Path| {
            let error = ArtifactVision::read(&PipelineArtifact::load(dir).unwrap())
                .err()
                .unwrap();
            std::fs::remove_dir_all(dir).unwrap();
            error
        };
        let text = test_support::write_artifact(
            &test_support::temp_artifact("encoder-artifact-text"),
            &test_support::graphs(),
            &json!({}),
        );
        let error = read(&text);
        assert!(error.contains("no vision graph"), "{error}");

        let positional = test_support::write_artifact(
            &test_support::temp_artifact("encoder-artifact-positional"),
            &[("decoder", b"decoder mef"), ("vision", b"vision mef")],
            &json!({}),
        );
        test_support::write_vision_config(&positional, &glm_vision_config());
        let error = read(&positional);
        assert!(error.contains("names no inputs"), "{error}");

        let error = read(&glm_artifact("encoder-artifact-tp2", 6144, 2, true));
        assert!(error.contains("2 devices"), "{error}");

        let error = read(&glm_artifact("encoder-artifact-unnamed", 6144, 1, false));
        assert!(error.contains("weight entry"), "{error}");
    }
}
