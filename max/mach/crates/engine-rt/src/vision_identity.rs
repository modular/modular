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
//! Which vision graph a process runs and the compat digest that names it.
//!
//! `mach-encoder` and an engine that pulls its rows must compute the digest
//! from the same inputs in the same way, or every pull is refused as
//! incompatible; sharing this code is what keeps the two from drifting.

use std::{path::Path, sync::Arc};

use engine_core::{
    pipeline_artifact::{GraphRole, PipelineArtifact, VisionMetadata},
    vision_compat::{checkpoint_dir, vision_compat_digest},
    vision_plan::VisionPlan,
};

use crate::vision_preprocess_graph::GraphImagePreprocessor;

/// Where an artifact's images are preprocessed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preprocess {
    /// The artifact's `vision_preprocess` graph, when its vision graph is
    /// planned.
    Graph,
    /// The model family's Rust preprocessor.
    Rust,
}

/// The error type of this module's fallible calls.
pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// A vision MEF's path, plus its plan and image preprocessing graph when it
/// comes from an artifact that has them.
pub struct VisionGraph {
    pub mef: String,
    pub plan: Option<Arc<VisionPlan>>,
    pub preprocess: Option<Arc<GraphImagePreprocessor>>,
    /// The compat digest's layout key, as the engine computes it from the
    /// artifact's `vision_config.json`.
    pub layout_key: Option<String>,
}

impl VisionGraph {
    /// The `vision_preprocess` MEF the digest hashes, or `None` when images
    /// are preprocessed in Rust.
    #[must_use]
    pub fn preprocess_mef(&self) -> Option<&str> {
        self.preprocess.as_ref().map(|graph| graph.mef_path())
    }
}

/// The vision MEF to load, its plan when `path` is a pipeline artifact whose
/// vision graph names its inputs, under [`Preprocess::Graph`] the artifact's
/// `vision_preprocess` graph for that plan, and the key of its
/// `vision_config.json`. The artifact may hold the whole decoder or pipeline
/// stages, whose first stage runs the vision graph.
///
/// # Errors
/// An artifact that does not load, has no vision graph, or whose graphs do not
/// load.
pub fn vision_graph(path: &str, mode: Preprocess) -> Result<VisionGraph, Error> {
    if !PipelineArtifact::is_artifact_path(Path::new(path)) {
        return Ok(VisionGraph {
            mef: path.to_owned(),
            plan: None,
            preprocess: None,
            layout_key: None,
        });
    }
    let artifact = PipelineArtifact::load_any(Path::new(path))?;
    let mef = artifact
        .graph(GraphRole::Vision)
        .ok_or("the pipeline artifact has no vision graph")?
        .mef_path
        .to_str()
        .ok_or("the vision graph's MEF path is not UTF-8")?
        .to_owned();
    let plan = VisionPlan::for_artifact(&artifact)?.map(Arc::new);
    let preprocess = match &plan {
        Some(plan) if mode == Preprocess::Graph => {
            GraphImagePreprocessor::for_artifact(&artifact, plan)?.map(Arc::new)
        }
        _ => None,
    };
    if mode == Preprocess::Graph && preprocess.is_none() {
        tracing::warn!(
            artifact = %artifact.dir.display(),
            planned = plan.is_some(),
            "--vision-preprocess graph, but the artifact's vision graph names no inputs or it \
             has no vision_preprocess graph; preprocessing images in Rust"
        );
    }
    let layout_key = artifact.vision.as_ref().map(layout_key);
    Ok(VisionGraph {
        mef,
        plan,
        preprocess,
        layout_key,
    })
}

/// The compat digest's layout key for an artifact whose `vision_config.json`
/// is `vision`, as the engine computes it.
#[must_use]
pub fn layout_key(vision: &VisionMetadata) -> String {
    format!("vision_config.json sha256 {}", vision.sha256)
}

/// The compat digest of `graph` for a model of `hidden` columns whose
/// checkpoint `weights_path` names. The layout key is the artifact's
/// `vision_config.json` when it has one, else `default_layout`, the registry
/// profile a bare MEF is laid out by.
///
/// # Errors
/// No layout key at all, or a MEF or checkpoint file that cannot be read.
pub fn compat_digest(
    graph: &VisionGraph,
    hidden: usize,
    default_layout: Option<&str>,
    weights_path: &Path,
) -> Result<[u8; 32], Error> {
    digest(
        graph.layout_key.as_deref(),
        default_layout,
        hidden,
        &graph.mef,
        graph.preprocess_mef(),
        weights_path,
    )
}

/// The compat digest of `artifact`'s vision graph for a model of `hidden`
/// columns whose checkpoint `weights_path` names, with images preprocessed
/// by its `vision_preprocess` graph: what an encoder that boots from the
/// artifact under [`Preprocess::Graph`] computes, without loading the graph.
///
/// # Errors
/// An artifact with no vision graph or `vision_config.json`, or a MEF or
/// checkpoint file that cannot be read.
pub fn artifact_compat_digest(
    artifact: &PipelineArtifact,
    hidden: usize,
    weights_path: &Path,
) -> Result<[u8; 32], Error> {
    let mef = |role| {
        artifact.graph(role).map(|graph| {
            (graph.mef_path.to_str())
                .ok_or("a vision MEF path is not UTF-8")
                .map(str::to_owned)
        })
    };
    let vision = mef(GraphRole::Vision).ok_or("the pipeline artifact has no vision graph")??;
    let preprocess = mef(GraphRole::VisionPreprocess).transpose()?;
    let layout_key = (artifact.vision.as_ref())
        .map(|vision| format!("vision_config.json sha256 {}", vision.sha256))
        .ok_or("the pipeline artifact has no vision_config.json")?;
    digest(
        Some(&layout_key),
        None,
        hidden,
        &vision,
        preprocess.as_deref(),
        weights_path,
    )
}

fn digest(
    layout_key: Option<&str>,
    default_layout: Option<&str>,
    hidden: usize,
    mef: &str,
    preprocess_mef: Option<&str>,
    weights_path: &Path,
) -> Result<[u8; 32], Error> {
    let layout_key = layout_key
        .or(default_layout)
        .ok_or("model has no multimodal layout profile")?;
    Ok(vision_compat_digest(
        layout_key,
        hidden,
        mef,
        preprocess_mef,
        checkpoint_dir(weights_path),
    )?)
}

/// The vision graph `path` names and its compat digest. Hashes the MEFs and
/// the checkpoint's files, which takes seconds, so call it off any async
/// worker.
///
/// # Errors
/// As [`vision_graph`] and [`compat_digest`].
pub fn vision_identity(
    path: &str,
    mode: Preprocess,
    hidden: usize,
    default_layout: Option<&str>,
    weights_path: &Path,
) -> Result<(VisionGraph, [u8; 32]), Error> {
    let graph = vision_graph(path, mode)?;
    let compat = compat_digest(&graph, hidden, default_layout, weights_path)?;
    Ok((graph, compat))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use engine_core::pipeline_artifact::test_support;

    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "vision-identity-{}-{name}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A checkpoint directory and a bare vision MEF inside it.
    fn bare(name: &str) -> (PathBuf, String) {
        let dir = scratch(name);
        std::fs::write(dir.join("config.json"), br#"{"hidden_size": 8}"#).unwrap();
        let mef = dir.join("vision.mef");
        std::fs::write(&mef, b"tower").unwrap();
        (dir, mef.to_string_lossy().into_owned())
    }

    #[test]
    fn a_bare_mef_takes_the_profile_key_and_rust_preprocessing() {
        let (checkpoint, mef) = bare("bare");
        for mode in [Preprocess::Graph, Preprocess::Rust] {
            let (graph, compat) =
                vision_identity(&mef, mode, 8, Some("minimax-m3"), &checkpoint).unwrap();
            assert_eq!(graph.mef, mef);
            assert!(graph.layout_key.is_none());
            assert!(graph.plan.is_none());
            assert_eq!(graph.preprocess_mef(), None);
            assert_eq!(
                compat,
                vision_compat_digest("minimax-m3", 8, &mef, None, &checkpoint).unwrap()
            );
        }
        let error = vision_identity(&mef, Preprocess::Rust, 8, None, &checkpoint)
            .err()
            .unwrap();
        assert!(error.to_string().contains("layout profile"), "{error}");
    }

    /// The `vision_config.json` MAX exports for MiniMax-M3, as its snapshot
    /// records it.
    fn exported_m3_vision_config() -> serde_json::Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../max/tests/tests/pipelines/testdata/minimax_m3_vision_metadata.json");
        let all: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        all["minimax_m3"].clone()
    }

    #[test]
    fn an_artifact_takes_its_vision_config_key_and_vision_graph() {
        let (checkpoint, _) = bare("artifact-checkpoint");
        let dir = test_support::write_artifact(
            &test_support::temp_artifact("vision-identity"),
            &[("decoder", b"decoder mef"), ("vision", b"vision mef")],
            &serde_json::json!({}),
        );
        test_support::write_vision_config(&dir, &exported_m3_vision_config());
        let artifact = PipelineArtifact::load(&dir).unwrap();
        let sha = artifact.vision.as_ref().unwrap().sha256.clone();
        let path = dir.to_str().unwrap();
        let (graph, compat) =
            vision_identity(path, Preprocess::Rust, 8, Some("minimax-m3"), &checkpoint).unwrap();
        let key = format!("vision_config.json sha256 {sha}");
        assert_eq!(graph.layout_key.as_deref(), Some(key.as_str()));
        assert_eq!(
            Path::new(&graph.mef),
            artifact.graph(GraphRole::Vision).unwrap().mef_path
        );
        assert_eq!(
            compat,
            vision_compat_digest(&key, 8, &graph.mef, None, &checkpoint).unwrap()
        );
        assert_ne!(
            compat,
            vision_compat_digest("minimax-m3", 8, &graph.mef, None, &checkpoint).unwrap()
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// An encoder can boot from a pipeline artifact's vision graph, which
    /// its first stage runs: the same files give the digest a whole-decoder
    /// artifact's do, so a stage and an encoder agree whichever they load.
    #[test]
    fn a_pipeline_artifact_gives_the_whole_decoders_digest() {
        use engine_core::pipeline_artifact::ARTIFACT_FILE;

        let (checkpoint, _) = bare("pipeline-checkpoint");
        let graphs: [(&str, &[u8]); 2] = [("decoder", b"decoder mef"), ("vision", b"vision mef")];
        let whole = test_support::write_artifact(
            &test_support::temp_artifact("vision-identity-whole"),
            &graphs,
            &serde_json::json!({}),
        );
        let mut engine_config = test_support::engine_config();
        engine_config["pipeline_partition"] = serde_json::json!([16, 16]);
        let mha = test_support::mha_cache;
        let staged = test_support::write_artifact(
            &test_support::temp_artifact("vision-identity-staged"),
            &graphs,
            &serde_json::json!({
                "engine_config": engine_config,
                "kv_cache": {"page_size": 128, "stage_caches": [[mha("", 16)], [mha("", 16)]]},
            }),
        );
        let file = staged.join(ARTIFACT_FILE);
        let mut sections: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
        let decoder = sections["model"]["decoder"].take();
        sections["model"]["decoder"] = serde_json::json!([decoder.clone(), decoder]);
        std::fs::write(&file, sections.to_string()).unwrap();
        let names = [ARTIFACT_FILE, "decoder/model.mef", "vision/model.mef"].map(str::to_owned);
        test_support::write_metadata(&staged, &names);
        for dir in [&whole, &staged] {
            test_support::write_vision_config(dir, &exported_m3_vision_config());
        }
        assert!(PipelineArtifact::load(&staged).is_err());
        let identity = |dir: &Path| {
            vision_identity(
                dir.to_str().unwrap(),
                Preprocess::Rust,
                8,
                None,
                &checkpoint,
            )
            .unwrap()
        };
        let (graph, compat) = identity(&staged);
        assert_eq!(graph.mef, staged.join("vision/model.mef").to_str().unwrap());
        assert_eq!(compat, identity(&whole).1);
        // With no vision_preprocess graph, the graph and Rust paths agree.
        let loaded = PipelineArtifact::load_pipeline(&staged).unwrap();
        assert_eq!(
            artifact_compat_digest(&loaded, 8, &checkpoint).unwrap(),
            compat
        );
        let _ = std::fs::remove_dir_all(whole);
        let _ = std::fs::remove_dir_all(staged);
    }

    #[test]
    fn graph_and_rust_preprocessing_give_different_digests() {
        // A real `vision_preprocess` graph needs the CPU test MEFs, and the
        // digest reads only its MEF, so this checks what `compat_digest`
        // folds in for each mode.
        let (checkpoint, mef) = bare("preprocess");
        let preprocess = checkpoint.join("vision_preprocess.mef");
        std::fs::write(&preprocess, b"preprocess graph").unwrap();
        let key = Some("vision_config.json sha256 ab");
        let by_graph = digest(
            key,
            None,
            8,
            &mef,
            Some(preprocess.to_str().unwrap()),
            &checkpoint,
        )
        .unwrap();
        let rust = VisionGraph {
            mef: mef.clone(),
            plan: None,
            preprocess: None,
            layout_key: key.map(str::to_owned),
        };
        let by_rust = compat_digest(&rust, 8, Some("minimax-m3"), &checkpoint).unwrap();
        assert_eq!(
            by_rust,
            digest(key, None, 8, &mef, None, &checkpoint).unwrap()
        );
        assert_ne!(by_rust, by_graph);
    }

    #[test]
    fn the_same_files_in_two_directories_give_the_same_digest() {
        let (a, mef_a) = bare("copy-a");
        let (b, mef_b) = bare("copy-b");
        let digest = |mef: &str, checkpoint: &Path| {
            vision_identity(mef, Preprocess::Rust, 8, Some("minimax-m3"), checkpoint)
                .unwrap()
                .1
        };
        assert_eq!(digest(&mef_a, &a), digest(&mef_b, &b));
        // A file inside the checkpoint names it as well as the directory.
        assert_eq!(digest(&mef_a, &a), digest(&mef_a, &a.join("config.json")));
        std::fs::write(b.join("config.json"), br#"{"hidden_size": 9}"#).unwrap();
        assert_ne!(digest(&mef_a, &a), digest(&mef_b, &b));
    }
}
