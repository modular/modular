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
//! The compat digest that names the vision graph a process runs.
//!
//! `mach-encoder` and an engine that pulls its rows must compute the digest
//! from the same inputs in the same way, or every pull is refused as
//! incompatible; sharing this code is what keeps the two from drifting.

use std::path::Path;

use engine_core::{
    pipeline_artifact::{GraphRole, PipelineArtifact, VisionMetadata},
    vision_compat::{checkpoint_dir, vision_compat_digest},
};

/// The error type of this module's fallible calls.
pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// The compat digest's layout key for an artifact whose `vision_config.json`
/// is `vision`, as the engine computes it.
#[must_use]
pub fn layout_key(vision: &VisionMetadata) -> String {
    format!("vision_config.json sha256 {}", vision.sha256)
}

/// The compat digest of the vision graph at `mef`, whose images the
/// `preprocess_mef` graph preprocesses, laid out by `layout_key`, for a model
/// of `hidden` columns whose checkpoint `weights_path` names.
///
/// # Errors
/// A MEF or checkpoint file that cannot be read.
pub fn compat_digest(
    layout_key: &str,
    hidden: usize,
    mef: &str,
    preprocess_mef: Option<&str>,
    weights_path: &Path,
) -> Result<[u8; 32], Error> {
    Ok(vision_compat_digest(
        layout_key,
        hidden,
        mef,
        preprocess_mef,
        checkpoint_dir(weights_path),
    )?)
}

/// The compat digest of `artifact`'s vision graph for a model of `hidden`
/// columns whose checkpoint `weights_path` names, with images preprocessed
/// by its `vision_preprocess` graph: what an encoder that boots from the
/// artifact computes, without loading the graph.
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
        .map(layout_key)
        .ok_or("the pipeline artifact has no vision_config.json")?;
    compat_digest(
        &layout_key,
        hidden,
        &vision,
        preprocess.as_deref(),
        weights_path,
    )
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

    /// A checkpoint directory and a vision MEF inside it.
    fn checkpoint(name: &str) -> (PathBuf, String) {
        let dir = scratch(name);
        std::fs::write(dir.join("config.json"), br#"{"hidden_size": 8}"#).unwrap();
        let mef = dir.join("vision.mef");
        std::fs::write(&mef, b"tower").unwrap();
        (dir, mef.to_string_lossy().into_owned())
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
        let (checkpoint, _) = checkpoint("artifact-checkpoint");
        let dir = test_support::write_artifact(
            &test_support::temp_artifact("vision-identity"),
            &[("decoder", b"decoder mef"), ("vision", b"vision mef")],
            &serde_json::json!({}),
        );
        test_support::write_vision_config(&dir, &exported_m3_vision_config());
        let artifact = PipelineArtifact::load(&dir).unwrap();
        let sha = artifact.vision.as_ref().unwrap().sha256.clone();
        let key = format!("vision_config.json sha256 {sha}");
        assert_eq!(layout_key(artifact.vision.as_ref().unwrap()), key);
        let mef = artifact.graph(GraphRole::Vision).unwrap().mef_path.clone();
        let mef = mef.to_str().unwrap();
        let compat = artifact_compat_digest(&artifact, 8, &checkpoint).unwrap();
        assert_eq!(
            compat,
            vision_compat_digest(&key, 8, mef, None, &checkpoint).unwrap()
        );
        assert_ne!(
            compat,
            vision_compat_digest("minimax-m3", 8, mef, None, &checkpoint).unwrap()
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// An encoder can boot from a pipeline artifact's vision graph, which
    /// its first stage runs: the same files give the digest a whole-decoder
    /// artifact's do, so a stage and an encoder agree whichever they load.
    #[test]
    fn a_pipeline_artifact_gives_the_whole_decoders_digest() {
        use engine_core::pipeline_artifact::ARTIFACT_FILE;

        let (checkpoint, _) = checkpoint("pipeline-checkpoint");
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
        let loaded = PipelineArtifact::load_pipeline(&staged).unwrap();
        assert_eq!(
            artifact_compat_digest(&loaded, 8, &checkpoint).unwrap(),
            artifact_compat_digest(&PipelineArtifact::load(&whole).unwrap(), 8, &checkpoint)
                .unwrap()
        );
        let _ = std::fs::remove_dir_all(whole);
        let _ = std::fs::remove_dir_all(staged);
    }

    #[test]
    fn the_preprocess_graph_is_part_of_the_digest() {
        let (checkpoint, mef) = checkpoint("preprocess");
        let preprocess = checkpoint.join("vision_preprocess.mef");
        std::fs::write(&preprocess, b"preprocess graph").unwrap();
        let key = "vision_config.json sha256 ab";
        let digest = |preprocess| compat_digest(key, 8, &mef, preprocess, &checkpoint).unwrap();
        assert_ne!(digest(Some(preprocess.to_str().unwrap())), digest(None));
    }

    #[test]
    fn the_same_files_in_two_directories_give_the_same_digest() {
        let (a, mef_a) = checkpoint("copy-a");
        let (b, mef_b) = checkpoint("copy-b");
        let key = "vision_config.json sha256 ab";
        let digest =
            |mef: &str, checkpoint: &Path| compat_digest(key, 8, mef, None, checkpoint).unwrap();
        assert_eq!(digest(&mef_a, &a), digest(&mef_b, &b));
        // A file inside the checkpoint names it as well as the directory.
        assert_eq!(digest(&mef_a, &a), digest(&mef_a, &a.join("config.json")));
        std::fs::write(b.join("config.json"), br#"{"hidden_size": 9}"#).unwrap();
        assert_ne!(digest(&mef_a, &a), digest(&mef_b, &b));
    }
}
