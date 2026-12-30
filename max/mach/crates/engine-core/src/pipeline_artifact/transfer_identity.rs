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
//! The model id two engines serving pipeline artifacts key their KV hand-off
//! on, read from the artifact alone so it never depends on a `--model-id` or
//! the model registry.

use std::fmt::Write as _;

use super::PipelineArtifact;

/// The prefix of every artifact hand-off model id. A registry boot keys its
/// hand-off on the bare model name, so an artifact leg and a registry leg
/// never pair, even when both serve the same repo.
pub const ARTIFACT_MODEL_PREFIX: &str = "artifact/v1";

impl PipelineArtifact {
    /// The decode context parallelism `(size, interleave)` the artifact's
    /// pages are laid out under, which a hand-off keys on.
    #[must_use]
    pub fn transfer_dcp(&self) -> (usize, usize) {
        let parallel = &self.engine_config.parallel;
        (parallel.dcp, parallel.dcp_interleave)
    }

    /// The model id this artifact's hand-off compat digest folds in: every
    /// recorded model source pinned to its revision, and the MAX version
    /// that exported it. It names no graph, so a V2 and a `ModuleV3` export of
    /// one checkpoint by one MAX build agree.
    ///
    /// # Errors
    /// When the export recorded no model source.
    pub fn transfer_model_id(&self) -> Result<String, String> {
        let metadata = &self.metadata;
        if metadata.model_sources.is_empty() {
            return Err(format!(
                "{}: metadata.json records no model source, so the artifact has no \
                 identity to hand KV off under; re-export it",
                self.dir.display()
            ));
        }
        let mut model = ARTIFACT_MODEL_PREFIX.to_owned();
        for source in &metadata.model_sources {
            let _ = write!(model, ";{}@{}", source.repo_id, source.revision);
            if let Some(path) = &source.path {
                let _ = write!(model, ":{path}");
            }
        }
        let _ = write!(model, ";max={}", metadata.max_version);
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::{
        super::{
            METADATA_FILE,
            test_support::{graphs, temp_artifact, write_artifact},
        },
        *,
    };

    fn model_id(dir: &Path) -> String {
        PipelineArtifact::load(dir)
            .expect("load artifact")
            .transfer_model_id()
            .expect("model id")
    }

    /// Applies `edit` to `metadata.json`, whose `files` stay valid because
    /// no hashed file changes.
    fn edit_metadata(dir: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
        let path = dir.join(METADATA_FILE);
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read metadata"))
                .expect("parse metadata");
        edit(&mut metadata);
        std::fs::write(&path, metadata.to_string()).expect("write metadata");
    }

    fn artifact(name: &str, graphs: &[(&str, &[u8])]) -> PathBuf {
        write_artifact(&temp_artifact(name), graphs, &serde_json::json!({}))
    }

    #[test]
    fn one_export_has_one_model_id() {
        let dir = artifact("identity-stable", &graphs());
        let first = model_id(&dir);
        assert_eq!(first, model_id(&dir));
        assert_eq!(
            first,
            format!(
                "artifact/v1;google/gemma-4-31B-it@{};max=26.7.0",
                "a".repeat(40)
            )
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn the_model_id_never_equals_a_registry_name() {
        let dir = artifact("identity-namespace", &graphs());
        let model = model_id(&dir);
        assert!(model.starts_with("artifact/"), "{model}");
        assert_ne!(model, "google/gemma-4-31B-it");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn a_source_path_is_part_of_the_model_id() {
        let dir = artifact("identity-path", &graphs());
        edit_metadata(&dir, |m| {
            m["model_sources"][0]["path"] = "tokenizer.json".into();
        });
        let model = model_id(&dir);
        assert!(model.ends_with(":tokenizer.json;max=26.7.0"), "{model}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn a_new_revision_or_max_build_changes_the_model_id() {
        let dir = artifact("identity-provenance", &graphs());
        let base = model_id(&dir);

        edit_metadata(&dir, |m| {
            m["model_sources"][0]["revision"] = "b".repeat(40).into();
        });
        assert_ne!(model_id(&dir), base);

        edit_metadata(&dir, |m| {
            m["model_sources"][0]["revision"] = "a".repeat(40).into();
            m["max_version"] = "26.8.0".into();
        });
        assert_ne!(model_id(&dir), base);
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// Graph bytes are left out on purpose: a V2 and a `ModuleV3` export of
    /// one checkpoint compile different graphs and must still pair.
    #[test]
    fn other_graphs_keep_the_model_id() {
        let first = artifact("identity-graphs-a", &graphs());
        let second = artifact(
            "identity-graphs-b",
            &[
                ("decoder", b"recompiled decoder mef"),
                ("vision", b"vision mef"),
            ],
        );
        assert_eq!(model_id(&first), model_id(&second));
        for dir in [first, second] {
            std::fs::remove_dir_all(&dir).expect("remove artifact");
        }
    }

    #[test]
    fn an_export_without_model_sources_has_no_model_id() {
        let dir = artifact("identity-no-sources", &graphs());
        edit_metadata(&dir, |m| m["model_sources"] = serde_json::json!([]));
        let err = PipelineArtifact::load(&dir)
            .expect("load artifact")
            .transfer_model_id()
            .expect_err("no sources must refuse");
        assert!(err.contains("no model source"), "{err}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }
}
