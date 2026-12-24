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
//! The `format_spec` section: the checkpoint's `FormatSpec` document.

use std::path::{Path, PathBuf};

use serde::Deserialize;

use super::{ArtifactMetadata, METADATA_FILE, model::FileRef};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FormatSpecSection {
    document: FileRef,
}

/// The `format_spec` section's document; none without the section.
pub(super) fn read_document(
    dir: &Path,
    metadata: &ArtifactMetadata,
    section: Option<serde_json::Value>,
) -> Result<Option<PathBuf>, String> {
    let Some(section) = section else {
        return Ok(None);
    };
    let section: FormatSpecSection = serde_json::from_value(section)
        .map_err(|e| format!("{}: malformed format_spec section: {e}", dir.display()))?;
    if !metadata.files.contains_key(&section.document.file) {
        return Err(format!(
            "{}: the format spec {} is not listed in {METADATA_FILE}, so its hash is not bound",
            dir.display(),
            section.document.file
        ));
    }
    Ok(Some(dir.join(&section.document.file)))
}

#[cfg(test)]
mod tests {
    use super::super::{
        ARTIFACT_FILE, PipelineArtifact,
        test_support::{graphs, temp_artifact, write_artifact, write_metadata},
    };

    #[test]
    fn loads_the_format_spec_document() {
        let section = serde_json::json!({
            "format_spec": {"document": {"$file": "format_spec.json"}},
        });
        let dir = write_artifact(&temp_artifact("format-spec"), &graphs(), &section);
        assert!(
            PipelineArtifact::load(&dir).is_err(),
            "an unbound document must refuse"
        );

        std::fs::write(dir.join("format_spec.json"), "{}").expect("write format spec");
        let mut names: Vec<String> = ["decoder/model.mef", "sampler/model.mef"]
            .map(String::from)
            .to_vec();
        names.extend([ARTIFACT_FILE.to_string(), "format_spec.json".to_string()]);
        write_metadata(&dir, &names);
        let artifact = PipelineArtifact::load(&dir).expect("load artifact");
        assert_eq!(artifact.format_spec, Some(dir.join("format_spec.json")));
        std::fs::remove_dir_all(&dir).expect("remove artifact");

        let dir = write_artifact(
            &temp_artifact("no-format-spec"),
            &graphs(),
            &serde_json::json!({}),
        );
        assert_eq!(
            PipelineArtifact::load(&dir).expect("load").format_spec,
            None
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }
}
