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
//! `metadata.json`: the artifact's provenance, and the sha256 of every other
//! file.

use std::collections::BTreeMap;

use serde::Deserialize;

/// A Hugging Face repo, or a file in one, pinned to a revision.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HuggingFaceRef {
    pub repo_id: String,
    pub revision: String,
    pub path: Option<String>,
}

/// The host that ran the export. Informational: the compiled graphs may
/// target a different accelerator.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportHost {
    pub system: String,
    pub machine: String,
}

/// The artifact format version this engine reads, MAX's `ARTIFACT_VERSION`.
/// The format is not read compatibly: an artifact of another version is
/// re-exported.
pub const ARTIFACT_VERSION: u32 = 6;

/// The contents of `metadata.json`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactMetadata {
    /// The format version; the load refuses any but [`ARTIFACT_VERSION`].
    pub artifact_version: u32,
    pub model_sources: Vec<HuggingFaceRef>,
    pub max_version: String,
    pub export_time: String,
    pub host: ExportHost,
    /// sha256 of every file in the artifact except `metadata.json`, keyed by
    /// path relative to the artifact directory.
    pub files: BTreeMap<String, String>,
    /// The settings `max export` ran with. The engine ignores them.
    #[serde(default)]
    pub export_inputs: Option<serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metadata(extra: &serde_json::Value) -> ArtifactMetadata {
        let mut value = serde_json::json!({
            "artifact_version": ARTIFACT_VERSION,
            "model_sources": [],
            "max_version": "26.8.0",
            "export_time": "2026-12-05T00:00:00+00:00",
            "host": {"system": "Linux", "machine": "x86_64"},
            "files": {},
        });
        value
            .as_object_mut()
            .expect("an object")
            .extend(extra.as_object().expect("an object").clone());
        serde_json::from_value(value).expect("parse metadata")
    }

    #[test]
    fn export_inputs_are_optional() {
        let inputs = serde_json::json!({"pipeline": {"max_length": 128}});
        let recorded = metadata(&serde_json::json!({"export_inputs": inputs}));
        assert_eq!(recorded.export_inputs, Some(inputs));
        assert_eq!(
            metadata(&serde_json::json!({"export_inputs": null})).export_inputs,
            None
        );
        assert_eq!(metadata(&serde_json::json!({})).export_inputs, None);
    }
}
