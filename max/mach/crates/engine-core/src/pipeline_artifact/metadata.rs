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
pub const ARTIFACT_VERSION: u32 = 7;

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
    /// The settings `max export` ran with. The engine reads them only for
    /// the key of its dKV share ([`Self::export_inputs_share_key`]).
    #[serde(default)]
    pub export_inputs: Option<serde_json::Value>,
}

/// The export input that names one expert parallel node, which only picks the
/// experts the node's graphs hold.
const EP_NODE_ID: [&str; 3] = ["pipeline", "runtime", "ep_node_id"];

impl ArtifactMetadata {
    /// [`Self::export_inputs`] as text in a fixed order, for
    /// `PipelineArtifact::kv_share_digest`: one `path=value` line per leaf,
    /// sorted by path, each key and value as compact JSON. It leaves out
    /// [`EP_NODE_ID`], so the exports of one model for different expert
    /// parallel nodes agree. Paths such as the model path stay in: the nodes
    /// of one export job record the same ones, and a path that differs only
    /// stops two engines sharing, which is the safe direction.
    pub(super) fn export_inputs_share_key(&self) -> String {
        let Some(inputs) = &self.export_inputs else {
            return "export_inputs=-\n".to_owned();
        };
        let mut leaves = BTreeMap::new();
        flatten(inputs, &mut Vec::new(), &mut leaves);
        let mut key = String::new();
        for (path, value) in leaves {
            key.push_str(&path);
            key.push('=');
            key.push_str(&value);
            key.push('\n');
        }
        key
    }
}

/// Adds each leaf of `value` under `path` to `leaves`, keyed by its path of
/// JSON-quoted keys and array indexes joined by `.`, which no key can
/// collide with. An empty object or array is a leaf.
fn flatten(
    value: &serde_json::Value,
    path: &mut Vec<String>,
    leaves: &mut BTreeMap<String, String>,
) {
    match value {
        serde_json::Value::Object(map) if !map.is_empty() => {
            for (name, child) in map {
                path.push(quoted(name));
                let ep_node_id = path.len() == EP_NODE_ID.len()
                    && path
                        .iter()
                        .zip(EP_NODE_ID)
                        .all(|(key, id)| *key == quoted(id));
                if !ep_node_id {
                    flatten(child, path, leaves);
                }
                path.pop();
            }
        }
        serde_json::Value::Array(items) if !items.is_empty() => {
            for (index, child) in items.iter().enumerate() {
                path.push(index.to_string());
                flatten(child, path, leaves);
                path.pop();
            }
        }
        leaf => {
            leaves.insert(path.join("."), leaf.to_string());
        }
    }
}

fn quoted(key: &str) -> String {
    serde_json::Value::from(key).to_string()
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

    /// The share key writes every export input in path order, whatever order
    /// the JSON holds them in, except the expert parallel node's id.
    #[test]
    fn the_export_inputs_share_key_leaves_out_only_the_node() {
        let key = |inputs: serde_json::Value| {
            metadata(&serde_json::json!({"export_inputs": inputs})).export_inputs_share_key()
        };
        assert_eq!(
            key(serde_json::json!({
                "pipeline": {
                    "runtime": {"ep_node_id": 3, "devices": ["gpu:0", "gpu:1"]},
                    "model": {"ep_node_id": 3, "quantization_encoding": null},
                },
                "partition": [],
            })),
            "\"partition\"=[]\n\
             \"pipeline\".\"model\".\"ep_node_id\"=3\n\
             \"pipeline\".\"model\".\"quantization_encoding\"=null\n\
             \"pipeline\".\"runtime\".\"devices\".0=\"gpu:0\"\n\
             \"pipeline\".\"runtime\".\"devices\".1=\"gpu:1\"\n"
        );
        assert_eq!(
            metadata(&serde_json::json!({})).export_inputs_share_key(),
            "export_inputs=-\n"
        );
    }
}
