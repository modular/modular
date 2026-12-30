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
//! The served checkpoints, checked against the census of the ones the
//! artifact was exported from before anything loads. The artifact binds
//! weights by name, so without this a checkpoint that drifted (a tensor gone,
//! a dtype or shape changed) boots and fails late or serves garbage.
//!
//! Only the safetensors headers are read: the files are mapped, not paged in.

use engine_core::{
    pipeline_artifact::{CheckpointRole, WeightCensus},
    safetensors::WeightLoader,
};
use tracing::{info, warn};

/// How many unrecorded tensors a warning names.
const NAMED: usize = 5;

/// Checks the target checkpoint at `weights_path`, and the draft's at
/// `draft_weights_path`, against `census`. Without a draft path the draft
/// census is checked against `weights_path`, where `Model::load` then reads
/// the draft. An artifact exported before the census (`None`) serves
/// unchecked, with a warning.
///
/// # Errors
/// A checkpoint whose headers do not read, or that lacks a recorded tensor
/// or holds one at another dtype or shape; the message names the first
/// differing tensors.
pub(crate) fn check(
    census: Option<&WeightCensus>,
    weights_path: &str,
    draft_weights_path: Option<&str>,
) -> Result<(), String> {
    let Some(census) = census else {
        warn!(
            "the artifact records no weight census (it predates one), so the checkpoint \
             is not checked against the one it was exported from; re-export it to check"
        );
        return Ok(());
    };
    for (role, recorded) in census.checkpoints() {
        let path = match role {
            CheckpointRole::Target => weights_path,
            CheckpointRole::Draft => draft_weights_path.unwrap_or(weights_path),
        };
        let served = WeightLoader::load(path, str::to_owned)
            .map_err(|e| format!("cannot read the {} checkpoint {path}: {e}", role.as_str()))?;
        let diff = recorded.compare(
            served
                .iter_with_metadata()
                .map(|(_, name, entry)| (name, entry.dtype.as_str(), entry.shape.as_slice())),
        );
        if let Some(why) = diff.refusal() {
            return Err(format!(
                "the {} checkpoint {path} is not the one the artifact was exported from \
                 (census sha256 {}): {why}. Serve the exported checkpoint, or re-export the \
                 artifact from this one",
                role.as_str(),
                recorded.sha256()
            ));
        }
        if !diff.extra.is_empty() {
            warn!(
                checkpoint = role.as_str(),
                path,
                count = diff.extra.len(),
                first = ?&diff.extra[..diff.extra.len().min(NAMED)],
                "the checkpoint holds tensors the artifact's export did not see; \
                 the graphs bind none of them"
            );
        }
        info!(
            checkpoint = role.as_str(),
            path,
            tensors = recorded.len(),
            sha256 = recorded.sha256(),
            "the checkpoint matches the artifact's weight census"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use engine_core::pipeline_artifact::{
        PipelineArtifact,
        test_support::{temp_artifact, write_artifact_with_census},
    };

    use super::*;

    const TARGET: &[(&str, &str, &[usize])] = &[
        ("model.embed_tokens.weight", "BF16", &[8, 4]),
        ("model.norm.weight", "BF16", &[4]),
        ("model.layers.0.mlp.gate_proj.weight", "F8_E4M3", &[4, 4]),
    ];

    /// Writes a one-file safetensors checkpoint of zero-filled `tensors` in
    /// `dir`.
    fn write_checkpoint(dir: &Path, tensors: &[(&str, &str, &[usize])]) {
        std::fs::create_dir_all(dir).expect("create the checkpoint dir");
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape) in tensors {
            let width = match *dtype {
                "F8_E4M3" => 1,
                "BF16" | "F16" => 2,
                _ => 4,
            };
            let bytes = shape.iter().product::<usize>() * width;
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes],
                }),
            );
            offset += bytes;
        }
        let header = serde_json::to_vec(&header).expect("encode the header");
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header);
        file.resize(file.len() + offset, 0);
        std::fs::write(dir.join("model.safetensors"), file).expect("write the checkpoint");
    }

    /// The artifact's census of the `TARGET` checkpoint, and the served
    /// checkpoint `served` writes, checked; the refusal on a mismatch.
    fn check_served(test: &str, served: &[(&str, &str, &[usize])]) -> Result<(), String> {
        let dir = write_artifact_with_census(&temp_artifact(test), &[("target", TARGET)]);
        let artifact = PipelineArtifact::load(&dir).expect("load the artifact");
        std::fs::remove_dir_all(&dir).expect("remove the artifact");
        let weights = temp_artifact(&format!("{test}-weights"));
        write_checkpoint(&weights, served);
        let checked = check(
            artifact.weight_census.as_ref(),
            weights.to_str().expect("utf-8 path"),
            None,
        );
        std::fs::remove_dir_all(&weights).expect("remove the checkpoint");
        checked
    }

    #[test]
    fn the_exported_checkpoint_serves() {
        check_served("census-match", TARGET).expect("the exported checkpoint serves");
        // A tensor the export did not see is skipped by the graphs.
        let extra = [("lm_head.weight", "BF16", &[8, 4][..])];
        let served: Vec<_> = TARGET.iter().copied().chain(extra).collect();
        check_served("census-extra", &served).expect("an extra tensor serves");
    }

    #[test]
    fn a_checkpoint_missing_a_tensor_is_refused() {
        let why = check_served("census-missing", &TARGET[..2]).expect_err("a missing tensor");
        assert!(
            why.contains("not the one the artifact was exported from"),
            "{why}"
        );
        assert!(
            why.contains("\"model.layers.0.mlp.gate_proj.weight\" is missing"),
            "{why}"
        );
    }

    #[test]
    fn a_checkpoint_whose_tensor_drifted_is_refused() {
        let served = [
            ("model.embed_tokens.weight", "BF16", &[16, 4][..]),
            ("model.norm.weight", "F16", &[4]),
            ("model.layers.0.mlp.gate_proj.weight", "F8_E4M3", &[4, 4]),
        ];
        let why = check_served("census-drift", &served).expect_err("a drifted tensor");
        assert!(
            why.contains(
                "\"model.embed_tokens.weight\" was exported as BF16 [8, 4] but is BF16 [16, 4]"
            ),
            "{why}"
        );
        assert!(
            why.contains("\"model.norm.weight\" was exported as BF16 [4] but is F16 [4]"),
            "{why}"
        );
    }

    /// An artifact exported before the census serves any checkpoint, without
    /// reading it.
    #[test]
    fn an_artifact_without_a_census_serves_unchecked() {
        check(None, "/no/such/checkpoint", None).expect("no census, no check");
    }

    /// A draft census is checked against the draft checkpoint the flags name,
    /// and against the target's, which `Model::load` then reads the draft
    /// from, when they name none.
    #[test]
    fn a_draft_census_checks_the_named_draft() {
        let draft: &[(&str, &str, &[usize])] = &[("fc.weight", "BF16", &[4, 4])];
        let dir = write_artifact_with_census(
            &temp_artifact("census-draft"),
            &[("target", TARGET), ("draft", draft)],
        );
        let artifact = PipelineArtifact::load(&dir).expect("load the artifact");
        std::fs::remove_dir_all(&dir).expect("remove the artifact");
        let target = temp_artifact("census-draft-target");
        write_checkpoint(&target, TARGET);
        let target_path = target.to_str().expect("utf-8 path");
        let census = artifact.weight_census.as_ref();
        let drafter = temp_artifact("census-draft-drafter");
        write_checkpoint(&drafter, draft);
        let drafter_path = drafter.to_str().expect("utf-8 path");
        check(census, target_path, Some(drafter_path)).expect("the exported draft serves");
        for named in [Some(target_path), None] {
            let why = check(census, target_path, named).expect_err("the target is not the draft");
            assert!(why.contains("the draft checkpoint"), "{why}");
            assert!(why.contains("\"fc.weight\" is missing"), "{why}");
        }
        std::fs::remove_dir_all(&target).expect("remove the checkpoint");
        std::fs::remove_dir_all(&drafter).expect("remove the draft checkpoint");
    }
}
