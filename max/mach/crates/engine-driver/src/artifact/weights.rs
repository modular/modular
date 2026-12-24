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
//! Where a graph's weights come from: the checkpoint, or, under
//! `MACH_SYNTHETIC_WEIGHTS=<seed>`, random weights in its place, named and
//! shaped as the artifact's weight census and weight transform say the
//! checkpoint's would be.

use std::time::Instant;

use engine_core::{
    pipeline_artifact::{Adapted, CheckpointRole, GraphRole, PipelineArtifact, WeightTransform},
    safetensors::{SyntheticWeight, WeightLoader},
};
use tracing::info;

/// The seed `MACH_SYNTHETIC_WEIGHTS` names, if it is set.
///
/// # Errors
/// A value that is not a `u64`.
pub(crate) fn synthetic_seed() -> Result<Option<u64>, String> {
    std::env::var("MACH_SYNTHETIC_WEIGHTS")
        .ok()
        .map(|s| {
            s.parse()
                .map_err(|e| format!("MACH_SYNTHETIC_WEIGHTS={s}: {e}"))
        })
        .transpose()
}

/// The weights of `role`'s `checkpoint`, named by `naming`.
pub(crate) fn load(
    artifact: &PipelineArtifact,
    role: GraphRole,
    checkpoint: CheckpointRole,
    path: &str,
    naming: &WeightTransform,
) -> Result<WeightLoader, String> {
    let Some(seed) = synthetic_seed()? else {
        return WeightLoader::load_with_transform(path, naming)
            .map_err(|e| format!("cannot load the {} weights in {path}: {e}", role.as_str()));
    };
    let table = table(artifact, checkpoint, naming)?;
    let started = Instant::now();
    let loader = WeightLoader::synthetic(&table, seed)
        .map_err(|e| format!("synthetic {} weights: {e}", role.as_str()))?;
    info!(
        role = role.as_str(),
        checkpoint = checkpoint.as_str(),
        tensors = table.len(),
        secs = started.elapsed().as_secs_f64(),
        "synthetic weights generated"
    );
    Ok(loader)
}

/// What `naming` makes of `checkpoint`'s census, as
/// `WeightLoader::load_with_transform` makes it of the checkpoint's headers.
/// A draft with no census of its own was recorded in the target's, whose
/// files `Model::load` then reads it from.
fn table(
    artifact: &PipelineArtifact,
    checkpoint: CheckpointRole,
    naming: &WeightTransform,
) -> Result<Vec<SyntheticWeight>, String> {
    let census = artifact.weight_census.as_ref().ok_or(
        "synthetic weights need the artifact's weight census, which an export before it \
         lacks: re-export the artifact",
    )?;
    let tensors = census
        .checkpoint(checkpoint)
        .or_else(|| census.checkpoint(CheckpointRole::Target))
        .ok_or_else(|| {
            format!(
                "the weight census records no {} checkpoint",
                checkpoint.as_str()
            )
        })?;
    Ok(tensors
        .tensors()
        .filter_map(|(name, record)| match naming.adapt(name, &record.dtype) {
            Adapted::Weight { name, dtype } => Some(SyntheticWeight {
                name,
                dtype: dtype.unwrap_or(&record.dtype).to_owned(),
                shape: record.shape.clone(),
            }),
            Adapted::Ignored { .. } => None,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use engine_core::pipeline_artifact::test_support::{temp_artifact, write_artifact_with_census};

    use super::*;

    /// The table is what the transform makes of the census: renamed,
    /// bitcast, ignored, shapes kept; a draft without a census of its own
    /// reads the target's.
    #[test]
    fn the_table_is_the_census_through_the_transform() {
        let census: &[(&str, &str, &[usize])] = &[
            ("model.w", "BF16", &[4, 2]),
            ("model.w_scale", "U8", &[4]),
            ("mtp.w", "BF16", &[2]),
        ];
        let dir =
            write_artifact_with_census(&temp_artifact("synthetic-table"), &[("target", census)]);
        let artifact = PipelineArtifact::load(&dir).expect("load the artifact");
        std::fs::remove_dir_all(&dir).expect("remove the artifact");
        let naming: WeightTransform = serde_json::from_str(
            r#"{"rules": [
                {"rule": "Ignore", "pattern": "^mtp\\.", "reason": "draft"},
                {"rule": "WeightRenaming", "pattern": "^model\\.", "replacement": ""},
                {"rule": "Bitcast", "pattern": "_scale$", "src": "uint8", "dst": "float8_e8m0fnu"}
            ]}"#,
        )
        .expect("a transform");
        let rows = |checkpoint| {
            table(&artifact, checkpoint, &naming)
                .expect("a table")
                .into_iter()
                .map(|w| (w.name, w.dtype, w.shape))
                .collect::<Vec<_>>()
        };
        let want = vec![
            ("w".to_owned(), "BF16".to_owned(), vec![4, 2]),
            ("w_scale".to_owned(), "F8_E8M0".to_owned(), vec![4]),
        ];
        assert_eq!(rows(CheckpointRole::Target), want);
        assert_eq!(rows(CheckpointRole::Draft), want);
    }

    #[test]
    fn an_artifact_without_a_census_is_refused() {
        let dir = write_artifact_with_census(&temp_artifact("synthetic-no-census"), &[]);
        let artifact = PipelineArtifact::load(&dir).expect("load the artifact");
        std::fs::remove_dir_all(&dir).expect("remove the artifact");
        let naming: WeightTransform =
            serde_json::from_str(r#"{"rules": []}"#).expect("a transform");
        let err = table(&artifact, CheckpointRole::Target, &naming).expect_err("refused");
        assert!(err.contains("weight census"), "{err}");
    }
}
