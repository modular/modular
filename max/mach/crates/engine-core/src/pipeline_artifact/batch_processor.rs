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
//! The `batch_processor` section: the bound of each symbolic dim of a per-step
//! input, and which rows the decoder's head gathers.

use std::{collections::BTreeMap, path::Path};

use serde::Deserialize;

use crate::ready_batch::LogitRows;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchProcessorSection {
    dims: BTreeMap<String, i64>,
    logit_row_kind: Option<LogitRows>,
}

/// The `batch_processor` section's per-step bounds and the rows its head
/// gathers; empty without the section.
pub(super) fn read_dims(
    dir: &Path,
    section: Option<serde_json::Value>,
) -> Result<(BTreeMap<String, i64>, Option<LogitRows>), String> {
    let Some(section) = section else {
        return Ok((BTreeMap::new(), None));
    };
    let section: BatchProcessorSection = serde_json::from_value(section)
        .map_err(|e| format!("{}: malformed batch_processor section: {e}", dir.display()))?;
    if let Some((name, size)) = section.dims.iter().find(|(_, size)| **size <= 0) {
        return Err(format!(
            "{}: batch_processor.dims.{name} is {size}; a per-step bound must be positive",
            dir.display()
        ));
    }
    // A graph that gathers rows states which ones; its bounds alone cannot.
    if section.logit_row_kind.is_none() && section.dims.contains_key("logit_rows") {
        return Err(format!(
            "{}: batch_processor records a logit_rows bound but no logit_row_kind",
            dir.display()
        ));
    }
    Ok((section.dims, section.logit_row_kind))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::super::{
        PipelineArtifact,
        test_support::{graphs, temp_artifact, write_artifact},
    };
    use crate::ready_batch::LogitRows;

    #[test]
    fn reads_the_per_step_dim_bounds() {
        let dir = write_artifact(
            &temp_artifact("dims"),
            &graphs(),
            &serde_json::json!({"batch_processor": {"dims": {"total_seq_len": 16384}}}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("load artifact");
        assert_eq!(
            artifact.dims,
            BTreeMap::from([("total_seq_len".to_string(), 16384)])
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn rejects_a_bound_that_is_not_positive() {
        let dir = write_artifact(
            &temp_artifact("zero-dim"),
            &graphs(),
            &serde_json::json!({"batch_processor": {"dims": {"total_seq_len": 0}}}),
        );
        let err = PipelineArtifact::load(&dir).expect_err("a zero bound must refuse");
        assert!(
            err.contains("batch_processor.dims.total_seq_len is 0"),
            "{err}"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn rejects_a_logit_rows_bound_without_a_row_kind() {
        let dir = write_artifact(
            &temp_artifact("rows-no-kind"),
            &graphs(),
            &serde_json::json!({"batch_processor": {"dims": {"logit_rows": 16}}}),
        );
        let err = PipelineArtifact::load(&dir).expect_err("a rows bound needs its kind");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
        assert!(
            err.contains("logit_rows bound but no logit_row_kind"),
            "{err}"
        );
    }

    #[test]
    fn the_logit_row_kind_is_read() {
        let dir = write_artifact(
            &temp_artifact("row-kind"),
            &graphs(),
            &serde_json::json!({"batch_processor": {
                "dims": {"logit_rows": 16}, "logit_row_kind": "verify"
            }}),
        );
        let artifact = PipelineArtifact::load(&dir);
        std::fs::remove_dir_all(&dir).expect("remove artifact");
        assert_eq!(
            artifact.expect("load artifact").logit_row_kind,
            Some(LogitRows::Verify)
        );
    }
}
