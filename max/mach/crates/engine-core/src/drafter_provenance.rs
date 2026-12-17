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
//! What drafter a spec MEF was exported from, and the boot check that the
//! drafter on disk is still that one.
//!
//! A drafter MEF bakes its checkpoint in: the tap layer ids, the window, the V
//! scale and the sink flag come from the drafter's `config.json`, and the mask
//! embedding is a constant. Each recording drafter names its own required file
//! set (`DrafterDescriptor::drafter_files`; `DFlash2`, which registers no
//! descriptor, the const below). Upstream has changed `config.json` once
//! already between revisions, so a MEF can outlive the drafter it was built
//! from while every weight name and extent still matches. So `gen_mef` records
//! the drafter's provenance in the sidecar and Mach re-hashes the files at
//! boot; this is the Mach half.
//!
//! The record is the `drafter` object of `<mef>.input-spec.json`:
//!
//! ```json
//! "drafter": {
//!   "files": {
//!     "config.json": "<sha256>",
//!     "dflash_draft_model.safetensors": "<sha256>",
//!     "mask_embedding.pt": "<sha256>"
//!   },
//!   "target_layer_ids": [0, 11, 23, 35, 47]
//! }
//! ```
//!
//! `files` keys are paths relative to the drafter directory.

use std::{collections::BTreeMap, fmt::Write as _, path::Path};

use serde::Deserialize;
use sha2::{Digest, Sha256};

/// The `drafter` record of one MEF sidecar. Strict, so a sidecar recording
/// something this engine does not check fails at boot instead of passing
/// unread.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct DrafterProvenance {
    /// SHA-256 of each drafter file the export read, by path relative to the
    /// drafter directory.
    pub files: BTreeMap<String, String>,
    pub target_layer_ids: Vec<usize>,
}

impl DrafterProvenance {
    /// SHA-256 over the record itself — every file digest the export read and
    /// the tap layer ids — so anything keyed on it (the dKV store hash's
    /// drafter term) rekeys when the drafter the MEF was exported from
    /// changes. Hex, so a caller can pair it with a plain-text marker for a
    /// record that is absent.
    #[must_use]
    pub fn identity_digest(&self) -> String {
        let mut canonical = String::new();
        for (file, digest) in &self.files {
            let _ = writeln!(canonical, "{file}={digest}");
        }
        for layer in &self.target_layer_ids {
            let _ = write!(canonical, "{layer},");
        }
        format!("{:x}", Sha256::digest(canonical.as_bytes()))
    }

    /// Reads the `drafter` record from a parsed sidecar, `None` when the
    /// sidecar carries none.
    ///
    /// # Errors
    /// A sidecar whose `drafter` record does not parse — a record the
    /// export wrote, but one this engine cannot check.
    pub fn from_sidecar_opt(sidecar: &serde_json::Value) -> Result<Option<Self>, String> {
        let Some(record) = sidecar.get("drafter") else {
            return Ok(None);
        };
        Self::deserialize(record)
            .map(Some)
            .map_err(|e| format!("the sidecar's drafter record: {e}"))
    }

    /// Reads the `drafter` record from a parsed sidecar.
    ///
    /// # Errors
    /// A sidecar with no record, or one that does not parse.
    pub fn from_sidecar(sidecar: &serde_json::Value) -> Result<Self, String> {
        Self::from_sidecar_opt(sidecar)?.ok_or_else(|| {
            "the MEF sidecar has no drafter record; re-export it with a gen_mef that \
             records the drafter's hashes"
                .to_owned()
        })
    }

    /// Re-hashes every file the record names under `draft_dir`, and requires
    /// the record to name each of `required`.
    ///
    /// `required` is the export's word on which files it read: `config.json`
    /// and the weights the drafter ships. What is hashed is what the record
    /// names, and the pass is logged with its size and duration.
    ///
    /// # Errors
    /// Every file that is required but unrecorded, missing, or whose hash
    /// differs from the export's.
    pub fn verify_files(&self, draft_dir: &Path, required: &[&str]) -> Result<(), String> {
        let started = std::time::Instant::now();
        let mut hashed_bytes = 0u64;
        let mut problems: Vec<String> = required
            .iter()
            .filter(|f| !self.files.contains_key(**f))
            .map(|f| format!("{f}: not recorded by the export"))
            .collect();
        for (file, recorded) in &self.files {
            let path = draft_dir.join(file);
            hashed_bytes += std::fs::metadata(&path).map_or(0, |m| m.len());
            match crate::mef_hash::mef_sha256(&path.to_string_lossy()) {
                Ok(actual) if actual == *recorded => {}
                Ok(actual) => problems.push(format!(
                    "{file}: sha256 {actual} on disk, {recorded} at export"
                )),
                Err(e) => problems.push(e),
            }
        }
        tracing::info!(
            draft_dir = %draft_dir.display(),
            files = self.files.len(),
            hashed_bytes,
            elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            ok = problems.is_empty(),
            "verified the drafter against the MEF's record"
        );
        if problems.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "the drafter in {} is not the one the MEF was exported from: {}",
                draft_dir.display(),
                problems.join("; "),
            ))
        }
    }
}

/// The files a MiniMax-M3.1 `DSpark` spec MEF's record must name: the
/// checkpoint's own `dspark/` config, whose `dspark_*` fields the taps, block
/// and Markov head come from. Its weights are shard-named, so the export
/// records each weight file it read beside this and boot re-hashes every
/// recorded file — the required list is only the floor every such drafter
/// must have.
pub const MINIMAX_M3_DSPARK_DRAFTER_FILES: &[&str] = &["config.json"];

#[cfg(test)]
mod tests {
    use super::*;

    fn sha(bytes: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(bytes))
    }

    fn drafter_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("mach-drafter-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), b"{\"block_size\": 8}").unwrap();
        std::fs::write(dir.join("mask_embedding.pt"), b"MASK").unwrap();
        dir
    }

    fn record(config: &[u8]) -> DrafterProvenance {
        DrafterProvenance::from_sidecar(&serde_json::json!({
            "mef_sha256": "unused here",
            "drafter": {
                "files": {"config.json": sha(config), "mask_embedding.pt": sha(b"MASK")},
                "target_layer_ids": [0, 11, 23, 35, 47],
            }
        }))
        .unwrap()
    }

    #[test]
    fn the_drafter_it_was_exported_from_passes() {
        let dir = drafter_dir("same");
        let r = record(b"{\"block_size\": 8}");
        assert_eq!(
            r.verify_files(&dir, &["config.json", "mask_embedding.pt"]),
            Ok(())
        );
    }

    #[test]
    fn an_edited_config_a_missing_file_or_an_unrecorded_required_one_refuses() {
        let dir = drafter_dir("edited");
        let r = record(b"{\"block_size\": 16}");
        let err = r.verify_files(&dir, &[]).unwrap_err();
        assert!(err.contains("config.json: sha256"), "{err}");

        std::fs::remove_file(dir.join("mask_embedding.pt")).unwrap();
        let r = record(b"{\"block_size\": 8}");
        let err = r.verify_files(&dir, &[]).unwrap_err();
        assert!(err.contains("mask_embedding.pt"), "{err}");

        let err = r
            .verify_files(&dir, &["dflash_draft_model.safetensors"])
            .unwrap_err();
        assert!(
            err.contains("dflash_draft_model.safetensors: not recorded"),
            "{err}"
        );
    }

    #[test]
    fn a_record_with_an_unknown_or_a_missing_field_refuses() {
        let files = serde_json::json!({"config.json": sha(b"a")});
        let parse =
            |drafter| DrafterProvenance::from_sidecar(&serde_json::json!({"drafter": drafter}));

        let err = parse(serde_json::json!({
            "files": files, "target_layer_ids": [0], "tap": "pre_norm",
        }))
        .unwrap_err();
        assert!(err.contains("unknown field `tap`"), "{err}");

        let err = parse(serde_json::json!({"files": files})).unwrap_err();
        assert!(err.contains("missing field `target_layer_ids`"), "{err}");
    }

    #[test]
    fn a_sidecar_without_a_record_refuses() {
        let err =
            DrafterProvenance::from_sidecar(&serde_json::json!({"mef_sha256": "x"})).unwrap_err();
        assert!(err.contains("no drafter record"), "{err}");
    }

    #[test]
    fn the_identity_digest_moves_with_the_recorded_drafter() {
        assert_eq!(
            record(b"{\"block_size\": 8}").identity_digest(),
            record(b"{\"block_size\": 8}").identity_digest(),
            "the same record digests the same"
        );
        // A revised drafter: another config the export read.
        assert_ne!(
            record(b"{\"block_size\": 8}").identity_digest(),
            record(b"{\"block_size\": 16}").identity_digest(),
            "a revised drafter rekeys"
        );
        // The record's order does not matter; its content does.
        let mut layered = record(b"{\"block_size\": 8}");
        layered.target_layer_ids = vec![0, 11, 23];
        assert_ne!(
            layered.identity_digest(),
            record(b"{\"block_size\": 8}").identity_digest()
        );
    }
}
