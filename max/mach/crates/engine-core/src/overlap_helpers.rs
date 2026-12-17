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
//! Finds the overlap helper MEFs an export writes beside its model, so
//! `--overlap` needs no helper flag. `max/mach/tools/GenOverlapHelpers.py`
//! (`export_beside`) writes these names; a flag that names a helper always
//! wins over the file found here.

use std::path::{Path, PathBuf};

use tracing::info;

use crate::config::{Config, ModelParams};

/// An overlap helper MEF, by the flag that names it on the command line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Helper {
    RealizeInplace,
    UpdateCacheLengths,
    RealizeDrafts,
    RealizeSpecTokens,
    SpecRealizeInplace,
    SpecRealizeSharedInplace,
    SpecRealizeMixedInplace,
}

impl Helper {
    const ALL: [Self; 7] = [
        Self::RealizeInplace,
        Self::UpdateCacheLengths,
        Self::RealizeDrafts,
        Self::RealizeSpecTokens,
        Self::SpecRealizeInplace,
        Self::SpecRealizeSharedInplace,
        Self::SpecRealizeMixedInplace,
    ];

    #[must_use]
    pub const fn flag(self) -> &'static str {
        match self {
            Self::RealizeInplace => "--overlap-realize-inplace-mef",
            Self::UpdateCacheLengths => "--overlap-update-cache-lengths-mef",
            Self::RealizeDrafts => "--overlap-realize-drafts-mef",
            Self::RealizeSpecTokens => "--overlap-realize-spec-tokens-mef",
            Self::SpecRealizeInplace | Self::SpecRealizeSharedInplace => {
                "--overlap-spec-realize-inplace-mef"
            }
            Self::SpecRealizeMixedInplace => "--overlap-spec-realize-mixed-inplace-mef",
        }
    }

    /// The file name, and whether it is also looked for without the model's
    /// stem beside a MEF. An export writes every helper behind its own stem,
    /// as it does its `.input-spec.json` sidecar, so another export into the
    /// directory cannot replace it. The four helpers that hold no geometry
    /// also have a shared name, which `gen_overlap_helpers` writes and which
    /// serves an export with no file of its own; a spec feed is built for one
    /// export's devices and KV groups, so it has none.
    const fn file(self) -> (&'static str, bool) {
        match self {
            Self::RealizeInplace => ("overlap-realize-future-tokens-inplace.mef", true),
            Self::UpdateCacheLengths => ("overlap-update-cache-lengths.mef", true),
            Self::RealizeDrafts => ("overlap-realize-draft-tokens.mef", true),
            Self::RealizeSpecTokens => ("overlap-realize-spec-next-tokens.mef", true),
            Self::SpecRealizeInplace => ("overlap-spec-realize-inplace.mef", false),
            Self::SpecRealizeSharedInplace => ("overlap-spec-realize-shared-inplace.mef", false),
            Self::SpecRealizeMixedInplace => ("overlap-spec-realize-mixed-inplace.mef", false),
        }
    }

    fn slot(self, config: &mut Config) -> &mut String {
        match self {
            Self::RealizeInplace => &mut config.overlap_realize_inplace_mef_path,
            Self::UpdateCacheLengths => &mut config.overlap_update_cache_lengths_mef_path,
            Self::RealizeDrafts => &mut config.overlap_realize_drafts_mef_path,
            Self::RealizeSpecTokens => &mut config.overlap_realize_spec_tokens_mef_path,
            Self::SpecRealizeInplace | Self::SpecRealizeSharedInplace => {
                &mut config.overlap_spec_realize_inplace_mef_path
            }
            Self::SpecRealizeMixedInplace => {
                &mut config.overlap_spec_realize_mixed_inplace_mef_path
            }
        }
    }
}

/// The paths `helper` is looked for at, in order, for `--model` `model`: a
/// compiled MEF's directory, or a `.m` artifact directory and then the
/// directory that holds it. Inside an artifact the helpers take no stem, since
/// the artifact is one export; beside the model the model's stem comes first.
#[must_use]
pub fn candidates(model: &Path, helper: Helper) -> Vec<PathBuf> {
    let (file, shared_name) = helper.file();
    let parent = model
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut paths = Vec::new();
    if model.is_dir() {
        paths.push(model.join(file));
    }
    if let Some(stem) = model.file_stem() {
        paths.push(parent.join(format!("{}.{file}", stem.to_string_lossy())));
    }
    if shared_name || model.file_stem().is_none() {
        paths.push(parent.join(file));
    }
    paths
}

/// The first of `helper`'s candidates that exists.
#[must_use]
pub fn find(model: &Path, helper: Helper) -> Option<PathBuf> {
    candidates(model, helper)
        .into_iter()
        .find(|path| path.is_file())
}

/// The helpers `config` loads under `--overlap`, given the capture and device
/// settings it was resolved with. A spec boot loads the in-place feed wherever
/// the executor needs it to overlap: under capture, under tensor parallelism,
/// and for an adapter that has no other feed. It loads the shared-cache build
/// of it when the engine bumps one cache-length buffer per device; the mixed
/// feed only where `--overlap-mixed-batches` asks for it.
fn needed(config: &Config, model: &ModelParams) -> Vec<Helper> {
    if !config.overlap_enabled {
        return Vec::new();
    }
    if !config.spec.enabled {
        return vec![Helper::RealizeInplace];
    }
    let mut helpers = vec![
        Helper::UpdateCacheLengths,
        Helper::RealizeDrafts,
        Helper::RealizeSpecTokens,
    ];
    if config.enable_graph_capture
        || config.effective_device_ordinals().len() > 1
        || config.spec_declared_backend(model).feeds_in_place_only()
    {
        helpers.push(if config.shares_spec_cache_lengths(model) {
            Helper::SpecRealizeSharedInplace
        } else {
            Helper::SpecRealizeInplace
        });
    }
    if config.overlap_mixed_batches {
        helpers.push(Helper::SpecRealizeMixedInplace);
    }
    helpers
}

/// Fills each helper `config` needs and has no path for from beside `model`.
/// A path already set, from its flag, is kept, and a helper the boot does
/// not need is left unset even when its file is there. A spec feed filled
/// here is marked in `overlap_spec_feed_auto`, so the executor can serve
/// without it when its geometry turns out not to match.
pub fn fill(config: &mut Config, model: &Path, params: &ModelParams) {
    for helper in needed(config, params) {
        let slot = helper.slot(config);
        if !slot.trim().is_empty() {
            continue;
        }
        if let Some(path) = find(model, helper) {
            info!(
                flag = helper.flag(),
                path = %path.display(),
                "overlap helper found beside the model"
            );
            *slot = path.display().to_string();
            if matches!(
                helper,
                Helper::SpecRealizeInplace | Helper::SpecRealizeSharedInplace
            ) {
                config.overlap_spec_feed_auto = true;
            }
        }
    }
}

/// Adds to `err` where each missing helper was looked for and the export
/// step that writes it, when `err` is `config`'s missing-helper refusal.
#[must_use]
pub fn explain_missing(err: String, config: &Config, model: &Path) -> String {
    let Err(missing) = config.validate_artifact_paths() else {
        return err;
    };
    if err != missing.to_string() {
        return err;
    }
    let looked_for: Vec<String> = Helper::ALL
        .into_iter()
        .filter(|helper| missing.missing.contains(&helper.flag()))
        .flat_map(|helper| candidates(model, helper))
        .map(|path| path.display().to_string())
        .collect();
    if looked_for.is_empty() {
        return err;
    }
    format!(
        "{err}. --overlap found no {} beside the model; gen_mef writes the overlap helpers \
         beside every MEF it exports, so re-export it (or run gen_overlap_helpers for an older \
         export), or pass the flags",
        looked_for.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch directory per test thread, removed on drop.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!(
                "engine-core-overlap-helpers-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn touch(path: &Path) {
        std::fs::write(path, b"mef").expect("write helper");
    }

    fn overlap(spec: bool, capture: bool) -> Config {
        let mut config = Config {
            overlap_enabled: true,
            enable_graph_capture: capture,
            ..Config::default()
        };
        config.spec.enabled = spec;
        config
    }

    #[test]
    fn a_helper_beside_the_mef_fills_its_unset_path() {
        let dir = TempDir::new();
        let model = dir.path().join("g31.mef");
        touch(&dir.path().join("overlap-realize-future-tokens-inplace.mef"));

        for capture in [false, true] {
            let mut config = overlap(false, capture);
            fill(&mut config, &model, &ModelParams::default());
            assert_eq!(
                config.overlap_realize_inplace_mef_path,
                dir.path()
                    .join("overlap-realize-future-tokens-inplace.mef")
                    .display()
                    .to_string()
            );
            assert!(config.validate_artifact_paths().is_ok());
        }
    }

    #[test]
    fn a_flag_wins_over_the_file_beside_the_mef() {
        let dir = TempDir::new();
        touch(&dir.path().join("overlap-realize-future-tokens-inplace.mef"));
        let mut config = Config {
            overlap_realize_inplace_mef_path: "/by/hand/realize-inplace.mef".to_owned(),
            ..overlap(false, false)
        };
        fill(
            &mut config,
            &dir.path().join("g31.mef"),
            &ModelParams::default(),
        );
        assert_eq!(
            config.overlap_realize_inplace_mef_path,
            "/by/hand/realize-inplace.mef"
        );
    }

    #[test]
    fn the_spec_feed_is_keyed_to_its_export_and_loaded_only_where_needed() {
        let dir = TempDir::new();
        for file in [
            "overlap-update-cache-lengths.mef",
            "overlap-realize-draft-tokens.mef",
            "overlap-realize-spec-next-tokens.mef",
            "g31-spec.overlap-spec-realize-inplace.mef",
            "other.overlap-spec-realize-inplace.mef",
            "g31-spec.overlap-spec-realize-mixed-inplace.mef",
        ] {
            touch(&dir.path().join(file));
        }
        let model = dir.path().join("g31-spec.mef");

        let mut captured = overlap(true, true);
        fill(&mut captured, &model, &ModelParams::default());
        assert!(
            captured
                .overlap_spec_realize_inplace_mef_path
                .ends_with("g31-spec.overlap-spec-realize-inplace.mef")
        );
        assert!(
            captured
                .overlap_realize_drafts_mef_path
                .ends_with("draft-tokens.mef")
        );
        // Found but not asked for: the mixed feed loads only under
        // --overlap-mixed-batches.
        assert!(
            captured
                .overlap_spec_realize_mixed_inplace_mef_path
                .is_empty()
        );
        assert!(captured.validate_artifact_paths().is_ok());

        // An eager single-device boot keeps the functional chain.
        let mut eager = overlap(true, false);
        fill(&mut eager, &model, &ModelParams::default());
        assert!(eager.overlap_spec_realize_inplace_mef_path.is_empty());
        assert!(!eager.overlap_update_cache_lengths_mef_path.is_empty());

        // Plain decode loads none of the spec helpers.
        let mut plain = overlap(false, true);
        fill(&mut plain, &model, &ModelParams::default());
        assert!(plain.overlap_update_cache_lengths_mef_path.is_empty());
        assert!(plain.validate_artifact_paths().is_err());
    }

    #[test]
    fn an_artifact_finds_its_helpers_inside_it_then_beside_it() {
        let dir = TempDir::new();
        let artifact = dir.path().join("g31.m");
        std::fs::create_dir(&artifact).expect("artifact dir");
        touch(&artifact.join("overlap-realize-draft-tokens.mef"));
        touch(&dir.path().join("overlap-realize-draft-tokens.mef"));
        touch(&dir.path().join("overlap-realize-future-tokens-inplace.mef"));
        touch(&artifact.join("overlap-spec-realize-inplace.mef"));

        assert_eq!(
            find(&artifact, Helper::RealizeDrafts),
            Some(artifact.join("overlap-realize-draft-tokens.mef"))
        );
        assert_eq!(
            find(&artifact, Helper::RealizeInplace),
            Some(dir.path().join("overlap-realize-future-tokens-inplace.mef"))
        );
        assert_eq!(
            find(&artifact, Helper::SpecRealizeInplace),
            Some(artifact.join("overlap-spec-realize-inplace.mef"))
        );
        assert_eq!(
            candidates(&artifact, Helper::SpecRealizeInplace)[1],
            dir.path().join("g31.overlap-spec-realize-inplace.mef")
        );
    }

    #[test]
    fn a_missing_helper_is_named_with_the_file_and_the_export_step() {
        let dir = TempDir::new();
        let model = dir.path().join("g31-spec.mef");
        let mut config = overlap(true, true);
        fill(&mut config, &model, &ModelParams::default());
        let err = config
            .validate_artifact_paths()
            .expect_err("nothing beside the model")
            .to_string();
        let explained = explain_missing(err.clone(), &config, &model);
        assert!(explained.starts_with(&err), "{explained}");
        for file in [
            "overlap-update-cache-lengths.mef",
            "g31-spec.overlap-spec-realize-inplace.mef",
        ] {
            assert!(
                explained.contains(&dir.path().join(file).display().to_string()),
                "{explained}"
            );
        }
        assert!(explained.contains("gen_mef"), "{explained}");
        // Any other refusal passes through unchanged.
        assert_eq!(
            explain_missing("another refusal".to_owned(), &config, &model),
            "another refusal"
        );
    }

    #[test]
    fn an_exports_own_file_beats_the_shared_name_beside_the_mef() {
        let dir = TempDir::new();
        touch(&dir.path().join("overlap-realize-future-tokens-inplace.mef"));
        touch(
            &dir.path()
                .join("gpu.overlap-realize-future-tokens-inplace.mef"),
        );
        assert_eq!(
            find(&dir.path().join("gpu.mef"), Helper::RealizeInplace),
            Some(
                dir.path()
                    .join("gpu.overlap-realize-future-tokens-inplace.mef")
            )
        );
        // An export that wrote nothing of its own takes the shared name.
        assert_eq!(
            find(&dir.path().join("cpu.mef"), Helper::RealizeInplace),
            Some(dir.path().join("overlap-realize-future-tokens-inplace.mef"))
        );
        // A spec feed has no shared name to fall back on.
        touch(&dir.path().join("overlap-spec-realize-inplace.mef"));
        assert_eq!(
            find(&dir.path().join("cpu.mef"), Helper::SpecRealizeInplace),
            None
        );
    }

    /// The Python side writes a data-parallel M3.1 `DSpark` export's feed under
    /// the shared name alone (`test_dp2_export_writes_the_shared_feed_the_engine_asks_for`)
    /// and a tensor-parallel one under the plain name.
    #[test]
    fn an_m31_dspark_boot_asks_for_the_feed_name_its_export_writes() {
        let dspark = |id: &str| {
            let mut config = overlap(true, true);
            config.spec.algorithm = crate::config::SpecAlgorithm::Dspark;
            let params = crate::model_registry::params_for_id(id).expect("registered M3.1 id");
            (
                needed(&config, &params),
                config.shares_spec_cache_lengths(&params),
            )
        };
        let (data_parallel, shares) = dspark("modular/MiniMax-M3.1-preview-ep8-dp8");
        assert!(shares);
        assert!(data_parallel.contains(&Helper::SpecRealizeSharedInplace));
        assert!(!data_parallel.contains(&Helper::SpecRealizeInplace));

        let (tensor_parallel, shares) = dspark("modular/MiniMax-M3.1-preview-tp");
        assert!(!shares);
        assert!(tensor_parallel.contains(&Helper::SpecRealizeInplace));
        assert!(!tensor_parallel.contains(&Helper::SpecRealizeSharedInplace));

        let dir = TempDir::new();
        let model = dir.path().join("m31.mef");
        for file in [
            "overlap-update-cache-lengths.mef",
            "overlap-realize-draft-tokens.mef",
            "overlap-realize-spec-next-tokens.mef",
            "overlap-realize-future-tokens-inplace.mef",
            "m31.overlap-spec-realize-shared-inplace.mef",
        ] {
            touch(&dir.path().join(file));
        }
        let mut config = overlap(true, true);
        config.spec.algorithm = crate::config::SpecAlgorithm::Dspark;
        let params = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8")
            .expect("registered M3.1 id");
        fill(&mut config, &model, &params);
        assert!(
            config
                .overlap_spec_realize_inplace_mef_path
                .ends_with("m31.overlap-spec-realize-shared-inplace.mef")
        );
    }
}
