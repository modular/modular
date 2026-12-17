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
//! The startup gate for `--eplb`: the base EP gate's analogue. EPLB starts
//! only on a configuration with a row on [`ALLOW_LIST`]; every other one is a
//! named refusal, and rows are added one at a time as support lands.
//!
//! Pipeline parallelism and multi-node serving have no `--eplb` to refuse:
//! the pipeline-stage binary takes no such flag, and `engine-cli` serves one
//! node.

use std::fmt;

use super::{
    EplbConfig,
    spec::{EplbSpec, EplbSpecError},
};
use crate::{Config, ModelParams};

/// One configuration EPLB is validated on: a model and the runtime features
/// it is validated with. A feature the base EP gate admits but the row does
/// not is refused.
#[allow(clippy::struct_excessive_bools)] // one per feature the base EP gate admits
#[derive(Clone, Copy, Debug)]
pub struct AllowRow {
    pub model: &'static str,
    pub data_parallel: bool,
    pub spec: bool,
    pub graph_capture: bool,
    pub overlap: bool,
}

/// The configurations EPLB profiling runs on: each model with the serving
/// features of its documented recipe. `--eplb` counts and reads the expert
/// load back; nothing rebalances yet. No registry entry is listed: the
/// MiniMax-M3 EP models it profiled serve from pipeline artifacts, whose boot
/// does not take `--eplb`.
pub const ALLOW_LIST: &[AllowRow] = &[];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EplbCompatibilityError {
    EpRequired,
    Spec(EplbSpecError),
    /// The serve-time export section disagrees with the sidecar's.
    ExportMismatch {
        field: &'static str,
        serve: String,
        export: String,
    },
    /// The MEF was exported for a different EP degree than the devices.
    EpSizeMismatch {
        export: u32,
        devices: usize,
    },
    NotAllowListed {
        model: String,
    },
    FeatureNotAllowListed {
        model: String,
        feature: &'static str,
    },
}

impl fmt::Display for EplbCompatibilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EpRequired => f.write_str("--eplb requires --ep"),
            Self::Spec(e) => e.fmt(f),
            Self::ExportMismatch {
                field,
                serve,
                export,
            } => write!(
                f,
                "--eplb-config export.{field} is {serve} but the MEF was exported with \
                 {export}; drop the export section or re-export"
            ),
            Self::EpSizeMismatch { export, devices } => write!(
                f,
                "the MEF was exported for EPLB over {export} GPUs; got {devices} devices"
            ),
            Self::NotAllowListed { model } => write!(
                f,
                "--eplb is not validated for model '{model}' yet (no allow-list row)"
            ),
            Self::FeatureNotAllowListed { model, feature } => write!(
                f,
                "--eplb is not validated with {feature} for model '{model}' yet"
            ),
        }
    }
}

impl std::error::Error for EplbCompatibilityError {}

impl Config {
    /// Validates `--eplb` against the export sidecar and the allow-list. A
    /// no-op without `--eplb`.
    ///
    /// # Errors
    /// See [`EplbCompatibilityError`].
    pub fn validate_eplb_compatibility(
        &self,
        model: &ModelParams,
    ) -> Result<(), EplbCompatibilityError> {
        self.validate_eplb_against(model, ALLOW_LIST)
    }

    fn validate_eplb_against(
        &self,
        model: &ModelParams,
        allow_list: &[AllowRow],
    ) -> Result<(), EplbCompatibilityError> {
        let Some(eplb) = &self.eplb else {
            return Ok(());
        };
        if !self.ep_enabled {
            return Err(EplbCompatibilityError::EpRequired);
        }
        let spec = EplbSpec::read(self.eplb_mef_path()).map_err(EplbCompatibilityError::Spec)?;
        check_export_agrees(eplb, &spec)?;
        let devices = self.effective_device_ordinals().len();
        if usize::try_from(spec.ep_size).ok() != Some(devices) {
            return Err(EplbCompatibilityError::EpSizeMismatch {
                export: spec.ep_size,
                devices,
            });
        }
        let Some(row) = allow_list.iter().find(|row| row.model == model.name) else {
            return Err(EplbCompatibilityError::NotAllowListed {
                model: model.name.clone(),
            });
        };
        for (used, allowed, feature) in [
            (
                model.data_parallel_degree() > 1,
                row.data_parallel,
                "data parallelism",
            ),
            (self.spec.enabled, row.spec, "speculative decoding"),
            (
                self.enable_graph_capture,
                row.graph_capture,
                "graph capture",
            ),
            (self.overlap_enabled, row.overlap, "overlap"),
        ] {
            if used && !allowed {
                return Err(EplbCompatibilityError::FeatureNotAllowListed {
                    model: model.name.clone(),
                    feature,
                });
            }
        }
        Ok(())
    }
}

/// Compares the compile-time facts of a serve-time export section with the
/// sidecar's.
fn check_export_agrees(eplb: &EplbConfig, spec: &EplbSpec) -> Result<(), EplbCompatibilityError> {
    let Some(serve) = &eplb.export else {
        return Ok(());
    };
    let mismatch = |field, serve: String, export: String| {
        Err(EplbCompatibilityError::ExportMismatch {
            field,
            serve,
            export,
        })
    };
    if serve.redundant_experts_per_gpu != spec.redundant_experts_per_gpu {
        return mismatch(
            "redundant_experts_per_gpu",
            serve.redundant_experts_per_gpu.to_string(),
            spec.redundant_experts_per_gpu.to_string(),
        );
    }
    // The sidecar holds the resolved width, so an export that left
    // `max_replicas` to its default still agrees with a serve-time value equal
    // to that default.
    if let Some(n) = serve.max_replicas
        && n != spec.max_replicas
    {
        return mismatch("max_replicas", n.to_string(), spec.max_replicas.to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eplb::spec::tests::{mef_hash, spec_json, write_export};

    const M3: &str = "fixture/ep8-moe";

    fn m3() -> ModelParams {
        ModelParams {
            name: M3.into(),
            data_parallel: 2,
            ..ModelParams::default()
        }
    }

    /// An EP8 `--eplb` config whose MEF has a matching sidecar, edited by
    /// `edit` before it is written.
    fn config(name: &str, eplb: &str, edit: impl FnOnce(&mut serde_json::Value)) -> Config {
        let mef = write_export(name, None);
        let mut body = spec_json(&mef_hash(&mef));
        edit(&mut body);
        std::fs::write(mef.with_extension("eplb-spec.json"), body.to_string()).unwrap();
        Config {
            model_path: mef.to_str().unwrap().to_owned(),
            ep_enabled: true,
            device_ordinals: (0..8).collect(),
            eplb: Some(EplbConfig::from_json(eplb).unwrap()),
            ..Config::default()
        }
    }

    const ROW: AllowRow = AllowRow {
        model: M3,
        data_parallel: true,
        spec: false,
        graph_capture: false,
        overlap: false,
    };

    #[test]
    fn eplb_off_is_a_no_op() {
        assert_eq!(Config::default().validate_eplb_compatibility(&m3()), Ok(()));
    }

    #[test]
    fn requires_ep() {
        let config = Config {
            eplb: Some(EplbConfig::default()),
            ..Config::default()
        };
        assert_eq!(
            config.validate_eplb_compatibility(&m3()),
            Err(EplbCompatibilityError::EpRequired)
        );
    }

    #[test]
    fn requires_the_sidecar() {
        let config = Config {
            model_path: write_export("gate-missing", None)
                .to_str()
                .unwrap()
                .to_owned(),
            ep_enabled: true,
            eplb: Some(EplbConfig::default()),
            ..Config::default()
        };
        assert!(matches!(
            config.validate_eplb_compatibility(&m3()),
            Err(EplbCompatibilityError::Spec(EplbSpecError::Missing(_)))
        ));
    }

    #[test]
    fn refuses_an_export_section_that_disagrees() {
        // A sidecar written before the replica fields were reserved can
        // record what a serve-time section, now held to 0 and 1, cannot.
        for (name, field) in [
            ("gate-redundant", "redundant_experts_per_gpu"),
            ("gate-width", "max_replicas"),
        ] {
            let config = config(name, r#"{"export": {"max_replicas": 1}}"#, |body| {
                if field == "max_replicas" {
                    body["max_replicas"] = 4.into();
                    body["export"]["max_replicas"] = serde_json::Value::Null;
                } else {
                    body["redundant_experts_per_gpu"] = 1.into();
                    body["slots_per_gpu"] = 33.into();
                }
            });
            let err = config.validate_eplb_compatibility(&m3()).unwrap_err();
            assert!(
                matches!(err, EplbCompatibilityError::ExportMismatch { field: f, .. } if f == field),
                "{name}: {err}"
            );
        }
    }

    #[test]
    fn an_omitted_max_replicas_agrees_with_its_default() {
        // The sidecar resolves an omitted `max_replicas` to 1 with no
        // redundancy, so a serve-time 1 matches it.
        let config = config(
            "gate-width-default",
            r#"{"export": {"max_replicas": 1}}"#,
            |body| {
                body["export"]
                    .as_object_mut()
                    .unwrap()
                    .remove("max_replicas");
            },
        );
        assert_eq!(config.validate_eplb_against(&m3(), &[ROW]), Ok(()));
    }

    #[test]
    fn an_agreeing_export_section_passes_to_the_allow_list() {
        let config = config(
            "gate-agree",
            r#"{"export": {"redundant_experts_per_gpu": 0}}"#,
            |_| {},
        );
        assert_eq!(config.validate_eplb_against(&m3(), &[ROW]), Ok(()));
    }

    #[test]
    fn refuses_a_different_ep_degree() {
        let mut config = config("gate-ep", "{}", |_| {});
        config.device_ordinals = (0..4).collect();
        assert_eq!(
            config.validate_eplb_compatibility(&m3()),
            Err(EplbCompatibilityError::EpSizeMismatch {
                export: 8,
                devices: 4
            })
        );
    }

    #[test]
    fn refuses_an_export_without_counters() {
        let config = config("gate-counters", "{}", |body| {
            body["counters"] = false.into();
        });
        // Every EPLB export counts, so the sidecar itself is invalid.
        assert!(matches!(
            config.validate_eplb_compatibility(&m3()),
            Err(EplbCompatibilityError::Spec(_))
        ));
    }

    #[test]
    fn refuses_features_a_row_does_not_admit() {
        let base = config("gate-features", "{}", |_| {});
        assert_eq!(base.validate_eplb_against(&m3(), &[ROW]), Ok(()));
        let no_dp = AllowRow {
            data_parallel: false,
            ..ROW
        };
        let spec = Config {
            spec: crate::SpecDecodeConfig {
                enabled: true,
                ..Default::default()
            },
            ..base.clone()
        };
        let capture = Config {
            enable_graph_capture: true,
            ..base.clone()
        };
        let overlap = Config {
            overlap_enabled: true,
            ..base.clone()
        };
        for (config, row, feature) in [
            (&base, no_dp, "data parallelism"),
            (&spec, ROW, "speculative decoding"),
            (&capture, ROW, "graph capture"),
            (&overlap, ROW, "overlap"),
        ] {
            assert_eq!(
                config.validate_eplb_against(&m3(), &[row]),
                Err(EplbCompatibilityError::FeatureNotAllowListed {
                    model: M3.into(),
                    feature
                }),
            );
        }
    }
}
