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
//! The `<mef>.eplb-spec.json` sidecar `gen_mef --eplb-config` writes: the
//! export section the MEF was compiled with plus the facts derived from it,
//! so serve time never infers them from the MEF's input map.

use std::{
    fmt,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use super::config::{EplbConfigError, ExportConfig, MAX_REPLICAS_LIMIT};

pub const SPEC_FORMAT: &str = "mach-eplb-spec";
pub const SPEC_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EplbSpec {
    pub format: String,
    pub version: u32,
    /// Binds the sidecar to one export: a leftover beside a re-exported MEF
    /// must not be trusted.
    pub mef_sha256: String,
    pub export: ExportConfig,
    pub ep_size: u32,
    /// Redundant expert slots per GPU the MEF was compiled with.
    pub redundant_experts_per_gpu: u32,
    pub slots_per_gpu: u32,
    /// Width of each `log2phy` row the graph reads.
    pub max_replicas: u32,
    /// Routing counters in the graph.
    pub counters: bool,
    pub num_layers: u32,
    pub moe_layer_indices: Vec<u32>,
    pub num_logical_experts: u32,
    /// Experts each token is routed to in every `MoE` layer.
    pub num_experts_per_token: u32,
}

#[must_use]
pub fn eplb_spec_path(mef_path: &str) -> PathBuf {
    Path::new(mef_path).with_extension("eplb-spec.json")
}

impl EplbSpec {
    /// Reads and checks the sidecar beside `mef_path`.
    ///
    /// # Errors
    /// A missing, unreadable, foreign or self-inconsistent sidecar.
    pub fn read(mef_path: &str) -> Result<Self, EplbSpecError> {
        let path = eplb_spec_path(mef_path);
        let raw = match std::fs::read_to_string(&path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(EplbSpecError::Missing(path));
            }
            Err(e) => return Err(EplbSpecError::Read(path, e.to_string())),
        };
        let spec = Self::parse(&raw).map_err(|e| e.at(&path))?;
        let actual = crate::mef_hash::mef_sha256(mef_path)
            .map_err(|e| EplbSpecError::Read(PathBuf::from(mef_path), e))?;
        if actual != spec.mef_sha256 {
            return Err(EplbSpecError::MefMismatch {
                path,
                declared: spec.mef_sha256,
                actual,
            });
        }
        Ok(spec)
    }

    /// Parses and checks a sidecar body, without the MEF binding.
    ///
    /// # Errors
    /// The parse failure or the first inconsistency.
    pub fn parse(raw: &str) -> Result<Self, EplbSpecError> {
        let spec: Self =
            serde_json::from_str(raw).map_err(|e| EplbSpecError::Invalid(e.to_string()))?;
        spec.validate()?;
        Ok(spec)
    }

    fn validate(&self) -> Result<(), EplbSpecError> {
        let bad = |reason: String| Err(EplbSpecError::Invalid(reason));
        if self.format != SPEC_FORMAT || self.version != SPEC_VERSION {
            return bad(format!(
                "format {:?} version {} is not {SPEC_FORMAT:?} version {SPEC_VERSION}",
                self.format, self.version
            ));
        }
        self.export
            .validate()
            .map_err(|e: EplbConfigError| EplbSpecError::Invalid(e.to_string()))?;
        let (ep, experts) = (self.ep_size, self.num_logical_experts);
        if ep == 0 || experts == 0 || !experts.is_multiple_of(ep) {
            return bad(format!(
                "{experts} logical experts do not shard evenly over ep_size {ep}"
            ));
        }
        if self.slots_per_gpu != experts / ep + self.redundant_experts_per_gpu {
            return bad(format!(
                "slots_per_gpu {} != {experts} / {ep} + {} redundant",
                self.slots_per_gpu, self.redundant_experts_per_gpu
            ));
        }
        if !(1..=MAX_REPLICAS_LIMIT).contains(&self.max_replicas) {
            return bad(format!(
                "max_replicas {} is outside 1..={MAX_REPLICAS_LIMIT}",
                self.max_replicas
            ));
        }
        if !self.counters {
            return bad("counters is false, but every EPLB export counts".to_owned());
        }
        if !(1..=experts).contains(&self.num_experts_per_token) {
            return bad(format!(
                "num_experts_per_token {} is outside 1..={experts}",
                self.num_experts_per_token
            ));
        }
        let indices = &self.moe_layer_indices;
        if indices.is_empty()
            || indices.windows(2).any(|w| w[0] >= w[1])
            || indices.last().is_some_and(|&i| i >= self.num_layers)
        {
            return bad(format!(
                "moe_layer_indices must be non-empty, strictly increasing and below \
                 num_layers {}",
                self.num_layers
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EplbSpecError {
    /// No sidecar: the MEF was not exported with `gen_mef --eplb-config`.
    Missing(PathBuf),
    Read(PathBuf, String),
    Invalid(String),
    /// The sidecar's path, when known, and why it was refused.
    InvalidAt(PathBuf, String),
    MefMismatch {
        path: PathBuf,
        declared: String,
        actual: String,
    },
}

impl EplbSpecError {
    fn at(self, path: &Path) -> Self {
        match self {
            Self::Invalid(reason) => Self::InvalidAt(path.to_owned(), reason),
            other => other,
        }
    }
}

impl fmt::Display for EplbSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(path) => write!(
                f,
                "EPLB needs the export sidecar {}; export the MEF with gen_mef --eplb-config",
                path.display()
            ),
            Self::Read(path, e) => write!(f, "cannot read {}: {e}", path.display()),
            Self::Invalid(reason) => write!(f, "invalid EPLB export sidecar: {reason}"),
            Self::InvalidAt(path, reason) => write!(f, "{}: {reason}", path.display()),
            Self::MefMismatch {
                path,
                declared,
                actual,
            } => write!(
                f,
                "{} describes a different MEF (sidecar sha256 {declared}, loaded MEF \
                 {actual}); re-export with gen_mef --eplb-config",
                path.display()
            ),
        }
    }
}

impl std::error::Error for EplbSpecError {}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A consistent sidecar body for an 8-way dynamic export.
    pub(crate) fn spec_json(mef_sha256: &str) -> serde_json::Value {
        serde_json::json!({
            "format": SPEC_FORMAT,
            "version": SPEC_VERSION,
            "mef_sha256": mef_sha256,
            "export": {"redundant_experts_per_gpu": 0},
            "ep_size": 8,
            "redundant_experts_per_gpu": 0,
            "slots_per_gpu": 32,
            "max_replicas": 1,
            "counters": true,
            "num_layers": 4,
            "moe_layer_indices": [1, 2, 3],
            "num_logical_experts": 256,
            "num_experts_per_token": 8,
        })
    }

    /// Writes `body` beside a fake MEF in a fresh temp dir; returns the MEF.
    pub(crate) fn write_export(name: &str, body: Option<&serde_json::Value>) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("eplb-spec-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mef = dir.join("model.mef");
        std::fs::write(&mef, b"mef bytes").unwrap();
        if let Some(body) = body {
            std::fs::write(mef.with_extension("eplb-spec.json"), body.to_string()).unwrap();
        }
        mef
    }

    pub(crate) fn mef_hash(mef: &Path) -> String {
        crate::mef_hash::mef_sha256(mef.to_str().unwrap()).unwrap()
    }

    fn with(field: &str, value: serde_json::Value) -> serde_json::Value {
        let mut body = spec_json("h");
        body[field] = value;
        body
    }

    #[test]
    fn reads_the_sidecar_beside_the_mef() {
        let mef = write_export("ok", None);
        let body = spec_json(&mef_hash(&mef));
        std::fs::write(mef.with_extension("eplb-spec.json"), body.to_string()).unwrap();
        let spec = EplbSpec::read(mef.to_str().unwrap()).unwrap();
        assert_eq!(spec.slots_per_gpu, 32);
        assert!(spec.counters);
        assert_eq!(serde_json::to_value(&spec).unwrap(), body);
    }

    /// `gen_mef`'s writer test produces this fixture byte for byte.
    #[test]
    fn parses_the_gen_mef_fixture() {
        let spec = EplbSpec::parse(include_str!("../../tests/testdata/eplb_spec.json")).unwrap();
        assert_eq!(spec.export, super::super::ExportConfig::default());
        assert_eq!((spec.slots_per_gpu, spec.max_replicas), (32, 1));
        assert_eq!(spec.moe_layer_indices, [1, 2, 3]);
        assert_eq!(spec.num_experts_per_token, 8);
    }

    #[test]
    fn missing_sidecar_is_named() {
        let mef = write_export("missing", None);
        let err = EplbSpec::read(mef.to_str().unwrap()).unwrap_err();
        assert_eq!(
            err,
            EplbSpecError::Missing(mef.with_extension("eplb-spec.json"))
        );
        assert!(err.to_string().contains("gen_mef --eplb-config"), "{err}");
    }

    #[test]
    fn sidecar_of_another_mef_is_refused() {
        let mef = write_export("stale", Some(&spec_json("0000")));
        assert!(matches!(
            EplbSpec::read(mef.to_str().unwrap()),
            Err(EplbSpecError::MefMismatch { .. })
        ));
    }

    #[test]
    fn unparsable_sidecar_names_its_path() {
        let mef = write_export("garbage", None);
        std::fs::write(mef.with_extension("eplb-spec.json"), "{").unwrap();
        let err = EplbSpec::read(mef.to_str().unwrap()).unwrap_err();
        assert!(
            matches!(&err, EplbSpecError::InvalidAt(p, _) if p.ends_with("model.eplb-spec.json")),
            "{err}"
        );
    }

    #[test]
    fn schema_mismatches_are_refused() {
        let mut unknown = spec_json("h");
        unknown["extra"] = serde_json::json!(1);
        let mut missing = spec_json("h");
        missing.as_object_mut().unwrap().remove("counters");
        let mut bad_export = spec_json("h");
        bad_export["export"] = serde_json::json!({"mode": "dynamic"});
        for (name, body) in [
            ("unknown field", unknown),
            ("missing field", missing),
            ("format", with("format", "input-spec".into())),
            ("version", with("version", 2.into())),
            ("export", bad_export),
            ("uneven shard", with("ep_size", 7.into())),
            ("slots", with("slots_per_gpu", 33.into())),
            ("width", with("max_replicas", 17.into())),
            ("counters", with("counters", false.into())),
            ("no top-k", with("num_experts_per_token", 0.into())),
            ("top-k", with("num_experts_per_token", 257.into())),
            (
                "empty indices",
                with("moe_layer_indices", serde_json::json!([])),
            ),
            (
                "unsorted",
                with("moe_layer_indices", serde_json::json!([2, 1])),
            ),
            (
                "past layers",
                with("moe_layer_indices", serde_json::json!([4])),
            ),
        ] {
            assert!(
                matches!(
                    EplbSpec::parse(&body.to_string()),
                    Err(EplbSpecError::Invalid(_))
                ),
                "{name}"
            );
        }
    }
}
