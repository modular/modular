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
//! The EPLB JSON: an `export` section the MEF is compiled for and a `runtime`
//! section the engine's rebalance loop reads. Every field has a default, every
//! object refuses unknown keys, and fields reserved for later work accept only
//! the value implemented today, so a config written for a newer engine fails
//! loudly instead of being ignored.

use std::{
    fmt,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

/// Widest `log2phy` row the fused router kernels load as one vector.
pub const MAX_REPLICAS_LIMIT: u32 = 16;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EplbConfig {
    /// What the MEF was compiled for. Optional at serve time: the export
    /// sidecar carries it, and a section given here must agree with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export: Option<ExportConfig>,
    #[serde(default)]
    pub runtime: RuntimeConfig,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportConfig {
    /// Reserved: extra expert slots per GPU for replicas. Only `0` until a
    /// dynamic export compiles empty replica slots of its own.
    #[serde(default)]
    pub redundant_experts_per_gpu: u32,
    /// Reserved: most copies of one expert. Default:
    /// `min(16, 1 + R * ep_size)`, so `1` while `R` is reserved to `0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_replicas: Option<u32>,
}

impl ExportConfig {
    /// The replica cap for a resolved redundancy on `ep_size` GPUs.
    #[must_use]
    pub fn max_replicas(&self, redundant_per_gpu: u32, ep_size: u32) -> u32 {
        self.max_replicas.unwrap_or_else(|| {
            redundant_per_gpu
                .saturating_mul(ep_size)
                .saturating_add(1)
                .min(MAX_REPLICAS_LIMIT)
        })
    }

    pub(crate) fn validate(&self) -> Result<(), EplbConfigError> {
        if self.redundant_experts_per_gpu != 0 {
            return Err(EplbConfigError::Reserved {
                field: "export.redundant_experts_per_gpu",
                allowed: "0",
            });
        }
        if self.max_replicas.is_some_and(|n| n != 1) {
            return Err(EplbConfigError::Reserved {
                field: "export.max_replicas",
                allowed: "1",
            });
        }
        Ok(())
    }
}

/// Where the engine's first placement comes from: `"trivial"`, or an object
/// naming a placement file, a stats file, or both (the placement wins).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    untagged,
    expecting = "\"trivial\" or an object with \"placement\" and/or \"stats\""
)]
pub enum InitialPlacement {
    Trivial(TrivialTag),
    Files(PlacementFiles),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrivialTag {
    Trivial,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementFiles {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<PathBuf>,
}

impl Default for InitialPlacement {
    fn default() -> Self {
        Self::Trivial(TrivialTag::Trivial)
    }
}

/// The resolved [`InitialPlacement`], by precedence placement > stats >
/// trivial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementSource<'a> {
    Placement(&'a Path),
    Stats(&'a Path),
    /// Identity, with the extra slots filled by copies of experts 0, 1, ...
    Trivial,
}

impl InitialPlacement {
    #[must_use]
    pub fn source(&self) -> PlacementSource<'_> {
        match self {
            Self::Files(PlacementFiles {
                placement: Some(p), ..
            }) => PlacementSource::Placement(p),
            Self::Files(PlacementFiles { stats: Some(s), .. }) => PlacementSource::Stats(s),
            _ => PlacementSource::Trivial,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct RuntimeConfig {
    pub initial_placement: InitialPlacement,
    /// Written on every applied rebalance and at shutdown, in the format
    /// [`PlacementSource::Placement`] reads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub save_placement_path: Option<PathBuf>,
    /// Steps of routing counts one plan reads.
    pub window_steps: u32,
    /// Steps between rebalance attempts; at least `window_steps`.
    pub interval_steps: u32,
    /// Steps each row of routing counts covers: the engine copies the device
    /// tally once per stat interval. Must divide `window_steps`.
    pub stat_interval_steps: u32,
    pub gate: GateConfig,
    pub apply: ApplyConfig,
    /// Reserved: the planner. Only `"default"` until the planner lands.
    pub algorithm: String,
    /// Whether the planner runs and its plans are applied. `off` profiles
    /// only, on any export.
    pub rebalance: Rebalance,
    pub report: Report,
    pub debug: DebugConfig,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            initial_placement: InitialPlacement::default(),
            save_placement_path: None,
            window_steps: 1000,
            interval_steps: 3000,
            stat_interval_steps: 100,
            gate: GateConfig::default(),
            apply: ApplyConfig::default(),
            algorithm: "default".to_owned(),
            rebalance: Rebalance::default(),
            report: Report::default(),
            debug: DebugConfig::default(),
        }
    }
}

/// When a layer is rebalanced: its window imbalance (max over mean load) must
/// reach `min_imbalance`, then the planner's predicted MoE-time gain must
/// reach `min_gain`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct GateConfig {
    pub min_imbalance: f64,
    pub min_gain: f64,
    /// Gate each expert layer on its own, leaving unchanged layers untouched.
    pub per_layer: bool,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            min_imbalance: 1.05,
            min_gain: 0.02,
            per_layer: true,
        }
    }
}

/// How a new placement reaches the weights. Every field is reserved: it
/// accepts only the implemented value.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ApplyConfig {
    pub layers_per_step: u32,
    pub transport: String,
    pub copy_threads: u32,
    pub batching: bool,
}

impl Default for ApplyConfig {
    fn default() -> Self {
        Self {
            layers_per_step: 1,
            transport: "d2d".to_owned(),
            copy_threads: 1,
            batching: false,
        }
    }
}

/// How far EPLB goes past counting. Reserved: only `off` until the planner
/// lands, so profiling stays a choice once rebalancing exists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rebalance {
    /// Count and report; never plan.
    #[default]
    Off,
    /// Plan, gate and apply. `debug.dry_run` plans without applying.
    On,
}

/// Where rebalance reports go: `log` carries per-layer detail, `prometheus`
/// the gauges `/metrics` exports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Report {
    Off,
    #[default]
    Log,
    Prometheus,
    Both,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct DebugConfig {
    /// Plan and report, never apply.
    pub dry_run: bool,
    /// Stop the world while applying, for bit-exact comparisons.
    pub blocking_apply: bool,
    /// Skip the gate.
    pub force_rebalance: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dump_stats_path: Option<PathBuf>,
    /// Skews the routing counts by this factor. Needs the counters in the
    /// graph, so it is refused until they land.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub synthetic_imbalance: Option<f64>,
}

impl RuntimeConfig {
    /// Rows of routing counts the window holds.
    #[must_use]
    pub fn rows_per_window(&self) -> u32 {
        self.window_steps / self.stat_interval_steps
    }

    fn validate(&self) -> Result<(), EplbConfigError> {
        if self.window_steps == 0 {
            return Err(EplbConfigError::ZeroWindow);
        }
        // vLLM miscounts its window when the interval is shorter.
        if self.interval_steps < self.window_steps {
            return Err(EplbConfigError::IntervalBeforeWindow {
                window: self.window_steps,
                interval: self.interval_steps,
            });
        }
        if self.stat_interval_steps == 0
            || !self.window_steps.is_multiple_of(self.stat_interval_steps)
        {
            return Err(EplbConfigError::StatIntervalSplitsWindow {
                window: self.window_steps,
                stat_interval: self.stat_interval_steps,
            });
        }
        let gate = &self.gate;
        if !(gate.min_imbalance.is_finite() && gate.min_imbalance >= 1.0) {
            return Err(EplbConfigError::OutOfRange {
                field: "runtime.gate.min_imbalance",
                value: gate.min_imbalance,
                range: ">= 1.0",
            });
        }
        if !(0.0..1.0).contains(&gate.min_gain) {
            return Err(EplbConfigError::OutOfRange {
                field: "runtime.gate.min_gain",
                value: gate.min_gain,
                range: "[0, 1)",
            });
        }
        let apply = &self.apply;
        for (field, ok, allowed) in [
            (
                "runtime.apply.layers_per_step",
                apply.layers_per_step == 1,
                "1",
            ),
            (
                "runtime.apply.transport",
                apply.transport == "d2d",
                "\"d2d\"",
            ),
            ("runtime.apply.copy_threads", apply.copy_threads == 1, "1"),
            ("runtime.apply.batching", !apply.batching, "false"),
            (
                "runtime.algorithm",
                self.algorithm == "default",
                "\"default\"",
            ),
            (
                "runtime.rebalance",
                self.rebalance == Rebalance::Off,
                "\"off\"",
            ),
        ] {
            if !ok {
                return Err(EplbConfigError::Reserved { field, allowed });
            }
        }
        if self.debug.synthetic_imbalance.is_some() {
            return Err(EplbConfigError::Inactive {
                field: "runtime.debug.synthetic_imbalance",
            });
        }
        Ok(())
    }
}

impl EplbConfig {
    /// Parses `arg` as inline JSON when it starts with `{`, else as a path to
    /// a JSON file, and validates the result.
    ///
    /// # Errors
    /// The read, parse or validation failure.
    pub fn load(arg: &str) -> Result<Self, EplbConfigError> {
        if arg.trim_start().starts_with('{') {
            return Self::from_json(arg);
        }
        let raw = std::fs::read_to_string(arg).map_err(|e| EplbConfigError::Read {
            path: PathBuf::from(arg),
            reason: e.to_string(),
        })?;
        Self::from_json(&raw)
    }

    /// # Errors
    /// The parse or validation failure.
    pub fn from_json(raw: &str) -> Result<Self, EplbConfigError> {
        let config: Self =
            serde_json::from_str(raw).map_err(|e| EplbConfigError::Parse(e.to_string()))?;
        config.validate()?;
        Ok(config)
    }

    /// # Errors
    /// The first rule the config breaks.
    pub fn validate(&self) -> Result<(), EplbConfigError> {
        if let Some(export) = &self.export {
            export.validate()?;
        }
        self.runtime.validate()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum EplbConfigError {
    Read {
        path: PathBuf,
        reason: String,
    },
    Parse(String),
    ZeroWindow,
    IntervalBeforeWindow {
        window: u32,
        interval: u32,
    },
    StatIntervalSplitsWindow {
        window: u32,
        stat_interval: u32,
    },
    OutOfRange {
        field: &'static str,
        value: f64,
        range: &'static str,
    },
    /// A field reserved for later work, set to something other than the
    /// one implemented value.
    Reserved {
        field: &'static str,
        allowed: &'static str,
    },
    /// A field whose machinery has not landed.
    Inactive {
        field: &'static str,
    },
}

impl fmt::Display for EplbConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read { path, reason } => {
                write!(f, "cannot read EPLB config {}: {reason}", path.display())
            }
            Self::Parse(e) => write!(f, "invalid EPLB config: {e}"),
            Self::ZeroWindow => f.write_str("EPLB runtime.window_steps must be > 0"),
            Self::IntervalBeforeWindow { window, interval } => write!(
                f,
                "EPLB runtime.interval_steps ({interval}) must be >= runtime.window_steps \
                 ({window})"
            ),
            Self::StatIntervalSplitsWindow {
                window,
                stat_interval,
            } => write!(
                f,
                "EPLB runtime.stat_interval_steps ({stat_interval}) must be > 0 and divide \
                 runtime.window_steps ({window})"
            ),
            Self::OutOfRange {
                field,
                value,
                range,
            } => write!(f, "EPLB {field} must be {range}, got {value}"),
            Self::Reserved { field, allowed } => {
                write!(f, "EPLB {field} is reserved; only {allowed} is implemented")
            }
            Self::Inactive { field } => write!(f, "EPLB {field} is not implemented yet"),
        }
    }
}

impl std::error::Error for EplbConfigError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(raw: &str) -> Result<EplbConfig, EplbConfigError> {
        EplbConfig::from_json(raw)
    }

    #[test]
    fn empty_object_takes_every_default() {
        let config = parse("{}").unwrap();
        assert_eq!(config, EplbConfig::default());
        let rt = &config.runtime;
        assert_eq!((rt.window_steps, rt.interval_steps), (1000, 3000));
        assert_eq!(rt.stat_interval_steps, 100);
        assert_eq!(rt.rows_per_window(), 10);
        assert_eq!(rt.initial_placement.source(), PlacementSource::Trivial);
        assert_eq!(rt.gate, GateConfig::default());
        assert_eq!(rt.apply, ApplyConfig::default());
        assert_eq!(rt.report, Report::Log);
        assert_eq!(rt.algorithm, "default");
        assert_eq!(rt.rebalance, Rebalance::Off);
    }

    #[test]
    fn full_schema_parses_and_round_trips() {
        let raw = r#"{
          "export": {
            "redundant_experts_per_gpu": 0, "max_replicas": 1
          },
          "runtime": {
            "initial_placement": { "placement": "last.placement.json" },
            "save_placement_path": "last.placement.json",
            "window_steps": 1000, "interval_steps": 3000,
            "gate": { "min_imbalance": 1.05, "min_gain": 0.02, "per_layer": true },
            "apply": { "layers_per_step": 1, "transport": "d2d",
                       "copy_threads": 1, "batching": false },
            "algorithm": "default", "rebalance": "off", "report": "prometheus",
            "debug": { "dry_run": false, "blocking_apply": false,
                       "force_rebalance": false, "dump_stats_path": null,
                       "synthetic_imbalance": null }
          }
        }"#;
        let config = parse(raw).unwrap();
        let export = config.export.as_ref().unwrap();
        assert_eq!(export.redundant_experts_per_gpu, 0);
        assert_eq!(export.max_replicas(0, 8), 1);
        assert_eq!(config.runtime.report, Report::Prometheus);
        assert_eq!(
            config.runtime.initial_placement.source(),
            PlacementSource::Placement(Path::new("last.placement.json"))
        );
        let again = parse(&serde_json::to_string(&config).unwrap()).unwrap();
        assert_eq!(again, config);
    }

    #[test]
    fn static_export_fields_are_gone() {
        for field in [
            r#""mode": "static""#,
            r#""profile": false"#,
            r#""fold_router": true"#,
            r#""stats": "snapshot.json""#,
        ] {
            assert!(
                matches!(
                    parse(&format!(r#"{{"export": {{{field}}}}}"#)),
                    Err(EplbConfigError::Parse(_))
                ),
                "{field}"
            );
        }
    }

    #[test]
    fn max_replicas_defaults_to_one_plus_slots_capped() {
        let export = ExportConfig::default();
        assert_eq!(export.max_replicas(0, 8), 1);
        assert_eq!(export.max_replicas(1, 8), 9);
        assert_eq!(export.max_replicas(2, 8), MAX_REPLICAS_LIMIT);
    }

    #[test]
    fn initial_placement_precedence() {
        let initial = |raw: &str| {
            parse(&format!(r#"{{"runtime": {{"initial_placement": {raw}}}}}"#))
                .unwrap()
                .runtime
                .initial_placement
        };
        assert_eq!(initial(r#""trivial""#).source(), PlacementSource::Trivial);
        assert_eq!(initial("{}").source(), PlacementSource::Trivial);
        assert_eq!(
            initial(r#"{"stats": "s"}"#).source(),
            PlacementSource::Stats(Path::new("s"))
        );
        assert_eq!(
            initial(r#"{"stats": "s", "placement": "p"}"#).source(),
            PlacementSource::Placement(Path::new("p"))
        );
    }

    #[test]
    fn refuses_unknown_fields_at_every_level() {
        for raw in [
            r#"{"exports": {}}"#,
            r#"{"export": {"mod": "dynamic"}}"#,
            r#"{"runtime": {"window": 5}}"#,
            r#"{"runtime": {"gate": {"gain": 0.1}}}"#,
            r#"{"runtime": {"apply": {"threads": 1}}}"#,
            r#"{"runtime": {"debug": {"verbose": true}}}"#,
            r#"{"runtime": {"initial_placement": {"path": "p"}}}"#,
        ] {
            assert!(
                matches!(parse(raw), Err(EplbConfigError::Parse(_))),
                "{raw}"
            );
        }
    }

    #[test]
    fn refuses_bad_enum_values() {
        for raw in [
            r#"{"export": {"mode": "hybrid"}}"#,
            r#"{"export": {"redundant_experts_per_gpu": "many"}}"#,
            r#"{"export": {"redundant_experts_per_gpu": -1}}"#,
            r#"{"runtime": {"report": "datadog"}}"#,
            r#"{"runtime": {"initial_placement": "random"}}"#,
        ] {
            assert!(
                matches!(parse(raw), Err(EplbConfigError::Parse(_))),
                "{raw}"
            );
        }
    }

    #[test]
    fn replica_fields_are_reserved() {
        for (raw, field) in [
            (
                r#"{"redundant_experts_per_gpu": 1}"#,
                "export.redundant_experts_per_gpu",
            ),
            (r#"{"max_replicas": 4}"#, "export.max_replicas"),
        ] {
            let err = parse(&format!(r#"{{"export": {raw}}}"#)).unwrap_err();
            assert!(
                matches!(err, EplbConfigError::Reserved { field: f, .. } if f == field),
                "{raw}: {err}"
            );
        }
        assert_eq!(
            parse(r#"{"export": {"redundant_experts_per_gpu": "auto"}}"#)
                .err()
                .map(|e| matches!(e, EplbConfigError::Parse(_))),
            Some(true)
        );
    }

    #[test]
    fn rebalance_has_no_dry_run() {
        assert!(matches!(
            parse(r#"{"runtime": {"rebalance": "dry_run"}}"#),
            Err(EplbConfigError::Parse(_))
        ));
    }

    #[test]
    fn refuses_zero_window() {
        assert_eq!(
            parse(r#"{"runtime": {"window_steps": 0}}"#),
            Err(EplbConfigError::ZeroWindow)
        );
    }

    #[test]
    fn refuses_interval_shorter_than_window() {
        assert_eq!(
            parse(r#"{"runtime": {"window_steps": 100, "interval_steps": 99}}"#),
            Err(EplbConfigError::IntervalBeforeWindow {
                window: 100,
                interval: 99
            })
        );
    }

    #[test]
    fn stat_interval_must_divide_the_window() {
        for stat_interval in [0, 300, 1001] {
            assert_eq!(
                parse(&format!(
                    r#"{{"runtime": {{"window_steps": 1000, "stat_interval_steps": {stat_interval}}}}}"#
                )),
                Err(EplbConfigError::StatIntervalSplitsWindow {
                    window: 1000,
                    stat_interval,
                })
            );
        }
        let config =
            parse(r#"{"runtime": {"window_steps": 1000, "stat_interval_steps": 250}}"#).unwrap();
        assert_eq!(config.runtime.rows_per_window(), 4);
    }

    #[test]
    fn refuses_gate_out_of_range() {
        for (raw, field) in [
            (r#"{"min_imbalance": 0.9}"#, "runtime.gate.min_imbalance"),
            (r#"{"min_gain": -0.1}"#, "runtime.gate.min_gain"),
            (r#"{"min_gain": 1.0}"#, "runtime.gate.min_gain"),
        ] {
            let err = parse(&format!(r#"{{"runtime": {{"gate": {raw}}}}}"#)).unwrap_err();
            assert!(
                matches!(err, EplbConfigError::OutOfRange { field: f, .. } if f == field),
                "{raw}: {err}"
            );
        }
    }

    #[test]
    fn refuses_reserved_values() {
        for (raw, field) in [
            (
                r#"{"apply": {"layers_per_step": 2}}"#,
                "runtime.apply.layers_per_step",
            ),
            (
                r#"{"apply": {"transport": "nccl"}}"#,
                "runtime.apply.transport",
            ),
            (
                r#"{"apply": {"copy_threads": 4}}"#,
                "runtime.apply.copy_threads",
            ),
            (r#"{"apply": {"batching": true}}"#, "runtime.apply.batching"),
            (r#"{"algorithm": "greedy"}"#, "runtime.algorithm"),
            (r#"{"rebalance": "on"}"#, "runtime.rebalance"),
        ] {
            let err = parse(&format!(r#"{{"runtime": {raw}}}"#)).unwrap_err();
            assert!(
                matches!(err, EplbConfigError::Reserved { field: f, .. } if f == field),
                "{raw}: {err}"
            );
        }
    }

    #[test]
    fn refuses_synthetic_imbalance_until_it_is_implemented() {
        let err = parse(r#"{"runtime": {"debug": {"synthetic_imbalance": 2.0}}}"#).unwrap_err();
        assert_eq!(
            err,
            EplbConfigError::Inactive {
                field: "runtime.debug.synthetic_imbalance"
            }
        );
        assert_eq!(
            err.to_string(),
            "EPLB runtime.debug.synthetic_imbalance is not implemented yet"
        );
    }

    #[test]
    fn load_reads_inline_json_or_a_file() {
        assert_eq!(
            EplbConfig::load(
                r#" {"runtime": {"window_steps": 10, "interval_steps": 10,
                                  "stat_interval_steps": 10}}"#
            )
            .unwrap()
            .runtime
            .window_steps,
            10
        );
        let path = std::env::temp_dir().join(format!("eplb-config-{}.json", std::process::id()));
        std::fs::write(&path, r#"{"runtime": {"report": "off"}}"#).unwrap();
        let loaded = EplbConfig::load(path.to_str().unwrap());
        std::fs::remove_file(&path).unwrap();
        assert_eq!(loaded.unwrap().runtime.report, Report::Off);
        assert!(matches!(
            EplbConfig::load("/nonexistent/eplb.json"),
            Err(EplbConfigError::Read { .. })
        ));
    }
}
