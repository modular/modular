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
//! What the schedule and scorecard tests share: the Gemma 4 deployments, the
//! run, and the golden files.

#![allow(dead_code)] // each test binary uses its own part

use std::path::{Path, PathBuf};

use sched_sim::{
    config::{RunConfig, merge_patch},
    sim::{Run, Sim},
    trace::Session,
};
use serde_json::{Value, json};

/// Set to rewrite the golden files from this run instead of checking them.
pub const REGEN: &str = "SCHED_SIM_REGEN";

pub fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Gemma 4 31B with its 1xB200 step-time fit, on `replicas` B200s, one
/// attention replica each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Deployment {
    pub replicas: usize,
}

pub const DP1: Deployment = Deployment { replicas: 1 };
pub const DP2: Deployment = Deployment { replicas: 2 };
pub const DP4: Deployment = Deployment { replicas: 4 };
pub const DP8: Deployment = Deployment { replicas: 8 };

impl Deployment {
    pub fn name(self) -> String {
        format!("dp{}", self.replicas)
    }

    /// The artifact patch that spreads the export over `replicas` devices.
    fn artifact_patch(self) -> Value {
        let devices: Vec<Value> = (0..self.replicas)
            .map(|id| json!({"type": "gpu", "id": id}))
            .collect();
        json!({"engine_config": {"devices": devices, "parallel": {"dp": self.replicas}}})
    }
}

/// The data-parallel prefill hold the tests run under unless an arm sets
/// its own: the 1.5 s ceiling MiniMax-M3.1 serves on. The engine's default
/// is off.
pub const HOLD_US: u64 = 1_500_000;

fn held() -> Value {
    json!({"engine": {"dp_prefill_max_hold_us": HOLD_US}})
}

/// The configuration of a run: the 1xB200 example (its artifact, pool and
/// step times) on `deployment`, with `patch` merged over it. A patch may set
/// `artifact_patch` too; it merges over the deployment's.
pub fn config(deployment: Deployment, patch: &Value) -> RunConfig {
    let example = crate_dir().join("example");
    let text = std::fs::read_to_string(example.join("gemma-4-31B-1xB200.json"))
        .expect("the example configuration");
    let mut value: Value = serde_json::from_str(&text).expect("the example parses");
    let mut artifact = value["artifact_patch"].take();
    merge_patch(&mut artifact, &deployment.artifact_patch());
    if let Some(more) = patch.get("artifact_patch") {
        merge_patch(&mut artifact, more);
    }
    merge_patch(&mut value, &held());
    merge_patch(&mut value, patch);
    value["artifact_patch"] = artifact;
    let config = RunConfig::from_value(value, &example).expect("a valid configuration");
    config.validate().expect("a runnable configuration");
    config
}

/// The configuration of `example/<name>` with `patch` merged over it.
pub fn example(name: &str, patch: &Value) -> RunConfig {
    let example = crate_dir().join("example");
    let text = std::fs::read_to_string(example.join(name)).expect("the example configuration");
    let mut value: Value = serde_json::from_str(&text).expect("the example parses");
    merge_patch(&mut value, &held());
    merge_patch(&mut value, patch);
    let config = RunConfig::from_value(value, &example).expect("a valid configuration");
    config.validate().expect("a runnable configuration");
    config
}

/// Runs `trace` under `config` and checks what every run must hold.
pub fn run(config: &RunConfig, trace: Vec<Session>) -> Run {
    let run = Sim::new(config, trace)
        .expect("the scheduler builds")
        .run()
        .expect("the run ends");
    run.check_invariants().expect("the run's invariants");
    run
}

/// Checks `actual` against the golden file `testdata/<path>`, or rewrites it
/// when [`REGEN`] is set.
pub fn golden(path: &str, actual: &str) {
    let file = crate_dir().join("testdata").join(path);
    if std::env::var_os(REGEN).is_some() {
        std::fs::create_dir_all(file.parent().expect("a directory")).expect("the directory");
        std::fs::write(&file, actual).expect("the golden file is written");
        return;
    }
    let expected = std::fs::read_to_string(&file).unwrap_or_default();
    if expected != actual {
        let diff = first_difference(&expected, actual);
        panic!(
            "{} differs from this run{diff}\n\n--- this run ---\n{actual}\n\
             Rerun with {REGEN}=1 to accept it, and read the diff before committing.",
            show(&file),
        );
    }
}

fn first_difference(expected: &str, actual: &str) -> String {
    let (mut e, mut a) = (expected.lines(), actual.lines());
    for line in 1.. {
        match (e.next(), a.next()) {
            (None, None) => break,
            (x, y) if x == y => {}
            (x, y) => {
                return format!(
                    " at line {line}:\n  golden: {}\n  run:    {}",
                    x.unwrap_or("<end>"),
                    y.unwrap_or("<end>")
                );
            }
        }
    }
    String::new()
}

fn show(file: &Path) -> String {
    file.strip_prefix(crate_dir())
        .unwrap_or(file)
        .display()
        .to_string()
}

/// `x` to three significant figures, for tables whose last digit should not
/// churn.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // a digit count
pub fn sig3(x: f64) -> String {
    if x == 0.0 || !x.is_finite() {
        return format!("{x}");
    }
    let digits = 2 - x.abs().log10().floor() as i32;
    if digits <= 0 {
        let scale = 10_f64.powi(-digits);
        format!("{}", (x / scale).round() * scale)
    } else {
        format!("{:.*}", digits as usize, x)
    }
}
