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
//! `sched-sim`: replays a trace through the engine's real scheduler and KV
//! pool in virtual time, with a fitted step-time model in place of the
//! forward pass. See `max/mach/docs/sched-sim.md`.

use std::{path::PathBuf, process::ExitCode, time::Instant};

use clap::Parser;
use sched_sim::{config::RunConfig, report, sim::Sim};
use serde_json::Value;

#[derive(Debug, Parser)]
#[command(about = "Replays a trace through the engine's scheduler in virtual time")]
struct Cli {
    /// The run's configuration, a JSON file.
    #[arg(long)]
    config: PathBuf,
    /// The trace to replay, one session per line. A sweep (`load.levels`)
    /// names a trace per level instead.
    #[arg(long)]
    trace: Option<PathBuf>,
    /// Sets one value of the configuration, by its dotted path:
    /// `--set engine.dp_prefill_max_hold_us=2000000`.
    #[arg(long = "set", value_name = "PATH=VALUE")]
    set: Vec<String>,
    /// Writes one JSON line per request here.
    #[arg(long)]
    requests: Option<PathBuf>,
    /// Writes one JSON line per step here: its kind, start, time and rows.
    #[arg(long)]
    steps: Option<PathBuf>,
}

fn main() -> ExitCode {
    match run(&Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("sched-sim: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: &Cli) -> Result<(), String> {
    let config = load_config(cli)?;
    config.validate()?;
    let traces = config.traces(cli.trace.as_deref())?;
    let started = Instant::now();
    let run = Sim::sweep(&config, traces)?.run()?;
    let summary = report::summary(&config, &run, started.elapsed());
    if let Some(path) = &cli.requests {
        report::write_requests(path, &run)?;
    }
    if let Some(path) = &cli.steps {
        report::write_steps(path, &run)?;
    }
    println!("{summary:#}");
    Ok(())
}

fn load_config(cli: &Cli) -> Result<RunConfig, String> {
    let path = cli.config.display();
    let text = std::fs::read_to_string(&cli.config).map_err(|e| format!("{path}: {e}"))?;
    let mut config: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    for assignment in &cli.set {
        set(&mut config, assignment)?;
    }
    let dir = cli.config.parent().unwrap_or(std::path::Path::new("."));
    RunConfig::from_value(config, dir).map_err(|e| format!("{path}: {e}"))
}

/// Applies one `path.to.key=value` assignment to `config`. The value is JSON
/// when it parses as JSON, else a string.
fn set(config: &mut Value, assignment: &str) -> Result<(), String> {
    let (path, value) = assignment
        .split_once('=')
        .ok_or(format!("--set {assignment}: expected PATH=VALUE"))?;
    let value = serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_owned()));
    let mut node = config;
    let mut keys = path.split('.').peekable();
    while let Some(key) = keys.next() {
        let map = node.as_object_mut().ok_or(format!(
            "--set {path}: '{key}' is inside a value, not a table"
        ))?;
        if keys.peek().is_none() {
            map.insert(key.to_owned(), value);
            break;
        }
        node = map
            .entry(key)
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
    }
    Ok(())
}
