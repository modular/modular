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
//! The opt-in step log: one JSON line per executed batch, with what each
//! replica's forward ran and how long the step took.
//!
//! `MACH_STEP_LOG=<path>` turns it on. The lines are what a step-time model is
//! fitted from (`max/mach/tools/sched-sim/fit_step_time.py`):
//!
//! ```json
//! {"kind":"decode","at":3.250117,"ms":14.213,"replicas":[[12,12,480212],[11,11,455903]]}
//! ```
//!
//! `at` is when the step started, in seconds from the first one, and `ms` how
//! long its forward took. The time from one step's end to the next one's `at`
//! is what the engine spent outside the forward: scheduling, or idle. Each
//! replica is `[rows, tokens, pairs]`, an
//! [`engine_core::ready_batch::ReplicaLoad`].
//!
//! The overlap loop launches a step before the one ahead of it has finished,
//! so there `ms` runs from the previous step's completion, and a line also
//! says how the loop ran the step ([`Overlapped`]):
//!
//! ```json
//! {"kind":"decode","at":3.250117,"ms":14.213,"replicas":[[12,12,480212]],"end":3.271004,"launch_ms":0.412,"sync":false,"retire":"pipelined"}
//! ```

use std::{
    fmt::Write as _,
    fs::File,
    io::Write as _,
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};

use engine_core::ready_batch::{ReadyBatch, ReplicaLoad};
use engine_telemetry::metrics::BatchKind;
use smallvec::SmallVec;
use tracing::warn;

/// How the overlap loop ran one step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Overlapped<'a> {
    /// How long the launch call took. A synchronous step's forward is inside
    /// it.
    pub(crate) launch: Duration,
    /// The executor ran the step inside its launch, not behind the step in
    /// flight.
    pub(crate) synchronous: bool,
    /// When its retire returned.
    pub(crate) end: Instant,
    /// Where the loop retired it: `pipelined` after the next step launched,
    /// any other site before.
    pub(crate) retire: &'a str,
}

struct Log {
    file: Mutex<File>,
    /// When the first step started, which the log's times count from.
    epoch: Instant,
}

/// The log, opened on the first step, which started at `started`; `None` when
/// it is off.
fn log(started: Instant) -> Option<&'static Log> {
    static LOG: OnceLock<Option<Log>> = OnceLock::new();
    LOG.get_or_init(|| {
        let path = std::env::var_os("MACH_STEP_LOG")?;
        match File::create(&path) {
            Ok(file) => Some(Log {
                file: Mutex::new(file),
                epoch: started,
            }),
            Err(err) => {
                warn!(path = %path.display(), "MACH_STEP_LOG: cannot write the step log: {err}");
                None
            }
        }
    })
    .as_ref()
}

/// What `batch`, dispatched at `started`, runs on each replica, when the log
/// is on. Taken at dispatch, because execution may change the batch.
pub(crate) fn loads(batch: &ReadyBatch, started: Instant) -> Option<SmallVec<[ReplicaLoad; 2]>> {
    log(started).map(|_| batch.replica_loads())
}

/// Appends one step. A line is written whole, so a killed engine leaves no
/// partial one.
pub(crate) fn record(
    kind: BatchKind,
    loads: &[ReplicaLoad],
    started: Instant,
    duration: Duration,
    overlapped: Option<&Overlapped<'_>>,
) {
    let Some(log) = log(started) else {
        return;
    };
    let at = started.saturating_duration_since(log.epoch);
    let overlapped = overlapped.map(|step| (step, step.end.saturating_duration_since(log.epoch)));
    let line = line(kind, loads, at, duration, overlapped);
    let mut file = log.file.lock().expect("step log mutex poisoned");
    if let Err(err) = file.write_all(line.as_bytes()) {
        warn!("MACH_STEP_LOG: dropping a step: {err}");
    }
}

/// One line. An overlapped step comes with when it ended, on the log's clock.
fn line(
    kind: BatchKind,
    loads: &[ReplicaLoad],
    at: Duration,
    duration: Duration,
    overlapped: Option<(&Overlapped<'_>, Duration)>,
) -> String {
    let (at, ms) = (at.as_secs_f64(), duration.as_secs_f64() * 1e3);
    let mut line = format!(
        r#"{{"kind":"{}","at":{at:.6},"ms":{ms:.3},"replicas":["#,
        kind.label()
    );
    for (replica, load) in loads.iter().enumerate() {
        let comma = if replica == 0 { "" } else { "," };
        let _ = write!(
            line,
            "{comma}[{},{},{}]",
            load.rows, load.tokens, load.pairs
        );
    }
    line.push(']');
    if let Some((step, end)) = overlapped {
        let _ = write!(
            line,
            r#","end":{:.6},"launch_ms":{:.3},"sync":{},"retire":"{}""#,
            end.as_secs_f64(),
            step.launch.as_secs_f64() * 1e3,
            step.synchronous,
            step.retire,
        );
    }
    line.push_str("}\n");
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The format `fit_step_time.py` reads.
    #[test]
    fn a_step_is_one_json_line_of_its_time_and_each_replicas_load() {
        let load = |rows, tokens, pairs| ReplicaLoad {
            rows,
            tokens,
            pairs,
        };
        assert_eq!(
            line(
                BatchKind::Decode,
                &[load(12, 12, 480_212), load(11, 11, 455_903)],
                Duration::from_micros(3_250_117),
                Duration::from_micros(14_213),
                None,
            ),
            "{\"kind\":\"decode\",\"at\":3.250117,\"ms\":14.213,\
             \"replicas\":[[12,12,480212],[11,11,455903]]}\n"
        );
    }

    /// The fields that separate an overlapped step's launch, forward and
    /// retire.
    #[test]
    fn an_overlapped_step_also_says_how_the_loop_ran_it() {
        let step = Overlapped {
            launch: Duration::from_micros(412),
            synchronous: false,
            end: Instant::now(),
            retire: "pipelined",
        };
        let load = ReplicaLoad {
            rows: 12,
            tokens: 12,
            pairs: 480_212,
        };
        assert_eq!(
            line(
                BatchKind::Decode,
                &[load],
                Duration::from_micros(3_250_117),
                Duration::from_micros(14_213),
                Some((&step, Duration::from_micros(3_271_004))),
            ),
            "{\"kind\":\"decode\",\"at\":3.250117,\"ms\":14.213,\
             \"replicas\":[[12,12,480212]],\"end\":3.271004,\"launch_ms\":0.412,\
             \"sync\":false,\"retire\":\"pipelined\"}\n"
        );
    }
}
