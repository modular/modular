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
//! `MACH_STEP_LOG=<path>` turns it on. Its first line anchors the log's clock
//! to wall time, so a log can be cut by a client's run windows:
//!
//! ```json
//! {"epoch_unix":1765100000.123456}
//! ```
//!
//! Every other line is one step. The lines are what a step-time model is
//! fitted from (`max/mach/internal/tools/sched-sim/fit_step_time.py`):
//!
//! ```json
//! {"kind":"decode","batch":42,"at":3.250117,"ms":14.213,"replicas":[[12,12,480212],[11,11,455903]],"k":0,"rows":[[4096,1,7,0]],"committed":[[7,1]]}
//! ```
//!
//! `batch` is the step's batch id, which names its profiler range
//! (`batch id=N`). `at` is when the step started, in seconds from
//! `epoch_unix`, and `ms` how
//! long its forward took. The time from one step's end to the next one's `at`
//! is what the engine spent outside the forward: scheduling, or idle. Each
//! replica is `[rows, tokens, pairs]`, an
//! [`engine_core::ready_batch::ReplicaLoad`]. `k` is the drafts a verify step
//! checks per row, each of `rows` is `[cached, fed, request id, masked]` at
//! dispatch (`fed` counts the drafts, `masked` is 1 for a grammar-masked
//! row), and each of `committed` is `[request id, tokens]` at retire, which
//! shows a request's last commit that no later dispatch would.
//!
//! The overlap loop launches a step before the one ahead of it has finished,
//! so there `ms` runs from the previous step's completion, and a line also
//! says how the loop ran the step ([`Overlapped`]), before `k`:
//!
//! ```json
//! {"kind":"decode","batch":42,"at":3.250117,"ms":14.213,"replicas":[[12,12,480212]],"end":3.271004,"launch_ms":0.412,"retire":"pipelined","k":0,"rows":[],"committed":[]}
//! ```

use std::{
    fmt::Write as _,
    fs::File,
    io::Write as _,
    sync::{Mutex, OnceLock},
    time::{Duration, Instant, SystemTime},
};

use engine_core::ready_batch::{ExecutionResult, ReadyBatch, ReplicaLoad, SpecStepPlan};
use engine_telemetry::metrics::BatchKind;
use smallvec::SmallVec;
use tracing::warn;

/// How the overlap loop ran one step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Overlapped<'a> {
    /// How long the launch call took.
    pub(crate) launch: Duration,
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
            Ok(mut file) => {
                let epoch = SystemTime::now()
                    .duration_since(SystemTime::UNIX_EPOCH)
                    .unwrap_or_default()
                    .saturating_sub(started.elapsed());
                if let Err(err) = writeln!(file, r#"{{"epoch_unix":{:.6}}}"#, epoch.as_secs_f64()) {
                    warn!("MACH_STEP_LOG: cannot write the header: {err}");
                }
                Some(Log {
                    file: Mutex::new(file),
                    epoch: started,
                })
            }
            Err(err) => {
                warn!(path = %path.display(), "MACH_STEP_LOG: cannot write the step log: {err}");
                None
            }
        }
    })
    .as_ref()
}

/// One row as dispatched.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowLoad {
    pub(crate) cached: usize,
    /// The tokens it feeds, a verify row's drafts included.
    pub(crate) fed: usize,
    pub(crate) id: u64,
    pub(crate) masked: bool,
}

/// What one step runs, taken at dispatch.
#[derive(Clone, Debug)]
pub(crate) struct StepLoad {
    pub(crate) batch: u64,
    pub(crate) replicas: SmallVec<[ReplicaLoad; 2]>,
    /// The drafts a verify step checks per row; 0 otherwise.
    pub(crate) drafts: usize,
    pub(crate) rows: Vec<RowLoad>,
}

/// What `batch`, dispatched at `started`, runs, when the log is on. Taken at
/// dispatch, because execution may change the batch.
pub(crate) fn loads(batch: &ReadyBatch, started: Instant) -> Option<StepLoad> {
    log(started)?;
    let drafts = match batch.spec_plan {
        SpecStepPlan::Verify { k } => k,
        _ => 0,
    };
    let rows = (batch.sequences.iter())
        .map(|seq| RowLoad {
            cached: seq.cached_token_count,
            fed: seq.active_tokens.len() + if seq.is_prefilling { 0 } else { drafts },
            id: seq.id.0,
            masked: seq.token_mask.is_some(),
        })
        .collect();
    Some(StepLoad {
        batch: batch.batch_id,
        replicas: batch.replica_loads(),
        drafts,
        rows,
    })
}

/// Appends one step. A line is written whole, so a killed engine leaves no
/// partial one.
pub(crate) fn record(
    kind: BatchKind,
    load: &StepLoad,
    started: Instant,
    duration: Duration,
    overlapped: Option<&Overlapped<'_>>,
    result: &ExecutionResult,
) {
    let Some(log) = log(started) else {
        return;
    };
    let at = started.saturating_duration_since(log.epoch);
    let overlapped = overlapped.map(|step| (step, step.end.saturating_duration_since(log.epoch)));
    let committed: Vec<(u64, usize)> = (result.batch.sequences.iter())
        .zip(&result.sampled_tokens)
        .map(|(seq, tokens)| (seq.id.0, tokens.len()))
        .collect();
    let line = line(kind, load, at, duration, overlapped, &committed);
    let mut file = log.file.lock().expect("step log mutex poisoned");
    if let Err(err) = file.write_all(line.as_bytes()) {
        warn!("MACH_STEP_LOG: dropping a step: {err}");
    }
}

/// `items` written by `item`, comma-separated, inside brackets.
fn list<T>(line: &mut String, items: &[T], item: impl Fn(&mut String, &T)) {
    line.push('[');
    for (i, x) in items.iter().enumerate() {
        if i > 0 {
            line.push(',');
        }
        item(line, x);
    }
    line.push(']');
}

/// One line. An overlapped step comes with when it ended, on the log's clock;
/// `committed` is each row's request id and the tokens it committed.
fn line(
    kind: BatchKind,
    load: &StepLoad,
    at: Duration,
    duration: Duration,
    overlapped: Option<(&Overlapped<'_>, Duration)>,
    committed: &[(u64, usize)],
) -> String {
    let (at, ms) = (at.as_secs_f64(), duration.as_secs_f64() * 1e3);
    let mut line = format!(
        r#"{{"kind":"{}","batch":{},"at":{at:.6},"ms":{ms:.3},"replicas":"#,
        kind.label(),
        load.batch
    );
    list(&mut line, &load.replicas, |l, r| {
        let _ = write!(l, "[{},{},{}]", r.rows, r.tokens, r.pairs);
    });
    if let Some((step, end)) = overlapped {
        let _ = write!(
            line,
            r#","end":{:.6},"launch_ms":{:.3},"retire":"{}""#,
            end.as_secs_f64(),
            step.launch.as_secs_f64() * 1e3,
            step.retire,
        );
    }
    let _ = write!(line, r#","k":{},"rows":"#, load.drafts);
    list(&mut line, &load.rows, |l, r| {
        let _ = write!(
            l,
            "[{},{},{},{}]",
            r.cached,
            r.fed,
            r.id,
            u8::from(r.masked)
        );
    });
    line.push_str(r#","committed":"#);
    list(&mut line, committed, |l, (id, n)| {
        let _ = write!(l, "[{id},{n}]");
    });
    line.push_str("}\n");
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(replicas: &[(usize, usize, u64)], drafts: usize, rows: Vec<RowLoad>) -> StepLoad {
        StepLoad {
            batch: 42,
            replicas: (replicas.iter())
                .map(|&(rows, tokens, pairs)| ReplicaLoad {
                    rows,
                    tokens,
                    pairs,
                })
                .collect(),
            drafts,
            rows,
        }
    }

    /// The format `fit_step_time.py` reads.
    #[test]
    fn a_step_is_one_json_line_of_its_time_each_replicas_load_and_its_rows() {
        let row = RowLoad {
            cached: 4096,
            fed: 6,
            id: 7,
            masked: false,
        };
        assert_eq!(
            line(
                BatchKind::Decode,
                &load(&[(12, 12, 480_212), (11, 11, 455_903)], 5, vec![row]),
                Duration::from_micros(3_250_117),
                Duration::from_micros(14_213),
                None,
                &[(7, 3)],
            ),
            "{\"kind\":\"decode\",\"batch\":42,\"at\":3.250117,\"ms\":14.213,\
             \"replicas\":[[12,12,480212],[11,11,455903]],\
             \"k\":5,\"rows\":[[4096,6,7,0]],\"committed\":[[7,3]]}\n"
        );
    }

    /// The fields that separate an overlapped step's launch, forward and
    /// retire.
    #[test]
    fn an_overlapped_step_also_says_how_the_loop_ran_it() {
        let step = Overlapped {
            launch: Duration::from_micros(412),
            end: Instant::now(),
            retire: "pipelined",
        };
        assert_eq!(
            line(
                BatchKind::Decode,
                &load(&[(12, 12, 480_212)], 0, Vec::new()),
                Duration::from_micros(3_250_117),
                Duration::from_micros(14_213),
                Some((&step, Duration::from_micros(3_271_004))),
                &[],
            ),
            "{\"kind\":\"decode\",\"batch\":42,\"at\":3.250117,\"ms\":14.213,\
             \"replicas\":[[12,12,480212]],\"end\":3.271004,\"launch_ms\":0.412,\
             \"retire\":\"pipelined\",\"k\":0,\"rows\":[],\"committed\":[]}\n"
        );
    }
}
