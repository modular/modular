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
//! Exact schedules: small traces through the engine's scheduler, each step's
//! rows and tokens pinned in `testdata/schedules/<case>.txt`.
//!
//! A case runs one trace under one or more arms, each an engine-cli flag
//! setting, so its golden file shows how the flag changes the schedule. A
//! scheduling change that moves any step shows up as a diff of these files;
//! regenerate them with `SCHED_SIM_REGEN=1` and read the diff.
//!
//! ```text
//! SCHED_SIM_REGEN=1 cargo test -p sched-sim --release --test schedules
//! ```

#![allow(
    // Token counts and times in these tables stay far below 2^52.
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::format_collect,
    clippy::similar_names
)]

mod support;

use std::fmt::Write as _;

use sched_sim::{
    report::{PeerCopies, Scorecard, Stall, schedule_table},
    sim::Run,
    trace,
};
use serde_json::{Value, json};
use support::{DP1, DP4, Deployment, config, golden, run, sig3};

/// One flag setting a case runs under: its engine-cli flags, and the
/// configuration patch that sets them.
struct Arm {
    flags: &'static str,
    patch: Value,
}

fn arm(flags: &'static str, patch: Value) -> Arm {
    Arm { flags, patch }
}

fn default() -> Arm {
    arm("(defaults)", json!({}))
}

/// A trace, and what it is, for the golden file's header.
struct Workload {
    about: &'static str,
    sessions: Vec<Value>,
}

/// One session of one request: `prompt` tokens of its own stream, sent
/// `at_s` after the run starts.
fn prompt(stream: u64, prompt: usize, out: usize, at_s: f64) -> Value {
    json!({"requests": [{"prompt": [[stream, 0, prompt]], "out": out, "delay": at_s}]})
}

/// Runs `workload` under each arm on `deployment`, with `common` patched into
/// every arm, and checks the golden file of `case`: each arm's schedule, then
/// one table of every arm's totals.
fn case(case: &str, deployment: Deployment, common: &Value, workload: &Workload, arms: &[Arm]) {
    let text: String = (workload.sessions.iter())
        .map(|s| format!("{s}\n"))
        .collect();
    let sessions = workload.sessions.len();
    let mut out = String::new();
    let _ = writeln!(out, "# {case}");
    let _ = writeln!(
        out,
        "# gemma-4-31B-it {}: {}",
        deployment.name(),
        workload.about
    );
    let mut totals = Vec::new();
    for arm in arms {
        let mut patch = json!({"load": {"concurrency": sessions}});
        sched_sim::config::merge_patch(&mut patch, common);
        sched_sim::config::merge_patch(&mut patch, &arm.patch);
        if patch["load"].get("rate").is_some() {
            // An open-loop arm drops the closed loop's concurrency.
            patch["load"]["concurrency"] = Value::Null;
        }
        let config = config(deployment, &patch);
        let run = run(&config, trace::parse(&text).expect("a valid trace"));
        totals.push(Totals::of(&Scorecard::of(&config, &run), &run));
        let _ = writeln!(out, "\n## {}\n", arm.flags);
        out.push_str(&schedule_table(&run));
    }
    let _ = writeln!(out, "\n## totals\n");
    let dp = deployment.replicas > 1;
    let _ = writeln!(out, "{}", Totals::header(dp));
    for (arm, totals) in arms.iter().zip(&totals) {
        let _ = writeln!(out, "{}  {}", totals.row(dp), arm.flags);
    }
    for (arm, totals) in arms.iter().zip(&totals) {
        if totals.preemptions > 0 {
            let _ = writeln!(out, "! {}: {} preemptions", arm.flags, totals.preemptions);
        }
        let copies = &totals.peer_copies;
        if copies.batches > 0 {
            let _ = writeln!(
                out,
                "peer copies, {}: {} batches, {} MiB, {} ms a batch",
                arm.flags,
                copies.batches,
                sig3(copies.gib * 1024.0),
                sig3(copies.wait_ms),
            );
        }
    }
    out.push_str(LEGEND);
    golden(&format!("schedules/{case}.txt"), &out);
}

const LEGEND: &str = "
step: the step's number, or a range of consecutive steps that ran the same rows (xN in kind).
t_ms: when the (first) step started. dur_ms: how long it ran (the mean over a folded range).
kind: prefill, decode, or mixed (prompt and decode rows in one step). pf/dec: prompt rows /
decode rows. in_tok: tokens computed, the prompt tokens and one a decode row. hit_tok: prompt
tokens the prefix cache held for requests scheduled for the first time. out_tok: output tokens
delivered. queued: requests waiting for their first step. run: requests running. done: requests
finished.
bs/replica, in_toks/replica, stall_ms/replica (DP only): each replica's rows, in_tok, and time
stalled, idle on the slowest replica to end the step, replica 0 first.
totals: pf_steps are steps with prompt tokens; queue (arrival to first step), ttft, tpot and e2e
(arrival to last token) in ms over the requests; end_ms is when the last step finished. pf_stall_ms, dec_stall_ms (DP only):
replica stalls summed over steps with prompt tokens and over decode-only steps; pf_stall%,
dec_stall%: those over the same steps' replica time (step time times replicas). A `!` line
reports KV preemptions. peer copies: the batches of prefix pages copied from a peer replica, one
per destination device a step, the MiB they moved, and the mean time from a batch's submit to
its completion.
";

/// A run's totals, for the table at the end of the file.
struct Totals {
    steps: usize,
    prefill_steps: u64,
    in_tok: usize,
    hit_tok: usize,
    out_tok: usize,
    queue_mean_ms: f64,
    queue_max_ms: f64,
    ttft_mean_ms: f64,
    ttft_max_ms: f64,
    tpot_mean_ms: f64,
    e2e_mean_ms: f64,
    e2e_max_ms: f64,
    end_ms: f64,
    preemptions: u64,
    prefill_stall: Stall,
    decode_stall: Stall,
    peer_copies: PeerCopies,
}

impl Totals {
    fn header(dp: bool) -> String {
        let stalls = if dp {
            "  pf_stall_ms pf_stall%  dec_stall_ms dec_stall%"
        } else {
            ""
        };
        format!(
            "steps pf_steps  in_tok hit_tok out_tok  queue_mean queue_max  ttft_mean ttft_max  tpot_mean  e2e_mean e2e_max  end_ms{stalls}  flags"
        )
    }

    fn of(card: &Scorecard, run: &Run) -> Self {
        let steps = run.steps();
        Self {
            steps: steps.len(),
            prefill_steps: card.prefill_steps,
            in_tok: steps.iter().map(|s| s.total().input_tokens()).sum(),
            hit_tok: card.cached_tokens,
            out_tok: steps.iter().map(|s| s.total().output_tokens).sum(),
            queue_mean_ms: card.queue_s.mean * 1e3,
            queue_max_ms: card.queue_s.max * 1e3,
            ttft_mean_ms: card.ttft_s.mean * 1e3,
            ttft_max_ms: card.ttft_s.max * 1e3,
            tpot_mean_ms: card.tpot_ms.mean,
            e2e_mean_ms: card.latency_s.mean * 1e3,
            e2e_max_ms: card.latency_s.max * 1e3,
            end_ms: steps
                .last()
                .map_or(0.0, |s| (s.at_ns + s.took_ns) as f64 / 1e6),
            preemptions: card.preemptions,
            prefill_stall: card.data_parallel.prefill_stall,
            decode_stall: card.data_parallel.decode_stall,
            peer_copies: card.peer_copies,
        }
    }

    fn row(&self, dp: bool) -> String {
        let mut row = format!(
            "{:>5} {:>8} {:>7} {:>7} {:>7} {:>11} {:>9} {:>10} {:>8} {:>10} {:>9} {:>7} {:>7}",
            self.steps,
            self.prefill_steps,
            self.in_tok,
            self.hit_tok,
            self.out_tok,
            sig3(self.queue_mean_ms),
            sig3(self.queue_max_ms),
            sig3(self.ttft_mean_ms),
            sig3(self.ttft_max_ms),
            sig3(self.tpot_mean_ms),
            sig3(self.e2e_mean_ms),
            sig3(self.e2e_max_ms),
            sig3(self.end_ms),
        );
        if dp {
            let _ = write!(
                row,
                "  {:>11} {:>9}  {:>12} {:>10}",
                sig3(self.prefill_stall.seconds * 1e3),
                format!("{:.1}", self.prefill_stall.share * 100.0),
                sig3(self.decode_stall.seconds * 1e3),
                format!("{:.1}", self.decode_stall.share * 100.0),
            );
        }
        row
    }
}

/// Prompts longer than the 8,192-token budget are split into chunks; with
/// multi-prefill a step packs chunks of several prompts.
#[test]
fn chunked_prefill() {
    case(
        "chunked_prefill",
        DP1,
        &json!({}),
        &Workload {
            about: "4 prompts of 6,000 tokens, 32 out each, all at t=0",
            sessions: (1..=4).map(|s| prompt(s, 6_000, 32, 0.0)).collect(),
        },
        &[default()],
    );
}

/// In-flight batching mixes prompt chunks into decode steps.
#[test]
fn in_flight_batching() {
    let mut sessions: Vec<Value> = (1..=8).map(|s| prompt(s, 512, 48, 0.0)).collect();
    sessions.extend((9..=10).map(|s| prompt(s, 6_000, 8, 0.2)));
    case(
        "in_flight_batching",
        DP1,
        &json!({}),
        &Workload {
            about: "8 decoders (512 in, 48 out) at t=0; 2 prompts of 6,000 at t=0.2 s",
            sessions,
        },
        &[
            default(),
            arm(
                "--enable-in-flight-batching",
                json!({"policy": {"enable_in_flight_batching": true}}),
            ),
        ],
    );
}

/// Prefix-aware prefill holds a follower whose long prefix a leader is still
/// computing, so the follower reuses the leader's pages.
#[test]
fn prefix_aware_prefill() {
    let shared = |stream: u64| json!({"requests": [{"prompt": [[0, 0, 12_000], [stream, 0, 200]], "out": 16}]});
    case(
        "prefix_aware_prefill",
        DP1,
        &json!({}),
        &Workload {
            about: "3 prompts sharing a 12,000-token prefix plus 200 of their own, at t=0",
            sessions: (1..=3).map(shared).collect(),
        },
        &[
            default(),
            arm(
                "--no-enable-prefix-caching",
                json!({"engine": {"enable_prefix_caching": false}}),
            ),
        ],
    );
}

/// A session's later turns find its earlier turns' pages in the prefix cache.
#[test]
fn multi_turn_prefix_reuse() {
    let session = json!({"requests": [
        {"prompt": [[1, 0, 3_000]], "out": 64},
        {"prompt": [[1, 0, 3_000], [2, 0, 1_000]], "out": 64, "delay": 0.5},
        {"prompt": [[1, 0, 3_000], [2, 0, 1_000], [3, 0, 1_000]], "out": 64, "delay": 0.5},
    ]});
    case(
        "multi_turn_prefix_reuse",
        DP1,
        &json!({}),
        &Workload {
            about: "one session of 3 turns, each its predecessor's prompt plus 1,000 tokens",
            sessions: vec![session],
        },
        &[
            default(),
            arm(
                "--no-enable-prefix-caching",
                json!({"engine": {"enable_prefix_caching": false}}),
            ),
        ],
    );
}

/// Follow-up turns whose conversation is mostly cached queue beside long
/// fresh prompts. Each cohort fill sizes a follow-up by the tokens its claim
/// computes, not its whole conversation, so the long prompts take the rest of
/// the budget instead of leaving it unused.
#[test]
fn cached_followups_beside_long_prompts() {
    let followup = |s: u64| {
        json!({"requests": [
            {"prompt": [[s, 0, 3_000]], "out": 2},
            {"prompt": [[s, 0, 3_000], [s + 10, 0, 300]], "out": 8},
        ]})
    };
    let mut sessions: Vec<Value> = (1..=3).map(followup).collect();
    sessions.extend((8..=9).map(|s| prompt(s, 15_000, 8, 0.45)));
    case(
        "cached_followups_beside_long_prompts",
        DP1,
        &json!({}),
        &Workload {
            about: "3 sessions of 3,000 tokens (2 out) then a 300-token follow-up turn, at t=0; \
                    two 15,000-token prompts at t=0.45 s",
            sessions,
        },
        &[
            default(),
            arm(
                "--scheduling-strategy sjf",
                json!({"policy": {"prefill_strategy": "sjf"}}),
            ),
        ],
    );
}

/// The artifact's batch size caps the rows a step carries.
#[test]
fn batch_size_cap() {
    case(
        "batch_size_cap",
        DP1,
        &json!({"artifact_patch": {"engine_config": {"max_batch_size": 4,
                                                     "capture": {"max_batch_size": 4}}}}),
        &Workload {
            about: "8 prompts of 300 tokens, 16 out each, at t=0; max_batch_size 4",
            sessions: (1..=8).map(|s| prompt(s, 300, 16, 0.0)).collect(),
        },
        &[default()],
    );
}

/// Data parallelism: prompts spread over the replicas by the placement rule
/// (a free seat, then the fewest queued prompt tokens).
#[test]
fn dp_placement() {
    let sessions = vec![
        prompt(1, 6_000, 16, 0.0),
        prompt(2, 500, 16, 0.0),
        prompt(3, 500, 16, 0.0),
        prompt(4, 500, 16, 0.0),
        prompt(5, 500, 16, 0.0),
        prompt(6, 3_000, 16, 0.0),
        prompt(7, 3_000, 16, 0.0),
        prompt(8, 3_000, 16, 0.0),
    ];
    case(
        "dp_placement",
        DP4,
        &json!({}),
        &Workload {
            about: "8 prompts at t=0: one of 6,000, four of 500, three of 3,000; 16 out each",
            sessions,
        },
        &[default()],
    );
}

/// In-flight batching under data parallelism: a replica with decoders and a
/// prompt mixes them into one step without `--enable-in-flight-batching`,
/// the prompt uncapped beside them, while the other replicas decode. The DP
/// prefill hold is on by default but releases the lone prompt here (no
/// partner prompts arrive). Without speculation,
/// `--no-enable-in-flight-batching` changes nothing: it turns off mixed
/// verify only, so every arm runs the same steps.
#[test]
fn dp_in_flight_batching() {
    let mut sessions: Vec<Value> = (1..=8).map(|s| prompt(s, 512, 48, 0.0)).collect();
    sessions.push(prompt(9, 6_000, 8, 0.2));
    case(
        "dp_in_flight_batching",
        DP4,
        &json!({}),
        &Workload {
            about: "8 decoders (512 in, 48 out) at t=0; one prompt of 6,000 at t=0.2 s",
            sessions,
        },
        &[
            default(),
            arm(
                "--enable-in-flight-batching",
                json!({"policy": {"enable_in_flight_batching": true}}),
            ),
            arm(
                "--dp-prefill-max-hold-us 20000",
                json!({"engine": {"dp_prefill_max_hold_us": 20_000}}),
            ),
            arm(
                "--no-enable-in-flight-batching",
                json!({"engine": {"no_enable_in_flight_batching": true}}),
            ),
        ],
    );
}

/// The DP prefill hold: a lone prompt beside the decoders waits for prompts
/// to land on the other replicas, up to the ceiling; prompts on every
/// replica run at once. Without mixing
/// (`--no-enable-in-flight-batching`) the hold is on with its default
/// 1.5 s ceiling.
#[test]
fn dp_prefill_hold() {
    let mut sessions: Vec<Value> = (1..=8).map(|s| prompt(s, 512, 40, 0.0)).collect();
    sessions.push(prompt(9, 2_000, 8, 0.08));
    sessions.extend((10..=13).map(|s| prompt(s, 2_000, 8, 0.2 + 0.04 * (s - 10) as f64)));
    case(
        "dp_prefill_hold",
        DP4,
        &json!({}),
        &Workload {
            about: "8 decoders (512 in, 40 out) at t=0; a prompt of 2,000 at t=0.08 s, \
                    whose step the hold measures; 4 prompts of 2,000 arriving 40 ms apart \
                    from t=0.2 s",
            sessions,
        },
        &[
            default(),
            arm(
                "--dp-prefill-max-hold-us 20000",
                json!({"engine": {"dp_prefill_max_hold_us": 20_000}}),
            ),
            arm(
                "--no-enable-in-flight-batching",
                json!({"engine": {"no_enable_in_flight_batching": true}}),
            ),
            arm(
                "--no-enable-in-flight-batching --dp-prefill-max-hold-us 0",
                json!({"engine": {"no_enable_in_flight_batching": true,
                                  "dp_prefill_max_hold_us": 0}}),
            ),
        ],
    );
}

/// The DP prefill hold under KV pressure: a whole 6,000-token prompt is too
/// big for the pages its replica's decoder leaves free, so uncapped (the
/// default) the whole prompt fails its claim and waits for the decoders,
/// which still run. With a 512-token step budget a replica, a chunk beside
/// the decoder fits, so the prompts stream in beside the decoders instead.
#[test]
fn dp_prefill_hold_kv_pressure() {
    let mut sessions: Vec<Value> = (1..=4).map(|s| prompt(s, 2_000, 2_000, 0.0)).collect();
    sessions.extend((5..=8).map(|s| prompt(s, 6_000, 8, 0.1)));
    case(
        "dp_prefill_hold_kv_pressure",
        DP4,
        &json!({"kv_pool_gib": 6,
                "artifact_patch": {"engine_config": {"max_length": 32_768}}}),
        &Workload {
            about: "a 6 GiB pool, 32K max length; 4 decoders (2,000 in, 2,000 out) at t=0; 4 prompts of 6,000 \
                    at t=0.1 s, which fit whole only once the decoders finish",
            sessions,
        },
        &[
            default(),
            arm(
                "--dp-prefill-max-hold-us 20000",
                json!({"engine": {"dp_prefill_max_hold_us": 20_000}}),
            ),
            arm(
                "prefill_token_budget 512 (export)",
                json!({"artifact_patch": {"engine_config": {"prefill_token_budget": 512}}}),
            ),
        ],
    );
}

/// Open-loop sessions: three sessions of three turns arrive at Poisson times,
/// and each turn follows its reply after a drawn think time instead of the
/// trace's delay.
#[test]
fn open_loop_think_time() {
    let sessions: Vec<Value> = (1..=3)
        .map(|s| {
            json!({"requests": [
                {"prompt": [[s, 0, 1_000]], "out": 20},
                {"prompt": [[s, 0, 1_400]], "out": 20, "delay": 0.1},
                {"prompt": [[s, 0, 1_800]], "out": 20, "delay": 0.1},
            ]})
        })
        .collect();
    let open = |think: Value| json!({"load": {"rate": 4.0, "think_time": think}, "seed": 7});
    case(
        "open_loop_think_time",
        DP1,
        &json!({}),
        &Workload {
            about: "3 sessions of 3 turns (1,000, 1,400 and 1,800 in, 20 out), each turn \
                    0.1 s after the last reply",
            sessions,
        },
        &[
            arm("closed loop, trace delays", json!({})),
            arm(
                "rate 4/s, exponential think time, mean 0.5 s",
                open(json!({"exponential": {"mean_s": 0.5}})),
            ),
            arm(
                "rate 4/s, log-normal think time, median 0.5 s, sigma 1",
                open(json!({"lognormal": {"median_s": 0.5, "sigma": 1.0}})),
            ),
        ],
    );
}

/// A follow-up turn goes back to the replica that holds its session's
/// prefix, so it hits in the prefix cache. The follow-ups arrive in reverse
/// order, so the least-loaded replica a cold placement picks is not the one
/// that holds the prefix.
#[test]
fn dp_prefix_affinity() {
    let session = |stream: u64| {
        let delay = 0.2 + 0.01 * (4 - stream) as f64;
        json!({"requests": [
            {"prompt": [[stream, 0, 4_000]], "out": 16},
            {"prompt": [[stream, 0, 4_000], [stream + 100, 0, 500]], "out": 16, "delay": delay},
        ]})
    };
    case(
        "dp_prefix_affinity",
        DP4,
        &json!({}),
        &Workload {
            about: "4 sessions of 2 turns: 4,000 tokens, then those plus 500 after 0.2 s \
                    (session 4) to 0.23 s (session 1)",
            sessions: (1..=4).map(session).collect(),
        },
        &[default()],
    );
}

/// Cross-replica prefix copies: a burst of prompts sharing a prefix one
/// replica computed. Placement prices a peer's copy at the tokens it spans, as
/// it prices recomputing them without copies, so the burst queues on the
/// holder until its queued prompt tokens outweigh the copy; with copies on
/// that comes after about half as many prompts, and the rest copy the prefix
/// onto the other replicas instead of recomputing it there.
#[test]
fn dp_cross_replica_copy() {
    let mut sessions = vec![prompt(1, 4_000, 16, 0.0)];
    sessions.extend((2..=21).map(|s| {
        json!({"requests": [{"prompt": [[1, 0, 4_000], [100 + s, 0, 300]], "out": 16,
                             "delay": 0.3}]})
    }));
    case(
        "dp_cross_replica_copy",
        DP4,
        &json!({}),
        &Workload {
            about: "a prompt of 4,000 tokens at t=0; then 20 prompts of those 4,000 plus 300 \
                    of their own at t=0.3 s; 16 out each",
            sessions,
        },
        &[
            default(),
            arm(
                "--enable-dp-cross-replica-prefix-copy",
                json!({"engine": {"enable_dp_cross_replica_prefix_copy": true}}),
            ),
        ],
    );
}
