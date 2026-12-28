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
//! End-to-end scorecards: seeded workloads through the engine's scheduler on
//! Gemma 4 31B at one, four and eight data-parallel replicas, each under a few
//! flag settings, with latency, throughput, prefix-cache and data-parallel
//! balance pinned in `testdata/scorecards/<workload>.txt`.
//!
//! The step times are the 1xB200 fit of `example/gemma-4-31B-1xB200.json`; a
//! data-parallel step takes as long as its slowest replica. A change to the
//! scheduler that moves any number shows up as a diff of these files;
//! regenerate them with `SCHED_SIM_REGEN=1`, read the diff, and say in the PR
//! what moved and why.
//!
//! `long_chat_m31_*` run MiniMax-M3.1 EP8/DP2 (`example/m31-ep8dp2-b200.json`)
//! under open-loop long-chat sessions at a low, a middle and a near-capacity
//! arrival rate, against the data-parallel prefill hold's ceiling, and
//! `long_chat_m31_burst` at 0.15 a second with three times that from 300 s to
//! 360 s. `SCHED_SIM_JSON=<dir>` also writes each run's full scorecard as
//! JSON.
//!
//! ```text
//! SCHED_SIM_REGEN=1 cargo test -p sched-sim --release --test it -- scorecards::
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
    report::{Percentiles, Scorecard, Stall},
    trace::Session,
    workload::{self, AgentShape},
};
use serde_json::{Value, json};
use support::{DP1, DP2, DP4, DP8, Deployment, config, example, golden, run, sig3};

/// One flag setting: its engine-cli flags, the configuration patch that sets
/// them, and the deployments and workloads it runs on.
struct Arm {
    name: &'static str,
    flags: &'static str,
    patch: Value,
    dp_only: bool,
    /// The workloads it runs on; every one when empty.
    workloads: &'static [&'static str],
}

impl Arm {
    fn runs(&self, workload: &Workload, deployment: Deployment) -> bool {
        !(self.dp_only && deployment.replicas == 1)
            && (self.workloads.is_empty() || self.workloads.contains(&workload.name))
    }
}

/// The workloads whose prefixes a peer replica may hold: a shared system
/// prompt, and agent sessions whose later turns may land on another replica.
const PEER_COPY_WORKLOADS: &[&str] = &["shared_prefix", "agentx", "long_chat", "agentx_spill"];

/// The workloads whose working set spills past the GPU pool.
const OFFLOAD_WORKLOADS: &[&str] = &["agentx_spill"];

/// Every workload but those that spill, which run the offload arms instead.
const BASE_WORKLOADS: &[&str] = &[
    "chat",
    "agentx",
    "long_chat",
    "shared_prefix",
    "long_prefill_amid_decoders",
];

/// The flag settings the workloads run under.
fn arms() -> Vec<Arm> {
    vec![
        Arm {
            name: "default",
            flags: "(defaults)",
            patch: json!({}),
            dp_only: false,
            workloads: &[],
        },
        Arm {
            name: "ifb",
            flags: "--enable-in-flight-batching",
            patch: json!({"policy": {"enable_in_flight_batching": true}}),
            dp_only: false,
            workloads: BASE_WORKLOADS,
        },
        Arm {
            name: "dp-hold",
            flags: "--dp-prefill-max-hold-us 20000",
            patch: json!({"engine": {"dp_prefill_max_hold_us": 20_000}}),
            dp_only: true,
            workloads: &[],
        },
        Arm {
            name: "p2p",
            flags: "--enable-dp-cross-replica-prefix-copy",
            patch: json!({"engine": {"enable_dp_cross_replica_prefix_copy": true}}),
            dp_only: true,
            workloads: PEER_COPY_WORKLOADS,
        },
        Arm {
            name: "offload",
            flags: "--host-offload-max-gb 512 --disk-offload-max-gb 0",
            patch: json!({"engine": {"host_offload_max_gb": 512, "disk_offload_max_gb": 0}}),
            dp_only: false,
            workloads: OFFLOAD_WORKLOADS,
        },
        Arm {
            name: "off+disk",
            flags: "--host-offload-max-gb 16 --disk-offload-max-gb 1024",
            patch: json!({"engine": {"host_offload_max_gb": 16, "disk_offload_max_gb": 1024}}),
            dp_only: false,
            workloads: OFFLOAD_WORKLOADS,
        },
        Arm {
            name: "p2p+off",
            flags: "--enable-dp-cross-replica-prefix-copy --host-offload-max-gb 512 \
                    --disk-offload-max-gb 0",
            patch: json!({"engine": {"enable_dp_cross_replica_prefix_copy": true,
                                     "host_offload_max_gb": 512, "disk_offload_max_gb": 0}}),
            dp_only: true,
            workloads: OFFLOAD_WORKLOADS,
        },
    ]
}

/// A workload: its trace on a deployment, and the load it is sent at.
struct Workload {
    name: &'static str,
    about: &'static str,
    /// The sessions and the load, for a deployment.
    make: fn(Deployment) -> (Vec<Session>, Value),
    /// Runs only with data parallelism.
    dp_only: bool,
    /// Patched over the configuration, such as a smaller pool.
    patch: fn() -> Value,
}

fn workloads() -> Vec<Workload> {
    vec![
        Workload {
            name: "chat",
            about: "single-turn prompts uniform in 256..12,000 tokens, 64..384 out, sharing \
                    nothing; closed loop at 16 sessions a replica",
            make: |d| {
                let sessions = workload::chat(40 * d.replicas, (256, 12_000), (64, 384), 7);
                (sessions, json!({"concurrency": 16 * d.replicas}))
            },
            dp_only: false,
            patch: || json!({}),
        },
        Workload {
            name: "agentx",
            about: "AgentX-shaped agent sessions at 1/8 scale (opening ~2,600 tokens, ~6 \
                    turns); open loop at 0.5 sessions/s a replica for 60 s",
            make: |d| {
                let shape = AgentShape::agentx(60 * d.replicas, 0.125);
                (
                    workload::agent(&shape, 11),
                    json!({"rate": 0.5 * d.replicas as f64, "concurrency": null, "duration_s": 60.0}),
                )
            },
            dp_only: false,
            patch: || json!({}),
        },
        Workload {
            name: "long_chat",
            about: "Long chat sessions at 1/4 scale (opening ~3,750 tokens, ~4 turns \
                    of ~1,750 new); open loop at 0.4 sessions/s a replica for 60 s",
            make: |d| {
                let shape = AgentShape::long_chat(50 * d.replicas, 0.25);
                (
                    workload::agent(&shape, 13),
                    json!({"rate": 0.4 * d.replicas as f64, "concurrency": null, "duration_s": 60.0}),
                )
            },
            dp_only: false,
            patch: || json!({}),
        },
        Workload {
            name: "shared_prefix",
            about: "sessions opening with one 6,000-token system prompt, then 3 turns of 300 \
                    new and 128 out; closed loop at 8 sessions a replica",
            make: |d| {
                let sessions = workload::shared_prefix(24 * d.replicas, 6_000, 3, 300, 128, 17);
                (sessions, json!({"concurrency": 8 * d.replicas}))
            },
            dp_only: true,
            patch: || json!({}),
        },
        Workload {
            name: "long_prefill_amid_decoders",
            about: "12 decoders a replica (512 in, 256 out) at t=0, then one 60,000-token \
                    prompt at t=0.5 s",
            make: |d| {
                let sessions =
                    workload::long_prefill_amid_decoders(12 * d.replicas, 256, 60_000, 0.5);
                let n = sessions.len();
                (sessions, json!({"concurrency": n}))
            },
            dp_only: false,
            patch: || json!({}),
        },
        Workload {
            name: "agentx_spill",
            about: "AgentX-shaped agent sessions at 1/8 scale (opening ~2,600 tokens, ~6 \
                    turns) up to 30,000 tokens; closed loop at 16 sessions a replica for 60 s, \
                    over a 24 GiB pool a device, which holds under half their prefixes",
            make: |d| {
                let shape = AgentShape {
                    context_cap: 30_000,
                    ..AgentShape::agentx(48 * d.replicas, 0.125)
                };
                (
                    workload::agent(&shape, 19),
                    json!({"concurrency": 16 * d.replicas, "duration_s": 60.0}),
                )
            },
            dp_only: false,
            patch: || {
                json!({"kv_pool_gib": 24,
                       "artifact_patch": {"engine_config": {"max_length": 32_768}}})
            },
        },
    ]
}

const DEPLOYMENTS: [Deployment; 3] = [DP1, DP4, DP8];

/// The workload named `name`.
fn workload(name: &str) -> Workload {
    (workloads().into_iter())
        .find(|w| w.name == name)
        .unwrap_or_else(|| panic!("no workload {name}"))
}

fn scorecard(workload: &Workload) {
    let mut out = String::new();
    let _ = writeln!(out, "# {}: {}", workload.name, workload.about);
    let _ = writeln!(
        out,
        "# gemma-4-31B-it, 32 rows and 8,192 prompt tokens a step a replica"
    );
    let _ = writeln!(out, "#");
    let arms: Vec<Arm> = (arms().into_iter())
        .filter(|arm| DEPLOYMENTS.iter().any(|d| arm.runs(workload, *d)))
        .collect();
    for arm in &arms {
        let _ = writeln!(out, "# {:<8} {}", arm.name, arm.flags);
    }
    let mut cards = Vec::new();
    for deployment in DEPLOYMENTS {
        if workload.dp_only && deployment.replicas == 1 {
            continue;
        }
        for arm in &arms {
            if !arm.runs(workload, deployment) {
                continue;
            }
            let (sessions, load) = (workload.make)(deployment);
            let patch = {
                let mut patch = json!({"load": load, "artifact_patch":
                    {"engine_config": {"max_length": 262_144}}});
                sched_sim::config::merge_patch(&mut patch, &(workload.patch)());
                sched_sim::config::merge_patch(&mut patch, &arm.patch);
                patch
            };
            let config = config(deployment, &patch);
            let run = run(&config, sessions);
            let card = Scorecard::of(&config, &run);
            write_json(workload.name, deployment, arm.name, &card);
            cards.push((deployment, arm.name, card));
        }
    }
    out.push_str(&tables(&cards));
    golden(&format!("scorecards/{}.txt", workload.name), &out);
}

/// Writes `card` to `$SCHED_SIM_JSON/<workload>.<deployment>.<arm>.json`
/// when `SCHED_SIM_JSON` is set.
fn write_json(workload: &str, deployment: Deployment, arm: &str, card: &Scorecard) {
    if let Some(dir) = std::env::var_os("SCHED_SIM_JSON") {
        let path =
            std::path::Path::new(&dir).join(format!("{workload}.{}.{arm}.json", deployment.name()));
        let json = serde_json::to_string_pretty(card).expect("plain data");
        std::fs::write(path, json).expect("the JSON scorecard is written");
    }
}

/// Every table of `cards` and the legend.
fn tables(cards: &[Card]) -> String {
    let mut out = throughput(cards);
    out.push_str(&onload(cards));
    out.push_str(&latency("queue (ms)", cards, |c| c.queue_s.scaled(1e3)));
    out.push_str(&latency("ttft (ms)", cards, |c| c.ttft_s.scaled(1e3)));
    out.push_str(&latency("itl (ms)", cards, |c| c.itl_ms));
    out.push_str(&latency("tpot (ms)", cards, |c| c.tpot_ms));
    out.push_str(&latency("e2e (ms)", cards, |c| c.latency_s.scaled(1e3)));
    out.push_str(LEGEND);
    out
}

/// The data-parallel prefill hold's arms on MiniMax-M3.1: off, the 1.5 s
/// ceiling it serves on, and a longer one.
const M31_HOLD_ARMS: [(&str, &str, &str); 3] = [
    (
        "nohold",
        "--dp-prefill-max-hold-us 0",
        r#"{"engine": {"dp_prefill_max_hold_us": 0}}"#,
    ),
    (
        "hold1.5",
        "--dp-prefill-max-hold-us 1500000",
        r#"{"engine": {"dp_prefill_max_hold_us": 1500000}}"#,
    ),
    (
        "fixed2s",
        "--dp-prefill-max-hold-us 2000000",
        r#"{"engine": {"dp_prefill_max_hold_us": 2000000}}"#,
    ),
];

/// Open-loop long chat on MiniMax-M3.1 EP8/DP2 at `rate` sessions a second,
/// 2 s of exponential think time between turns, 600 s with the first 120 s
/// left out, under each of [`M31_HOLD_ARMS`].
fn long_chat_m31(name: &str, rate: f64) {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# {name}: open-loop long-chat sessions (prefix caching off) at {rate} a second, 2 s \
         mean think time, 600 s with the first 120 s left out"
    );
    let _ = writeln!(
        out,
        "# MiniMax-M3.1 EP8/DP2, DSpark K=7, calibrated step times (example/m31-ep8dp2-b200.json)"
    );
    let _ = writeln!(out, "#");
    for (arm, flags, _) in M31_HOLD_ARMS {
        let _ = writeln!(out, "# {arm:<8} {flags}");
    }
    let sessions = (rate * 600.0 * 1.1) as usize + 50;
    let mut cards = Vec::new();
    for (arm, _, patch) in M31_HOLD_ARMS {
        let mut patch: Value = serde_json::from_str(patch).expect("an arm's patch parses");
        sched_sim::config::merge_patch(&mut patch, &json!({"load": {"rate": rate}}));
        let config = example("m31-ep8dp2-b200.json", &patch);
        let run = run(&config, workload::long_chat_uncached(sessions, 1));
        let card = Scorecard::of(&config, &run);
        write_json(name, DP2, arm, &card);
        cards.push((DP2, arm, card));
    }
    out.push_str(&tables(&cards));
    golden(&format!("scorecards/{name}.txt"), &out);
}

/// [`long_chat_m31`] at 0.15 sessions a second with three times that from
/// 300 s to 360 s, over 900 s with the first 120 s left out.
#[test]
fn long_chat_m31_burst() {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# long_chat_m31_burst: open-loop long-chat sessions (prefix caching off) at 0.15 a \
         second, 0.45 from 300 s to 360 s, 2 s mean think time, 900 s with the first 120 s \
         left out"
    );
    let _ = writeln!(
        out,
        "# MiniMax-M3.1 EP8/DP2, DSpark K=7, calibrated step times (example/m31-ep8dp2-b200.json)"
    );
    let _ = writeln!(out, "#");
    for (arm, flags, _) in M31_HOLD_ARMS {
        let _ = writeln!(out, "# {arm:<8} {flags}");
    }
    let trace = || workload::long_chat_uncached_burst(0.15, 3.0, (300.0, 360.0), 900.0, 1);
    let sessions = trace().len();
    let mut cards = Vec::new();
    for (arm, _, patch) in M31_HOLD_ARMS {
        let mut patch: Value = serde_json::from_str(patch).expect("an arm's patch parses");
        // Every session in flight at once, each starting at its first
        // delay; the null drops the example's rate.
        patch["load"] = json!({"rate": null, "concurrency": sessions, "duration_s": 900.0});
        let config = example("m31-ep8dp2-b200.json", &patch);
        let run = run(&config, trace());
        let card = Scorecard::of(&config, &run);
        write_json("long_chat_m31_burst", DP2, arm, &card);
        cards.push((DP2, arm, card));
    }
    out.push_str(&tables(&cards));
    golden("scorecards/long_chat_m31_burst.txt", &out);
}

type Card = (Deployment, &'static str, Scorecard);

/// Throughput, prefix hits and the time replicas stalled on a slower one, a
/// row a run, and a `!` line for any run that lost requests or preempted.
fn throughput(cards: &[Card]) -> String {
    let mut out = String::from(
        "\n## throughput\n\n\
         deploy arm       sent  tok/s/gpu   hit%  tier%  p2p_gib  pf_stall_s  pf_stall%  dec_stall_s  dec_stall%\n",
    );
    for (deployment, arm, card) in cards {
        let dp = &card.data_parallel;
        let stall = |w: &Stall| {
            if deployment.replicas == 1 {
                ["-".to_owned(), "-".to_owned()]
            } else {
                [sig3(w.seconds), format!("{:.1}", w.share * 100.0)]
            }
        };
        let [pf_s, pf_share] = stall(&dp.prefill_stall);
        let [dec_s, dec_share] = stall(&dp.decode_stall);
        let copied = if deployment.replicas == 1 {
            "-".to_owned()
        } else {
            sig3(card.peer_copies.total_gib)
        };
        let tier = (card.host_tier.as_ref()).map_or("-".to_owned(), |t| {
            format!("{:.1}", t.tier_hit_rate * 100.0)
        });
        let _ = writeln!(
            out,
            "{:<6} {:<8} {:>5} {:>10} {:>6} {:>6} {:>8} {:>11} {:>10} {:>12} {:>11}",
            deployment.name(),
            arm,
            card.sent,
            sig3(card.output_tokens_per_s_per_device),
            format!("{:.1}", card.cache_hit_rate * 100.0),
            tier,
            copied,
            pf_s,
            pf_share,
            dec_s,
            dec_share,
        );
    }
    for (deployment, arm, card) in cards {
        if card.lost > 0 || card.preemptions > 0 {
            let _ = writeln!(
                out,
                "! {} {arm}: {} lost, {} preemptions",
                deployment.name(),
                card.lost,
                card.preemptions
            );
        }
    }
    out
}

/// The host tier's onloads, a row a run that served the tier: the requests
/// that waited on a load, their wait's mean and percentiles, and the GiB
/// moved each way and read from disk. Empty when no run served one.
fn onload(cards: &[Card]) -> String {
    if cards.iter().all(|(_, _, card)| card.host_tier.is_none()) {
        return String::new();
    }
    let mut out = String::from(
        "\n## onload (ms)\n\n\
         deploy arm        reqs    mean     p50     p90     p99     max  onload_gib  offload_gib  disk_gib\n",
    );
    for (deployment, arm, card) in cards {
        let Some(tier) = &card.host_tier else {
            continue;
        };
        let p = tier.onload_ms;
        let _ = writeln!(
            out,
            "{:<6} {:<8} {:>5} {:>7} {:>7} {:>7} {:>7} {:>7} {:>11} {:>12} {:>9}",
            deployment.name(),
            arm,
            tier.onload_requests,
            sig3(p.mean),
            sig3(p.p50),
            sig3(p.p90),
            sig3(p.p99),
            sig3(p.max),
            sig3(tier.onload_gib),
            sig3(tier.offload_gib),
            sig3(tier.disk_read_gib),
        );
    }
    out
}

/// One latency metric's mean and percentiles, a row a run.
fn latency(title: &str, cards: &[Card], of: fn(&Scorecard) -> Percentiles) -> String {
    let mut out =
        format!("\n## {title}\n\ndeploy arm          mean     p50     p90     p99     max\n");
    for (deployment, arm, card) in cards {
        let p = of(card);
        let _ = writeln!(
            out,
            "{:<6} {:<8} {:>7} {:>7} {:>7} {:>7} {:>7}",
            deployment.name(),
            arm,
            sig3(p.mean),
            sig3(p.p50),
            sig3(p.p90),
            sig3(p.p99),
            sig3(p.max),
        );
    }
    out
}

const LEGEND: &str = "
latency (ms; mean and nearest-rank percentiles over the requests sent)
- queue: from a request's arrival to the first step that carries it; ttft includes it.
- ttft: from a request's arrival to its first output token.
- itl: every gap between a request's output tokens, pooled.
- tpot: each request's mean gap between its output tokens, for one with more than one.
- e2e: from a request's arrival to its last output token.

throughput and cache
- tok/s/gpu: output tokens a second a device.
- hit%: prompt tokens the prefix cache held at first scheduling, a peer replica's copied pages
  included.
- tier%: prompt tokens loaded from the host or disk tier at admission; part of hit% (- without a
  tier).
- p2p_gib (DP only): GiB of prefix pages copied from a peer replica.

data-parallel stall (DP only)
- pf_stall_s, dec_stall_s: replica-seconds replicas stalled, idle on the slowest replica to end a
  step, in steps with prompt tokens / in decode-only steps.
- pf_stall%, dec_stall%: those stalls over the same steps' replica time (step time times
  replicas): the share of device time wasted.

tier (runs with a host tier)
- onload reqs: the requests that waited on a load from the tier.
- onload mean and percentiles: each such request's wait, from a load's start to the poll that saw
  it land, its loads summed.
- onload_gib, offload_gib: GiB moved host to device and device to host over every device.
- disk_gib: GiB the disk level read.

! lines: lost requests and KV preemptions.
";

#[test]
fn chat() {
    scorecard(&workload("chat"));
}

#[test]
fn agentx() {
    scorecard(&workload("agentx"));
}

#[test]
fn long_chat() {
    scorecard(&workload("long_chat"));
}

#[test]
fn shared_prefix() {
    scorecard(&workload("shared_prefix"));
}

#[test]
fn long_prefill_amid_decoders() {
    scorecard(&workload("long_prefill_amid_decoders"));
}

#[test]
fn agentx_spill() {
    scorecard(&workload("agentx_spill"));
}

#[test]
fn long_chat_m31_low() {
    long_chat_m31("long_chat_m31_low", 0.04);
}

#[test]
fn long_chat_m31_mid() {
    long_chat_m31("long_chat_m31_mid", 0.2);
}

#[test]
fn long_chat_m31_high() {
    long_chat_m31("long_chat_m31_high", 0.3);
}
