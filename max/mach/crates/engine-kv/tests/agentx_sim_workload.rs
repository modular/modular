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
//! Concurrent, token-level `AgentX` session replays against the pool
//! (`support/agentx_sim.rs`). The smoke tests run in CI; `sweep` prints the
//! policy-by-load table used to screen prefix-cache changes:
//!
//! ```text
//! AGENTX_SIM_MODELS=qwen3_8,gemma4 AGENTX_SIM_SESSIONS=8,16,32 \
//!   cargo test -p engine-kv --no-default-features --features testing \
//!   --release --test it -- agentx_sim_workload::sweep --ignored --nocapture
//! ```
//!
//! `glm53_flash_c48_replay` replays the real `AgentX` trace as the GPU A/B
//! runs it; see `max/mach/docs/agentx-session-sim.md`.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::single_match_else,
    clippy::type_complexity
)]
#[path = "support/agentx_sim.rs"]
mod agentx_sim;
#[path = "support/hybrid_agentx.rs"]
#[allow(dead_code)] // The simulator uses only the registry geometry.
mod hybrid_agentx;

use std::{fmt::Write as _, sync::Arc};

use agentx_sim::{
    GLM53_FLASH_MTP5_ACCEPT, SimConfig, SimReport, StepTerms, StepTime, Trace, TraceShape, pairs,
    run,
};
use hybrid_agentx::{GIB, Geometry, Model};

fn model_named(name: &str) -> Model {
    match name {
        "llama" => Model::Llama,
        "gemma4" => Model::Gemma,
        "qwen3_8" => Model::Qwen,
        "minimax" => Model::MiniMax,
        "mimo_tp4" => Model::Mimo,
        "glm53_flash" => Model::Glm53Flash,
        "beam_dflash2" => Model::BeamDflash2,
        "beam_full_only" => Model::BeamFullOnly,
        other => panic!("unknown model {other}"),
    }
}

/// The policy arms a sweep compares. Each returns a modified config.
fn arms() -> Vec<(&'static str, fn(&mut SimConfig))> {
    vec![
        ("base", |_| {}),
        ("tail", |c| c.engine.exact_end_tails = Some(true)),
        ("spec", |c| c.spec_k = 3),
        ("spec+tail", |c| {
            c.spec_k = 3;
            c.engine.exact_end_tails = Some(true);
        }),
    ]
}

/// Usable huge pages of a pool of `pool_bytes`, as the engine log's
/// `pool_bytes` reports it: less the engine's pinned page per leaf
/// (`engine_leaves`, counting leaves the plan folds or leaves out) and the
/// per-seat scratch the plan leaves out, such as an MTP verify ring.
fn capacity_for_pool(
    geometry: &Geometry,
    pool_bytes: u64,
    engine_leaves: u64,
    scratch_bytes_per_seat: u64,
    seats: u64,
) -> u64 {
    (pool_bytes / geometry.huge_bytes)
        .saturating_sub(engine_leaves)
        .saturating_sub((scratch_bytes_per_seat * seats).div_ceil(geometry.huge_bytes))
}

/// GLM-5.3-Flash TP8's pool in the B200 A/B: `pool_bytes` at 0.80 device
/// memory utilization, seven engine leaves (the plan folds the indexer's
/// scales into its keys and leaves out the KDA verify ring), and the ring's
/// 3.3 MB page for each of 64 seats.
const GLM53_FLASH_POOL_BYTES: u64 = 93_444_022_476;
const GLM53_FLASH_ENGINE_LEAVES: u64 = 7;
const GLM53_FLASH_RING_BYTES: u64 = 3_342_336;
/// The share of that pool the replay gets, fitted so `main` caches the GPU
/// A/B's 0.887 of prompt tokens (40 seeds; 0.80 reads 0.873, 0.90 about
/// 0.90). It stands in for what the replay does not reproduce: aiperf splits
/// a session's flat requests into separate agents by shared prefix, so its
/// requests are shorter (143K tokens against the replay's 157K) and more of
/// them start cold.
const GLM53_FLASH_POOL_CALIBRATION: f64 = 0.85;

/// GLM-5.3-Flash TP8 with MTP (K = 5) on 8xB200 as the `AgentX` c48 A/B of
/// PRs 118761 and 119213 ran it: its pool, step times and acceptance, Mach's
/// 7,808-token prefill steps without in-flight batching, a 1M-token context
/// limit, and aiperf's `inferencex-agentx-mvp` client (lanes start 25-75% of
/// the way through a session, then 10 warmup requests a lane, then a
/// 30-minute window).
fn glm53_flash_c48(cfg: &mut SimConfig) {
    assert!(
        matches!(cfg.model, Model::Glm53Flash),
        "a GLM-5.3-Flash preset"
    );
    cfg.max_batch = 64;
    let pool = capacity_for_pool(
        &cfg.model.geometry(),
        GLM53_FLASH_POOL_BYTES,
        GLM53_FLASH_ENGINE_LEAVES,
        GLM53_FLASH_RING_BYTES,
        cfg.max_batch as u64,
    );
    cfg.capacity = (pool as f64 * GLM53_FLASH_POOL_CALIBRATION) as u64;
    cfg.prefill_budget = 7_808;
    cfg.spec_k = 5;
    cfg.accept_table = Some(GLM53_FLASH_MTP5_ACCEPT.to_vec());
    cfg.step_time = Some(StepTime::GLM53_FLASH_TP8_B200);
    cfg.mixed_batches = false;
    cfg.lane_warmup = 10;
    cfg.start_ratio = (0.25, 0.75);
    cfg.shape.context_cap = 1_048_576;
    cfg.warmup_seconds = 600.0;
    cfg.sim_seconds = 2_400.0;
}

fn env_list(name: &str, default: &str) -> Vec<String> {
    std::env::var(name)
        .unwrap_or_else(|_| default.to_owned())
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// A small, fast replay: it must run, keep the pool's invariants, hit, and
/// evict under pressure.
fn smoke(model: Model, shape: TraceShape, spec_k: u32, tails: bool) -> SimReport {
    let geometry = model.geometry();
    let mut cfg = SimConfig::new(model, 0, 12);
    cfg.shape = TraceShape {
        scale: 0.05,
        context_cap: 16_384,
        ..shape
    };
    cfg.capacity = geometry.scaled_capacity(384);
    cfg.sim_seconds = 240.0;
    cfg.warmup_seconds = 30.0;
    cfg.spec_k = spec_k;
    cfg.engine.exact_end_tails = Some(tails);
    cfg.max_batch = 8;
    cfg.prefill_budget = 2_048;
    cfg.validate_every = 25;
    run(&cfg)
}

/// Each smoke replay's `(cached_tokens, prompt_tokens)`, by model and then by
/// `(spec_k, tails)` in the order the test runs them. The sessions are seeded
/// and the clock is simulated, so on one platform the counts are exact; a
/// change that moves them, up or down, updates this table. The trace draws its
/// lengths through the platform's libm (`ln`, `cos`, `exp`), so a run on
/// another OS may differ; the Bazel target is Linux-only.
const SMOKE_EXPECTED: [[(u64, u64); 4]; 3] = [
    // llama
    [
        (206_720, 239_748),
        (208_512, 241_405),
        (212_199, 239_748),
        (211_212, 241_405),
    ],
    // gemma4
    [
        (178_176, 239_748),
        (183_168, 241_405),
        (182_002, 239_748),
        (182_853, 241_405),
    ],
    // qwen3_8
    [
        (190_976, 239_748),
        (191_744, 243_245),
        (202_413, 239_748),
        (195_702, 241_405),
    ],
];

#[test]
fn smoke_full_swa_recurrent() {
    let mut observed = [[(0, 0); 4]; 3];
    for (m, model) in [Model::Llama, Model::Gemma, Model::Qwen]
        .into_iter()
        .enumerate()
    {
        for (a, (spec_k, tails)) in [(0, false), (3, false), (0, true), (3, true)]
            .into_iter()
            .enumerate()
        {
            let r = smoke(model, TraceShape::AGENTX, spec_k, tails);
            println!("{} k={spec_k} tails={tails}\t{}", model.name(), r.row());
            assert!(
                r.requests > 50,
                "{} k={spec_k}: {} requests",
                model.name(),
                r.requests
            );
            assert!(r.output_tokens > 0);
            observed[m][a] = (r.cached_tokens, r.prompt_tokens);
        }
    }
    assert_eq!(
        observed, SMOKE_EXPECTED,
        "smoke (cached, prompt) tokens moved"
    );
}

/// Beam-1.0 with `DFlash2` under `AgentX` with no idle time, as aiperf's
/// warmup runs it: 64 sessions that start deep, at 60 GiB a GPU. Its two
/// window leaves share huge pages 90 and 387 to one, so live windows spread
/// over every huge page the leaves hold. If they do, the full leaf cannot
/// retype those pages and the prefix cache thrashes (SERVOPT-1774); the pool
/// prevents that by filling one huge page at a time.
#[test]
fn beam_dflash2_agentx_keeps_its_prefix_cache() {
    let model = Model::BeamDflash2;
    let capacity = model.geometry().capacity(60 * GIB);
    let mut cfg = SimConfig::new(model, capacity, 64);
    cfg.shape.think_median_s = 0.0;
    cfg.shape.start_scale = 6.0;
    cfg.spec_k = 7;
    let r = run(&cfg);
    println!("{}\n{}", SimReport::HEADER, r.row());
    assert!(r.requests > 500, "{} requests", r.requests);
    // The hit and window-share pins are exact; see `SMOKE_EXPECTED`.
    assert_eq!(
        (r.cached_tokens, r.prompt_tokens),
        (94_878_208, 102_968_958),
        "(cached, prompt) tokens moved; hit {:.6}",
        r.hit_rate()
    );
    let window_share = r.window_share_mean();
    assert!(
        (window_share - 0.358_215_590_581_756_56).abs() < 1e-9,
        "window leaves' mean share of the pool moved to {window_share:?}"
    );
}

/// A small trace in the converter's format: sessions whose main agent grows
/// its prompt by the recorded reply and a new user turn, with a sub-agent
/// that shares the system prompt, runs beside the main agent and joins it,
/// and one session that leaves out `after` and `delay`.
fn mini_trace() -> Trace {
    let mut rng = agentx_sim::Rng::new(7);
    let mut text = String::new();
    for s in 0..10u64 {
        let system = 1_500 + (rng.uniform() * 1_000.0) as u64;
        let mut len = system + 300;
        let mut requests = Vec::new();
        // The recorded clock: when each request was sent.
        let mut clock = 0.0f64;
        let omit = s == 3;
        for turn in 0..24u64 {
            let out = 40 + (rng.uniform() * 300.0) as u64;
            let n = requests.len();
            let link = if omit {
                String::new()
            } else if n == 0 {
                r#","after":[],"delay":0.0"#.to_owned()
            } else {
                format!(r#","after":[{}],"delay":{:.3}"#, n - 1, rng.uniform() * 4.0)
            };
            requests.push(format!(
                r#"{{"prompt":[[{s},0,{len}]],"out":{out}{link},"t":{clock:.3}}}"#
            ));
            clock += 3.0 + rng.uniform() * 20.0;
            len += out + 64 + (rng.uniform() * 600.0) as u64;
            if !omit && turn % 8 == 3 {
                // A sub-agent of three requests beside the next main turn.
                let spawner = requests.len() - 1;
                let mut own = 0u64;
                let mut prev = spawner;
                for _ in 0..3 {
                    own += 200 + (rng.uniform() * 400.0) as u64;
                    requests.push(format!(
                        r#"{{"prompt":[[{s},0,{system}],[{s},{},{own}]],"out":60,"after":[{prev}],"delay":0.5,"t":{clock:.3}}}"#,
                        1u64 << 30
                    ));
                    clock += 2.0;
                    prev = requests.len() - 1;
                }
                // The main agent's next turn waits for its spawner and the
                // sub-agent's last request.
                requests.push(format!(
                    r#"{{"prompt":[[{s},0,{len}]],"out":80,"after":[{spawner},{prev}],"delay":1.0,"t":{clock:.3}}}"#
                ));
                clock += 5.0;
                len += 80 + 64;
            }
        }
        writeln!(text, r#"{{"requests":[{}]}}"#, requests.join(",")).expect("write to a String");
    }
    Trace::parse(&text)
}

#[test]
fn trace_parse_defaults_and_shared_prefixes() {
    let trace = mini_trace();
    assert_eq!(trace.sessions.len(), 10);
    // A left-out `after` is the request before, a left-out `delay` zero.
    let omitted = &trace.sessions[3].requests;
    assert!(omitted[0].after.is_empty());
    assert_eq!(omitted[5].after, vec![4]);
    assert!(omitted[5].delay.abs() < f64::EPSILON);
    // Runs of one stream share tokens exactly where they overlap.
    let main = &trace.sessions[0].requests;
    let (a, b) = (main[0].tokens(), main[1].tokens());
    assert_eq!(a.len() as u32, main[0].prompt_len());
    assert_eq!(&b[..a.len()], &a[..]);
    let other = trace.sessions[1].requests[0].tokens();
    assert_ne!(&other[..64], &a[..64], "sessions share nothing");
}

/// A replay of the small trace: it must run, keep the pool's invariants, run
/// the sub-agents beside their main agent, hit, and evict under pressure.
#[test]
fn trace_replay_smoke() {
    let model = Model::Qwen;
    let mut cfg = SimConfig::new(model, model.geometry().scaled_capacity(160), 6);
    cfg.trace = Some(Arc::new(mini_trace()));
    cfg.sim_seconds = 400.0;
    cfg.warmup_seconds = 20.0;
    cfg.max_batch = 8;
    cfg.prefill_budget = 2_048;
    cfg.lane_warmup = 2;
    cfg.validate_every = 25;
    let r = run(&cfg);
    println!("{}\n{}", SimReport::HEADER, r.row());
    assert!(r.requests > 100, "{} requests", r.requests);
    assert!(r.evictions > 0, "no memory pressure");
    assert_eq!(
        (r.cached_tokens, r.prompt_tokens),
        TRACE_SMOKE_EXPECTED,
        "(cached, prompt) tokens moved; hit {:.6}",
        r.hit_rate()
    );
}
/// See `SMOKE_EXPECTED`.
const TRACE_SMOKE_EXPECTED: (u64, u64) = (5_215_744, 5_743_682);

/// Lanes that start partway, prime and warm up, as aiperf's agentic replay
/// does: measurement starts only once the primers, and then the warmup
/// requests, have returned.
#[test]
fn partway_trace_starts_prime_the_cache_before_measuring() {
    let model = Model::Qwen;
    let base = {
        let mut cfg = SimConfig::new(model, model.geometry().scaled_capacity(400), 6);
        cfg.trace = Some(Arc::new(mini_trace()));
        cfg.sim_seconds = 300.0;
        cfg.warmup_seconds = 0.0;
        cfg.max_batch = 8;
        cfg.prefill_budget = 2_048;
        cfg.validate_every = 25;
        cfg.start_ratio = (0.25, 0.75);
        cfg
    };
    let primed = run(&base);
    let warmed = run(&SimConfig {
        lane_warmup: 3,
        ..base.clone()
    });
    println!("primed\t{}\nwarmed\t{}", primed.row(), warmed.row());
    assert!(
        primed.window_start > 0.0,
        "measurement waits for the primers"
    );
    assert!(warmed.window_start > primed.window_start);
    assert!(primed.requests > 50 && warmed.requests > 50);
    assert_eq!(
        (primed.cached_tokens, primed.prompt_tokens),
        PARTWAY_TRACE_EXPECTED,
        "(cached, prompt) tokens moved; hit {:.6}",
        primed.hit_rate()
    );
}
/// See `SMOKE_EXPECTED`.
const PARTWAY_TRACE_EXPECTED: (u64, u64) = (4_196_352, 4_624_650);

/// Starting partway through each session sends its first request with the
/// skipped turns' history uncached, so more prompt tokens are computed per
/// output token than starting at the first turn.
#[test]
fn starting_partway_computes_more_per_output() {
    let first = smoke(Model::Llama, TraceShape::AGENTX, 0, false);
    let partway = {
        let geometry = Model::Llama.geometry();
        let mut cfg = SimConfig::new(Model::Llama, geometry.scaled_capacity(384), 12);
        cfg.shape = TraceShape {
            scale: 0.05,
            context_cap: 16_384,
            ..TraceShape::AGENTX
        };
        cfg.sim_seconds = 240.0;
        cfg.warmup_seconds = 30.0;
        cfg.max_batch = 8;
        cfg.prefill_budget = 2_048;
        cfg.validate_every = 25;
        cfg.start_ratio = (0.25, 0.75);
        run(&cfg)
    };
    println!("first\t{}\npartway\t{}", first.row(), partway.row());
    assert!(partway.requests > 50);
    assert!(
        partway.computed_per_output() > first.computed_per_output(),
        "partway {:.3} vs first {:.3}",
        partway.computed_per_output(),
        first.computed_per_output()
    );
}

/// Without in-flight batching no step carries prompt and decode rows
/// together; with it, some do.
#[test]
fn without_in_flight_batching_steps_are_one_kind() {
    let model = Model::Qwen;
    let mut cfg = SimConfig::new(model, model.geometry().scaled_capacity(160), 6);
    cfg.trace = Some(Arc::new(mini_trace()));
    cfg.sim_seconds = 300.0;
    cfg.warmup_seconds = 20.0;
    cfg.max_batch = 8;
    cfg.prefill_budget = 2_048;
    cfg.spec_k = 5;
    cfg.accept_table = Some(GLM53_FLASH_MTP5_ACCEPT.to_vec());
    cfg.step_time = Some(StepTime::GLM53_FLASH_TP8_B200);
    let mixed = run(&cfg);
    cfg.mixed_batches = false;
    let split = run(&cfg);
    println!("mixed\t{}\nsplit\t{}", mixed.row(), split.row());
    assert!(mixed.mixed_steps > 0);
    assert_eq!(split.mixed_steps, 0);
    assert!(split.prefill_steps > 0 && split.decode_steps > 0);
    assert!(split.output_tokens > 0);
}

/// The step model counts work as the engine's step log does, and the GLM
/// preset sizes the pool from the A/B's `pool_bytes`.
#[test]
fn step_terms_and_pool_sizing_match_the_engine_logs() {
    // Rows logged as `[start, tokens]` and their replica's pair count.
    assert!((pairs(0, 7_808) - 30_486_336.0).abs() < 0.5);
    assert!((pairs(7_808, 15_616) - 91_451_200.0).abs() < 0.5);
    assert!((pairs(12, 18) - 93.0).abs() < 1e-9);
    let t = StepTerms {
        fixed_ms: 10.0,
        row_ms: 1.0,
        token_ms: 0.5,
        pair_ms: 2.0,
    };
    assert!((t.ms(3, 4, 1e6) - 17.0).abs() < 1e-12);
    // 194 huge pages of 0.45 GiB, less 7 pinned and 1 of verify rings.
    let geometry = Model::Glm53Flash.geometry();
    let pool = capacity_for_pool(
        &geometry,
        GLM53_FLASH_POOL_BYTES,
        GLM53_FLASH_ENGINE_LEAVES,
        GLM53_FLASH_RING_BYTES,
        64,
    );
    assert_eq!(pool, 186);
    let mut cfg = SimConfig::new(Model::Glm53Flash, 0, 48);
    glm53_flash_c48(&mut cfg);
    assert_eq!(cfg.capacity, 158);
}

#[test]
#[ignore = "sweep: prints the policy table; minutes per model"]
fn sweep() {
    let models = env_list("AGENTX_SIM_MODELS", "qwen3_8,gemma4");
    let sessions: Vec<usize> = env_list("AGENTX_SIM_SESSIONS", "8,16,24,32,48")
        .iter()
        .map(|s| s.parse().expect("sessions"))
        .collect();
    let arms_filter = env_list("AGENTX_SIM_ARMS", "");
    let shape = match std::env::var("AGENTX_SIM_SHAPE").as_deref() {
        Ok("long_chat") => TraceShape::LONG_CHAT,
        _ => TraceShape::AGENTX,
    };
    let kv_gib = env_f64("AGENTX_SIM_KV_GIB", 67.0);
    let seconds = env_f64("AGENTX_SIM_SECONDS", 1_800.0);
    let seeds = env_f64("AGENTX_SIM_SEEDS", 1.0) as u64;
    // `AgentX` at c=64 with DFlash2: `AGENTX_SIM_MAX_BATCH=64
    // AGENTX_SIM_SPEC_K=7`; aiperf's warmup (no idle time) is
    // `AGENTX_SIM_THINK_SCALE=0`.
    let max_batch = env_f64("AGENTX_SIM_MAX_BATCH", 64.0) as usize;
    let spec_k = env_f64("AGENTX_SIM_SPEC_K", 0.0) as u32;
    let think_scale = env_f64("AGENTX_SIM_THINK_SCALE", 1.0);
    // Sessions that start deep, as `AgentX` at c=64 holds about 220K tokens a
    // session: multiplies the system and first-user prompt lengths.
    let start_scale = env_f64("AGENTX_SIM_START_SCALE", 1.0);
    println!("model\tsessions\tarm\tseed\t{}", SimReport::HEADER);
    for m in &models {
        let model = model_named(m);
        let capacity = model.geometry().capacity((kv_gib * GIB as f64) as u64);
        for &s in &sessions {
            for (name, apply) in arms() {
                if !arms_filter.is_empty() && !arms_filter.iter().any(|a| a == name) {
                    continue;
                }
                for seed in 1..=seeds {
                    let mut cfg = SimConfig::new(model, capacity, s);
                    cfg.shape = shape;
                    cfg.sim_seconds = seconds;
                    cfg.warmup_seconds = seconds / 6.0;
                    cfg.seed = seed;
                    cfg.max_batch = max_batch;
                    cfg.spec_k = spec_k;
                    cfg.shape.think_median_s *= think_scale;
                    cfg.shape.start_scale = start_scale;
                    apply(&mut cfg);
                    let t = std::time::Instant::now();
                    let r = run(&cfg);
                    println!(
                        "{m}\t{s}\t{name}\t{seed}\t{}\t# {:.1}s wall",
                        r.row(),
                        t.elapsed().as_secs_f64()
                    );
                }
            }
        }
    }
}

/// Where `max/mach/docs/agentx-session-sim.md` has the `AgentX` trace
/// converted to, under the home directory.
const AGENTX_TRACE: &str = "agentx-times.jsonl";
/// The seeds a calibration run pairs, as the A/B's comparison used.
const CALIBRATION_SEEDS: u64 = 40;

/// Replays the converted `AgentX` trace under [`glm53_flash_c48`], one row a
/// seed, for comparison with the B200 A/B. Run it on each tree being compared.
#[test]
#[ignore = "calibration: replays the AgentX trace as the GLM-5.3-Flash c48 A/B ran; minutes"]
fn glm53_flash_c48_replay() {
    let home = std::env::var("HOME").expect("a home directory");
    let trace = Arc::new(Trace::load(&format!("{home}/{AGENTX_TRACE}")));
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(14);
    let seeds: Vec<u64> = (1..=CALIBRATION_SEEDS).collect();
    let mut rows: Vec<(u64, String)> = std::thread::scope(|scope| {
        let workers: Vec<_> = seeds
            .chunks(seeds.len().div_ceil(threads))
            .map(|chunk| {
                let trace = Arc::clone(&trace);
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|&seed| {
                            let mut cfg = SimConfig::new(Model::Glm53Flash, 0, 48);
                            glm53_flash_c48(&mut cfg);
                            cfg.seed = seed;
                            cfg.trace = Some(Arc::clone(&trace));
                            (seed, run(&cfg).row())
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("a replay thread"))
            .collect()
    });
    rows.sort_by_key(|&(seed, _)| seed);
    println!("seed\t{}", SimReport::HEADER);
    for (seed, row) in rows {
        println!("{seed}\t{row}");
    }
}
