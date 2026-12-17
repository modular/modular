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
//!   --release --test agentx_sim_workload -- --ignored --nocapture sweep
//! ```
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

use agentx_sim::{SimConfig, SimReport, TraceShape, run};
use hybrid_agentx::{GIB, Model};

fn model_named(name: &str) -> Model {
    match name {
        "llama" => Model::Llama,
        "gemma4" => Model::Gemma,
        "qwen3_8" => Model::Qwen,
        "minimax" => Model::MiniMax,
        "mimo_tp4" => Model::Mimo,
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
/// window leaves share huge pages 90 and 387 to one, so live windows scattered
/// over every huge page the leaves held kept the full leaf from retyping
/// them, and the prefix cache thrashed (SERVOPT-1774).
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
        (87_993_344, 96_175_400),
        "(cached, prompt) tokens moved; hit {:.6}",
        r.hit_rate()
    );
    let window_share = r.window_share_mean();
    assert!(
        (window_share - 0.365_620_771_948_286_2).abs() < 1e-9,
        "window leaves' mean share of the pool moved to {window_share:?}"
    );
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
