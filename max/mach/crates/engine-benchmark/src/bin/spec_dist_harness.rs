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
//! `spec_dist_harness` — DISTINF-119 Slice 4 Phase 2 distribution harness.
//!
//! Drives the real scheduler→executor→MEF path in-process, one request at a
//! time (bs=1), with a fixed prompt and a distinct per-request seed, and
//! records every committed token to JSONL. Run once with `--spec` (a fused MEF
//! declaring per-row stochastic acceptance) and once eager (GPU
//! sampler MEF, no spec) to compare committed-token distributions per
//! position. Prints the spec engagement snapshot at exit — an engagement rate
//! far below 1.0 means the fused path silently fell back and the run is
//! invalid.

#![allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::struct_excessive_bools
)]

use std::{io::Write as _, sync::Arc, time::Instant};

use clap::Parser;
use engine_core::{
    AsyncTokenStream, Config, SamplerConfig, SamplerOverrides, SamplerSource, SpecAlgorithm,
    SpecCompatibilityOptions, SpecDecodeConfig, Submission, SubmitKind, TextSubmit,
    model_registry::params_for_id,
};
use engine_driver::Engine;
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy};
use tracing::info;

#[derive(Parser, Debug)]
#[command(name = "spec-dist-harness")]
struct Cli {
    /// `HuggingFace` model ID registered in the model registry.
    #[arg(long)]
    model_id: String,

    /// Target model MEF path: the eager arm's MEF, or with `--spec` the fused
    /// spec MEF, which serves every forward.
    #[arg(long)]
    model: String,

    /// Weights directory.
    #[arg(long)]
    weights: String,

    /// GPU sampler MEF (eager arm). Empty runs host argmax, greedy only.
    #[arg(long, default_value = "", conflicts_with = "spec")]
    sampler: String,

    /// GPU device ordinal (must match the MEF export ordinal).
    #[arg(long, default_value = "0")]
    device: usize,

    #[arg(long, default_value = "16")]
    max_batch_size: usize,

    #[arg(long, default_value = "4096")]
    max_seq_len: usize,

    // ---- Spec arm ----------------------------------------------------------
    #[arg(long, default_value = "false")]
    spec: bool,

    #[arg(long, default_value = "3")]
    num_speculative_tokens: engine_core::verify_width::VerifyWidthList,

    #[arg(long, default_value = "")]
    spec_model_path: String,

    // ---- Workload ----------------------------------------------------------
    /// Fixed prompt as comma-separated token IDs.
    #[arg(long)]
    prompt_tokens: String,

    /// Number of distinct seeds (= sequential bs=1 requests).
    #[arg(long, default_value = "50000")]
    num_seeds: u64,

    /// First seed; request i uses seed `seed_base + i`.
    #[arg(long, default_value = "1000000")]
    seed_base: u64,

    /// Tokens generated per request (`ignore_eos` is always set).
    #[arg(long, default_value = "4")]
    max_new_tokens: usize,

    // ---- Per-request sampling (the whole point of the harness) -------------
    #[arg(long, default_value = "1.0")]
    temperature: f32,

    /// The default keeps the whole vocabulary, so the gate compares
    /// untruncated distributions.
    #[arg(long, default_value = "262144")]
    top_k: i64,

    #[arg(long, default_value = "1.0")]
    top_p: f32,

    /// Re-run the first N seeds a second time and count token mismatches
    /// (same-seed determinism check). 0 disables.
    #[arg(long, default_value = "0")]
    repeat_check: u64,

    /// Output JSONL path: one `{"seed":..,"tokens":[..]}` line per request.
    #[arg(long)]
    output: String,
}

/// Run one request to completion through the sync step loop; returns its
/// committed tokens.
fn run_one(engine: &mut Engine, prompt: &[i64], cli: &Cli, seed: u64) -> Vec<i64> {
    let overrides = SamplerOverrides {
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
        temperature: Some(cli.temperature),
        top_k: Some(cli.top_k),
        top_p: Some(cli.top_p),
        min_p: None,
        seed: Some(seed),
        thinking_temperature: None,
    };
    let prov = std::env::var_os("MACH_SPEC_PROVENANCE").is_some_and(|v| v == "1");
    if prov {
        eprintln!("SPECPROV_REQ_START seed={seed}");
    }
    let stream: Arc<AsyncTokenStream> = engine
        .submit(Submission {
            tokens: prompt,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: cli.max_new_tokens,
                ignore_eos: true,
                sampling: overrides,
                ..TextSubmit::default()
            }),
        })
        .expect("submit failed");
    let mut tokens = Vec::with_capacity(cli.max_new_tokens);
    while !stream.is_done() {
        engine.step();
        while let Some(t) = stream.try_pop() {
            tokens.push(t);
        }
    }
    while let Some(t) = stream.try_pop() {
        tokens.push(t);
    }
    if prov {
        eprintln!("SPECPROV_REQ_END seed={seed} tokens={tokens:?}");
    }
    tokens
}

fn main() {
    engine_rt::ensure_mojo_jit_lib_paths();
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let prompt: Vec<i64> = cli
        .prompt_tokens
        .split(',')
        .map(|s| s.trim().parse().expect("bad --prompt-tokens entry"))
        .collect();
    assert!(!prompt.is_empty(), "--prompt-tokens must be non-empty");

    let model_params = params_for_id(&cli.model_id).expect("unknown --model-id");
    let config = Config {
        model_path: if cli.spec {
            String::new()
        } else {
            cli.model.clone()
        },
        weights_path: cli.weights.clone(),
        sampler_source: SamplerSource::resolve(Some(&cli.sampler), false, true)
            .expect("spec permits an unnamed sampler"),
        max_batch_size: cli.max_batch_size,
        max_seq_len: cli.max_seq_len,
        gpu_ordinal: cli.device,
        // Engine default stays greedy; non-greedy arrives ONLY via the
        // per-request overrides (the config the gate was designed for).
        sampler: SamplerConfig::default(),
        spec: SpecDecodeConfig {
            enabled: cli.spec,
            k: cli.num_speculative_tokens.k(),
            adaptive_widths: cli
                .num_speculative_tokens
                .adaptive_for(cli.spec)
                .map(<[usize]>::to_vec),
            algorithm: SpecAlgorithm::Mtp,
            spec_model_path: cli.spec_model_path.clone(),
            spec_mef_path: if cli.spec {
                cli.model.clone()
            } else {
                String::new()
            },
            // The harness drafts for Gemma MTP, which rolls back no recurrent state.
            ring_rollback: false,
        },
        ..Config::default()
    };
    // Windowed-KV models (Gemma 4) require chunked prefill; the default
    // scheduling config has it on with a 2048 prefill budget.
    let sched_config = DefaultSchedulingConfig::default();
    config
        .validate_spec_compatibility(
            &model_params,
            SpecCompatibilityOptions {
                spec_overlap_support: engine_rt::spec_runtime::dflash_overlap_support(
                    config.spec_declared_backend(&model_params),
                ),
                enable_chunked_prefill: sched_config.enable_chunked_prefill,
                enable_in_flight_batching: sched_config.enable_in_flight_batching,
            },
        )
        .expect("spec compatibility validation failed");

    let mut engine = Engine::new(config, model_params);
    engine.initialize(None, Some(DefaultSchedulingPolicy::new(sched_config)));

    // --repeat-check replays seeds AFTER the committed rows are written, so with
    // the provenance tap on it emits SPECPROV rows that have no matching row in
    // --output. The gate joins those two streams and fails on the count
    // mismatch, so refuse the combination rather than silently producing
    // ungateable artifacts.
    assert!(
        !(cli.repeat_check > 0
            && std::env::var_os("MACH_SPEC_PROVENANCE").is_some_and(|v| v == "1")),
        "--repeat-check is incompatible with MACH_SPEC_PROVENANCE=1: the replay \
         pass emits provenance rows with no committed counterpart, which the \
         distribution gate rejects"
    );
    // The replay pass indexes `first`, which is only filled by the first
    // `min(num_seeds, repeat_check)` iterations.
    assert!(
        cli.repeat_check <= cli.num_seeds,
        "--repeat-check ({}) cannot exceed --num-seeds ({})",
        cli.repeat_check,
        cli.num_seeds
    );

    let mut out = std::io::BufWriter::new(
        std::fs::File::create(&cli.output).expect("cannot create --output"),
    );
    let start = Instant::now();
    let mut first: Vec<Vec<i64>> = Vec::new();
    for i in 0..cli.num_seeds {
        let seed = cli.seed_base + i;
        let tokens = run_one(&mut engine, &prompt, &cli, seed);
        writeln!(
            out,
            "{{\"seed\":{seed},\"tokens\":{}}}",
            serde_json::to_string(&tokens).expect("serialize tokens")
        )
        .expect("write output");
        if i < cli.repeat_check {
            first.push(tokens);
        }
        if (i + 1) % 1000 == 0 {
            let elapsed = start.elapsed().as_secs_f64();
            let rate = (i + 1) as f64 / elapsed;
            info!(
                done = i + 1,
                total = cli.num_seeds,
                req_per_s = format!("{rate:.2}"),
                eta_min = format!("{:.1}", (cli.num_seeds - i - 1) as f64 / rate / 60.0),
                "progress"
            );
        }
    }
    out.flush().expect("flush output");
    let total_s = start.elapsed().as_secs_f64();

    let mut repeat_mismatches = 0_u64;
    for i in 0..cli.repeat_check {
        let tokens = run_one(&mut engine, &prompt, &cli, cli.seed_base + i);
        if tokens != first[usize::try_from(i).expect("repeat_check fits usize")] {
            repeat_mismatches += 1;
        }
    }

    // Raw numbers only — the judge rules on them, the harness never does.
    println!(
        "{{\"requests\":{},\"wall_s\":{:.1},\"ms_per_request\":{:.2},\"repeat_check\":{},\"repeat_mismatches\":{}}}",
        cli.num_seeds,
        total_s,
        1000.0 * total_s / cli.num_seeds as f64,
        cli.repeat_check,
        repeat_mismatches,
    );
    if let Some(m) = engine.spec_metrics_snapshot() {
        println!(
            "{{\"spec_stats\":{{\"decode_batches\":{},\"attempted_batches\":{},\"committed_batches\":{},\"committed_rows\":{},\"accepted_draft_tokens\":{},\"engagement_rate\":{:.6},\"fallback_rate\":{:.6},\"avg_accepted_len\":{:.4}}}}}",
            m.decode_batches,
            m.attempted_batches,
            m.committed_batches,
            m.committed_rows,
            m.accepted_draft_tokens,
            m.engagement_rate(),
            m.fallback_rate(),
            m.avg_accepted_len(),
        );
    } else {
        println!("{{\"spec_stats\":null}}");
    }
    engine.shutdown();
}
