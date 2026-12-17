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
//! Microbenchmark: the host cost of a `ReadyBatch` at the M3.1 `DSpark` DI
//! decode shape, built by the real scheduler over the unified KV pool on a fake
//! bridge: `modular/MiniMax-M3.1-preview-ep8-dp8` with its drafter's group (DP8,
//! page 128), K = 7 verify steps, a 1M-token context bound, 64 or 96 rows at
//! ~95K tokens of context each.
//!
//! Per decode step it times `construct_batch` (with its `sched.construct`
//! details), `advance`, and the executor's hand-off of the batch to the
//! launched step: the clone `Executor::launch` used to take, against the move
//! it takes now. The batch's per-group lookup tables are `rows × lut_width`
//! for every paged leaf, and `lut_width` follows the context bound, not the
//! rows' context, so a clone copies megabytes whatever the load.
//!
//! The `_with_masks` arm attaches K + 1 grammar bitmasks to a quarter of the
//! rows, as a verify step carries without gated grammar masks. The
//! `_fp4_leaves` arm packs the KV as NVFP4 (`--kv-cache-dtype float4_e2m1fn`),
//! whose scales groups make five paged leaves in all.
//!
//! Run with: `cargo test --release -p engine-sched --test launch_handoff_bench
//!           -- --ignored --nocapture --exact <arm>`
//!
//! One arm per process: the clone's cost is mostly page faults on freshly
//! mapped memory, so an earlier arm's heap moves it by up to 8x.
//!
//! Marked `#[ignore]` so it doesn't run in normal CI. ~5 s wall time per arm.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::{sync::Arc, time::Instant};

use engine_core::{
    AsyncTokenStream, Config, LaunchedBatch, SampledToken, SpecAlgorithm, SpecDecodeConfig,
    model_registry,
    phase::{Kind, Phase, PhaseAggregate, snapshot},
    ready_batch::{ExecutionResult, ReadyBatch, SpecStepPlan},
    request::{Request, RequestId},
};
use engine_kv::{
    UnifiedKvCache,
    derive::{DeriveInput, derive},
    pool::testing::gen_tokens,
};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler};
use smallvec::SmallVec;

const M31: &str = "modular/MiniMax-M3.1-preview-ep8-dp8";
const K: usize = 7;
const MAX_SEQ: usize = 1 << 20;
const CONTEXT: usize = 95_000;
const WARMUP_STEPS: usize = 16;
const TIMED_STEPS: usize = 256;
/// Mask words per position at M3.1's 200,064-token vocabulary.
const MASK_WORDS: usize = 200_064_usize.div_ceil(32);

struct Arm {
    rows: usize,
    masks: bool,
    fp4_leaves: bool,
}

fn scheduler(arm: &Arm) -> Scheduler {
    let mut model = model_registry::params_for_id(M31).expect("registered");
    // As `--kv-cache-dtype` sets it, before the drafter's group is appended.
    let format = if arm.fp4_leaves {
        "float4_e2m1fn"
    } else {
        "float8_e4m3fn"
    };
    model
        .apply_kv_cache_format(format)
        .expect("an M3.1 KV format");
    model
        .kv_cache_configs
        .extend(model_registry::spec_draft_kv_groups(
            M31,
            SpecAlgorithm::Dspark,
        ));
    let replicas = model.data_parallel_degree();
    let config = Config {
        max_batch_size: arm.rows,
        max_seq_len: MAX_SEQ,
        device_ordinals: (0..replicas).collect(),
        enable_prefix_caching: true,
        spec: SpecDecodeConfig {
            enabled: true,
            k: K,
            algorithm: SpecAlgorithm::Dspark,
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    let spec = derive(&DeriveInput::for_config(&config, &model))
        .expect("M3.1 derives")
        .spec;
    // Each replica pool holds its rows' context and decode growth, and one
    // maximum-length request for the boot check.
    let page = u64::from(spec.page_size);
    let per_page: u64 = spec.leaves.iter().map(|l| l.data_bytes).sum();
    let rows_pages = (arm.rows.div_ceil(replicas) * (CONTEXT + 8192)) as u64 / page;
    let pages = rows_pages.max(MAX_SEQ as u64 / page) * 5 / 4;
    let cache = UnifiedKvCache::for_test(spec, pages * per_page);
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 1 << 20,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    Scheduler::new(config, &model, Arc::new(cache), Some(policy))
}

/// Two or three committed tokens per verify row (M3.1's acceptance is about
/// 2.4), and K next-round drafts for every row.
fn execution(batch: ReadyBatch, step: usize) -> ExecutionResult {
    let rows = batch.batch_size();
    let sampled_tokens = batch
        .sequences
        .iter()
        .enumerate()
        .map(|(i, seq)| {
            let n = if seq.is_prefilling {
                1
            } else {
                2 + (i + step) % 2
            };
            (0..n)
                .map(|j| {
                    let t = 1_000 + (seq.id.0 * 977 + (seq.cached_token_count + j) as u64 * 131);
                    SampledToken::new((t % 40_000).cast_signed())
                })
                .collect()
        })
        .collect();
    ExecutionResult {
        batch,
        sampled_tokens,
        request_errors: Vec::new(),
        spec_next_draft_tokens: Some((0..rows).map(|_| (10_i64..).take(K).collect()).collect()),
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        step_timing: None,
    }
}

/// Mean nanoseconds per step of every `sched.construct` detail between two
/// snapshots.
fn construct_details(before: &[PhaseAggregate], after: &[PhaseAggregate]) -> Vec<(Phase, f64)> {
    let total =
        |s: &[PhaseAggregate], p: Phase| s.iter().find(|a| a.phase == p).map_or(0, |a| a.total_ns);
    let mut out: Vec<(Phase, f64)> = after
        .iter()
        .filter(|a| {
            a.phase.kind() == Kind::Detail && a.phase.parent_id() == Some("sched.construct")
        })
        .map(|a| {
            let ns = total(after, a.phase) - total(before, a.phase);
            (a.phase, ns as f64 / TIMED_STEPS as f64)
        })
        .filter(|(_, ns)| *ns > 0.0)
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

fn mean_us(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64 * 1e6
}

/// The `q` quantile in microseconds.
fn quantile_us(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() as f64 * q) as usize).min(v.len() - 1)] * 1e6
}

/// Mean, median and p99, in microseconds.
fn stats(v: &mut [f64]) -> String {
    format!(
        "{:8.1} us/step (p50 {:8.1}, p99 {:8.1})",
        mean_us(v),
        quantile_us(v, 0.5),
        quantile_us(v, 0.99)
    )
}

fn run(arm: &Arm) {
    let mut sched = scheduler(arm);
    let mut streams = Vec::new();
    for id in 1..=arm.rows as u64 {
        let stream = Arc::new(AsyncTokenStream::new(RequestId(id)));
        streams.push(Arc::clone(&stream));
        sched.enqueue(Request {
            id: RequestId(id),
            prompt_tokens: gen_tokens(id, CONTEXT).into_iter().map(i64::from).collect(),
            max_new_tokens: 1 << 16,
            ignore_eos: true,
            eos_token_ids: SmallVec::new(),
            stream: Some(stream),
            ..Request::default()
        });
    }
    let drain = |streams: &[Arc<AsyncTokenStream>]| {
        for s in streams {
            drop(s.drain_all());
        }
    };
    let mut step = 0;
    let mut warm = 0;
    while warm < WARMUP_STEPS {
        let batch = sched.construct_batch().expect("a batch");
        if matches!(batch.spec_plan, SpecStepPlan::Verify { .. }) && batch.batch_size() == arm.rows
        {
            warm += 1;
        }
        sched.advance(&execution(batch, step));
        step += 1;
        drain(&streams);
    }

    let (mut construct, mut clone, mut moved, mut advance) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut lut_bytes = 0;
    let before = snapshot();
    for _ in 0..TIMED_STEPS {
        let t = Instant::now();
        let mut batch = sched.construct_batch().expect("a decode batch");
        construct.push(t.elapsed().as_secs_f64());
        assert!(
            matches!(batch.spec_plan, SpecStepPlan::Verify { k } if k == K),
            "every timed step verifies K drafts"
        );
        assert_eq!(batch.batch_size(), arm.rows, "every row decodes");
        if arm.masks {
            let mask = vec![u32::MAX; MASK_WORDS];
            batch.spec_bitmasks = Some(
                (0..arm.rows)
                    .map(|r| {
                        if r % 4 == 0 {
                            vec![Some(mask.clone()); K + 1]
                        } else {
                            vec![None; K + 1]
                        }
                    })
                    .collect(),
            );
        }
        lut_bytes = batch
            .kv_inputs
            .classes
            .iter()
            .map(|c| c.lookup_table.len() * 4)
            .sum::<usize>();

        // Before: `launch` cloned the batch into the `LaunchedBatch` and
        // dropped the original once the step was in flight.
        let t = Instant::now();
        let launched = LaunchedBatch::new(batch.clone());
        drop(batch);
        clone.push(t.elapsed().as_secs_f64());
        // After: it moves the batch in.
        let t = Instant::now();
        let launched = LaunchedBatch::new(std::hint::black_box(launched).batch);
        moved.push(t.elapsed().as_secs_f64());

        let result = execution(launched.batch, step);
        let t = Instant::now();
        sched.advance(&result);
        advance.push(t.elapsed().as_secs_f64());
        step += 1;
        drain(&streams);
    }
    let details = construct_details(&before, &snapshot());

    let leaves = if arm.fp4_leaves {
        "5 paged leaves (nvfp4+dspark)"
    } else {
        "3 paged leaves (fp8+dspark)"
    };
    println!(
        "{} rows, {leaves}, masks {}: lookup tables {:.1} MB per batch",
        arm.rows,
        arm.masks,
        lut_bytes as f64 / 1e6
    );
    println!("  construct {}", stats(&mut construct));
    for (phase, ns) in details {
        println!("    {:<28} {:8.1} us/step", phase.to_string(), ns / 1e3);
    }
    println!("  advance   {}", stats(&mut advance));
    println!("  hand-off, clone {}", stats(&mut clone));
    println!("  hand-off, move  {}", stats(&mut moved));
}

/// The scheduler's construct path is deep; the engine loop runs on a 16 MiB
/// stack.
fn on_big_stack(arm: Arm) {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || run(&arm))
        .expect("spawn")
        .join()
        .expect("bench thread");
}

#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn launch_handoff_at_64_rows() {
    on_big_stack(Arm {
        rows: 64,
        masks: false,
        fp4_leaves: false,
    });
}

#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn launch_handoff_at_96_rows() {
    on_big_stack(Arm {
        rows: 96,
        masks: false,
        fp4_leaves: false,
    });
}

#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn launch_handoff_at_64_rows_with_masks() {
    on_big_stack(Arm {
        rows: 64,
        masks: true,
        fp4_leaves: false,
    });
}

#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn launch_handoff_at_96_rows_fp4_leaves() {
    on_big_stack(Arm {
        rows: 96,
        masks: false,
        fp4_leaves: true,
    });
}
