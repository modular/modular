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
//! Per-position acceptance and executed-width metrics from a real registry.

use std::sync::{
    LazyLock, Mutex, MutexGuard,
    atomic::{AtomicUsize, Ordering},
};

use engine_core::{
    Config, KVCacheConfig, ModelParams, Request, RequestId, SampledToken, SpecAlgorithm,
    SpecDecodeConfig,
    ready_batch::{ExecutionResult, ReadyBatch, SpecStepPlan},
};
use engine_kv::UnifiedKvCache;
use engine_sched::Scheduler;
use smallvec::smallvec;

struct MetricsTest {
    registry: MutexGuard<'static, prometheus::Registry>,
}

impl MetricsTest {
    fn start() -> Self {
        // The provider aggregates for the process, so each delta needs one writer.
        static REGISTRY: LazyLock<Mutex<prometheus::Registry>> = LazyLock::new(|| {
            Mutex::new(
                engine_telemetry::prometheus::install_meter_provider().expect("the meter provider"),
            )
        });
        Self {
            registry: REGISTRY
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        }
    }

    fn snapshot(&self) -> String {
        let mut buf = String::new();
        prometheus::TextEncoder::new()
            .encode_utf8(&self.registry.gather(), &mut buf)
            .unwrap();
        buf
    }
}

fn sample(exposition: &str, name: &str, position: Option<usize>) -> f64 {
    let label = position.map(|position| format!("position=\"{position}\""));
    exposition
        .lines()
        .find(|line| {
            line.split(['{', ' ']).next() == Some(name)
                && label.as_ref().is_none_or(|label| line.contains(label))
        })
        .and_then(|line| line.rsplit_once(' '))
        .and_then(|(_, value)| value.parse().ok())
        .unwrap_or(0.0)
}

fn metric_delta(before: &str, after: &str, name: &str) -> f64 {
    sample(after, name, None) - sample(before, name, None)
}

fn position_delta(before: &str, after: &str, position: usize, suffix: &str) -> f64 {
    let name = format!("max_spec_decode_acceptance_rate_per_position{suffix}");
    sample(after, &name, Some(position)) - sample(before, &name, Some(position))
}

/// The test model, the scheduler module's own fixture.
fn model() -> ModelParams {
    ModelParams {
        name: "test".into(),
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 64,
            ..Default::default()
        }],
        page_size: 128,
        vocab_size: 256,
        ..Default::default()
    }
}

/// A scheduler over the real unified pool sized in pages, the scheduler
/// module's own wiring.
fn new_sched(cfg: Config, m: &ModelParams, pages: u64) -> Scheduler {
    let cache = UnifiedKvCache::for_scheduler_test(&cfg, m, pages);
    let dev: std::sync::Arc<UnifiedKvCache> = std::sync::Arc::new(cache);
    Scheduler::new(cfg, m, dev, None)
}

/// A spec config at K, the scheduler module's own fixture.
fn spec_config(k: usize) -> Config {
    Config {
        max_batch_size: 8,
        max_seq_len: 256,
        spec: SpecDecodeConfig {
            enabled: true,
            k,
            algorithm: SpecAlgorithm::Mtp,
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    }
}

/// A sidecar that declares per-row verify, so `Config::per_row_verify_in_effect`
/// reads on.
fn per_row_mef_manifest(tag: &str) -> String {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "mach-sched-mef-{tag}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("model.mef");
    std::fs::write(&mef, tag.as_bytes()).expect("write mef");
    let path = mef.to_str().expect("utf8 temp path").to_owned();
    let hash = engine_core::mef_hash::mef_sha256(&path).expect("hash mef");
    std::fs::write(
        mef.with_extension("input-spec.json"),
        format!(
            r#"{{"mef_sha256": "{hash}", "per_row_verify": true,
                 "bitmask_acceptance": true}}"#
        ),
    )
    .expect("write sidecar");
    path
}

fn make_req(id: u64, prompt: &[i64]) -> Request {
    Request {
        id: RequestId(id),
        prompt_tokens: prompt.iter().copied().collect(),
        max_new_tokens: 64,
        ignore_eos: true,
        ..Request::default()
    }
}

fn make_sched(cfg: Config) -> Scheduler {
    let m = model();
    new_sched(cfg, &m, 64)
}

/// A per-row scheduler whose schedule pins `width`, the scheduler module's
/// own fixture.
fn per_row_sched(k: usize, width: usize, tag: &str) -> Scheduler {
    let mut cfg = spec_config(k);
    cfg.spec.spec_mef_path = per_row_mef_manifest(tag);
    cfg.num_speculative_tokens_per_batch_size = Some(
        format!(r#"[{{"batch_start":1,"batch_end":64,"num_tokens":{width}}}]"#)
            .parse()
            .expect("a valid schedule"),
    );
    make_sched(cfg)
}

/// A per-row scheduler over the adaptive candidates `[2, 5]`, so a step
/// narrows only as far as its own rows can spend.
fn per_row_adaptive_sched(tag: &str, floor: usize) -> Scheduler {
    let mut cfg = spec_config(5);
    cfg.spec.spec_mef_path = per_row_mef_manifest(tag);
    cfg.spec.adaptive_widths = Some(vec![2, 5]);
    cfg.adaptive_speculative_min_batch_size = Some(floor);
    make_sched(cfg)
}

/// A spec scheduler over the adaptive candidates `[1, 5]`.
fn adaptive_width_sched() -> Scheduler {
    let mut cfg = spec_config(5);
    cfg.spec.adaptive_widths = Some(vec![1, 5]);
    let m = model();
    new_sched(cfg, &m, 64)
}

/// Boot cost records from `(width, rows)` pairs at a fixed length and
/// time; the round-up reads only the widths and rows.
fn captured_costs(pairs: &[(usize, usize)]) -> Vec<engine_core::CapturedVerifyCost> {
    pairs
        .iter()
        .map(|&(width, rows)| engine_core::CapturedVerifyCost {
            width,
            rows,
            cache_length: 64,
            step_time_s: Some(1.0),
        })
        .collect()
}

fn run_result(batch: ReadyBatch, toks: &[i64]) -> ExecutionResult {
    ExecutionResult {
        sampled_tokens: toks
            .iter()
            .map(|&t| smallvec![SampledToken::new(t)])
            .collect(),
        batch,
        ..Default::default()
    }
}

/// `result` as a spec forward returns it: `k` next drafts for every row,
/// unless the test supplied its own.
fn spec_result(k: usize, mut result: ExecutionResult) -> ExecutionResult {
    if result.spec_next_draft_tokens.is_none() {
        result.spec_next_draft_tokens = Some(
            result
                .batch
                .sequences
                .iter()
                .map(|_| (7..).take(k).collect())
                .collect(),
        );
    }
    result
}

fn advance_to_decode(sched: &mut Scheduler, k: usize) {
    let batch = sched.construct_batch().expect("prefill batch");
    let rows = batch.batch_size();
    sched.advance(&spec_result(
        k,
        ExecutionResult {
            sampled_tokens: (0..rows)
                .map(|_| smallvec![SampledToken::new(99)])
                .collect(),
            batch,
            ..Default::default()
        },
    ));
}

/// In per-row mode the per-position acceptance rate divides by the rows
/// that verified that position, not every committed row: a row whose
/// verify length is 1 never had an opportunity at position 1.
#[tokio::test]
async fn per_position_acceptance_counts_only_rows_that_reached_the_position() {
    let metrics = MetricsTest::start();
    let mut sched = per_row_sched(5, 2, "prv-per-position");
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[4, 5, 6]));
    advance_to_decode(&mut sched, 5);
    // The seed step stores the scores the next step's drafts carry.
    let batch = sched.construct_batch().expect("the seed batch");
    let mut result = spec_result(5, run_result(batch, &[95, 96]));
    result.spec_next_draft_scores = Some(Box::new(smallvec![
        smallvec![10.0, 11.0, 12.0, 13.0, 14.0],
        smallvec![20.0, 21.0, 22.0, 23.0, 24.0]
    ]));
    sched.advance(&result);

    // Verify lengths [1, 5]: row 1 accepts its only draft, row 2 its
    // first two. Position 1 was reached by one row, which accepted it.
    let batch = sched.construct_batch().expect("the verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 2 });
    let mut result = spec_result(
        5,
        ExecutionResult {
            sampled_tokens: smallvec![
                smallvec![SampledToken::new(90), SampledToken::new(91)],
                smallvec![
                    SampledToken::new(92),
                    SampledToken::new(93),
                    SampledToken::new(94)
                ]
            ],
            batch,
            ..Default::default()
        },
    );
    result.spec_verify_lengths = Some(smallvec![1, 5]);
    let before = metrics.snapshot();
    sched.advance(&result);
    let after = metrics.snapshot();

    assert_eq!(
        position_delta(&before, &after, 0, "_sum"),
        100.0,
        "both rows verified and accepted position 0"
    );
    assert_eq!(
        position_delta(&before, &after, 1, "_sum"),
        100.0,
        "only row 2 verified position 1, and it accepted it"
    );
    // A second step with lengths [1, 2] proves the skip: no committed
    // row reaches positions 2 to 4, so their sample counts stay put.
    let batch = sched.construct_batch().expect("the second verify batch");
    let mut result = spec_result(
        5,
        ExecutionResult {
            sampled_tokens: smallvec![
                smallvec![SampledToken::new(80)],
                smallvec![SampledToken::new(81), SampledToken::new(82)]
            ],
            batch,
            ..Default::default()
        },
    );
    result.spec_verify_lengths = Some(smallvec![1, 2]);
    let before = metrics.snapshot();
    sched.advance(&result);
    let after = metrics.snapshot();
    assert_eq!(
        position_delta(&before, &after, 0, "_count"),
        1.0,
        "both rows verified position 0 again, so it records one more sample"
    );
    for position in 2..5 {
        assert_eq!(
            position_delta(&before, &after, position, "_count"),
            0.0,
            "no committed row verified position {position}, so it records no sample"
        );
    }
}

/// A row without a readback counts the plan width, not the carried K-wide
/// drafts: the tap's fallback keeps the two series in agreement.
#[tokio::test]
async fn per_position_acceptance_falls_back_to_the_plan_width_without_lengths() {
    let metrics = MetricsTest::start();
    let mut sched = per_row_sched(5, 2, "prv-fallback");
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 5);
    // The seed step stores the scores the next step's drafts carry.
    let batch = sched.construct_batch().expect("the seed batch");
    let mut result = spec_result(5, run_result(batch, &[95]));
    result.spec_next_draft_scores =
        Some(Box::new(smallvec![smallvec![10.0, 11.0, 12.0, 13.0, 14.0]]));
    sched.advance(&result);

    // The plan is width 2 while the carried drafts stay K=5 wide; no
    // readback means the row counts the plan's positions only.
    let batch = sched.construct_batch().expect("the verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 2 });
    let result = spec_result(
        5,
        ExecutionResult {
            sampled_tokens: smallvec![smallvec![SampledToken::new(90), SampledToken::new(91)]],
            batch,
            ..Default::default()
        },
    );
    let before = metrics.snapshot();
    sched.advance(&result);
    let after = metrics.snapshot();

    for position in 0..2 {
        assert_eq!(
            position_delta(&before, &after, position, "_count"),
            1.0,
            "the plan width covers position {position}, so it records one more sample"
        );
    }
    for position in 2..5 {
        assert_eq!(
            position_delta(&before, &after, position, "_count"),
            0.0,
            "the plan width never covered position {position}, so it records no sample"
        );
    }
}

/// At uniform width every committed row counts every position, the
/// old all-rows denominator: no verify lengths means no row was
/// denied an opportunity.
#[tokio::test]
async fn per_position_acceptance_counts_every_committed_row_at_uniform_width() {
    let metrics = MetricsTest::start();
    let mut sched = make_sched(spec_config(2));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[4, 5, 6]));
    advance_to_decode(&mut sched, 2);
    // The seed step stores the drafts the next step verifies.
    let batch = sched.construct_batch().expect("the seed batch");
    sched.advance(&spec_result(2, run_result(batch, &[95, 96])));

    // Row 1 accepts 1 of its 2 drafts, row 2 accepts both: position 1
    // was verified by both rows but accepted by one.
    let batch = sched.construct_batch().expect("the verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 2 });
    let result = spec_result(
        2,
        ExecutionResult {
            sampled_tokens: smallvec![
                smallvec![SampledToken::new(90), SampledToken::new(91)],
                smallvec![
                    SampledToken::new(92),
                    SampledToken::new(93),
                    SampledToken::new(94)
                ]
            ],
            batch,
            ..Default::default()
        },
    );
    let before = metrics.snapshot();
    sched.advance(&result);
    let after = metrics.snapshot();

    assert_eq!(
        position_delta(&before, &after, 0, "_sum"),
        100.0,
        "both rows verified and accepted position 0"
    );
    assert_eq!(
        position_delta(&before, &after, 1, "_sum"),
        50.0,
        "both rows verified position 1, but only row 2 accepted it"
    );
}

/// The executed width is the mean verify length over the step's committed
/// verify rows, not the plan width, and each row's length is recorded too.
#[tokio::test]
async fn the_executed_verify_width_is_the_graph_average_not_the_plan() {
    let metrics = MetricsTest::start();
    let mut sched = per_row_adaptive_sched("executed-width", 1);
    // Only width 5 has a covering cost at two rows, so the step runs at 5.
    sched.set_captured_verify_costs(&captured_costs(&[(5, 8)]));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    sched.enqueue(make_req(2, &[1, 2, 3]));
    advance_to_decode(&mut sched, 5);
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 11, 12, 13, 14]));
    assert!(sched.set_spec_draft_tokens(RequestId(2), smallvec![10_i64, 11, 12, 13, 14]));
    let before = metrics.snapshot();
    let batch = sched.construct_batch().expect("the verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 5 });
    let mut result = spec_result(5, run_result(batch, &[95, 96]));
    result.spec_verify_lengths = Some(smallvec![2, 4]);
    sched.advance(&result);
    let after = metrics.snapshot();

    assert_eq!(
        metric_delta(
            &before,
            &after,
            "max_spec_decode_executed_verify_width_count",
        ),
        1.0,
        "one executed-width sample for the one committed verify step"
    );
    assert_eq!(
        metric_delta(&before, &after, "max_spec_decode_executed_verify_width_sum",),
        3.0,
        "(2 + 4) / 2 = 3, not the plan's 5"
    );
    assert_eq!(
        metric_delta(&before, &after, "max_spec_decode_row_verify_length_count",),
        2.0,
        "one row-length sample per committed verify row"
    );
    assert_eq!(
        metric_delta(&before, &after, "max_spec_decode_row_verify_length_sum",),
        6.0
    );
    assert_eq!(
        metric_delta(&before, &after, "max_spec_decode_verify_width_sum",),
        5.0,
        "the plan histogram still records the planned 5 beside it"
    );
}

/// A padding row verifies nothing, so it neither enters the average nor
/// records a row length.
#[tokio::test]
async fn padding_rows_are_excluded_from_the_executed_width() {
    let metrics = MetricsTest::start();
    let mut sched = per_row_adaptive_sched("executed-width-pad", 1);
    sched.set_captured_verify_costs(&captured_costs(&[(5, 8)]));
    for id in 1..=3 {
        sched.enqueue(make_req(id, &[1, 2, 3]));
    }
    advance_to_decode(&mut sched, 5);
    for id in 1..=2 {
        assert!(sched.set_spec_draft_tokens(RequestId(id), smallvec![10_i64, 11, 12, 13, 14]));
    }
    // A row with no stored drafts is the placeholder the step marks.
    sched.clear_spec_state(RequestId(3));
    let batch = sched.construct_batch().expect("the verify batch");
    assert!(
        matches!(batch.spec_plan, SpecStepPlan::Verify { .. }),
        "{:?}",
        batch.spec_plan
    );
    assert_eq!(
        batch.spec_placeholder_rows.as_slice(),
        [false, false, true],
        "row 3 is the marked placeholder"
    );
    let mut result = spec_result(5, run_result(batch, &[95, 96, 97]));
    // The placeholder's 7 must not enter the average or the row lengths.
    result.spec_verify_lengths = Some(smallvec![4, 4, 7]);
    let before = metrics.snapshot();
    sched.advance(&result);
    let after = metrics.snapshot();

    assert_eq!(
        metric_delta(&before, &after, "max_spec_decode_executed_verify_width_sum",),
        4.0,
        "(4 + 4) / 2 = 4 over the two real rows"
    );
    assert_eq!(
        metric_delta(&before, &after, "max_spec_decode_row_verify_length_count",),
        2.0,
        "the placeholder row records no length"
    );
    assert_eq!(
        metric_delta(&before, &after, "max_spec_decode_row_verify_length_sum",),
        8.0
    );
}

/// A verify step whose result carries no per-row lengths records nothing:
/// the graph reported no executed width, so neither instrument samples.
#[tokio::test]
async fn a_verify_step_without_lengths_records_no_executed_width() {
    let metrics = MetricsTest::start();
    let mut sched = adaptive_width_sched();
    sched.set_captured_verify_costs(&captured_costs(&[(5, 8)]));
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 5);
    assert!(sched.set_spec_draft_tokens(RequestId(1), smallvec![10_i64, 11, 12, 13, 14]));
    let batch = sched.construct_batch().expect("the verify batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 5 });
    let result = spec_result(5, run_result(batch, &[95]));
    assert!(result.spec_verify_lengths.is_none());
    let before = metrics.snapshot();
    sched.advance(&result);
    let after = metrics.snapshot();

    assert_eq!(
        metric_delta(
            &before,
            &after,
            "max_spec_decode_executed_verify_width_count",
        ),
        0.0
    );
    assert_eq!(
        metric_delta(&before, &after, "max_spec_decode_row_verify_length_count",),
        0.0
    );
}

/// A context step records nothing even if its result carried lengths: the
/// instruments read committed verify steps only.
#[tokio::test]
async fn a_context_step_records_no_executed_width_in_a_populated_registry() {
    let metrics = MetricsTest::start();
    engine_telemetry::metrics::record_spec_executed_verify_width(3.0);
    engine_telemetry::metrics::record_spec_row_verify_length(3);
    let mut sched = per_row_adaptive_sched("executed-width-context", 1);
    sched.enqueue(make_req(1, &[1, 2, 3]));
    advance_to_decode(&mut sched, 5);
    // No spendable drafts, so the plan is a context step.
    sched.clear_spec_state(RequestId(1));
    let batch = sched.construct_batch().expect("the context batch");
    assert_eq!(batch.spec_plan, SpecStepPlan::Context);
    let mut result = spec_result(5, run_result(batch, &[95]));
    result.spec_verify_lengths = Some(smallvec![5]);
    let before = metrics.snapshot();
    sched.advance(&result);
    let after = metrics.snapshot();

    assert_eq!(
        metric_delta(
            &before,
            &after,
            "max_spec_decode_executed_verify_width_count",
        ),
        0.0
    );
    assert_eq!(
        metric_delta(&before, &after, "max_spec_decode_row_verify_length_count",),
        0.0
    );
}
