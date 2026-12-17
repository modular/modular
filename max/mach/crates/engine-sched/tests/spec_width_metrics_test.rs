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
//! The adaptive width's round-up and switch metrics, scraped from a real
//! registry. Own binary on purpose: `install_meter_provider` is
//! process-global over a `OnceLock`, so a second test in this binary would
//! read another's samples.

mod common;

use common::{exposition, unified_sched};
use engine_core::{
    Config, Request, RequestId, SampledToken, SpecAlgorithm, SpecDecodeConfig,
    ready_batch::{ExecutionResult, ReadyBatch, SpecStepPlan},
};
use engine_sched::Scheduler;
use smallvec::smallvec;

/// The value of the sample exported as exactly `name` and carrying every
/// entry of `tags`.
fn sample(registry: &prometheus::Registry, name: &str, tags: &[(&str, &str)]) -> Option<f64> {
    exposition(registry)
        .lines()
        .filter(|line| !line.starts_with('#'))
        .find(|line| {
            line.split(['{', ' ']).next() == Some(name)
                && tags
                    .iter()
                    .all(|(k, v)| line.contains(&format!("{k}=\"{v}\"")))
        })
        .and_then(|line| line.rsplit_once(' '))
        .and_then(|(_, value)| value.parse::<f64>().ok())
}

/// A spec scheduler at K = 5 over the real unified pool, with the adaptive
/// candidates `widths` (`None` keeps the flag off).
fn adaptive_sched(adaptive_widths: Option<Vec<usize>>) -> Scheduler {
    let mut model = common::model();
    model.name = "modular/MiniMax-M3.1-preview-tp".into();
    model.kv_cache_configs.push(
        engine_core::model_registry::spec_draft_kv_group(&model.name, SpecAlgorithm::Dflash)
            .unwrap(),
    );
    unified_sched(
        Config {
            max_batch_size: 4,
            max_seq_len: 8192,
            spec: SpecDecodeConfig {
                enabled: true,
                k: 5,
                adaptive_widths,
                ..SpecDecodeConfig::default()
            },
            ..Config::default()
        },
        model,
        256,
        None,
    )
}

fn request(id: u64, tokens: &[i64]) -> Request {
    Request {
        id: RequestId(id),
        prompt_tokens: tokens.iter().copied().collect(),
        max_new_tokens: 64,
        ignore_eos: true,
        ..Request::default()
    }
}

/// Boot cost records from `(width, rows, time)` triples; the choice reads
/// the times, the round-up the rows.
fn costs(pairs: &[(usize, usize, f64)]) -> Vec<engine_core::CapturedVerifyCost> {
    pairs
        .iter()
        .map(|&(width, rows, time)| engine_core::CapturedVerifyCost {
            width,
            rows,
            cache_length: 64,
            step_time_s: Some(time),
        })
        .collect()
}

/// One slow step that accepts nothing: one token per row, so the controller
/// sees width 5 with zero acceptance.
fn result(batch: ReadyBatch) -> ExecutionResult {
    let rows = batch.batch_size();
    ExecutionResult {
        batch,
        sampled_tokens: (0..rows)
            .map(|_| smallvec![SampledToken::new(99)])
            .collect(),
        spec_next_draft_tokens: Some((0..rows).map(|_| smallvec![10, 11, 12, 13, 14]).collect()),
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        request_errors: Vec::new(),
        step_timing: None,
    }
}

/// With the flag off no width instrument records anything; with it on,
/// each step records the width it chose and ran, and a change counts one
/// switch.
#[tokio::test]
async fn adaptive_steps_record_width_and_switches() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
    // The flag-off phase first: a spec-eligible decode step with no adaptive
    // list must record neither width instrument.
    let mut plain = adaptive_sched(None);
    plain.enqueue(request(1, &[1, 2, 3]));
    let context = plain.construct_batch().expect("context batch");
    plain.advance(&result(context));
    for _ in 0..2 {
        let step = plain.construct_batch().expect("decode batch");
        assert_eq!(step.spec_plan, SpecStepPlan::Verify { k: 5 });
        plain.advance(&result(step));
    }
    assert_eq!(
        sample(
            &registry,
            "max_spec_decode_verify_width_count",
            &[] as &[(&str, &str)]
        ),
        None,
        "the flag-off steps record no width sample"
    );
    assert_eq!(
        sample(
            &registry,
            "max_spec_decode_width_switch_count_total",
            &[] as &[(&str, &str)]
        ),
        None,
        "the flag-off steps record no switch sample"
    );

    let mut sched = adaptive_sched(Some(vec![1, 5]));
    // The narrow graph is ten times cheaper, so every step chooses it
    // while the grid holds it.
    sched.set_captured_verify_costs(&costs(&[(1, 1, 0.1), (5, 8, 1.0)]));
    sched.enqueue(request(1, &[1, 2, 3]));
    let context = sched.construct_batch().expect("context batch");
    sched.advance(&result(context));
    for _ in 0..7 {
        let step = sched.construct_batch().expect("decode batch");
        assert_eq!(step.spec_plan, SpecStepPlan::Verify { k: 1 });
        sched.advance(&result(step));
    }
    // Only the 5-wide graph covers a row now, so the choice takes it and
    // the width switches.
    sched.set_captured_verify_costs(&costs(&[(5, 8, 1.0)]));
    let step = sched.construct_batch().expect("decode batch");
    assert_eq!(step.spec_plan, SpecStepPlan::Verify { k: 5 });
    sched.advance(&result(step));

    let widths = &[] as &[(&str, &str)];
    assert_eq!(
        sample(&registry, "max_spec_decode_verify_width_count", widths),
        Some(8.0),
        "seven steps at the chosen 1, one at the chosen 5"
    );
    assert_eq!(
        sample(&registry, "max_spec_decode_verify_width_sum", widths),
        Some(12.0)
    );
    assert_eq!(
        sample(
            &registry,
            "max_spec_decode_width_switch_count_total",
            &[] as &[(&str, &str)]
        ),
        Some(1.0),
        "one switch 1 -> 5"
    );
}
