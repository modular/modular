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
//! Label scoring through the real executor's overlap routing, over the fake
//! bridge: a scored row reads the forward's logits before any sampler work
//! touches them, a scoring batch skips the chained-sampler routes, and a batch
//! with no scoring row keeps its existing path and pays no logits copy.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::{Arc, Mutex};

use engine_core::{
    AsyncExecToken, Dtype, Executor as _, LabelScoring, ModelHandle, TensorMapHandle,
    test_util::{FakeBridge, FakeTensorMeta},
};

use super::*;
use crate::{
    kv_leaves::test_models::{Shape, config as fixture_config, model as fixture_model},
    label_scores::score_label_rows,
    unified_test_rig::{POOL, Rig, Row},
};

const VOCAB: usize = 8;
const LOGITS_ID: u32 = 900_001;
const TOKENS_ID: u32 = 900_002;

type Log = Arc<Mutex<Vec<&'static str>>>;

/// Records which sampler entry points the executor reaches, in order. Its
/// `score_labels` is the production scoring code over the logits the bridge
/// serves.
struct ProbeSampler {
    log: Log,
    model: ModelHandle,
    inputs: TensorMapHandle,
}

// SAFETY: the test owns the sampler and drives it from one thread, as the
// executor thread owns a real one.
unsafe impl Sync for ProbeSampler {}

impl Sampler for ProbeSampler {
    fn sample(
        &mut self,
        _: &mut dyn RuntimeBridge,
        _: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) -> SmallVec<[SampledToken; 32]> {
        batch
            .sequences
            .iter()
            .map(|_| SampledToken::unusable())
            .collect()
    }

    fn dispatch_async_from(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        _: &mut TensorMapHandle,
        _: &ReadyBatch,
    ) -> Option<AsyncExecToken> {
        self.log.lock().unwrap().push("dispatch");
        Some(rt.execute_model_async_with(&self.model, &mut self.inputs))
    }

    fn score_labels(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) {
        self.log.lock().unwrap().push("score");
        let logits = rt.get_tensor_from_map(output_map, "next_token_logits");
        score_label_rows(rt, Some(&logits), VOCAB, VOCAB, batch);
    }

    fn label_logits(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
    ) -> Option<engine_core::traits::LabelLogits> {
        self.log.lock().unwrap().push("label_logits");
        Some(engine_core::traits::LabelLogits {
            logits: rt.get_tensor_from_map(output_map, "next_token_logits"),
            vocab_size: VOCAB,
            sampleable_vocab: VOCAB,
        })
    }
}

struct Harness {
    ex: Executor,
    rig: Rig,
    log: Log,
}

/// An executor over the overlap chain, with graph capture on when
/// `captured`; no capture has been recorded, so every launch runs its eager
/// forward.
fn harness(captured: bool) -> Harness {
    let shape = Shape::default();
    let cfg = Config {
        overlap_enabled: true,
        sampler_source: SamplerSource::Mef("sampler".to_owned()),
        enable_graph_capture: captured,
        overlap_realize_inplace_mef_path: "realize-inplace".to_owned(),
        ..fixture_config(shape)
    };
    let model = fixture_model(shape);
    let bridge = FakeBridge::new()
        .with_execute_recording()
        .with_host_pads()
        .with_host_pad_copies();
    let mut rig = Rig::of_on(&cfg, &model, POOL, bridge);
    let log = Log::default();
    let mut ex = Executor::new(&cfg, &model).with_unified_kv(rig.kv.clone());
    ex.input_map = Some(PersistentInputMap::new(
        &cfg,
        &model,
        &mut rig.rt,
        &rig.kv,
        None,
    ));
    ex.sampler = Some(Box::new(ProbeSampler {
        log: Arc::clone(&log),
        model: ModelHandle::test_sentinel(7),
        inputs: TensorMapHandle::test_sentinel(1),
    }));
    ex.overlap = OverlapGpuState::new(&cfg, &mut rig.rt).expect("helpers");
    Harness { ex, rig, log }
}

impl Harness {
    /// Serves `logits` as the forward's output and `tokens` as the sampler's.
    fn serve(&self, logits: &[f32], tokens: &[i64]) {
        let rt = &self.rig.rt;
        rt.set_map_lookup("next_token_logits", LOGITS_ID);
        rt.set_tensor_meta(
            LOGITS_ID,
            FakeTensorMeta {
                dtype: Dtype::Float32,
                num_elements: logits.len(),
                data: logits.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            },
        );
        rt.set_map_lookup("output0", TOKENS_ID);
        rt.set_tensor_meta(
            TOKENS_ID,
            FakeTensorMeta {
                dtype: Dtype::Int64,
                num_elements: tokens.len(),
                data: tokens.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            },
        );
    }

    fn launch(&mut self, batch: ReadyBatch) -> LaunchedBatch {
        let Self { ex, rig, .. } = self;
        ex.launch(&mut rig.rt, batch, None).expect("launch")
    }

    fn retire(&mut self, launched: LaunchedBatch) -> Vec<i64> {
        let Self { ex, rig, .. } = self;
        let result = ex.retire(&mut rig.rt, launched).expect("retire");
        result
            .sampled_tokens
            .iter()
            .map(|row| row[0].get().expect("usable token"))
            .collect()
    }

    fn sampler_calls(&self) -> Vec<&'static str> {
        self.log.lock().unwrap().clone()
    }

    /// Forwards enqueued, and whether the sampler MEF was chained onto one.
    fn forwards_and_chains(&self) -> (usize, usize) {
        let order = self.rig.rt.execution_order();
        let count = |tag| order.iter().filter(|op| **op == tag).count();
        (count("execute"), count("sampler_chain"))
    }
}

/// Row 0 is a plain decode, row 1 the prompt's closing prefill chunk.
fn mixed(rig: &mut Rig) -> ReadyBatch {
    rig.batch(&[Row::decode(2, 5), Row::prefill(1, 0, 3)])
}

fn prefill_only(rig: &mut Rig) -> ReadyBatch {
    rig.batch(&[Row::prefill(1, 0, 3), Row::prefill(2, 0, 2)])
}

/// Logits whose `row`th row is `0.5 * column`, so each row normalizes
/// differently and a row read at the wrong offset scores wrongly.
fn logits_for(rows: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|row| (0..VOCAB).map(move |col| 0.5 * (col as f32) * (row + 1) as f32))
        .collect()
}

fn expected_scores(logits: &[f32], row: usize, ids: &[usize]) -> Vec<f32> {
    let row = &logits[row * VOCAB..(row + 1) * VOCAB];
    let sum: f64 = row.iter().map(|&v| f64::from(v).exp()).sum();
    ids.iter()
        .map(|&id| (f64::from(row[id]) - sum.ln()) as f32)
        .collect()
}

fn score_row(batch: &mut ReadyBatch, row: usize) -> Arc<LabelScoring> {
    let handle = Arc::new(LabelScoring::new(vec![7, 0]));
    batch.sequences[row].label_scoring = Some(Arc::clone(&handle));
    handle
}

fn assert_scored(handle: &LabelScoring, logits: &[f32], row: usize) {
    let scores = handle
        .result()
        .expect("the row was scored")
        .as_ref()
        .expect("scores");
    let want = expected_scores(logits, row, &[7, 0]);
    assert_eq!(scores.len(), want.len());
    for (got, want) in scores.iter().zip(&want) {
        assert!((got - want).abs() < 1e-5, "{scores:?} vs {want:?}");
    }
}

#[test]
fn a_scoring_prefill_copies_the_logits_before_the_sampler_dispatches() {
    let mut h = harness(false);
    let logits = logits_for(2);
    h.serve(&logits, &[11, 12]);
    let mut batch = prefill_only(&mut h.rig);
    let handle = score_row(&mut batch, 1);

    let launched = h.launch(batch);

    assert_eq!(h.sampler_calls(), ["label_logits", "dispatch"]);
    assert!(handle.result().is_none(), "scored at retire, not launch");
    assert_eq!(h.retire(launched), [11, 12]);
    assert_scored(&handle, &logits, 1);
    assert_eq!(h.rig.rt.copy_tensor_to_host_calls(), 0, "no blocking copy");
}

#[test]
fn an_unscored_prefill_takes_the_sampler_with_no_logits_copy() {
    let mut h = harness(false);
    h.serve(&logits_for(2), &[11, 12]);
    let batch = prefill_only(&mut h.rig);

    let launched = h.launch(batch);

    assert_eq!(h.sampler_calls(), ["dispatch"]);
    assert_eq!(h.rig.rt.copy_tensor_to_host_calls(), 0);
    assert_eq!(h.retire(launched), [11, 12]);
}

/// The mixed batch skips the chained sampler: the launch copies the raw
/// logits into a page-locked pad before it dispatches the sampler, which may
/// edit them in place, and `retire` scores the landed copy. No blocking copy.
fn scoring_mixed_batch_samples_late(captured: bool) {
    let mut h = harness(captured);
    let logits = logits_for(2);
    h.serve(&logits, &[21, 22]);
    let mut batch = mixed(&mut h.rig);
    let handle = score_row(&mut batch, 1);

    let launched = h.launch(batch);

    assert_eq!(
        h.sampler_calls(),
        ["label_logits", "dispatch"],
        "the logits are copied before the sampler dispatches, never chained"
    );
    assert_eq!(h.forwards_and_chains().1, 0, "no chained sampler MEF");
    assert!(handle.result().is_none(), "scored at retire, not launch");

    assert_eq!(h.retire(launched), [21, 22]);

    assert_eq!(
        h.sampler_calls(),
        ["label_logits", "dispatch"],
        "no late sampling"
    );
    assert_scored(&handle, &logits, 1);
    assert_eq!(h.rig.rt.copy_tensor_to_host_calls(), 0, "no blocking copy");
    assert_eq!(h.forwards_and_chains().1, 0);
}

#[test]
fn a_scoring_mixed_batch_skips_the_eager_sampler_chain() {
    scoring_mixed_batch_samples_late(false);
}

#[test]
fn a_scoring_mixed_batch_skips_the_captured_route_sampler_dispatch() {
    scoring_mixed_batch_samples_late(true);
}

#[test]
fn an_unscored_mixed_batch_dispatches_its_sampler_at_launch() {
    let mut h = harness(false);
    h.serve(&logits_for(2), &[21, 22]);
    let batch = mixed(&mut h.rig);

    let launched = h.launch(batch);

    assert_eq!(h.sampler_calls(), ["dispatch"]);
    assert_eq!(
        h.forwards_and_chains().1,
        0,
        "the sampler follows the forward on its stream"
    );
    assert_eq!(h.retire(launched), [21, 22]);
    assert_eq!(h.sampler_calls(), ["dispatch"], "no late sampling");
    assert_eq!(h.rig.rt.copy_tensor_to_host_calls(), 0);
}

#[test]
fn an_unscored_mixed_batch_dispatches_the_sampler_on_the_captured_route() {
    let mut h = harness(true);
    h.serve(&logits_for(2), &[21, 22]);
    let batch = mixed(&mut h.rig);

    let launched = h.launch(batch);

    assert_eq!(h.sampler_calls(), ["dispatch"]);
    assert_eq!(h.retire(launched), [21, 22]);
    assert_eq!(h.sampler_calls(), ["dispatch"]);
    assert_eq!(h.rig.rt.copy_tensor_to_host_calls(), 0);
}
