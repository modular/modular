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
//! Label scoring: an artifact whose sampler graph returns each row's
//! candidate-label log-probabilities instead of a token.
//!
//! The graph normalizes each logits row over the sampleable vocabulary on the
//! device and gathers it at the row's candidate ids, so a step reads back
//! `[rows, labels]` floats and the engine never reads a logit.

use engine_core::{
    AsyncExecToken, CompiledModelHandle, Dtype, LabelScoringError, ModelHandle, ReadyBatch,
    RuntimeBridge, TensorHandle, TensorMapHandle,
};

use crate::{
    graph_input_stager::as_bytes,
    sampler::{StagingBuffer, stage_tensor},
};

/// The scoring graph's inputs, in the order MAX's `LabelScoringGraph`
/// declares them.
const LOGITS_SLOT: usize = 0;
const LABEL_IDS_SLOT: usize = 1;

/// The graph's one output: `[rows, labels]` float32 log-probabilities.
pub const SCORES_OUTPUT: &str = "output0";

/// The artifact's label-scoring sampler.
pub struct LabelScorer {
    /// Declared first so the references it holds drop before the model.
    inputs: TensorMapHandle,
    /// The step's `[rows, labels]` candidate ids, wired into the label slot
    /// until the next step replaces them.
    label_ids: Option<TensorHandle>,
    staging: Option<StagingBuffer>,
    model: ModelHandle,
    _compiled: CompiledModelHandle,
    /// The forward output that holds each row's next-token logits.
    logits_output: &'static str,
}

impl LabelScorer {
    /// Loads the scoring graph at `mef_path`, which reads the forward's
    /// `logits_output`.
    pub fn new(rt: &mut dyn RuntimeBridge, mef_path: &str, logits_output: &'static str) -> Self {
        let compiled = rt.load_mef(mef_path);
        let model = rt.init_mef(&compiled);
        Self {
            inputs: rt.create_input_map(2),
            label_ids: None,
            staging: None,
            model,
            _compiled: compiled,
            logits_output,
        }
    }

    /// Enqueues the graph over the logits in `output_map` and each row's
    /// candidate ids, padded to the widest row's ([`label_width`]). `None`
    /// when the forward wrote no logits output.
    ///
    /// It runs on every step, as a token sampler does, so the overlap chain
    /// keeps one step shape: a chunk that does not end its prompt reads back
    /// scores that no row publishes.
    pub fn dispatch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) -> Option<AsyncExecToken> {
        self.stage(rt, output_map, batch)
            .then(|| rt.execute_model_async_with(&self.model, &mut self.inputs))
    }

    /// Runs the graph for a synchronous step and publishes its scores
    /// ([`publish`]).
    pub fn score(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) {
        let scores = self.stage(rt, output_map, batch).then(|| {
            let mut outputs = rt.execute_model_with(batch.batch_id, &self.model, &mut self.inputs);
            let scores = rt.get_tensor_from_map(&mut outputs, SCORES_OUTPUT);
            (!scores.is_null())
                .then(|| read_scores(rt, &scores))
                .flatten()
        });
        publish(scores.flatten().as_deref(), batch);
    }

    /// Wires the logits in `output_map` and stages `batch`'s candidate ids.
    /// `false` when the forward wrote no logits output.
    fn stage(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) -> bool {
        let logits = rt.get_tensor_from_map(output_map, self.logits_output);
        if logits.is_null() {
            return false;
        }
        let rows = batch.batch_size();
        let width = label_width(batch);
        // A row that scores nothing reads id 0, whose score no one reads.
        let mut ids = vec![0_i64; rows * width];
        for (row, seq) in batch.sequences.iter().enumerate() {
            if let Some(scoring) = &seq.label_scoring {
                let labels = scoring.token_ids();
                ids[row * width..row * width + labels.len()].copy_from_slice(labels);
            }
        }
        let shape = [rows, width].map(|n| i64::try_from(n).expect("label shape fits in i64"));
        let staged = stage_tensor(
            rt,
            &mut self.staging,
            "_score_label_ids",
            as_bytes(&ids),
            &shape,
            Dtype::Int64,
        );
        rt.wire_slot(&mut self.inputs, LOGITS_SLOT, &logits);
        rt.wire_slot(&mut self.inputs, LABEL_IDS_SLOT, &staged);
        self.label_ids = Some(staged);
        true
    }
}

/// The candidate count of `batch`'s widest scoring row, at least one: the
/// label width the graph's ids and scores take.
#[must_use]
pub fn label_width(batch: &ReadyBatch) -> usize {
    (batch.sequences.iter())
        .filter_map(|seq| seq.label_scoring.as_ref())
        .map(|scoring| scoring.token_ids().len())
        .max()
        .unwrap_or(1)
        .max(1)
}

/// The graph's float32 scores from their host `bytes`, `None` for any other
/// dtype: a narrower one, read as f32, yields finite but wrong scores.
#[must_use]
pub fn decode_scores(bytes: &[u8], dtype: Dtype) -> Option<Vec<f32>> {
    (dtype == Dtype::Float32).then(|| {
        (bytes.as_chunks::<4>().0.iter())
            .map(|b| f32::from_ne_bytes(*b))
            .collect()
    })
}

/// The graph's scores by the blocking copy to the host.
fn read_scores(rt: &mut dyn RuntimeBridge, scores: &TensorHandle) -> Option<Vec<f32>> {
    let host = rt.copy_tensor_to_host(scores);
    if host.is_null() {
        return None;
    }
    // SAFETY: `host` is alive for the rest of this scope, and no other `rt`
    // call mutates it before its bytes are read.
    let raw = unsafe { rt.tensor_data(&host) };
    if raw.is_null() {
        return None;
    }
    let dtype = rt.tensor_dtype(&host);
    let len = rt.tensor_num_elements(&host) * dtype.size_bytes();
    // SAFETY: `raw` starts `len` bytes owned by `host`.
    decode_scores(unsafe { std::slice::from_raw_parts(raw, len) }, dtype)
}

/// Publishes each scoring row's candidate scores from `scores`, the graph's
/// `[rows, label_width(batch)]` output, on the row's handle. A row that
/// `scores` does not cover, or whose scores hold a `NaN`, gets
/// `UnusableLogits`: a `NaN` logit, or a row with no finite logit, puts a
/// `NaN` in every score of its row.
pub fn publish(scores: Option<&[f32]>, batch: &ReadyBatch) {
    let width = label_width(batch);
    for (row, seq) in batch.sequences.iter().enumerate() {
        let Some(scoring) = &seq.label_scoring else {
            continue;
        };
        let start = row * width;
        let row_scores = scores.and_then(|s| s.get(start..start + scoring.token_ids().len()));
        scoring.publish(match row_scores {
            Some(row) if !row.iter().any(|score| score.is_nan()) => Ok(row.to_vec()),
            _ => Err(LabelScoringError::UnusableLogits),
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use engine_core::{LabelScoring, ready_batch::SequenceInfo};

    use super::*;

    fn scoring_batch(labels: &[Option<Vec<i64>>]) -> (ReadyBatch, Vec<Option<Arc<LabelScoring>>>) {
        let handles: Vec<_> = (labels.iter())
            .map(|ids| ids.clone().map(|ids| Arc::new(LabelScoring::new(ids))))
            .collect();
        let sequences = (handles.iter())
            .map(|handle| SequenceInfo {
                label_scoring: handle.clone(),
                ..SequenceInfo::default()
            })
            .collect();
        (
            ReadyBatch {
                sequences,
                ..ReadyBatch::default()
            },
            handles,
        )
    }

    /// Rows share the widest row's width; a row that scores nothing reads
    /// no score, and a row with a `NaN` fails alone.
    #[test]
    fn each_row_reads_its_own_labels_at_the_widest_rows_width() {
        let (batch, handles) =
            scoring_batch(&[Some(vec![4, 9]), None, Some(vec![2]), Some(vec![1, 3])]);
        assert_eq!(label_width(&batch), 2);
        let scores = [-0.5, -1.5, 7.0, 7.0, -0.25, 7.0, f32::NAN, -2.0];
        publish(Some(&scores), &batch);
        let result = |row: usize| handles[row].as_ref().and_then(|h| h.result().cloned());
        assert_eq!(result(0), Some(Ok(vec![-0.5, -1.5])));
        assert_eq!(result(2), Some(Ok(vec![-0.25])));
        assert_eq!(result(3), Some(Err(LabelScoringError::UnusableLogits)));
    }

    /// Scores that never arrived, or stop short of a row, fail its request
    /// rather than leave it waiting.
    #[test]
    fn missing_scores_fail_every_scoring_row() {
        let (batch, handles) = scoring_batch(&[Some(vec![4]), Some(vec![5, 6])]);
        publish(Some(&[-1.0, 0.0]), &batch);
        assert_eq!(handles[0].as_ref().unwrap().result(), Some(&Ok(vec![-1.0])));
        assert_eq!(
            handles[1].as_ref().unwrap().result(),
            Some(&Err(LabelScoringError::UnusableLogits))
        );
        let (batch, handles) = scoring_batch(&[Some(vec![4])]);
        publish(None, &batch);
        assert_eq!(
            handles[0].as_ref().unwrap().result(),
            Some(&Err(LabelScoringError::UnusableLogits))
        );
    }

    #[test]
    fn scores_of_another_dtype_do_not_decode() {
        assert_eq!(decode_scores(&[0; 8], Dtype::Bfloat16), None);
        assert_eq!(decode_scores(&[0; 8], Dtype::Float32), Some(vec![0.0; 2]));
    }

    #[test]
    fn a_step_without_a_scoring_row_has_width_one() {
        let (batch, _) = scoring_batch(&[None, None]);
        assert_eq!(label_width(&batch), 1);
    }
}
