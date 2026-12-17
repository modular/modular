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
//! Host-side label scoring: the full-vocabulary log-probability of a request's
//! candidate tokens at the last prompt position.
//!
//! Decision models normalize over the whole sampleable vocabulary so a caller
//! can read how much mass the candidates hold, which top-N log-probabilities
//! cannot give for an arbitrary candidate set. Only scoring batches pay for it:
//! the samplers call in here once a row carries a handle, and the logits are
//! copied to the host then and not otherwise.

use engine_core::{
    LabelScoringError, ReadyBatch, TensorHandle, dtype::Dtype, traits::RuntimeBridge,
};
use tracing::warn;

use crate::logit_argmax::{Float16Bits, Logit};

/// Publishes every scoring row's outcome from `logits`, the `[rows, vocab_size]`
/// next-token logits of `batch` (`None` when the sampler found none). A failure
/// the whole tensor shares fails every scoring row, and one row's `NaN` fails
/// only that row.
///
/// Ids at or past `sampleable_vocab` are `lm_head` padding: they take no
/// probability mass and cannot be candidates.
pub(crate) fn score_label_rows(
    rt: &mut dyn RuntimeBridge,
    logits: Option<&TensorHandle>,
    vocab_size: usize,
    sampleable_vocab: usize,
    batch: &ReadyBatch,
) {
    let bound = sampleable_vocab.min(vocab_size);
    let Some(logits) = logits else {
        warn!("label scoring: could not find logits in the output map");
        return fail_rows(batch, &LabelScoringError::UnusableLogits);
    };
    // TODO(MXSERV-950): this copies all `[rows, vocab]` logits and waits on
    // it, so a step with one scorer among many decode rows pays for the whole
    // batch. Copy only the scored rows through `create_view_at` once it can
    // be checked against a real device; the decider's batch of 8 does not
    // feel it.
    let host = rt.copy_tensor_to_host(logits);
    if host.is_null() {
        warn!("label scoring: failed to copy logits to host");
        return fail_rows(batch, &LabelScoringError::UnusableLogits);
    }
    // SAFETY: `host` is alive for the rest of this scope; no other `rt` call
    // mutates it before the rows are read.
    let raw = unsafe { rt.tensor_data(&host) };
    if raw.is_null() {
        warn!("label scoring: null host tensor data");
        return fail_rows(batch, &LabelScoringError::UnusableLogits);
    }
    let num_elements = rt.tensor_num_elements(&host);
    // `raw` is a `*const u8` from the MAX C API but points at data aligned for
    // its dtype.
    #[allow(clippy::cast_ptr_alignment)]
    match rt.tensor_dtype(&host) {
        Dtype::Float32 => {
            // SAFETY: `raw` starts `num_elements` `f32`s owned by `host`.
            let rows = unsafe { std::slice::from_raw_parts(raw.cast::<f32>(), num_elements) };
            publish_rows(rows, vocab_size, bound, batch);
        }
        Dtype::Bfloat16 => {
            // SAFETY: `raw` starts `num_elements` bf16 bit patterns owned by `host`.
            let rows = unsafe { std::slice::from_raw_parts(raw.cast::<u16>(), num_elements) };
            publish_rows(rows, vocab_size, bound, batch);
        }
        Dtype::Float16 => {
            // SAFETY: `raw` starts `num_elements` IEEE half bit patterns owned
            // by `host`; `Float16Bits` is `#[repr(transparent)]` over `u16`.
            let rows =
                unsafe { std::slice::from_raw_parts(raw.cast::<Float16Bits>(), num_elements) };
            publish_rows(rows, vocab_size, bound, batch);
        }
        other => {
            warn!(dtype = ?other, "label scoring: unsupported logits dtype");
            fail_rows(batch, &LabelScoringError::UnusableLogits);
        }
    }
}

/// [`score_label_rows`] over logits already copied to the host: `bytes`
/// holds `[rows, vocab_size]` values of `dtype`, as an overlap chain's
/// page-locked readback lands them behind the forward.
pub(crate) fn score_label_rows_from_host(
    bytes: &[u8],
    dtype: Dtype,
    vocab_size: usize,
    sampleable_vocab: usize,
    batch: &ReadyBatch,
) {
    let bound = sampleable_vocab.min(vocab_size);
    // Parsed by value: a pad promises no alignment for the dtype.
    match dtype {
        Dtype::Float32 => {
            let rows: Vec<f32> = (bytes.as_chunks::<4>().0.iter())
                .map(|b| f32::from_ne_bytes(*b))
                .collect();
            publish_rows(&rows, vocab_size, bound, batch);
        }
        Dtype::Bfloat16 => {
            let rows: Vec<u16> = (bytes.as_chunks::<2>().0.iter())
                .map(|b| u16::from_ne_bytes(*b))
                .collect();
            publish_rows(&rows, vocab_size, bound, batch);
        }
        Dtype::Float16 => {
            let rows: Vec<Float16Bits> = (bytes.as_chunks::<2>().0.iter())
                .map(|b| Float16Bits(u16::from_ne_bytes(*b)))
                .collect();
            publish_rows(&rows, vocab_size, bound, batch);
        }
        other => {
            warn!(dtype = ?other, "label scoring: unsupported logits dtype");
            fail_rows(batch, &LabelScoringError::UnusableLogits);
        }
    }
}

fn fail_rows(batch: &ReadyBatch, error: &LabelScoringError) {
    for scoring in batch
        .sequences
        .iter()
        .filter_map(|s| s.label_scoring.as_ref())
    {
        scoring.publish(Err(error.clone()));
    }
}

/// Row `i` of `logits` belongs to `batch.sequences[i]`, as the samplers read it.
fn publish_rows<T: Logit>(logits: &[T], vocab_size: usize, bound: usize, batch: &ReadyBatch) {
    for (i, seq) in batch.sequences.iter().enumerate() {
        if let Some(scoring) = &seq.label_scoring {
            let row = logits.get(i * vocab_size..i * vocab_size + bound);
            scoring.publish(score_row(row, scoring.token_ids()));
        }
    }
}

/// `log_softmax(row)` at each of `ids`, in f32 as MAX's scorer computes it.
/// `row` is the sampleable range only, so padding takes no mass.
fn score_row<T: Logit>(row: Option<&[T]>, ids: &[i64]) -> Result<Vec<f32>, LabelScoringError> {
    let row = row.ok_or(LabelScoringError::UnusableLogits)?;
    let columns = ids
        .iter()
        .map(|&id| {
            usize::try_from(id)
                .ok()
                .filter(|&column| column < row.len())
                .ok_or(LabelScoringError::CandidateOutOfVocab(id))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let max = T::max_score(row);
    if T::any_nan(row) || !max.is_finite() {
        return Err(LabelScoringError::UnusableLogits);
    }
    // A wide row sums too many terms for an f32 accumulator to keep the
    // low-probability tail.
    let sum: f64 = row
        .iter()
        .map(|&logit| f64::from((logit.score() - max).exp()))
        .sum();
    let log_sum_exp = sum.ln();
    // Stay in shifted coordinates: adding `max` back before subtracting loses
    // the normalization once the logits are large against f32 resolution.
    #[allow(clippy::cast_possible_truncation)] // an f32 answer, from f64 intermediates
    Ok(columns
        .into_iter()
        .map(|column| (f64::from(row[column].score()) - f64::from(max) - log_sum_exp) as f32)
        .collect())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use engine_core::{LabelScoring, ready_batch::SequenceInfo};

    use super::*;

    /// bf16 keeps the top 16 bits of an f32.
    fn bf16(value: f32) -> u16 {
        (value.to_bits() >> 16) as u16
    }

    #[test]
    fn scores_match_a_hand_computed_log_softmax() {
        // softmax([0, ln 2, ln 4, ln 8]) = [1, 2, 4, 8] / 15.
        let row = [0.0_f32, 2.0_f32.ln(), 4.0_f32.ln(), 8.0_f32.ln()];
        let scores = score_row(Some(&row[..]), &[3, 0]).unwrap();
        assert!((scores[0] - (8.0_f32 / 15.0).ln()).abs() < 1e-6);
        assert!((scores[1] - (1.0_f32 / 15.0).ln()).abs() < 1e-6);
    }

    #[test]
    fn f32_and_bf16_rows_agree_on_exactly_representable_logits() {
        // Multiples of 0.25 up to 4 survive the bf16 round trip.
        let floats = [0.5_f32, -1.25, 3.0, 0.0, -2.0];
        let halves = floats.map(bf16);
        let ids = [0, 2, 4];
        let wide = score_row(Some(&floats[..]), &ids).unwrap();
        let narrow = score_row(Some(&halves[..]), &ids).unwrap();
        assert_eq!(wide, narrow);
        let log_sum_exp = floats.iter().map(|v| f64::from(*v).exp()).sum::<f64>().ln();
        assert!((f64::from(wide[1]) - (3.0 - log_sum_exp)).abs() < 1e-6);
    }

    #[test]
    fn large_finite_logits_keep_their_normalization() {
        let scores = score_row(Some(&[1e20_f32, 1e20][..]), &[0, 1]).unwrap();
        assert_eq!(scores, [-std::f32::consts::LN_2; 2]);

        let wide = vec![1e16_f32; 248_077];
        let scores = score_row(Some(&wide[..]), &[0, 248_076]).unwrap();
        // -ln(248077)
        let expected = -12.421_494_f32;
        for score in scores {
            assert!((score - expected).abs() < 1e-5, "{score} vs {expected}");
        }
    }

    #[test]
    fn scores_are_invariant_to_a_common_offset() {
        let base = [0.5_f32, -1.25, 3.0, 0.0, -2.0, 1.75];
        let ids = [0, 2, 5];
        let reference = score_row(Some(&base[..]), &ids).unwrap();
        // Offsets are powers of two, so adding them is exact in f32 at these
        // magnitudes and only the normalization can differ.
        for offset in [-4096.0_f32, 1024.0, 65_536.0, 1.0e6] {
            let shifted = base.map(|v| v + offset);
            let scores = score_row(Some(&shifted[..]), &ids).unwrap();
            assert_eq!(scores, reference, "offset {offset}");
        }
    }

    #[test]
    fn a_retired_entry_scores_negative_infinity_and_takes_no_mass() {
        let row = [0.0_f32, f32::NEG_INFINITY, 0.0];
        let scores = score_row(Some(&row[..]), &[0, 1]).unwrap();
        assert!((scores[0] - 0.5_f32.ln()).abs() < 1e-6);
        assert!(scores[1].is_infinite() && scores[1].is_sign_negative());
    }

    #[test]
    fn a_nan_or_an_unnormalizable_row_fails() {
        for row in [
            [0.0, f32::NAN, 1.0],
            [f32::NEG_INFINITY; 3],
            [0.0, f32::INFINITY, 1.0],
        ] {
            assert_eq!(
                score_row(Some(&row[..]), &[0]),
                Err(LabelScoringError::UnusableLogits)
            );
        }
        assert_eq!(
            score_row::<f32>(None, &[0]),
            Err(LabelScoringError::UnusableLogits)
        );
    }

    #[test]
    fn a_candidate_outside_the_row_is_refused() {
        let row = [0.0_f32; 4];
        for id in [-1, 4, i64::MAX] {
            assert_eq!(
                score_row(Some(&row[..]), &[1, id]),
                Err(LabelScoringError::CandidateOutOfVocab(id))
            );
        }
    }

    fn scoring_row(ids: &[i64]) -> (SequenceInfo, Arc<LabelScoring>) {
        let handle = Arc::new(LabelScoring::new(ids.to_vec()));
        let seq = SequenceInfo {
            label_scoring: Some(Arc::clone(&handle)),
            ..SequenceInfo::default()
        };
        (seq, handle)
    }

    /// The padding tail neither holds mass nor is a candidate, a plain row
    /// beside a scoring one is left alone, and a `NaN` in one scoring row
    /// fails only that row.
    #[test]
    fn rows_are_scored_independently_over_the_sampleable_range() {
        // vocab 5 of which 3 are real; the tail logits would dominate if read.
        let logits: Vec<f32> = vec![
            0.0,
            0.0,
            0.0,
            50.0,
            50.0, // row 0: scored
            1.0,
            2.0,
            3.0,
            4.0,
            5.0, // row 1: not scoring
            0.0,
            f32::NAN,
            0.0,
            0.0,
            0.0, // row 2: scored, NaN in range
            0.0,
            0.0,
            0.0,
            f32::NAN,
            0.0, // row 3: scored, NaN only in the padding tail
            0.0,
            0.0,
            0.0,
            0.0,
            0.0, // row 4: candidate in the padding
        ];
        let (row0, scored0) = scoring_row(&[2]);
        let (row2, scored2) = scoring_row(&[0]);
        let (row3, scored3) = scoring_row(&[0]);
        let (row4, scored4) = scoring_row(&[3]);
        let mut batch = ReadyBatch::default();
        batch
            .sequences
            .extend([row0, SequenceInfo::default(), row2, row3, row4]);

        publish_rows(&logits, 5, 3, &batch);

        let third = (1.0_f32 / 3.0).ln();
        assert!((scored0.result().unwrap().as_ref().unwrap()[0] - third).abs() < 1e-6);
        assert_eq!(
            scored2.result(),
            Some(&Err(LabelScoringError::UnusableLogits))
        );
        assert!((scored3.result().unwrap().as_ref().unwrap()[0] - third).abs() < 1e-6);
        assert_eq!(
            scored4.result(),
            Some(&Err(LabelScoringError::CandidateOutOfVocab(3)))
        );
    }

    #[test]
    fn a_buffer_too_short_for_the_row_fails_it() {
        let (row, handle) = scoring_row(&[0]);
        let mut batch = ReadyBatch::default();
        batch.sequences.push(row);
        publish_rows(&[0.0_f32; 3], 5, 5, &batch);
        assert_eq!(
            handle.result(),
            Some(&Err(LabelScoringError::UnusableLogits))
        );
    }
}
