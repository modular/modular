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
//! Speculative-step helpers the artifact boot shares: the sampling inputs a
//! verify step carries, the committed-verify metrics, the boundary replay a
//! fused `NextN` drafter needs, and the host decoding of a step's outputs.

use engine_core::{Dtype, ReadyBatch, RuntimeBridge, TensorHandle};
use engine_spec_step::{SpecMetrics, SpecSamplingParams, SpecStepInputs};
use smallvec::SmallVec;

use crate::sampler::batch_max_k;

/// Builds speculative sampling inputs from each batch row in row order.
///
/// Greedy rows use effective `top_k = 1`. The scalar bounds summarize the
/// row tensors: `max_k` is [`batch_max_k`] of the effective `top_k`s, and
/// `min_top_p` is the minimum `top_p`. Empty batches retain valid scalar
/// identities, though runtime speculative paths reject empty batches before
/// execution.
#[must_use]
pub fn sampling_params_from_batch(batch: &ReadyBatch) -> SpecSamplingParams {
    let mut params = SpecSamplingParams {
        per_row_seed: SmallVec::with_capacity(batch.batch_size()),
        per_row_temperature: SmallVec::with_capacity(batch.batch_size()),
        per_row_top_k: SmallVec::with_capacity(batch.batch_size()),
        per_row_top_p: SmallVec::with_capacity(batch.batch_size()),
        max_k: 1,
        min_top_p: 1.0,
    };
    for sequence in &batch.sequences {
        let row = &sequence.sampling;
        let effective_top_k = if row.temperature == 0.0 { 1 } else { row.top_k };
        params.per_row_seed.push(row.seed);
        params.per_row_temperature.push(row.temperature);
        params.per_row_top_k.push(effective_top_k);
        params.per_row_top_p.push(row.top_p);
        params.min_top_p = params.min_top_p.min(row.top_p);
    }
    if let Some(max_k) = batch_max_k(&params.per_row_top_k) {
        params.max_k = max_k;
    }
    params
}

/// The inputs of a step over `batch` that verifies `k` drafts per row (none
/// on a context step, `k == 0`; the average width on a per-row step) and
/// proposes `next_k`. `None` when a verify step's batch carries no drafts.
#[must_use]
pub fn spec_step_inputs(batch: &ReadyBatch, k: usize, next_k: usize) -> Option<SpecStepInputs> {
    if k == 0 {
        // A context step verifies nothing, so it carries no scores either.
        return Some(SpecStepInputs {
            batch_size: batch.batch_size(),
            k,
            next_k,
            draft_tokens: batch.sequences.iter().map(|_| SmallVec::new()).collect(),
            sampling: sampling_params_from_batch(batch),
            per_row: None,
        });
    }
    Some(SpecStepInputs {
        batch_size: batch.batch_size(),
        k,
        next_k,
        draft_tokens: batch.spec_draft_tokens.clone()?,
        sampling: sampling_params_from_batch(batch),
        per_row: batch.spec_per_row.clone(),
    })
}

/// Records a committed verify step's accepts, counting decode rows only: a
/// prompt row's MAGIC drafts are never accepted.
pub fn record_committed_verify(
    metrics: &mut SpecMetrics,
    batch: &ReadyBatch,
    num_accepted: &[u32],
) {
    debug_assert_eq!(num_accepted.len(), batch.batch_size());
    if batch.is_decode() {
        metrics.record_success(num_accepted);
        return;
    }
    metrics.record_success(&decode_row_accepts(batch, num_accepted));
    metrics.record_mixed_verify();
}

/// The accepted-draft counts of `batch`'s decode rows, in row order.
fn decode_row_accepts(batch: &ReadyBatch, num_accepted: &[u32]) -> Vec<u32> {
    batch
        .sequences
        .iter()
        .zip(num_accepted)
        .filter(|(seq, _)| !seq.is_prefilling)
        .map(|(_, &accepted)| accepted)
        .collect()
}

/// Decodes `rows` rows of float32 values from a host byte buffer, `width`
/// values per row — the one decode the blocking read
/// and the page-locked pads both run on their bytes, chunked exactly as
/// the shared parser chunks the drafts, so the rows align with
/// `next_draft_tokens` whatever the batch's padding.
#[must_use]
pub fn decode_f32_rows(
    bytes: &[u8],
    rows: usize,
    width: usize,
) -> SmallVec<[SmallVec<[f32; 4]>; 32]> {
    assert!(width > 0, "a row of zero values cannot be chunked");
    bytes
        .chunks(width * 4)
        .take(rows)
        .map(|row| {
            row.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_ne_bytes(*c))
                .collect()
        })
        .collect()
}

/// Decodes `rows` uint32 values from a host byte buffer, one per row:
/// the one decode the int32 lengths output's readers share, exactly as
/// the scores share [`decode_f32_rows`], so a row's verified length
/// decodes identically whichever path read its bytes.
#[must_use]
pub fn decode_u32_rows(bytes: &[u8], rows: usize) -> SmallVec<[u32; 32]> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .take(rows)
        .map(|word| u32::from_ne_bytes(*word))
        .collect()
}

/// The flat 1-D view of a per-row feed's scores destination: the helper's
/// store vectorizes, and a k*4-byte row stride misaligns its vectors
/// whenever k is not a multiple of the vector width, so the helper takes
/// the buffer flat and the feed hands it a flat view.
pub(crate) fn flat_scores_view(
    rt: &mut dyn RuntimeBridge,
    scores: &TensorHandle,
    rows: usize,
    width: usize,
) -> TensorHandle {
    let elems = i64::try_from(rows * width).expect("elements fit i64");
    rt.create_view(scores, &[elems], Dtype::Float32)
}

/// Replays each cached prompt row's prefix boundary with its known successor
/// for `NextN`'s cache; decode rows pass through. The caller returns the
/// original batch so scheduler progress excludes replay.
#[must_use]
pub fn boundary_replay_batch(batch: &ReadyBatch) -> ReadyBatch {
    let mut replay = batch.clone();
    replay.tokens.clear();
    replay.row_offsets.clear();
    replay.row_offsets.push(0);
    for (row, seq) in replay.sequences.iter_mut().enumerate() {
        let cached = batch.kv_inputs.class0().cache_lengths[row];
        if seq.is_prefilling && cached > 0 {
            assert_eq!(
                seq.cached_token_count,
                usize::try_from(cached).expect("cache length fits usize")
            );
            let token = seq
                .prefill_replay_token
                .expect("a cached prompt row needs its boundary token");
            seq.active_tokens.insert(0, token);
            seq.cached_token_count -= 1;
            // The boundary is now an active token of the replay itself.
            seq.replays_boundary = false;
            for class in &mut replay.kv_inputs.classes {
                assert_eq!(class.cache_lengths[row], cached);
                class.cache_lengths[row] -= 1;
            }
        }
        replay.tokens.extend_from_slice(&seq.active_tokens);
        replay
            .row_offsets
            .push(u32::try_from(replay.tokens.len()).expect("prefill offsets fit u32"));
    }
    // The prepended boundary shifts every later packed position, so the
    // scatter destinations must follow the replay geometry, not the original.
    // Remap the same rows the scheduler gathered: each sequence's vision
    // window, which already reaches back to the replayed position.
    if let Some(vision) = &mut replay.vision {
        let per_seq: Vec<Vec<i32>> = batch
            .sequences
            .iter()
            .map(|s| {
                let window = s.vision_window();
                s.images
                    .iter()
                    .flat_map(|img| {
                        let rows = img.active_rows(window.start, window.end);
                        img.image_token_indices[rows].iter().copied()
                    })
                    .collect()
            })
            .collect();
        let per_seq: Vec<&[i32]> = per_seq.iter().map(Vec::as_slice).collect();
        let cached: Vec<u32> = replay
            .sequences
            .iter()
            .map(|s| u32::try_from(s.cached_token_count).expect("cached count fits u32"))
            .collect();
        let indices =
            engine_core::compute_multimodal_merge_indices(&per_seq, &cached, &replay.row_offsets);
        assert_eq!(indices.len(), vision.image_token_indices.len());
        vision.image_token_indices = indices;
    }
    replay
}

/// The batch a fused spec adapter runs for `batch` at `k` drafts. A fused
/// `NextN` drafter reads each position's successor token, so for one a context
/// step or a mixed verify step runs [`boundary_replay_batch`].
#[must_use]
pub fn fused_forward_batch(
    batch: &ReadyBatch,
    k: usize,
    fused_next_n: bool,
) -> std::borrow::Cow<'_, ReadyBatch> {
    if fused_next_n && (k == 0 || !batch.is_decode()) {
        std::borrow::Cow::Owned(boundary_replay_batch(batch))
    } else {
        std::borrow::Cow::Borrowed(batch)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::any::{Any, TypeId};

    use engine_core::{ReadyBatch, RequestId, SequenceInfo};
    use engine_spec_step::{PerRowVerify, SpecMetrics};
    use smallvec::{SmallVec, smallvec};

    use super::{record_committed_verify, spec_step_inputs};

    #[test]
    fn decode_f32_rows_refuses_a_zero_width() {
        let bytes = 1.0_f32.to_ne_bytes();
        let result = std::panic::catch_unwind(|| super::decode_f32_rows(&bytes, 1, 0));
        assert!(result.is_err(), "width 0 is refused");
    }

    #[test]
    fn decode_u32_rows_chunks_one_word_per_row() {
        let bytes: Vec<u8> = [7_u32, 0x0700_0000, 9]
            .iter()
            .flat_map(|&word| word.to_ne_bytes())
            .collect();
        assert_eq!(
            super::decode_u32_rows(&bytes, 2).to_vec(),
            vec![7_u32, 0x0700_0000],
            "each 4-byte word is one row's length, and only `rows` decode"
        );
    }

    fn verify_batch(n: usize, prefill_row: Option<usize>) -> ReadyBatch {
        let mut batch = ReadyBatch::default();
        for i in 0..n {
            batch.sequences.push(SequenceInfo {
                id: RequestId(i as u64 + 1),
                is_prefilling: prefill_row == Some(i),
                ..Default::default()
            });
        }
        batch
    }

    #[test]
    fn a_decode_only_verify_counts_every_row() {
        let batch = verify_batch(3, None);
        let mut metrics = SpecMetrics::default();
        record_committed_verify(&mut metrics, &batch, &[1, 2, 0]);
        assert_eq!(metrics.committed_batches, 1);
        assert_eq!(metrics.committed_rows, 3);
        assert_eq!(metrics.accepted_draft_tokens, 3);
        assert_eq!(metrics.mixed_verify_batches, 0);
    }

    #[test]
    fn a_mixed_verify_counts_only_decode_rows() {
        let batch = verify_batch(3, Some(0));
        let mut metrics = SpecMetrics::default();
        record_committed_verify(&mut metrics, &batch, &[0, 2, 1]);
        assert_eq!(metrics.committed_batches, 1);
        assert_eq!(metrics.committed_rows, 2);
        assert_eq!(metrics.accepted_draft_tokens, 3);
        assert_eq!(metrics.mixed_verify_batches, 1);
    }

    /// A decode batch of `rows` rows carrying `k` drafts and the per-row
    /// verify data, with distinct per-row, per-position scores.
    fn per_row_batch(rows: usize, k: usize) -> ReadyBatch {
        let mut batch = ReadyBatch::default();
        for i in 0..rows {
            let seq = SequenceInfo {
                id: RequestId(u64::try_from(i + 1).unwrap()),
                ..SequenceInfo::default()
            };
            batch.sequences.push(seq);
        }
        let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..rows)
            .map(|row| {
                (0..k)
                    .map(|pos| i64::try_from(row * 10 + pos).unwrap())
                    .collect()
            })
            .collect();
        batch.set_spec_draft_tokens(drafts, k).unwrap();
        let scores: SmallVec<[SmallVec<[f32; 4]>; 32]> = (0..rows)
            .map(|row| {
                (0..k)
                    .map(|pos| f32::from(u16::try_from(10 * row + pos).expect("score fits")))
                    .collect()
            })
            .collect();
        batch
            .set_spec_per_row_verify(scores, k, smallvec![0.25, 0.5, 0.75, 1.0])
            .unwrap();
        batch
    }

    /// A decode batch whose rows carry `drafts` per row.
    fn batch_with_drafts(drafts: &[SmallVec<[i64; 4]>]) -> ReadyBatch {
        let mut batch = ReadyBatch::default();
        for row in 0..drafts.len() {
            batch.sequences.push(SequenceInfo {
                id: RequestId(u64::try_from(row).expect("row id")),
                active_tokens: smallvec![1],
                ..Default::default()
            });
        }
        batch
            .set_spec_draft_tokens(drafts.to_vec().into(), drafts[0].len())
            .expect("the carrier matches the rows");
        batch
    }

    #[test]
    fn spec_step_inputs_copies_the_per_row_carrier() {
        let batch = per_row_batch(3, 3);
        let inputs = super::spec_step_inputs(&batch, 2, 3).unwrap();
        let per_row = inputs.per_row.expect("the carrier rides the step");
        assert_eq!(
            Any::type_id(
                batch
                    .spec_per_row
                    .as_deref()
                    .expect("the batch carries scores")
            ),
            TypeId::of::<PerRowVerify>(),
            "the batch's carrier is the spec-step type"
        );
        for row in 0..3 {
            for pos in 0..3 {
                assert_eq!(
                    per_row.draft_scores[row][pos],
                    f32::from(u16::try_from(10 * row + pos).expect("score fits")),
                    "row {row} position {pos}"
                );
            }
        }
        assert_eq!(per_row.score_coeffs.as_slice(), &[0.25, 0.5, 0.75, 1.0]);
    }

    #[test]
    fn spec_step_inputs_drops_the_carrier_on_a_context_step() {
        let batch = per_row_batch(2, 3);
        let inputs = super::spec_step_inputs(&batch, 0, 3).unwrap();
        assert!(inputs.per_row.is_none());
    }

    #[test]
    fn spec_step_inputs_keeps_none_without_a_carrier() {
        let mut batch = ReadyBatch::default();
        batch.sequences.push(SequenceInfo {
            id: RequestId(1),
            ..SequenceInfo::default()
        });
        batch
            .set_spec_draft_tokens(smallvec![smallvec![1, 2, 3]], 3)
            .expect("drafts");
        let inputs = super::spec_step_inputs(&batch, 2, 3).unwrap();
        assert!(inputs.per_row.is_none());
    }

    #[test]
    fn a_narrow_step_binds_w_and_proposes_k() {
        let batch = batch_with_drafts(&[smallvec![10, 11, 12]]);
        let inputs = spec_step_inputs(&batch, 3, 5).expect("a verify step carries drafts");
        assert_eq!(inputs.k, 3, "the step verifies w");
        assert_eq!(inputs.next_k, 5, "the step proposes K");
        assert_eq!(inputs.draft_tokens[0].len(), 3, "the carrier is w wide");
        assert!(inputs.validate().is_ok(), "the carrier matches the step");
        let k_wide = spec_step_inputs(&batch, 5, 5).expect("a verify step carries drafts");
        assert!(
            k_wide.validate().is_err(),
            "a K-wide request off a w-wide carrier is refused"
        );
    }
}

#[cfg(test)]
mod boundary_replay_tests {
    use engine_core::{ready_batch::SequenceInfo, request::RequestId};
    use smallvec::smallvec;

    use super::*;
    use crate::unified_test_rig::test_image;

    #[test]
    fn prefill_repairs_the_cached_boundary_without_advancing_it_twice() {
        let mut batch = ReadyBatch {
            sequences: smallvec![
                SequenceInfo {
                    id: RequestId(1),
                    active_tokens: smallvec![10, 11],
                    is_prefilling: true,
                    cached_token_count: 128,
                    prefill_replay_token: Some(9),
                    ..SequenceInfo::default()
                },
                SequenceInfo {
                    id: RequestId(2),
                    active_tokens: smallvec![20, 21],
                    is_prefilling: true,
                    ..SequenceInfo::default()
                },
            ],
            data_parallel_splits: smallvec![0, 1, 2],
            tokens: smallvec![10, 11, 20, 21],
            row_offsets: smallvec![0, 2, 4],
            ..ReadyBatch::default()
        };
        batch.kv_inputs.class0_mut().cache_lengths = smallvec![128, 0];
        let replay = boundary_replay_batch(&batch);
        assert_eq!(replay.tokens.as_slice(), &[9, 10, 11, 20, 21]);
        assert_eq!(replay.row_offsets.as_slice(), &[0, 3, 5]);
        assert_eq!(
            replay.kv_inputs.class0().cache_lengths.as_slice(),
            &[127, 0]
        );
        assert_eq!(
            replay.sequences[0].cached_token_count + replay.sequences[0].active_tokens.len(),
            130
        );
        assert_eq!(
            batch.sequences[0].cached_token_count + batch.sequences[0].active_tokens.len(),
            130
        );
        assert_eq!(batch.tokens.as_slice(), &[10, 11, 20, 21]);
        assert_eq!(replay.data_parallel_splits, batch.data_parallel_splits);
    }

    #[test]
    fn mixed_replay_repairs_cached_prompt_rows_and_keeps_decode_rows() {
        let decode = |id, token| SequenceInfo {
            id: RequestId(id),
            active_tokens: smallvec![token],
            cached_token_count: 64,
            ..SequenceInfo::default()
        };
        let mut batch = ReadyBatch {
            sequences: smallvec![
                decode(1, 7),
                SequenceInfo {
                    id: RequestId(2),
                    active_tokens: smallvec![10, 11],
                    is_prefilling: true,
                    cached_token_count: 128,
                    prefill_replay_token: Some(9),
                    ..SequenceInfo::default()
                },
                decode(3, 8),
            ],
            data_parallel_splits: smallvec![0, 2, 3],
            tokens: smallvec![7, 10, 11, 8],
            row_offsets: smallvec![0, 1, 3, 4],
            ..ReadyBatch::default()
        };
        batch.kv_inputs.class0_mut().cache_lengths = smallvec![64, 128, 64];
        let replay = boundary_replay_batch(&batch);
        assert_eq!(replay.tokens.as_slice(), &[7, 9, 10, 11, 8]);
        assert_eq!(replay.row_offsets.as_slice(), &[0, 1, 4, 5]);
        assert_eq!(
            replay.kv_inputs.class0().cache_lengths.as_slice(),
            &[64, 127, 64]
        );
        for row in [0, 2] {
            let (kept, decode) = (&replay.sequences[row], &batch.sequences[row]);
            assert_eq!(kept.active_tokens, decode.active_tokens);
            assert_eq!(kept.cached_token_count, decode.cached_token_count);
        }
        assert_eq!(replay.sequences[1].cached_token_count, 127);
    }

    #[test]
    fn prefill_replay_scatters_images_to_the_replayed_positions() {
        use engine_core::{MM_OOB_INDEX, ready_batch::VisionBatchInputs};
        // Row 0 caches 4 tokens and its image straddles the boundary at
        // position 3; row 1 is uncached with an image at positions 1..3.
        let mut batch = ReadyBatch {
            sequences: smallvec![
                SequenceInfo {
                    id: RequestId(1),
                    active_tokens: smallvec![14, 15, 16, 17],
                    is_prefilling: true,
                    cached_token_count: 4,
                    prefill_replay_token: Some(13),
                    replays_boundary: true,
                    images: smallvec![test_image(3..6)],
                    ..SequenceInfo::default()
                },
                SequenceInfo {
                    id: RequestId(2),
                    active_tokens: smallvec![20, 21, 22],
                    is_prefilling: true,
                    images: smallvec![test_image(1..3)],
                    ..SequenceInfo::default()
                },
            ],
            data_parallel_splits: smallvec![0, 1, 2],
            tokens: smallvec![14, 15, 16, 17, 20, 21, 22],
            row_offsets: smallvec![0, 4, 7],
            vision: Some(VisionBatchInputs {
                rows: 5,
                hidden: 6144,
                image_token_indices: smallvec![MM_OOB_INDEX, 0, 1, 5, 6],
                ..VisionBatchInputs::default()
            }),
            ..ReadyBatch::default()
        };
        batch.kv_inputs.class0_mut().cache_lengths = smallvec![4, 0];
        let replay = boundary_replay_batch(&batch);
        assert_eq!(replay.tokens.as_slice(), &[13, 14, 15, 16, 17, 20, 21, 22]);
        // The boundary row now lands on the replayed token, and row 1 shifts by one.
        assert_eq!(
            replay
                .vision
                .as_ref()
                .unwrap()
                .image_token_indices
                .as_slice(),
            &[0, 1, 2, 6, 7]
        );
        assert_eq!(
            batch
                .vision
                .as_ref()
                .unwrap()
                .image_token_indices
                .as_slice(),
            &[MM_OOB_INDEX, 0, 1, 5, 6]
        );
    }
}
