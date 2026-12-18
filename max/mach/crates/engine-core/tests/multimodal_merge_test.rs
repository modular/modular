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
//! Golden tests for `compute_multimodal_merge_indices`, asserting
//! byte-identical results to the reference Python
//! `compute_multimodal_merge_indices` in
//! `max/python/max/pipelines/lib/vlm_utils.py`. Expected vectors are encoded as
//! literals computed by hand from the reference semantics: for each placeholder
//! at prompt position `idx`, `local = idx - cached_token_count`, kept iff
//! `0 <= local < active_length` (strict) and bumped by `row_offsets[seq]`, else
//! the OOB sentinel.

use engine_core::{MM_OOB_INDEX, compute_multimodal_merge_indices};

/// (a) A whole image, uncached, processed in a single prefill chunk. Every
/// placeholder maps to its prompt position.
#[test]
fn whole_image_single_chunk() {
    // prompt = [t,t,t,t, IMG,IMG,IMG,IMG, t,t]; placeholders at 4..8.
    let per_seq: &[&[i32]] = &[&[4, 5, 6, 7]];
    let result = compute_multimodal_merge_indices(per_seq, &[0], &[0, 10]);
    assert_eq!(result.as_slice(), &[4, 5, 6, 7]);
}

/// (b) The same image split across two prefill chunks. Chunk 1 covers prompt
/// positions 0..6, so the trailing placeholders (6, 7) fall in a later chunk
/// and drop to OOB.
#[test]
fn image_split_first_chunk() {
    let per_seq: &[&[i32]] = &[&[4, 5, 6, 7]];
    let result = compute_multimodal_merge_indices(per_seq, &[0], &[0, 6]);
    assert_eq!(result.as_slice(), &[4, 5, MM_OOB_INDEX, MM_OOB_INDEX]);
}

/// (b cont.) Chunk 2 resumes at cached=6 covering positions 6..10, so the
/// leading placeholders (4, 5) are already processed and drop to OOB while
/// 6, 7 land at local rows 0, 1.
#[test]
fn image_split_second_chunk() {
    let per_seq: &[&[i32]] = &[&[4, 5, 6, 7]];
    let result = compute_multimodal_merge_indices(per_seq, &[6], &[0, 4]);
    assert_eq!(result.as_slice(), &[MM_OOB_INDEX, MM_OOB_INDEX, 0, 1]);
}

/// (c) Prefix-cache full hit: the entire image is already cached (cached=8), so
/// every placeholder is behind the active window and maps to OOB.
#[test]
fn prefix_cache_full_hit_all_oob() {
    let per_seq: &[&[i32]] = &[&[4, 5, 6, 7]];
    let result = compute_multimodal_merge_indices(per_seq, &[8], &[0, 2]);
    assert_eq!(
        result.as_slice(),
        &[MM_OOB_INDEX, MM_OOB_INDEX, MM_OOB_INDEX, MM_OOB_INDEX],
    );
}

/// (d) Two images in one sequence, all in a single chunk. Both placeholder
/// runs map to their prompt positions.
#[test]
fn two_images_one_sequence() {
    // prompt = [t,t,t,t, IMG,IMG,IMG,IMG, t,t, IMG,IMG]; runs at 4..8 and 10..12.
    let per_seq: &[&[i32]] = &[&[4, 5, 6, 7, 10, 11]];
    let result = compute_multimodal_merge_indices(per_seq, &[0], &[0, 12]);
    assert_eq!(result.as_slice(), &[4, 5, 6, 7, 10, 11]);
}

/// (e) Two sequences, each with an image. The second sequence's valid rows are
/// bumped by `row_offsets[1]` (6), exercising the cross-sequence accumulator.
#[test]
fn two_sequences_each_an_image() {
    let seq0: &[i32] = &[2, 3];
    let seq1: &[i32] = &[1, 2, 3];
    let per_seq: &[&[i32]] = &[seq0, seq1];
    // row_offsets: seq0 active tokens 0..6, seq1 active tokens 6..14.
    let result = compute_multimodal_merge_indices(per_seq, &[0, 0], &[0, 6, 14]);
    assert_eq!(result.as_slice(), &[2, 3, 7, 8, 9]);
}

/// (e cont.) A text-only sequence sandwiched between two vision sequences. It
/// contributes no indices, but its active tokens still advance `row_offsets`,
/// so the third sequence's offset is 10 (6 + 4), not 6 — proving the
/// accumulator counts non-vision active tokens exactly as the Python does.
#[test]
fn text_only_sequence_advances_accumulator() {
    let seq0: &[i32] = &[2, 3];
    let seq1: &[i32] = &[]; // text-only, no vision encoding
    let seq2: &[i32] = &[1, 2, 3];
    let per_seq: &[&[i32]] = &[seq0, seq1, seq2];
    // active windows: 6, 4, 8 -> row_offsets [0, 6, 10, 18].
    let result = compute_multimodal_merge_indices(per_seq, &[0, 0, 0], &[0, 6, 10, 18]);
    assert_eq!(result.as_slice(), &[2, 3, 11, 12, 13]);
}

/// (f) An empty batch yields an empty result.
#[test]
fn empty_batch() {
    let per_seq: &[&[i32]] = &[];
    let result = compute_multimodal_merge_indices(per_seq, &[], &[]);
    assert!(result.is_empty());
}

/// (f cont.) A batch of a single text-only sequence (no placeholders) also
/// yields an empty result.
#[test]
fn single_text_only_sequence_empty() {
    let per_seq: &[&[i32]] = &[&[]];
    let result = compute_multimodal_merge_indices(per_seq, &[0], &[0, 5]);
    assert!(result.is_empty());
}

/// Strict upper-bound trap: a placeholder exactly at `active_length` must be
/// OOB, while the one at `active_length - 1` is the last valid row.
#[test]
fn strict_upper_bound_boundary() {
    // active_len = 4; local == 4 (idx 4) is OOB, local == 3 (idx 3) is valid.
    let per_seq: &[&[i32]] = &[&[3, 4]];
    let result = compute_multimodal_merge_indices(per_seq, &[0], &[0, 4]);
    assert_eq!(result.as_slice(), &[3, MM_OOB_INDEX]);
}

/// Lower-bound trap: `local == -1` (already cached) is OOB, `local == 0` is the
/// first valid row.
#[test]
fn lower_bound_boundary() {
    // cached = 5: idx 4 -> local -1 (OOB), idx 5 -> local 0 (valid, row 0).
    let per_seq: &[&[i32]] = &[&[4, 5]];
    let result = compute_multimodal_merge_indices(per_seq, &[5], &[0, 4]);
    assert_eq!(result.as_slice(), &[MM_OOB_INDEX, 0]);
}

/// The OOB sentinel is exactly `i32::MIN`, matching numpy's
/// `np.iinfo(np.int32).min`. The scatter kernel skips any negative index.
#[test]
#[allow(clippy::assertions_on_constants)] // Intentionally locks the sentinel value.
fn oob_sentinel_value() {
    assert_eq!(MM_OOB_INDEX, i32::MIN);
    assert_eq!(MM_OOB_INDEX, -2_147_483_648);
    assert!(MM_OOB_INDEX < 0);
}
