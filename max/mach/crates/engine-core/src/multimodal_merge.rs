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
//! Scatter-index math for merging vision embeddings into text embeddings.
//!
//! A vision-language model runs the image encoder over every image in a
//! request, producing one embedding row per image placeholder token. Those
//! rows are then scattered into the text embedding buffer at the positions the
//! placeholder tokens occupy in the current forward pass. This module computes
//! those scatter destinations.
//!
//! The wrinkle is prefix caching plus chunked prefill: a request's placeholder
//! tokens are numbered against the *whole* prompt, but a single forward pass
//! only processes the *active window* of that prompt (the tokens not already in
//! the KV cache, possibly a mid-prompt chunk). Placeholder rows that fall
//! outside the active window — already cached, or belonging to a later chunk —
//! must be dropped, not scattered. They are mapped to [`MM_OOB_INDEX`], the
//! out-of-bounds sentinel the scatter kernel skips.
//!
//! This is a line-for-line port of the reference Python
//! `compute_multimodal_merge_indices` in
//! `max/python/max/pipelines/lib/vlm_utils.py`, kept pure (no GPU, tensor, or
//! libmax types) so it is unit-testable in isolation and produces byte-identical
//! results to the Python path.
//!
//! # Mach field mapping
//!
//! The reference walks a batch of contexts; here the same three quantities are
//! passed as explicit slices, one entry per sequence in the batch:
//!
//! - `per_seq_image_indices[i]` — the prompt-relative absolute positions of
//!   sequence `i`'s image placeholder tokens (Python `ctx.image_token_indices`).
//!   Sequences with no vision work pass an empty slice and contribute nothing.
//! - `cached_token_counts[i]` — tokens already processed for sequence `i`
//!   (Python `ctx.tokens.processed_length`); during prefill this is
//!   [`crate::request::Request::cached_token_count`] /
//!   [`crate::ready_batch::SequenceInfo::cached_token_count`].
//! - `row_offsets` — the batch's CSR prefix sum of active-token counts, length
//!   `n + 1` for `n` sequences ([`crate::ready_batch::ReadyBatch::row_offsets`]).
//!   `row_offsets[i]` is the running total of active tokens before sequence `i`
//!   (Python's `total_active_tokens` accumulator); the active window length of
//!   sequence `i` is `row_offsets[i + 1] - row_offsets[i]` (Python
//!   `ctx.tokens.active_length`).
//!
//! Once the sibling change adds a prompt-relative `image_token_indices` field to
//! the per-request image metadata, the scheduler will gather those slices
//! alongside the `cached_token_count` and `row_offsets` it already materializes
//! for the [`crate::ready_batch::ReadyBatch`] and call this function directly.

use smallvec::SmallVec;

/// Out-of-bounds scatter sentinel for placeholder rows outside the active
/// window (already cached, or in a later prefill chunk). The embedding-merge
/// scatter kernel skips any index `< 0`; this uses `i32::MIN` to match the
/// reference Python (`np.iinfo(np.int32).min`) byte-for-byte.
pub const MM_OOB_INDEX: i32 = i32::MIN;

/// Computes the flat scatter indices for merging vision embeddings into the
/// active text-embedding buffer of a batch.
///
/// For each sequence `i` and each of its image placeholder positions `idx`
/// (prompt-relative), the local position within the active window is
/// `idx - cached_token_counts[i]`. If that local position lies in
/// `0 <= local < active_length` it is bumped by the sequence's active-token
/// offset (`row_offsets[i]`) to give the destination row in the flattened
/// batch; otherwise it becomes [`MM_OOB_INDEX`]. The upper bound is strict: a
/// placeholder exactly at `active_length` is out of the window and maps to the
/// sentinel.
///
/// Results are concatenated across sequences in batch order (and, within a
/// sequence, in placeholder order), matching the reference layout the scatter
/// kernel expects. An empty batch, or a batch whose sequences carry no image
/// placeholders, yields an empty result.
///
/// # Arguments
///
/// See the [module docs](self) for the field mapping. `cached_token_counts`
/// must have one entry per sequence, and `row_offsets` must be the CSR prefix
/// sum of length `per_seq_image_indices.len() + 1` (except for an empty batch,
/// where it may be empty).
///
/// # Panics
///
/// Panics if a computed valid destination exceeds `i32::MAX` (i.e. a batch of
/// more than `i32::MAX` active tokens). This mirrors the reference Python, whose
/// terminal `np.array(..., dtype=np.int32)` raises on the same overflow, and
/// cannot occur for realistic batch sizes.
#[must_use]
pub fn compute_multimodal_merge_indices(
    per_seq_image_indices: &[&[i32]],
    cached_token_counts: &[u32],
    row_offsets: &[u32],
) -> SmallVec<[i32; 64]> {
    let num_sequences = per_seq_image_indices.len();
    debug_assert_eq!(
        cached_token_counts.len(),
        num_sequences,
        "cached_token_counts must have one entry per sequence",
    );
    debug_assert!(
        num_sequences == 0 || row_offsets.len() == num_sequences + 1,
        "row_offsets must be a CSR prefix sum of length num_sequences + 1",
    );

    let mut indices: SmallVec<[i32; 64]> = SmallVec::new();
    for seq in 0..num_sequences {
        let cached = i64::from(cached_token_counts[seq]);
        // `row_offsets[seq]` doubles as the running active-token accumulator
        // (Python's `total_active_tokens`) and the offset applied to this
        // sequence's valid rows.
        let active_offset = i64::from(row_offsets[seq]);
        let active_len = i64::from(row_offsets[seq + 1]) - active_offset;
        for &idx in per_seq_image_indices[seq] {
            // Position of this placeholder within the sequence's active window.
            let local = i64::from(idx) - cached;
            // Strict upper bound: a placeholder exactly at `active_len` is
            // outside the window and drops to the sentinel.
            let dest = if 0 <= local && local < active_len {
                i32::try_from(local + active_offset)
                    .expect("multimodal merge index exceeds i32::MAX")
            } else {
                MM_OOB_INDEX
            };
            indices.push(dest);
        }
    }
    indices
}
