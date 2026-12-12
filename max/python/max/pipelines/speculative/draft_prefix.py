# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Merges prompt tokens with each row's chosen prefix of draft tokens."""

__all__ = [
    "merge_draft_prefixes",
    "merged_live_ends",
    "prefix_row_indices",
]

from max.dtype import DType
from max.graph import Dim, DimLike, TensorValue, ops
from max.nn._graph_ops import merge_ragged_tensors

from .gated_delta_rollback import _row_plan
from .ragged_token_merger import _shape_to_scalar
from .verify_budget import replica_row_bounds


def merged_live_ends(
    merged_offsets: TensorValue,
    prompt_offsets: TensorValue,
    verify_lengths: TensorValue,
    batch_dim: DimLike = "batch_size",
) -> TensorValue:
    """Returns each row's live end in the merged frame.

    A row's live rows are its prompt rows plus its live drafts, so its
    live end is its merged start plus both counts. An anchored merge can
    pad a row with filler behind that end, so a consumer that wants a
    row's last live row must read this tensor, not the span end
    ``merged_offsets[j + 1]``.

    Args:
        merged_offsets: ``[batch + 1]`` merged row offsets.
        prompt_offsets: ``[batch + 1]`` prompt row offsets.
        verify_lengths: ``[batch]`` per-row live draft counts.
        batch_dim: The batch's dimension.

    Returns:
        ``[batch]`` merged offsets of each row's last live row plus one,
        in the merged offsets' dtype.
    """
    starts = ops.rebind(merged_offsets[:-1], [batch_dim])
    lengths = ops.rebind(prompt_offsets[1:], [batch_dim]) - ops.rebind(
        prompt_offsets[:-1], [batch_dim]
    )
    drafts = ops.rebind(verify_lengths.cast(merged_offsets.dtype), [batch_dim])
    return starts + lengths + drafts


def prefix_row_indices(
    starts: TensorValue, lengths: TensorValue, slots: TensorValue
) -> TensorValue:
    """Returns the merged rows of each row's verify prefix, flattened.

    Row r's slot t reads ``starts[r] + min(t, k_r)``: the row's ``k_r + 1``
    prefix rows in ascending order, with slots past ``k_r`` repeating the
    last one. ``slots`` must ascend from 0, since a descending range reads
    each row's window newest first and reverses the verify block.

    Args:
        starts: ``[rows, 1]`` int64 first prefix row of each row, its end
            less ``k_r + 1``, in the frame the rows are gathered from.
        lengths: ``[rows, 1]`` int64 per-row verified draft counts ``k_r``.
        slots: ``[N]`` int64 slots, ascending from 0.

    Returns:
        ``[rows * N]`` int64 row indices.
    """
    return ops.reshape(starts + ops.min(slots, lengths), (-1,))


def merge_draft_prefixes(
    prompt_tokens: TensorValue,
    prompt_offsets: TensorValue,
    draft_tokens: TensorValue,
    verify_lengths: TensorValue,
    total: Dim,
    data_parallel_splits: TensorValue | None = None,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Merges prompt tokens with each row's chosen prefix of draft tokens.

    The caller's graph must name its batch dim ``batch_size``; the reused
    row plan reads that dim.

    Without ``data_parallel_splits`` the live drafts compact: row ``j``'s
    drafts start at the live sum before it. With the splits the layout
    anchors instead: every replica's first row sits at its mirror slot
    ``first_row * width``, so the merged offsets equal the host mirror at
    every replica boundary. Each replica's unspent budget pads its rows
    as filler behind their live drafts, earliest rows first, and no row's
    drafts span more than ``K`` slots, so every decode row stays inside
    the verify window. The filler repeats the last live draft at or
    before it.

    Args:
        prompt_tokens: The prompt tokens of shape [S].
        prompt_offsets: The prompt offsets of shape [B+1], uint32.
        draft_tokens: The draft tokens of shape [B, K]; the output keeps
            this dtype.
        verify_lengths: Per-row draft counts of shape [B], int32. Each
            count is in ``0..=K``; each replica's counts sum to at most
            its packed budget. Without ``data_parallel_splits`` the
            unspent budget is a tail past the last offset.
        total: The packed draft width. The merged tensor holds this many
            draft rows.
        data_parallel_splits: The CPU int64 ``[dp + 1]`` row boundaries
            input; given for the anchored layout, ``None`` for the
            compacted one.

    Returns:
        A tuple of three tensors:
            - The merged tokens of shape [S + total].
            - The merged offsets of shape [B+1].
            - The merged live ends of shape [B], as
              :func:`merged_live_ends` returns them.
    """
    device = prompt_tokens.device
    K = _shape_to_scalar(draft_tokens.shape[1], device, dtype=DType.int64)
    flat_drafts = ops.reshape(draft_tokens, shape=(-1,))
    if data_parallel_splits is None:
        # The compacted plan: the live drafts run back to back.
        rows, draft_offsets = _row_plan(
            None,
            K - 1,
            verify_lengths.cast(DType.int64),
            flat_drafts.shape[0],
            total,
            device,
        )
    else:
        # The anchored plan seats every replica's first row at its mirror
        # slot; the width derivation below is correct while total = batch * w.
        batch = draft_tokens.shape[0]
        width = _shape_to_scalar(total, device, dtype=DType.int64) // (
            _shape_to_scalar(batch, device, dtype=DType.int64)
        )
        first_row, replica_end = replica_row_bounds(
            batch, data_parallel_splits, device
        )
        rows, draft_offsets = _row_plan(
            None,
            K - 1,
            verify_lengths.cast(DType.int64),
            flat_drafts.shape[0],
            total,
            device,
            first_row=first_row,
            width=width,
            replica_end=replica_end,
        )
    packed = ops.gather(flat_drafts, rows, axis=0)

    merged_tokens, merged_offsets = merge_ragged_tensors(
        prompt_tokens,
        prompt_offsets,
        packed,
        draft_offsets.cast(DType.uint32).rebind([prompt_offsets.shape[0]]),
        padded_b=True,
    )
    return (
        merged_tokens,
        merged_offsets,
        merged_live_ends(merged_offsets, prompt_offsets, verify_lengths),
    )
