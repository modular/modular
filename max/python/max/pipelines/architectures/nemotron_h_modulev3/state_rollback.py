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
"""Accepted-prefix replay for Nemotron's Mamba state.

Verification runs on the live state pools without advancing them. The conv and
SSD kernels take an ``update_state`` flag per request, and a verify with drafts
clears it, so the pools keep their pre-verify state until acceptance is known.
Replay then folds only the accepted rows of the verification's own conv and
SSD inputs into the same pools, every layer in one launch. It reads those rows
where the verify left them, each request's accepted prefix addressed by its
own ``(start, end)``. No full state is recorded per token, no input is copied,
and no target projection is repeated.

A step either verifies drafts or it does not, and the two commit differently.
The rule is the step's verify width, not the draft bound: a per-row export
picks the arm by ``verify_width``, which is zero on a context step even while
``K`` drafts are bound.

- At a positive width, every request's rows are the anchor plus its packed
  drafts. The verify captures exactly those rows of each Mamba layer's replay
  inputs, and replay applies the accepted ``1 + num_accepted`` of them to the
  live rows.
- At width zero (a prefill or any batch advancing draft-less), every row of
  every request is committed, so the verify sets ``update_state`` and advances
  the live rows itself. Replay changes nothing: every request's accepted range
  is empty.

A row longer than ``K + 1`` tokens is a prefill row: the verify commits its
conv and SSM state at its last real token whatever ``update_state`` says, and
the replay folds nothing for it.

Both ops are in every graph. Each takes its extent from ``K``, and the one that
does not apply has no rows.
"""

from __future__ import annotations

from collections.abc import Sequence

from max.dtype import DType
from max.graph import BufferValue, DeviceRef, Dim, TensorValue, ops
from max.nn._graph_ops.state_space import mamba2_replay_fold
from max.pipelines.speculative.draft_prefix import prefix_row_indices
from max.pipelines.speculative.gated_delta_rollback import (
    accepted_lengths,
    ring_accepted_lengths,
)
from max.pipelines.speculative.ragged_token_merger import _shape_to_scalar

from .layers.mamba2 import MambaReplayInputs

__all__ = [
    "replay_plan",
    "replay_state_pools",
    "verify_update_state",
    "verify_window",
]


def verify_update_state(
    verify_width: Dim, batch_size: Dim, device: DeviceRef
) -> TensorValue:
    """Returns the verify's ``update_state`` flags: set only at width zero.

    With drafts packed the verify must leave the live state alone for the
    replay to start from. At width zero nothing can be rejected, so the
    verify advances the live rows itself and nothing replays.

    Args:
        verify_width: The step's verify width: ``K`` when drafts pack,
            zero on a context step.
        batch_size: The batch's request count.
        device: The device the flags are built on.

    Returns:
        The ``[batch_size]`` bool flags, all ``verify_width == 0``.
    """
    no_drafts = _shape_to_scalar(verify_width, device) == 0
    return ops.broadcast_to(no_drafts, [batch_size])


def replay_state_pools(
    captures: Sequence[MambaReplayInputs[TensorValue]],
    live_conv_pool: BufferValue,
    live_ssm_pool: BufferValue,
    conv_rows: TensorValue,
    ssm_rows: TensorValue,
    replay_bounds: TensorValue,
    merged_offsets: TensorValue,
    verify_width: TensorValue,
) -> None:
    """Commits the accepted prefix of one device's captured Mamba layers.

    One launch for every layer. The SSD inputs were produced causally, so
    their accepted rows already include exactly the accepted conv history,
    and the conv window is those rows' conv inputs: the two updates are
    independent and neither recomputes an output.

    Args:
        captures: One capture per Mamba layer, in row-table order.
        live_conv_pool: Convolution state, as the verify left it.
        live_ssm_pool: SSM state, as the verify left it.
        conv_rows: Live ``[num_layers, batch_size]`` convolution row ids.
        ssm_rows: Live ``[num_layers, batch_size]`` SSM row ids.
        replay_bounds: The ``(start, end)`` captured rows each request
            replays, from :func:`replay_plan`.
        merged_offsets: This device's ``[batch_size + 1]`` merged row
            offsets.
        verify_width: The ``[0..K]`` operand from
            :func:`~max.nn._graph_ops.state_space.verify_width_operand`.
    """
    mamba2_replay_fold(
        conv_pool=live_conv_pool,
        ssm_pool=live_ssm_pool,
        conv_rows=conv_rows,
        ssm_rows=ssm_rows,
        replay_bounds=replay_bounds,
        merged_offsets=merged_offsets,
        verify_width=verify_width,
        projected=[capture.projected for capture in captures],
        convolved=[capture.convolved for capture in captures],
        A=[capture.A for capture in captures],
        dt_bias=[capture.dt_bias for capture in captures],
    )


def verify_window(
    merged_offsets: TensorValue,
    num_draft_tokens: Dim,
    device: DeviceRef,
    verify_lengths: TensorValue | None = None,
) -> tuple[TensorValue, TensorValue]:
    """Returns the token rows a verify captures, and their ragged offsets.

    Each request's window is its last ``K + 1`` rows. With drafts that is the
    whole request, the anchor and its ``K`` drafts. Without, it is the last
    row, which keeps the capture to one row per request. A per-row verify
    (``verify_lengths``) keeps the ``K + 1`` slot but fills it with the
    request's own ``1 + k_r`` prefix rows from the slot's start, the last
    one repeated: the logits gather's layout.

    Args:
        merged_offsets: ``[batch + 1]`` offsets of the verified sequences.
        num_draft_tokens: ``K``, the bound the slots are sized from.
        device: The device of the offsets.
        verify_lengths: ``[batch]`` merged draft counts per request, or
            ``None`` for the fixed-``K`` window.

    Returns:
        ``(rows, offsets)``: the ``[batch * (K + 1)]`` int64 token rows, and
        the ``[batch + 1]`` int64 offsets of each request's window in them.
    """
    width = Dim(num_draft_tokens) + 1
    width_value = _shape_to_scalar(width, device)
    ends = merged_offsets.cast(DType.int64)[1:]
    steps = ops.range(
        0, width, 1, out_dim=width, dtype=DType.int64, device=device
    )
    if verify_lengths is None:
        # Named, since the rows' extent crosses the Mamba subgraph boundary,
        # whose signature cannot hold an expression of the batch and ``K``.
        rows = ops.rebind(
            (
                ops.unsqueeze(ends, -1) - width_value + ops.unsqueeze(steps, 0)
            ).reshape((-1,)),
            ["verify_window_rows"],
        )
    else:
        lengths = verify_lengths.cast(DType.int64).rebind(["batch_size"])
        drafts = ops.unsqueeze(lengths, -1)
        # The offsets' extent and the lengths agree at runtime; the symbolic
        # dims do not, so rebind before the elementwise ops.
        window_ends = ops.unsqueeze(ends, -1).rebind(["batch_size", 1])
        rows = ops.rebind(
            prefix_row_indices(
                window_ends - drafts - 1,
                drafts,
                steps,
            ).reshape((-1,)),
            ["verify_window_rows"],
        )
    offsets = (
        ops.range(
            0,
            merged_offsets.shape[0],
            1,
            out_dim=merged_offsets.shape[0],
            dtype=DType.int64,
            device=device,
        )
        * width_value
    )
    return rows, offsets


def replay_plan(
    window_offsets: TensorValue,
    num_accepted: TensorValue,
    num_draft_tokens: Dim,
    device: DeviceRef,
    merged_offsets: TensorValue | None = None,
    verify_lengths: TensorValue | None = None,
    verify_width: TensorValue | None = None,
) -> TensorValue:
    """Plans the replay over the captured windows.

    A request replays its ``1 + num_accepted`` accepted rows when there are
    drafts, and none when there are not (see the module docstring). Those rows
    open its window, so the replay reads them in place. A per-row verify
    (``merged_offsets`` and ``verify_lengths``) charges each request the
    drafts it merged, and a context step (``verify_width`` of length zero)
    replays nothing, through the gate and not the count.

    Args:
        window_offsets: The ``[batch + 1]`` offsets from :func:`verify_window`.
        num_accepted: ``[batch]`` accepted draft tokens per request.
        num_draft_tokens: ``K``.
        device: The device the plan is built on.
        merged_offsets: ``[batch + 1]`` offsets of the verified sequences,
            for the per-row plan; set with ``verify_lengths`` and
            ``verify_width``, or none of them.
        verify_lengths: ``[batch]`` merged draft counts per request.
        verify_width: The verify's width operand; an empty operand gates the
            whole fold off.

    Returns:
        The ``[2 * batch]`` int32 ``(start, end)`` captured rows of each
        request's replay.
    """
    per_row = (merged_offsets, verify_lengths, verify_width)
    assert all(v is None for v in per_row) or all(
        v is not None for v in per_row
    ), "the per-row plan needs merged_offsets, verify_lengths and verify_width"
    k = _shape_to_scalar(num_draft_tokens, device)
    one = ops.constant(1, DType.int64, device=device)
    # A window is ``K + 1`` rows and a request keeps ``rows - n + accepted``,
    # so ``n = K`` keeps ``1 + accepted`` and ``n = 1`` keeps none of the
    # window's single row when ``K`` is zero and nothing was accepted.
    drafts = k + ops.max(
        one - ops.min(k, one), ops.constant(0, DType.int64, device=device)
    )
    starts = ops.rebind(window_offsets.cast(DType.int64)[:-1], ["batch_size"])
    if verify_lengths is None:
        counts = accepted_lengths(window_offsets, num_accepted, drafts)
    else:
        assert merged_offsets is not None and verify_width is not None
        merged = merged_offsets.cast(DType.int64)
        merged_lengths = ops.rebind(merged[1:], ["batch_size"]) - ops.rebind(
            merged[:-1], ["batch_size"]
        )
        counts = ring_accepted_lengths(
            merged_lengths,
            num_accepted,
            k,
            merged_drafts=verify_lengths,
        )
        # A context step's operand is empty: the verify committed every
        # row itself, so no count may leave the gate.
        counts = ops.where(
            _shape_to_scalar(verify_width.shape[0], device) == 0,
            ops.constant(0, DType.int64, device=device).broadcast_to(
                ["batch_size"]
            ),
            counts,
        )
    ends = starts + counts
    return ops.stack([starts, ends], axis=1).reshape([-1]).cast(DType.int32)
