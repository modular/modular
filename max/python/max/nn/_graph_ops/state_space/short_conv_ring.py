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
"""Depthwise causal short convolution over a ring of past inputs.

The conv state is ``[slots, ring_len, channels]``, the input at position
``p`` at ring index ``p % ring_len``. :func:`short_conv_ring` computes
``x + conv(x)`` with pre-chunk taps read from the ring and, with ``commit``,
writes each sequence's last ``ring_len`` inputs in the same launch. One op
covers decode, prefill, mixed batches and speculative verify. ``ring_len`` is
``kernel_size - 1`` plus the largest rollback a verify step can cause.

With the in-forward checkpoint operands (:mod:`.checkpoints`), the launch also
writes each requested row's ring as it stands after the row's first ``t``
tokens into the row's checkpoint slot, the slot a forward ending there would
have left. Being position-indexed, the ring needs nothing else, so this holds
on every row a launch covers, a verify's included.
"""

from __future__ import annotations

from max.dtype import DType
from max.graph import BufferValue, TensorType, TensorValue, ops

from .checkpoints import check_operand, check_slots_agree, present


def ring_checkpoint_operands(
    op_name: str,
    checkpoint_tokens: TensorValue | None,
    checkpoint_rows: TensorValue | None,
    conv_rows: TensorValue,
) -> list[TensorValue]:
    """Checks a ring op's checkpoint operands and returns them as op inputs.

    ``checkpoint_tokens`` is the step's int32 ``[batch, C]`` table, as
    :mod:`.checkpoints` describes it. ``checkpoint_rows`` is the leaf's whole
    uint32 ``[num_layers, batch, C]`` table, which the op reads at its layer
    row as it reads ``conv_rows``, so no per-layer slice is materialized. The
    pairing and dtype checks are :mod:`.checkpoints`' own.

    Returns:
        ``[checkpoint_tokens, checkpoint_rows]``, or ``[]`` without them.

    Raises:
        ValueError: If only one is given, or either breaks its shape.
    """
    if not present(op_name, checkpoint_tokens, checkpoint_rows):
        return []
    assert checkpoint_tokens is not None and checkpoint_rows is not None
    check_operand(
        op_name,
        "checkpoint_rows",
        checkpoint_rows,
        DType.uint32,
        conv_rows.shape,
        "[num_layers, batch, C] (laid out as conv_rows)",
    )
    check_operand(
        op_name,
        "checkpoint_tokens",
        checkpoint_tokens,
        DType.int32,
        conv_rows.shape[1:],
        "[batch, C]",
    )
    check_slots_agree(op_name, checkpoint_tokens, checkpoint_rows)
    return [checkpoint_tokens, checkpoint_rows]


def short_conv_ring(
    x: TensorValue,
    weight: TensorValue,
    ring: BufferValue,
    input_row_offsets: TensorValue,
    positions: TensorValue,
    conv_rows: TensorValue,
    layer_row: TensorValue,
    *,
    commit: bool,
    out_divisor: float = 1.0,
    checkpoint_tokens: TensorValue | None = None,
    checkpoint_rows: TensorValue | None = None,
) -> TensorValue:
    """Returns ``x + conv(x)`` over a ragged batch.

    Optionally commits the chunk to ``ring``.

    Args:
        x: ``[total_seq_len, channels]`` input.
        weight: ``[channels, kernel_size]`` taps; the last multiplies the
            current token.
        ring: ``[slots, ring_len, channels]`` conv state; written in place
            when ``commit`` is set.
        input_row_offsets: ``[batch + 1]`` uint32.
        positions: ``[total_seq_len]`` uint32 position per token.
        conv_rows: ``[num_layers, batch]`` uint32 ring slot per sequence.
        layer_row: Scalar uint32 CPU row of ``conv_rows`` this layer reads.
        commit: Whether to write each sequence's last ``ring_len`` rows of
            ``x`` into its slot of ``ring``.
        out_divisor: Divides the float32 sum before it rounds to ``x``'s
            dtype, so a scaled residual conv rounds once.
        checkpoint_tokens: The int32 ``[batch, C]`` in-forward checkpoint
            offsets, ``-1`` for none (:mod:`.checkpoints`). Needs
            ``checkpoint_rows``.
        checkpoint_rows: The uint32 ``[num_layers, batch, C]`` slots of
            ``ring`` that take the checkpoints, read at ``layer_row``. Needs
            ``checkpoint_tokens``.

    Returns:
        Same shape and dtype as ``x``.
    """
    checkpoints = ring_checkpoint_operands(
        "short_conv_ring", checkpoint_tokens, checkpoint_rows, conv_rows
    )
    return ops.inplace_custom(
        "conv.short_conv_ring_checkpoint"
        if checkpoints
        else "conv.short_conv_ring",
        device=x.device,
        values=[
            x,
            weight,
            ring,
            input_row_offsets,
            positions,
            conv_rows,
            layer_row,
            *checkpoints,
        ],
        out_types=[TensorType(x.dtype, x.shape, device=x.device)],
        parameters={"commit": commit}
        if out_divisor == 1.0
        else {"commit": commit, "out_divisor": out_divisor},
    )[0].tensor
