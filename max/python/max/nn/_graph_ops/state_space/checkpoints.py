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
"""The in-forward checkpoint operands the recurrent prefill ops share.

An op that takes them also writes each requested row's state, as it stands
after the row's first ``t`` tokens in the call, into a fresh pool row, so a
prompt checkpoint costs no forward of its own. Both operands are
``[batch_size, C]``:

- ``checkpoint_tokens``: int32 ``t`` of each checkpoint, ``-1`` for none.
  A row's used slots come first, in ascending ``t``.
- ``checkpoint_rows``: uint32 pool row that takes each checkpoint, in the
  space of the op's own row operand.

A requested checkpoint is never skipped: the ops trap on the device when a
request breaks their contract, so the engine cannot publish a stale one.
"""

from __future__ import annotations

from collections.abc import Sequence

from max.dtype import DType
from max.graph import Dim, TensorValue


def present(
    op_name: str,
    checkpoint_tokens: TensorValue | None,
    checkpoint_rows: TensorValue | None,
) -> bool:
    """Returns whether an op was given its checkpoint operands.

    Raises:
        ValueError: If only one of the two is given.
    """
    if (checkpoint_tokens is None) != (checkpoint_rows is None):
        raise ValueError(
            f"{op_name}: checkpoint_tokens and checkpoint_rows come together"
        )
    return checkpoint_tokens is not None


def check_operand(
    op_name: str,
    name: str,
    value: TensorValue,
    dtype: DType,
    leading: Sequence[Dim],
    layout: str,
) -> None:
    """Checks that ``value`` is a ``dtype`` tensor of ``leading`` dims, then C.

    Raises:
        ValueError: If it is not; ``layout`` names the expected shape.
    """
    if (
        value.rank != len(leading) + 1
        or value.dtype != dtype
        or any(
            got != want
            for got, want in zip(value.shape[:-1], leading, strict=True)
        )
    ):
        raise ValueError(
            f"{op_name}: expected {name} to be a {dtype} {layout} tensor, was"
            f" {value.type}"
        )


def check_slots_agree(
    op_name: str, checkpoint_tokens: TensorValue, checkpoint_rows: TensorValue
) -> None:
    """Checks that both operands name the same ``C``.

    Raises:
        ValueError: If they do not.
    """
    if checkpoint_tokens.shape[-1] != checkpoint_rows.shape[-1]:
        raise ValueError(
            f"{op_name}: checkpoint_tokens and checkpoint_rows must agree on"
            f" C, got {checkpoint_tokens.shape[-1]} and"
            f" {checkpoint_rows.shape[-1]}"
        )


def checkpoint_operands(
    op_name: str,
    checkpoint_tokens: TensorValue | None,
    checkpoint_rows: TensorValue | None,
    batch_size: Dim,
) -> list[TensorValue]:
    """Checks an op's checkpoint operands and returns them as op inputs.

    Args:
        op_name: The op, for error messages.
        checkpoint_tokens: int32 ``[batch_size, C]``, or ``None``.
        checkpoint_rows: uint32 ``[batch_size, C]``, or ``None``.
        batch_size: The op's batch extent.

    Returns:
        ``[checkpoint_tokens, checkpoint_rows]``, or ``[]`` without them.

    Raises:
        ValueError: If only one is given, or either is not of its dtype and
            ``[batch_size, C]`` shape.
    """
    if not present(op_name, checkpoint_tokens, checkpoint_rows):
        return []
    assert checkpoint_tokens is not None and checkpoint_rows is not None
    check_operand(
        op_name,
        "checkpoint_tokens",
        checkpoint_tokens,
        DType.int32,
        [batch_size],
        "[batch_size, C]",
    )
    check_operand(
        op_name,
        "checkpoint_rows",
        checkpoint_rows,
        DType.uint32,
        [batch_size],
        "[batch_size, C]",
    )
    check_slots_agree(op_name, checkpoint_tokens, checkpoint_rows)
    return [checkpoint_tokens, checkpoint_rows]
