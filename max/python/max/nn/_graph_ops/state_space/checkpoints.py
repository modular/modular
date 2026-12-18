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

from max.dtype import DType
from max.graph import Dim, TensorValue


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
    if (checkpoint_tokens is None) != (checkpoint_rows is None):
        raise ValueError(
            f"{op_name}: checkpoint_tokens and checkpoint_rows come together"
        )
    if checkpoint_tokens is None or checkpoint_rows is None:
        return []
    for name, value, dtype in (
        ("checkpoint_tokens", checkpoint_tokens, DType.int32),
        ("checkpoint_rows", checkpoint_rows, DType.uint32),
    ):
        if value.rank != 2 or value.dtype != dtype:
            raise ValueError(
                f"{op_name}: expected {name} to be a {dtype}"
                f" [batch_size, C] tensor, was {value.type}"
            )
        if value.shape[0] != batch_size:
            raise ValueError(
                f"{op_name}: expected {name} to hold {batch_size} rows, was"
                f" {value.shape[0]}"
            )
    if checkpoint_tokens.shape[1] != checkpoint_rows.shape[1]:
        raise ValueError(
            f"{op_name}: checkpoint_tokens and checkpoint_rows must agree on"
            f" C, got {checkpoint_tokens.shape[1]} and"
            f" {checkpoint_rows.shape[1]}"
        )
    return [checkpoint_tokens, checkpoint_rows]
