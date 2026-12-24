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
"""The in-forward checkpoint operands of ``short_conv_ring``, read off the graph.

Building only, never compiling: the op the graph stages, the operand order
the Mojo op takes, and each check ``ring_checkpoint_operands`` makes.
"""

from __future__ import annotations

import re

import pytest
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType
from max.nn._graph_ops.state_space import (
    ring_checkpoint_operands,
    short_conv_ring,
)

GPU = DeviceRef.GPU()
LAYERS = 3
SLOTS = 2
CHANNELS = 64
RING = 5


def _types(
    *,
    tokens: TensorType | None = None,
    rows: TensorType | None = None,
) -> list[TensorType | BufferType]:
    types: list[TensorType | BufferType] = [
        TensorType(DType.bfloat16, ["total", CHANNELS], device=GPU),
        TensorType(DType.bfloat16, [CHANNELS, 4], device=GPU),
        BufferType(DType.float32, ["slots", RING, CHANNELS], device=GPU),
        TensorType(DType.uint32, ["offsets"], device=GPU),
        TensorType(DType.uint32, ["total"], device=GPU),
        TensorType(DType.uint32, [LAYERS, "batch"], device=GPU),
        TensorType(DType.uint32, [], device=DeviceRef.CPU()),
    ]
    if tokens is not None:
        types.append(tokens)
    if rows is not None:
        types.append(rows)
    return types


_TOKENS = TensorType(DType.int32, ["batch", SLOTS], device=GPU)
_ROWS = TensorType(DType.uint32, [LAYERS, "batch", SLOTS], device=GPU)


def _build(**kwargs: TensorType) -> str:
    with Graph("short_conv_ring", input_types=_types(**kwargs)) as graph:
        x, w, ring, offsets, positions, conv_rows, layer_row, *ck = graph.inputs
        out = short_conv_ring(
            x.tensor,
            w.tensor,
            ring.buffer,
            offsets.tensor,
            positions.tensor,
            conv_rows.tensor,
            layer_row.tensor,
            commit=True,
            checkpoint_tokens=ck[0].tensor if ck else None,
            checkpoint_rows=ck[1].tensor if len(ck) > 1 else None,
        )
        graph.output(out)
    return str(graph)


def _custom_op_line(text: str) -> str:
    (line,) = [
        line for line in text.splitlines() if "conv.short_conv_ring" in line
    ]
    return line


def test_without_operands_stages_the_plain_op() -> None:
    line = _custom_op_line(_build())
    assert re.search(r'"conv\.short_conv_ring"', line)
    assert "short_conv_ring_checkpoint" not in line


def test_with_operands_stages_the_checkpoint_op_last() -> None:
    line = _custom_op_line(_build(tokens=_TOKENS, rows=_ROWS))
    assert "conv.short_conv_ring_checkpoint" in line
    # The Mojo op takes the two tables after the layer row: the graph's
    # last two inputs, tokens then rows.
    operands = re.findall(r"%arg\d+", line)
    assert operands[-2:] == ["%arg7", "%arg8"]


_CONV_ROWS = TensorType(DType.uint32, [LAYERS, "batch"], device=GPU)


@pytest.mark.parametrize(
    "tokens, rows, match",
    [
        # The tokens' batch is not the slot table's.
        (
            TensorType(DType.int32, ["other", SLOTS], device=GPU),
            _ROWS,
            "checkpoint_tokens",
        ),
        # The rows table is per layer, not per batch row.
        (
            _TOKENS,
            TensorType(DType.uint32, ["batch", SLOTS], device=GPU),
            "checkpoint_rows",
        ),
        # A layer count other than the slot table's.
        (
            _TOKENS,
            TensorType(DType.uint32, [LAYERS + 1, "batch", SLOTS], device=GPU),
            "checkpoint_rows",
        ),
        # The wrong dtypes.
        (
            TensorType(DType.uint32, ["batch", SLOTS], device=GPU),
            _ROWS,
            "checkpoint_tokens",
        ),
        (
            _TOKENS,
            TensorType(DType.int32, [LAYERS, "batch", SLOTS], device=GPU),
            "checkpoint_rows",
        ),
        # Two different slot counts.
        (
            TensorType(DType.int32, ["batch", SLOTS + 1], device=GPU),
            _ROWS,
            "agree on C",
        ),
    ],
)
def test_bad_operands_raise(
    tokens: TensorType, rows: TensorType, match: str
) -> None:
    with Graph("operands", input_types=[tokens, rows, _CONV_ROWS]) as graph:
        t, r, conv_rows = (value.tensor for value in graph.inputs)
        with pytest.raises(ValueError, match=match):
            ring_checkpoint_operands("op", t, r, conv_rows)


def test_operands_come_together() -> None:
    with Graph("operands", input_types=[_TOKENS, _ROWS, _CONV_ROWS]) as graph:
        t, r, conv_rows = (value.tensor for value in graph.inputs)
        with pytest.raises(ValueError, match="come together"):
            ring_checkpoint_operands("op", t, None, conv_rows)
        with pytest.raises(ValueError, match="come together"):
            ring_checkpoint_operands("op", None, r, conv_rows)
        assert ring_checkpoint_operands("op", None, None, conv_rows) == []
        assert ring_checkpoint_operands("op", t, r, conv_rows) == [t, r]
