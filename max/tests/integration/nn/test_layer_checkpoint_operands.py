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
"""``layer_checkpoint_operands`` takes the whole per-layer table or refuses.

Graph construction only: nothing compiles or runs.
"""

from __future__ import annotations

import pytest
from max.dtype import DType
from max.graph import DeviceRef, Dim, Graph, TensorType, TensorValue
from max.nn._graph_ops.state_space.checkpoints import (
    layer_checkpoint_operands,
)

_BATCH = 4
_SLOTS = 2
_LAYERS = 3
_CPU = DeviceRef.CPU()


def _operands(
    *,
    tokens: TensorType | None = None,
    rows: TensorType | None = None,
    layer: TensorType | None = None,
) -> list[TensorType]:
    return [
        tokens or TensorType(DType.int32, [_BATCH, _SLOTS], _CPU),
        rows or TensorType(DType.uint32, [_LAYERS, _BATCH, _SLOTS], _CPU),
        layer or TensorType(DType.uint32, [], _CPU),
    ]


def _check(types: list[TensorType], omit: int | None = None) -> list[str]:
    with Graph("layer_checkpoint_operands", input_types=types) as graph:
        values: list[TensorValue | None] = [v.tensor for v in graph.inputs]
        if omit is not None:
            values[omit] = None
        tokens, rows, layer = values
        got = layer_checkpoint_operands("op", tokens, rows, layer, Dim(_BATCH))
        return [str(v.type) for v in got]


def test_the_whole_table_and_its_layer_row_pass() -> None:
    assert len(_check(_operands())) == 3


def test_no_operands_means_no_checkpoints() -> None:
    with Graph("none", input_types=[]):
        assert (
            layer_checkpoint_operands("op", None, None, None, Dim(_BATCH)) == []
        )


@pytest.mark.parametrize("omit", [0, 1, 2])
def test_a_missing_operand_is_refused(omit: int) -> None:
    with pytest.raises(ValueError, match="come together"):
        _check(_operands(), omit=omit)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            {"tokens": TensorType(DType.uint32, [_BATCH, _SLOTS], _CPU)},
            "checkpoint_tokens",
        ),
        (
            {"tokens": TensorType(DType.int32, [_BATCH + 1, _SLOTS], _CPU)},
            "checkpoint_tokens",
        ),
        (
            {"rows": TensorType(DType.uint32, [_BATCH, _SLOTS], _CPU)},
            "checkpoint_rows",
        ),
        (
            {
                "rows": TensorType(
                    DType.uint32, [_LAYERS, _BATCH, _SLOTS + 1], _CPU
                )
            },
            "checkpoint_rows",
        ),
        (
            {"rows": TensorType(DType.int32, [_LAYERS, _BATCH, _SLOTS], _CPU)},
            "checkpoint_rows",
        ),
        (
            {"layer": TensorType(DType.int64, [], _CPU)},
            "checkpoint_layer",
        ),
        (
            {"layer": TensorType(DType.uint32, [1], _CPU)},
            "checkpoint_layer",
        ),
        (
            {"layer": TensorType(DType.uint32, [], DeviceRef.GPU())},
            "checkpoint_layer",
        ),
    ],
)
def test_a_malformed_operand_is_refused(
    change: dict[str, TensorType], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _check(_operands(**change))
