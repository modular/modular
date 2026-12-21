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
"""Pins the order of DeepSeek V3.2's wide data-parallel logits head.

The tail is traced, not compiled or run, so this checks the ops and their
order: the TP vocabulary gathers, then the replica join, then the float32
cast and the padding mask on the joined logits.
"""

from __future__ import annotations

import numpy as np
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.nn.outputs import LogitRows
from max.pipelines.architectures.deepseekV3_2_modulev3 import deepseekV3_2
from max.pipelines.lib.output_tail import (
    TailRows,
    TapRecorder,
    no_norm,
    unified_tail,
)
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated, Sharded

_CPU = DeviceRef.CPU()
_VOCAB = 8
_UNPADDED = 6


def _names(graph: Graph) -> list[str]:
    return [
        op.name.lower().replace("_", "")
        for op in graph._mlir_op.regions[0].blocks[0].operations
    ]


def _first(names: list[str], part: str) -> int:
    for i, name in enumerate(names):
        if part in name:
            return i
    raise AssertionError(f"no {part} op in {names}")


def test_the_wide_head_gathers_tp_then_joins_then_converts_and_masks() -> None:
    mesh = DeviceMesh((CPU(),) * 4, (2, 2), ("dp", "tp"))
    mapping = DeviceMapping(mesh, (Sharded(0), Replicated()))
    types = [
        TensorType(DType.bfloat16, [rows, _VOCAB // 2], _CPU)
        for rows in ("t0", "t0", "t1", "t1")
    ]
    types += [
        TensorType(DType.uint32, [name], _CPU)
        for name in ("o0", "o0", "o1", "o1")
    ]
    graph = Graph("v3_2_head", input_types=types)
    head = deepseekV3_2._logits_head(no_norm, no_norm, mesh, _VOCAB, _UNPADDED)

    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        values = [Tensor.from_graph_value(v.tensor) for v in graph.inputs]
        out = unified_tail(
            Tensor.from_shard_values(values[:4], mapping),
            Tensor.from_dlpack(np.zeros(2, np.int32)),
            TapRecorder(()),
            head,
            rows=TailRows(LogitRows.LAST, 2),
            input_row_offsets=Tensor.from_shard_values(values[4:], mapping),
        )
        names = _names(graph)

    assert not out.logits.is_distributed
    assert out.logits.dtype == DType.float32
    assert str(out.logits.shape[1]) == str(_VOCAB)
    # On CPU a TP all-gather lowers to a concat: one per replica, then the
    # replica join, all before the cast. The mask is a concat and add after.
    cast = _first(names, "cast")
    assert [name for name in names[:cast] if "concat" in name] == [
        "rmo.concat"
    ] * 3
    assert "rmo.add" in names[cast:]
